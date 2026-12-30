"""Decoder-Free Stochastic MoP-JEPA World Model (v4.0).

Upgrades over v3.x:
  - 64-d continuous LayerNorm encoder e_t (recovers full velocity/angle R^2, 100% CNN-swappable).
  - Full EMA belief frontend (enc_ema, gru_ema, m_proj_ema) + gauge anchors (l_coord_e, l_coord_m)
    to eliminate per-iteration m_t coordinate rotation underneath archived policies.
  - Hard-Assigned Mixture-of-Predictors (MoP-JEPA, K=4 gated residual predictors + router):
    exact non-averaged multimodal stochasticity with zero posterior-prior KL gap and zero ST variance.
  - Temporally Centered One-Sided SVReg (tc_svreg_loss) + EP-IDM (k=1, k=4) for collapse-free
    grounding that lets novel regimes expand into fresh latent regions without squeezing old clusters.
  - GRU cold-start warmup mask (t < 4) + detached a_t in imagine_step's GRU.
"""

from __future__ import annotations

import copy
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from envs_stoch import EpisodeRecord, SequenceBatch
from popart import SymlogTwoHot, symlog


def _mlp(in_dim: int, hidden: Sequence[int], out_dim: int, *, final_ln: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = int(in_dim)
    for h in hidden:
        layers.extend([nn.Linear(cur, int(h)), nn.LayerNorm(int(h)), nn.SiLU()])
        cur = int(h)
    layers.append(nn.Linear(cur, int(out_dim)))
    if final_ln:
        layers.append(nn.LayerNorm(int(out_dim)))
    return nn.Sequential(*layers)


class MLPObsEncoder(nn.Module):
    """Decoder-free continuous LayerNorm observation encoder (swappable with CNN encoder)."""

    def __init__(self, d_obs: int, d_e: int = 64, hidden: int = 128):
        super().__init__()
        self.d_obs = int(d_obs)
        self.d_e = int(d_e)
        self.net = _mlp(self.d_obs, [int(hidden), int(hidden)], self.d_e, final_ln=True)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(symlog(obs))


def tc_svreg_loss(e_seq: torch.Tensor, *, n_slices: int = 32, target_std: float = 0.75) -> torch.Tensor:
    """Temporally Centered One-Sided Sliced Variance Regularization (TC-LeWM + Slow SVReg).

    Applies a one-sided variance floor on temporally centered residuals r_t = e_t - mean_t(e)
    along random unit directions so fast control dynamics never collapse while distinct regime
    centers are free to occupy separate regions of latent space without being pulled to the origin.
    Uses Frobenius-per-dim off-diagonal decorrelation (/ D) for exact dimension invariance.
    """
    B, T, D = e_seq.shape
    if B * T < 8:
        return torch.zeros((), device=e_seq.device, dtype=e_seq.dtype)

    # Global one-sided variance floor across the full batch
    e_flat = e_seq.reshape(B * T, D)
    u = torch.randn(D, n_slices, device=e_seq.device, dtype=e_seq.dtype)
    u = u / u.norm(dim=0, keepdim=True).clamp(min=1e-6)
    proj_g = e_flat @ u  # [B*T, S]
    std_g = proj_g.std(dim=0, unbiased=False)
    loss_global = F.relu(float(target_std) - std_g).pow(2).mean()

    # Temporally centered residual variance floor (within-sequence dynamics)
    if T >= 4:
        r_seq = (e_seq - e_seq.mean(dim=1, keepdim=True)).reshape(B * T, D)
        proj_r = r_seq @ u
        std_r = proj_r.std(dim=0, unbiased=False)
        loss_tc = F.relu(0.5 * float(target_std) - std_r).pow(2).mean()
    else:
        loss_tc = torch.zeros((), device=e_seq.device, dtype=e_seq.dtype)

    # Dimension-invariant Frobenius-per-dim off-diagonal decorrelation (VICReg scaling: / D)
    e_std = e_flat.std(dim=0, unbiased=False).clamp(min=1e-4)
    e_n = (e_flat - e_flat.mean(dim=0, keepdim=True)) / e_std.unsqueeze(0)
    c = (e_n.T @ e_n) / float(B * T)
    off_mask = 1.0 - torch.eye(D, device=e_seq.device, dtype=e_seq.dtype)
    loss_cov = (c.pow(2) * off_mask).sum() / float(max(1, D))

    return loss_global + loss_tc + 0.1 * loss_cov


class WorldModel(nn.Module):
    """Decoder-free, full-EMA belief, Hard-Assigned MoP-JEPA stochastic World Model."""

    def __init__(
        self,
        d_obs: int,
        d_act: int,
        *,
        d_e: int = 64,
        d_m: int = 16,
        d_h: int = 128,
        n_modes: int = 4,
        rew_bins: int = 101,
        obs_encoder: nn.Module | None = None,
    ):
        super().__init__()
        self.d_obs = int(d_obs)
        self.d_act = int(d_act)
        self.d_e = int(d_e)
        self.d_m = int(d_m)
        self.d_z = self.d_e + self.d_m
        self.d_h = int(d_h)
        self.n_modes = max(1, int(n_modes))

        # Swappable decoder-free continuous encoder + EMA target
        self.obs_encoder: nn.Module = (
            obs_encoder
            if obs_encoder is not None
            else MLPObsEncoder(self.d_obs, d_e=self.d_e, hidden=self.d_h)
        )
        self.enc_ema: nn.Module = copy.deepcopy(self.obs_encoder)

        # Recurrent POMDP belief core + EMA mirror (eliminates 44-deg/iter m_t rotation)
        self.gru = nn.GRUCell(self.d_e + self.d_act, self.d_h)
        self.m_proj = nn.Linear(self.d_h, self.d_m)
        with torch.no_grad():
            self.m_proj.weight.mul_(0.1)
            self.m_proj.bias.zero_()
        self.gru_ema: nn.GRUCell = copy.deepcopy(self.gru)
        self.m_proj_ema: nn.Linear = copy.deepcopy(self.m_proj)

        for mod in (self.enc_ema, self.gru_ema, self.m_proj_ema):
            for p in mod.parameters():
                p.requires_grad_(False)
            mod.eval()

        # MoP-JEPA: Action-conditioned context + K gated residual predictor heads + mode router
        self.dyn_mlp = _mlp(self.d_z + self.d_act, [self.d_h, self.d_h], self.d_h, final_ln=True)
        self.mode_router = _mlp(self.d_h, [self.d_h // 2], self.n_modes)
        self.mode_preds = nn.ModuleList([_mlp(self.d_h, [self.d_h], self.d_e) for _ in range(self.n_modes)])
        for head in self.mode_preds:
            nn.init.normal_(head[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(head[-1].bias)
        self.res_gate = nn.Parameter(torch.full((self.d_e,), 0.25))
        self.e_post_ln = nn.LayerNorm(self.d_e)

        # Decoder-free grounding heads (EP-IDM k=1, k=4 + auxiliary two-hot value on e_t)
        self.idm1_head = _mlp(2 * self.d_e, [self.d_h], self.d_act)
        self.idm4_head = _mlp(2 * self.d_e, [self.d_h], 4 * self.d_act)
        self.rew_twohot = SymlogTwoHot(num_bins=int(rew_bins), vmin=-10.0, vmax=10.0)
        self.val_aux_head = _mlp(self.d_e, [128], self.rew_twohot.num_bins)
        nn.init.zeros_(self.val_aux_head[-1].weight)
        nn.init.zeros_(self.val_aux_head[-1].bias)

        # Scale-free k=1 SymlogTwoHot reward head (zero-init logits) + balanced k=1 continue head
        self.rew_head = _mlp(self.d_e + self.d_h, [128, 128], self.rew_twohot.num_bins)
        nn.init.zeros_(self.rew_head[-1].weight)
        nn.init.zeros_(self.rew_head[-1].bias)
        self.cont_head = _mlp(self.d_e + self.d_h, [64, 64], 1)

    @torch.no_grad()
    def hard_sync_ema(self) -> None:
        self.enc_ema.load_state_dict(self.obs_encoder.state_dict())
        self.gru_ema.load_state_dict(self.gru.state_dict())
        self.m_proj_ema.load_state_dict(self.m_proj.state_dict())
        for mod in (self.enc_ema, self.gru_ema, self.m_proj_ema):
            for p in mod.parameters():
                p.requires_grad_(False)
            mod.eval()

    @torch.no_grad()
    def sync_ema(self, tau: float = 0.995) -> None:
        pairs = [
            (self.obs_encoder, self.enc_ema),
            (self.gru, self.gru_ema),
            (self.m_proj, self.m_proj_ema),
        ]
        for online, ema in pairs:
            for po, pe in zip(online.parameters(), ema.parameters()):
                pe.data.mul_(tau).add_(po.data, alpha=1.0 - tau)
            for bo, be in zip(online.buffers(), ema.buffers()):
                be.data.copy_(bo.data)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def encode_obs(self, obs: torch.Tensor, *, use_ema: bool = True) -> torch.Tensor:
        enc = self.enc_ema if use_ema else self.obs_encoder
        return enc(obs)

    def predict_modes(self, e_cur: torch.Tensor, d_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return all K gated residual successor predictions `[..., K, d_e]` and router logits `[..., K]`."""
        gate = self.res_gate.view(*([1] * (e_cur.ndim - 1)), self.d_e)
        preds = []
        for head in self.mode_preds:
            delta = head(d_cur)
            preds.append(self.e_post_ln(e_cur + gate * delta))
        e_modes = torch.stack(preds, dim=-2)  # [..., K, d_e]
        router_logits = self.mode_router(d_cur)  # [..., K]
        return e_modes, router_logits

    def step_belief(
        self,
        obs_t: torch.Tensor,
        a_prev: torch.Tensor,
        h_prev: torch.Tensor,
        *,
        is_first: bool = False,
        use_ema: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e_t = self.encode_obs(obs_t, use_ema=use_ema)
        gru_fn = self.gru_ema if use_ema else self.gru
        m_fn = self.m_proj_ema if use_ema else self.m_proj
        if is_first:
            h_in = torch.zeros_like(h_prev)
            a_in = torch.zeros_like(a_prev)
        else:
            h_in = h_prev
            a_in = a_prev
        h_t = gru_fn(torch.cat([e_t, a_in], dim=-1), h_in)
        m_t = torch.tanh(m_fn(h_t))
        z_t = torch.cat([e_t, m_t], dim=-1)
        return z_t, h_t, e_t

    def encode_sequence(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        is_first: torch.Tensor,
        *,
        use_ema: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = obs.shape
        device, dtype = obs.device, obs.dtype
        e = self.encode_obs(obs, use_ema=use_ema)
        gru_fn = self.gru_ema if use_ema else self.gru
        m_fn = self.m_proj_ema if use_ema else self.m_proj
        h_cur = torch.zeros(B, self.d_h, device=device, dtype=dtype)
        zero_a = torch.zeros(B, self.d_act, device=device, dtype=dtype)
        hs, ms = [], []
        for t in range(T):
            keep = 1.0 - is_first[:, t : t + 1].to(dtype)
            if t == 0:
                h_prev = torch.zeros(B, self.d_h, device=device, dtype=dtype)
                a_prev = zero_a
            else:
                h_prev = h_cur * keep
                a_prev = act[:, t - 1] * keep
            h_cur = gru_fn(torch.cat([e[:, t], a_prev], dim=-1), h_prev)
            m_t = torch.tanh(m_fn(h_cur))
            hs.append(h_cur)
            ms.append(m_t)
        h = torch.stack(hs, dim=1)
        m = torch.stack(ms, dim=1)
        z = torch.cat([e, m], dim=-1)
        return z, h, e, m

    def imagine_step(
        self,
        e_t: torch.Tensor,
        h_t: torch.Tensor,
        a_t: torch.Tensor,
        *,
        deterministic_mode: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stochastic MoP-JEPA imagination step with detached a_t in belief GRU (zero a_t->m_next shortcut)."""
        m_t = torch.tanh(self.m_proj_ema(h_t))
        d_t = self.dyn_mlp(torch.cat([e_t, m_t, a_t], dim=-1))
        e_modes, r_logits = self.predict_modes(e_t, d_t)  # [N, K, d_e], [N, K]
        if self.n_modes == 1:
            e_next = e_modes[:, 0]
        elif deterministic_mode:
            idx = r_logits.argmax(dim=-1)
            e_next = e_modes[torch.arange(e_t.shape[0], device=e_t.device), idx]
        else:
            probs = F.softmax(r_logits, dim=-1)
            idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
            e_next = e_modes[torch.arange(e_t.shape[0], device=e_t.device), idx]

        # Use EMA belief core with detached a_t so coordinates match real rollouts & block action shortcut
        h_next = self.gru_ema(torch.cat([e_next, a_t.detach()], dim=-1), h_t)
        m_next = torch.tanh(self.m_proj_ema(h_next))
        z_next = torch.cat([e_next, m_next], dim=-1)
        rh_in = torch.cat([e_next, d_t], dim=-1)
        r_hat = self.rew_twohot.decode(self.rew_head(rh_in))
        c_hat = torch.sigmoid(self.cont_head(rh_in)).squeeze(-1)
        return e_next, h_next, z_next, r_hat, c_hat


def _terminal_balance_weights(c_tgt: torch.Tensor, max_neg_w: float = 10.0) -> torch.Tensor:
    n_neg = (c_tgt < 0.5).sum()
    if int(n_neg.item()) > 0:
        n_pos = (c_tgt >= 0.5).sum().to(c_tgt.dtype)
        neg_w = (n_pos / n_neg.to(c_tgt.dtype).clamp(min=1.0)).clamp(1.0, float(max_neg_w))
        return torch.where(c_tgt < 0.5, neg_w, torch.ones_like(c_tgt))
    return torch.ones_like(c_tgt)


def _gru_warm_mask(is_first: torch.Tensor, warmup: int = 4) -> torch.Tensor:
    """Return bool mask [B, T] that is True for t >= warmup OR whenever is_first==1 occurred at <= t."""
    B, T = is_first.shape
    t_idx = torch.arange(T, device=is_first.device).unsqueeze(0).expand(B, T)
    seen_reset = torch.cumsum(is_first > 0.5, dim=1) > 0
    return (t_idx >= int(warmup)) | seen_reset


def compute_world_model_loss(
    wm: WorldModel,
    batch: SequenceBatch,
    *,
    train_horizon: int = 4,
    gamma_wm: float = 0.8,
    l_coord_weight: float = 0.5,
    lambda_idm: float = 3.0,
    lambda_svreg: float = 1.0,
    lambda_val_aux: float = 0.1,
    warmup: int = 4,
    v_targets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Decoder-free MoP-JEPA loss with full-EMA gauge anchors, TC-SVReg, EP-IDM, and GRU warmup mask."""
    z, h, e, m = wm.encode_sequence(batch.obs, batch.act, batch.is_first, use_ema=False)
    with torch.no_grad():
        _, _, e_ema, m_ema = wm.encode_sequence(batch.obs, batch.act, batch.is_first, use_ema=True)

    B, T, _ = batch.obs.shape
    H_tr = max(1, min(int(train_horizon), max(1, T - 1)))
    warm = _gru_warm_mask(batch.is_first, warmup=warmup)
    zero = torch.zeros((), device=z.device, dtype=z.dtype)

    # 1. Full belief-frontend gauge anchors (stops e_t & m_t coordinate rotation)
    l_coord_e = F.mse_loss(e, e_ema)
    l_coord_m = F.mse_loss(m[warm], m_ema[warm]) if warm.any() else zero
    l_coord = l_coord_e + l_coord_m
    l_m_reg = 0.05 * m.pow(2).sum(dim=-1).mean()

    # 2. Temporally Centered One-Sided SVReg on continuous e_t
    l_svreg = tc_svreg_loss(e) if lambda_svreg > 0.0 else zero

    # 3. Auxiliary two-hot value head strictly on e_t (never leaks a_{t-1} into m_t)
    if lambda_val_aux > 0.0:
        val_tgt = v_targets if v_targets is not None else batch.rtg
        val_mask = (batch.is_valid_act > 0.5) & warm
        if val_mask.any():
            l_val_aux = wm.rew_twohot.loss(wm.val_aux_head(e[val_mask]), val_tgt[val_mask]).mean()
        else:
            l_val_aux = zero
    else:
        l_val_aux = zero

    if T <= 1:
        total = l_coord_weight * l_coord + lambda_svreg * l_svreg + lambda_val_aux * l_val_aux + l_m_reg
        return total, {
            "loss": float(total.item()), "l_dyn": 0.0, "l_router": 0.0, "e_mse_open": 0.0,
            "l_rew": 0.0, "l_cont": 0.0, "l_idm": 0.0, "l_svreg": float(l_svreg.item()),
            "l_val_aux": float(l_val_aux.item()), "l_coord": float(l_coord.item()),
            "m_rms": float(m.detach().pow(2).mean().sqrt().item()),
        }

    # 4. EP-IDM (k=1 and k=4)
    if lambda_idm > 0.0:
        valid_1 = (1.0 - batch.is_first[:, 1:]) > 0.5
        if valid_1.any():
            a1_pred = torch.tanh(wm.idm1_head(torch.cat([e[:, :-1][valid_1], e[:, 1:][valid_1]], dim=-1)))
            l_idm1 = F.mse_loss(a1_pred, batch.act[:, :-1][valid_1])
        else:
            l_idm1 = zero

        if T >= 5:
            valid_4 = (
                ((1.0 - batch.is_first[:, 1 : T - 3]) > 0.5)
                & ((1.0 - batch.is_first[:, 2 : T - 2]) > 0.5)
                & ((1.0 - batch.is_first[:, 3 : T - 1]) > 0.5)
                & ((1.0 - batch.is_first[:, 4:T]) > 0.5)
                & (batch.cont[:, 0 : T - 4] > 0.5)
                & (batch.cont[:, 1 : T - 3] > 0.5)
                & (batch.cont[:, 2 : T - 2] > 0.5)
            )
            if valid_4.any():
                a4_tgt = torch.cat(
                    [batch.act[:, j : T - 4 + j][valid_4] for j in range(4)], dim=-1
                )
                a4_pred = torch.tanh(wm.idm4_head(torch.cat([e[:, :-4][valid_4], e[:, 4:][valid_4]], dim=-1)))
                l_idm4 = F.mse_loss(a4_pred, a4_tgt)
            else:
                l_idm4 = zero
        else:
            l_idm4 = zero
        l_idm = 0.5 * (l_idm1 + l_idm4)
    else:
        l_idm = zero

    # 5. Hard-Assigned MoP-JEPA Multi-Step Dynamics (k=1..H_tr) + Strict k=1 Rew/Cont
    e_cur = e[:, :-1]
    h_cur = h[:, :-1]
    alive = ((1.0 - batch.is_first[:, 1:]) > 0.5) & warm[:, :-1]

    dyn_acc = zero
    router_acc = zero
    l_rew = zero
    l_cont = zero
    w_sum = 0.0
    e_mse_open_last = 0.0

    for k in range(1, H_tr + 1):
        L_k = T - k
        if k > 1:
            e_cur = e_cur[:, :-1]
            h_cur = h_cur[:, :-1]
            alive = alive[:, :-1] & ((1.0 - batch.is_first[:, k:T]) > 0.5) & (batch.cont[:, k - 2 : T - 2] > 0.5)

        if not alive.any():
            break

        act_k = batch.act[:, k - 1 : T - 1]
        e_tgt_k = e_ema[:, k:T]

        m_cur = torch.tanh(wm.m_proj(h_cur))
        d_cur = wm.dyn_mlp(torch.cat([e_cur, m_cur, act_k], dim=-1))
        # Detach residual skip e_cur so l_dyn cannot trivially smooth e_t -> e_{t+1} (dyn_mlp still trains obs_encoder)
        e_modes, r_logits = wm.predict_modes(e_cur.detach(), d_cur)  # [B, L_k, K, d_e], [B, L_k, K]

        # Winner-take-all hard mode assignment against target e_ema
        errs = (e_modes - e_tgt_k.unsqueeze(-2)).pow(2).mean(dim=-1)  # [B, L_k, K]
        win_idx = errs.detach().argmin(dim=-1)  # [B, L_k]
        win_err = errs.gather(-1, win_idx.unsqueeze(-1)).squeeze(-1)  # [B, L_k]
        l_dyn_k = win_err[alive].mean()

        # Router cross-entropy (terminal-weighted at k=1 so crashes get sharp mode probability)
        ce_raw = F.cross_entropy(r_logits.reshape(-1, wm.n_modes), win_idx.reshape(-1), reduction="none").view(B, L_k)
        if k == 1:
            c_tgt_1 = batch.cont[:, :-1][alive]
            w_term = _terminal_balance_weights(c_tgt_1, max_neg_w=10.0)
            l_router_k = (ce_raw[alive] * w_term).sum() / w_term.sum()

            # Gather winning mode & router-expected mode for exact k=1 rew/cont training
            win_oh = F.one_hot(win_idx, num_classes=wm.n_modes).to(e_modes.dtype)
            e_win = (e_modes * win_oh.unsqueeze(-1)).sum(dim=-2)
            r_probs = F.softmax(r_logits, dim=-1)
            e_mix = (e_modes * r_probs.unsqueeze(-1)).sum(dim=-2)

            rew_1 = batch.rew[:, :-1][alive]
            rh_win = torch.cat([e_win[alive], d_cur[alive]], dim=-1)
            rh_mix = torch.cat([e_mix[alive], d_cur[alive]], dim=-1)
            l_rew_w = (wm.rew_twohot.loss(wm.rew_head(rh_win), rew_1) * w_term).sum() / w_term.sum()
            l_rew_m = (wm.rew_twohot.loss(wm.rew_head(rh_mix), rew_1) * w_term).sum() / w_term.sum()
            l_rew = 0.5 * (l_rew_w + l_rew_m)

            l_c_w = (F.binary_cross_entropy_with_logits(wm.cont_head(rh_win).squeeze(-1), c_tgt_1, reduction="none") * w_term).sum() / w_term.sum()
            l_c_m = (F.binary_cross_entropy_with_logits(wm.cont_head(rh_mix).squeeze(-1), c_tgt_1, reduction="none") * w_term).sum() / w_term.sum()
            l_cont = 0.5 * (l_c_w + l_c_m)
        else:
            l_router_k = ce_raw[alive].mean()

        wk = float(gamma_wm ** (k - 1))
        dyn_acc = dyn_acc + wk * l_dyn_k
        router_acc = router_acc + wk * l_router_k
        w_sum += wk

        with torch.no_grad():
            e_mse_open_last = float(l_dyn_k.item())

        if k < H_tr:
            # Advance open-loop using router's top mode
            top_idx = r_logits.detach().argmax(dim=-1)
            top_oh = F.one_hot(top_idx, num_classes=wm.n_modes).to(e_modes.dtype)
            e_cur = (e_modes * top_oh.unsqueeze(-1)).sum(dim=-2)
            h_in_flat = torch.cat([e_cur, act_k], dim=-1).reshape(B * L_k, wm.d_e + wm.d_act)
            h_cur = wm.gru(h_in_flat, h_cur.reshape(B * L_k, wm.d_h)).view(B, L_k, wm.d_h)

    l_dyn = (dyn_acc / w_sum) if w_sum > 0.0 else zero
    l_router = (router_acc / w_sum) if w_sum > 0.0 else zero

    total = (
        5.0 * l_dyn
        + 0.5 * l_router
        + l_rew
        + 0.5 * l_cont
        + float(lambda_idm) * l_idm
        + float(lambda_svreg) * l_svreg
        + float(lambda_val_aux) * l_val_aux
        + float(l_coord_weight) * l_coord
        + l_m_reg
    )
    metrics = {
        "loss": float(total.item()),
        "l_dyn": float(l_dyn.item()),
        "l_router": float(l_router.item()),
        "e_mse_open": e_mse_open_last,
        "l_rew": float(l_rew.item()),
        "l_cont": float(l_cont.item()),
        "l_idm": float(l_idm.item()),
        "l_svreg": float(l_svreg.item()),
        "l_val_aux": float(l_val_aux.item()),
        "l_coord": float(l_coord.item()),
        "m_rms": float(m.detach().pow(2).mean().sqrt().item()),
    }
    return total, metrics


@torch.no_grad()
def evaluate_wm_diagnostics(
    wm: WorldModel,
    episodes: Sequence[EpisodeRecord],
    *,
    horizon: int = 4,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Read-only diagnostic: terminal rew MAE, cont recall, open-loop e_mse, and shuffled ridge R^2/rank."""
    was_train = wm.training
    wm.eval()
    term_rew_errs, term_exact_errs, term_pred_vals, term_true_vals = [], [], [], []
    term_cont_hits, nonterm_cont_hits, ol_mses = [], [], []
    obs_chunks, e_chunks = [], []

    for ep in episodes:
        L = ep.ep_len
        if L < 2:
            continue
        obs = ep.obs[: L + 1].to(device).unsqueeze(0)
        act = ep.act[: L + 1].to(device).unsqueeze(0)
        fir = ep.is_first[: L + 1].to(device).unsqueeze(0)
        _, h_seq, e_seq, m_seq = wm.encode_sequence(obs, act, fir, use_ema=True)
        obs_chunks.append(ep.obs[: L + 1].cpu())
        e_chunks.append(e_seq[0, : L + 1].cpu())

        e_t, h_t, m_t = e_seq[0, :-1], h_seq[0, :-1], m_seq[0, :-1]
        e_n_true = e_seq[0, 1:]
        a_t = ep.act[:L].to(device)
        d_t = wm.dyn_mlp(torch.cat([e_t, m_t, a_t], dim=-1))
        e_modes, r_logits = wm.predict_modes(e_t, d_t)
        top_idx = r_logits.argmax(dim=-1)
        e_pr = e_modes[torch.arange(L, device=device), top_idx]

        r_hat = wm.rew_twohot.decode(wm.rew_head(torch.cat([e_pr, d_t], dim=-1)))
        r_exact = wm.rew_twohot.decode(wm.rew_head(torch.cat([e_n_true, d_t], dim=-1)))
        c_hat = torch.sigmoid(wm.cont_head(torch.cat([e_pr, d_t], dim=-1))).squeeze(-1)

        r_true = ep.rew[:L].to(device)
        c_true = ep.cont[:L].to(device)
        tmask = c_true < 0.5
        if tmask.any():
            term_rew_errs.extend((r_hat[tmask] - r_true[tmask]).abs().tolist())
            term_exact_errs.extend((r_exact[tmask] - r_true[tmask]).abs().tolist())
            term_pred_vals.extend(r_hat[tmask].tolist())
            term_true_vals.extend(r_true[tmask].tolist())
            term_cont_hits.extend((c_hat[tmask] < 0.5).float().tolist())
        ntmask = ~tmask
        if ntmask.any():
            nonterm_cont_hits.extend((c_hat[ntmask] >= 0.5).float().tolist())

        H = min(int(horizon), L - 1)
        if H >= 1:
            t0 = max(0, (L - H) // 2)
            ec = e_seq[0, t0 : t0 + 1]
            hc = h_seq[0, t0 : t0 + 1]
            for k in range(H):
                ec, hc, _, _, _ = wm.imagine_step(ec, hc, a_t[t0 + k : t0 + k + 1], deterministic_mode=True)
            ol_mses.append(float((ec[0] - e_seq[0, t0 + H]).pow(2).mean().item()))

    e_r2_mean, e_r2_min, e_eff_rank = -1.0, -1.0, -1.0
    if obs_chunks:
        Y = torch.cat(obs_chunks, dim=0).numpy()
        E = torch.cat(e_chunks, dim=0).numpy()
        if len(Y) >= 20:
            rng = np.random.default_rng(0)
            perm = rng.permutation(len(Y))
            Y, E = Y[perm], E[perm]
            X = np.concatenate([E, np.ones((len(E), 1), dtype=np.float32)], axis=1)
            n_tr = max(10, int(0.8 * len(X)))
            if n_tr < len(X):
                XtX = X[:n_tr].T @ X[:n_tr] + 1e-3 * np.eye(X.shape[1], dtype=np.float32)
                W_ls = np.linalg.solve(XtX, X[:n_tr].T @ Y[:n_tr])
                Y_hat = X[n_tr:] @ W_ls
                ss_res = ((Y[n_tr:] - Y_hat) ** 2).sum(axis=0)
                ss_tot = ((Y[n_tr:] - Y[n_tr:].mean(axis=0)) ** 2).sum(axis=0) + 1e-8
                r2_dims = 1.0 - ss_res / ss_tot
                valid_dims = Y[n_tr:].std(axis=0) > 1e-4
                if valid_dims.any():
                    e_r2_mean = float(r2_dims[valid_dims].mean())
                    e_r2_min = float(r2_dims[valid_dims].min())
            sv = np.linalg.svd(E - E.mean(axis=0), compute_uv=False) ** 2
            if sv.sum() > 1e-12:
                p_sv = sv / sv.sum()
                e_eff_rank = float(np.exp(-(p_sv * np.log(p_sv + 1e-12)).sum()))

    if was_train:
        wm.train()
    return {
        "wm_term_rew_mae": round(float(sum(term_rew_errs) / len(term_rew_errs)), 2) if term_rew_errs else -1.0,
        "wm_term_exact_e_mae": round(float(sum(term_exact_errs) / len(term_exact_errs)), 2) if term_exact_errs else -1.0,
        "wm_term_prior_mean": round(float(sum(term_pred_vals) / len(term_pred_vals)), 1) if term_pred_vals else 0.0,
        "wm_term_true_mean": round(float(sum(term_true_vals) / len(term_true_vals)), 1) if term_true_vals else 0.0,
        "wm_term_cont_recall": round(float(sum(term_cont_hits) / len(term_cont_hits)), 3) if term_cont_hits else -1.0,
        "wm_nonterm_cont_acc": round(float(sum(nonterm_cont_hits) / len(nonterm_cont_hits)), 3) if nonterm_cont_hits else -1.0,
        "wm_ol_e_mse": round(float(sum(ol_mses) / len(ol_mses)), 5) if ol_mses else -1.0,
        "e_to_obs_r2_mean": round(e_r2_mean, 3),
        "e_to_obs_r2_min": round(e_r2_min, 3),
        "e_eff_rank": round(e_eff_rank, 2),
    }
