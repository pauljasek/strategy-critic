"""Decoder-Free Multi-Step World Model (WorldModel, v3.0.1).

Strictly decoder-free representation grounding (per docs/MASTER_PLAN.md & v3.0.1 patch):
  - 32-d decoder-free SimNorm EMA Encoder: e_t = SimNorm(Enc_theta(symlog(o_t))) (G=8, V=4),
    swappable between MLP (vectors) and CNN (pixels) with zero downstream changes.
  - Recurrent belief: h_t = GRUCell([e_t, a_{t-1}], h_{t-1}), m_t = tanh(W_m h_t), z_t = [e_t, m_t].
  - O(1)-scaled multi-step open-loop consistency on SimNorm simplex (KL summed across G groups, H_train=4).
  - EP-IDM (k=1 and k=4): provably preserves unstable & controllable modes (Toso et al., 2026).
  - Internal Barlow Twins L_BT(e_t, Proj(z_t)) (R2-Dreamer, ICLR 2026): lifts effective rank & preserves
    sparse contact/subtle features with zero obs_dec and zero augmentation.
  - Auxiliary two-hot value head val_aux + exact k=1 SymlogTwoHot rew_head (real-space expectation,
    zero-init logits) + balanced k=1 cont_head + l_coord EMA anchor.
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


def simnorm(x: torch.Tensor, group_size: int = 4) -> torch.Tensor:
    """Simplicial Normalization (TD-MPC2): group-wise softmax over V-dim simplexes."""
    assert x.shape[-1] % group_size == 0, f"SimNorm dim {x.shape[-1]} not divisible by V={group_size}"
    shape = x.shape
    g = shape[-1] // group_size
    return F.softmax(x.reshape(*shape[:-1], g, group_size), dim=-1).reshape(shape)


def simplex_kl(target_e: torch.Tensor, pred_e: torch.Tensor) -> torch.Tensor:
    """O(1)-scaled group-wise simplex KL divergence summed across all G groups (0 iff pred_e == target_e)."""
    t = target_e.clamp(min=1e-6)
    p = pred_e.clamp(min=1e-6)
    return (t * (torch.log(t) - torch.log(p))).sum(dim=-1)


class MLPObsEncoder(nn.Module):
    """Decoder-free vector observation encoder -> SimNorm latent e_t."""

    def __init__(self, d_obs: int, d_e: int = 32, hidden: int = 128, simnorm_v: int = 4):
        super().__init__()
        assert d_e % simnorm_v == 0
        self.d_obs = int(d_obs)
        self.d_e = int(d_e)
        self.simnorm_v = int(simnorm_v)
        self.net = _mlp(self.d_obs, [int(hidden), int(hidden)], self.d_e)

    def forward_logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(symlog(obs))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return simnorm(self.forward_logits(obs), self.simnorm_v)


def unimix_probs(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    if unimix > 0.0:
        probs = (1.0 - unimix) * probs + (unimix / logits.shape[-1])
    return probs


def sample_cat_st(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    probs = unimix_probs(logits, unimix=unimix)
    flat = probs.reshape(-1, probs.shape[-1])
    idx = torch.multinomial(flat, num_samples=1).squeeze(-1)
    one_hot = F.one_hot(idx, num_classes=probs.shape[-1]).to(probs.dtype).view_as(probs)
    st = one_hot + (probs - probs.detach())
    return st.reshape(*logits.shape[:-2], logits.shape[-2] * logits.shape[-1])


def cat_kl(p_logits: torch.Tensor, q_logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    p = unimix_probs(p_logits, unimix=unimix).clamp(min=1e-8)
    q = unimix_probs(q_logits, unimix=unimix).clamp(min=1e-8)
    return (p * (p.log() - q.log())).sum(dim=(-2, -1))


def balanced_kl(
    q_logits: torch.Tensor,
    p_logits: torch.Tensor,
    *,
    free_bits: float = 1.0,
    dyn_weight: float = 0.5,
    rep_weight: float = 0.1,
    unimix: float = 0.01,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """DreamerV3 KL balancing (0.5 * kl_dyn + 0.1 * kl_rep) with elementwise free_bits and optional terminal weights."""
    kl_dyn_el = cat_kl(q_logits.detach(), p_logits, unimix=unimix).clamp(min=free_bits)
    kl_rep_el = cat_kl(q_logits, p_logits.detach(), unimix=unimix).clamp(min=free_bits)
    if weights is not None:
        w_sum = weights.sum().clamp(min=1e-6)
        kl_dyn = (kl_dyn_el * weights).sum() / w_sum
        kl_rep = (kl_rep_el * weights).sum() / w_sum
    else:
        kl_dyn = kl_dyn_el.mean()
        kl_rep = kl_rep_el.mean()
    return float(dyn_weight) * kl_dyn + float(rep_weight) * kl_rep


def barlow_twins_loss(u: torch.Tensor, k: torch.Tensor, *, off_weight: float = 0.15) -> torch.Tensor:
    """Dimension-invariant O(1) Barlow Twins (Frobenius-per-dim off-diag) + u_std in [1.0, 2.0] band + u_off."""
    N, D = u.shape
    if N < 4:
        return torch.zeros((), device=u.device, dtype=u.dtype)
    u_std = u.std(dim=0, unbiased=False)
    k_std = k.std(dim=0, unbiased=False)
    u_n = (u - u.mean(dim=0, keepdim=True)) / (u_std.unsqueeze(0) + 1e-4)
    k_n = (k - k.mean(dim=0, keepdim=True)) / (k_std.unsqueeze(0) + 1e-4)
    off_mask = 1.0 - torch.eye(D, device=u.device, dtype=u.dtype)
    denom = float(max(1, D))

    c = (u_n.T @ k_n) / float(N)
    on_diag = (torch.diagonal(c) - 1.0).pow(2).mean()
    off_diag = (c.pow(2) * off_mask).sum() / denom

    c_u = (u_n.T @ u_n) / float(N)
    u_off = (c_u.pow(2) * off_mask).sum() / denom
    var_band = F.relu(1.0 - u_std).mean() + 0.1 * F.relu(u_std - 2.0).mean()
    return on_diag + float(off_weight) * (off_diag + u_off) + 0.5 * var_band


class WorldModel(nn.Module):
    """Decoder-free, SimNorm EMA, EP-IDM + Barlow-Twins grounded multi-step stochastic World Model."""

    def __init__(
        self,
        d_obs: int,
        d_act: int,
        *,
        d_e: int = 32,
        simnorm_v: int = 4,
        d_m: int | None = None,
        d_h: int = 128,
        n_w: int = 16,
        k_w: int = 16,
        rew_bins: int = 101,
        obs_encoder: nn.Module | None = None,
    ):
        super().__init__()
        self.d_obs = int(d_obs)
        self.d_act = int(d_act)
        self.d_e = int(d_e)
        self.simnorm_v = int(simnorm_v)
        assert self.d_e % self.simnorm_v == 0, f"d_e={self.d_e} must be divisible by simnorm_v={self.simnorm_v}"
        self.d_m = 16 if d_m is None else int(d_m)
        self.d_z = self.d_e + self.d_m
        self.d_h = int(d_h)
        self.n_w = int(n_w)
        self.k_w = int(k_w)
        self.d_w = self.n_w * self.k_w

        # Swappable decoder-free SimNorm encoder + EMA target copy (strictly NO obs_dec!)
        self.obs_encoder: nn.Module = (
            obs_encoder
            if obs_encoder is not None
            else MLPObsEncoder(self.d_obs, d_e=self.d_e, hidden=self.d_h, simnorm_v=self.simnorm_v)
        )
        self.enc_ema: nn.Module = copy.deepcopy(self.obs_encoder)
        for p in self.enc_ema.parameters():
            p.requires_grad_(False)
        self.enc_ema.eval()

        # Recurrent belief core (preserves POMDP belief m_t)
        self.gru = nn.GRUCell(self.d_e + self.d_act, self.d_h)
        self.m_proj = nn.Linear(self.d_h, self.d_m)
        with torch.no_grad():
            self.m_proj.weight.mul_(0.1)
            self.m_proj.bias.zero_()

        # Belief-factored stochastic dynamics on SimNorm manifold
        self.dyn_mlp = _mlp(self.d_z + self.d_act, [self.d_h, self.d_h], self.d_h, final_ln=True)
        self.prior = _mlp(self.d_h, [self.d_h], self.d_w)
        self.post = _mlp(self.d_h + self.d_e, [self.d_h], self.d_w)
        self.pred_head = _mlp(self.d_h + self.d_w, [self.d_h], self.d_e)
        nn.init.normal_(self.pred_head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.pred_head[-1].bias)

        # Decoder-free grounding heads (strictly inside WM training, 100% CNN-pixel swappable):
        # 1. Endpoint Inverse Dynamics (EP-IDM k=1 and k=4)
        self.idm1_head = _mlp(2 * self.d_e, [self.d_h], self.d_act)
        self.idm4_head = _mlp(2 * self.d_e, [self.d_h], 4 * self.d_act)
        # 2. Internal Barlow Twins projector: Proj(h_t) -> R^{d_e} (uses GRU state h_t, NOT z=[e,m], avoiding identity shortcut)
        self.bt_proj = _mlp(self.d_h, [self.d_h], self.d_e)
        # 3. Auxiliary SymlogTwoHot value head on e_t ONLY (keeps m_t free of policy-ID action memorization!)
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
        for p in self.enc_ema.parameters():
            p.requires_grad_(False)
        self.enc_ema.eval()

    @torch.no_grad()
    def sync_ema(self, tau: float = 0.99) -> None:
        for po, pe in zip(self.obs_encoder.parameters(), self.enc_ema.parameters()):
            pe.data.mul_(tau).add_(po.data, alpha=1.0 - tau)
        for bo, be in zip(self.obs_encoder.buffers(), self.enc_ema.buffers()):
            be.data.copy_(bo.data)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def encode_obs_logits(self, obs: torch.Tensor) -> torch.Tensor:
        """Return pre-SimNorm encoder logits for Barlow Twins decorrelation (falls back cleanly for custom encoders)."""
        if hasattr(self.obs_encoder, "forward_logits"):
            return self.obs_encoder.forward_logits(obs)
        return torch.log(self.obs_encoder(obs).clamp(min=1e-4))

    def encode_obs(self, obs: torch.Tensor, *, use_ema: bool = True) -> torch.Tensor:
        """Encode observations -> SimNorm latent e_t in simplex^G (decoder-free)."""
        enc = self.enc_ema if use_ema else self.obs_encoder
        return enc(obs)

    def pred_e(self, e_cur: torch.Tensor, d_cur: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Residual prediction on the SimNorm manifold: SimNorm(log(e_cur) + delta)."""
        delta = self.pred_head(torch.cat([d_cur, w], dim=-1))
        return simnorm(torch.log(e_cur.clamp(min=1e-4)) + delta, self.simnorm_v)

    def step_belief(
        self,
        obs_t: torch.Tensor,
        a_prev: torch.Tensor,
        h_prev: torch.Tensor,
        *,
        is_first: bool = False,
        use_ema: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single online belief step: (o_t, a_{t-1}, h_{t-1}) -> (z_t, h_t, e_t)."""
        e_t = self.encode_obs(obs_t, use_ema=use_ema)
        if is_first:
            h_in = torch.zeros_like(h_prev)
            a_in = torch.zeros_like(a_prev)
        else:
            h_in = h_prev
            a_in = a_prev
        h_t = self.gru(torch.cat([e_t, a_in], dim=-1), h_in)
        m_t = torch.tanh(self.m_proj(h_t))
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
        """Deterministic belief rollout over [B, T, d_obs] -> (z, h, e, m)."""
        B, T, _ = obs.shape
        device, dtype = obs.device, obs.dtype
        e = self.encode_obs(obs, use_ema=use_ema)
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
            h_cur = self.gru(torch.cat([e[:, t], a_prev], dim=-1), h_prev)
            m_t = torch.tanh(self.m_proj(h_cur))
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stochastic prior imagination step: (e_t, h_t, a_t) -> (e_hat_{t+1}, h_{t+1}, z_hat_{t+1}, r_hat, c_hat).

        Detaches `a_t` at the belief GRU input port so first-order gradients flow strictly through
        predicted physics `dyn_mlp -> pred_e -> e_next` and `rew_head`, never via an action-in-`m_next` shortcut!
        """
        m_t = torch.tanh(self.m_proj(h_t))
        d_t = self.dyn_mlp(torch.cat([e_t, m_t, a_t], dim=-1))
        p_logits = self.prior(d_t).view(h_t.shape[0], self.n_w, self.k_w)
        w_next = sample_cat_st(p_logits, unimix=0.01)
        e_next = self.pred_e(e_t, d_t, w_next)
        h_next = self.gru(torch.cat([e_next, a_t.detach()], dim=-1), h_t)
        m_next = torch.tanh(self.m_proj(h_next))
        z_next = torch.cat([e_next, m_next], dim=-1)
        rh_in = torch.cat([e_next, d_t], dim=-1)
        r_hat = self.rew_twohot.decode(self.rew_head(rh_in))
        c_hat = torch.sigmoid(self.cont_head(rh_in)).squeeze(-1)
        return e_next, h_next, z_next, r_hat, c_hat


def _terminal_balance_weights(c_tgt: torch.Tensor, max_neg_w: float = 10.0) -> torch.Tensor:
    """Scale-free, env-agnostic terminal weighting (cap 10x) using continuation c_tgt < 0.5."""
    n_neg = (c_tgt < 0.5).sum()
    if int(n_neg.item()) > 0:
        n_pos = (c_tgt >= 0.5).sum().to(c_tgt.dtype)
        neg_w = (n_pos / n_neg.to(c_tgt.dtype).clamp(min=1.0)).clamp(1.0, float(max_neg_w))
        return torch.where(c_tgt < 0.5, neg_w, torch.ones_like(c_tgt))
    return torch.ones_like(c_tgt)


def compute_world_model_loss(
    wm: WorldModel,
    batch: SequenceBatch,
    *,
    train_horizon: int = 4,
    gamma_wm: float = 0.8,
    l_coord_weight: float = 0.1,
    lambda_idm: float = 1.0,
    lambda_bt: float = 1.0,
    lambda_val_aux: float = 0.5,
    v_targets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Decoder-free SimNorm EMA multi-step WorldModel loss:
      - O(1)-scaled group-wise simplex KL dynamics over k=1..H_train + balanced_kl
      - Exact k=1 SymlogTwoHot rew_head + balanced cont_head (zero k=2..4 touchdown timing blur)
      - EP-IDM (k=1 and k=4) preserving unstable/controllable modes
      - Internal Barlow Twins L_BT(e_t, Proj(z_t)) preserving rank & sparse contacts
      - Optional auxiliary two-hot value head val_aux + l_coord EMA anchor
    """
    z, h, e, m = wm.encode_sequence(batch.obs, batch.act, batch.is_first, use_ema=False)
    with torch.no_grad():
        e_ema = wm.encode_obs(batch.obs, use_ema=True)

    B, T, _ = batch.obs.shape
    H_tr = max(1, min(int(train_horizon), max(1, T - 1)))

    l_coord = simplex_kl(e_ema, e).mean()
    l_m_reg = 0.05 * m.pow(2).sum(dim=-1).mean()
    zero = torch.zeros((), device=z.device, dtype=z.dtype)

    # GRU cold-start warmup mask: exclude mid-episode t < 4 steps unless an episode reset occurred in the slice
    has_reset = batch.is_first.cumsum(dim=1) > 0.5
    t_idx_seq = torch.arange(T, device=z.device).unsqueeze(0)
    belief_warm = (t_idx_seq >= 4) | has_reset  # [B, T]

    # 1. R2-Dreamer Internal Barlow Twins L_BT(e_logits, Proj(h_t)) + u_std in [1,2] band + u_off
    if lambda_bt > 0.0:
        e_logits_all = wm.encode_obs_logits(batch.obs)
        if int(belief_warm.sum().item()) >= 4:
            e_logits = e_logits_all[belief_warm]
            k_flat = wm.bt_proj(h[belief_warm])
        else:
            e_logits = e_logits_all.reshape(-1, wm.d_e)
            k_flat = wm.bt_proj(h.reshape(-1, wm.d_h))
        l_bt = barlow_twins_loss(e_logits, k_flat)
    else:
        l_bt = zero

    # 2. Auxiliary Two-Hot Value Head on e_t ONLY (keeps m_t free of policy-ID action memorization!)
    if lambda_val_aux > 0.0:
        val_tgt = v_targets if v_targets is not None else batch.rtg
        val_mask = batch.is_valid_act > 0.5
        if val_mask.any():
            v_logits = wm.val_aux_head(e[val_mask])
            l_val_aux = wm.rew_twohot.loss(v_logits, val_tgt[val_mask]).mean()
        else:
            l_val_aux = zero
    else:
        l_val_aux = zero

    if T <= 1:
        total = l_coord_weight * l_coord + lambda_bt * l_bt + lambda_val_aux * l_val_aux + l_m_reg
        return total, {
            "loss": float(total.item()), "l_dyn": 0.0, "l_kl": 0.0, "raw_kl": 0.0,
            "e_mse_post": 0.0, "e_mse_prior": 0.0, "e_mse_open": 0.0,
            "l_rew": 0.0, "l_cont": 0.0, "l_idm": 0.0, "l_bt": float(l_bt.item()),
            "l_val_aux": float(l_val_aux.item()), "l_coord": float(l_coord.item()),
            "l_m_reg": float(l_m_reg.item()), "m_rms": float(m.detach().pow(2).mean().sqrt().item()),
        }

    # 3. EP-IDM (k=1 and k=4): provably preserves unstable/controllable modes in e_t
    if lambda_idm > 0.0:
        valid_1 = (1.0 - batch.is_first[:, 1:]) > 0.5
        if valid_1.any():
            idm1_in = torch.cat([e[:, :-1][valid_1], e[:, 1:][valid_1]], dim=-1)
            a1_pred = torch.tanh(wm.idm1_head(idm1_in))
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
                idm4_in = torch.cat([e[:, :-4][valid_4], e[:, 4:][valid_4]], dim=-1)
                a4_tgt = torch.cat(
                    [
                        batch.act[:, 0 : T - 4][valid_4],
                        batch.act[:, 1 : T - 3][valid_4],
                        batch.act[:, 2 : T - 2][valid_4],
                        batch.act[:, 3 : T - 1][valid_4],
                    ],
                    dim=-1,
                )
                a4_pred = torch.tanh(wm.idm4_head(idm4_in))
                l_idm4 = F.mse_loss(a4_pred, a4_tgt)
            else:
                l_idm4 = zero
        else:
            l_idm4 = zero
        l_idm = 0.5 * (l_idm1 + l_idm4)
    else:
        l_idm = zero

    # 4. Multi-step latent consistency (k=1 post, k=2..H_tr prior) + terminal-weighted DreamerV3 KL + dual k=1 rew/cont
    e_cur = e[:, :-1]
    h_cur = h[:, :-1]
    alive_base = (1.0 - batch.is_first[:, 1:]) > 0.5
    alive_warm = alive_base & belief_warm[:, :-1]
    alive = alive_warm if alive_warm.any() else alive_base

    dyn_acc = zero
    kl_acc = zero
    l_rew = zero
    l_cont = zero
    w_sum = 0.0

    raw_kl_1 = 0.0
    e_mse_post_1 = 0.0
    e_mse_prior_1 = 0.0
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
        e_live_k = e[:, k:T]      # live online e_{t+k} -> sends terminal/dynamics grads to obs_encoder(obs[L])!
        e_tgt_k = e_ema[:, k:T]   # stop-grad EMA JEPA target

        m_cur = torch.tanh(wm.m_proj(h_cur))
        d_cur = wm.dyn_mlp(torch.cat([e_cur, m_cur, act_k], dim=-1))
        p_log = wm.prior(d_cur).view(B, L_k, wm.n_w, wm.k_w)
        q_log = wm.post(torch.cat([d_cur, e_live_k], dim=-1)).view(B, L_k, wm.n_w, wm.k_w)

        w_post = sample_cat_st(q_log, unimix=0.01)
        e_hat_post = wm.pred_e(e_cur.detach(), d_cur, w_post)
        w_prior = sample_cat_st(p_log, unimix=0.01)
        e_hat_prior = wm.pred_e(e_cur.detach(), d_cur, w_prior)

        # k=1: post dynamics keeps stochastic wind sharp + terminal-weighted DreamerV3 KL + dual post/prior rew/cont
        # k>=2: prior dynamics directly anchors open-loop rollout manifold against 5-step drift
        if k == 1:
            rew_1 = batch.rew[:, :-1]
            cont_1 = batch.cont[:, :-1]
            if wm.training:
                wm.rew_twohot.update_range(rew_1[alive])
            c_tgt_1 = cont_1[alive]
            w_term = _terminal_balance_weights(c_tgt_1, max_neg_w=10.0)
            w_term_sum = w_term.sum()

            l_dyn_k = simplex_kl(e_tgt_k, e_hat_post)[alive].mean()
            l_kl_k = balanced_kl(
                q_log[alive], p_log[alive], free_bits=1.0, dyn_weight=0.5, rep_weight=0.1, weights=w_term
            )

            rh_post = torch.cat([e_hat_post, d_cur], dim=-1)
            rh_prior = torch.cat([e_hat_prior, d_cur], dim=-1)
            r_post_loss = (wm.rew_twohot.loss(wm.rew_head(rh_post)[alive], rew_1[alive]) * w_term).sum() / w_term_sum
            r_prior_loss = (wm.rew_twohot.loss(wm.rew_head(rh_prior)[alive], rew_1[alive]) * w_term).sum() / w_term_sum
            l_rew = 0.5 * (r_post_loss + r_prior_loss)

            c_post_logits = wm.cont_head(rh_post).squeeze(-1)[alive]
            c_prior_logits = wm.cont_head(rh_prior).squeeze(-1)[alive]
            c_post_loss = (F.binary_cross_entropy_with_logits(c_post_logits, c_tgt_1, reduction="none") * w_term).sum() / w_term_sum
            c_prior_loss = (F.binary_cross_entropy_with_logits(c_prior_logits, c_tgt_1, reduction="none") * w_term).sum() / w_term_sum
            l_cont = 0.5 * (c_post_loss + c_prior_loss)
        else:
            l_dyn_k = simplex_kl(e_tgt_k, e_hat_prior)[alive].mean()
            l_kl_k = balanced_kl(q_log[alive], p_log[alive], free_bits=1.0, dyn_weight=0.5, rep_weight=0.1)

        wk = float(gamma_wm ** (k - 1))
        dyn_acc = dyn_acc + wk * l_dyn_k
        kl_acc = kl_acc + wk * l_kl_k
        w_sum += wk

        with torch.no_grad():
            mse_pr = float((e_hat_prior - e_tgt_k).pow(2)[alive].mean().item())
            e_mse_open_last = mse_pr
            if k == 1:
                raw_kl_1 = float(cat_kl(q_log[alive], p_log[alive], unimix=0.01).mean().item())
                e_mse_post_1 = float((e_hat_post - e_tgt_k).pow(2)[alive].mean().item())
                e_mse_prior_1 = mse_pr

        if k < H_tr:
            e_cur = e_hat_prior
            h_in_flat = torch.cat([e_cur, act_k], dim=-1).reshape(B * L_k, wm.d_e + wm.d_act)
            h_cur = wm.gru(h_in_flat, h_cur.reshape(B * L_k, wm.d_h)).view(B, L_k, wm.d_h)

    if w_sum > 0.0:
        l_dyn = dyn_acc / w_sum
        l_kl = kl_acc / w_sum
    else:
        l_dyn = l_kl = zero

    total = (
        l_dyn
        + l_kl
        + l_rew
        + 0.5 * l_cont
        + float(lambda_idm) * l_idm
        + float(lambda_bt) * l_bt
        + float(lambda_val_aux) * l_val_aux
        + float(l_coord_weight) * l_coord
        + l_m_reg
    )
    metrics = {
        "loss": float(total.item()),
        "l_dyn": float(l_dyn.item()),
        "l_kl": float(l_kl.item()),
        "raw_kl": raw_kl_1,
        "e_mse_post": e_mse_post_1,
        "e_mse_prior": e_mse_prior_1,
        "e_mse_open": e_mse_open_last,
        "l_rew": float(l_rew.item()),
        "l_cont": float(l_cont.item()),
        "l_idm": float(l_idm.item()),
        "l_bt": float(l_bt.item()),
        "l_val_aux": float(l_val_aux.item()),
        "l_coord": float(l_coord.item()),
        "l_m_reg": float(l_m_reg.item()),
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
    """Read-only diagnostic: terminal rew MAE (prior & exact e_next), cont recall, open-loop e_mse, and e_t R^2/rank."""
    was_train = wm.training
    wm.eval()
    term_rew_errs: list[float] = []
    term_exact_errs: list[float] = []
    term_pred_vals: list[float] = []
    term_true_vals: list[float] = []
    term_cont_hits: list[float] = []
    nonterm_cont_hits: list[float] = []
    ol_mses: list[float] = []
    obs_chunks: list[torch.Tensor] = []
    e_chunks: list[torch.Tensor] = []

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
        p_logits = wm.prior(d_t).view(L, wm.n_w, wm.k_w)
        e_pr = wm.pred_e(e_t, d_t, sample_cat_st(p_logits, unimix=0.01))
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
                ec, hc, _, _, _ = wm.imagine_step(ec, hc, a_t[t0 + k : t0 + k + 1])
            ol_mses.append(float((ec[0] - e_seq[0, t0 + H]).pow(2).mean().item()))

    # Read-only ridge linear probe R^2 (e_t -> obs) & effective rank (zero gradient, diagnostic only)
    e_r2_mean = -1.0
    e_r2_min = -1.0
    e_eff_rank = -1.0
    if obs_chunks:
        Y = torch.cat(obs_chunks, dim=0).numpy()
        E = torch.cat(e_chunks, dim=0).numpy()
        if len(Y) >= 20:
            perm = np.random.default_rng(0).permutation(len(Y))
            Y_s, E_s = Y[perm], E[perm]
            X = np.concatenate([E_s, np.ones((len(E_s), 1), dtype=np.float32)], axis=1)
            n_tr = max(10, int(0.8 * len(X)))
            if n_tr < len(X):
                reg = 1e-3 * np.eye(X.shape[1], dtype=np.float32)
                reg[-1, -1] = 0.0
                W_ls = np.linalg.solve(X[:n_tr].T @ X[:n_tr] + reg, X[:n_tr].T @ Y_s[:n_tr])
                Y_hat = X[n_tr:] @ W_ls
                ss_res = ((Y_s[n_tr:] - Y_hat) ** 2).sum(axis=0)
                ss_tot = ((Y_s[n_tr:] - Y_s[n_tr:].mean(axis=0)) ** 2).sum(axis=0) + 1e-8
                r2_dims = 1.0 - ss_res / ss_tot
                valid_dims = (Y_s[n_tr:].std(axis=0)) > 1e-4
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
