"""Stochastic World-Motor Substrate (W_theta, v1.1):
100% Decoder-Free Decoupled Continuous State e_t + Recurrent Belief m_t + Detached Categorical Dynamics w_{t+1}
+ VICReg + Action-Free IDM-1 / EP-IDM-4 + Val-Aux + FiLM Closed-Loop Motor Executor.
"""

from __future__ import annotations

import copy
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from envs_stoch import SequenceBatch
from popart import PopArtScale, symlog
from strategy_graph import StrategyGraph


def mlp_ln_silu(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    *,
    final_ln: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = int(in_dim)
    for h in hidden_dims:
        layers.append(nn.Linear(cur, int(h)))
        layers.append(nn.LayerNorm(int(h)))
        layers.append(nn.SiLU())
        cur = int(h)
    layers.append(nn.Linear(cur, int(out_dim)))
    if final_ln:
        layers.append(nn.LayerNorm(int(out_dim)))
    return nn.Sequential(*layers)


class UGatedMotorExecutor(nn.Module):
    """Structurally u-gated, action-history-free closed-loop Motor Executor Pi_theta(a_t | e_t, u_t).

    Reads strictly instantaneous e_t = z_t[..., :d_e] (zero a_{t-1} causal confusion possible), while
    all six mean-path linear layers are bias-free so Pi_theta(z_t, 0).a_mu == 0 identically for all z_t.
    """

    def __init__(self, d_z: int, d_e: int, d_u: int, d_hid: int = 128, d_act: int = 2):
        super().__init__()
        self.d_z = int(d_z)
        self.d_e = int(d_e)
        self.d_u = int(d_u)
        self.z_in = nn.Linear(self.d_e, d_hid)
        self.z_norm = nn.LayerNorm(d_hid)
        self.u_gate1 = nn.Linear(self.d_u, d_hid, bias=False)
        self.u_shift1 = nn.Linear(self.d_u, d_hid, bias=False)
        self.u_gate2 = nn.Linear(self.d_u, d_hid, bias=False)
        self.u_shift2 = nn.Linear(self.d_u, d_hid, bias=False)
        self.out_h = nn.Linear(d_hid, d_act, bias=False)
        self.out_u = nn.Linear(self.d_u, d_act, bias=False)
        self.logstd_head = nn.Linear(d_hid + self.d_u, d_act, bias=True)
        nn.init.constant_(self.logstd_head.bias, -0.5)

    def forward(
        self,
        z_t: torch.Tensor,
        u_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_t = z_t[..., : self.d_e]
        h_z = F.silu(self.z_norm(self.z_in(e_t)))
        h1 = F.silu(h_z * torch.tanh(self.u_gate1(u_t)) + self.u_shift1(u_t))
        h2 = h1 + F.silu(h1 * (1.0 + torch.tanh(self.u_gate2(u_t))) + self.u_shift2(u_t))
        a_mu = torch.tanh(self.out_h(h2) + self.out_u(u_t))
        a_logstd = self.logstd_head(torch.cat([h2, u_t], dim=-1)).clamp(-3.0, 1.0)
        return a_mu, a_logstd



def unimix_probs(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    if unimix > 0.0:
        k = logits.shape[-1]
        probs = (1.0 - unimix) * probs + (unimix / k)
    return probs


def sample_cat_st(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    """Straight-through categorical one-hot sample flattened to [..., N_w * K_w]."""
    probs = unimix_probs(logits, unimix=unimix)
    flat_probs = probs.reshape(-1, probs.shape[-1])
    idx = torch.multinomial(flat_probs, num_samples=1).squeeze(-1)
    one_hot = F.one_hot(idx, num_classes=probs.shape[-1]).to(probs.dtype).view_as(probs)
    st = one_hot + (probs - probs.detach())
    return st.reshape(*logits.shape[:-2], logits.shape[-2] * logits.shape[-1])


def cat_kl(p_logits: torch.Tensor, q_logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    """KL(P || Q) summed over (N_w, K_w) categorical variables. Returns shape [*batch]."""
    p = unimix_probs(p_logits, unimix=unimix).clamp(min=1e-8)
    q = unimix_probs(q_logits, unimix=unimix).clamp(min=1e-8)
    return (p * (p.log() - q.log())).sum(dim=(-2, -1))


def sample_cat_st_and_kl(
    q_logits: torch.Tensor,
    p_logits: torch.Tensor,
    unimix: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample w_t ~ q(w_t | h_t, e_t) via ST one-hot and compute physical surprise kappa_t = KL(q || p)."""
    w = sample_cat_st(q_logits, unimix=unimix)
    with torch.no_grad():
        kappa = cat_kl(q_logits, p_logits, unimix=unimix)
    return w, kappa


def balanced_kl(
    q_logits: torch.Tensor,
    p_logits: torch.Tensor,
    *,
    free_bits: float = 1.0,
    dyn_weight: float = 0.8,
    unimix: float = 0.01,
) -> torch.Tensor:
    kl_dyn = cat_kl(q_logits.detach(), p_logits, unimix=unimix).clamp(min=free_bits).mean()
    kl_rep = cat_kl(q_logits, p_logits.detach(), unimix=unimix).clamp(min=free_bits).mean()
    return dyn_weight * kl_dyn + (1.0 - dyn_weight) * kl_rep


def vicreg_var_cov_loss(
    e: torch.Tensor,
    *,
    var_w: float = 1.0,
    cov_w: float = 0.02,
    eps: float = 1e-4,
) -> torch.Tensor:
    """VICReg variance + off-diagonal covariance regularization on unconstrained embeddings [N, D]."""
    N, D = e.shape
    if N <= 1:
        return torch.zeros((), device=e.device, dtype=e.dtype)
    e_centered = e - e.mean(dim=0, keepdim=True)
    std = torch.sqrt(e_centered.var(dim=0, unbiased=False) + eps)
    l_var = F.relu(1.0 - std).mean()
    cov = (e_centered.T @ e_centered) / max(1, N - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    l_cov = off_diag.pow(2).sum() / D
    return var_w * l_var + cov_w * l_cov


def masked_attention_pool(
    query: torch.Tensor,
    feat: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Single-query masked attention pooling over feat [N, L, C] with mask [N, L] in {0, 1}."""
    N, L, C = feat.shape
    q = query.expand(N, -1, -1)  # [N, 1, C]
    scores = torch.einsum("nqc,nlc->nql", q, feat) / math.sqrt(C)  # [N, 1, L]
    valid = mask.unsqueeze(1) > 0.5
    any_valid = valid.any(dim=-1, keepdim=True)
    safe_valid = torch.where(any_valid, valid, torch.ones_like(valid))
    scores = scores.masked_fill(~safe_valid, -1e9)
    attn = F.softmax(scores, dim=-1)
    pooled = torch.einsum("nql,nlc->nqc", attn, feat).squeeze(1)
    return pooled * any_valid.squeeze(1).to(pooled.dtype)


def sample_valid_segment_indices(
    is_first: torch.Tensor,
    *,
    is_valid_act: torch.Tensor | None = None,
    lengths: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    segments_per_row: int = 2,
) -> list[tuple[int, int, int]]:
    """Sample valid (batch_idx, start, length) segments with log-uniform L in `lengths`.

    Masks out any segment `[t, t+L)` where:
      - `is_first[b, t+1 : t+L].any()` (would cross an episode boundary), OR
      - `is_valid_act[b, t : t+L]` has any 0 (would include the dummy `o_terminal` action row).
    """
    B, T = is_first.shape
    is_first_cpu = (is_first.detach().cpu() > 0.5).numpy()
    valid_act_cpu = (is_valid_act.detach().cpu() > 0.5).numpy() if is_valid_act is not None else None

    valid_lengths = [int(L) for L in lengths if int(L) <= T]
    if not valid_lengths:
        valid_lengths = [min(1, T)]

    seg_idx: list[tuple[int, int, int]] = []
    for b in range(B):
        runs: list[tuple[int, int]] = []
        t = 0
        while t < T:
            if valid_act_cpu is not None and not valid_act_cpu[b, t]:
                t += 1
                continue
            start = t
            t += 1
            while t < T:
                if is_first_cpu[b, t]:
                    break
                if valid_act_cpu is not None and not valid_act_cpu[b, t]:
                    break
                t += 1
            if t > start:
                runs.append((start, t))

        if not runs:
            continue

        for _ in range(segments_per_row):
            L = valid_lengths[int(torch.randint(0, len(valid_lengths), (1,)).item())]
            eligible = [(s, e) for (s, e) in runs if (e - s) >= L]
            if eligible:
                rs, re = eligible[int(torch.randint(0, len(eligible), (1,)).item())]
                max_st = re - L
                st = rs if max_st == rs else rs + int(torch.randint(0, max_st - rs + 1, (1,)).item())
                seg_idx.append((b, st, L))
            else:
                rs, re = max(runs, key=lambda r: r[1] - r[0])
                seg_idx.append((b, rs, re - rs))

    return seg_idx


def gather_segments(
    z: torch.Tensor,
    act: torch.Tensor,
    seg_idx: list[tuple[int, int, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather variable-length segments into padded tensors `(z_seg, a_seg, seg_mask)`."""
    device = z.device
    dtype = z.dtype
    N = len(seg_idx)
    if N == 0:
        return (
            torch.zeros(1, 1, z.shape[-1], device=device, dtype=dtype),
            torch.zeros(1, 1, act.shape[-1], device=device, dtype=dtype),
            torch.ones(1, 1, device=device, dtype=dtype),
        )
    L_max = max(L for (_, _, L) in seg_idx)
    z_seg = torch.zeros(N, L_max, z.shape[-1], device=device, dtype=dtype)
    a_seg = torch.zeros(N, L_max, act.shape[-1], device=device, dtype=dtype)
    seg_mask = torch.zeros(N, L_max, device=device, dtype=dtype)
    for i, (b, st, L) in enumerate(seg_idx):
        z_seg[i, :L] = z[b, st : st + L]
        a_seg[i, :L] = act[b, st : st + L]
        seg_mask[i, :L] = 1.0
    return z_seg, a_seg, seg_mask


def per_segment_gaussian_nll(
    a_mu: torch.Tensor,
    a_logstd: torch.Tensor,
    a_target: torch.Tensor,
    seg_mask: torch.Tensor,
) -> torch.Tensor:
    """Equal-weight per-segment Gaussian NLL summed over d_act across variable-length segments [N, L_max, d_act]."""
    inv_var = torch.exp(-2.0 * a_logstd)
    nll_step = 0.5 * ((a_target - a_mu).pow(2) * inv_var + 2.0 * a_logstd + math.log(2.0 * math.pi))
    nll_step = nll_step.sum(dim=-1)  # [N, L_max] summed over d_act
    denom = seg_mask.sum(dim=-1).clamp(min=1.0)
    per_seg = (nll_step * seg_mask).sum(dim=-1) / denom
    return per_seg.mean()


def per_segment_motor_loss(
    a_mu: torch.Tensor,
    a_logstd: torch.Tensor,
    a_target: torch.Tensor,
    seg_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decoupled equal-weight per-segment a_mu MSE and a_logstd variance calibration (Patch 3).

    Prevents heteroscedastic exp(-2 * a_logstd) precision weighting from letting trivial L=1 segments
    drown out L=16..64 closed-loop feedback segments by 50-400x.
    """
    denom = seg_mask.sum(dim=-1).clamp(min=1.0)
    mu_mse_step = (a_target - a_mu).pow(2).sum(dim=-1)  # [N, L_max]
    l_mu = 2.0 * ((mu_mse_step * seg_mask).sum(dim=-1) / denom).mean()

    var = torch.exp(2.0 * a_logstd)
    std_step = 0.5 * ((a_target - a_mu.detach()).pow(2) / var + 2.0 * a_logstd).sum(dim=-1)  # [N, L_max]
    l_std = 0.2 * ((std_step * seg_mask).sum(dim=-1) / denom).mean()
    return l_mu, l_std


class WorldMotorSubstrate(nn.Module):
    """Decoder-free World-Motor Substrate (v1.1.2).

    Geometry:
      - Instantaneous continuous state: e_t = E_theta(symlog(o_t)) [d_e] (VICReg + action-free IDM-1 & EP-IDM-4)
      - Minimal-sufficient belief: h_t = GRU([e_t, a_{t-1}], h_{t-1}) (zeroed at is_first),
        m_t = tanh(m_proj(h_t)) (small-init 0.1x, no LayerNorm, mild L2 bottleneck), z_t = [e_t, m_t]
      - Belief-factored residual stochastic dynamics: dyn_ctx_t = dyn_mlp([e_t, m_t, a_t]),
        p_{t+1} = Prior(dyn_ctx_t), q_{t+1} = Post([dyn_ctx_t, sg(e_{t+1})]),
        e_hat_{t+1} = e_t + Pred([dyn_ctx_t, w_{t+1}]), r_hat & c_hat from [e_{t+1}, dyn_ctx_t]
      - Variable-horizon inverse encoder I_theta + structurally u-gated, action-history-free Pi_theta(e_t, u_t)
    """

    def __init__(
        self,
        d_obs: int,
        d_act: int,
        d_e: int = 16,
        d_h: int = 128,
        n_w: int = 32,
        k_w: int = 16,
        d_z: int = 32,
        d_u: int = 16,
    ):
        super().__init__()
        self.d_obs = int(d_obs)
        self.d_act = int(d_act)
        self.d_e = int(d_e)
        self.d_h = int(d_h)
        self.n_w = int(n_w)
        self.k_w = int(k_w)
        self.d_w = self.n_w * self.k_w
        self.d_z = int(d_z)
        assert self.d_z > self.d_e, f"d_z ({self.d_z}) must exceed d_e ({self.d_e}) for z_t = [e_t, m_t]"
        self.d_m = self.d_z - self.d_e
        self.d_u = int(d_u)

        # Unconstrained encoder embedding e_t (no final LayerNorm -> VICReg-friendly)
        self.encoder = mlp_ln_silu(self.d_obs, [64], self.d_e, final_ln=False)

        # Minimal-sufficient recurrent belief core: h_t = GRU([e_t, a_{t-1}], h_{t-1}), m_t = tanh(m_proj(h_t))
        self.gru = nn.GRUCell(self.d_e + self.d_act, self.d_h)
        self.m_proj = nn.Linear(self.d_h, self.d_m)
        with torch.no_grad():
            self.m_proj.weight.mul_(0.1)
            self.m_proj.bias.zero_()

        # Belief-factored transition context dyn_ctx_t = dyn_mlp([e_t, m_t, a_t]) -> [d_h]
        self.dyn_mlp = mlp_ln_silu(self.d_z + self.d_act, [self.d_h], self.d_h, final_ln=True)

        # Detached categorical stochastic residual dynamics (imagination & physical surprise kappa_t only)
        self.prior = mlp_ln_silu(self.d_h, [256], self.d_w)
        self.post = mlp_ln_silu(self.d_h + self.d_e, [256], self.d_w)
        self.latent_pred = mlp_ln_silu(self.d_h + self.d_w, [128], self.d_e)
        # Small-init on final residual prediction layer so step-0 predictions start near identity e_{t+1} ~ e_t
        nn.init.normal_(self.latent_pred[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.latent_pred[-1].bias)

        # Reward & Continue heads take [e_{t+1}, dyn_ctx_t]
        self.rew_trunk = mlp_ln_silu(self.d_e + self.d_h, [128], 128)
        self.rew_out = nn.Linear(128, 1)
        self.rew_popart = PopArtScale()
        self.cont_head = mlp_ln_silu(self.d_e + self.d_h, [64], 1)
        self.val_aux = mlp_ln_silu(self.d_z, [64], 1)
        self.idm1 = mlp_ln_silu(2 * self.d_e, [128], self.d_act)
        self.ep_idm = mlp_ln_silu(2 * self.d_e, [128], 4 * self.d_act)

        # Variable-horizon Inverse Intent Encoder I_theta (mask-clean two-layer Conv1d)
        self.inv_conv1 = nn.Conv1d(self.d_z + self.d_act, 64, kernel_size=5, padding=2)
        self.inv_conv2 = nn.Conv1d(64, 64, kernel_size=5, padding=2)
        self.inv_pool_q = nn.Parameter(torch.randn(1, 1, 64) * 0.02)
        self.inv_out = nn.Linear(64, 2 * self.d_u)
        # Initialize logstd_u bias below 0 (std ~ 0.22) to prevent early N(0,1) drowning of mu_u
        nn.init.constant_(self.inv_out.bias[self.d_u :], -1.5)

        # Structurally u-gated, action-history-free Closed-Loop Motor Executor Pi_theta(e_t, u_t)
        self.executor_film = UGatedMotorExecutor(
            d_z=self.d_z, d_e=self.d_e, d_u=self.d_u, d_hid=128, d_act=self.d_act
        )

    def encode_sequence(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        is_first: torch.Tensor,
        *,
        compute_dynamics: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """100% deterministic belief rollout z_t = [e_t, m_t] over [B, T, d_obs].

        Returns:
            z:      [B, T, d_z] deterministic belief [e_t, m_t]
            h:      [B, T, d_h] GRU belief states h_t = GRU([e_t, a_{t-1}], h_{t-1}) (prev zeroed at is_first)
            w:      [B, T, d_w] sampled stochastic transition latents (0 at t=0 / is_first == 1)
            kappa:  [B, T]      physical surprise KL(q_t || p_t) (0 at t=0 / is_first == 1)
            e:      [B, T, d_e] unconstrained instantaneous encoder embeddings
            p_logs: [B, T, N_w, K_w] transition prior logits (index t >= 1 predicts t-1 -> t)
            q_logs: [B, T, N_w, K_w] transition posterior logits (from [dyn_ctx_{t-1}, sg(e_t)])
        """
        B, T, _ = obs.shape
        device = obs.device
        dtype = obs.dtype

        e = self.encoder(symlog(obs))  # [B, T, d_e]
        h_cur = torch.zeros(B, self.d_h, device=device, dtype=dtype)
        zero_a = torch.zeros(B, self.d_act, device=device, dtype=dtype)
        hs, ms = [], []

        for t in range(T):
            first_t = is_first[:, t : t + 1].to(dtype)  # [B, 1]
            keep = 1.0 - first_t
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

        h = torch.stack(hs, dim=1)       # [B, T, d_h]
        m = torch.stack(ms, dim=1)       # [B, T, d_m]
        z = torch.cat([e, m], dim=-1)    # [B, T, d_z]

        w = torch.zeros(B, T, self.d_w, device=device, dtype=dtype)
        kappa = torch.zeros(B, T, device=device, dtype=dtype)
        p_logs = torch.zeros(B, T, self.n_w, self.k_w, device=device, dtype=dtype)
        q_logs = torch.zeros(B, T, self.n_w, self.k_w, device=device, dtype=dtype)

        if not compute_dynamics or T <= 1:
            return z, h, w, kappa, e, p_logs, q_logs

        # Vectorized belief-factored dynamics for transitions t -> t+1 (t = 0..T-2)
        dyn_ctx = self.dyn_mlp(torch.cat([e[:, :-1], m[:, :-1], act[:, :-1]], dim=-1))  # [B, T-1, d_h]
        p_step = self.prior(dyn_ctx).view(B, T - 1, self.n_w, self.k_w)
        q_step = self.post(torch.cat([dyn_ctx, e[:, 1:].detach()], dim=-1)).view(B, T - 1, self.n_w, self.k_w)
        w_step, kappa_step = sample_cat_st_and_kl(q_step, p_step, unimix=0.01)

        keep_next = (1.0 - is_first[:, 1:]).to(dtype)
        w = torch.cat([w[:, :1], w_step * keep_next.unsqueeze(-1)], dim=1)
        kappa = torch.cat([kappa[:, :1], kappa_step * keep_next], dim=1)
        p_logs = torch.cat([p_logs[:, :1], p_step], dim=1)
        q_logs = torch.cat([q_logs[:, :1], q_step], dim=1)
        return z, h, w, kappa, e, p_logs, q_logs

    def step_belief(
        self,
        obs_t: torch.Tensor,
        h_prev: torch.Tensor,
        e_prev: torch.Tensor,
        a_prev: torch.Tensor,
        *,
        is_first: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """100% deterministic online belief step matching encode_sequence identically."""
        e_t = self.encoder(symlog(obs_t))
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

    def infer_intent(
        self,
        z_seg: torch.Tensor,
        a_seg: torch.Tensor,
        seg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Infer bounded motor intent `(mu_u, logstd_u)` over masked variable-length segments."""
        mask_c = seg_mask.unsqueeze(1)  # [N, 1, L]
        x = torch.cat([z_seg, a_seg], dim=-1).transpose(1, 2) * mask_c
        x = F.silu(self.inv_conv1(x)) * mask_c
        x = F.silu(self.inv_conv2(x)) * mask_c
        feat = x.transpose(1, 2)  # [N, L, 64]
        pooled = masked_attention_pool(self.inv_pool_q, feat, seg_mask)
        raw_mu, raw_logstd = self.inv_out(pooled).chunk(2, dim=-1)
        mu_u = 4.0 * torch.tanh(raw_mu / 4.0)  # matches StrategyGraph 4 * tanh(U / 4) codomain
        logstd_u = raw_logstd.clamp(-3.0, 1.0)
        return mu_u, logstd_u

    @torch.no_grad()
    def infer_sliding_intents(
        self,
        z_ep: torch.Tensor,
        a_ep: torch.Tensor,
        window_len: int,
        valid_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized forward-window intent inference `[t, min(t + L, T_valid))` for every frame t."""
        T = z_ep.shape[0]
        T_v = T if valid_len is None else min(T, int(valid_len))
        L = max(1, int(window_len))
        device = z_ep.device
        dtype = z_ep.dtype

        if T_v == 0:
            return (
                torch.zeros(T, self.d_u, device=device, dtype=dtype),
                torch.zeros(T, self.d_u, device=device, dtype=dtype),
            )

        z_pad = torch.cat([z_ep[:T_v], torch.zeros(L - 1, self.d_z, device=device, dtype=dtype)], dim=0)
        a_pad = torch.cat([a_ep[:T_v], torch.zeros(L - 1, self.d_act, device=device, dtype=dtype)], dim=0)
        m_pad = torch.cat(
            [torch.ones(T_v, device=device, dtype=dtype), torch.zeros(L - 1, device=device, dtype=dtype)],
            dim=0,
        )

        z_win = z_pad.unfold(0, L, 1).transpose(1, 2).contiguous()
        a_win = a_pad.unfold(0, L, 1).transpose(1, 2).contiguous()
        m_win = m_pad.unfold(0, L, 1).contiguous()

        mu_v, logstd_v = self.infer_intent(z_win, a_win, m_win)
        if T_v < T:
            mu_out = torch.zeros(T, self.d_u, device=device, dtype=dtype)
            logstd_out = torch.zeros(T, self.d_u, device=device, dtype=dtype)
            mu_out[:T_v] = mu_v
            logstd_out[:T_v] = logstd_v
            return mu_out, logstd_out
        return mu_v, logstd_v

    def imagine_step(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        a_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single stochastic prior imagination step from (h_t, e_t, a_t) -> (h_{t+1}, e_hat_{t+1}, z_hat_{t+1}, r_hat, c_hat)."""
        m = torch.tanh(self.m_proj(h))
        dyn_ctx = self.dyn_mlp(torch.cat([e, m, a_t], dim=-1))
        lp = self.prior(dyn_ctx).view(h.shape[0], self.n_w, self.k_w)
        w_next = sample_cat_st(lp, unimix=0.01)
        e_next = e + self.latent_pred(torch.cat([dyn_ctx, w_next], dim=-1))
        h_next = self.gru(torch.cat([e_next, a_t], dim=-1), h)
        m_next = torch.tanh(self.m_proj(h_next))
        z_next = torch.cat([e_next, m_next], dim=-1)
        rh_in = torch.cat([e_next, dyn_ctx], dim=-1)
        r_hat = self.rew_out(self.rew_trunk(rh_in)).squeeze(-1) * self.rew_popart.scale
        c_hat = torch.sigmoid(self.cont_head(rh_in)).squeeze(-1)
        return h_next, e_next, z_next, r_hat, c_hat

    def execute_dist(
        self,
        z_t: torch.Tensor,
        u_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Structurally u-gated, action-history-free closed-loop Motor Executor Pi_theta(e_t, u_t)."""
        return self.executor_film(z_t, u_t)

    def make_ema_copy(self) -> "WorldMotorSubstrate":
        ema = copy.deepcopy(self)
        ema.requires_grad_(False)
        ema.eval()
        return ema


@torch.no_grad()
def soft_update_ema(online: nn.Module, ema: nn.Module, tau: float = 0.995) -> None:
    """Polyak EMA update: p_ema <- tau * p_ema + (1 - tau) * p_online."""
    for p_o, p_e in zip(online.parameters(), ema.parameters()):
        p_e.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)
    for b_o, b_e in zip(online.buffers(), ema.buffers()):
        b_e.data.copy_(b_o.data)


def compute_elite_anchor_nll(
    wm: WorldMotorSubstrate,
    elite_graphs: StrategyGraph,
    obs: torch.Tensor,
    act: torch.Tensor,
    is_first: torch.Tensor,
    is_valid_act: torch.Tensor,
    tau_r: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gentle behavioral anchor keeping active elite graphs faithful as W_theta adapts."""
    z, _, _, _, _, _, _ = wm.encode_sequence(obs, act, is_first, compute_dynamics=False)
    g_det = elite_graphs.detach()
    u_seq, _ = g_det.route_sequence(z, is_first=is_first, tau_r=tau_r)
    a_mu, a_logstd = wm.execute_dist(z, u_seq)
    inv_var = torch.exp(-2.0 * a_logstd)
    nll_step = 0.5 * ((act - a_mu).pow(2) * inv_var + 2.0 * a_logstd + math.log(2.0 * math.pi)).mean(dim=-1)
    denom = is_valid_act.sum(dim=-1).clamp(min=1.0)
    per_elite = (nll_step * is_valid_act).sum(dim=-1) / denom
    return per_elite.mean(), per_elite.detach()


def sync_elite_graph_to_wm(
    wm: WorldMotorSubstrate,
    graph: StrategyGraph,
    obs: torch.Tensor,
    act: torch.Tensor,
    is_first: torch.Tensor,
    is_valid_act: torch.Tensor,
    *,
    n_steps: int = 2,
    lr: float = 3e-2,
    tau_r: float = 0.2,
) -> StrategyGraph:
    """Run `n_steps` (default 2) local Adam sync steps on a drifted elite graph (calling .canonicalize())."""
    was_training = wm.training
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    try:
        with torch.no_grad():
            z, _, _, _, _, _, _ = wm.encode_sequence(obs, act, is_first, compute_dynamics=False)
        g = graph.detach().clone().canonicalize()
        K = nn.Parameter(g.K.clone())
        U = nn.Parameter(g.U.clone())
        E = nn.Parameter(g.E.clone())
        b = nn.Parameter(g.b.clone())
        opt = torch.optim.Adam([K, U, E, b], lr=lr)
        for _ in range(n_steps):
            opt.zero_grad()
            cur = StrategyGraph(K=K, U=U, E=E, b=b)
            u_seq, _ = cur.route_sequence(z, is_first=is_first, tau_r=tau_r)
            a_mu, a_logstd = wm.execute_dist(z, u_seq)
            inv_var = torch.exp(-2.0 * a_logstd)
            nll = 0.5 * ((act - a_mu).pow(2) * inv_var + 2.0 * a_logstd + math.log(2.0 * math.pi)).mean(dim=-1)
            loss = (nll * is_valid_act).sum() / is_valid_act.sum().clamp(min=1.0)
            loss.backward()
            opt.step()
            with torch.no_grad():
                canon = StrategyGraph(K=K.data, U=U.data, E=E.data, b=b.data).canonicalize()
                K.data.copy_(canon.K)
                U.data.copy_(canon.U)
                E.data.copy_(canon.E)
                b.data.copy_(canon.b)
        synced = StrategyGraph(K=K.detach(), U=U.detach(), E=E.detach(), b=b.detach()).canonicalize()
    finally:
        for p in wm.parameters():
            p.requires_grad_(True)
        if was_training:
            wm.train()
    return synced


def compute_world_motor_loss(
    wm: WorldMotorSubstrate,
    wm_ema: WorldMotorSubstrate,
    batch: SequenceBatch,
    *,
    elite_anchor: tuple[StrategyGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    val_aux_target_critic=None,
    coord_anchor_w: float = 0.1,
    anchor_w: float = 0.2,
    val_aux_w: float = 0.25,
    segment_lengths: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    segments_per_row: int = 2,
    update_popart: bool | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute unified decoder-free World-Motor Substrate v1.1.2 loss L_W and diagnostics."""
    z, h, w, kappa, e, p_log, q_log = wm.encode_sequence(batch.obs, batch.act, batch.is_first)
    m = z[..., wm.d_e :]
    B, T, d_act = batch.act.shape

    # Single deterministic no_grad pass on wm_ema (serves l_coord & val_aux target)
    with torch.no_grad():
        z_ema, _, _, _, e_ema, _, _ = wm_ema.encode_sequence(
            batch.obs, batch.act, batch.is_first, compute_dynamics=False
        )
        m_ema = z_ema[..., wm.d_e :]

    valid_step = (1.0 - batch.is_first[:, 1:]).bool()  # [B, T-1]

    # 1. Belief-Factored Residual Stochastic Dynamics ELBO targeting e_{t+1}.detach() + VICReg + mild m_t bottleneck
    if valid_step.any():
        dyn_ctx = wm.dyn_mlp(torch.cat([e[:, :-1], m[:, :-1], batch.act[:, :-1]], dim=-1))  # [B, T-1, d_h]
        e_curr_det = e[:, :-1].detach()
        e_next_det = e[:, 1:].detach()
        e_hat_next = e_curr_det + wm.latent_pred(torch.cat([dyn_ctx, w[:, 1:]], dim=-1))  # [B, T-1, d_e]
        l_elbo_pred = 0.5 * (e_hat_next - e_next_det).pow(2).sum(dim=-1)[valid_step].mean()
        l_kl_wm = balanced_kl(q_log[:, 1:][valid_step], p_log[:, 1:][valid_step], free_bits=1.0, dyn_weight=0.8)
        raw_kl = float(cat_kl(q_log[:, 1:][valid_step], p_log[:, 1:][valid_step], unimix=0.01).mean().item())
        with torch.no_grad():
            e_mse_post = float((e_hat_next - e_next_det).pow(2)[valid_step].mean().item())
            w_prior = sample_cat_st(p_log[:, 1:], unimix=0.01)
            e_hat_prior = e_curr_det + wm.latent_pred(torch.cat([dyn_ctx, w_prior], dim=-1))
            e_mse_prior = float((e_hat_prior - e_next_det).pow(2)[valid_step].mean().item())
    else:
        dyn_ctx = None
        l_elbo_pred = torch.zeros((), device=z.device, dtype=z.dtype)
        l_kl_wm = torch.zeros((), device=z.device, dtype=z.dtype)
        raw_kl = 0.0
        e_mse_post = 0.0
        e_mse_prior = 0.0

    e_flat = e.reshape(-1, e.shape[-1])
    l_vicreg = vicreg_var_cov_loss(e_flat, var_w=1.0, cov_w=0.02)
    l_m_reg = 0.005 * m.pow(2).sum(dim=-1).mean()

    # 2. Boundary-masked Plain PopArt MSE Reward + Unweighted Continue BCE on cat([e_{t+1}, dyn_ctx_t])
    do_popart = wm.training if update_popart is None else bool(update_popart)
    if valid_step.any() and dyn_ctx is not None:
        rew_targets = batch.rew[:, :-1][valid_step]
        if do_popart:
            s_rew = wm.rew_popart.update(
                rew_targets,
                [wm.rew_out, wm_ema.rew_out],
                sync_peers=[wm_ema.rew_popart],
            )
        else:
            s_rew = float(wm.rew_popart.scale.item())
        rh_in = torch.cat([e[:, 1:], dyn_ctx], dim=-1)
        r_pred_norm = wm.rew_out(wm.rew_trunk(rh_in)).squeeze(-1)
        l_rew = F.mse_loss(r_pred_norm[valid_step], rew_targets / s_rew)
        l_cont = F.binary_cross_entropy_with_logits(
            wm.cont_head(rh_in).squeeze(-1)[valid_step],
            batch.cont[:, :-1][valid_step],
        )
    else:
        s_rew = float(wm.rew_popart.scale.item())
        l_rew = torch.zeros((), device=z.device, dtype=z.dtype)
        l_cont = torch.zeros((), device=z.device, dtype=z.dtype)

    # 3. Action-Free Encoder Anchors strictly on raw e_t (closes GRU action shift-register shortcut!)
    # 3a. IDM-1: MLP([e_t, e_{t+1}]) -> a_t (summed over d_act, averaged over valid steps)
    if valid_step.any():
        idm1_pred = wm.idm1(torch.cat([e[:, :-1], e[:, 1:]], dim=-1))
        l_idm1 = 0.5 * (idm1_pred[valid_step] - batch.act[:, :-1][valid_step]).pow(2).sum(dim=-1).mean()
    else:
        l_idm1 = torch.zeros((), device=z.device, dtype=z.dtype)

    # 3b. EP-IDM-4: MLP([e_t, e_{t+4}]) -> a_{t:t+3} (summed over 4*d_act, averaged over valid windows)
    if T > 4:
        act_win = batch.act[:, :-1].unfold(1, 4, 1).transpose(-2, -1).reshape(B, T - 4, 4 * d_act)
        valid_ep = ~batch.is_first[:, 1:].unfold(1, 4, 1).any(dim=-1)
        if valid_ep.any():
            ep_pred = wm.ep_idm(torch.cat([e[:, :-4], e[:, 4:]], dim=-1))
            l_epidm = 0.5 * (ep_pred[valid_ep] - act_win[valid_ep]).pow(2).sum(dim=-1).mean()
            with torch.no_grad():
                mean_act = act_win[valid_ep].mean(dim=0, keepdim=True)
                epidm_baseline = float(
                    (0.5 * (mean_act.expand_as(act_win[valid_ep]) - act_win[valid_ep]).pow(2).sum(dim=-1).mean()).item()
                )
        else:
            l_epidm = torch.zeros((), device=z.device, dtype=z.dtype)
            epidm_baseline = 0.0
    else:
        l_epidm = torch.zeros((), device=z.device, dtype=z.dtype)
        epidm_baseline = 0.0

    # 3c. Value-Aux head predicting sg(V_ref_min_target(z_t) / S_ret) (long-horizon/hazard cues into [e_t, m_t])
    if val_aux_target_critic is not None and val_aux_w > 0.0:
        with torch.no_grad():
            z_flat_ema = z_ema.reshape(-1, wm.d_z)
            _, _, v_min_tgt = val_aux_target_critic.ref_values(
                z_flat_ema, torch.zeros(z_flat_ema.shape[0], wm.d_act, device=z.device, dtype=z.dtype)
            )
            s_ret = val_aux_target_critic.ret_popart.scale.clamp(min=1e-2)
            v_tgt_norm = (v_min_tgt / s_ret).view(B, T)
        v_pred_norm = wm.val_aux(z).squeeze(-1)
        l_val_aux = F.mse_loss(v_pred_norm, v_tgt_norm)
    else:
        l_val_aux = torch.zeros((), device=z.device, dtype=z.dtype)

    # 4. Variable-horizon closed-loop motor loss (z_t detached into I_theta/Pi_theta; decoupled a_mu MSE & a_logstd)
    seg_idx = sample_valid_segment_indices(
        batch.is_first,
        is_valid_act=batch.is_valid_act,
        lengths=segment_lengths,
        segments_per_row=segments_per_row,
    )
    z_seg, a_seg, seg_mask = gather_segments(z.detach(), batch.act, seg_idx)
    mu_u, logstd_u = wm.infer_intent(z_seg, a_seg, seg_mask)
    u_samp = mu_u + torch.exp(logstd_u) * torch.randn_like(mu_u) + 0.05 * torch.randn_like(mu_u)
    a_mu, a_logstd = wm.execute_dist(
        z_seg,
        u_samp.unsqueeze(1).expand(-1, z_seg.shape[1], -1),
    )
    l_motor_mu, l_motor_std = per_segment_motor_loss(a_mu, a_logstd, a_seg, seg_mask)
    l_motor = l_motor_mu + l_motor_std
    l_kl_u = -0.5 * (1.0 + 2.0 * logstd_u - mu_u.pow(2) - (2.0 * logstd_u).exp()).mean()

    # 5. Deterministic feature-summed coordinate anchor on (e, m, mu_u) without double-counting e
    with torch.no_grad():
        z_ema_seg, _, _ = gather_segments(z_ema, batch.act, seg_idx)
        mu_u_ema, _ = wm_ema.infer_intent(z_ema_seg, a_seg, seg_mask)
    l_coord = (
        0.5 * (e - e_ema).pow(2).sum(dim=-1).mean()
        + 0.5 * (m - m_ema).pow(2).sum(dim=-1).mean()
        + 0.5 * (mu_u - mu_u_ema).pow(2).sum(dim=-1).mean()
    )

    if elite_anchor is not None and anchor_w > 0.0:
        el_g, el_obs, el_act, el_first, el_valid = elite_anchor
        l_anchor, _ = compute_elite_anchor_nll(wm, el_g, el_obs, el_act, el_first, el_valid)
    else:
        l_anchor = torch.zeros((), device=z.device, dtype=z.dtype)

    total = (
        l_elbo_pred
        + l_vicreg
        + l_m_reg
        + 0.1 * l_kl_wm
        + l_rew
        + 0.5 * l_cont
        + l_idm1
        + 0.5 * l_epidm
        + val_aux_w * l_val_aux
        + l_motor
        + 1e-3 * l_kl_u
        + coord_anchor_w * l_coord
        + anchor_w * l_anchor
    )

    # Diagnostics: intent controllability & representation health
    with torch.no_grad():
        a_mu_inv, a_ls_inv = wm.execute_dist(z_seg, mu_u.unsqueeze(1).expand(-1, z_seg.shape[1], -1))
        nll_u_inv = float(per_segment_gaussian_nll(a_mu_inv, a_ls_inv, a_seg, seg_mask).item())
        a_mu_zero, a_ls_zero = wm.execute_dist(
            z_seg, torch.zeros_like(mu_u).unsqueeze(1).expand(-1, z_seg.shape[1], -1)
        )
        nll_u_zero = float(per_segment_gaussian_nll(a_mu_zero, a_ls_zero, a_seg, seg_mask).item())

        z_probe = z_seg[:, 0]
        u1 = torch.randn(z_probe.shape[0], wm.d_u, device=z.device)
        u2 = torch.randn(z_probe.shape[0], wm.d_u, device=z.device)
        a1, _ = wm.execute_dist(z_probe, u1)
        a2, _ = wm.execute_dist(z_probe, u2)
        intent_sens = float((a1 - a2).norm(dim=-1).mean().item())

        if z_probe.shape[0] > 1:
            z_shuf = torch.roll(z_probe, shifts=1, dims=0)
            a_s1, _ = wm.execute_dist(z_probe, mu_u)
            a_s2, _ = wm.execute_dist(z_shuf, mu_u)
            pi_state_sens = float((a_s1 - a_s2).norm(dim=-1).mean().item())
        else:
            pi_state_sens = 0.0

        e_c = e_flat - e_flat.mean(dim=0, keepdim=True)
        e_std_mean = float(e_c.std(dim=0, unbiased=False).mean().item())
        cov = (e_c.T @ e_c) / max(1, e_flat.shape[0] - 1)
        e_cov_off = float((cov - torch.diag(torch.diag(cov))).abs().mean().item())

    metrics = {
        "loss": float(total.item()),
        "l_elbo_pred": float(l_elbo_pred.item()),
        "e_mse_post": e_mse_post,
        "e_mse_prior": e_mse_prior,
        "l_vicreg": float(l_vicreg.item()),
        "l_m_reg": float(l_m_reg.item()),
        "l_kl_wm": float(l_kl_wm.item()),
        "raw_kl_wm": raw_kl,
        "l_rew": float(l_rew.item()),
        "l_cont": float(l_cont.item()),
        "l_idm1": float(l_idm1.item()),
        "l_epidm": float(l_epidm.item()),
        "epidm_baseline": epidm_baseline,
        "l_val_aux": float(l_val_aux.item()),
        "l_motor": float(l_motor.item()),
        "l_motor_mu": float(l_motor_mu.item()),
        "l_motor_std": float(l_motor_std.item()),
        "l_kl_u": float(l_kl_u.item()),
        "l_coord": float(l_coord.item()),
        "l_anchor": float(l_anchor.item()),
        "rew_scale": s_rew,
        "nll_u_inv": nll_u_inv,
        "nll_u_zero": nll_u_zero,
        "intent_nll_gain": nll_u_zero - nll_u_inv,
        "intent_action_sens": intent_sens,
        "pi_state_sens": pi_state_sens,
        "e_std_mean": e_std_mean,
        "e_cov_offdiag": e_cov_off,
        "kappa_mean": float(kappa.mean().item()),
    }
    return total, metrics
