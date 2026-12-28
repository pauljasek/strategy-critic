"""Stochastic World-Motor Substrate (W_theta): Variational Latent ELBO RSSM + VICReg + EP-IDM + FiLM Executor."""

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


class FiLMResBlock(nn.Module):
    """Residual block modulated by FiLM scale/shift derived from motor intent u_t."""

    def __init__(self, d_hid: int, d_u: int):
        super().__init__()
        self.ln = nn.LayerNorm(d_hid)
        self.film = nn.Linear(d_u, 2 * d_hid)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.fc1 = nn.Linear(d_hid, d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)

    def forward(self, h: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(u).chunk(2, dim=-1)
        x = self.ln(h) * (1.0 + gamma) + beta
        x = self.fc2(F.silu(self.fc1(F.silu(x))))
        return h + x


class FiLMResMLP(nn.Module):
    """Closed-loop Motor Executor trunk conditioned on belief z_t and intent u_t."""

    def __init__(self, d_z: int, d_u: int, d_hid: int = 128, n_layers: int = 3, d_act: int = 2):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_z + d_u, d_hid), nn.LayerNorm(d_hid), nn.SiLU())
        self.blocks = nn.ModuleList([FiLMResBlock(d_hid, d_u) for _ in range(n_layers)])
        self.out_ln = nn.LayerNorm(d_hid)
        self.mu_head = nn.Linear(d_hid, d_act)
        self.logstd_head = nn.Linear(d_hid, d_act)
        nn.init.constant_(self.logstd_head.bias, -0.5)

    def forward(self, z_t: torch.Tensor, u_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(torch.cat([z_t, u_t], dim=-1))
        for blk in self.blocks:
            h = blk(h, u_t)
        h = self.out_ln(h)
        return self.mu_head(h), self.logstd_head(h)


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
    cov_w: float = 0.04,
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
    # Guarantee at least one valid position to avoid NaN softmax on degenerate empty masks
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
    if is_valid_act is not None:
        valid_act_cpu = (is_valid_act.detach().cpu() > 0.5).numpy()
    else:
        valid_act_cpu = None

    valid_lengths = [int(L) for L in lengths if int(L) <= T]
    if not valid_lengths:
        valid_lengths = [min(1, T)]

    seg_idx: list[tuple[int, int, int]] = []
    for b in range(B):
        # Precompute contiguous valid runs in row b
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
            # Pick a log-uniform length L
            L = valid_lengths[int(torch.randint(0, len(valid_lengths), (1,)).item())]
            # Find runs that can fit L; if none fit, fall back to the longest available run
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
    """Equal-weight per-segment Gaussian NLL across variable-length segments [N, L_max, d_act]."""
    inv_var = torch.exp(-2.0 * a_logstd)
    nll_step = 0.5 * ((a_target - a_mu).pow(2) * inv_var + 2.0 * a_logstd + math.log(2.0 * math.pi))
    nll_step = nll_step.mean(dim=-1)  # [N, L_max]
    denom = seg_mask.sum(dim=-1).clamp(min=1.0)
    per_seg = (nll_step * seg_mask).sum(dim=-1) / denom
    return per_seg.mean()


class WorldMotorSubstrate(nn.Module):
    """Self-supervised, decoder-free stochastic latent model + variable-horizon closed-loop motor executor."""

    def __init__(
        self,
        d_obs: int,
        d_act: int,
        d_e: int = 16,
        d_h: int = 128,
        n_w: int = 32,
        k_w: int = 16,
        d_z: int = 64,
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
        self.d_u = int(d_u)

        # Unconstrained encoder embedding e_t (no final LayerNorm -> VICReg-friendly)
        self.encoder = mlp_ln_silu(d_obs, [64], d_e, final_ln=False)

        # Stochastic Categorical RSSM
        self.gru = nn.GRUCell(self.d_w + d_act, d_h)
        self.prior = mlp_ln_silu(d_h, [256], self.d_w)
        self.post = mlp_ln_silu(d_h + d_e, [256], self.d_w)
        self.belief_proj = nn.Sequential(nn.Linear(d_h + self.d_w, d_z), nn.LayerNorm(d_z))

        # Auxiliary heads: Latent ELBO predictor, PopArt Reward, Continue, 4-step Endpoint IDM
        self.latent_pred = mlp_ln_silu(d_h + self.d_w, [128], d_e)
        self.rew_trunk = mlp_ln_silu(d_z, [128], 128)
        self.rew_out = nn.Linear(128, 1)
        self.rew_popart = PopArtScale()
        self.cont_head = mlp_ln_silu(d_z, [64], 1)
        self.ep_idm = mlp_ln_silu(2 * d_z, [128], 4 * d_act)

        # Variable-horizon Inverse Intent Encoder I_theta (mask-clean two-layer Conv1d)
        self.inv_conv1 = nn.Conv1d(d_z + d_act, 64, kernel_size=5, padding=2)
        self.inv_conv2 = nn.Conv1d(64, 64, kernel_size=5, padding=2)
        self.inv_pool_q = nn.Parameter(torch.randn(1, 1, 64) * 0.02)
        self.inv_out = nn.Linear(64, 2 * d_u)
        # Initialize logstd_u bias below 0 (std ~ 0.22) to prevent early N(0,1) drowning of mu_u / z_t-bypass
        nn.init.constant_(self.inv_out.bias[d_u:], -1.5)

        # Closed-loop FiLM Motor Executor Pi_theta
        self.executor_film = FiLMResMLP(d_z=d_z, d_u=d_u, d_hid=128, n_layers=3, d_act=d_act)
        self.u_skip = nn.Linear(d_u, d_act)

    def encode_sequence(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        is_first: torch.Tensor,
        forced_w: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Unroll RSSM over [B, T, d_obs].

        If `forced_w` is provided (detached one-hot w from online wm), feeds `forced_w` into
        the GRU and `belief_proj` while still computing `q_logs` from `[h, e]` for `l_coord`.
        """
        B, T, _ = obs.shape
        e = self.encoder(symlog(obs))
        h = torch.zeros(B, self.gru.hidden_size, device=obs.device, dtype=obs.dtype)
        w = torch.zeros(B, self.d_w, device=obs.device, dtype=obs.dtype)
        a_prev = torch.zeros(B, act.shape[-1], device=obs.device, dtype=obs.dtype)

        zs, hs, ws, kappas, p_logs, q_logs = [], [], [], [], [], []
        for t in range(T):
            reset = (1.0 - is_first[:, t : t + 1]).to(obs.dtype)
            h = h * reset
            w = w * reset
            a_prev = a_prev * reset
            h = self.gru(torch.cat([w, a_prev], dim=-1), h)
            lp = self.prior(h).view(B, self.n_w, self.k_w)
            lq = self.post(torch.cat([h, e[:, t]], dim=-1)).view(B, self.n_w, self.k_w)
            if forced_w is not None:
                w = forced_w[:, t]
                kappa = torch.zeros(B, device=obs.device, dtype=obs.dtype)
            else:
                w, kappa = sample_cat_st_and_kl(lq, lp, unimix=0.01)
            z = self.belief_proj(torch.cat([h, w], dim=-1))

            zs.append(z)
            hs.append(h)
            ws.append(w)
            kappas.append(kappa)
            p_logs.append(lp)
            q_logs.append(lq)
            a_prev = act[:, t]

        return (
            torch.stack(zs, dim=1),
            torch.stack(hs, dim=1),
            torch.stack(ws, dim=1),
            torch.stack(kappas, dim=1),
            e,
            torch.stack(p_logs, dim=1),
            torch.stack(q_logs, dim=1),
        )

    def step_belief(
        self,
        obs_t: torch.Tensor,
        h_prev: torch.Tensor,
        w_prev: torch.Tensor,
        a_prev: torch.Tensor,
        *,
        deterministic_w: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single online belief update step for environment rollouts."""
        e_t = self.encoder(symlog(obs_t))
        h_t = self.gru(torch.cat([w_prev, a_prev], dim=-1), h_prev)
        lp = self.prior(h_t).view(obs_t.shape[0], self.n_w, self.k_w)
        lq = self.post(torch.cat([h_t, e_t], dim=-1)).view(obs_t.shape[0], self.n_w, self.k_w)
        if deterministic_w:
            probs = unimix_probs(lq, unimix=0.01)
            idx = probs.argmax(dim=-1)
            w_t = F.one_hot(idx, num_classes=self.k_w).to(probs.dtype).reshape(obs_t.shape[0], self.d_w)
            kappa = cat_kl(lq.detach(), lp.detach(), unimix=0.01)
        else:
            w_t, kappa = sample_cat_st_and_kl(lq, lp, unimix=0.01)
        z_t = self.belief_proj(torch.cat([h_t, w_t], dim=-1))
        return z_t, h_t, w_t, kappa

    def infer_intent(
        self,
        z_seg: torch.Tensor,
        a_seg: torch.Tensor,
        seg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Infer bounded motor intent `(mu_u, logstd_u)` over masked variable-length segments."""
        mask_c = seg_mask.unsqueeze(1)  # [N, 1, L]
        x = torch.cat([z_seg, a_seg], dim=-1).transpose(1, 2) * mask_c  # [N, d_z + d_act, L]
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
        """Vectorized forward-window intent inference `[t, min(t + L, T_valid))` for every frame t.

        Args:
            z_ep: [T, d_z] single episode belief sequence
            a_ep: [T, d_act] single episode action sequence
            window_len: L (e.g. 8 for u_local, 32 for u_wide)
            valid_len: number of frames with valid actions (defaults to T)
        Returns:
            mu_u: [T, d_u], logstd_u: [T, d_u]
        """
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

        # Pad the end by (L - 1) zeros so every frame t in [0, T_v) has a length-L window
        z_pad = torch.cat([z_ep[:T_v], torch.zeros(L - 1, self.d_z, device=device, dtype=dtype)], dim=0)
        a_pad = torch.cat([a_ep[:T_v], torch.zeros(L - 1, self.d_act, device=device, dtype=dtype)], dim=0)
        m_pad = torch.cat(
            [torch.ones(T_v, device=device, dtype=dtype), torch.zeros(L - 1, device=device, dtype=dtype)],
            dim=0,
        )

        # Unfold into [T_v, L, dim]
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
        w: torch.Tensor,
        a_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single stochastic prior rollout step."""
        h_next = self.gru(torch.cat([w, a_t], dim=-1), h)
        lp = self.prior(h_next).view(h.shape[0], self.n_w, self.k_w)
        w_next = sample_cat_st(lp, unimix=0.01)
        z_next = self.belief_proj(torch.cat([h_next, w_next], dim=-1))
        r_hat = self.rew_out(self.rew_trunk(z_next)).squeeze(-1) * self.rew_popart.scale
        c_hat = torch.sigmoid(self.cont_head(z_next)).squeeze(-1)
        return h_next, w_next, z_next, r_hat, c_hat

    def execute_dist(
        self,
        z_t: torch.Tensor,
        u_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Closed-loop Motor Executor Pi_theta(a_t | z_t, u_t)."""
        mu_raw, logstd_raw = self.executor_film(z_t, u_t)
        a_mu = torch.tanh(mu_raw + self.u_skip(u_t))
        a_logstd = logstd_raw.clamp(-3.0, 1.0)
        return a_mu, a_logstd

    def make_ema_copy(self) -> "WorldMotorSubstrate":
        ema = copy.deepcopy(self)
        ema.requires_grad_(False)
        ema.eval()
        return ema


@torch.no_grad()
def soft_update_ema(online: nn.Module, ema: nn.Module, tau: float = 0.99) -> None:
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
    """Gentle behavioral anchor keeping active elite graphs faithful as W_theta adapts.

    Args:
        elite_graphs: detached StrategyGraph batch [B_e, M, ...]
        obs, act, is_first, is_valid_act: [B_e, T, ...] real rollouts of those elites.
    Returns:
        (mean_nll scalar, per_elite_nll [B_e])
    """
    z, _, _, _, _, _, _ = wm.encode_sequence(obs, act, is_first)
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
    """Run `n_steps` (default 2) local Adam sync steps on a drifted elite graph (calling .canonicalize_())."""
    was_training = wm.training
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    try:
        with torch.no_grad():
            z, _, _, _, _, _, _ = wm.encode_sequence(obs, act, is_first)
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
    coord_anchor_w: float = 0.02,
    anchor_w: float = 0.1,
    segment_lengths: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    segments_per_row: int = 2,
    update_popart: bool | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute unified World-Motor Substrate loss L_W and rich diagnostics."""
    z, h, w, kappa, e, p_log, q_log = wm.encode_sequence(batch.obs, batch.act, batch.is_first)
    B, T, d_act = batch.act.shape

    # Single no_grad pass on wm_ema using wm's exact detached one-hot w (serves both ELBO target & l_coord)
    with torch.no_grad():
        z_ema, _, _, _, e_ema, _, q_log_ema = wm_ema.encode_sequence(
            batch.obs, batch.act, batch.is_first, forced_w=w.detach()
        )

    # 1. Variational Latent ELBO ([h_t, w_t] -> sg(e_t^EMA)) + VICReg
    e_hat = wm.latent_pred(torch.cat([h, w], dim=-1))
    l_elbo_pred = F.mse_loss(e_hat, e_ema)
    e_flat = e.reshape(-1, e.shape[-1])
    l_vicreg = vicreg_var_cov_loss(e_flat, var_w=1.0, cov_w=0.04)
    l_kl_wm = balanced_kl(q_log, p_log, free_bits=1.0, dyn_weight=0.8)

    # 2. Boundary-masked Plain PopArt MSE Reward + Continue
    valid_step = (1.0 - batch.is_first[:, 1:]).bool()
    do_popart = wm.training if update_popart is None else bool(update_popart)
    if valid_step.any():
        rew_targets = batch.rew[:, :-1][valid_step]
        if do_popart:
            s_rew = wm.rew_popart.update(
                rew_targets,
                [wm.rew_out, wm_ema.rew_out],
                sync_peers=[wm_ema.rew_popart],
            )
        else:
            s_rew = float(wm.rew_popart.scale.item())
        r_pred_norm = wm.rew_out(wm.rew_trunk(z[:, 1:])).squeeze(-1)
        l_rew = F.mse_loss(r_pred_norm[valid_step], rew_targets / s_rew)
        cont_targets = batch.cont[:, :-1][valid_step]
        cont_logits = wm.cont_head(z[:, 1:]).squeeze(-1)[valid_step]
        cont_weights = torch.where(cont_targets < 0.5, 5.0, 1.0)
        l_cont = (F.binary_cross_entropy_with_logits(cont_logits, cont_targets, reduction="none") * cont_weights).mean()
    else:
        s_rew = float(wm.rew_popart.scale.item())
        l_rew = torch.zeros((), device=z.device, dtype=z.dtype)
        l_cont = torch.zeros((), device=z.device, dtype=z.dtype)

    # 3. Fixed Endpoint IDM (k=4) with exact unfold and episode-boundary window mask
    if T > 4:
        act_win = batch.act[:, :-1].unfold(1, 4, 1).transpose(-2, -1).reshape(B, T - 4, 4 * d_act)
        valid_ep = ~batch.is_first[:, 1:].unfold(1, 4, 1).any(dim=-1)
        if valid_ep.any():
            ep_pred = wm.ep_idm(torch.cat([z[:, :-4], z[:, 4:]], dim=-1))
            l_epidm = F.mse_loss(ep_pred[valid_ep], act_win[valid_ep])
            with torch.no_grad():
                mean_act = act_win[valid_ep].mean(dim=0, keepdim=True)
                epidm_baseline = float(F.mse_loss(mean_act.expand_as(act_win[valid_ep]), act_win[valid_ep]).item())
        else:
            l_epidm = torch.zeros((), device=z.device, dtype=z.dtype)
            epidm_baseline = 0.0
    else:
        l_epidm = torch.zeros((), device=z.device, dtype=z.dtype)
        epidm_baseline = 0.0

    # 4. Variable-horizon closed-loop motor NLL (L ~ log-uniform {1..64}, boundary & valid-act masked)
    seg_idx = sample_valid_segment_indices(
        batch.is_first,
        is_valid_act=batch.is_valid_act,
        lengths=segment_lengths,
        segments_per_row=segments_per_row,
    )
    z_seg, a_seg, seg_mask = gather_segments(z, batch.act, seg_idx)
    mu_u, logstd_u = wm.infer_intent(z_seg, a_seg, seg_mask)
    u_samp = mu_u + torch.exp(logstd_u) * torch.randn_like(mu_u) + 0.05 * torch.randn_like(mu_u)
    a_mu, a_logstd = wm.execute_dist(z_seg, u_samp.unsqueeze(1).expand(-1, z_seg.shape[1], -1))
    l_motor = per_segment_gaussian_nll(a_mu, a_logstd, a_seg, seg_mask)
    l_kl_u = -0.5 * (1.0 + 2.0 * logstd_u - mu_u.pow(2) - (2.0 * logstd_u).exp()).mean()

    # 5. Paired one-hot coordinate anchor (anchors obs->w via KL and w->(z, u) via MSE)
    with torch.no_grad():
        z_ema_seg, _, _ = gather_segments(z_ema, batch.act, seg_idx)
        mu_u_ema, _ = wm_ema.infer_intent(z_ema_seg, a_seg, seg_mask)
    l_coord = (
        F.mse_loss(z, z_ema)
        + F.mse_loss(mu_u, mu_u_ema)
        + cat_kl(q_log_ema, q_log, unimix=0.01).mean()
    )

    if elite_anchor is not None:
        el_g, el_obs, el_act, el_first, el_valid = elite_anchor
        l_anchor, _ = compute_elite_anchor_nll(wm, el_g, el_obs, el_act, el_first, el_valid)
    else:
        l_anchor = torch.zeros((), device=z.device, dtype=z.dtype)

    total = (
        l_elbo_pred
        + l_vicreg
        + 0.5 * l_kl_wm
        + l_rew
        + 0.5 * l_cont
        + 0.5 * l_epidm
        + l_motor
        + 1e-3 * l_kl_u
        + coord_anchor_w * l_coord
        + anchor_w * l_anchor
    )

    # Diagnostics: intent controllability (catches z_t-bypass early) & representation health
    with torch.no_grad():
        a_mu_inv, a_ls_inv = wm.execute_dist(z_seg, mu_u.unsqueeze(1).expand(-1, z_seg.shape[1], -1))
        nll_u_inv = float(per_segment_gaussian_nll(a_mu_inv, a_ls_inv, a_seg, seg_mask).item())
        a_mu_zero, a_ls_zero = wm.execute_dist(z_seg, torch.zeros_like(mu_u).unsqueeze(1).expand(-1, z_seg.shape[1], -1))
        nll_u_zero = float(per_segment_gaussian_nll(a_mu_zero, a_ls_zero, a_seg, seg_mask).item())

        z_probe = z_seg[:, 0]
        u1 = torch.randn(z_probe.shape[0], wm.d_u, device=z.device)
        u2 = torch.randn(z_probe.shape[0], wm.d_u, device=z.device)
        a1, _ = wm.execute_dist(z_probe, u1)
        a2, _ = wm.execute_dist(z_probe, u2)
        intent_sens = float((a1 - a2).norm(dim=-1).mean().item())

        e_c = e_flat - e_flat.mean(dim=0, keepdim=True)
        e_std_mean = float(e_c.std(dim=0, unbiased=False).mean().item())
        cov = (e_c.T @ e_c) / max(1, e_flat.shape[0] - 1)
        e_cov_off = float((cov - torch.diag(torch.diag(cov))).abs().mean().item())
        raw_kl = float(cat_kl(q_log, p_log, unimix=0.01).mean().item())

    metrics = {
        "loss": float(total.item()),
        "l_elbo_pred": float(l_elbo_pred.item()),
        "l_vicreg": float(l_vicreg.item()),
        "l_kl_wm": float(l_kl_wm.item()),
        "raw_kl_wm": raw_kl,
        "l_rew": float(l_rew.item()),
        "l_cont": float(l_cont.item()),
        "l_epidm": float(l_epidm.item()),
        "epidm_baseline": epidm_baseline,
        "l_motor": float(l_motor.item()),
        "l_kl_u": float(l_kl_u.item()),
        "l_coord": float(l_coord.item()),
        "l_anchor": float(l_anchor.item()),
        "rew_scale": s_rew,
        "nll_u_inv": nll_u_inv,
        "nll_u_zero": nll_u_zero,
        "intent_nll_gain": nll_u_zero - nll_u_inv,
        "intent_action_sens": intent_sens,
        "e_std_mean": e_std_mean,
        "e_cov_offdiag": e_cov_off,
        "kappa_mean": float(kappa.mean().item()),
    }
    return total, metrics
