"""Behavioral Strategy Critic (v3): Symlog Two-Hot 5-Ensemble V_psi(z), Multi-Step Imagination
Lambda-Returns (H=10..12), Explicit Node/Edge Blame, & Advantage-Weighted Real Consolidation.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from popart import SymlogTwoHot
from strategy_graph import StrategyGraph
from world_motor import WorldModel


class _MLPHead(nn.Module):
    def __init__(self, in_dim: int, hid: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
        )
        self.out = nn.Linear(hid, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.net(x))


class ValueEnsembleCritic(nn.Module):
    """LayerNorm Symlog Two-Hot 5-Ensemble State-Value Critic V_psi(z).

    Replaces PopArt-TQC Q(z, a) + scalar V_zeta to eliminate off-policy OOD action
    overestimation, quantile collapse, and weak |dQ/da|.
    """

    def __init__(
        self,
        d_z: int,
        *,
        d_hid: int = 128,
        n_ens: int = 5,
        num_bins: int = 101,
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.d_hid = int(d_hid)
        self.n_ens = int(n_ens)
        self.twohot = SymlogTwoHot(num_bins=int(num_bins), vmin=-10.0, vmax=10.0)
        self.v_heads = nn.ModuleList([_MLPHead(self.d_z, self.d_hid, self.twohot.num_bins) for _ in range(self.n_ens)])
        for h in self.v_heads:
            nn.init.zeros_(h.out.weight)
            nn.init.zeros_(h.out.bias)
        # Scale-free EMA return range (p95 - p05), DreamerV3 style
        self.register_buffer("ret_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("ret_scale_init", torch.tensor(0, dtype=torch.int64))

    def forward_logits(self, z: torch.Tensor) -> torch.Tensor:
        """Return ensemble logits `[..., N_ens, num_bins]` for any leading shape `[..., d_z]`."""
        return torch.stack([h(z) for h in self.v_heads], dim=-2)

    def v_ensemble(self, z: torch.Tensor) -> torch.Tensor:
        """Return real-valued ensemble predictions `[..., N_ens]`."""
        return self.twohot.decode(self.forward_logits(z))

    def v_mean(self, z: torch.Tensor) -> torch.Tensor:
        return self.v_ensemble(z).mean(dim=-1)

    def v_agg(self, z: torch.Tensor, *, beta_unc: float | torch.Tensor = 0.0) -> torch.Tensor:
        v_ens = self.v_ensemble(z)
        val = v_ens.mean(dim=-1)
        if self.n_ens > 1:
            if isinstance(beta_unc, torch.Tensor):
                b_t = beta_unc.to(device=val.device, dtype=val.dtype)
                while b_t.ndim < val.ndim:
                    b_t = b_t.unsqueeze(-1)
                val = val - b_t * v_ens.std(dim=-1, unbiased=False)
            elif float(beta_unc) != 0.0:
                val = val - float(beta_unc) * v_ens.std(dim=-1, unbiased=False)
        return val

    @torch.no_grad()
    def update_ret_scale(
        self,
        returns: torch.Tensor,
        *,
        decay: float = 0.99,
        sync_target: "ValueEnsembleCritic | None" = None,
    ) -> float:
        """Update scale-free EMA of (p95 - p05) return spread (clamped >= 1.0)."""
        flat = returns.detach().float().reshape(-1)
        if flat.numel() >= 4:
            q05 = float(torch.quantile(flat, 0.05).item())
            q95 = float(torch.quantile(flat, 0.95).item())
            span = max(1.0, q95 - q05)
            if int(self.ret_scale_init.item()) == 0:
                self.ret_scale.fill_(span)
                self.ret_scale_init.fill_(1)
            else:
                new_s = max(1.0, float(decay) * float(self.ret_scale.item()) + (1.0 - float(decay)) * span)
                self.ret_scale.fill_(new_s)
            if sync_target is not None:
                sync_target.ret_scale.copy_(self.ret_scale)
                sync_target.ret_scale_init.copy_(self.ret_scale_init)
        return float(self.ret_scale.item())

    def make_target_copy(self) -> "ValueEnsembleCritic":
        tgt = copy.deepcopy(self)
        tgt.requires_grad_(False)
        tgt.eval()
        return tgt


@torch.no_grad()
def soft_update_target(online: nn.Module, target: nn.Module, tau: float = 0.99) -> None:
    for p_o, p_t in zip(online.parameters(), target.parameters()):
        if p_o.requires_grad:
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)
    for b_o, b_t in zip(online.buffers(), target.buffers()):
        b_t.data.copy_(b_o.data)


def compute_lambda_returns(
    rew: torch.Tensor,
    cont: torch.Tensor,
    v_next: torch.Tensor,
    *,
    is_first_next: torch.Tensor | None = None,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> torch.Tensor:
    """Compute TD(lambda) returns G_t^lambda over [B, L] (differentiable when inputs require grad).

    For real packed sequences, pass `is_first_next = is_first[:, 1:]`: whenever `is_first_next[:, t+1] == 1`,
    step `t+1` crosses an episode boundary so step `t` bootstraps purely from `v_next[:, t]` (zero leakage).
    """
    B, L = rew.shape
    outs: list[torch.Tensor] = [torch.zeros(B, device=rew.device, dtype=rew.dtype)] * L
    g_next = v_next[:, L - 1]
    for t in range(L - 1, -1, -1):
        if t == L - 1:
            boot = v_next[:, t]
        else:
            if is_first_next is not None:
                same_ep = 1.0 - is_first_next[:, t + 1].to(rew.dtype)
                boot = same_ep * ((1.0 - lam) * v_next[:, t] + lam * g_next) + (1.0 - same_ep) * v_next[:, t]
            else:
                boot = (1.0 - lam) * v_next[:, t] + lam * g_next
        g_cur = rew[:, t] + gamma * cont[:, t] * boot
        outs[t] = g_cur
        g_next = g_cur
    return torch.stack(outs, dim=1)


def _apply_m_dropout(z: torch.Tensor, d_e: int | None, m_dropout: float, training: bool) -> torch.Tensor:
    """Zero out the POMDP belief slice m_t on `m_dropout` fraction of rows so V_psi anchors on physical e_t."""
    if (not training) or d_e is None or m_dropout <= 0.0 or d_e <= 0 or d_e >= z.shape[-1]:
        return z
    keep = (torch.rand(z.shape[0], 1, device=z.device) >= float(m_dropout)).to(z.dtype)
    return torch.cat([z[:, :d_e], z[:, d_e:] * keep], dim=-1)


def compute_value_critic_loss(
    critic: ValueEnsembleCritic,
    target_critic: ValueEnsembleCritic,
    z_seq: torch.Tensor,
    rew_seq: torch.Tensor,
    cont_seq: torch.Tensor,
    is_first_seq: torch.Tensor,
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
    warmup: int = 4,
    bootstrap_p: float = 0.8,
    slowreg_weight: float = 1.0,
    d_e: int | None = None,
    m_dropout: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Train 5-ensemble Symlog Two-Hot V_psi(z) via per-head real TD(lambda) + per-head slowreg + m_t dropout."""
    B, T, _ = z_seq.shape
    N_ens = critic.n_ens
    assert T >= 2
    with torch.no_grad():
        v_tgt_ens = target_critic.v_ensemble(z_seq)  # [B, T, N_ens]
        # Vectorize independent per-head Bellman trajectories across [B * N_ens, T-1]
        v_next_flat = v_tgt_ens[:, 1:, :].transpose(1, 2).reshape(B * N_ens, T - 1)
        rew_rep = rew_seq[:, :-1].unsqueeze(1).expand(B, N_ens, T - 1).reshape(B * N_ens, T - 1)
        cont_rep = cont_seq[:, :-1].unsqueeze(1).expand(B, N_ens, T - 1).reshape(B * N_ens, T - 1)
        fir_rep = is_first_seq[:, 1:].unsqueeze(1).expand(B, N_ens, T - 1).reshape(B * N_ens, T - 1)
        g_lam_ens = compute_lambda_returns(
            rew_rep, cont_rep, v_next_flat, is_first_next=fir_rep, gamma=gamma, lam=lam
        ).view(B, N_ens, T - 1).transpose(1, 2)  # [B, T-1, N_ens]

    t0 = min(int(warmup), max(0, T - 2))
    valid = (1.0 - is_first_seq[:, t0 + 1 :]) > 0.5  # [B, T-1-t0]
    z_in = z_seq[:, t0:-1]
    tgt_ens = g_lam_ens[:, t0:, :]       # [B, L, N_ens]
    v_slow_ens = v_tgt_ens[:, t0:-1, :]  # [B, L, N_ens]

    if not valid.any():
        zero = torch.zeros((), device=z_seq.device, dtype=z_seq.dtype, requires_grad=True)
        return zero, tgt_ens.mean(dim=-1).detach(), {
            "l_v": 0.0, "v_mean": 0.0, "v_ens_std": 0.0, "ret_scale": float(critic.ret_scale.item()),
        }

    z_v = z_in[valid]            # [N, d_z]
    tgt_v = tgt_ens[valid]       # [N, N_ens]
    if critic.training:
        critic.twohot.update_range(tgt_v, sync_peers=[target_critic.twohot])
    z_v_drop = _apply_m_dropout(z_v, d_e=d_e, m_dropout=m_dropout, training=critic.training)
    logits = critic.forward_logits(z_v_drop)  # [N, N_ens, num_bins]
    ce_ens = critic.twohot.loss(logits, tgt_v)  # [N, N_ens]

    b_mask = (torch.rand(z_v.shape[0], N_ens, device=z_v.device) < bootstrap_p).to(z_v.dtype)
    zero_rows = b_mask.sum(dim=-1) < 0.5
    if zero_rows.any():
        b_mask[zero_rows, 0] = 1.0
    l_td = (ce_ens * b_mask).sum() / b_mask.sum().clamp(min=1.0)

    if slowreg_weight > 0.0:
        # Per-head slowreg: regularize head k strictly toward its OWN EMA target (preserves bootstrap diversity!)
        v_slow_v = v_slow_ens[valid].detach()  # [N, N_ens]
        ce_slow = critic.twohot.loss(logits, v_slow_v)
        l_slow = (ce_slow * b_mask).sum() / b_mask.sum().clamp(min=1.0)
        l_v = l_td + float(slowreg_weight) * l_slow
    else:
        l_v = l_td

    with torch.no_grad():
        v_pred_ens = critic.twohot.decode(logits)
        v_mean = float(v_pred_ens.mean().item())
        v_std = float(v_pred_ens.std(dim=-1, unbiased=False).mean().item()) if N_ens > 1 else 0.0

    metrics = {
        "l_v": float(l_v.item()),
        "v_mean": v_mean,
        "v_ens_std": v_std,
        "g_lam_mean": float(tgt_v.mean().item()),
        "ret_scale": float(critic.ret_scale.item()),
    }
    return l_v, tgt_v.mean(dim=-1).detach(), metrics


def compute_imagined_value_critic_loss(
    wm: WorldModel,
    critic: ValueEnsembleCritic,
    target_critic: ValueEnsembleCritic,
    policy_graph: StrategyGraph,
    e_starts: torch.Tensor,
    h_starts: torch.Tensor,
    z_starts: torch.Tensor,
    p_starts: torch.Tensor,
    s_starts: torch.Tensor,
    *,
    horizon: int = 10,
    gamma: float = 0.99,
    lam: float = 0.95,
    bootstrap_p: float = 0.8,
    slowreg_weight: float = 1.0,
    m_dropout: float = 0.5,
    tau_r: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """DreamerV3-style on-policy imagined TD(lambda) critic update on the clean active policy (no_grad rollouts).

    Tracks V^{pi_clean}(z) instead of V^{mu_noisy}(z), eliminates train/test latent shift between real z and
    imagined z_hat, and applies m_t modality dropout so V_psi anchors on physical kinematics e_t.
    """
    assert policy_graph.batch_size == 1
    _, M_s, _ = z_starts.shape
    H = max(1, int(horizon))
    N_ens = critic.n_ens

    with torch.no_grad():
        g_rep = policy_graph.detach().expand_batch(M_s)
        e_cur = e_starts[0]
        h_cur = h_starts[0]
        z_cur = z_starts[0]
        p_cur = p_starts[0]
        s_cur = s_starts[0]

        z_list = [z_cur]
        r_list: list[torch.Tensor] = []
        c_list: list[torch.Tensor] = []
        for _ in range(H):
            a_cur, p_cur, s_cur = g_rep.route_step(z_cur, p_cur, s_cur, tau_r=tau_r)
            e_next, h_next, z_next, r_hat, c_hat = wm.imagine_step(e_cur, h_cur, a_cur)
            r_list.append(r_hat)
            c_list.append(c_hat)
            z_list.append(z_next)
            e_cur, h_cur, z_cur = e_next, h_next, z_next

        z_seq = torch.stack(z_list, dim=1)  # [M_s, H+1, d_z]
        r_seq = torch.stack(r_list, dim=1)  # [M_s, H]
        c_seq = torch.stack(c_list, dim=1)  # [M_s, H]

        # Cumulative continuation weights w_0=1, w_h = prod_{j<h} c_j (zeros post-crash hallucinations)
        w_list = [torch.ones(M_s, device=z_seq.device, dtype=z_seq.dtype)]
        for h in range(H - 1):
            w_list.append(w_list[-1] * c_seq[:, h].clamp(0.0, 1.0))
        w_cont = torch.stack(w_list, dim=1)  # [M_s, H]

        v_tgt_ens = target_critic.v_ensemble(z_seq)  # [M_s, H+1, N_ens]
        v_next_flat = v_tgt_ens[:, 1:, :].transpose(1, 2).reshape(M_s * N_ens, H)
        r_rep = r_seq.unsqueeze(1).expand(M_s, N_ens, H).reshape(M_s * N_ens, H)
        c_rep = c_seq.unsqueeze(1).expand(M_s, N_ens, H).reshape(M_s * N_ens, H)
        g_lam_ens = compute_lambda_returns(r_rep, c_rep, v_next_flat, gamma=gamma, lam=lam)
        g_lam_ens = g_lam_ens.view(M_s, N_ens, H).transpose(1, 2)  # [M_s, H, N_ens]

        z_flat = z_seq[:, :-1].reshape(M_s * H, -1)
        tgt_flat = g_lam_ens.reshape(M_s * H, N_ens)
        v_slow_flat = v_tgt_ens[:, :-1, :].reshape(M_s * H, N_ens)
        w_flat = w_cont.reshape(M_s * H, 1)

    z_drop = _apply_m_dropout(z_flat, d_e=wm.d_e, m_dropout=m_dropout, training=critic.training)
    logits = critic.forward_logits(z_drop)  # [M_s*H, N_ens, num_bins]
    ce_ens = critic.twohot.loss(logits, tgt_flat)  # [M_s*H, N_ens]

    b_mask = (torch.rand(z_flat.shape[0], N_ens, device=z_flat.device) < bootstrap_p).to(z_flat.dtype)
    zero_rows = b_mask.sum(dim=-1) < 0.5
    if zero_rows.any():
        b_mask[zero_rows, 0] = 1.0
    bw = b_mask * w_flat
    bw_sum = bw.sum().clamp(min=1e-6)
    l_td = (ce_ens * bw).sum() / bw_sum

    if slowreg_weight > 0.0:
        ce_slow = critic.twohot.loss(logits, v_slow_flat)
        l_slow = (ce_slow * bw).sum() / bw_sum
        l_v = l_td + float(slowreg_weight) * l_slow
    else:
        l_v = l_td

    with torch.no_grad():
        v_pred_ens = critic.twohot.decode(logits)
        v_mean = float(v_pred_ens.mean().item())
        v_std = float(v_pred_ens.std(dim=-1, unbiased=False).mean().item()) if N_ens > 1 else 0.0

    metrics = {
        "l_v": float(l_v.item()),
        "v_mean": v_mean,
        "v_ens_std": v_std,
        "g_lam_mean": float(tgt_flat.mean().item()),
        "ret_scale": float(critic.ret_scale.item()),
    }
    return l_v, tgt_flat.mean(dim=-1).detach(), metrics


def compute_imagination_objective(
    wm: WorldModel,
    critic: ValueEnsembleCritic,
    graphs: StrategyGraph,
    e_starts: torch.Tensor,
    h_starts: torch.Tensor,
    z_starts: torch.Tensor,
    p_starts: torch.Tensor,
    s_starts: torch.Tensor,
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
    horizon: int = 5,
    s_particles: int = 1,
    beta_unc: float | torch.Tensor = 0.25,
    lambda_load: float = 0.01,
    tau_r: float = 0.2,
    actor_grad: str = "fog",
    eta_ent: float = 3e-4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict]:
    """Behavioral Strategy Evaluation + explicit Node/Edge Blame.

    Supports both pathwise FoG (SHAC/PWM, default) and DreamerV3-style imagined REINFORCE
    (`actor_grad="reinforce"`), plus scalar or per-graph `[B]` `beta_unc` (positive LCB or negative UCB).
    Also returns per-graph `j_std [B]` and feature vectors in `metrics` for `StrategyReturnPrior`.
    """
    B, M_s, _ = z_starts.shape
    H = max(1, int(horizon))
    S = max(1, int(s_particles))
    N = B * M_s * S
    M = graphs.m_max
    use_reinforce = (str(actor_grad) == "reinforce") and torch.is_grad_enabled()

    g_rep = graphs.repeat_interleave(M_s * S)
    e_cur = e_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, wm.d_e)
    h_cur = h_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, wm.d_h)
    z_cur = z_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, wm.d_z)
    p_prev = p_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, M)
    s_prev = s_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, graphs.d_s)

    z_list = [z_cur]
    r_list: list[torch.Tensor] = []
    c_list: list[torch.Tensor] = []
    p_list: list[torch.Tensor] = []
    p_prev_list: list[torch.Tensor] = []
    pd_list: list[torch.Tensor] = []
    lp_list: list[torch.Tensor] = []
    ent_list: list[torch.Tensor] = []

    for _ in range(H):
        p_prev_list.append(p_prev)
        if use_reinforce:
            a_cur, p_cur, s_cur, pd_cur, lp_cur, ent_cur = g_rep.route_step_stochastic(
                z_cur, p_prev, s_prev, tau_r=tau_r, return_dense_p=True
            )
            lp_list.append(lp_cur)
            ent_list.append(ent_cur)
            with torch.no_grad():
                e_next, h_next, z_next, r_hat, c_hat = wm.imagine_step(e_cur, h_cur, a_cur.detach())
        else:
            a_cur, p_cur, s_cur, pd_cur = g_rep.route_step(z_cur, p_prev, s_prev, tau_r=tau_r, return_dense_p=True)
            e_next, h_next, z_next, r_hat, c_hat = wm.imagine_step(e_cur, h_cur, a_cur)
        r_list.append(r_hat)
        c_list.append(c_hat)
        p_list.append(p_cur)
        pd_list.append(pd_cur)
        z_list.append(z_next)
        e_cur, h_cur, z_cur, p_prev, s_prev = e_next, h_next, z_next, p_cur, s_cur

    z_all = torch.stack(z_list, dim=1)     # [N, H+1, d_z]
    r_seq = torch.stack(r_list, dim=1)     # [N, H]
    c_seq = torch.stack(c_list, dim=1)     # [N, H]
    p_seq = torch.stack(p_list, dim=1)     # [N, H, M]
    p_prev_seq = torch.stack(p_prev_list, dim=1)  # [N, H, M]
    pd_seq = torch.stack(pd_list, dim=1)   # [N, H, M]

    # Single ensemble pass -> derives both beta-adjusted v_all and per-graph j_std
    v_ens_all = critic.v_ensemble(z_all)   # [N, H+1, N_ens]
    v_mean_all = v_ens_all.mean(dim=-1)    # [N, H+1]
    if critic.n_ens > 1:
        v_std_all = v_ens_all.std(dim=-1, unbiased=False)
        if isinstance(beta_unc, torch.Tensor):
            b_vec = beta_unc.to(device=z_all.device, dtype=z_all.dtype).reshape(-1)
            if b_vec.numel() == 1:
                v_all = v_mean_all - b_vec.view(1, 1) * v_std_all
            else:
                assert b_vec.numel() == B, f"Expected beta_unc len {B}, got {b_vec.numel()}"
                b_exp = b_vec.repeat_interleave(M_s * S).unsqueeze(-1)  # [N, 1]
                v_all = v_mean_all - b_exp * v_std_all
        elif float(beta_unc) != 0.0:
            v_all = v_mean_all - float(beta_unc) * v_std_all
        else:
            v_all = v_mean_all
    else:
        v_all = v_mean_all

    # Detach c_seq in discount chain (stops early-termination exploit when V < 0 while keeping full r_seq/V grads)
    g_lam = compute_lambda_returns(r_seq, c_seq.detach(), v_all[:, 1:], gamma=gamma, lam=lam)  # [N, H]

    # SHAC / PWM pathwise objective: strictly G_0^lambda (r_0 has weight 1.0, zero future-step double-counting!)
    g_traj = g_lam[:, 0].view(B, M_s * S).mean(dim=-1)  # [B]
    ret_s = critic.ret_scale.detach().clamp(min=1.0)
    j_norm = g_traj / ret_s

    p_sparse_bar = p_seq.view(B, M_s * S, H, M).mean(dim=(1, 2))
    p_dense_bar = pd_seq.view(B, M_s * S, H, M).mean(dim=(1, 2))
    l_load = StrategyGraph.load_balance_loss(p_sparse_bar, p_dense_bar)  # [B]

    if use_reinforce:
        lp_seq = torch.stack(lp_list, dim=1)    # [N, H]
        ent_seq = torch.stack(ent_list, dim=1)  # [N, H]
        with torch.no_grad():
            w_list = [torch.ones(N, device=z_all.device, dtype=z_all.dtype)]
            for h_idx in range(H - 1):
                w_list.append(w_list[-1] * c_seq[:, h_idx].clamp(0.0, 1.0))
            w_cont = torch.stack(w_list, dim=1)
            adv_norm = (g_lam - v_all[:, :-1]) / ret_s
        pg_obj = (w_cont * (adv_norm * lp_seq + float(eta_ent) * ent_seq)).sum(dim=1).view(B, M_s * S).mean(dim=-1)
        scores = pg_obj - float(lambda_load) * l_load
    else:
        scores = j_norm - float(lambda_load) * l_load

    # Explicit Per-Node & Per-Edge Blame + Per-Graph j_std & routing diagnostics
    with torch.no_grad():
        N_ens = critic.n_ens
        if N_ens > 1:
            v_next_ens = v_ens_all[:, 1:, :].detach().transpose(1, 2).reshape(N * N_ens, H)
            r_rep = r_seq.detach().unsqueeze(1).expand(N, N_ens, H).reshape(N * N_ens, H)
            c_rep = c_seq.detach().unsqueeze(1).expand(N, N_ens, H).reshape(N * N_ens, H)
            g_ens_0 = compute_lambda_returns(r_rep, c_rep, v_next_ens, gamma=gamma, lam=lam)[:, 0]
            g_ens_b = g_ens_0.view(B, M_s * S, N_ens).mean(dim=1)  # [B, N_ens]
            j_std = g_ens_b.std(dim=-1, unbiased=False)  # [B]
        else:
            j_std = torch.zeros(B, device=z_all.device, dtype=z_all.dtype)

        adv = (g_lam - v_all[:, :-1]).detach().view(B, M_s * S * H)
        p_flat = p_seq.detach().view(B, M_s * S * H, M)
        pp_flat = p_prev_seq.detach().view(B, M_s * S * H, M)
        occ = p_flat.mean(dim=1)
        p_sum = p_flat.sum(dim=1)
        node_blame = (p_flat * adv.unsqueeze(-1)).sum(dim=1) / (p_sum + 1e-6)
        edge_mass = torch.einsum("bti,btj->bij", pp_flat, p_flat)
        edge_blame = torch.einsum("bti,btj,bt->bij", pp_flat, p_flat, adv) / (edge_mass + 1e-6)

        eff_nodes_vec = StrategyGraph.effective_active_nodes(p_sparse_bar.detach())  # [B]
        active_slots_vec = (occ > (0.25 / float(M))).float().sum(dim=-1)  # [B]
        eff_nodes = float(eff_nodes_vec.mean().item())
        active_slots = float(active_slots_vec.mean().item())
        if H > 1:
            act_m = (p_seq.detach() > 0.0).float()
            k_act = act_m.sum(dim=-1).clamp(min=1.0)
            changed = (act_m[:, 1:] - act_m[:, :-1]).abs().sum(dim=-1) * 0.5
            flip_vec = (changed / k_act[:, 1:]).view(B, M_s * S, H - 1).mean(dim=(1, 2))  # [B]
            topk_flip_rate = float(flip_vec.mean().item())
        else:
            flip_vec = torch.zeros(B, device=z_all.device, dtype=z_all.dtype)
            topk_flip_rate = 0.0

    blame = {"occ": occ, "node_blame": node_blame, "edge_blame": edge_blame}
    metrics: dict = {
        "j_mean": float(scores.mean().item()),
        "g_imag_real": float(g_traj.mean().item()),
        "l_load": float(l_load.mean().item()),
        "eff_nodes_imag": eff_nodes,
        "active_slots_imag": active_slots,
        "topk_flip_rate": topk_flip_rate,
        "j_std": j_std,
        "j_imag_vec": g_traj.detach(),
        "j_norm_vec": j_norm.detach(),
        "eff_nodes_vec": eff_nodes_vec,
        "active_slots_vec": active_slots_vec,
        "topk_flip_rate_vec": flip_vec,
    }
    return scores, blame, metrics


def compute_consolidation_loss(
    critic: ValueEnsembleCritic,
    target_critic: ValueEnsembleCritic,
    graphs: StrategyGraph,
    z_seq: torch.Tensor,
    act_seq: torch.Tensor,
    rew_seq: torch.Tensor,
    cont_seq: torch.Tensor,
    is_first_seq: torch.Tensor,
    valid_act_seq: torch.Tensor,
    *,
    ep_ret_seq: torch.Tensor | None = None,
    rtg_seq: torch.Tensor | None = None,
    median_ret: float = -float("inf"),
    positive_adv_only: bool = True,
    adv_thresh: float = 0.25,
    gamma: float = 0.99,
    lam: float = 0.95,
    beta_cons: float = 0.5,
    warmup: int = 4,
    tau_r: float = 0.2,
    adv_clip: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Recalibrated Advantage-Weighted Real Strategy Consolidation (SPEAR / TSIL + SIL MC lower bound).

    Uses `adv = max(g_real, rtg) - V(z)` when full-episode `rtg_seq` is provided so touchdown credit
    propagates all the way from t=0 across long (200+ step) breakthrough episodes!
    """
    B_c, T, _ = z_seq.shape
    B_g = graphs.batch_size
    assert T >= 2

    with torch.no_grad():
        v_tgt = target_critic.v_mean(z_seq)  # [B_c, T]
        g_real = compute_lambda_returns(
            rew_seq[:, :-1],
            cont_seq[:, :-1],
            v_tgt[:, 1:],
            is_first_next=is_first_seq[:, 1:],
            gamma=gamma,
            lam=lam,
        )
        ret_est = torch.maximum(g_real, rtg_seq[:, :-1]) if rtg_seq is not None else g_real
        v_cur = critic.v_mean(z_seq[:, :-1])
        adv = ret_est - v_cur  # [B_c, T-1]
        ret_s = critic.ret_scale.detach().clamp(min=1.0)
        adv_norm = adv / ret_s

        valid_mask = valid_act_seq[:, :-1] * (1.0 - is_first_seq[:, 1:])
        t0 = min(int(warmup), max(0, T - 2))
        if t0 > 0:
            valid_mask = valid_mask.clone()
            valid_mask[:, :t0] = 0.0

        # SPEAR / TSIL recalibration: require episode return >= gate quantile and strong breakthrough advantage
        if ep_ret_seq is not None and math.isfinite(median_ret):
            above_med = (ep_ret_seq[:, :-1] >= float(median_ret)).to(valid_mask.dtype)
            valid_mask = valid_mask * above_med
        if positive_adv_only:
            thresh = max(0.0, float(adv_thresh))
            pos_mask = (adv_norm > thresh).to(valid_mask.dtype)
            valid_mask = valid_mask * pos_mask
            raw_w = torch.exp(((adv_norm - thresh).clamp(min=0.0) / max(float(beta_cons), 1e-3)).clamp(0.0, float(adv_clip)))
        else:
            raw_w = torch.exp((adv_norm / max(float(beta_cons), 1e-3)).clamp(-float(adv_clip), float(adv_clip)))

        w_masked = raw_w * valid_mask
        w_total = w_masked.sum()
        if float(w_total.item()) <= 1e-8:
            zeros = torch.zeros(B_g, device=z_seq.device, dtype=z_seq.dtype)
            return zeros, {"l_cons": 0.0, "cons_pos_adv_frac": 0.0, "cons_w_max": 0.0}
        w_norm = w_masked / w_total  # [B_c, T-1], sums to 1

    # Unroll each graph across the real sequence batch
    if B_g == 1:
        g_exp = graphs.expand_batch(B_c)
        a_pred, _, _ = g_exp.route_sequence(z_seq[:, :-1], is_first=is_first_seq[:, :-1], tau_r=tau_r)
        mse = (a_pred - act_seq[:, :-1]).pow(2).mean(dim=-1)
        l_cons = (w_norm * mse).sum().unsqueeze(0)
    else:
        g_rep = graphs.repeat_interleave(B_c)
        z_rep = z_seq[:, :-1].unsqueeze(0).expand(B_g, -1, -1, -1).reshape(B_g * B_c, T - 1, -1)
        f_rep = is_first_seq[:, :-1].unsqueeze(0).expand(B_g, -1, -1).reshape(B_g * B_c, T - 1)
        a_pred, _, _ = g_rep.route_sequence(z_rep, is_first=f_rep, tau_r=tau_r)
        a_pred = a_pred.view(B_g, B_c, T - 1, -1)
        mse = (a_pred - act_seq[:, :-1].unsqueeze(0)).pow(2).mean(dim=-1)
        l_cons = (w_norm.unsqueeze(0) * mse).sum(dim=(1, 2))

    with torch.no_grad():
        base_valid = (valid_act_seq[:, :-1] * (1.0 - is_first_seq[:, 1:])).sum().clamp(min=1.0).item()
        pos_frac = float(valid_mask.sum().item() / base_valid)
        w_max = float(w_norm.max().item()) if w_norm.numel() else 0.0
    return l_cons, {
        "l_cons": float(l_cons.mean().item()),
        "cons_pos_adv_frac": pos_frac,
        "cons_w_max": w_max,
    }


def _make_graph_params(g: StrategyGraph) -> tuple[list[nn.Parameter], dict[str, torch.Tensor | None]]:
    K = nn.Parameter(g.K.detach().clone())
    U = nn.Parameter(g.U.detach().clone())
    E_out = nn.Parameter(g.E_out.detach().clone())
    E_in = nn.Parameter(g.E_in.detach().clone())
    b = nn.Parameter(g.b.detach().clone())
    params: list[nn.Parameter] = [K, U, E_out, E_in, b]

    if g.mlp_rank > 0:
        A: torch.Tensor = nn.Parameter(g.A.detach().clone())
        B_w: torch.Tensor = nn.Parameter(g.B_w.detach().clone())
        params.extend([A, B_w])
    else:
        A = g.A.detach().clone()
        B_w = g.B_w.detach().clone()

    if g.d_s > 0:
        S_g: torch.Tensor = nn.Parameter(g.S_g.detach().clone())
        S_u: torch.Tensor = nn.Parameter(g.S_u.detach().clone())
        params.extend([S_g, S_u])
    else:
        S_g = g.S_g.detach().clone()
        S_u = g.S_u.detach().clone()

    log_std: torch.Tensor | None = None
    if g.log_std is not None:
        log_std = nn.Parameter(g.log_std.detach().clone())
        params.append(log_std)

    tensors: dict[str, torch.Tensor | None] = {
        "K": K, "U": U, "E_out": E_out, "E_in": E_in, "b": b,
        "A": A, "B_w": B_w, "S_g": S_g, "S_u": S_u, "log_std": log_std,
    }
    return params, tensors


def _canonicalize_params_inplace(t: dict[str, torch.Tensor | None], top_k: int) -> None:
    with torch.no_grad():
        c = StrategyGraph(
            K=t["K"].data, U=t["U"].data, E_out=t["E_out"].data, E_in=t["E_in"].data, b=t["b"].data,  # type: ignore[union-attr]
            A=t["A"].data, B_w=t["B_w"].data, S_g=t["S_g"].data, S_u=t["S_u"].data, top_k=top_k,  # type: ignore[union-attr]
            log_std=t["log_std"].data if t.get("log_std") is not None else None,  # type: ignore[union-attr]
        ).canonicalize()
        for k in ("K", "U", "E_out", "E_in", "b", "A", "B_w", "S_g", "S_u"):
            t[k].data.copy_(getattr(c, k))  # type: ignore[union-attr]
        if t.get("log_std") is not None and c.log_std is not None:
            t["log_std"].data.copy_(c.log_std)  # type: ignore[union-attr]


def optimize_graphs_adam(
    wm: WorldModel,
    critic: ValueEnsembleCritic,
    seed_graphs: StrategyGraph,
    e_starts: torch.Tensor,
    h_starts: torch.Tensor,
    z_starts: torch.Tensor,
    p_starts: torch.Tensor,
    s_starts: torch.Tensor,
    *,
    target_critic: ValueEnsembleCritic | None = None,
    n_steps: int = 12,
    lr: float = 5e-3,
    gamma: float = 0.99,
    lam: float = 0.95,
    horizon: int = 10,
    s_particles: int = 1,
    beta_unc: float | torch.Tensor = 0.0,
    lambda_load: float = 0.01,
    lambda_cons: float = 0.0,
    beta_cons: float = 0.5,
    cons_adv_thresh: float = 0.25,
    tau_r: float = 0.2,
    actor_grad: str = "fog",
    eta_ent: float = 3e-4,
    step_budgets: list[int] | None = None,
    start_sampler=None,
    cons_sampler=None,
) -> tuple[StrategyGraph, torch.Tensor]:
    """Optimize a batch of modular StrategyGraph candidates on J_imag + lambda_cons * L_cons.

    Supports per-candidate `beta_unc [B]` and optional per-candidate `step_budgets` (length B) so
    multi-depth candidates (e.g. T in {4, 12, 24}) are snapshot cleanly in a single batched Adam loop.
    """
    max_steps = max(step_budgets) if step_budgets is not None and len(step_budgets) > 0 else int(n_steps)
    if max_steps <= 0:
        with torch.no_grad():
            sc, _, _ = compute_imagination_objective(
                wm, critic, seed_graphs, e_starts, h_starts, z_starts, p_starts, s_starts,
                gamma=gamma, lam=lam, horizon=horizon, s_particles=s_particles,
                beta_unc=beta_unc, lambda_load=lambda_load, tau_r=tau_r,
                actor_grad=actor_grad, eta_ent=eta_ent,
            )
        return seed_graphs.detach().canonicalize(), sc.detach()

    wm_req = [p.requires_grad for p in wm.parameters()]
    cr_req = [p.requires_grad for p in critic.parameters()]
    for p in wm.parameters():
        p.requires_grad_(False)
    for p in critic.parameters():
        p.requires_grad_(False)
    wm_was_train, cr_was_train = wm.training, critic.training
    wm.eval()
    critic.eval()
    tgt_c = target_critic if target_critic is not None else critic

    try:
        B = seed_graphs.batch_size
        params, tmap = _make_graph_params(seed_graphs)
        opt = torch.optim.Adam(params, lr=lr)
        last_scores = torch.zeros(B, device=seed_graphs.device)
        snapped: list[StrategyGraph | None] = [None] * B
        snapped_scores = torch.zeros(B, device=seed_graphs.device)
        if step_budgets is not None:
            for bi, bud in enumerate(step_budgets):
                if bud <= 0:
                    snapped[bi] = seed_graphs.slice_single(bi).detach().canonicalize()

        for step_idx in range(max_steps):
            opt.zero_grad()
            cur = StrategyGraph(**tmap, top_k=seed_graphs.top_k)  # type: ignore[arg-type]
            if start_sampler is not None and step_idx > 0:
                e_s, h_s, z_s, p_s, s_s = start_sampler(cur.detach())
            else:
                e_s, h_s, z_s, p_s, s_s = e_starts, h_starts, z_starts, p_starts, s_starts
            scores, _, _ = compute_imagination_objective(
                wm, critic, cur, e_s, h_s, z_s, p_s, s_s,
                gamma=gamma, lam=lam, horizon=horizon, s_particles=s_particles,
                beta_unc=beta_unc, lambda_load=lambda_load, tau_r=tau_r,
                actor_grad=actor_grad, eta_ent=eta_ent,
            )
            loss = -scores.sum()
            if cons_sampler is not None and lambda_cons > 0.0:
                cb = cons_sampler()
                cz, ca, cr, cc, cf, cv = cb[:6]
                c_ep = cb[6] if len(cb) > 6 else None
                c_med = float(cb[7]) if len(cb) > 7 else -float("inf")
                c_rtg = cb[8] if len(cb) > 8 else None
                l_cons, _ = compute_consolidation_loss(
                    critic, tgt_c, cur, cz, ca, cr, cc, cf, cv,
                    ep_ret_seq=c_ep, rtg_seq=c_rtg, median_ret=c_med,
                    adv_thresh=cons_adv_thresh, gamma=gamma, lam=lam, beta_cons=beta_cons, tau_r=tau_r,
                )
                loss = loss + float(lambda_cons) * l_cons.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            _canonicalize_params_inplace(tmap, seed_graphs.top_k)
            last_scores = scores.detach()

            if step_budgets is not None:
                done_step = step_idx + 1
                for bi, bud in enumerate(step_budgets):
                    if bud == done_step:
                        cur_snap = StrategyGraph(
                            **{k: (v.detach() if v is not None else None) for k, v in tmap.items()},
                            top_k=seed_graphs.top_k,
                        )
                        snapped[bi] = cur_snap.slice_single(bi).clone().canonicalize()
                        snapped_scores[bi] = last_scores[bi]

        if step_budgets is not None:
            cur_final = StrategyGraph(
                **{k: (v.detach() if v is not None else None) for k, v in tmap.items()},
                top_k=seed_graphs.top_k,
            ).canonicalize()
            out_list = [
                snapped[bi] if snapped[bi] is not None else cur_final.slice_single(bi)
                for bi in range(B)
            ]
            return StrategyGraph.cat(out_list).canonicalize(), snapped_scores

        out = StrategyGraph(
            **{k: (v.detach() if v is not None else None) for k, v in tmap.items()},
            top_k=seed_graphs.top_k,
        ).canonicalize()
        return out, last_scores
    finally:
        for p, r in zip(wm.parameters(), wm_req):
            p.requires_grad_(r)
        for p, r in zip(critic.parameters(), cr_req):
            p.requires_grad_(r)
        if wm_was_train:
            wm.train()
        if cr_was_train:
            critic.train()


class LiveGraphActor:
    """Persistent high-capacity modular StrategyGraph actor trained smoothly on J_imag + L_cons."""

    def __init__(self, init_graph: StrategyGraph, *, lr: float = 2.5e-3):
        assert init_graph.batch_size == 1
        self.lr = float(lr)
        self.top_k = int(init_graph.top_k)
        self._params, self._tmap = _make_graph_params(init_graph.canonicalize())
        self.opt = torch.optim.Adam(self._params, lr=self.lr)

    def graph(self) -> StrategyGraph:
        return StrategyGraph(
            **{k: (v.detach() if v is not None else None) for k, v in self._tmap.items()},
            top_k=self.top_k,
        ).canonicalize()

    @torch.no_grad()
    def sync_from(self, g: StrategyGraph) -> None:
        assert g.batch_size == 1
        gc = g.detach().to(self._tmap["K"].device).canonicalize()  # type: ignore[union-attr]
        for k in ("K", "U", "E_out", "E_in", "b", "A", "B_w", "S_g", "S_u"):
            self._tmap[k].data.copy_(getattr(gc, k))  # type: ignore[union-attr]
        if self._tmap.get("log_std") is not None and gc.log_std is not None:
            self._tmap["log_std"].data.copy_(gc.log_std)  # type: ignore[union-attr]
        self.opt = torch.optim.Adam(self._params, lr=self.lr)

    def update(
        self,
        wm: WorldModel,
        critic: ValueEnsembleCritic,
        target_critic: ValueEnsembleCritic,
        start_sampler,
        *,
        cons_sampler=None,
        n_steps: int = 16,
        gamma: float = 0.99,
        lam: float = 0.95,
        horizon: int = 5,
        s_particles: int = 1,
        beta_unc: float = 0.25,
        lambda_load: float = 0.01,
        lambda_cons: float = 0.15,
        beta_cons: float = 0.5,
        cons_adv_thresh: float = 0.25,
        tau_r: float = 0.2,
        actor_grad: str = "fog",
        eta_ent: float = 3e-4,
    ) -> dict[str, float]:
        wm_req = [p.requires_grad for p in wm.parameters()]
        cr_req = [p.requires_grad for p in critic.parameters()]
        for p in wm.parameters():
            p.requires_grad_(False)
        for p in critic.parameters():
            p.requires_grad_(False)
        wm_was_train, cr_was_train = wm.training, critic.training
        wm.eval()
        critic.eval()

        last_m: dict[str, float] = {
            "j_mean": 0.0, "g_imag_real": 0.0, "l_load": 0.0,
            "l_cons": 0.0, "eff_nodes_imag": 0.0, "topk_flip_rate": 0.0,
        }
        try:
            for _ in range(int(n_steps)):
                cur = StrategyGraph(**self._tmap, top_k=self.top_k)  # type: ignore[arg-type]
                e_s, h_s, z_s, p_s, s_s = start_sampler(cur.detach())
                self.opt.zero_grad()
                scores, _, m_imag = compute_imagination_objective(
                    wm, critic, cur, e_s, h_s, z_s, p_s, s_s,
                    gamma=gamma, lam=lam, horizon=horizon, s_particles=s_particles,
                    beta_unc=beta_unc, lambda_load=lambda_load, tau_r=tau_r,
                    actor_grad=actor_grad, eta_ent=eta_ent,
                )
                loss = -scores.mean()
                m_cons = {"l_cons": 0.0, "cons_pos_adv_frac": 0.0}
                if cons_sampler is not None and lambda_cons > 0.0:
                    cb = cons_sampler()
                    cz, ca, cr, cc, cf, cv = cb[:6]
                    c_ep = cb[6] if len(cb) > 6 else None
                    c_med = float(cb[7]) if len(cb) > 7 else -float("inf")
                    c_rtg = cb[8] if len(cb) > 8 else None
                    l_cons, m_cons = compute_consolidation_loss(
                        critic, target_critic, cur, cz, ca, cr, cc, cf, cv,
                        ep_ret_seq=c_ep, rtg_seq=c_rtg, median_ret=c_med,
                        adv_thresh=cons_adv_thresh, gamma=gamma, lam=lam, beta_cons=beta_cons, tau_r=tau_r,
                    )
                    loss = loss + float(lambda_cons) * l_cons.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._params, 5.0)
                self.opt.step()
                _canonicalize_params_inplace(self._tmap, self.top_k)
                last_m = {
                    k: v for k, v in m_imag.items() if isinstance(v, (int, float))
                }
                last_m.update(m_cons)
        finally:
            for p, r in zip(wm.parameters(), wm_req):
                p.requires_grad_(r)
            for p, r in zip(critic.parameters(), cr_req):
                p.requires_grad_(r)
            if wm_was_train:
                wm.train()
            if cr_was_train:
                critic.train()
        return last_m

    def state_dict(self) -> dict:
        return {
            "graph": self.graph().state_dict(),
            "opt": self.opt.state_dict(),
            "lr": self.lr,
            "top_k": self.top_k,
        }

    def load_state_dict(self, d: dict) -> None:
        g = StrategyGraph.from_state_dict(d["graph"], device=self._tmap["K"].device)  # type: ignore[union-attr]
        self.sync_from(g)
        self.opt.load_state_dict(d["opt"])


# ---------------------------------------------------------------------------
# Strategy Critic v3.1: Standalone StrategyReturnPrior & Calibrated Thompson Allocation
# ---------------------------------------------------------------------------

PRIOR_FEAT_DIM = 9


@torch.no_grad()
def extract_strategy_features(
    graphs: StrategyGraph,
    imag_metrics: dict,
    ret_scale: float,
    brief_beta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build permutation-invariant `[B, 9]` strategy descriptor for `StrategyReturnPrior`.

    Features:
      [j_imag_norm, j_std_norm, eff_nodes / M, active_slots / M, topk_flip_rate,
       U_rms, Bw_rms, E_rms, brief_beta]
    """
    B = graphs.batch_size
    M = float(max(1, graphs.m_max))
    dev, dt = graphs.device, graphs.dtype
    rs = max(float(ret_scale), 1.0)

    j_imag_norm = (imag_metrics["j_imag_vec"].to(device=dev, dtype=dt) / rs).clamp(-10.0, 10.0)
    j_std_norm = (imag_metrics["j_std"].to(device=dev, dtype=dt) / rs).clamp(0.0, 10.0)
    eff_frac = (imag_metrics["eff_nodes_vec"].to(device=dev, dtype=dt) / M).clamp(0.0, 1.0)
    act_frac = (imag_metrics["active_slots_vec"].to(device=dev, dtype=dt) / M).clamp(0.0, 1.0)
    flip_rate = imag_metrics["topk_flip_rate_vec"].to(device=dev, dtype=dt).clamp(0.0, 1.0)

    u_rms = graphs.U.pow(2).mean(dim=(-2, -1)).add(1e-8).sqrt()
    if graphs.mlp_rank > 0:
        bw_rms = graphs.B_w.pow(2).mean(dim=(-3, -2, -1)).add(1e-8).sqrt()
    else:
        bw_rms = torch.zeros(B, device=dev, dtype=dt)
    e_rms = (
        0.5 * (graphs.E_out.pow(2).mean(dim=(-2, -1)) + graphs.E_in.pow(2).mean(dim=(-2, -1)))
    ).add(1e-8).sqrt()

    if brief_beta is None:
        b_col = torch.zeros(B, device=dev, dtype=dt)
    else:
        b_col = brief_beta.to(device=dev, dtype=dt).reshape(B)

    return torch.stack(
        [j_imag_norm, j_std_norm, eff_frac, act_frac, flip_rate, u_rms, bw_rms, e_rms, b_col],
        dim=-1,
    )


class StrategyReturnPrior(nn.Module):
    """Standalone 5-head ensemble (+ frozen randomized priors) predicting buffer-standardized return.

    Works identically in `adam_only` and `architect_only`. Tracks empirical out-of-sample squared error
    `sigma_cal_sq` (init 1.0, EMA decay 0.95) so calibrated Thompson allocation never lets an untrained
    prior override real rollouts at cold start.
    """

    def __init__(
        self,
        in_dim: int = PRIOR_FEAT_DIM,
        *,
        hid: int = 64,
        n_ens: int = 5,
        prior_scale: float = 0.25,
        cal_decay: float = 0.95,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hid = int(hid)
        self.n_ens = int(n_ens)
        self.prior_scale = float(prior_scale)
        self.cal_decay = float(cal_decay)

        self.heads = nn.ModuleList([_MLPHead(self.in_dim, self.hid, 1) for _ in range(self.n_ens)])
        for h in self.heads:
            nn.init.zeros_(h.out.weight)
            nn.init.zeros_(h.out.bias)

        self.frozen_priors = nn.ModuleList([_MLPHead(self.in_dim, self.hid, 1) for _ in range(self.n_ens)])
        for p_net in self.frozen_priors:
            for p in p_net.parameters():
                p.requires_grad_(False)
            p_net.eval()

        self.register_buffer("sigma_cal_sq", torch.tensor(1.0, dtype=torch.float32))

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for h in self.heads for p in h.parameters()]

    def forward_ensemble(self, feats: torch.Tensor) -> torch.Tensor:
        """Predict standardized return `[N, n_ens]`."""
        preds = []
        for h, fp in zip(self.heads, self.frozen_priors):
            with torch.no_grad():
                p_off = fp(feats).squeeze(-1)
            preds.append(h(feats).squeeze(-1) + self.prior_scale * p_off)
        return torch.stack(preds, dim=-1)

    @torch.no_grad()
    def predict_prior(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(mu_0_std [N], var_0_std [N])` where `var_0_std = Var_k(preds) + sigma_cal_sq`."""
        was_train = self.training
        self.eval()
        preds = self.forward_ensemble(feats)
        mu_0 = preds.mean(dim=-1)
        epist_var = preds.var(dim=-1, unbiased=False) if self.n_ens > 1 else torch.zeros_like(mu_0)
        var_0 = epist_var + self.sigma_cal_sq.clamp(min=1e-4)
        if was_train:
            self.train()
        return mu_0, var_0

    @torch.no_grad()
    def update_calibration(self, pred_mu_std: torch.Tensor, realized_tilde_r: torch.Tensor) -> float:
        """Update EMA `sigma_cal_sq` from out-of-sample `(tilde_R - tilde_mu_0)^2` before fitting."""
        if pred_mu_std.numel() == 0:
            return float(self.sigma_cal_sq.item())
        err_sq = float((realized_tilde_r.detach().float() - pred_mu_std.detach().float()).pow(2).mean().item())
        new_val = self.cal_decay * float(self.sigma_cal_sq.item()) + (1.0 - self.cal_decay) * err_sq
        self.sigma_cal_sq.fill_(max(1e-3, min(100.0, new_val)))
        return float(self.sigma_cal_sq.item())

    def compute_loss(
        self,
        feats: torch.Tensor,
        realized_tilde_r: torch.Tensor,
        *,
        bootstrap_p: float = 0.8,
    ) -> torch.Tensor:
        """Bootstrapped Huber loss across all 5 heads on standardized returns."""
        preds = self.forward_ensemble(feats)  # [N, n_ens]
        tgt = realized_tilde_r.reshape(-1, 1).expand_as(preds)
        huber = F.smooth_l1_loss(preds, tgt, reduction="none")
        b_mask = (torch.rand_like(preds) < float(bootstrap_p)).to(preds.dtype)
        zero_rows = b_mask.sum(dim=-1) < 0.5
        if zero_rows.any():
            b_mask[zero_rows, 0] = 1.0
        return (huber * b_mask).sum() / b_mask.sum().clamp(min=1.0)


class PriorReplayBuffer:
    """Ring replay buffer storing `(feats [d], realized_tilde_r)` pairs for `StrategyReturnPrior`."""

    def __init__(self, max_size: int = 2048, feat_dim: int = PRIOR_FEAT_DIM):
        self.max_size = max(16, int(max_size))
        self.feat_dim = int(feat_dim)
        self._feats = torch.zeros(self.max_size, self.feat_dim, dtype=torch.float32)
        self._targets = torch.zeros(self.max_size, dtype=torch.float32)
        self._size = 0
        self._ptr = 0

    def __len__(self) -> int:
        return self._size

    def add_batch(self, feats: torch.Tensor, targets: torch.Tensor) -> None:
        f_cpu = feats.detach().cpu().float().reshape(-1, self.feat_dim)
        t_cpu = targets.detach().cpu().float().reshape(-1)
        n = f_cpu.shape[0]
        for i in range(n):
            self._feats[self._ptr] = f_cpu[i]
            self._targets[self._ptr] = t_cpu[i]
            self._ptr = (self._ptr + 1) % self.max_size
            self._size = min(self._size + 1, self.max_size)

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        assert self._size > 0
        n = min(int(batch_size), self._size)
        idx = torch.randint(0, self._size, (n,))
        return self._feats[idx].to(device), self._targets[idx].to(device)

    def state_dict(self) -> dict:
        return {
            "max_size": self.max_size,
            "feat_dim": self.feat_dim,
            "feats": self._feats[: self._size].clone(),
            "targets": self._targets[: self._size].clone(),
            "size": self._size,
            "ptr": self._ptr,
        }

    def load_state_dict(self, d: dict) -> None:
        self.max_size = int(d["max_size"])
        self.feat_dim = int(d["feat_dim"])
        self._feats = torch.zeros(self.max_size, self.feat_dim, dtype=torch.float32)
        self._targets = torch.zeros(self.max_size, dtype=torch.float32)
        self._size = int(d["size"])
        self._ptr = int(d["ptr"])
        if self._size > 0:
            self._feats[: self._size].copy_(d["feats"])
            self._targets[: self._size].copy_(d["targets"])


def thompson_allocate_batch(
    mu_0: np.ndarray | torch.Tensor,
    var_0: np.ndarray | torch.Tensor,
    n_obs: np.ndarray | torch.Tensor,
    mean_obs_std: np.ndarray | torch.Tensor,
    sigma_env_sq: float,
    n_episodes: int,
    *,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Calibrated Bayesian Normal-Normal Thompson batch allocation with `pending_i += 1` fantasy updates.

    Zero trade-off weights: naturally balances confirming promising `n=1` breakthroughs, exploiting
    reliable archive elites, and exploring uncertain new candidates across `n_episodes` parallel slots.
    """
    mu0 = np.asarray(mu_0.detach().cpu().numpy() if isinstance(mu_0, torch.Tensor) else mu_0, dtype=np.float64)
    v0 = np.asarray(var_0.detach().cpu().numpy() if isinstance(var_0, torch.Tensor) else var_0, dtype=np.float64)
    n_o = np.asarray(n_obs.detach().cpu().numpy() if isinstance(n_obs, torch.Tensor) else n_obs, dtype=np.float64)
    r_o = np.asarray(
        mean_obs_std.detach().cpu().numpy() if isinstance(mean_obs_std, torch.Tensor) else mean_obs_std,
        dtype=np.float64,
    )
    N = int(mu0.shape[0])
    assert N > 0 and n_episodes >= 0

    tau_0 = 1.0 / np.maximum(v0, 1e-6)
    tau_env = 1.0 / max(float(sigma_env_sq), 1e-4)
    denom_mean = tau_0 + n_o * tau_env
    mu_post = (tau_0 * mu0 + (n_o * tau_env) * r_o) / denom_mean

    pending = np.zeros(N, dtype=np.float64)
    picks: list[int] = []
    for _ in range(int(n_episodes)):
        var_post = 1.0 / (tau_0 + (n_o + pending) * tau_env)
        z = rng.standard_normal(N) if rng is not None else np.random.standard_normal(N)
        samples = mu_post + np.sqrt(var_post) * z
        i_star = int(np.argmax(samples))
        picks.append(i_star)
        pending[i_star] += 1.0
    return picks

