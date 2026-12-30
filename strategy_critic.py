"""Behavioral Strategy Critic (v4.0): Symlog Two-Hot 5-Ensemble V_psi(z), Hybrid Imagined+Real TD(lambda),
DreamerV3 Imagined REINFORCE (+ FoG toggle), Standalone StrategyReturnPrior & Calibrated Thompson Allocation.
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
            nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(),
        )
        self.out = nn.Linear(hid, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.net(x))


class ValueEnsembleCritic(nn.Module):
    """LayerNorm Symlog Two-Hot 5-Ensemble State-Value Critic V_psi(z)."""

    def __init__(self, d_z: int, *, d_hid: int = 128, n_ens: int = 5, num_bins: int = 101):
        super().__init__()
        self.d_z = int(d_z)
        self.d_hid = int(d_hid)
        self.n_ens = int(n_ens)
        self.twohot = SymlogTwoHot(num_bins=int(num_bins), vmin=-10.0, vmax=10.0)
        self.v_heads = nn.ModuleList([_MLPHead(self.d_z, self.d_hid, self.twohot.num_bins) for _ in range(self.n_ens)])
        for h in self.v_heads:
            nn.init.zeros_(h.out.weight)
            nn.init.zeros_(h.out.bias)
        self.register_buffer("ret_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("ret_scale_init", torch.tensor(0, dtype=torch.int64))

    def forward_logits(self, z: torch.Tensor) -> torch.Tensor:
        return torch.stack([h(z) for h in self.v_heads], dim=-2)

    def v_ensemble(self, z: torch.Tensor) -> torch.Tensor:
        return self.twohot.decode(self.forward_logits(z))

    def v_mean(self, z: torch.Tensor) -> torch.Tensor:
        return self.v_ensemble(z).mean(dim=-1)

    def v_agg(self, z: torch.Tensor, *, beta_unc: float | torch.Tensor = 0.0) -> torch.Tensor:
        """Aggregate ensemble values; supports scalar float or per-sample tensor beta_unc."""
        v_ens = self.v_ensemble(z)
        val = v_ens.mean(dim=-1)
        if self.n_ens <= 1:
            return val
        std = v_ens.std(dim=-1, unbiased=False)
        if isinstance(beta_unc, torch.Tensor):
            b = beta_unc.to(device=val.device, dtype=val.dtype)
            while b.ndim < val.ndim:
                b = b.unsqueeze(-1)
            return val - b * std
        if float(beta_unc) != 0.0:
            return val - float(beta_unc) * std
        return val

    @torch.no_grad()
    def update_ret_scale(
        self,
        returns: torch.Tensor,
        *,
        decay: float = 0.99,
        sync_target: "ValueEnsembleCritic | None" = None,
    ) -> float:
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
def soft_update_target(online: nn.Module, target: nn.Module, tau: float = 0.98) -> None:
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
    B, L = rew.shape
    outs: list[torch.Tensor] = [torch.zeros(B, device=rew.device, dtype=rew.dtype)] * L
    g_next = v_next[:, L - 1]
    for t in range(L - 1, -1, -1):
        if t == L - 1:
            boot = v_next[:, t]
        elif is_first_next is not None:
            same_ep = 1.0 - is_first_next[:, t + 1].to(rew.dtype)
            boot = same_ep * ((1.0 - lam) * v_next[:, t] + lam * g_next) + (1.0 - same_ep) * v_next[:, t]
        else:
            boot = (1.0 - lam) * v_next[:, t] + lam * g_next
        g_cur = rew[:, t] + gamma * cont[:, t] * boot
        outs[t] = g_cur
        g_next = g_cur
    return torch.stack(outs, dim=1)


def _apply_m_dropout(z: torch.Tensor, d_e: int | None, p_drop: float) -> torch.Tensor:
    if d_e is None or p_drop <= 0.0 or z.shape[-1] <= d_e:
        return z
    keep = (torch.rand(*z.shape[:-1], 1, device=z.device) >= float(p_drop)).to(z.dtype)
    return torch.cat([z[..., :d_e], z[..., d_e:] * keep], dim=-1)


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
    m_dropout: float = 0.5,
    d_e: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Train 5-ensemble Symlog Two-Hot V_psi(z) with per-head TD(lambda), slowreg, and m_t dropout."""
    B, T, _ = z_seq.shape
    with torch.no_grad():
        v_tgt_ens = target_critic.v_ensemble(z_seq)  # [B, T, N_ens]
        r_in = rew_seq[:, : T - 1]
        c_in = cont_seq[:, : T - 1]
        g_lam_heads = [
            compute_lambda_returns(
                r_in, c_in, v_tgt_ens[:, 1:, k],
                is_first_next=is_first_seq[:, 1:], gamma=gamma, lam=lam,
            )
            for k in range(critic.n_ens)
        ]
        g_lam_ens = torch.stack(g_lam_heads, dim=-1)  # [B, T-1, N_ens]

    t0 = min(int(warmup), max(0, T - 2))
    valid = (1.0 - is_first_seq[:, t0 + 1 :]) > 0.5
    if not valid.any():
        zero = torch.zeros((), device=z_seq.device, dtype=z_seq.dtype, requires_grad=True)
        return zero, g_lam_ens[:, t0:].mean(dim=-1).detach(), {
            "l_v": 0.0, "v_mean": 0.0, "v_ens_std": 0.0, "ret_scale": float(critic.ret_scale.item())
        }

    z_v = _apply_m_dropout(z_seq[:, t0:-1][valid], d_e=d_e, p_drop=m_dropout)
    tgt_ens_v = g_lam_ens[:, t0:][valid]  # [N, N_ens]
    v_slow_v = v_tgt_ens[:, t0:-1][valid].detach()

    logits = critic.forward_logits(z_v)  # [N, N_ens, num_bins]
    ce_ens = critic.twohot.loss(logits, tgt_ens_v)
    b_mask = (torch.rand(z_v.shape[0], critic.n_ens, device=z_v.device) < bootstrap_p).to(z_v.dtype)
    zero_rows = b_mask.sum(dim=-1) < 0.5
    if zero_rows.any():
        b_mask[zero_rows, 0] = 1.0
    l_td = (ce_ens * b_mask).sum() / b_mask.sum().clamp(min=1.0)
    if slowreg_weight > 0.0:
        ce_slow = critic.twohot.loss(logits, v_slow_v)
        l_v = l_td + float(slowreg_weight) * (ce_slow * b_mask).sum() / b_mask.sum().clamp(min=1.0)
    else:
        l_v = l_td

    with torch.no_grad():
        v_pred_ens = critic.twohot.decode(logits)
        v_mean = float(v_pred_ens.mean().item())
        v_std = float(v_pred_ens.std(dim=-1, unbiased=False).mean().item()) if critic.n_ens > 1 else 0.0
    return l_v, tgt_ens_v.mean(dim=-1).detach(), {
        "l_v": float(l_v.item()), "v_mean": v_mean, "v_ens_std": v_std,
        "ret_scale": float(critic.ret_scale.item()),
    }


def compute_imagined_value_critic_loss(
    wm: WorldModel,
    critic: ValueEnsembleCritic,
    target_critic: ValueEnsembleCritic,
    graphs: StrategyGraph,
    e_starts: torch.Tensor,
    h_starts: torch.Tensor,
    z_starts: torch.Tensor,
    p_starts: torch.Tensor,
    s_starts: torch.Tensor,
    *,
    horizon: int = 10,
    gamma: float = 0.99,
    lam: float = 0.95,
    slowreg_weight: float = 1.0,
    m_dropout: float = 0.5,
    tau_r: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """On-policy DreamerV3 imagined TD(lambda) critic update (no_grad rollouts of current policy)."""
    B, M_s, _ = z_starts.shape
    N = B * M_s
    with torch.no_grad():
        g_rep = graphs.detach().repeat_interleave(M_s)
        e_cur = e_starts.reshape(N, wm.d_e)
        h_cur = h_starts.reshape(N, wm.d_h)
        z_cur = z_starts.reshape(N, wm.d_z)
        p_prev = p_starts.reshape(N, graphs.m_max)
        s_prev = s_starts.reshape(N, graphs.d_s)

        z_list = [z_cur]
        r_list, c_list = [], []
        for _ in range(max(1, int(horizon))):
            a_cur, p_cur, s_cur = g_rep.route_step(z_cur, p_prev, s_prev, tau_r=tau_r, deterministic=False)
            e_next, h_next, z_next, r_hat, c_hat = wm.imagine_step(e_cur, h_cur, a_cur)
            r_list.append(r_hat)
            c_list.append(c_hat)
            z_list.append(z_next)
            e_cur, h_cur, z_cur, p_prev, s_prev = e_next, h_next, z_next, p_cur, s_cur

        z_all = torch.stack(z_list, dim=1)  # [N, H+1, d_z]
        r_seq = torch.stack(r_list, dim=1)  # [N, H]
        c_seq = torch.stack(c_list, dim=1)  # [N, H]
        zeros_f = torch.zeros(N, z_all.shape[1], device=z_all.device, dtype=z_all.dtype)

    return compute_value_critic_loss(
        critic, target_critic, z_all, r_seq, c_seq, zeros_f,
        gamma=gamma, lam=lam, warmup=0, slowreg_weight=slowreg_weight,
        m_dropout=m_dropout, d_e=wm.d_e,
    )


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
    horizon: int = 8,
    s_particles: int = 1,
    beta_unc: float | torch.Tensor = 0.25,
    lambda_load: float = 0.01,
    actor_grad: str = "reinforce",
    eta_ent: float = 1e-3,
    tau_r: float = 0.2,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict]:
    """Multi-step behavioral evaluation & policy gradient (Imagined REINFORCE default, FoG toggle).

    Returns:
        actor_obj: [B] differentiable objective to MAXIMIZE
        blame:     dict with occ [B, M], node_blame [B, M], edge_blame [B, M, M]
        metrics:   dict with scalar stats + `j_imag_vec [B]` and `j_std_vec [B]`
    """
    B, M_s, _ = z_starts.shape
    H = max(1, int(horizon))
    S = max(1, int(s_particles))
    N = B * M_s * S
    M = graphs.m_max
    use_reinforce = (actor_grad == "reinforce")

    g_rep = graphs.repeat_interleave(M_s * S)
    e_cur = e_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, wm.d_e)
    h_cur = h_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, wm.d_h)
    z_cur = z_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, wm.d_z)
    p_prev = p_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, M)
    s_prev = s_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, graphs.d_s)

    if isinstance(beta_unc, torch.Tensor):
        beta_n: float | torch.Tensor = beta_unc.to(device=z_cur.device, dtype=z_cur.dtype).repeat_interleave(M_s * S)
    else:
        beta_n = float(beta_unc)

    z_list = [z_cur]
    r_list, c_list, p_list, pp_list, pd_list, lp_list, ent_list = [], [], [], [], [], [], []

    for _ in range(H):
        pp_list.append(p_prev)
        if use_reinforce:
            a_cur, lp_cur, ent_cur, p_cur, s_cur, pd_cur = g_rep.route_step(
                z_cur.detach(), p_prev.detach(), s_prev.detach(),
                tau_r=tau_r, deterministic=False, return_dist=True,
            )
            with torch.no_grad():
                e_next, h_next, z_next, r_hat, c_hat = wm.imagine_step(e_cur, h_cur, a_cur.detach())
            lp_list.append(lp_cur)
            ent_list.append(ent_cur)
        else:
            a_cur, p_cur, s_cur, pd_cur = g_rep.route_step(
                z_cur, p_prev, s_prev, tau_r=tau_r, deterministic=True, return_dense_p=True
            )
            e_next, h_next, z_next, r_hat, c_hat = wm.imagine_step(e_cur, h_cur, a_cur, deterministic_mode=True)

        r_list.append(r_hat)
        c_list.append(c_hat)
        p_list.append(p_cur)
        pd_list.append(pd_cur)
        z_list.append(z_next)
        e_cur, h_cur, z_cur, p_prev, s_prev = e_next, h_next, z_next, p_cur, s_cur

    z_all = torch.stack(z_list, dim=1)    # [N, H+1, d_z]
    r_seq = torch.stack(r_list, dim=1)    # [N, H]
    c_seq = torch.stack(c_list, dim=1)    # [N, H]
    p_seq = torch.stack(p_list, dim=1)    # [N, H, M]
    pp_seq = torch.stack(pp_list, dim=1)  # [N, H, M]
    pd_seq = torch.stack(pd_list, dim=1)  # [N, H, M]

    v_all = critic.v_agg(z_all, beta_unc=beta_n)  # [N, H+1]
    g_lam = compute_lambda_returns(r_seq, c_seq.detach(), v_all[:, 1:], gamma=gamma, lam=lam)  # [N, H]
    ret_s = critic.ret_scale.detach().clamp(min=1.0)

    p_sparse_bar = p_seq.view(B, M_s * S, H, M).mean(dim=(1, 2))
    p_dense_bar = pd_seq.view(B, M_s * S, H, M).mean(dim=(1, 2))
    l_load = StrategyGraph.load_balance_loss(p_sparse_bar, p_dense_bar)  # [B]

    if use_reinforce:
        lp_seq = torch.stack(lp_list, dim=1)    # [N, H]
        ent_seq = torch.stack(ent_list, dim=1)  # [N, H]
        with torch.no_grad():
            disc_step = (gamma * c_seq.detach()).clamp(0.0, 1.0)
            ones = torch.ones(N, 1, device=z_cur.device, dtype=z_cur.dtype)
            w_h = torch.cumprod(torch.cat([ones, disc_step[:, :-1]], dim=1), dim=1)
            adv_norm = ((g_lam - v_all[:, :-1]) / ret_s).clamp(-5.0, 5.0)
        pg_term = (w_h * (adv_norm * lp_seq + float(eta_ent) * ent_seq)).mean(dim=1).view(B, M_s * S).mean(dim=-1)
        actor_obj = pg_term - float(lambda_load) * l_load
    else:
        g_traj = g_lam[:, 0].view(B, M_s * S).mean(dim=-1)
        actor_obj = (g_traj / ret_s) - float(lambda_load) * l_load

    with torch.no_grad():
        g_root = g_lam[:, 0].detach().view(B, M_s * S).mean(dim=-1)  # [B]
        v_ens_0 = critic.v_ensemble(z_all[:, 0])  # [N, N_ens]
        j_std_vec = v_ens_0.std(dim=-1, unbiased=False).view(B, M_s * S).mean(dim=-1)  # [B]

        adv = (g_lam - v_all[:, :-1]).detach().view(B, M_s * S * H)
        p_flat = p_seq.detach().view(B, M_s * S * H, M)
        pp_flat = pp_seq.detach().view(B, M_s * S * H, M)
        occ = p_flat.mean(dim=1)
        node_blame = (p_flat * adv.unsqueeze(-1)).sum(dim=1) / (p_flat.sum(dim=1) + 1e-6)
        edge_mass = torch.einsum("bti,btj->bij", pp_flat, p_flat)
        edge_blame = torch.einsum("bti,btj,bt->bij", pp_flat, p_flat, adv) / (edge_mass + 1e-6)

        eff_nodes_vec = StrategyGraph.effective_active_nodes(p_sparse_bar)
        active_slots_vec = (occ > (0.25 / float(M))).float().sum(dim=-1)
        if H > 1:
            act_m = (p_seq.detach() > 0.0).float()
            k_act = act_m.sum(dim=-1).clamp(min=1.0)
            changed = (act_m[:, 1:] - act_m[:, :-1]).abs().sum(dim=-1) * 0.5
            flip_vec = (changed / k_act[:, 1:]).view(B, M_s * S, H - 1).mean(dim=(1, 2))
        else:
            flip_vec = torch.zeros(B, device=z_cur.device)

    blame = {"occ": occ, "node_blame": node_blame, "edge_blame": edge_blame}
    metrics = {
        "j_mean": float((g_root / ret_s).mean().item()),
        "g_imag_real": float(g_root.mean().item()),
        "l_load": float(l_load.mean().item()),
        "eff_nodes_imag": float(eff_nodes_vec.mean().item()),
        "active_slots_imag": float(active_slots_vec.mean().item()),
        "topk_flip_rate": float(flip_vec.mean().item()),
        "j_imag_vec": g_root,
        "j_std_vec": j_std_vec,
        "eff_nodes_vec": eff_nodes_vec,
        "active_slots_vec": active_slots_vec,
        "flip_vec": flip_vec,
    }
    return actor_obj, blame, metrics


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
    min_ep_ret: float = -float("inf"),
    adv_thresh: float = 0.25,
    gamma: float = 0.99,
    lam: float = 0.95,
    beta_cons: float = 0.5,
    warmup: int = 4,
    tau_r: float = 0.2,
    adv_clip: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Recalibrated Advantage-Weighted Real Strategy Consolidation."""
    B_c, T, _ = z_seq.shape
    B_g = graphs.batch_size
    with torch.no_grad():
        v_tgt = target_critic.v_mean(z_seq)
        g_real = compute_lambda_returns(
            rew_seq[:, :-1], cont_seq[:, :-1], v_tgt[:, 1:],
            is_first_next=is_first_seq[:, 1:], gamma=gamma, lam=lam,
        )
        adv = g_real - critic.v_mean(z_seq[:, :-1])
        ret_s = critic.ret_scale.detach().clamp(min=1.0)
        adv_norm = adv / ret_s

        valid_mask = valid_act_seq[:, :-1] * (1.0 - is_first_seq[:, 1:])
        t0 = min(int(warmup), max(0, T - 2))
        if t0 > 0:
            valid_mask = valid_mask.clone()
            valid_mask[:, :t0] = 0.0
        if ep_ret_seq is not None and math.isfinite(min_ep_ret):
            valid_mask = valid_mask * (ep_ret_seq[:, :-1] >= float(min_ep_ret)).to(valid_mask.dtype)
        valid_mask = valid_mask * (adv_norm > float(adv_thresh)).to(valid_mask.dtype)

        raw_w = torch.exp((adv_norm.clamp(min=0.0) / max(float(beta_cons), 1e-3)).clamp(0.0, float(adv_clip)))
        w_masked = raw_w * valid_mask
        w_total = w_masked.sum()
        if float(w_total.item()) <= 1e-8:
            return torch.zeros(B_g, device=z_seq.device, dtype=z_seq.dtype), {"l_cons": 0.0, "cons_pos_adv_frac": 0.0}
        w_norm = w_masked / w_total

    if B_g == 1:
        a_pred, _, _ = graphs.expand_batch(B_c).route_sequence(z_seq[:, :-1], is_first=is_first_seq[:, :-1], tau_r=tau_r)
        l_cons = (w_norm * (a_pred - act_seq[:, :-1]).pow(2).mean(dim=-1)).sum().unsqueeze(0)
    else:
        z_rep = z_seq[:, :-1].unsqueeze(0).expand(B_g, -1, -1, -1).reshape(B_g * B_c, T - 1, -1)
        f_rep = is_first_seq[:, :-1].unsqueeze(0).expand(B_g, -1, -1).reshape(B_g * B_c, T - 1)
        a_pred, _, _ = graphs.repeat_interleave(B_c).route_sequence(z_rep, is_first=f_rep, tau_r=tau_r)
        mse = (a_pred.view(B_g, B_c, T - 1, -1) - act_seq[:, :-1].unsqueeze(0)).pow(2).mean(dim=-1)
        l_cons = (w_norm.unsqueeze(0) * mse).sum(dim=(1, 2))

    with torch.no_grad():
        base_valid = (valid_act_seq[:, :-1] * (1.0 - is_first_seq[:, 1:])).sum().clamp(min=1.0).item()
        pos_frac = float(valid_mask.sum().item() / base_valid)
    return l_cons, {"l_cons": float(l_cons.mean().item()), "cons_pos_adv_frac": pos_frac}


class StrategyReturnPrior(nn.Module):
    """Standalone 5-head randomized-prior ensemble predicting buffer-standardized realized return.

    Works identically in adam_only and architect_only. Tracks empirical out-of-sample calibration
    variance sigma_cal_sq so Thompson sampling never over-trusts an untrained prior at cold start.
    """

    FEAT_DIM = 9

    def __init__(self, *, hid: int = 64, n_ens: int = 5, prior_scale: float = 0.25):
        super().__init__()
        self.n_ens = int(n_ens)
        self.prior_scale = float(prior_scale)
        self.heads = nn.ModuleList([_MLPHead(self.FEAT_DIM, hid, 1) for _ in range(self.n_ens)])
        self.prior_heads = nn.ModuleList([_MLPHead(self.FEAT_DIM, hid // 2, 1) for _ in range(self.n_ens)])
        for p in self.prior_heads.parameters():
            p.requires_grad_(False)
        self.register_buffer("sigma_cal_sq", torch.tensor(1.0, dtype=torch.float32))

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward_ensemble(self, feats: torch.Tensor) -> torch.Tensor:
        outs = []
        for h, ph in zip(self.heads, self.prior_heads):
            outs.append((h(feats) + self.prior_scale * ph(feats)).squeeze(-1))
        return torch.stack(outs, dim=-1)  # [N, n_ens]

    @torch.no_grad()
    def predict_prior(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        preds = self.forward_ensemble(feats)
        mu = preds.mean(dim=-1)
        var = preds.var(dim=-1, unbiased=False) + self.sigma_cal_sq.clamp(min=0.05)
        return mu, var

    @torch.no_grad()
    def update_calibration(self, feats: torch.Tensor, realized_tilde_r: torch.Tensor, *, decay: float = 0.90) -> float:
        if feats.shape[0] == 0:
            return float(self.sigma_cal_sq.item())
        mu = self.forward_ensemble(feats).mean(dim=-1)
        mse = float((realized_tilde_r - mu).pow(2).mean().item())
        new_v = max(0.05, min(4.0, float(decay) * float(self.sigma_cal_sq.item()) + (1.0 - float(decay)) * mse))
        self.sigma_cal_sq.fill_(new_v)
        return new_v

    def compute_loss(self, feats: torch.Tensor, target_tilde_r: torch.Tensor, *, bootstrap_p: float = 0.8) -> torch.Tensor:
        preds = self.forward_ensemble(feats)  # [N, n_ens]
        tgt = target_tilde_r.unsqueeze(-1).expand_as(preds)
        loss_mat = F.huber_loss(preds, tgt, delta=2.0, reduction="none")
        mask = (torch.rand_like(loss_mat) < bootstrap_p).to(loss_mat.dtype)
        zero_rows = mask.sum(dim=-1) < 0.5
        if zero_rows.any():
            mask[zero_rows, 0] = 1.0
        return (loss_mat * mask).sum() / mask.sum().clamp(min=1.0)


class PriorReplayBuffer:
    """Ring buffer of (strategy_features, realized_tilde_return) for StrategyReturnPrior with exact serialization."""

    def __init__(self, max_size: int = 2048, feat_dim: int = StrategyReturnPrior.FEAT_DIM):
        self.max_size = max(16, int(max_size))
        self.feat_dim = int(feat_dim)
        self._feats = torch.zeros(self.max_size, self.feat_dim, dtype=torch.float32)
        self._targets = torch.zeros(self.max_size, dtype=torch.float32)
        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add_batch(self, feats: torch.Tensor, targets: torch.Tensor) -> None:
        f_cpu = feats.detach().float().cpu()
        t_cpu = targets.detach().float().cpu().reshape(-1)
        n = int(f_cpu.shape[0])
        for i in range(n):
            self._feats[self._ptr] = f_cpu[i]
            self._targets[self._ptr] = t_cpu[i]
            self._ptr = (self._ptr + 1) % self.max_size
            self._size = min(self._size + 1, self.max_size)

    def sample(self, batch_size: int, *, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        assert self._size > 0
        k = min(int(batch_size), self._size)
        idx = torch.randint(0, self._size, (k,))
        return self._feats[idx].to(device), self._targets[idx].to(device)

    def state_dict(self) -> dict:
        return {
            "max_size": self.max_size,
            "feat_dim": self.feat_dim,
            "feats": self._feats[: self._size].clone(),
            "targets": self._targets[: self._size].clone(),
            "ptr": self._ptr,
            "size": self._size,
        }

    def load_state_dict(self, d: dict) -> None:
        self.max_size = int(d["max_size"])
        self.feat_dim = int(d["feat_dim"])
        self._feats = torch.zeros(self.max_size, self.feat_dim, dtype=torch.float32)
        self._targets = torch.zeros(self.max_size, dtype=torch.float32)
        self._size = int(d["size"])
        self._ptr = int(d["ptr"]) % self.max_size
        if self._size > 0:
            self._feats[: self._size] = d["feats"].float().cpu()
            self._targets[: self._size] = d["targets"].float().cpu()


@torch.no_grad()
def extract_strategy_features(
    graphs: StrategyGraph,
    imag_metrics: dict,
    *,
    ret_scale: float,
    brief_beta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build permutation-invariant [B, 9] feature vectors for StrategyReturnPrior."""
    B, M = graphs.batch_size, float(graphs.m_max)
    dev = graphs.device
    rs = max(float(ret_scale), 1.0)
    j_norm = (imag_metrics["j_imag_vec"].to(dev) / rs).clamp(-5.0, 5.0)
    j_std = (imag_metrics["j_std_vec"].to(dev) / rs).clamp(0.0, 5.0)
    eff_f = imag_metrics["eff_nodes_vec"].to(dev) / M
    act_f = imag_metrics["active_slots_vec"].to(dev) / M
    flip_f = imag_metrics["flip_vec"].to(dev)
    u_rms = graphs.U.pow(2).mean(dim=(-2, -1)).sqrt()
    bw_rms = graphs.B_w.pow(2).mean(dim=(-3, -2, -1)).sqrt() if graphs.mlp_rank > 0 else torch.zeros(B, device=dev)
    e_rms = graphs.E_out.pow(2).mean(dim=(-2, -1)).sqrt()
    bb = torch.zeros(B, device=dev) if brief_beta is None else brief_beta.to(dev).reshape(B)
    return torch.stack([j_norm, j_std, eff_f, act_f, flip_f, u_rms, bw_rms, e_rms, bb], dim=-1)


def thompson_allocate_batch(
    mu_0: np.ndarray,
    var_0: np.ndarray,
    n_real: np.ndarray,
    mean_real_std: np.ndarray,
    *,
    budget: int,
    sigma_env_sq: float = 0.25,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Exact sequential Bayesian Thompson allocation over N strategies for `budget` parallel episode slots."""
    N = len(mu_0)
    if N == 0 or budget <= 0:
        return []
    gen = rng if rng is not None else np.random.default_rng()
    tau_0 = 1.0 / np.maximum(np.asarray(var_0, dtype=np.float64), 1e-4)
    tau_env = 1.0 / max(float(sigma_env_sq), 0.05)
    n_r = np.asarray(n_real, dtype=np.float64)
    m_r = np.asarray(mean_real_std, dtype=np.float64)
    mu_prior = np.asarray(mu_0, dtype=np.float64)

    mu_post = (tau_0 * mu_prior + n_r * tau_env * m_r) / (tau_0 + n_r * tau_env)
    pending = np.zeros(N, dtype=np.float64)
    picks: list[int] = []
    for _ in range(int(budget)):
        std_post = np.sqrt(1.0 / (tau_0 + (n_r + pending) * tau_env))
        draws = mu_post + std_post * gen.standard_normal(N)
        i_star = int(np.argmax(draws))
        picks.append(i_star)
        pending[i_star] += 1.0
    return picks


def _make_graph_params(g: StrategyGraph) -> tuple[list[nn.Parameter], dict[str, torch.Tensor]]:
    tmap: dict[str, torch.Tensor] = {}
    params: list[nn.Parameter] = []
    for name in ("K", "U", "E_out", "E_in", "b", "log_std"):
        p = nn.Parameter(getattr(g, name).detach().clone())
        tmap[name] = p
        params.append(p)
    for name, active in (("A", g.mlp_rank > 0), ("B_w", g.mlp_rank > 0), ("S_g", g.d_s > 0), ("S_u", g.d_s > 0)):
        if active:
            p = nn.Parameter(getattr(g, name).detach().clone())
            tmap[name] = p
            params.append(p)
        else:
            tmap[name] = getattr(g, name).detach().clone()
    return params, tmap


def _canonicalize_params_inplace(t: dict[str, torch.Tensor], top_k: int) -> None:
    with torch.no_grad():
        c = StrategyGraph(
            K=t["K"].data, U=t["U"].data, E_out=t["E_out"].data, E_in=t["E_in"].data, b=t["b"].data,
            A=t["A"].data, B_w=t["B_w"].data, S_g=t["S_g"].data, S_u=t["S_u"].data, log_std=t["log_std"].data,
            top_k=top_k,
        ).canonicalize()
        for k in ("K", "U", "E_out", "E_in", "b", "A", "B_w", "S_g", "S_u", "log_std"):
            t[k].data.copy_(getattr(c, k))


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
    lr: float = 3e-3,
    gamma: float = 0.99,
    lam: float = 0.95,
    horizon: int = 8,
    s_particles: int = 1,
    beta_unc: float | torch.Tensor = 0.25,
    lambda_load: float = 0.01,
    lambda_cons: float = 0.15,
    beta_cons: float = 0.5,
    cons_adv_thresh: float = 0.25,
    actor_grad: str = "reinforce",
    eta_ent: float = 1e-3,
    tau_r: float = 0.2,
    start_sampler=None,
    cons_sampler=None,
) -> tuple[StrategyGraph, torch.Tensor]:
    """Optimize a batch of StrategyGraphs via Imagined REINFORCE (or FoG) + optional L_cons."""
    if n_steps <= 0:
        with torch.no_grad():
            _, _, m = compute_imagination_objective(
                wm, critic, seed_graphs, e_starts, h_starts, z_starts, p_starts, s_starts,
                gamma=gamma, lam=lam, horizon=horizon, s_particles=s_particles,
                beta_unc=beta_unc, lambda_load=lambda_load, actor_grad=actor_grad, eta_ent=eta_ent, tau_r=tau_r,
            )
        return seed_graphs.detach().canonicalize(), m["j_imag_vec"].detach()

    wm_req = [p.requires_grad for p in wm.parameters()]
    cr_req = [p.requires_grad for p in critic.parameters()]
    for p in wm.parameters():
        p.requires_grad_(False)
    for p in critic.parameters():
        p.requires_grad_(False)
    wm_wt, cr_wt = wm.training, critic.training
    wm.eval()
    critic.eval()
    tgt_c = target_critic if target_critic is not None else critic

    try:
        params, tmap = _make_graph_params(seed_graphs)
        opt = torch.optim.Adam(params, lr=lr)
        last_j = torch.zeros(seed_graphs.batch_size, device=seed_graphs.device)
        for step_idx in range(n_steps):
            opt.zero_grad()
            cur = StrategyGraph(**tmap, top_k=seed_graphs.top_k)
            if start_sampler is not None and step_idx > 0:
                e_s, h_s, z_s, p_s, s_s = start_sampler(cur.detach())
            else:
                e_s, h_s, z_s, p_s, s_s = e_starts, h_starts, z_starts, p_starts, s_starts
            obj, _, m_imag = compute_imagination_objective(
                wm, critic, cur, e_s, h_s, z_s, p_s, s_s,
                gamma=gamma, lam=lam, horizon=horizon, s_particles=s_particles,
                beta_unc=beta_unc, lambda_load=lambda_load, actor_grad=actor_grad, eta_ent=eta_ent, tau_r=tau_r,
            )
            loss = -obj.sum()
            if cons_sampler is not None and lambda_cons > 0.0:
                cz, ca, cr, cc, cf, cv, c_ep, c_min = cons_sampler()
                l_cons, _ = compute_consolidation_loss(
                    critic, tgt_c, cur, cz, ca, cr, cc, cf, cv,
                    ep_ret_seq=c_ep, min_ep_ret=c_min, adv_thresh=cons_adv_thresh,
                    gamma=gamma, lam=lam, beta_cons=beta_cons, tau_r=tau_r,
                )
                loss = loss + float(lambda_cons) * l_cons.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            _canonicalize_params_inplace(tmap, seed_graphs.top_k)
            last_j = m_imag["j_imag_vec"].detach()

        return StrategyGraph(**{k: v.detach() for k, v in tmap.items()}, top_k=seed_graphs.top_k).canonicalize(), last_j
    finally:
        for p, r in zip(wm.parameters(), wm_req):
            p.requires_grad_(r)
        for p, r in zip(critic.parameters(), cr_req):
            p.requires_grad_(r)
        if wm_wt:
            wm.train()
        if cr_wt:
            critic.train()


class LiveGraphActor:
    """Persistent high-capacity modular StrategyGraph actor trained smoothly on J_imag + L_cons (adam_only)."""

    def __init__(self, init_graph: StrategyGraph, *, lr: float = 3e-3):
        assert init_graph.batch_size == 1
        self.lr = float(lr)
        self.top_k = int(init_graph.top_k)
        self._params, self._tmap = _make_graph_params(init_graph.canonicalize())
        self.opt = torch.optim.Adam(self._params, lr=self.lr)

    def graph(self) -> StrategyGraph:
        return StrategyGraph(
            **{k: v.detach() for k, v in self._tmap.items()},
            top_k=self.top_k,
        ).canonicalize()

    def update(
        self,
        wm: WorldModel,
        critic: ValueEnsembleCritic,
        target_critic: ValueEnsembleCritic,
        start_sampler,
        *,
        cons_sampler=None,
        n_steps: int = 12,
        gamma: float = 0.99,
        lam: float = 0.95,
        horizon: int = 8,
        s_particles: int = 1,
        beta_unc: float = 0.25,
        lambda_load: float = 0.01,
        lambda_cons: float = 0.15,
        beta_cons: float = 0.5,
        cons_adv_thresh: float = 0.25,
        actor_grad: str = "reinforce",
        eta_ent: float = 1e-3,
        tau_r: float = 0.2,
    ) -> dict[str, float]:
        wm_req = [p.requires_grad for p in wm.parameters()]
        cr_req = [p.requires_grad for p in critic.parameters()]
        for p in (*wm.parameters(), *critic.parameters()):
            p.requires_grad_(False)
        wm_wt, cr_wt = wm.training, critic.training
        wm.eval()
        critic.eval()

        last_m: dict[str, float] = {}
        try:
            for _ in range(max(1, int(n_steps))):
                self.opt.zero_grad()
                cur = StrategyGraph(**self._tmap, top_k=self.top_k)
                e_s, h_s, z_s, p_s, s_s = start_sampler(cur.detach())
                obj, _, m_imag = compute_imagination_objective(
                    wm, critic, cur, e_s, h_s, z_s, p_s, s_s,
                    gamma=gamma, lam=lam, horizon=horizon, s_particles=s_particles,
                    beta_unc=beta_unc, lambda_load=lambda_load,
                    actor_grad=actor_grad, eta_ent=eta_ent, tau_r=tau_r,
                )
                loss = -obj.mean()
                cons_m = {"l_cons": 0.0, "cons_pos_adv_frac": 0.0}
                if cons_sampler is not None and lambda_cons > 0.0:
                    cz, ca, cr, cc, cf, cv, c_ep, c_min = cons_sampler()
                    l_cons, cons_m = compute_consolidation_loss(
                        critic, target_critic, cur, cz, ca, cr, cc, cf, cv,
                        ep_ret_seq=c_ep, min_ep_ret=c_min, adv_thresh=cons_adv_thresh,
                        gamma=gamma, lam=lam, beta_cons=beta_cons, tau_r=tau_r,
                    )
                    loss = loss + float(lambda_cons) * l_cons.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._params, 5.0)
                self.opt.step()
                _canonicalize_params_inplace(self._tmap, self.top_k)
                last_m = {
                    "j_mean": m_imag["j_mean"],
                    "l_load": m_imag["l_load"],
                    "topk_flip_rate": m_imag["topk_flip_rate"],
                    "l_cons": cons_m["l_cons"],
                    "cons_pos_adv_frac": cons_m["cons_pos_adv_frac"],
                }
            return last_m
        finally:
            for p, r in zip(wm.parameters(), wm_req):
                p.requires_grad_(r)
            for p, r in zip(critic.parameters(), cr_req):
                p.requires_grad_(r)
            if wm_wt:
                wm.train()
            if cr_wt:
                critic.train()

    def state_dict(self) -> dict:
        return {
            "graph": self.graph().state_dict(),
            "opt": self.opt.state_dict(),
            "lr": self.lr,
            "top_k": self.top_k,
        }

    def load_state_dict(self, d: dict, device: torch.device | str = "cpu") -> None:
        g = StrategyGraph.from_state_dict(d["graph"], device=device)
        self.top_k = int(d.get("top_k", g.top_k))
        self.lr = float(d.get("lr", self.lr))
        self._params, self._tmap = _make_graph_params(g)
        self.opt = torch.optim.Adam(self._params, lr=self.lr)
        self.opt.load_state_dict(d["opt"])
