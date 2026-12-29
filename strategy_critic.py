"""Plain PopArt-TQC Q_psi(z, a), Scalar Baseline V_zeta(z), & G^(0..4) Imagination Optimization.

No F_psi graph backprop (no aQ), no Q_ref, no 3-head V_ref ensemble, no Fisher-z gate.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from popart import PopArtScale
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


class PopArtTQCCritic(nn.Module):
    """N_ens x K_q distributional PopArt-TQC action-value critic Q_psi(z, a) + scalar baseline V_zeta(z)."""

    def __init__(
        self,
        d_z: int,
        d_a: int,
        *,
        d_hid: int = 128,
        n_ens: int = 5,
        n_quant: int = 16,
        drop_top_k: int = 2,
        prior_scale: float = 0.25,
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.d_a = int(d_a)
        self.n_ens = int(n_ens)
        self.n_quant = int(n_quant)
        self.drop_top_k = int(drop_top_k)
        self.prior_scale = float(prior_scale)

        self.ret_popart = PopArtScale()
        taus = (torch.arange(self.n_quant, dtype=torch.float32) + 0.5) / self.n_quant
        self.register_buffer("taus", taus)

        self.q_heads = nn.ModuleList([_MLPHead(self.d_z + self.d_a, d_hid, self.n_quant) for _ in range(self.n_ens)])
        self.q_priors = nn.ModuleList([_MLPHead(self.d_z + self.d_a, d_hid // 2, self.n_quant) for _ in range(self.n_ens)])
        for p in self.q_priors.parameters():
            p.requires_grad_(False)

        self.v_head = _MLPHead(self.d_z, d_hid, 1)

    def all_popart_layers(self, target: "PopArtTQCCritic | None" = None) -> list[nn.Linear]:
        layers = [h.out for h in self.q_heads] + [self.v_head.out]
        if target is not None:
            layers += [h.out for h in target.q_heads] + [target.v_head.out]
        return layers

    def forward_quantiles(self, z: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (q_norm [B, N_ens, K_q], q_real [B, N_ens, K_q])."""
        xa = torch.cat([z, a], dim=-1)
        outs = []
        for head, prior in zip(self.q_heads, self.q_priors):
            q_n = head(xa) + self.prior_scale * prior(xa)
            outs.append(q_n)
        q_norm = torch.stack(outs, dim=1)  # [B, N_ens, K_q]
        q_real = q_norm * self.ret_popart.scale
        return q_norm, q_real

    def q_mean(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        _, q_real = self.forward_quantiles(z, a)
        return q_real.mean(dim=(-2, -1))

    def q_agg(self, z: torch.Tensor, a: torch.Tensor, alpha_cvar: float = 1.0, beta_unc: float = 0.0) -> torch.Tensor:
        """Mean (alpha_cvar >= 1.0) or bottom-alpha CVaR over pooled quantiles, minus optional beta_unc * std(Q_ens)."""
        _, q_real = self.forward_quantiles(z, a)  # [B, N_ens, K_q]
        flat = q_real.reshape(q_real.shape[0], -1)  # [B, N_ens * K_q]
        if alpha_cvar >= 0.999:
            val = flat.mean(dim=-1)
        else:
            k_keep = max(1, int(round(float(alpha_cvar) * flat.shape[-1])))
            sorted_q, _ = torch.sort(flat, dim=-1)
            val = sorted_q[:, :k_keep].mean(dim=-1)
        if beta_unc > 0.0 and self.n_ens > 1:
            ens_means = q_real.mean(dim=-1)  # [B, N_ens]
            val = val - float(beta_unc) * ens_means.std(dim=-1, unbiased=False)
        return val

    def v_value(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v_norm = self.v_head(z).squeeze(-1)
        return v_norm, v_norm * self.ret_popart.scale

    def make_target_copy(self) -> "PopArtTQCCritic":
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


def quantile_huber_loss(
    q_pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    taus: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """TQC quantile Huber loss.

    Args:
        q_pred_norm: [B, N_ens, K_q]
        target_norm: [B, N_tgt]
        taus:        [K_q]
        mask:        optional [B, N_ens] Bernoulli bootstrap mask
    """
    # diff: [B, N_ens, K_q, N_tgt]
    diff = target_norm.unsqueeze(1).unsqueeze(2) - q_pred_norm.unsqueeze(-1)
    huber = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none", beta=1.0)
    weight = (taus.view(1, 1, -1, 1) - (diff.detach() < 0.0).to(diff.dtype)).abs()
    loss_ens = (weight * huber).mean(dim=(-2, -1))  # [B, N_ens]
    if mask is not None:
        return (loss_ens * mask).sum() / mask.sum().clamp(min=1.0)
    return loss_ens.mean()


def compute_critic_loss(
    critic: PopArtTQCCritic,
    target_critic: PopArtTQCCritic,
    z_t: torch.Tensor,
    a_t: torch.Tensor,
    r_t: torch.Tensor,
    c_t: torch.Tensor,
    z_next: torch.Tensor,
    a_next: torch.Tensor,
    *,
    gamma: float = 0.99,
    act_noise_std: float = 0.10,
    bootstrap_p: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute PopArt-TQC TD loss on Q_psi(z, a) + scalar MSE loss on V_zeta(z).

    Returns (total_loss, td_targets_real_for_popart, metrics).
    """
    q_pred_norm, q_pred_real = critic.forward_quantiles(z_t, a_t)
    s_ret = critic.ret_popart.scale.clamp(min=1e-2)

    with torch.no_grad():
        if act_noise_std > 0.0:
            a_next_noisy = (a_next + torch.randn_like(a_next) * act_noise_std).clamp(-1.0, 1.0)
        else:
            a_next_noisy = a_next
        _, q_next_real = target_critic.forward_quantiles(z_next, a_next_noisy)  # [B, N_ens, K_q]
        flat_next = q_next_real.reshape(z_t.shape[0], -1)
        sorted_next, _ = torch.sort(flat_next, dim=-1)
        n_drop = critic.n_ens * critic.drop_top_k
        n_keep = max(1, flat_next.shape[-1] - n_drop)
        q_trunc = sorted_next[:, :n_keep]  # [B, n_keep]
        y_real = r_t.unsqueeze(-1) + gamma * c_t.unsqueeze(-1) * q_trunc
        y_norm = y_real / s_ret

        # Target for scalar V_zeta(z): sg(Q_mean(z_t, a_t))
        v_tgt_norm = q_pred_real.mean(dim=(-2, -1)) / s_ret

    b_mask = (torch.rand(z_t.shape[0], critic.n_ens, device=z_t.device) < bootstrap_p).to(z_t.dtype)
    # Guarantee every sample updates at least one head
    zero_rows = b_mask.sum(dim=-1) < 0.5
    if zero_rows.any():
        b_mask[zero_rows, 0] = 1.0

    l_q = quantile_huber_loss(q_pred_norm, y_norm, critic.taus, mask=b_mask)
    v_norm, _ = critic.v_value(z_t)
    l_v = F.mse_loss(v_norm, v_tgt_norm)
    total = l_q + 0.5 * l_v

    metrics = {
        "l_q": float(l_q.item()),
        "l_v": float(l_v.item()),
        "q_mean": float(q_pred_real.mean().item()),
        "v_mean": float((v_norm * s_ret).mean().item()),
        "ret_scale": float(s_ret.item()),
    }
    return total, y_real.mean(dim=-1).detach(), metrics


def compute_imagination_objective(
    wm: WorldModel,
    critic: PopArtTQCCritic,
    graphs: StrategyGraph,
    e_starts: torch.Tensor,
    h_starts: torch.Tensor,
    z_starts: torch.Tensor,
    p_starts: torch.Tensor,
    *,
    gamma: float = 0.99,
    horizon: int = 4,
    s_particles: int = 4,
    alpha_cvar: float = 1.0,
    beta_unc: float = 0.0,
    lambda_pars: float = 0.005,
    tau_r: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unified multi-horizon G^(0..H) objective directly through Q_psi(z, a).

    Args:
        graphs:   StrategyGraph with batch size B
        e_starts: [B, M_start, d_e]
        h_starts: [B, M_start, d_h]
        z_starts: [B, M_start, d_z]
        p_starts: [B, M_start, M_max] (p_{t-1} preceding start state)
    Returns:
        scores: [B] normalized objective per candidate graph
    """
    B, M_s, _ = z_starts.shape
    S = int(s_particles)
    N = B * M_s * S

    g_rep = graphs.repeat_interleave(M_s * S)
    e_cur = e_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, wm.d_e)
    h_cur = h_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, wm.d_h)
    z_cur = z_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, wm.d_z)
    p_prev = p_starts.unsqueeze(2).expand(B, M_s, S, -1).reshape(N, graphs.m_max)

    # h = 0: exact real start state (zero world-model error)
    a_cur, p_cur = g_rep.route_step(z_cur, p_prev, tau_r=tau_r)
    g_h_list = [critic.q_agg(z_cur, a_cur, alpha_cvar=alpha_cvar, beta_unc=beta_unc)]
    p_accum = p_cur

    cum_r = torch.zeros(N, device=z_cur.device, dtype=z_cur.dtype)
    cum_disc = torch.ones(N, device=z_cur.device, dtype=z_cur.dtype)

    for _ in range(int(horizon)):
        e_cur, h_cur, z_cur, r_hat, c_hat = wm.imagine_step(e_cur, h_cur, a_cur)
        cum_r = cum_r + cum_disc * r_hat
        cum_disc = cum_disc * (gamma * c_hat)
        a_cur, p_cur = g_rep.route_step(z_cur, p_cur, tau_r=tau_r)
        p_accum = p_accum + p_cur
        g_h = cum_r + cum_disc * critic.q_agg(z_cur, a_cur, alpha_cvar=alpha_cvar, beta_unc=beta_unc)
        g_h_list.append(g_h)

    g_avg = torch.stack(g_h_list, dim=0).mean(dim=0).view(B, M_s * S).mean(dim=-1)
    s_ret = critic.ret_popart.scale.detach().clamp(min=1e-2)
    p_bar = (p_accum / float(horizon + 1)).view(B, M_s * S, graphs.m_max).mean(dim=1)
    h_norm = StrategyGraph.normalized_usage_entropy(p_bar)
    scores = (g_avg / s_ret) - lambda_pars * h_norm
    return scores, {
        "j_mean": float(scores.mean().item()),
        "g_avg_real": float(g_avg.mean().item()),
        "eff_nodes_imag": float(StrategyGraph.effective_active_nodes(p_bar).mean().item()),
    }


def optimize_graphs_adam(
    wm: WorldModel,
    critic: PopArtTQCCritic,
    seed_graphs: StrategyGraph,
    e_starts: torch.Tensor,
    h_starts: torch.Tensor,
    z_starts: torch.Tensor,
    p_starts: torch.Tensor,
    *,
    n_steps: int = 12,
    lr: float = 1e-2,
    gamma: float = 0.99,
    horizon: int = 4,
    s_particles: int = 1,
    alpha_cvar: float = 0.85,
    lambda_pars: float = 0.005,
    tau_r: float = 0.2,
    use_linear_feedback: bool = True,
    start_sampler=None,
) -> tuple[StrategyGraph, torch.Tensor]:
    """Optimize a batch of StrategyGraph candidates on J_imag(G^(0..H)) with canonicalized Adam.

    When `start_sampler` is provided, resamples fresh `(e_s, h_s, z_s, p_s)` on every step to prevent
    overfitting to a small fixed set of start states.
    """
    if n_steps <= 0:
        with torch.no_grad():
            sc, _ = compute_imagination_objective(
                wm, critic, seed_graphs, e_starts, h_starts, z_starts, p_starts,
                gamma=gamma, horizon=horizon, s_particles=s_particles,
                alpha_cvar=alpha_cvar, lambda_pars=lambda_pars, tau_r=tau_r,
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

    try:
        K = nn.Parameter(seed_graphs.K.detach().clone())
        U = nn.Parameter(seed_graphs.U.detach().clone())
        E = nn.Parameter(seed_graphs.E.detach().clone())
        b = nn.Parameter(seed_graphs.b.detach().clone())
        assert seed_graphs.W is not None
        if use_linear_feedback:
            W = nn.Parameter(seed_graphs.W.detach().clone())
            params = [K, U, E, b, W]
        else:
            W = torch.zeros_like(seed_graphs.W.detach())
            params = [K, U, E, b]
        opt = torch.optim.Adam(params, lr=lr)
        last_scores = torch.zeros(seed_graphs.batch_size, device=seed_graphs.device)
        for step_idx in range(n_steps):
            opt.zero_grad()
            cur = StrategyGraph(K=K, U=U, E=E, b=b, W=W)
            if start_sampler is not None and step_idx > 0:
                e_s, h_s, z_s, p_s = start_sampler(cur.detach())
            else:
                e_s, h_s, z_s, p_s = e_starts, h_starts, z_starts, p_starts
            scores, _ = compute_imagination_objective(
                wm, critic, cur, e_s, h_s, z_s, p_s,
                gamma=gamma, horizon=horizon, s_particles=s_particles,
                alpha_cvar=alpha_cvar, lambda_pars=lambda_pars, tau_r=tau_r,
            )
            (-scores.sum()).backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            with torch.no_grad():
                c = StrategyGraph(K=K.data, U=U.data, E=E.data, b=b.data, W=W.data).canonicalize()
                K.data.copy_(c.K)
                U.data.copy_(c.U)
                E.data.copy_(c.E)
                b.data.copy_(c.b)
                if use_linear_feedback:
                    W.data.copy_(c.W)
            last_scores = scores.detach()
        out = StrategyGraph(K=K.detach(), U=U.detach(), E=E.detach(), b=b.detach(), W=W.detach()).canonicalize()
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
    """Persistent single-graph Adam actor for smooth cumulative improvement alongside UCB/LCB elitism."""

    def __init__(
        self,
        init_graph: StrategyGraph,
        *,
        lr: float = 5e-3,
        use_linear_feedback: bool = True,
    ):
        assert init_graph.batch_size == 1
        assert init_graph.W is not None
        self.lr = float(lr)
        self.use_linear_feedback = bool(use_linear_feedback)
        self.K = nn.Parameter(init_graph.K.detach().clone())
        self.U = nn.Parameter(init_graph.U.detach().clone())
        self.E = nn.Parameter(init_graph.E.detach().clone())
        self.b = nn.Parameter(init_graph.b.detach().clone())
        if self.use_linear_feedback:
            self.W: torch.Tensor = nn.Parameter(init_graph.W.detach().clone())
            self._params = [self.K, self.U, self.E, self.b, self.W]
        else:
            self.W = torch.zeros_like(init_graph.W.detach())
            self._params = [self.K, self.U, self.E, self.b]
        self.opt = torch.optim.Adam(self._params, lr=self.lr)

    def graph(self) -> StrategyGraph:
        return StrategyGraph(
            K=self.K.detach(), U=self.U.detach(), E=self.E.detach(), b=self.b.detach(), W=self.W.detach()
        ).canonicalize()

    @torch.no_grad()
    def sync_from(self, g: StrategyGraph) -> None:
        assert g.batch_size == 1 and g.W is not None
        gc = g.detach().to(self.K.device).canonicalize()
        self.K.data.copy_(gc.K)
        self.U.data.copy_(gc.U)
        self.E.data.copy_(gc.E)
        self.b.data.copy_(gc.b)
        if self.use_linear_feedback:
            self.W.data.copy_(gc.W)
        else:
            self.W.zero_()
        self.opt = torch.optim.Adam(self._params, lr=self.lr)

    def update(
        self,
        wm: WorldModel,
        critic: PopArtTQCCritic,
        start_sampler,
        *,
        n_steps: int = 24,
        gamma: float = 0.99,
        horizon: int = 4,
        s_particles: int = 1,
        alpha_cvar: float = 0.85,
        lambda_pars: float = 0.005,
        tau_r: float = 0.2,
    ) -> float:
        wm_req = [p.requires_grad for p in wm.parameters()]
        cr_req = [p.requires_grad for p in critic.parameters()]
        for p in wm.parameters():
            p.requires_grad_(False)
        for p in critic.parameters():
            p.requires_grad_(False)
        wm_was_train, cr_was_train = wm.training, critic.training
        wm.eval()
        critic.eval()
        last_score = 0.0
        try:
            for _ in range(int(n_steps)):
                cur = StrategyGraph(K=self.K, U=self.U, E=self.E, b=self.b, W=self.W)
                e_s, h_s, z_s, p_s = start_sampler(cur.detach())
                self.opt.zero_grad()
                scores, _ = compute_imagination_objective(
                    wm, critic, cur, e_s, h_s, z_s, p_s,
                    gamma=gamma, horizon=horizon, s_particles=s_particles,
                    alpha_cvar=alpha_cvar, lambda_pars=lambda_pars, tau_r=tau_r,
                )
                (-scores.mean()).backward()
                torch.nn.utils.clip_grad_norm_(self._params, 5.0)
                self.opt.step()
                with torch.no_grad():
                    c = StrategyGraph(
                        K=self.K.data, U=self.U.data, E=self.E.data, b=self.b.data, W=self.W.data
                    ).canonicalize()
                    self.K.data.copy_(c.K)
                    self.U.data.copy_(c.U)
                    self.E.data.copy_(c.E)
                    self.b.data.copy_(c.b)
                    if self.use_linear_feedback:
                        self.W.data.copy_(c.W)
                last_score = float(scores[0].item())
        finally:
            for p, r in zip(wm.parameters(), wm_req):
                p.requires_grad_(r)
            for p, r in zip(critic.parameters(), cr_req):
                p.requires_grad_(r)
            if wm_was_train:
                wm.train()
            if cr_was_train:
                critic.train()
        return last_score

    def state_dict(self) -> dict:
        return {
            "graph": self.graph().state_dict(),
            "opt": self.opt.state_dict(),
            "lr": self.lr,
            "use_linear_feedback": self.use_linear_feedback,
        }

    def load_state_dict(self, d: dict) -> None:
        g = StrategyGraph.from_state_dict(d["graph"], device=self.K.device)
        self.sync_from(g)
        self.opt.load_state_dict(d["opt"])
