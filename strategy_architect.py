"""StrategyArchitect (v2 Minimal Core + J_imag Hyper-Actor Mode).

Supports both:
  - Pure AWR behavioral supervision (arch_polish)
  - J_imag-trained hyper-actor (architect_only): diagonal tanh-squashed Gaussian edit head,
    normalized round conditioning r_frac, forward-only test-and-fix rounds (zero BPTT across
    rounds), differentiable tangent-space/ST-clamp residual updates, and RBF action diversity.
"""

from __future__ import annotations

import math

import torch
from torch.distributions import Normal
import torch.nn as nn
import torch.nn.functional as F

from strategy_critic import PopArtTQCCritic, compute_imagination_objective
from strategy_graph import StrategyGraph, apply_graph_delta_diff
from world_motor import WorldModel


def tanh_normal_sample_and_logprob(
    mu: torch.Tensor,
    log_std: torch.Tensor,
    *,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reparameterized tanh-squashed Gaussian sample & numerically stable per-element log_prob.

    Uses exact identity log(1 - tanh(x)^2) = 2 * (log(2) - x - softplus(-2x)) so log_prob stays
    finite and accurate even for large |raw| (e.g., +/-8.0).
    """
    ls = log_std.clamp(-4.0, 1.0)
    dist = Normal(mu, ls.exp())
    raw = mu if deterministic else dist.rsample()
    d_tilde = torch.tanh(raw)
    log_det = 2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))
    log_prob = dist.log_prob(raw) - log_det
    return d_tilde, log_prob


class _EdgeBiasedAttnBlock(nn.Module):
    """Permutation-equivariant Graphormer-style node attention block with edge bias."""

    def __init__(self, d_a: int, n_heads: int = 4):
        super().__init__()
        assert d_a % n_heads == 0
        self.d_a = d_a
        self.n_heads = n_heads
        self.d_head = d_a // n_heads
        self.ln1 = nn.LayerNorm(d_a)
        self.qkv = nn.Linear(d_a, 3 * d_a)
        self.edge_proj = nn.Linear(1, n_heads)
        self.out_proj = nn.Linear(d_a, d_a)
        self.ln2 = nn.LayerNorm(d_a)
        self.ffn = nn.Sequential(nn.Linear(d_a, 2 * d_a), nn.SiLU(), nn.Linear(2 * d_a, d_a))

    def forward(self, x: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        B, M, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        e_bias = self.edge_proj(E.unsqueeze(-1)).permute(0, 3, 1, 2)  # [B, H, M, M]
        attn = F.softmax(scores + e_bias, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, M, D)
        x = x + self.out_proj(out)
        x = x + self.ffn(self.ln2(x))
        return x


class StrategyArchitect(nn.Module):
    """Permutation-equivariant stochastic Strategy Graph rewriter."""

    def __init__(
        self,
        d_z: int,
        d_a: int,
        m_max: int,
        *,
        d_model: int = 96,
        n_heads: int = 4,
        n_layers: int = 2,
        n_latents: int = 8,
        use_linear_feedback: bool = True,
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.d_a = int(d_a)
        self.m_max = int(m_max)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.use_linear_feedback = bool(use_linear_feedback)
        self.d_w_flat = self.d_a * self.d_z

        # Node token input: [K (d_z), U (d_a), (W/3 if enabled), b/8.0 (1), edge_in_mean (1), edge_out_mean (1)]
        node_dim = self.d_z + self.d_a + (self.d_w_flat if self.use_linear_feedback else 0) + 3
        self.node_in = nn.Linear(node_dim, self.d_model)
        # Normalized refinement round conditioning r_frac in [0, 1]
        self.round_emb = nn.Linear(1, self.d_model)
        # Trajectory frame input: [z_t (d_z), a_t (d_a), r_norm (1), adv_norm (1), p_t (m_max)]
        self.frame_in = nn.Linear(self.d_z + self.d_a + 2 + self.m_max, self.d_model)
        self.latents = nn.Parameter(torch.randn(1, n_latents, self.d_model) * 0.02)

        # Perceiver cross-attn (latents <- frames)
        self.perc_q = nn.Linear(self.d_model, self.d_model)
        self.perc_kv = nn.Linear(self.d_model, 2 * self.d_model)
        self.perc_out = nn.Linear(self.d_model, self.d_model)
        self.perc_ln = nn.LayerNorm(self.d_model)

        # Node cross-attn into Perceiver evidence & optional peer_G
        self.ev_q = nn.Linear(self.d_model, self.d_model)
        self.ev_kv = nn.Linear(self.d_model, 2 * self.d_model)
        self.ev_out = nn.Linear(self.d_model, self.d_model)
        self.ev_ln = nn.LayerNorm(self.d_model)

        self.peer_q = nn.Linear(self.d_model, self.d_model)
        self.peer_kv = nn.Linear(self.d_model, 2 * self.d_model)
        self.peer_out = nn.Linear(self.d_model, self.d_model)
        self.peer_ln = nn.LayerNorm(self.d_model)

        self.blocks = nn.ModuleList([_EdgeBiasedAttnBlock(self.d_model, n_heads=n_heads) for _ in range(n_layers)])
        self.out_ln = nn.LayerNorm(self.d_model)

        # Diagonal tanh-squashed Gaussian edit heads (mu small-init std=0.01, log_std bias=-1.5)
        self.head_K = nn.Linear(self.d_model, 2 * self.d_z)
        self.head_U = nn.Linear(self.d_model, 2 * self.d_a)
        self.head_b = nn.Linear(self.d_model, 2)
        self.head_W = nn.Linear(self.d_model, 2 * self.d_w_flat) if self.use_linear_feedback else None
        self.edge_q = nn.Linear(self.d_model, 16)
        self.edge_k = nn.Linear(self.d_model, 16)
        self.head_E_ls = nn.Linear(self.d_model, 1)

        init_heads = [(self.head_K, self.d_z), (self.head_U, self.d_a), (self.head_b, 1)]
        if self.head_W is not None:
            init_heads.append((self.head_W, self.d_w_flat))
        for head, d_half in init_heads:
            nn.init.normal_(head.weight[:d_half], mean=0.0, std=0.01)
            nn.init.zeros_(head.bias[:d_half])
            nn.init.normal_(head.weight[d_half:], mean=0.0, std=0.01)
            nn.init.constant_(head.bias[d_half:], -1.5)
        nn.init.normal_(self.edge_q.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.edge_q.bias)
        nn.init.normal_(self.head_E_ls.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.head_E_ls.bias, -1.5)

        # Per-node residual gate sigmoid(gate_logit - 2.0) (~0.12 at init)
        self.gate_head = nn.Linear(self.d_model, 5 if self.use_linear_feedback else 4)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

    def _embed_nodes(self, g: StrategyGraph) -> torch.Tensor:
        e_in = g.E.mean(dim=1, keepdim=False).unsqueeze(-1)   # [B, M, 1]
        e_out = g.E.mean(dim=2, keepdim=True)                 # [B, M, 1]
        b_scaled = (g.b / 8.0).unsqueeze(-1)                  # [B, M, 1]
        parts = [g.K, g.U]
        if self.use_linear_feedback:
            assert g.W is not None
            parts.append(g.W.reshape(g.batch_size, g.m_max, self.d_w_flat) / 3.0)
        parts.extend([b_scaled, e_in, e_out])
        return self.node_in(torch.cat(parts, dim=-1))

    def _cross_attn(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        q_proj: nn.Linear,
        kv_proj: nn.Linear,
        out_proj: nn.Linear,
        *,
        key_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Lq, D = q_in.shape
        Lk = kv_in.shape[1]
        q = q_proj(q_in).view(B, Lq, self.n_heads, self.d_head).transpose(1, 2)
        k, v = kv_proj(kv_in).chunk(2, dim=-1)
        k = k.view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if key_bias is not None:
            scores = scores + key_bias.unsqueeze(1).unsqueeze(2)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, Lq, D)
        return out_proj(out)

    def forward_stochastic(
        self,
        g_parent: StrategyGraph,
        traj_frames: torch.Tensor,
        traj_mask: torch.Tensor,
        *,
        peer_G: StrategyGraph | None = None,
        r_frac: float = 0.0,
        deterministic: bool = False,
    ) -> tuple[StrategyGraph, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Emit rewritten StrategyGraph via differentiable tangent/ST-clamp update + (log_prob, ov_loss, mean_log_std)."""
        B = g_parent.batch_size
        x = self._embed_nodes(g_parent)
        r_t = torch.full((B, 1, 1), float(r_frac), device=x.device, dtype=x.dtype)
        x = x + self.round_emb(r_t)

        # Perceiver trajectory compression O(N * T)
        f_emb = self.frame_in(traj_frames)
        f_bias = (1.0 - traj_mask.to(f_emb.dtype)) * (-1e4)
        lat = self.latents.expand(B, -1, -1)
        lat = self.perc_ln(lat + self._cross_attn(lat, f_emb, self.perc_q, self.perc_kv, self.perc_out, key_bias=f_bias))

        # Nodes read compressed rollout evidence
        x = self.ev_ln(x + self._cross_attn(x, lat, self.ev_q, self.ev_kv, self.ev_out))

        # Optional peer_G attention with -8 * relu(-6 - b) key bias suppressing inactive peer slots
        if peer_G is not None:
            p_emb = self._embed_nodes(peer_G)
            p_bias = -8.0 * F.relu(-6.0 - peer_G.b)
            x = self.peer_ln(x + self._cross_attn(x, p_emb, self.peer_q, self.peer_kv, self.peer_out, key_bias=p_bias))

        for blk in self.blocks:
            x = blk(x, g_parent.E)
        x = self.out_ln(x)

        gates = torch.sigmoid(self.gate_head(x) - 2.0).unbind(dim=-1)  # 4 or 5 x [B, M]

        mu_K, ls_K = self.head_K(x).chunk(2, dim=-1)
        mu_U, ls_U = self.head_U(x).chunk(2, dim=-1)
        mu_b, ls_b = self.head_b(x).chunk(2, dim=-1)
        mu_b, ls_b = mu_b.squeeze(-1), ls_b.squeeze(-1)
        mu_E = torch.matmul(self.edge_q(x), self.edge_k(x).transpose(-2, -1)) / math.sqrt(16.0)
        e_ls_node = self.head_E_ls(x).squeeze(-1)  # [B, M]
        ls_E = 0.5 * (e_ls_node.unsqueeze(-1) + e_ls_node.unsqueeze(-2))  # [B, M, M]

        dK, lp_K = tanh_normal_sample_and_logprob(mu_K, ls_K, deterministic=deterministic)
        dU, lp_U = tanh_normal_sample_and_logprob(mu_U, ls_U, deterministic=deterministic)
        dE, lp_E = tanh_normal_sample_and_logprob(mu_E, ls_E, deterministic=deterministic)
        db, lp_b = tanh_normal_sample_and_logprob(mu_b, ls_b, deterministic=deterministic)

        lp_sum = (
            lp_K.reshape(B, -1).sum(dim=-1)
            + lp_U.reshape(B, -1).sum(dim=-1)
            + lp_E.reshape(B, -1).sum(dim=-1)
            + lp_b.reshape(B, -1).sum(dim=-1)
        )
        n_dims = float(dK[0].numel() + dU[0].numel() + dE[0].numel() + db[0].numel())
        ls_terms = [
            ls_K.clamp(-4.0, 1.0).mean(),
            ls_U.clamp(-4.0, 1.0).mean(),
            ls_E.clamp(-4.0, 1.0).mean(),
            ls_b.clamp(-4.0, 1.0).mean(),
        ]

        if self.head_W is not None:
            mu_W, ls_W = self.head_W(x).chunk(2, dim=-1)
            mu_W = mu_W.view(B, self.m_max, self.d_a, self.d_z)
            ls_W = ls_W.view(B, self.m_max, self.d_a, self.d_z)
            dW, lp_W = tanh_normal_sample_and_logprob(mu_W, ls_W, deterministic=deterministic)
            K_new, U_new, E_new, b_new, W_new, ov_loss = apply_graph_delta_diff(
                g_parent, dK, dU, dE, db, gates, dW_raw=dW
            )
            lp_sum = lp_sum + lp_W.reshape(B, -1).sum(dim=-1)
            n_dims = n_dims + float(dW[0].numel())
            ls_terms.append(ls_W.clamp(-4.0, 1.0).mean())
        else:
            K_new, U_new, E_new, b_new, ov_loss = apply_graph_delta_diff(g_parent, dK, dU, dE, db, gates)
            W_new = None

        log_prob = lp_sum / max(1.0, n_dims)
        ls_cat_mean = sum(ls_terms) / float(len(ls_terms))

        return StrategyGraph(K=K_new, U=U_new, E=E_new, b=b_new, W=W_new), log_prob, ov_loss, ls_cat_mean

    def forward(
        self,
        g_parent: StrategyGraph,
        traj_frames: torch.Tensor,
        traj_mask: torch.Tensor,
        *,
        peer_G: StrategyGraph | None = None,
        r_frac: float = 0.0,
        deterministic: bool = True,
    ) -> StrategyGraph:
        g_out, _, _, _ = self.forward_stochastic(
            g_parent, traj_frames, traj_mask,
            peer_G=peer_G, r_frac=r_frac, deterministic=deterministic,
        )
        return g_out


@torch.no_grad()
def build_imagined_trace(
    wm: WorldModel,
    critic: PopArtTQCCritic,
    graphs: StrategyGraph,
    e_starts: torch.Tensor,
    h_starts: torch.Tensor,
    z_starts: torch.Tensor,
    p_starts: torch.Tensor,
    *,
    h_trace: int = 4,
    tau_r: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward-only no_grad imagined rollout trace `[B, M_start * H_trace, d_z + d_a + 2 + M_max]`."""
    B, M_s, _ = z_starts.shape
    N = B * M_s
    g_rep = graphs.detach().repeat_interleave(M_s)
    e_cur = e_starts.reshape(N, wm.d_e)
    h_cur = h_starts.reshape(N, wm.d_h)
    z_cur = z_starts.reshape(N, wm.d_z)
    p_prev = p_starts.reshape(N, graphs.m_max)

    s_rew = wm.rew_popart.scale.clamp(min=1e-2)
    s_ret = critic.ret_popart.scale.clamp(min=1e-2)

    step_frames: list[torch.Tensor] = []
    for _ in range(int(h_trace)):
        a_cur, p_cur = g_rep.route_step(z_cur, p_prev, tau_r=tau_r)
        e_next, h_next, z_next, r_hat, _ = wm.imagine_step(e_cur, h_cur, a_cur)
        q_m = critic.q_mean(z_cur, a_cur)
        _, v_m = critic.v_value(z_cur)
        adv_norm = ((q_m - v_m) / s_ret).clamp(-5.0, 5.0).unsqueeze(-1)
        r_norm = (r_hat / s_rew).clamp(-5.0, 5.0).unsqueeze(-1)
        step_frames.append(torch.cat([z_cur, a_cur, r_norm, adv_norm, p_cur], dim=-1))
        e_cur, h_cur, z_cur, p_prev = e_next, h_next, z_next, p_cur

    # [H_trace, B * M_s, D] -> [B, M_s * H_trace, D]
    frames = torch.stack(step_frames, dim=1).view(B, M_s * int(h_trace), -1)
    mask = torch.ones(B, M_s * int(h_trace), device=frames.device, dtype=frames.dtype)
    return frames, mask


def compute_rbf_action_diversity_loss(
    actions_flat: torch.Tensor,
    n_parents: int,
    n_drafts: int,
    *,
    sigma_div: float = 0.35,
) -> tuple[torch.Tensor, float]:
    """Permutation-invariant RBF repulsion across N_draft sibling drafts per parent."""
    if n_drafts <= 1:
        return torch.zeros((), device=actions_flat.device, dtype=actions_flat.dtype), 0.0
    a = actions_flat.view(n_parents, n_drafts, -1)  # [B_p, N_d, D]
    diff = a.unsqueeze(2) - a.unsqueeze(1)  # [B_p, N_d, N_d, D]
    d_sq = diff.pow(2).mean(dim=-1)  # [B_p, N_d, N_d]
    off_mask = 1.0 - torch.eye(n_drafts, device=a.device, dtype=a.dtype).unsqueeze(0)
    denom = float(n_drafts * (n_drafts - 1))
    l_div = (torch.exp(-d_sq / (2.0 * sigma_div * sigma_div)) * off_mask).sum(dim=(-2, -1)) / denom
    with torch.no_grad():
        rms = ((d_sq.clamp_min(1e-12).sqrt() * off_mask).sum(dim=(-2, -1)) / denom).mean().item()
    return l_div.mean(), float(rms)


def compute_architect_j_imag_loss(
    architect: StrategyArchitect,
    wm: WorldModel,
    critic: PopArtTQCCritic,
    g_parents: StrategyGraph,
    real_frames: torch.Tensor,
    real_mask: torch.Tensor,
    e_starts: torch.Tensor,
    h_starts: torch.Tensor,
    z_starts: torch.Tensor,
    p_starts: torch.Tensor,
    *,
    peer_G: StrategyGraph | None = None,
    n_drafts: int = 4,
    n_rounds: int = 2,
    horizon: int = 4,
    h_trace: int = 4,
    s_particles: int = 4,
    gamma: float = 0.99,
    alpha_cvar: float = 1.0,
    beta_unc: float = 0.0,
    lambda_pars: float = 0.005,
    alpha_ent: float = 1e-3,
    lambda_div: float = 0.02,
    lambda_ov: float = 1e-3,
    tau_r: float = 0.2,
    return_round_graphs: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Forward-only R-round J_imag hyper-actor loss on A_phi (zero BPTT across rounds; frozen WM & Critic)."""
    B_p = g_parents.batch_size
    N_d = int(n_drafts)
    R = max(1, int(n_rounds))
    B_tot = B_p * N_d

    # Freeze WorldModel & PopArtTQCCritic weights so zero unused gradients accumulate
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
        g_cur = g_parents.repeat_interleave(N_d)
        peer_exp = peer_G.repeat_interleave(N_d) if peer_G is not None else None
        rf_exp = real_frames.repeat_interleave(N_d, dim=0)
        rm_exp = real_mask.repeat_interleave(N_d, dim=0)

        e_exp = e_starts.repeat_interleave(N_d, dim=0)
        h_exp = h_starts.repeat_interleave(N_d, dim=0)
        z_exp = z_starts.repeat_interleave(N_d, dim=0)
        p_exp = p_starts.repeat_interleave(N_d, dim=0)

        M_s = z_starts.shape[1]
        z0_flat = z_exp.reshape(B_tot * M_s, wm.d_z)
        p0_flat = p_exp.reshape(B_tot * M_s, g_parents.m_max)

        round_losses: list[torch.Tensor] = []
        round_j_means: list[torch.Tensor] = []
        round_graphs: list[StrategyGraph] = []
        rms_list: list[float] = []
        ls_list: list[float] = []
        ov_list: list[float] = []

        for r in range(R):
            r_frac = float(r) / float(max(R - 1, 1))
            if r == 0:
                fr_in, mk_in = rf_exp, rm_exp
                g_in = g_cur
            else:
                g_in = g_cur.detach()
                fr_in, mk_in = build_imagined_trace(
                    wm, critic, g_in, e_exp, h_exp, z_exp, p_exp, h_trace=h_trace, tau_r=tau_r
                )

            g_r, log_prob_r, ov_r, mean_ls_r = architect.forward_stochastic(
                g_in, fr_in, mk_in, peer_G=peer_exp, r_frac=r_frac, deterministic=False
            )
            if return_round_graphs:
                round_graphs.append(g_r)

            j_r, _ = compute_imagination_objective(
                wm, critic, g_r, e_exp, h_exp, z_exp, p_exp,
                gamma=gamma, horizon=horizon, s_particles=s_particles,
                alpha_cvar=alpha_cvar, beta_unc=beta_unc, lambda_pars=lambda_pars, tau_r=tau_r,
            )

            # Action outputs on real initial states z_0 for permutation-invariant sibling diversity
            a0_r, _ = g_r.repeat_interleave(M_s).route_step(z0_flat, p0_flat, tau_r=tau_r)
            l_div_r, rms_r = compute_rbf_action_diversity_loss(a0_r.view(B_tot, -1), B_p, N_d)

            loss_r = -j_r.mean() + alpha_ent * log_prob_r.mean() + lambda_div * l_div_r + lambda_ov * ov_r
            round_losses.append(loss_r)
            round_j_means.append(j_r.detach())
            rms_list.append(rms_r)
            ls_list.append(float(mean_ls_r.detach().item()))
            ov_list.append(float(ov_r.detach().item()))
            g_cur = g_r

        total_loss = torch.stack(round_losses).mean()
        r_improve = float((round_j_means[-1] - round_j_means[0]).mean().item()) if R > 1 else 0.0
        metrics: dict = {
            "arch_loss": float(total_loss.item()),
            "arch_j_imag": float(round_j_means[-1].mean().item()),
            "r_improve": r_improve,
            "draft_act_rms": float(sum(rms_list) / len(rms_list)),
            "arch_log_std": float(sum(ls_list) / len(ls_list)),
            "arch_ov": float(sum(ov_list) / len(ov_list)),
        }
        if return_round_graphs:
            metrics["_round_graphs"] = round_graphs
        return total_loss, metrics
    finally:
        for p, req in zip(wm.parameters(), wm_req):
            p.requires_grad_(req)
        for p, req in zip(critic.parameters(), cr_req):
            p.requires_grad_(req)
        if wm_was_train:
            wm.train()
        if cr_was_train:
            critic.train()


@torch.no_grad()
def generate_architect_candidates(
    architect: StrategyArchitect,
    wm: WorldModel,
    critic: PopArtTQCCritic,
    g_parents: StrategyGraph,
    real_frames: torch.Tensor,
    real_mask: torch.Tensor,
    e_starts: torch.Tensor,
    h_starts: torch.Tensor,
    z_starts: torch.Tensor,
    p_starts: torch.Tensor,
    *,
    peer_G: StrategyGraph | None = None,
    n_drafts: int = 4,
    n_rounds: int = 2,
    horizon: int = 4,
    h_trace: int = 4,
    s_particles: int = 4,
    gamma: float = 0.99,
    alpha_cvar: float = 1.0,
    beta_unc: float = 0.0,
    lambda_pars: float = 0.005,
    tau_r: float = 0.2,
) -> tuple[StrategyGraph, torch.Tensor, dict[str, float]]:
    """Forward-only no_grad generation of B_parent * N_draft candidates picking best round per slot."""
    was_train = architect.training
    architect.eval()
    B_p = g_parents.batch_size
    N_d = int(n_drafts)
    R = max(1, int(n_rounds))
    B_tot = B_p * N_d

    g_cur = g_parents.repeat_interleave(N_d)
    peer_exp = peer_G.repeat_interleave(N_d) if peer_G is not None else None
    rf_exp = real_frames.repeat_interleave(N_d, dim=0)
    rm_exp = real_mask.repeat_interleave(N_d, dim=0)
    e_exp = e_starts.repeat_interleave(N_d, dim=0)
    h_exp = h_starts.repeat_interleave(N_d, dim=0)
    z_exp = z_starts.repeat_interleave(N_d, dim=0)
    p_exp = p_starts.repeat_interleave(N_d, dim=0)

    M_s = z_starts.shape[1]
    z0_flat = z_exp.reshape(B_tot * M_s, wm.d_z)
    p0_flat = p_exp.reshape(B_tot * M_s, g_parents.m_max)

    round_graphs: list[StrategyGraph] = []
    round_scores: list[torch.Tensor] = []
    for r in range(R):
        r_frac = float(r) / float(max(R - 1, 1))
        if r == 0:
            fr_in, mk_in = rf_exp, rm_exp
        else:
            fr_in, mk_in = build_imagined_trace(
                wm, critic, g_cur, e_exp, h_exp, z_exp, p_exp, h_trace=h_trace, tau_r=tau_r
            )
        g_r, _, _, _ = architect.forward_stochastic(
            g_cur, fr_in, mk_in, peer_G=peer_exp, r_frac=r_frac, deterministic=False
        )
        g_r = g_r.detach().canonicalize()
        sc_r, _ = compute_imagination_objective(
            wm, critic, g_r, e_exp, h_exp, z_exp, p_exp,
            gamma=gamma, horizon=horizon, s_particles=s_particles,
            alpha_cvar=alpha_cvar, beta_unc=beta_unc, lambda_pars=lambda_pars, tau_r=tau_r,
        )
        round_graphs.append(g_r)
        round_scores.append(sc_r)
        g_cur = g_r

    # Select best round per draft slot
    scores_mat = torch.stack(round_scores, dim=0)  # [R, B_tot]
    best_r_idx = scores_mat.argmax(dim=0)          # [B_tot]
    best_scores = scores_mat.max(dim=0).values     # [B_tot]

    chosen = [round_graphs[int(best_r_idx[i].item())].slice_single(i) for i in range(B_tot)]
    out_graphs = StrategyGraph.cat(chosen).detach().canonicalize()

    a0_out, _ = out_graphs.repeat_interleave(M_s).route_step(z0_flat, p0_flat, tau_r=tau_r)
    _, gen_rms = compute_rbf_action_diversity_loss(a0_out.view(B_tot, -1), B_p, N_d)
    r_imp = float((round_scores[-1] - round_scores[0]).mean().item()) if R > 1 else 0.0

    if was_train:
        architect.train()
    return out_graphs, best_scores.detach(), {
        "gen_r_improve": r_imp,
        "best_round": float(best_r_idx.float().mean().item()),
        "gen_act_rms": gen_rms,
    }


def compute_awr_loss(
    architect: StrategyArchitect,
    g_parent: StrategyGraph,
    traj_frames: torch.Tensor,
    traj_mask: torch.Tensor,
    winner_z: torch.Tensor,
    winner_act: torch.Tensor,
    winner_is_first: torch.Tensor,
    winner_valid: torch.Tensor,
    weights: torch.Tensor,
    *,
    peer_G: StrategyGraph | None = None,
    lambda_pars: float = 0.005,
    tau_r: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pure AWR behavioral cloning loss on verified (G_parent -> G_winner) improvements."""
    g_out = architect(g_parent, traj_frames, traj_mask, peer_G=peer_G, deterministic=True)
    a_pred, p_seq = g_out.route_sequence(winner_z, is_first=winner_is_first, tau_r=tau_r)
    step_mse = (a_pred - winner_act).pow(2).mean(dim=-1)  # [B, T]
    denom = winner_valid.sum(dim=-1).clamp(min=1.0)
    per_ex = (step_mse * winner_valid).sum(dim=-1) / denom  # [B]
    l_bc = (per_ex * weights).sum() / weights.sum().clamp(min=1e-6)

    p_bar = (p_seq * winner_valid.unsqueeze(-1)).sum(dim=1) / denom.unsqueeze(-1)
    h_norm = StrategyGraph.normalized_usage_entropy(p_bar).mean()
    total = l_bc + lambda_pars * h_norm
    return total, {
        "l_awr": float(l_bc.item()),
        "awr_eff_nodes": float(StrategyGraph.effective_active_nodes(p_bar).mean().item()),
    }
