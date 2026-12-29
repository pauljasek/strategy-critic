"""PopArt-TQC Strategy Critic (Q_psi) & Policy-Agnostic Scalar Reference Critic (Q_ref, V_ref)."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from popart import PopArtScale
from strategy_graph import StrategyGraph
from world_motor import mlp_ln_silu


class EdgeBiasedGTBlock(nn.Module):
    """Permutation-equivariant Graph Transformer block with additive edge and key-occupancy biases."""

    def __init__(self, d_c: int, n_heads: int = 4, ff_mult: int = 2):
        super().__init__()
        assert d_c % n_heads == 0, f"d_c={d_c} must be divisible by n_heads={n_heads}"
        self.d_c = int(d_c)
        self.n_heads = int(n_heads)
        self.d_head = self.d_c // self.n_heads

        self.ln1 = nn.LayerNorm(self.d_c)
        self.qkv = nn.Linear(self.d_c, 3 * self.d_c)
        self.out_proj = nn.Linear(self.d_c, self.d_c)

        self.ln2 = nn.LayerNorm(self.d_c)
        self.ff = nn.Sequential(
            nn.Linear(self.d_c, self.d_c * ff_mult),
            nn.SiLU(),
            nn.Linear(self.d_c * ff_mult, self.d_c),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        edge_bias: torch.Tensor | None = None,
        occ_key_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, L, d_c]
            edge_bias: optional [B, n_heads, L, L]
            occ_key_bias: optional [B, L] additive logit bias along the key dimension
        """
        B, L, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each [B, L, H, D]
        q = q.transpose(1, 2)  # [B, H, L, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B, H, L, L]
        if edge_bias is not None:
            logits = logits + edge_bias
        if occ_key_bias is not None:
            logits = logits + occ_key_bias[:, None, None, :]

        attn = F.softmax(logits, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, C)
        x = x + self.out_proj(out)
        x = x + self.ff(self.ln2(x))
        return x


class PopArtTQCStrategyCritic(nn.Module):
    """Distributional PopArt-TQC Strategy Critic (5 heads x 16 quantiles) + Scalar IQL Reference Heads.

    Set `n_quant=1` for Ablation A3 (Scalar PopArt MSE Q_psi baseline check).
    """

    def __init__(
        self,
        d_z: int = 64,
        d_act: int = 2,
        d_u: int = 16,
        d_c: int = 96,
        n_ens: int = 5,
        n_quant: int = 16,
        n_vref: int = 3,
        prior_scale: float = 0.25,
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.d_act = int(d_act)
        self.d_u = int(d_u)
        self.d_c = int(d_c)
        self.n_ens = int(n_ens)
        self.n_quant = int(n_quant)
        self.n_vref = int(n_vref)
        self.prior_scale = float(prior_scale)

        taus = (torch.arange(self.n_quant, dtype=torch.float32) + 0.5) / self.n_quant
        self.register_buffer("taus", taus)
        self.ret_popart = PopArtScale()

        # Permutation-equivariant [CLS] Graph Encoder F_psi (takes [K, U, b/8.0])
        self.node_in = nn.Linear(self.d_z + self.d_u + 1, self.d_c)
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.d_c) * 0.02)
        self.edge_bias = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 4))
        self.gt_layers = nn.ModuleList([EdgeBiasedGTBlock(self.d_c, n_heads=4) for _ in range(2)])

        # PopArt-TQC quantile heads conditioned on (z_t, a_t, g_G, g_active(p_t))
        self.q_trunks = nn.ModuleList(
            [mlp_ln_silu(self.d_z + self.d_act + 2 * self.d_c, [128, 128], 128) for _ in range(self.n_ens)]
        )
        self.q_outs = nn.ModuleList([nn.Linear(128, self.n_quant) for _ in range(self.n_ens)])

        # Frozen randomized prior bypassing F_psi so OOD graphs induce genuine sigma_epi
        # raw_nodes = [K, U, b/8.0, e_in, e_out] -> dim = d_z + d_u + 3
        d_raw = self.d_z + self.d_u + 3
        self.prior_mlp = mlp_ln_silu(self.d_z + self.d_act + 2 * d_raw, [64], self.n_ens)
        self.prior_mlp.requires_grad_(False)

        # Policy-agnostic Scalar PopArt Reference Heads (IQL)
        self.q_ref_trunk = mlp_ln_silu(self.d_z + self.d_act, [128, 128], 128)
        self.q_ref_out = nn.Linear(128, 1)
        self.v_ref_trunks = nn.ModuleList(
            [mlp_ln_silu(self.d_z, [128, 128], 128) for _ in range(self.n_vref)]
        )
        self.v_ref_outs = nn.ModuleList([nn.Linear(128, 1) for _ in range(self.n_vref)])

    def make_target_copy(self) -> "PopArtTQCStrategyCritic":
        target = copy.deepcopy(self)
        target.requires_grad_(False)
        target.eval()
        return target

    def all_popart_layers(
        self,
        target_critic: "PopArtTQCStrategyCritic | None" = None,
    ) -> list[nn.Linear]:
        """Returns online + target output layers (explicitly excluding frozen prior_mlp)."""
        layers: list[nn.Linear] = list(self.q_outs) + [self.q_ref_out] + list(self.v_ref_outs)
        if target_critic is not None:
            layers += (
                list(target_critic.q_outs)
                + [target_critic.q_ref_out]
                + list(target_critic.v_ref_outs)
            )
        return layers

    def encode_graph_nodes(self, G: StrategyGraph) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = G.K.shape
        x_nodes = self.node_in(torch.cat([G.K, G.U, (G.b / 8.0).unsqueeze(-1)], dim=-1))
        x = torch.cat([self.cls_token.expand(B, 1, -1), x_nodes], dim=1)  # [B, 1 + M, d_c]

        # Pad edge bias with 0 for [CLS]; suppress unused slots (b < -6.0) by up to -16 logits
        e_b = torch.zeros(B, 4, M + 1, M + 1, device=G.K.device, dtype=G.K.dtype)
        e_b[:, :, 1:, 1:] = self.edge_bias(G.E.clamp(-2.5, 2.5).unsqueeze(-1)).permute(0, 3, 1, 2)
        occ_b = torch.zeros(B, M + 1, device=G.K.device, dtype=G.K.dtype)
        occ_b[:, 1:] = -8.0 * F.relu(-6.0 - G.b)

        for layer in self.gt_layers:
            x = layer(x, edge_bias=e_b, occ_key_bias=occ_b)
        return x[:, 1:], x[:, 0]  # H_nodes: [B, M, d_c], g_G ([CLS]): [B, d_c]

    def _raw_node_features(self, G: StrategyGraph) -> tuple[torch.Tensor, torch.Tensor]:
        w = torch.sigmoid(4.0 * (G.b + 6.5))  # soft b-activity in (0, 1)
        w_norm = w / (w.sum(dim=1, keepdim=True) + 1e-6)
        E_c = G.E.clamp(-2.5, 2.5)
        e_in = torch.einsum("bi,bij->bj", w_norm, E_c).unsqueeze(-1)
        e_out = torch.einsum("bj,bij->bi", w_norm, E_c).unsqueeze(-1)
        raw_nodes = torch.cat([G.K, G.U, (G.b / 8.0).unsqueeze(-1), e_in, e_out], dim=-1)
        g_raw_mean = torch.einsum("bm,bmd->bd", w_norm, raw_nodes)
        return raw_nodes, g_raw_mean

    def _frozen_prior(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        p_t: torch.Tensor,
        G: StrategyGraph,
        *,
        raw_nodes: torch.Tensor | None = None,
        g_raw_mean: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if raw_nodes is None or g_raw_mean is None:
            raw_nodes, g_raw_mean = self._raw_node_features(G)
        g_raw_active = torch.einsum("bm,bmd->bd", p_t, raw_nodes)
        with torch.no_grad():
            prior = self.prior_mlp(torch.cat([z_t, a_t, g_raw_mean, g_raw_active], dim=-1))
        return self.prior_scale * prior.unsqueeze(-1)  # [B, E, 1] in normalized space

    def forward_quantiles_from_encoded(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        p_t: torch.Tensor,
        G: StrategyGraph,
        H_nodes: torch.Tensor,
        g_G: torch.Tensor,
        *,
        raw_nodes: torch.Tensor | None = None,
        g_raw_mean: torch.Tensor | None = None,
        struct_grad_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate quantile heads given pre-encoded `(H_nodes, g_G)` with optional structural-gradient gate.

        At `struct_grad_scale = alpha_q = 0.0`, `g_G` and `g_active` are detached so G receives
        100% exact TQC action gradients dQ/da_h with zero F_psi critic-hacking; as `alpha_q -> 1.0`,
        structural gradients dQ/d(g_G, g_active) unlock smoothly.
        """
        g_active = torch.einsum("bm,bmd->bd", p_t, H_nodes)
        if struct_grad_scale < 1.0:
            a_s = max(0.0, float(struct_grad_scale))
            g_G_opt = a_s * g_G + (1.0 - a_s) * g_G.detach()
            g_act_opt = a_s * g_active + (1.0 - a_s) * g_active.detach()
        else:
            g_G_opt = g_G
            g_act_opt = g_active
        inp = torch.cat([z_t, a_t, g_G_opt, g_act_opt], dim=-1)
        q_learned = torch.stack([out(tr(inp)) for tr, out in zip(self.q_trunks, self.q_outs)], dim=1)
        q_norm = q_learned + self._frozen_prior(
            z_t, a_t, p_t, G, raw_nodes=raw_nodes, g_raw_mean=g_raw_mean
        )
        q_real = q_norm * self.ret_popart.scale

        head_means = q_real.mean(dim=-1)                    # [B, E]
        q_mean = head_means.mean(dim=-1)                    # [B]
        sigma_epi = head_means.std(dim=-1, unbiased=False)  # [B]
        return q_norm, q_real, q_mean, sigma_epi

    def forward_quantiles(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        p_t: torch.Tensor,
        G: StrategyGraph,
        *,
        struct_grad_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Conditioned on post-routing p_t (the Markovian graph state governing t+1 onward)."""
        H_nodes, g_G = self.encode_graph_nodes(G)
        return self.forward_quantiles_from_encoded(
            z_t, a_t, p_t, G, H_nodes, g_G, struct_grad_scale=struct_grad_scale
        )

    def truncated_or_cvar(
        self,
        q_real: torch.Tensor,
        drop_top_frac: float = 0.125,
        alpha_cvar: float = 1.0,
    ) -> torch.Tensor:
        """Compute TQC truncated quantile mean (alpha_cvar >= 1.0) or lower-tail CVaR_alpha."""
        B = q_real.shape[0]
        atoms, _ = q_real.reshape(B, -1).sort(dim=-1)  # [B, N_ens * K_quant]
        n_total = atoms.shape[-1]
        if isinstance(alpha_cvar, torch.Tensor):
            out = []
            for i in range(B):
                ac = float(alpha_cvar[i].item())
                frac = ac if ac < 1.0 else (1.0 - drop_top_frac)
                k_keep = max(1, min(n_total, int(round(n_total * frac))))
                out.append(atoms[i, :k_keep].mean())
            return torch.stack(out, dim=0)
        frac = alpha_cvar if alpha_cvar < 1.0 else (1.0 - drop_top_frac)
        k_keep = max(1, min(n_total, int(round(n_total * frac))))
        return atoms[:, :k_keep].mean(dim=-1)

    def ref_values(self, z_t: torch.Tensor, a_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (Q_ref, V_ref_mean, V_ref_min) in real return units."""
        s = self.ret_popart.scale
        q_ref = self.q_ref_out(self.q_ref_trunk(torch.cat([z_t, a_t], dim=-1))).squeeze(-1) * s
        v_all = torch.stack(
            [out(tr(z_t)).squeeze(-1) for tr, out in zip(self.v_ref_trunks, self.v_ref_outs)],
            dim=-1,
        ) * s
        return q_ref, v_all.mean(dim=-1), v_all.min(dim=-1).values

    def ref_values_norm(
        self, z_t: torch.Tensor, a_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (q_ref_norm [B], v_all_norm [B, n_vref]) in PopArt-normalized units."""
        q_ref_n = self.q_ref_out(self.q_ref_trunk(torch.cat([z_t, a_t], dim=-1))).squeeze(-1)
        v_all_n = torch.stack(
            [out(tr(z_t)).squeeze(-1) for tr, out in zip(self.v_ref_trunks, self.v_ref_outs)],
            dim=-1,
        )
        return q_ref_n, v_all_n

    @torch.no_grad()
    def compute_blame_signals(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        r_t: torch.Tensor,
        c_t: torch.Tensor,
        z_next: torch.Tensor,
        gamma: float = 0.99,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact unbiased telescoping decomposition using consistent V_ref_min (matching Q_ref target):
            Delta_pol = Q_ref(z_t, a_t) - V_ref_min(z_t)
            Delta_env = r_t + gamma * c_t * V_ref_min(z_{t+1}) - Q_ref(z_t, a_t)
        Preserves E[Delta_env | z_t, a_t] = 0 and Delta_pol + Delta_env = delta_t.
        Returns (delta_pol, delta_env, v_min_t).
        """
        q_ref_t, _, v_min_t = self.ref_values(z_t, a_t)
        _, _, v_min_next = self.ref_values(z_next, torch.zeros_like(a_t))
        delta_pol = q_ref_t - v_min_t
        delta_env = r_t + gamma * c_t * v_min_next - q_ref_t
        return delta_pol, delta_env, v_min_t


def quantile_huber_loss(
    q_norm: torch.Tensor,
    target_atoms_norm: torch.Tensor,
    taus: torch.Tensor,
    *,
    head_mask: torch.Tensor | None = None,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Pairwise TQC quantile Huber loss (or masked scalar MSE when K_quant == 1).

    Args:
        q_norm: [B, E, K] predicted normalized quantiles
        target_atoms_norm: [B, M_tgt] target normalized atoms (M_tgt=1 for MC RTG, or 70 for TQC TD)
        taus: [K] quantile midpoints
        head_mask: optional [B, E] Bernoulli bootstrap mask in {0, 1}
    """
    B, E, K = q_norm.shape
    if K == 1:
        # Scalar PopArt MSE fallback (Ablation A3)
        tgt_scalar = target_atoms_norm.mean(dim=-1, keepdim=True)  # [B, 1]
        err = (q_norm.squeeze(-1) - tgt_scalar).pow(2)  # [B, E]
        if head_mask is not None:
            return (err * head_mask).sum() / head_mask.sum().clamp(min=1.0)
        return err.mean()

    # Pairwise TD errors: u = target - pred, shape [B, E, K, M_tgt]
    u = target_atoms_norm[:, None, None, :] - q_norm.unsqueeze(-1)
    abs_u = u.abs()
    huber = torch.where(abs_u <= kappa, 0.5 * u.pow(2), kappa * (abs_u - 0.5 * kappa))
    weight = torch.abs(taus.view(1, 1, K, 1) - (u.detach() < 0.0).to(u.dtype))
    per_head = (weight * huber).mean(dim=(-2, -1))  # [B, E]
    if head_mask is not None:
        return (per_head * head_mask).sum() / head_mask.sum().clamp(min=1.0)
    return per_head.mean()


def iql_expectile_loss(
    v_all_norm: torch.Tensor,
    q_ref_target_norm: torch.Tensor,
    tau: float = 0.8,
) -> torch.Tensor:
    """Expectile regression loss for multi-head V_ref against detached Q_ref."""
    diff = q_ref_target_norm.detach().unsqueeze(-1) - v_all_norm  # [B, n_vref]
    weight = torch.where(diff > 0.0, tau, 1.0 - tau)
    return (weight * diff.pow(2)).mean()


def crn_pairwise_ranking_loss(
    pred_scores: torch.Tensor,
    empirical_returns: torch.Tensor,
    scale: float = 1.0,
    min_gap: float = 1e-3,
) -> torch.Tensor:
    """Smooth pairwise RankNet loss encouraging critic ordering to match empirical CRN returns."""
    N = pred_scores.shape[0]
    if N < 2:
        return torch.zeros((), device=pred_scores.device, dtype=pred_scores.dtype)
    s = max(float(scale), 1e-2)
    p_diff = (pred_scores.unsqueeze(1) - pred_scores.unsqueeze(0)) / s
    r_diff = empirical_returns.unsqueeze(1) - empirical_returns.unsqueeze(0)
    mask = r_diff > min_gap
    if not mask.any():
        return torch.zeros((), device=pred_scores.device, dtype=pred_scores.dtype)
    return F.softplus(-p_diff[mask]).mean()


def compute_ref_iql_loss(
    critic: PopArtTQCStrategyCritic,
    target_critic: PopArtTQCStrategyCritic,
    z_t: torch.Tensor,
    a_t: torch.Tensor,
    r_t: torch.Tensor,
    c_t: torch.Tensor,
    z_next: torch.Tensor,
    *,
    gamma: float = 0.99,
    iql_tau: float = 0.7,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Policy-agnostic Scalar PopArt IQL loss on 100% of the replay buffer.

    Bootstraps Q_ref from conservative target V_ref_min to prevent expectile over-optimism
    on noisy early trajectories. Returns (loss_ref, y_ref_real_targets, metrics).
    """
    s = critic.ret_popart.scale
    with torch.no_grad():
        _, _, v_next_min = target_critic.ref_values(z_next, torch.zeros_like(a_t))
        y_ref_real = r_t + gamma * c_t * v_next_min
        y_ref_norm = y_ref_real / s

    q_ref_norm, v_all_norm = critic.ref_values_norm(z_t, a_t)
    l_q_ref = F.mse_loss(q_ref_norm, y_ref_norm)
    l_v_ref = iql_expectile_loss(v_all_norm, q_ref_norm.detach(), tau=iql_tau)
    loss = l_q_ref + l_v_ref
    return loss, y_ref_real.detach(), {
        "l_q_ref": float(l_q_ref.item()),
        "l_v_ref": float(l_v_ref.item()),
    }


def compute_offpolicy_td_loss(
    critic: PopArtTQCStrategyCritic,
    target_critic: PopArtTQCStrategyCritic,
    wm_ema,
    graphs: StrategyGraph,
    z_seq: torch.Tensor,
    act_seq: torch.Tensor,
    rew_seq: torch.Tensor,
    cont_seq: torch.Tensor,
    is_first_seq: torch.Tensor,
    *,
    warmup_steps: int = 4,
    gamma: float = 0.99,
    drop_top_frac: float = 0.125,
    bootstrap_prob: float = 0.8,
    tau_r: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Cross-policy off-policy Bellman TD on 4-step-warmed sequences with consistent p_t -> p_{t+1}.

    Args:
        graphs: StrategyGraph batch [B, M, ...] paired 1-to-1 with sequences [B, T, ...], where T >= warmup_steps + 2.
    Returns:
        (l_td, y_td_mean_real, metrics)
    """
    B, T, _ = z_seq.shape
    assert T >= warmup_steps + 2, f"Sequence len {T} too short for warmup_steps={warmup_steps}"
    device = z_seq.device

    # Warm up p_{-1} over the first `warmup_steps` frames (resetting at is_first)
    with torch.no_grad():
        p_cur = torch.zeros(B, graphs.m_max, device=device, dtype=z_seq.dtype)
        for t in range(warmup_steps):
            reset = (1.0 - is_first_seq[:, t : t + 1]).to(z_seq.dtype)
            p_cur = p_cur * reset
            _, p_cur = graphs.route_step(z_seq[:, t], p_cur, tau_r=tau_r)

        # Target transition index t_idx = warmup_steps -> t_idx + 1
        t_idx = warmup_steps
        reset_t = (1.0 - is_first_seq[:, t_idx : t_idx + 1]).to(z_seq.dtype)
        p_prev = p_cur * reset_t
        _, p_t = graphs.route_step(z_seq[:, t_idx], p_prev, tau_r=tau_r)

        valid_trans = (1.0 - is_first_seq[:, t_idx + 1]) > 0.5
        if not valid_trans.any():
            return (
                torch.zeros((), device=device, dtype=z_seq.dtype),
                torch.zeros(0, device=device, dtype=z_seq.dtype),
                {"l_td": 0.0},
            )

        # Consistent next-step routing p_{t+1}, u_{t+1} = G.route_step(z_{t+1}, p_t)
        u_next, p_next = graphs.route_step(z_seq[:, t_idx + 1], p_t, tau_r=tau_r)
        a_next, _ = wm_ema.execute_dist(z_seq[:, t_idx + 1], u_next)
        _, q_next_real, _, _ = target_critic.forward_quantiles(z_seq[:, t_idx + 1], a_next, p_next, graphs)

        # TQC atom truncation: flatten [B, E, K] -> [B, E*K], sort, drop top drop_top_frac
        atoms_sorted, _ = q_next_real.reshape(B, -1).sort(dim=-1)
        n_total = atoms_sorted.shape[-1]
        k_keep = max(1, int(round(n_total * (1.0 - drop_top_frac)))) if critic.n_quant > 1 else n_total
        y_next_atoms = atoms_sorted[:, :k_keep]  # [B, k_keep]

        r_t = rew_seq[:, t_idx]
        c_t = cont_seq[:, t_idx]
        y_real_atoms = r_t.unsqueeze(-1) + gamma * c_t.unsqueeze(-1) * y_next_atoms
        y_norm_atoms = y_real_atoms / critic.ret_popart.scale

    # Online prediction on valid transitions
    z_t = z_seq[:, t_idx][valid_trans]
    a_t = act_seq[:, t_idx][valid_trans]
    p_t_v = p_t[valid_trans]
    g_v = graphs.index_select(torch.nonzero(valid_trans, as_tuple=False).squeeze(-1))
    y_norm_v = y_norm_atoms[valid_trans]
    y_real_mean_v = y_real_atoms[valid_trans].mean(dim=-1)

    q_norm, _, _, sigma_epi = critic.forward_quantiles(z_t, a_t, p_t_v, g_v)
    head_mask = (torch.rand(q_norm.shape[0], critic.n_ens, device=device) < bootstrap_prob).to(q_norm.dtype)
    # Ensure at least 1 head active per sample
    zero_rows = head_mask.sum(dim=-1) == 0
    if zero_rows.any():
        head_mask[zero_rows, 0] = 1.0

    l_td = quantile_huber_loss(q_norm, y_norm_v, critic.taus, head_mask=head_mask)
    return l_td, y_real_mean_v.detach(), {
        "l_td": float(l_td.item()),
        "td_sigma_epi": float(sigma_epi.mean().item()),
    }


def compute_onpolicy_mc_loss(
    critic: PopArtTQCStrategyCritic,
    graphs: StrategyGraph,
    z_t: torch.Tensor,
    a_t: torch.Tensor,
    p_t: torch.Tensor,
    rtg_t: torch.Tensor,
    *,
    bootstrap_prob: float = 0.8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """On-policy MC Return-To-Go loss (captures full return distribution & bimodal cliffs)."""
    q_norm, _, q_mean, sigma_epi = critic.forward_quantiles(z_t, a_t, p_t, graphs)
    rtg_norm = (rtg_t / critic.ret_popart.scale).unsqueeze(-1)  # [B, 1]
    head_mask = (torch.rand(q_norm.shape[0], critic.n_ens, device=z_t.device) < bootstrap_prob).to(q_norm.dtype)
    zero_rows = head_mask.sum(dim=-1) == 0
    if zero_rows.any():
        head_mask[zero_rows, 0] = 1.0
    l_mc = quantile_huber_loss(q_norm, rtg_norm, critic.taus, head_mask=head_mask)
    with torch.no_grad():
        mae = float((q_mean - rtg_t).abs().mean().item())
    return l_mc, {
        "l_mc": float(l_mc.item()),
        "mc_mae": mae,
        "mc_sigma_epi": float(sigma_epi.mean().item()),
    }
