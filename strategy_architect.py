"""Surgical Sparse StrategyArchitect (v3): Blame-Indexed Working Sets (K_ctx=16),
Sparse Masked Node Patching (K_edit=2..4), Zero Post-Gen Adam, & J_imag + L_cons Training.

Architecture (per docs/MASTER_PLAN.md Section 2.4):
  - Regardless of M (64..512+), selects a focused working set of K_ctx nodes per graph:
      worst-blamed active nodes + direct graph neighbors + top-performing active nodes + dormant/free slots.
  - Attends strictly over the K_ctx working set (O(K_ctx^2)) + Perceiver rollout trace + optional peer_G.
  - Selects K_edit target nodes from the working set and applies surgical deltas via
    `apply_graph_delta_diff(..., edit_mask=...)`, leaving all untouched M - K_edit nodes
    bit-for-bit identical to G_parent.
  - Keep dense ablation cleanly accessible via `k_ctx >= M, k_edit >= M`.
"""

from __future__ import annotations

import math

import torch
from torch.distributions import Normal
import torch.nn as nn
import torch.nn.functional as F

from strategy_critic import (
    ValueEnsembleCritic,
    compute_consolidation_loss,
    compute_imagination_objective,
    compute_lambda_returns,
)
from strategy_graph import StrategyGraph, apply_graph_delta_diff
from world_motor import WorldModel


def tanh_normal_sample_and_logprob(
    mu: torch.Tensor,
    log_std: torch.Tensor,
    *,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reparameterized tanh-squashed Gaussian sample & numerically stable per-element log_prob."""
    ls = log_std.clamp(-4.0, 1.0)
    dist = Normal(mu, ls.exp())
    raw = mu if deterministic else dist.rsample()
    d_tilde = torch.tanh(raw)
    log_det = 2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))
    log_prob = dist.log_prob(raw) - log_det
    return d_tilde, log_prob


def select_blame_working_set(
    g: StrategyGraph,
    occ: torch.Tensor,
    node_blame: torch.Tensor,
    *,
    k_ctx: int = 16,
) -> torch.Tensor:
    """Select `K_ctx = min(M, k_ctx)` blame-indexed working-set node indices `[B, K_ctx]`.

    Composition per graph:
      1. Worst-blamed active nodes (lowest node_blame among active slots)
      2. Strongest direct graph neighbors of those worst-blamed nodes (by |E_ij| + |E_ji|)
      3. Top-performing active nodes (highest node_blame)
      4. Free / lowest-occupancy / dormant slots (to fill up to K_ctx)
    """
    B, M = g.batch_size, g.m_max
    K = max(1, min(M, int(k_ctx)))
    if K >= M:
        return torch.arange(M, device=g.device, dtype=torch.long).unsqueeze(0).expand(B, M).contiguous()

    with torch.no_grad():
        E_abs = g.edge_matrix().abs()  # [B, M, M]
        E_sym = E_abs + E_abs.transpose(-2, -1)
        idx_out = torch.zeros(B, K, device=g.device, dtype=torch.long)

        q_worst = max(1, K // 4)
        q_nbr = max(1, K // 4)
        q_best = max(1, K // 4)
        occ_thresh = 0.25 / float(M)

        for bi in range(B):
            chosen: list[int] = []
            seen: set[int] = set()
            occ_b = occ[bi]
            bl_b = node_blame[bi]
            active_idx = torch.where(occ_b > occ_thresh)[0].tolist()
            if not active_idx:
                active_idx = list(range(M))

            # 1. Worst-blamed active nodes
            worst_sorted = sorted(active_idx, key=lambda j: float(bl_b[j].item()))
            worst_seeds: list[int] = []
            for j in worst_sorted:
                if len(worst_seeds) >= q_worst or len(chosen) >= K:
                    break
                if j not in seen:
                    seen.add(j)
                    chosen.append(j)
                    worst_seeds.append(j)

            # 2. Direct graph neighbors of worst-blamed nodes
            if worst_seeds and len(chosen) < K:
                nbr_score = E_sym[bi, worst_seeds].max(dim=0).values
                nbr_order = torch.argsort(nbr_score, descending=True).tolist()
                added_nbr = 0
                for j in nbr_order:
                    if added_nbr >= q_nbr or len(chosen) >= K:
                        break
                    if j not in seen:
                        seen.add(j)
                        chosen.append(j)
                        added_nbr += 1

            # 3. Top-performing active nodes
            best_sorted = list(reversed(worst_sorted))
            added_best = 0
            for j in best_sorted:
                if added_best >= q_best or len(chosen) >= K:
                    break
                if j not in seen:
                    seen.add(j)
                    chosen.append(j)
                    added_best += 1

            # 4. Free / dormant / lowest-occupancy slots to fill up to K
            if len(chosen) < K:
                # Prioritize lowest occupancy + lowest bias (dormant slots ready for reuse/mitosis)
                dorm_score = occ_b + 0.01 * g.b[bi]
                dorm_order = torch.argsort(dorm_score, descending=False).tolist()
                for j in dorm_order:
                    if len(chosen) >= K:
                        break
                    if j not in seen:
                        seen.add(j)
                        chosen.append(j)

            idx_out[bi] = torch.tensor(chosen[:K], device=g.device, dtype=torch.long)
    return idx_out


class _EdgeBiasedAttnBlock(nn.Module):
    """Permutation-equivariant Graphormer-style node attention block over working set [B, K_ctx, D]."""

    def __init__(self, d_a: int, n_heads: int = 4):
        super().__init__()
        assert d_a % n_heads == 0
        self.d_a = d_a
        self.n_heads = n_heads
        self.d_head = d_a // n_heads
        self.ln1 = nn.LayerNorm(d_a)
        self.qkv = nn.Linear(d_a, 3 * d_a)
        self.edge_proj = nn.Linear(2, n_heads)  # [E_sub, EdgeBlame_sub]
        self.out_proj = nn.Linear(d_a, d_a)
        self.ln2 = nn.LayerNorm(d_a)
        self.ffn = nn.Sequential(nn.Linear(d_a, 2 * d_a), nn.SiLU(), nn.Linear(2 * d_a, d_a))

    def forward(self, x: torch.Tensor, E_feat: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, K, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, K, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, K, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        e_bias = self.edge_proj(E_feat).permute(0, 3, 1, 2)  # [B, H, K, K]
        attn = F.softmax(scores + e_bias, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, K, D)
        x = x + self.out_proj(out)
        x = x + self.ffn(self.ln2(x))
        return x


class StrategyArchitect(nn.Module):
    """Surgical, blame-indexed, permutation-equivariant stochastic StrategyGraph rewriter."""

    def __init__(
        self,
        d_z: int,
        d_a: int,
        m_max: int,
        *,
        edge_rank: int = 8,
        node_mlp_rank: int = 8,
        d_s: int = 16,
        d_model: int = 96,
        n_heads: int = 4,
        n_layers: int = 2,
        n_latents: int = 8,
        k_ctx: int = 16,
        k_edit: int = 4,
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.d_a = int(d_a)
        self.m_max = int(m_max)
        self.edge_rank = max(1, int(edge_rank))
        self.mlp_rank = max(0, int(node_mlp_rank))
        self.d_s = max(0, int(d_s))
        self.d_in = self.d_z + self.d_s
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.k_ctx = max(1, min(self.m_max, int(k_ctx)))
        self.k_edit = max(1, min(self.k_ctx, int(k_edit)))

        self.d_A_flat = self.mlp_rank * self.d_in
        self.d_B_flat = self.d_a * self.mlp_rank

        # Compact per-node descriptor (scales cleanly to large M and r without bloat):
        # [K (d_in), U (d_a), E_out (r_e), E_in (r_e), b/8 (1), S_g/4 (d_s), S_u/4 (d_s),
        #  A_rms (1), B_rms (1), occ (1), blame_norm (1)]
        node_dim = self.d_in + self.d_a + 2 * self.edge_rank + 2 * self.d_s + 5
        self.node_in = nn.Linear(node_dim, self.d_model)
        self.A_in = nn.Linear(self.d_A_flat, self.d_model) if self.mlp_rank > 0 else None
        self.B_in = nn.Linear(self.d_B_flat, self.d_model) if self.mlp_rank > 0 else None
        self.round_emb = nn.Linear(1, self.d_model)
        self.brief_emb = nn.Linear(1, self.d_model)
        nn.init.normal_(self.brief_emb.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.brief_emb.bias)

        # Trajectory frame input (fixed dim independent of M!): [z_t (d_z), a_t (d_a), r_norm (1), adv_norm (1)]
        self.frame_in = nn.Linear(self.d_z + self.d_a + 2, self.d_model)
        self.latents = nn.Parameter(torch.randn(1, int(n_latents), self.d_model) * 0.02)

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

        # Node target-selection score head (picks K_edit surgical targets inside working set)
        self.select_head = nn.Linear(self.d_model, 1)

        # Diagonal tanh-squashed Gaussian edit heads (run strictly on K_ctx working set!)
        self.head_K = nn.Linear(self.d_model, 2 * self.d_in)
        self.head_U = nn.Linear(self.d_model, 2 * self.d_a)
        self.head_Eo = nn.Linear(self.d_model, 2 * self.edge_rank)
        self.head_Ei = nn.Linear(self.d_model, 2 * self.edge_rank)
        self.head_b = nn.Linear(self.d_model, 2)
        self.head_A = nn.Linear(self.d_model, 2 * self.d_A_flat) if self.mlp_rank > 0 else None
        self.head_B = nn.Linear(self.d_model, 2 * self.d_B_flat) if self.mlp_rank > 0 else None
        self.head_Sg = nn.Linear(self.d_model, 2 * self.d_s) if self.d_s > 0 else None
        self.head_Su = nn.Linear(self.d_model, 2 * self.d_s) if self.d_s > 0 else None

        init_heads: list[tuple[nn.Linear, int]] = [
            (self.head_K, self.d_in),
            (self.head_U, self.d_a),
            (self.head_Eo, self.edge_rank),
            (self.head_Ei, self.edge_rank),
            (self.head_b, 1),
        ]
        if self.head_A is not None:
            init_heads.append((self.head_A, self.d_A_flat))
        if self.head_B is not None:
            init_heads.append((self.head_B, self.d_B_flat))
        if self.head_Sg is not None:
            init_heads.append((self.head_Sg, self.d_s))
        if self.head_Su is not None:
            init_heads.append((self.head_Su, self.d_s))

        for head, d_half in init_heads:
            nn.init.normal_(head.weight[:d_half], mean=0.0, std=0.01)
            nn.init.zeros_(head.bias[:d_half])
            nn.init.normal_(head.weight[d_half:], mean=0.0, std=0.01)
            nn.init.constant_(head.bias[d_half:], -1.5)

        # Per-node residual gates sigmoid(logit - 2.0) (~0.12 at init) for all 9 blocks
        self.gate_head = nn.Linear(self.d_model, 9)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

    def _embed_subset(
        self,
        g: StrategyGraph,
        idx: torch.Tensor,
        occ: torch.Tensor,
        blame_norm: torch.Tensor,
    ) -> torch.Tensor:
        """Embed working-set nodes `idx [B, K]` -> `[B, K, d_model]`."""
        B, K = idx.shape
        b_idx = torch.arange(B, device=g.device).unsqueeze(1).expand(B, K)
        K_sub = g.K[b_idx, idx]           # [B, K, d_in]
        U_sub = g.U[b_idx, idx]           # [B, K, d_a]
        Eo_sub = g.E_out[b_idx, idx]      # [B, K, r_e]
        Ei_sub = g.E_in[b_idx, idx]       # [B, K, r_e]
        b_sub = (g.b[b_idx, idx] / 16.0).unsqueeze(-1)
        if self.d_s > 0:
            Sg_sub = g.S_g[b_idx, idx] / 4.0
            Su_sub = g.S_u[b_idx, idx] / 4.0
        else:
            Sg_sub = torch.zeros(B, K, 0, device=g.device, dtype=g.dtype)
            Su_sub = torch.zeros(B, K, 0, device=g.device, dtype=g.dtype)
        if self.mlp_rank > 0:
            A_sub = g.A[b_idx, idx]
            B_sub = g.B_w[b_idx, idx]
            A_rms = A_sub.pow(2).mean(dim=(-2, -1), keepdim=False).add(1e-8).sqrt().unsqueeze(-1)
            B_rms = B_sub.pow(2).mean(dim=(-2, -1), keepdim=False).add(1e-8).sqrt().unsqueeze(-1)
        else:
            A_sub = B_sub = None
            A_rms = torch.zeros(B, K, 1, device=g.device, dtype=g.dtype)
            B_rms = torch.zeros(B, K, 1, device=g.device, dtype=g.dtype)
        occ_sub = occ[b_idx, idx].unsqueeze(-1)
        bl_sub = blame_norm[b_idx, idx].unsqueeze(-1)

        feats = torch.cat(
            [K_sub, U_sub, Eo_sub, Ei_sub, b_sub, Sg_sub, Su_sub, A_rms, B_rms, occ_sub, bl_sub],
            dim=-1,
        )
        tok = self.node_in(feats)
        if self.A_in is not None and self.B_in is not None and A_sub is not None and B_sub is not None:
            tok = tok + self.A_in(A_sub.reshape(B, K, self.d_A_flat) / 2.0) + self.B_in(B_sub.reshape(B, K, self.d_B_flat) / 2.0)
        return tok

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
        occ: torch.Tensor | None = None,
        node_blame: torch.Tensor | None = None,
        edge_blame: torch.Tensor | None = None,
        peer_G: StrategyGraph | None = None,
        peer_occ: torch.Tensor | None = None,
        brief: torch.Tensor | None = None,
        r_frac: float = 0.0,
        deterministic: bool = False,
        k_ctx_override: int | None = None,
        k_edit_override: int | None = None,
    ) -> tuple[StrategyGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Emit surgically patched StrategyGraph + (log_prob, ov_loss, mean_log_std, edit_mask)."""
        B, M = g_parent.batch_size, g_parent.m_max
        dev, dt = g_parent.device, g_parent.dtype

        if occ is None:
            occ = torch.full((B, M), 1.0 / float(M), device=dev, dtype=dt)
        if node_blame is None:
            node_blame = torch.zeros(B, M, device=dev, dtype=dt)
        if edge_blame is None:
            edge_blame = torch.zeros(B, M, M, device=dev, dtype=dt)

        # Scale-normalize blame for well-conditioned tokens
        bl_scale = node_blame.abs().mean(dim=-1, keepdim=True).clamp(min=1e-2)
        blame_norm = (node_blame / bl_scale).clamp(-5.0, 5.0)
        eb_scale = edge_blame.abs().mean(dim=(-2, -1), keepdim=True).clamp(min=1e-2)
        eb_norm = (edge_blame / eb_scale).clamp(-5.0, 5.0)

        # 1. Blame-indexed working set selection (K_ctx nodes)
        k_ctx = self.k_ctx if k_ctx_override is None else max(1, min(M, int(k_ctx_override)))
        k_edit = min(k_ctx, self.k_edit if k_edit_override is None else max(1, int(k_edit_override)))
        ctx_idx = select_blame_working_set(g_parent, occ, node_blame, k_ctx=k_ctx)  # [B, K]
        K = ctx_idx.shape[1]
        b_idx = torch.arange(B, device=dev).unsqueeze(1).expand(B, K)

        x = self._embed_subset(g_parent, ctx_idx, occ, blame_norm)  # [B, K, D]
        r_t = torch.full((B, 1, 1), float(r_frac), device=dev, dtype=dt)
        brief_t = torch.zeros(B, 1, device=dev, dtype=dt) if brief is None else brief.to(device=dev, dtype=dt).reshape(B, 1)
        x = x + self.round_emb(r_t) + self.brief_emb(brief_t).unsqueeze(1)

        # 2. Perceiver trajectory compression O(N_lat * T)
        f_emb = self.frame_in(traj_frames)
        f_bias = (1.0 - traj_mask.to(f_emb.dtype)) * (-1e4)
        lat = self.latents.expand(B, -1, -1)
        lat = self.perc_ln(lat + self._cross_attn(lat, f_emb, self.perc_q, self.perc_kv, self.perc_out, key_bias=f_bias))
        x = self.ev_ln(x + self._cross_attn(x, lat, self.ev_q, self.ev_kv, self.ev_out))

        # 3. Optional peer_G attention (permutation-equivariant active-slot selection by peer_occ or U/B_w norms)
        if peer_G is not None:
            k_peer = min(peer_G.m_max, k_ctx)
            if peer_occ is not None:
                peer_score = peer_occ.to(device=dev, dtype=dt)
                peer_occ_in = peer_score
            else:
                u_norm = peer_G.U.norm(dim=-1)
                if peer_G.mlp_rank > 0:
                    bw_norm = peer_G.B_w.flatten(-2).norm(dim=-1)
                else:
                    bw_norm = torch.zeros_like(u_norm)
                peer_score = u_norm + bw_norm
                peer_occ_in = torch.full((B, peer_G.m_max), 1.0 / float(peer_G.m_max), device=dev, dtype=dt)
            _, peer_idx = torch.topk(peer_score, k=k_peer, dim=-1)
            zero_bl = torch.zeros(B, peer_G.m_max, device=dev, dtype=dt)
            p_emb = self._embed_subset(peer_G, peer_idx, peer_occ_in, zero_bl)
            b_p_idx = torch.arange(B, device=dev).unsqueeze(1).expand(B, k_peer)
            p_bias = -8.0 * F.relu(-6.0 - peer_G.b[b_p_idx, peer_idx])
            x = self.peer_ln(x + self._cross_attn(x, p_emb, self.peer_q, self.peer_kv, self.peer_out, key_bias=p_bias))

        # 4. Edge-biased self-attention strictly over K_ctx working set
        E_full = g_parent.edge_matrix()  # [B, M, M]
        E_sub = E_full[b_idx.unsqueeze(-1), ctx_idx.unsqueeze(-1), ctx_idx.unsqueeze(-2)]  # [B, K, K]
        EB_sub = eb_norm[b_idx.unsqueeze(-1), ctx_idx.unsqueeze(-1), ctx_idx.unsqueeze(-2)]
        E_feat = torch.stack([E_sub, EB_sub], dim=-1)
        for blk in self.blocks:
            x = blk(x, E_feat)
        x = self.out_ln(x)

        # 5. Sparse target selection (K_edit surgical targets inside working set)
        sel_logits = self.select_head(x).squeeze(-1)  # [B, K]
        # Slight prior bias toward worst-blamed active slots so surgery starts focused
        sel_scores = sel_logits - 0.5 * blame_norm[b_idx, ctx_idx]
        if k_edit < K:
            if not deterministic:
                # Light Gumbel exploration over target choice
                u = torch.rand_like(sel_scores).clamp(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                sel_pick = sel_scores + 0.25 * gumbel
            else:
                sel_pick = sel_scores
            _, edit_local = torch.topk(sel_pick, k=k_edit, dim=-1)  # [B, k_edit]
            local_mask = torch.zeros(B, K, device=dev, dtype=dt).scatter_(-1, edit_local, 1.0)
        else:
            local_mask = torch.ones(B, K, device=dev, dtype=dt)

        # Map local working-set mask [B, K] -> global binary edit_mask [B, M]
        edit_mask = torch.zeros(B, M, device=dev, dtype=dt).scatter_(-1, ctx_idx, local_mask)

        # 6. Emit stochastic deltas on K_ctx working set & scatter to [B, M, ...]
        gates_sub = torch.sigmoid(self.gate_head(x) - 2.0)  # [B, K, 9]
        # Modulate gate softly by straight-through selection softmax so select_head gets gradient too
        sel_soft = F.softmax(sel_scores, dim=-1)
        sel_st = local_mask + (sel_soft - sel_soft.detach()) * local_mask
        gates_sub = gates_sub * sel_st.unsqueeze(-1)

        def _scatter(sub: torch.Tensor, full_shape: tuple[int, ...]) -> torch.Tensor:
            out = torch.zeros(full_shape, device=dev, dtype=dt)
            view_idx = ctx_idx
            for _ in range(len(full_shape) - 2):
                view_idx = view_idx.unsqueeze(-1)
            view_idx = view_idx.expand(sub.shape)
            return out.scatter(1, view_idx, sub)

        def _masked_lp_mean(lp_sub: torch.Tensor) -> torch.Tensor:
            # lp_sub: [B, K, ...] -> average strictly over edited working-set nodes
            flat = lp_sub.reshape(B, K, -1).mean(dim=-1)  # [B, K]
            return (flat * local_mask).sum(dim=-1) / local_mask.sum(dim=-1).clamp(min=1.0)

        mu_K, ls_K = self.head_K(x).chunk(2, dim=-1)
        mu_U, ls_U = self.head_U(x).chunk(2, dim=-1)
        mu_Eo, ls_Eo = self.head_Eo(x).chunk(2, dim=-1)
        mu_Ei, ls_Ei = self.head_Ei(x).chunk(2, dim=-1)
        mu_b, ls_b = self.head_b(x).chunk(2, dim=-1)
        mu_b, ls_b = mu_b.squeeze(-1), ls_b.squeeze(-1)

        dK_s, lp_K = tanh_normal_sample_and_logprob(mu_K, ls_K, deterministic=deterministic)
        dU_s, lp_U = tanh_normal_sample_and_logprob(mu_U, ls_U, deterministic=deterministic)
        dEo_s, lp_Eo = tanh_normal_sample_and_logprob(mu_Eo, ls_Eo, deterministic=deterministic)
        dEi_s, lp_Ei = tanh_normal_sample_and_logprob(mu_Ei, ls_Ei, deterministic=deterministic)
        db_s, lp_b = tanh_normal_sample_and_logprob(mu_b, ls_b, deterministic=deterministic)

        lp_blocks = [
            _masked_lp_mean(lp_K),
            _masked_lp_mean(lp_U),
            _masked_lp_mean(lp_Eo),
            _masked_lp_mean(lp_Ei),
            _masked_lp_mean(lp_b),
        ]
        ls_terms = [
            ls_K.clamp(-4.0, 1.0).mean(),
            ls_U.clamp(-4.0, 1.0).mean(),
            ls_Eo.clamp(-4.0, 1.0).mean(),
            ls_Ei.clamp(-4.0, 1.0).mean(),
            ls_b.clamp(-4.0, 1.0).mean(),
        ]

        dA_full = dB_full = dSg_full = dSu_full = None
        if self.head_A is not None and self.head_B is not None and self.mlp_rank > 0:
            mu_A, ls_A = self.head_A(x).chunk(2, dim=-1)
            mu_A = mu_A.view(B, K, self.mlp_rank, self.d_in)
            ls_A = ls_A.view(B, K, self.mlp_rank, self.d_in)
            dA_s, lp_A = tanh_normal_sample_and_logprob(mu_A, ls_A, deterministic=deterministic)
            dA_full = _scatter(dA_s, g_parent.A.shape)
            lp_blocks.append(_masked_lp_mean(lp_A))
            ls_terms.append(ls_A.clamp(-4.0, 1.0).mean())

            mu_B, ls_B = self.head_B(x).chunk(2, dim=-1)
            mu_B = mu_B.view(B, K, self.d_a, self.mlp_rank)
            ls_B = ls_B.view(B, K, self.d_a, self.mlp_rank)
            dB_s, lp_B = tanh_normal_sample_and_logprob(mu_B, ls_B, deterministic=deterministic)
            dB_full = _scatter(dB_s, g_parent.B_w.shape)
            lp_blocks.append(_masked_lp_mean(lp_B))
            ls_terms.append(ls_B.clamp(-4.0, 1.0).mean())

        if self.head_Sg is not None and self.head_Su is not None and self.d_s > 0:
            mu_Sg, ls_Sg = self.head_Sg(x).chunk(2, dim=-1)
            dSg_s, lp_Sg = tanh_normal_sample_and_logprob(mu_Sg, ls_Sg, deterministic=deterministic)
            dSg_full = _scatter(dSg_s, g_parent.S_g.shape)
            lp_blocks.append(_masked_lp_mean(lp_Sg))
            ls_terms.append(ls_Sg.clamp(-4.0, 1.0).mean())

            mu_Su, ls_Su = self.head_Su(x).chunk(2, dim=-1)
            dSu_s, lp_Su = tanh_normal_sample_and_logprob(mu_Su, ls_Su, deterministic=deterministic)
            dSu_full = _scatter(dSu_s, g_parent.S_u.shape)
            lp_blocks.append(_masked_lp_mean(lp_Su))
            ls_terms.append(ls_Su.clamp(-4.0, 1.0).mean())

        gates_full = _scatter(gates_sub, (B, M, 9)).unbind(dim=-1)
        g_out, ov_loss = apply_graph_delta_diff(
            g_parent,
            _scatter(dK_s, g_parent.K.shape),
            _scatter(dU_s, g_parent.U.shape),
            _scatter(dEo_s, g_parent.E_out.shape),
            _scatter(dEi_s, g_parent.E_in.shape),
            _scatter(db_s, g_parent.b.shape),
            gates_full,
            dA_raw=dA_full,
            dB_raw=dB_full,
            dSg_raw=dSg_full,
            dSu_raw=dSu_full,
            edit_mask=edit_mask,
            scales=(0.5, 2.0, 1.0, 1.0, 4.0, 0.25, 0.25, 1.5, 1.5),
        )

        log_prob = torch.stack(lp_blocks, dim=0).mean(dim=0)
        ls_mean = sum(ls_terms) / float(len(ls_terms))
        return g_out, log_prob, ov_loss, ls_mean, edit_mask

    def forward(
        self,
        g_parent: StrategyGraph,
        traj_frames: torch.Tensor,
        traj_mask: torch.Tensor,
        *,
        occ: torch.Tensor | None = None,
        node_blame: torch.Tensor | None = None,
        edge_blame: torch.Tensor | None = None,
        peer_G: StrategyGraph | None = None,
        peer_occ: torch.Tensor | None = None,
        brief: torch.Tensor | None = None,
        r_frac: float = 0.0,
        deterministic: bool = True,
    ) -> StrategyGraph:
        g_out, _, _, _, _ = self.forward_stochastic(
            g_parent, traj_frames, traj_mask,
            occ=occ, node_blame=node_blame, edge_blame=edge_blame,
            peer_G=peer_G, peer_occ=peer_occ, brief=brief, r_frac=r_frac, deterministic=deterministic,
        )
        return g_out


@torch.no_grad()
def build_imagined_trace_and_blame(
    wm: WorldModel,
    critic: ValueEnsembleCritic,
    graphs: StrategyGraph,
    e_starts: torch.Tensor,
    h_starts: torch.Tensor,
    z_starts: torch.Tensor,
    p_starts: torch.Tensor,
    s_starts: torch.Tensor,
    *,
    h_trace: int = 8,
    gamma: float = 0.99,
    lam: float = 0.95,
    tau_r: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Forward-only no_grad imagined rollout trace `[B, M_s * H, d_z + d_a + 2]` + Node/Edge Blame."""
    B, M_s, _ = z_starts.shape
    H = max(1, int(h_trace))
    N = B * M_s
    M = graphs.m_max

    g_rep = graphs.detach().repeat_interleave(M_s)
    e_cur = e_starts.reshape(N, wm.d_e)
    h_cur = h_starts.reshape(N, wm.d_h)
    z_cur = z_starts.reshape(N, wm.d_z)
    p_prev = p_starts.reshape(N, M)
    s_prev = s_starts.reshape(N, graphs.d_s)

    z_list = [z_cur]
    a_list, r_list, c_list, p_list, pp_list = [], [], [], [], []
    for _ in range(H):
        pp_list.append(p_prev)
        a_cur, p_cur, s_cur = g_rep.route_step(z_cur, p_prev, s_prev, tau_r=tau_r)
        e_next, h_next, z_next, r_hat, c_hat = wm.imagine_step(e_cur, h_cur, a_cur)
        a_list.append(a_cur)
        r_list.append(r_hat)
        c_list.append(c_hat)
        p_list.append(p_cur)
        z_list.append(z_next)
        e_cur, h_cur, z_cur, p_prev, s_prev = e_next, h_next, z_next, p_cur, s_cur

    z_all = torch.stack(z_list, dim=1)   # [N, H+1, d_z]
    a_seq = torch.stack(a_list, dim=1)   # [N, H, d_a]
    r_seq = torch.stack(r_list, dim=1)   # [N, H]
    c_seq = torch.stack(c_list, dim=1)   # [N, H]
    p_seq = torch.stack(p_list, dim=1)   # [N, H, M]
    pp_seq = torch.stack(pp_list, dim=1) # [N, H, M]

    v_all = critic.v_mean(z_all)  # [N, H+1]
    g_lam = compute_lambda_returns(r_seq, c_seq, v_all[:, 1:], gamma=gamma, lam=lam)
    adv = g_lam - v_all[:, :-1]  # [N, H]
    ret_s = critic.ret_scale.clamp(min=1.0)
    adv_norm = (adv / ret_s).clamp(-5.0, 5.0).unsqueeze(-1)
    r_norm = (r_seq / ret_s).clamp(-5.0, 5.0).unsqueeze(-1)

    frames = torch.cat([z_all[:, :-1], a_seq, r_norm, adv_norm], dim=-1).view(B, M_s * H, -1)
    mask = torch.ones(B, M_s * H, device=frames.device, dtype=frames.dtype)

    adv_b = adv.view(B, M_s * H)
    p_b = p_seq.view(B, M_s * H, M)
    pp_b = pp_seq.view(B, M_s * H, M)
    occ = p_b.mean(dim=1)
    node_blame = (p_b * adv_b.unsqueeze(-1)).sum(dim=1) / (p_b.sum(dim=1) + 1e-6)
    edge_mass = torch.einsum("bti,btj->bij", pp_b, p_b)
    edge_blame = torch.einsum("bti,btj,bt->bij", pp_b, p_b, adv_b) / (edge_mass + 1e-6)
    return frames, mask, {"occ": occ, "node_blame": node_blame, "edge_blame": edge_blame}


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
    a = actions_flat.view(n_parents, n_drafts, -1)
    diff = a.unsqueeze(2) - a.unsqueeze(1)
    d_sq = diff.pow(2).mean(dim=-1)
    off_mask = 1.0 - torch.eye(n_drafts, device=a.device, dtype=a.dtype).unsqueeze(0)
    denom = float(n_drafts * (n_drafts - 1))
    l_div = (torch.exp(-d_sq / (2.0 * sigma_div * sigma_div)) * off_mask).sum(dim=(-2, -1)) / denom
    with torch.no_grad():
        rms = ((d_sq.clamp_min(1e-12).sqrt() * off_mask).sum(dim=(-2, -1)) / denom).mean().item()
    return l_div.mean(), float(rms)


def compute_architect_j_imag_loss(
    architect: StrategyArchitect,
    wm: WorldModel,
    critic: ValueEnsembleCritic,
    target_critic: ValueEnsembleCritic,
    g_parents: StrategyGraph,
    real_frames: torch.Tensor,
    real_mask: torch.Tensor,
    init_blame: dict[str, torch.Tensor],
    e_starts: torch.Tensor,
    h_starts: torch.Tensor,
    z_starts: torch.Tensor,
    p_starts: torch.Tensor,
    s_starts: torch.Tensor,
    *,
    peer_G: StrategyGraph | None = None,
    peer_occ: torch.Tensor | None = None,
    cons_batch: tuple[torch.Tensor, ...] | None = None,
    lambda_cons: float = 0.15,
    beta_cons: float = 0.5,
    cons_adv_thresh: float = 0.25,
    n_drafts: int = 3,
    n_rounds: int = 2,
    horizon: int = 5,
    h_trace: int = 8,
    s_particles: int = 1,
    gamma: float = 0.99,
    lam: float = 0.95,
    beta_unc: float = 0.25,
    use_brief: bool = True,
    lambda_load: float = 0.01,
    alpha_ent: float = 1e-3,
    lambda_div: float = 0.02,
    lambda_ov: float = 1e-3,
    tau_r: float = 0.2,
    actor_grad: str = "fog",
    eta_ent: float = 3e-4,
    return_round_graphs: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Forward-only R-round brief-conditioned J_imag + L_cons hyper-actor loss on A_phi (zero BPTT across rounds)."""
    B_p = g_parents.batch_size
    N_d = int(n_drafts)
    R = max(1, int(n_rounds))
    B_tot = B_p * N_d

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
        peer_occ_exp = peer_occ.repeat_interleave(N_d, dim=0) if peer_occ is not None else None
        rf_exp = real_frames.repeat_interleave(N_d, dim=0)
        rm_exp = real_mask.repeat_interleave(N_d, dim=0)
        occ_cur = init_blame["occ"].repeat_interleave(N_d, dim=0)
        nb_cur = init_blame["node_blame"].repeat_interleave(N_d, dim=0)
        eb_cur = init_blame["edge_blame"].repeat_interleave(N_d, dim=0)

        e_exp = e_starts.repeat_interleave(N_d, dim=0)
        h_exp = h_starts.repeat_interleave(N_d, dim=0)
        z_exp = z_starts.repeat_interleave(N_d, dim=0)
        p_exp = p_starts.repeat_interleave(N_d, dim=0)
        s_exp = s_starts.repeat_interleave(N_d, dim=0)

        if use_brief:
            brief_vec = torch.empty(B_tot, 1, device=z_exp.device, dtype=z_exp.dtype).uniform_(-1.0, 1.0)
            beta_eff: float | torch.Tensor = 0.5 * brief_vec.squeeze(-1)
        else:
            brief_vec = None
            beta_eff = float(beta_unc)

        M_s = z_starts.shape[1]
        z0_flat = z_exp.reshape(B_tot * M_s, wm.d_z)
        p0_flat = p_exp.reshape(B_tot * M_s, g_parents.m_max)
        s0_flat = s_exp.reshape(B_tot * M_s, g_parents.d_s)

        round_losses: list[torch.Tensor] = []
        round_j_means: list[torch.Tensor] = []
        round_graphs: list[StrategyGraph] = []
        rms_list, ls_list, ov_list, cons_list = [], [], [], []

        for r in range(R):
            r_frac = float(r) / float(max(R - 1, 1))
            if r == 0:
                fr_in, mk_in = rf_exp, rm_exp
                occ_in, nb_in, eb_in = occ_cur, nb_cur, eb_cur
                g_in = g_cur
            else:
                g_in = g_cur.detach()
                fr_in, mk_in, bl_in = build_imagined_trace_and_blame(
                    wm, critic, g_in, e_exp, h_exp, z_exp, p_exp, s_exp,
                    h_trace=h_trace, gamma=gamma, lam=lam, tau_r=tau_r,
                )
                occ_in, nb_in, eb_in = bl_in["occ"], bl_in["node_blame"], bl_in["edge_blame"]

            g_r, lp_r, ov_r, mean_ls_r, _ = architect.forward_stochastic(
                g_in, fr_in, mk_in,
                occ=occ_in, node_blame=nb_in, edge_blame=eb_in,
                peer_G=peer_exp, peer_occ=peer_occ_exp, brief=brief_vec,
                r_frac=r_frac, deterministic=False,
            )
            if return_round_graphs:
                round_graphs.append(g_r)

            j_r, _, _ = compute_imagination_objective(
                wm, critic, g_r, e_exp, h_exp, z_exp, p_exp, s_exp,
                gamma=gamma, lam=lam, horizon=horizon, s_particles=s_particles,
                beta_unc=beta_eff, lambda_load=lambda_load, tau_r=tau_r,
                actor_grad=actor_grad, eta_ent=eta_ent,
            )

            l_cons_r = torch.zeros((), device=z_exp.device, dtype=z_exp.dtype)
            if cons_batch is not None and lambda_cons > 0.0:
                cz, ca, cr, cc, cf, cv = cons_batch[:6]
                c_ep = cons_batch[6] if len(cons_batch) > 6 else None
                c_med = float(cons_batch[7]) if len(cons_batch) > 7 else -float("inf")
                c_rtg = cons_batch[8] if len(cons_batch) > 8 else None
                lc_vec, _ = compute_consolidation_loss(
                    critic, target_critic, g_r, cz, ca, cr, cc, cf, cv,
                    ep_ret_seq=c_ep, rtg_seq=c_rtg, median_ret=c_med,
                    adv_thresh=cons_adv_thresh, gamma=gamma, lam=lam, beta_cons=beta_cons, tau_r=tau_r,
                )
                l_cons_r = lc_vec.mean()

            a0_r, _, _ = g_r.repeat_interleave(M_s).route_step(z0_flat, p0_flat, s0_flat, tau_r=tau_r)
            l_div_r, rms_r = compute_rbf_action_diversity_loss(a0_r.view(B_tot, -1), B_p, N_d)

            loss_r = (
                -j_r.mean()
                + float(lambda_cons) * l_cons_r
                + float(alpha_ent) * lp_r.mean()
                + float(lambda_div) * l_div_r
                + float(lambda_ov) * ov_r
            )
            round_losses.append(loss_r)
            round_j_means.append(j_r.detach())
            rms_list.append(rms_r)
            ls_list.append(float(mean_ls_r.detach().item()))
            ov_list.append(float(ov_r.detach().item()))
            cons_list.append(float(l_cons_r.detach().item()))
            g_cur = g_r

        total_loss = torch.stack(round_losses).mean()
        r_improve = float((round_j_means[-1] - round_j_means[0]).mean().item()) if R > 1 else 0.0
        metrics: dict = {
            "arch_loss": float(total_loss.item()),
            "arch_j_imag": float(round_j_means[-1].mean().item()),
            "arch_l_cons": float(sum(cons_list) / len(cons_list)),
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
    critic: ValueEnsembleCritic,
    g_parents: StrategyGraph,
    real_frames: torch.Tensor,
    real_mask: torch.Tensor,
    init_blame: dict[str, torch.Tensor],
    e_starts: torch.Tensor,
    h_starts: torch.Tensor,
    z_starts: torch.Tensor,
    p_starts: torch.Tensor,
    s_starts: torch.Tensor,
    *,
    peer_G: StrategyGraph | None = None,
    peer_occ: torch.Tensor | None = None,
    brief: torch.Tensor | None = None,
    use_brief: bool = True,
    n_drafts: int = 3,
    n_rounds: int = 2,
    horizon: int = 10,
    h_trace: int = 8,
    s_particles: int = 1,
    gamma: float = 0.99,
    lam: float = 0.95,
    beta_unc: float = 0.0,
    lambda_load: float = 0.01,
    tau_r: float = 0.2,
) -> tuple[StrategyGraph, torch.Tensor, dict]:
    """Forward-only no_grad generation of B_parent * N_draft brief-conditioned surgical candidates (zero post-gen Adam!)."""
    was_train = architect.training
    architect.eval()
    B_p = g_parents.batch_size
    N_d = int(n_drafts)
    R = max(1, int(n_rounds))
    B_tot = B_p * N_d

    g_cur = g_parents.repeat_interleave(N_d)
    peer_exp = peer_G.repeat_interleave(N_d) if peer_G is not None else None
    peer_occ_exp = peer_occ.repeat_interleave(N_d, dim=0) if peer_occ is not None else None
    rf_exp = real_frames.repeat_interleave(N_d, dim=0)
    rm_exp = real_mask.repeat_interleave(N_d, dim=0)
    occ_cur = init_blame["occ"].repeat_interleave(N_d, dim=0)
    nb_cur = init_blame["node_blame"].repeat_interleave(N_d, dim=0)
    eb_cur = init_blame["edge_blame"].repeat_interleave(N_d, dim=0)

    e_exp = e_starts.repeat_interleave(N_d, dim=0)
    h_exp = h_starts.repeat_interleave(N_d, dim=0)
    z_exp = z_starts.repeat_interleave(N_d, dim=0)
    p_exp = p_starts.repeat_interleave(N_d, dim=0)
    s_exp = s_starts.repeat_interleave(N_d, dim=0)

    if brief is not None:
        brief_vec = brief.to(device=z_exp.device, dtype=z_exp.dtype).reshape(B_tot, 1)
        beta_eff: float | torch.Tensor = 0.5 * brief_vec.squeeze(-1)
    elif use_brief:
        brief_vec = torch.empty(B_tot, 1, device=z_exp.device, dtype=z_exp.dtype).uniform_(-1.0, 1.0)
        beta_eff = 0.5 * brief_vec.squeeze(-1)
    else:
        brief_vec = torch.zeros(B_tot, 1, device=z_exp.device, dtype=z_exp.dtype)
        beta_eff = float(beta_unc)

    M_s = z_starts.shape[1]
    z0_flat = z_exp.reshape(B_tot * M_s, wm.d_z)
    p0_flat = p_exp.reshape(B_tot * M_s, g_parents.m_max)
    s0_flat = s_exp.reshape(B_tot * M_s, g_parents.d_s)

    round_graphs: list[StrategyGraph] = []
    round_scores: list[torch.Tensor] = []
    for r in range(R):
        r_frac = float(r) / float(max(R - 1, 1))
        if r == 0:
            fr_in, mk_in = rf_exp, rm_exp
            occ_in, nb_in, eb_in = occ_cur, nb_cur, eb_cur
        else:
            fr_in, mk_in, bl_in = build_imagined_trace_and_blame(
                wm, critic, g_cur, e_exp, h_exp, z_exp, p_exp, s_exp,
                h_trace=h_trace, gamma=gamma, lam=lam, tau_r=tau_r,
            )
            occ_in, nb_in, eb_in = bl_in["occ"], bl_in["node_blame"], bl_in["edge_blame"]

        g_r, _, _, _, _ = architect.forward_stochastic(
            g_cur, fr_in, mk_in,
            occ=occ_in, node_blame=nb_in, edge_blame=eb_in,
            peer_G=peer_exp, peer_occ=peer_occ_exp, brief=brief_vec,
            r_frac=r_frac, deterministic=False,
        )
        g_r = g_r.detach().canonicalize()
        sc_r, _, _ = compute_imagination_objective(
            wm, critic, g_r, e_exp, h_exp, z_exp, p_exp, s_exp,
            gamma=gamma, lam=lam, horizon=horizon, s_particles=s_particles,
            beta_unc=beta_eff, lambda_load=lambda_load, tau_r=tau_r,
        )
        round_graphs.append(g_r)
        round_scores.append(sc_r)
        g_cur = g_r

    scores_mat = torch.stack(round_scores, dim=0)  # [R, B_tot]
    best_r_idx = scores_mat.argmax(dim=0)
    best_scores = scores_mat.max(dim=0).values

    chosen = [round_graphs[int(best_r_idx[i].item())].slice_single(i) for i in range(B_tot)]
    out_graphs = StrategyGraph.cat(chosen).detach().canonicalize()

    a0_out, _, _ = out_graphs.repeat_interleave(M_s).route_step(z0_flat, p0_flat, s0_flat, tau_r=tau_r)
    _, gen_rms = compute_rbf_action_diversity_loss(a0_out.view(B_tot, -1), B_p, N_d)
    r_imp = float((round_scores[-1] - round_scores[0]).mean().item()) if R > 1 else 0.0

    if was_train:
        architect.train()
    return out_graphs, best_scores.detach(), {
        "gen_r_improve": r_imp,
        "best_round": float(best_r_idx.float().mean().item()),
        "gen_act_rms": gen_rms,
        "briefs": brief_vec.squeeze(-1).detach().cpu(),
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
    occ: torch.Tensor | None = None,
    node_blame: torch.Tensor | None = None,
    edge_blame: torch.Tensor | None = None,
    peer_G: StrategyGraph | None = None,
    peer_occ: torch.Tensor | None = None,
    lambda_load: float = 0.01,
    tau_r: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Behavioral cloning AWR loss on verified (G_parent -> G_winner) improvements."""
    g_out = architect(
        g_parent, traj_frames, traj_mask,
        occ=occ, node_blame=node_blame, edge_blame=edge_blame,
        peer_G=peer_G, peer_occ=peer_occ, deterministic=True,
    )
    a_pred, p_seq, _, pd_seq = g_out.route_sequence(
        winner_z, is_first=winner_is_first, tau_r=tau_r, return_dense_p=True
    )
    step_mse = (a_pred - winner_act).pow(2).mean(dim=-1)
    denom = winner_valid.sum(dim=-1).clamp(min=1.0)
    per_ex = (step_mse * winner_valid).sum(dim=-1) / denom
    l_bc = (per_ex * weights).sum() / weights.sum().clamp(min=1e-6)

    p_bar = (p_seq * winner_valid.unsqueeze(-1)).sum(dim=1) / denom.unsqueeze(-1)
    pd_bar = (pd_seq * winner_valid.unsqueeze(-1)).sum(dim=1) / denom.unsqueeze(-1)
    l_load = StrategyGraph.load_balance_loss(p_bar, pd_bar).mean()
    total = l_bc + float(lambda_load) * l_load
    return total, {
        "l_awr": float(l_bc.item()),
        "awr_eff_nodes": float(StrategyGraph.effective_active_nodes(p_bar).mean().item()),
    }
