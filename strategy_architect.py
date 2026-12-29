"""Clean, Narrow StrategyArchitect Plug-In (Section 5 of v2 Minimal Core Spec).

Contract:
  - Read: (G_parent, rollout frames [z_t, a_t, r_t/S_rew, A_t/S_ret, p_t], optional peer_G).
    Uses Perceiver cross-attention (linear O(N*T) in horizon T), b/8.0 node scaling, and
    -8 * relu(-6 - b) key bias for peer_G.
  - Write: G_cand = canonicalize(G_parent + sigmoid(gate_logit - 2.0) * dG),
    permutation-equivariant across all M_max slots.
  - Train: Pure AWR behavioral supervision on verified (G_parent -> G_winner) improvements.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from strategy_graph import StrategyGraph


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
        # x: [B, M, d_a], E: [B, M, M]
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
    """Compact, permutation-equivariant Strategy Graph rewriter trained by pure AWR."""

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
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.d_a = int(d_a)
        self.m_max = int(m_max)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads

        # Node token input: [K (d_z), U (d_a), b/8.0 (1), edge_in_mean (1), edge_out_mean (1)]
        self.node_in = nn.Linear(self.d_z + self.d_a + 3, self.d_model)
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

        # Residual edit heads + gated step size sigmoid(gate_logit - 2.0)
        self.head_K = nn.Linear(self.d_model, self.d_z)
        self.head_U = nn.Linear(self.d_model, self.d_a)
        self.head_b = nn.Linear(self.d_model, 1)
        self.edge_q = nn.Linear(self.d_model, 16)
        self.edge_k = nn.Linear(self.d_model, 16)
        self.gate_head = nn.Linear(self.d_model, 4)  # per-node gate for (K, U, E, b)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

    def _embed_nodes(self, g: StrategyGraph) -> torch.Tensor:
        e_in = g.E.mean(dim=1, keepdim=False).unsqueeze(-1)   # [B, M, 1]
        e_out = g.E.mean(dim=2, keepdim=True)                 # [B, M, 1]
        b_scaled = (g.b / 8.0).unsqueeze(-1)                  # [B, M, 1]
        feat = torch.cat([g.K, g.U, b_scaled, e_in, e_out], dim=-1)
        return self.node_in(feat)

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
            scores = scores + key_bias.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, Lk]
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, Lq, D)
        return out_proj(out)

    def forward(
        self,
        g_parent: StrategyGraph,
        traj_frames: torch.Tensor,
        traj_mask: torch.Tensor,
        *,
        peer_G: StrategyGraph | None = None,
    ) -> StrategyGraph:
        """Rewrite `g_parent` given rollout frames `[B, T, d_z + d_a + 2 + M]` and `traj_mask [B, T]`."""
        B = g_parent.batch_size
        x = self._embed_nodes(g_parent)  # [B, M, D]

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

        gates = torch.sigmoid(self.gate_head(x) - 2.0)  # [B, M, 4]
        g_K, g_U, g_E, g_b = gates.unbind(dim=-1)

        dK = self.head_K(x)
        dU = self.head_U(x)
        db = self.head_b(x).squeeze(-1)
        dE = torch.matmul(self.edge_q(x), self.edge_k(x).transpose(-2, -1)) / math.sqrt(16.0)

        K_new = g_parent.K + g_K.unsqueeze(-1) * dK
        U_new = g_parent.U + g_U.unsqueeze(-1) * dU
        b_new = g_parent.b + g_b * db
        E_new = g_parent.E + (0.5 * (g_E.unsqueeze(-1) + g_E.unsqueeze(-2))) * dE
        return StrategyGraph(K=K_new, U=U_new, E=E_new, b=b_new).canonicalize()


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
    g_out = architect(g_parent, traj_frames, traj_mask, peer_G=peer_G)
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
