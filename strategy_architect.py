"""Brief-Conditioned Surgical Sparse StrategyArchitect (v4.0).

Upgrades over v3.x:
  - 1-axis [BRIEF] token (beta_epist in [-1, +1]) wired directly into per-draft beta_unc.
  - Active-slot peer_G selection (ranked by peer_occ or U/B_w norms, never tied b=0.0).
  - Supports stochastic StrategyGraph (log_std edit head) and DreamerV3 Imagined REINFORCE.
  - Lean differentiable training batch (6-8 drafts) + wide no_grad generation (48 drafts).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from strategy_critic import (
    ValueEnsembleCritic,
    compute_consolidation_loss,
    compute_imagination_objective,
    compute_lambda_returns,
)
from strategy_graph import StrategyGraph, apply_graph_delta_diff, tanh_normal_sample_and_logprob
from world_motor import WorldModel


def select_blame_working_set(
    g: StrategyGraph,
    occ: torch.Tensor,
    node_blame: torch.Tensor,
    *,
    k_ctx: int = 16,
) -> torch.Tensor:
    B, M = g.batch_size, g.m_max
    K = max(1, min(M, int(k_ctx)))
    if K >= M:
        return torch.arange(M, device=g.device, dtype=torch.long).unsqueeze(0).expand(B, M).contiguous()

    with torch.no_grad():
        E_abs = g.edge_matrix().abs()
        E_sym = E_abs + E_abs.transpose(-2, -1)
        idx_out = torch.zeros(B, K, device=g.device, dtype=torch.long)
        q_w, q_n, q_b = max(1, K // 4), max(1, K // 4), max(1, K // 4)
        occ_thresh = 0.25 / float(M)

        for bi in range(B):
            chosen, seen = [], set()
            occ_b, bl_b = occ[bi], node_blame[bi]
            active_idx = torch.where(occ_b > occ_thresh)[0].tolist() or list(range(M))
            worst_sorted = sorted(active_idx, key=lambda j: float(bl_b[j].item()))

            worst_seeds = []
            for j in worst_sorted:
                if len(worst_seeds) >= q_w or len(chosen) >= K:
                    break
                if j not in seen:
                    seen.add(j)
                    chosen.append(j)
                    worst_seeds.append(j)

            if worst_seeds and len(chosen) < K:
                nbr_score = E_sym[bi, worst_seeds].max(dim=0).values
                added = 0
                for j in torch.argsort(nbr_score, descending=True).tolist():
                    if added >= q_n or len(chosen) >= K:
                        break
                    if j not in seen:
                        seen.add(j)
                        chosen.append(j)
                        added += 1

            added = 0
            for j in reversed(worst_sorted):
                if added >= q_b or len(chosen) >= K:
                    break
                if j not in seen:
                    seen.add(j)
                    chosen.append(j)
                    added += 1

            if len(chosen) < K:
                for j in torch.argsort(occ_b + 0.01 * g.b[bi], descending=False).tolist():
                    if len(chosen) >= K:
                        break
                    if j not in seen:
                        seen.add(j)
                        chosen.append(j)

            idx_out[bi] = torch.tensor(chosen[:K], device=g.device, dtype=torch.long)
    return idx_out


class _EdgeBiasedAttnBlock(nn.Module):
    def __init__(self, d_a: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_a // n_heads
        self.ln1 = nn.LayerNorm(d_a)
        self.qkv = nn.Linear(d_a, 3 * d_a)
        self.edge_proj = nn.Linear(2, n_heads)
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
        attn = F.softmax(scores + self.edge_proj(E_feat).permute(0, 3, 1, 2), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, K, D)
        x = x + self.out_proj(out)
        return x + self.ffn(self.ln2(x))


class StrategyArchitect(nn.Module):
    """Brief-conditioned, blame-indexed, permutation-equivariant surgical StrategyGraph rewriter."""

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

        node_dim = self.d_in + self.d_a + 2 * self.edge_rank + 2 * self.d_s + 5
        self.node_in = nn.Linear(node_dim, self.d_model)
        self.round_emb = nn.Linear(1, self.d_model)
        self.brief_emb = nn.Linear(1, self.d_model)
        nn.init.normal_(self.brief_emb.weight, std=0.02)
        nn.init.zeros_(self.brief_emb.bias)

        self.frame_in = nn.Linear(self.d_z + self.d_a + 2, self.d_model)
        self.latents = nn.Parameter(torch.randn(1, int(n_latents), self.d_model) * 0.02)

        self.perc_q, self.perc_kv, self.perc_out, self.perc_ln = (
            nn.Linear(self.d_model, self.d_model), nn.Linear(self.d_model, 2 * self.d_model),
            nn.Linear(self.d_model, self.d_model), nn.LayerNorm(self.d_model),
        )
        self.ev_q, self.ev_kv, self.ev_out, self.ev_ln = (
            nn.Linear(self.d_model, self.d_model), nn.Linear(self.d_model, 2 * self.d_model),
            nn.Linear(self.d_model, self.d_model), nn.LayerNorm(self.d_model),
        )
        self.peer_q, self.peer_kv, self.peer_out, self.peer_ln = (
            nn.Linear(self.d_model, self.d_model), nn.Linear(self.d_model, 2 * self.d_model),
            nn.Linear(self.d_model, self.d_model), nn.LayerNorm(self.d_model),
        )

        self.blocks = nn.ModuleList([_EdgeBiasedAttnBlock(self.d_model, n_heads=n_heads) for _ in range(n_layers)])
        self.out_ln = nn.LayerNorm(self.d_model)
        self.select_head = nn.Linear(self.d_model, 1)

        self.head_K = nn.Linear(self.d_model, 2 * self.d_in)
        self.head_U = nn.Linear(self.d_model, 2 * self.d_a)
        self.head_Eo = nn.Linear(self.d_model, 2 * self.edge_rank)
        self.head_Ei = nn.Linear(self.d_model, 2 * self.edge_rank)
        self.head_b = nn.Linear(self.d_model, 2)
        self.head_ls = nn.Linear(self.d_model, 2 * self.d_a)
        self.head_A = nn.Linear(self.d_model, 2 * self.d_A_flat) if self.mlp_rank > 0 else None
        self.head_B = nn.Linear(self.d_model, 2 * self.d_B_flat) if self.mlp_rank > 0 else None
        self.head_Sg = nn.Linear(self.d_model, 2 * self.d_s) if self.d_s > 0 else None
        self.head_Su = nn.Linear(self.d_model, 2 * self.d_s) if self.d_s > 0 else None

        init_heads = [
            (self.head_K, self.d_in), (self.head_U, self.d_a), (self.head_Eo, self.edge_rank),
            (self.head_Ei, self.edge_rank), (self.head_b, 1), (self.head_ls, self.d_a),
        ]
        for h, d in ((self.head_A, self.d_A_flat), (self.head_B, self.d_B_flat), (self.head_Sg, self.d_s), (self.head_Su, self.d_s)):
            if h is not None:
                init_heads.append((h, d))
        for head, d_half in init_heads:
            nn.init.normal_(head.weight[:d_half], 0.0, 0.01)
            nn.init.zeros_(head.bias[:d_half])
            nn.init.normal_(head.weight[d_half:], 0.0, 0.01)
            nn.init.constant_(head.bias[d_half:], -1.5)

        self.gate_head = nn.Linear(self.d_model, 10)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

    def _embed_subset(self, g: StrategyGraph, idx: torch.Tensor, occ: torch.Tensor, blame_norm: torch.Tensor) -> torch.Tensor:
        B, K = idx.shape
        b_idx = torch.arange(B, device=g.device).unsqueeze(1).expand(B, K)
        Sg = g.S_g[b_idx, idx] / 4.0 if self.d_s > 0 else torch.zeros(B, K, 0, device=g.device, dtype=g.dtype)
        Su = g.S_u[b_idx, idx] / 4.0 if self.d_s > 0 else torch.zeros(B, K, 0, device=g.device, dtype=g.dtype)
        if self.mlp_rank > 0:
            A_rms = g.A[b_idx, idx].pow(2).mean(dim=(-2, -1)).add(1e-8).sqrt().unsqueeze(-1)
            B_rms = g.B_w[b_idx, idx].pow(2).mean(dim=(-2, -1)).add(1e-8).sqrt().unsqueeze(-1)
        else:
            A_rms = torch.zeros(B, K, 1, device=g.device, dtype=g.dtype)
            B_rms = torch.zeros(B, K, 1, device=g.device, dtype=g.dtype)
        feats = torch.cat([
            g.K[b_idx, idx], g.U[b_idx, idx], g.E_out[b_idx, idx], g.E_in[b_idx, idx],
            (g.b[b_idx, idx] / 8.0).unsqueeze(-1), Sg, Su, A_rms, B_rms,
            occ[b_idx, idx].unsqueeze(-1), blame_norm[b_idx, idx].unsqueeze(-1),
        ], dim=-1)
        return self.node_in(feats)

    def _cross_attn(self, q_in, kv_in, q_proj, kv_proj, out_proj, *, key_bias=None):
        B, Lq, D = q_in.shape
        Lk = kv_in.shape[1]
        q = q_proj(q_in).view(B, Lq, self.n_heads, self.d_head).transpose(1, 2)
        k, v = kv_proj(kv_in).chunk(2, dim=-1)
        k = k.view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if key_bias is not None:
            scores = scores + key_bias.unsqueeze(1).unsqueeze(2)
        out = torch.matmul(F.softmax(scores, dim=-1), v).transpose(1, 2).contiguous().view(B, Lq, D)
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
    ) -> tuple[StrategyGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M = g_parent.batch_size, g_parent.m_max
        dev, dt = g_parent.device, g_parent.dtype
        occ = torch.full((B, M), 1.0 / float(M), device=dev, dtype=dt) if occ is None else occ
        node_blame = torch.zeros(B, M, device=dev, dtype=dt) if node_blame is None else node_blame
        edge_blame = torch.zeros(B, M, M, device=dev, dtype=dt) if edge_blame is None else edge_blame
        brief = torch.zeros(B, 1, device=dev, dtype=dt) if brief is None else brief.to(device=dev, dtype=dt).view(B, 1)

        blame_norm = (node_blame / node_blame.abs().mean(dim=-1, keepdim=True).clamp(min=1e-2)).clamp(-5.0, 5.0)
        eb_norm = (edge_blame / edge_blame.abs().mean(dim=(-2, -1), keepdim=True).clamp(min=1e-2)).clamp(-5.0, 5.0)

        ctx_idx = select_blame_working_set(g_parent, occ, node_blame, k_ctx=self.k_ctx)
        K = ctx_idx.shape[1]
        b_idx = torch.arange(B, device=dev).unsqueeze(1).expand(B, K)

        x = self._embed_subset(g_parent, ctx_idx, occ, blame_norm)
        x = x + self.round_emb(torch.full((B, 1, 1), float(r_frac), device=dev, dtype=dt))
        x = x + self.brief_emb(brief).unsqueeze(1)

        f_emb = self.frame_in(traj_frames)
        f_bias = (1.0 - traj_mask.to(f_emb.dtype)) * (-1e4)
        lat = self.latents.expand(B, -1, -1)
        lat = self.perc_ln(lat + self._cross_attn(lat, f_emb, self.perc_q, self.perc_kv, self.perc_out, key_bias=f_bias))
        x = self.ev_ln(x + self._cross_attn(x, lat, self.ev_q, self.ev_kv, self.ev_out))

        if peer_G is not None:
            k_peer = min(peer_G.m_max, self.k_ctx)
            if peer_occ is not None:
                p_rank = peer_occ
            else:
                # Permutation-equivariant active-node ranking (never relies on tied b=0.0)
                p_rank = peer_G.U.norm(dim=-1) + (peer_G.B_w.flatten(-2).norm(dim=-1) if peer_G.mlp_rank > 0 else 0.0)
            _, peer_idx = torch.topk(p_rank, k=k_peer, dim=-1)
            p_occ_in = peer_occ if peer_occ is not None else torch.full((B, peer_G.m_max), 1.0 / float(peer_G.m_max), device=dev, dtype=dt)
            p_emb = self._embed_subset(peer_G, peer_idx, p_occ_in, torch.zeros(B, peer_G.m_max, device=dev, dtype=dt))
            x = self.peer_ln(x + self._cross_attn(x, p_emb, self.peer_q, self.peer_kv, self.peer_out))

        E_full = g_parent.edge_matrix()
        E_sub = E_full[b_idx.unsqueeze(-1), ctx_idx.unsqueeze(-1), ctx_idx.unsqueeze(-2)]
        EB_sub = eb_norm[b_idx.unsqueeze(-1), ctx_idx.unsqueeze(-1), ctx_idx.unsqueeze(-2)]
        E_feat = torch.stack([E_sub, EB_sub], dim=-1)
        for blk in self.blocks:
            x = blk(x, E_feat)
        x = self.out_ln(x)

        sel_scores = self.select_head(x).squeeze(-1) - 0.5 * blame_norm[b_idx, ctx_idx]
        if self.k_edit < K:
            if not deterministic:
                u = torch.rand_like(sel_scores).clamp(1e-6, 1.0 - 1e-6)
                sel_pick = sel_scores + 0.25 * (-torch.log(-torch.log(u)))
            else:
                sel_pick = sel_scores
            _, edit_local = torch.topk(sel_pick, k=self.k_edit, dim=-1)
            local_mask = torch.zeros(B, K, device=dev, dtype=dt).scatter_(-1, edit_local, 1.0)
        else:
            local_mask = torch.ones(B, K, device=dev, dtype=dt)

        edit_mask = torch.zeros(B, M, device=dev, dtype=dt).scatter_(-1, ctx_idx, local_mask)
        sel_soft = F.softmax(sel_scores, dim=-1)
        gates_sub = torch.sigmoid(self.gate_head(x) - 2.0) * (local_mask + (sel_soft - sel_soft.detach()) * local_mask).unsqueeze(-1)

        def _scatter(sub: torch.Tensor, full_shape: tuple[int, ...]) -> torch.Tensor:
            out = torch.zeros(full_shape, device=dev, dtype=dt)
            view_idx = ctx_idx
            for _ in range(len(full_shape) - 2):
                view_idx = view_idx.unsqueeze(-1)
            return out.scatter(1, view_idx.expand(sub.shape), sub)

        def _masked_lp(lp_sub: torch.Tensor) -> torch.Tensor:
            return (lp_sub.reshape(B, K, -1).mean(dim=-1) * local_mask).sum(dim=-1) / local_mask.sum(dim=-1).clamp(min=1.0)

        def _sample_head(head: nn.Linear, shape_tail: tuple[int, ...] | None = None):
            mu, ls = head(x).chunk(2, dim=-1)
            if shape_tail is not None:
                mu, ls = mu.view(B, K, *shape_tail), ls.view(B, K, *shape_tail)
            d_s, lp, _ = tanh_normal_sample_and_logprob(mu, ls, deterministic=deterministic)
            return d_s, _masked_lp(lp), ls.clamp(-3.0, 0.0).mean()

        dK_s, lp_K, ls_K = _sample_head(self.head_K)
        dU_s, lp_U, ls_U = _sample_head(self.head_U)
        dEo_s, lp_Eo, ls_Eo = _sample_head(self.head_Eo)
        dEi_s, lp_Ei, ls_Ei = _sample_head(self.head_Ei)
        db_s, lp_b, ls_b = _sample_head(self.head_b)
        dls_s, lp_ls, ls_ls = _sample_head(self.head_ls)
        lp_blocks = [lp_K, lp_U, lp_Eo, lp_Ei, lp_b, lp_ls]
        ls_terms = [ls_K, ls_U, ls_Eo, ls_Ei, ls_b, ls_ls]

        dA_full = dB_full = dSg_full = dSu_full = None
        if self.head_A is not None and self.head_B is not None and self.mlp_rank > 0:
            dA_s, lp_A, ls_A = _sample_head(self.head_A, (self.mlp_rank, self.d_in))
            dB_s, lp_B, ls_B = _sample_head(self.head_B, (self.d_a, self.mlp_rank))
            dA_full, dB_full = _scatter(dA_s, g_parent.A.shape), _scatter(dB_s, g_parent.B_w.shape)
            lp_blocks.extend([lp_A, lp_B])
            ls_terms.extend([ls_A, ls_B])
        if self.head_Sg is not None and self.head_Su is not None and self.d_s > 0:
            dSg_s, lp_Sg, ls_Sg = _sample_head(self.head_Sg)
            dSu_s, lp_Su, ls_Su = _sample_head(self.head_Su)
            dSg_full, dSu_full = _scatter(dSg_s, g_parent.S_g.shape), _scatter(dSu_s, g_parent.S_u.shape)
            lp_blocks.extend([lp_Sg, lp_Su])
            ls_terms.extend([ls_Sg, ls_Su])

        g_out, ov_loss = apply_graph_delta_diff(
            g_parent,
            _scatter(dK_s, g_parent.K.shape), _scatter(dU_s, g_parent.U.shape),
            _scatter(dEo_s, g_parent.E_out.shape), _scatter(dEi_s, g_parent.E_in.shape),
            _scatter(db_s.squeeze(-1), g_parent.b.shape),
            _scatter(gates_sub, (B, M, 10)).unbind(dim=-1),
            dA_raw=dA_full, dB_raw=dB_full, dSg_raw=dSg_full, dSu_raw=dSu_full,
            dls_raw=_scatter(dls_s, g_parent.log_std.shape),
            edit_mask=edit_mask,
        )
        return g_out, torch.stack(lp_blocks, dim=0).mean(dim=0), ov_loss, sum(ls_terms) / float(len(ls_terms)), edit_mask


@torch.no_grad()
def build_imagined_trace_and_blame(
    wm: WorldModel, critic: ValueEnsembleCritic, graphs: StrategyGraph,
    e_starts, h_starts, z_starts, p_starts, s_starts,
    *, h_trace: int = 8, gamma: float = 0.99, lam: float = 0.95, tau_r: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    B, M_s, _ = z_starts.shape
    H, N, M = max(1, int(h_trace)), B * M_s, graphs.m_max
    g_rep = graphs.detach().repeat_interleave(M_s)
    e_cur, h_cur, z_cur = e_starts.reshape(N, wm.d_e), h_starts.reshape(N, wm.d_h), z_starts.reshape(N, wm.d_z)
    p_prev, s_prev = p_starts.reshape(N, M), s_starts.reshape(N, graphs.d_s)

    z_list = [z_cur]
    a_list, r_list, c_list, p_list, pp_list = [], [], [], [], []
    for _ in range(H):
        pp_list.append(p_prev)
        a_cur, p_cur, s_cur = g_rep.route_step(z_cur, p_prev, s_prev, tau_r=tau_r, deterministic=True)
        e_next, h_next, z_next, r_hat, c_hat = wm.imagine_step(e_cur, h_cur, a_cur, deterministic_mode=True)
        a_list.append(a_cur)
        r_list.append(r_hat)
        c_list.append(c_hat)
        p_list.append(p_cur)
        z_list.append(z_next)
        e_cur, h_cur, z_cur, p_prev, s_prev = e_next, h_next, z_next, p_cur, s_cur

    z_all = torch.stack(z_list, dim=1)
    r_seq, c_seq = torch.stack(r_list, dim=1), torch.stack(c_list, dim=1)
    v_all = critic.v_mean(z_all)
    adv = compute_lambda_returns(r_seq, c_seq, v_all[:, 1:], gamma=gamma, lam=lam) - v_all[:, :-1]
    ret_s = critic.ret_scale.clamp(min=1.0)
    frames = torch.cat([
        z_all[:, :-1], torch.stack(a_list, dim=1),
        (r_seq / ret_s).clamp(-5.0, 5.0).unsqueeze(-1), (adv / ret_s).clamp(-5.0, 5.0).unsqueeze(-1),
    ], dim=-1).view(B, M_s * H, -1)
    p_b = torch.stack(p_list, dim=1).view(B, M_s * H, M)
    pp_b = torch.stack(pp_list, dim=1).view(B, M_s * H, M)
    adv_b = adv.view(B, M_s * H)
    return frames, torch.ones(B, M_s * H, device=frames.device), {
        "occ": p_b.mean(dim=1),
        "node_blame": (p_b * adv_b.unsqueeze(-1)).sum(dim=1) / (p_b.sum(dim=1) + 1e-6),
        "edge_blame": torch.einsum("bti,btj,bt->bij", pp_b, p_b, adv_b) / (torch.einsum("bti,btj->bij", pp_b, p_b) + 1e-6),
    }


def compute_architect_j_imag_loss(
    architect: StrategyArchitect, wm: WorldModel, critic: ValueEnsembleCritic, target_critic: ValueEnsembleCritic,
    g_parents: StrategyGraph, real_frames: torch.Tensor, real_mask: torch.Tensor, init_blame: dict[str, torch.Tensor],
    e_starts, h_starts, z_starts, p_starts, s_starts,
    *, peer_G: StrategyGraph | None = None, peer_occ: torch.Tensor | None = None,
    cons_batch=None, lambda_cons: float = 0.15, beta_cons: float = 0.5, cons_adv_thresh: float = 0.25,
    n_drafts: int = 3, n_rounds: int = 2, horizon: int = 8, h_trace: int = 8, s_particles: int = 1,
    gamma: float = 0.99, lam: float = 0.95, lambda_load: float = 0.01, alpha_ent: float = 1e-3,
    lambda_ov: float = 1e-3, actor_grad: str = "reinforce", eta_ent: float = 1e-3, tau_r: float = 0.2,
) -> tuple[torch.Tensor, dict]:
    B_p, N_d, R = g_parents.batch_size, int(n_drafts), max(1, int(n_rounds))
    B_tot = B_p * N_d
    wm_req, cr_req = [p.requires_grad for p in wm.parameters()], [p.requires_grad for p in critic.parameters()]
    for p in (*wm.parameters(), *critic.parameters()):
        p.requires_grad_(False)
    wm_wt, cr_wt = wm.training, critic.training
    wm.eval()
    critic.eval()

    try:
        g_cur = g_parents.repeat_interleave(N_d)
        peer_exp = peer_G.repeat_interleave(N_d) if peer_G is not None else None
        p_occ_exp = peer_occ.repeat_interleave(N_d, dim=0) if peer_occ is not None else None
        rf_exp, rm_exp = real_frames.repeat_interleave(N_d, dim=0), real_mask.repeat_interleave(N_d, dim=0)
        occ_cur = init_blame["occ"].repeat_interleave(N_d, dim=0)
        nb_cur = init_blame["node_blame"].repeat_interleave(N_d, dim=0)
        eb_cur = init_blame["edge_blame"].repeat_interleave(N_d, dim=0)
        e_exp, h_exp, z_exp = e_starts.repeat_interleave(N_d, dim=0), h_starts.repeat_interleave(N_d, dim=0), z_starts.repeat_interleave(N_d, dim=0)
        p_exp, s_exp = p_starts.repeat_interleave(N_d, dim=0), s_starts.repeat_interleave(N_d, dim=0)

        brief = torch.empty(B_tot, 1, device=z_exp.device, dtype=z_exp.dtype).uniform_(-1.0, 1.0)
        beta_vec = 0.5 * brief.squeeze(-1)

        round_losses, round_j = [], []
        last_ls = 0.0
        last_ov = 0.0
        for r in range(R):
            r_frac = float(r) / float(max(R - 1, 1))
            if r == 0:
                fr_in, mk_in, occ_in, nb_in, eb_in, g_in = rf_exp, rm_exp, occ_cur, nb_cur, eb_cur, g_cur
            else:
                g_in = g_cur.detach()
                fr_in, mk_in, bl_in = build_imagined_trace_and_blame(
                    wm, critic, g_in, e_exp, h_exp, z_exp, p_exp, s_exp, h_trace=h_trace, gamma=gamma, lam=lam, tau_r=tau_r
                )
                occ_in, nb_in, eb_in = bl_in["occ"], bl_in["node_blame"], bl_in["edge_blame"]

            g_r, lp_r, ov_r, ls_r, _ = architect.forward_stochastic(
                g_in, fr_in, mk_in, occ=occ_in, node_blame=nb_in, edge_blame=eb_in,
                peer_G=peer_exp, peer_occ=p_occ_exp, brief=brief, r_frac=r_frac, deterministic=False,
            )
            obj_r, _, m_r = compute_imagination_objective(
                wm, critic, g_r, e_exp, h_exp, z_exp, p_exp, s_exp,
                gamma=gamma, lam=lam, horizon=horizon, s_particles=s_particles,
                beta_unc=beta_vec, lambda_load=lambda_load, actor_grad=actor_grad, eta_ent=eta_ent, tau_r=tau_r,
            )
            l_cons_r = torch.zeros((), device=z_exp.device, dtype=z_exp.dtype)
            if cons_batch is not None and lambda_cons > 0.0:
                cz, ca, cr, cc, cf, cv, c_ep, c_min = cons_batch
                lc_vec, _ = compute_consolidation_loss(
                    critic, target_critic, g_r, cz, ca, cr, cc, cf, cv,
                    ep_ret_seq=c_ep, min_ep_ret=c_min, adv_thresh=cons_adv_thresh,
                    gamma=gamma, lam=lam, beta_cons=beta_cons, tau_r=tau_r,
                )
                l_cons_r = lc_vec.mean()
            round_losses.append(-obj_r.mean() + float(lambda_cons) * l_cons_r + float(alpha_ent) * lp_r.mean() + float(lambda_ov) * ov_r)
            round_j.append(m_r["j_imag_vec"].detach())
            last_ls = float(ls_r.detach().item())
            last_ov = float(ov_r.detach().item())
            g_cur = g_r

        total_loss = torch.stack(round_losses).mean()
        return total_loss, {
            "arch_loss": float(total_loss.item()),
            "arch_j_imag": float(round_j[-1].mean().item()),
            "r_improve": float((round_j[-1] - round_j[0]).mean().item()) if R > 1 else 0.0,
            "arch_log_std": last_ls,
            "arch_ov": last_ov,
        }
    finally:
        for p, r in zip(wm.parameters(), wm_req):
            p.requires_grad_(r)
        for p, r in zip(critic.parameters(), cr_req):
            p.requires_grad_(r)
        if wm_wt:
            wm.train()
        if cr_wt:
            critic.train()


@torch.no_grad()
def generate_architect_candidates(
    architect: StrategyArchitect, wm: WorldModel, critic: ValueEnsembleCritic,
    g_parents: StrategyGraph, real_frames: torch.Tensor, real_mask: torch.Tensor, init_blame: dict[str, torch.Tensor],
    e_starts, h_starts, z_starts, p_starts, s_starts,
    *, peer_G: StrategyGraph | None = None, peer_occ: torch.Tensor | None = None,
    n_drafts: int = 3, n_rounds: int = 2, horizon: int = 8, h_trace: int = 8, s_particles: int = 1,
    gamma: float = 0.99, lam: float = 0.95, lambda_load: float = 0.01, tau_r: float = 0.2,
) -> tuple[StrategyGraph, torch.Tensor]:
    """Forward-only no_grad brief-conditioned candidate generation (zero post-gen Adam)."""
    was_train = architect.training
    architect.eval()
    B_p, N_d, R = g_parents.batch_size, int(n_drafts), max(1, int(n_rounds))
    B_tot = B_p * N_d

    g_cur = g_parents.repeat_interleave(N_d)
    peer_exp = peer_G.repeat_interleave(N_d) if peer_G is not None else None
    p_occ_exp = peer_occ.repeat_interleave(N_d, dim=0) if peer_occ is not None else None
    rf_exp, rm_exp = real_frames.repeat_interleave(N_d, dim=0), real_mask.repeat_interleave(N_d, dim=0)
    occ_cur = init_blame["occ"].repeat_interleave(N_d, dim=0)
    nb_cur = init_blame["node_blame"].repeat_interleave(N_d, dim=0)
    eb_cur = init_blame["edge_blame"].repeat_interleave(N_d, dim=0)
    e_exp, h_exp, z_exp = e_starts.repeat_interleave(N_d, dim=0), h_starts.repeat_interleave(N_d, dim=0), z_starts.repeat_interleave(N_d, dim=0)
    p_exp, s_exp = p_starts.repeat_interleave(N_d, dim=0), s_starts.repeat_interleave(N_d, dim=0)

    brief = torch.linspace(-1.0, 1.0, steps=B_tot, device=z_exp.device, dtype=z_exp.dtype).unsqueeze(-1)
    for r in range(R):
        r_frac = float(r) / float(max(R - 1, 1))
        if r == 0:
            fr_in, mk_in, occ_in, nb_in, eb_in = rf_exp, rm_exp, occ_cur, nb_cur, eb_cur
        else:
            fr_in, mk_in, bl_in = build_imagined_trace_and_blame(
                wm, critic, g_cur, e_exp, h_exp, z_exp, p_exp, s_exp, h_trace=h_trace, gamma=gamma, lam=lam, tau_r=tau_r
            )
            occ_in, nb_in, eb_in = bl_in["occ"], bl_in["node_blame"], bl_in["edge_blame"]
        g_cur, _, _, _, _ = architect.forward_stochastic(
            g_cur, fr_in, mk_in, occ=occ_in, node_blame=nb_in, edge_blame=eb_in,
            peer_G=peer_exp, peer_occ=p_occ_exp, brief=brief, r_frac=r_frac, deterministic=False,
        )
        g_cur = g_cur.detach().canonicalize()

    if was_train:
        architect.train()
    return g_cur, brief.squeeze(-1).detach()
