"""Iterative Graph Rewriter / Architect (A_phi), Perceiver Trajectory Reader,
Evidence Builder, Behavioral Supervision (L_beh), and Stochastic Particle Imagination (J_imag).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from envs_stoch import EpisodeRecord
from strategy_critic import PopArtTQCStrategyCritic
from strategy_graph import StrategyGraph
from world_motor import WorldMotorSubstrate


class PerceiverCrossSelfBlock(nn.Module):
    """Cross-attention from learned queries onto trajectory frames + self-attention + FFN."""

    def __init__(self, d_a: int = 128, n_heads: int = 4, ff_mult: int = 2):
        super().__init__()
        assert d_a % n_heads == 0
        self.d_a = int(d_a)
        self.n_heads = int(n_heads)
        self.d_head = self.d_a // self.n_heads

        # Cross-attention (Q from queries, KV from frames)
        self.ln_q1 = nn.LayerNorm(self.d_a)
        self.ln_kv = nn.LayerNorm(self.d_a)
        self.cross_q = nn.Linear(self.d_a, self.d_a)
        self.cross_kv = nn.Linear(self.d_a, 2 * self.d_a)
        self.cross_out = nn.Linear(self.d_a, self.d_a)

        # Self-attention over queries
        self.ln_q2 = nn.LayerNorm(self.d_a)
        self.self_qkv = nn.Linear(self.d_a, 3 * self.d_a)
        self.self_out = nn.Linear(self.d_a, self.d_a)

        # FFN
        self.ln_ff = nn.LayerNorm(self.d_a)
        self.ff = nn.Sequential(
            nn.Linear(self.d_a, self.d_a * ff_mult),
            nn.SiLU(),
            nn.Linear(self.d_a * ff_mult, self.d_a),
        )

    def forward(
        self,
        q: torch.Tensor,
        h: torch.Tensor,
        *,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            q: [B_ep, N_q, d_a]
            h: [B_ep, T, d_a]
            key_mask: optional [B_ep, T] in {0, 1} (1 = valid frame, 0 = padding)
        """
        B, Nq, C = q.shape
        T = h.shape[1]

        # Cross-attention
        qn = self.ln_q1(q)
        hn = self.ln_kv(h)
        cq = self.cross_q(qn).view(B, Nq, self.n_heads, self.d_head).transpose(1, 2)
        ck, cv = self.cross_kv(hn).view(B, T, 2, self.n_heads, self.d_head).unbind(dim=2)
        ck = ck.transpose(1, 2)
        cv = cv.transpose(1, 2)

        logits = torch.matmul(cq, ck.transpose(-2, -1)) / math.sqrt(self.d_head)
        if key_mask is not None:
            valid = key_mask[:, None, None, :] > 0.5
            any_valid = valid.any(dim=-1, keepdim=True)
            safe_valid = torch.where(any_valid, valid, torch.ones_like(valid))
            logits = logits.masked_fill(~safe_valid, -1e9)
        attn = F.softmax(logits, dim=-1)
        cross_res = torch.matmul(attn, cv).transpose(1, 2).reshape(B, Nq, C)
        q = q + self.cross_out(cross_res)

        # Self-attention
        qkv = self.self_qkv(self.ln_q2(q)).view(B, Nq, 3, self.n_heads, self.d_head)
        sq, sk, sv = qkv.unbind(dim=2)
        sq, sk, sv = sq.transpose(1, 2), sk.transpose(1, 2), sv.transpose(1, 2)
        s_logits = torch.matmul(sq, sk.transpose(-2, -1)) / math.sqrt(self.d_head)
        s_attn = F.softmax(s_logits, dim=-1)
        s_res = torch.matmul(s_attn, sv).transpose(1, 2).reshape(B, Nq, C)
        q = q + self.self_out(s_res)

        # FFN
        q = q + self.ff(self.ln_ff(q))
        return q


class PerceiverTrajectoryReader(nn.Module):
    """O(B*T) bidirectional reader over 9 non-redundant frame signals."""

    def __init__(self, d_frame: int, d_a: int = 128, n_queries: int = 12):
        super().__init__()
        self.d_frame = int(d_frame)
        self.d_a = int(d_a)
        self.n_queries = int(n_queries)
        self.proj = nn.Linear(self.d_frame, self.d_a)
        self.bigru = nn.GRU(self.d_a, self.d_a // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.queries = nn.Parameter(torch.randn(1, self.n_queries, self.d_a) * 0.02)
        self.rel_ret_proj = nn.Linear(1, self.d_a)
        self.blocks = nn.ModuleList([PerceiverCrossSelfBlock(self.d_a, n_heads=4) for _ in range(2)])

    def forward(
        self,
        frame_seq: torch.Tensor,
        frame_mask: torch.Tensor,
        rel_ret: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            frame_seq: [B_ep, T, d_frame]
            frame_mask: [B_ep, T] in {0, 1}
            rel_ret: [B_ep, 1] or [B_ep]
        Returns:
            [B_ep, n_queries, d_a]
        """
        if rel_ret.dim() == 1:
            rel_ret = rel_ret.unsqueeze(-1)
        x = F.silu(self.proj(frame_seq)) * frame_mask.unsqueeze(-1)
        h, _ = self.bigru(x)
        h = h * frame_mask.unsqueeze(-1)
        q = self.queries.expand(frame_seq.shape[0], -1, -1) + self.rel_ret_proj(rel_ret).unsqueeze(1)
        for blk in self.blocks:
            q = blk(q, h, key_mask=frame_mask)
        return q


class AdaLNEdgeCrossBlock(nn.Module):
    """Permutation-equivariant AdaLN Graph Transformer block with edge-biased self-attn and memory cross-attn."""

    def __init__(self, d_a: int = 128, n_heads: int = 4, ff_mult: int = 2):
        super().__init__()
        assert d_a % n_heads == 0
        self.d_a = int(d_a)
        self.n_heads = int(n_heads)
        self.d_head = self.d_a // self.n_heads

        # AdaLN modulation for 3 sublayers (shift, scale, gate) -> 9 * d_a
        self.ada_mlp = nn.Sequential(nn.SiLU(), nn.Linear(self.d_a, 9 * self.d_a))
        nn.init.zeros_(self.ada_mlp[1].weight)
        nn.init.zeros_(self.ada_mlp[1].bias)

        # 1. Edge-biased self-attention over M draft slots (unmasked)
        self.ln1 = nn.LayerNorm(self.d_a, elementwise_affine=False)
        self.self_qkv = nn.Linear(self.d_a, 3 * self.d_a)
        self.self_out = nn.Linear(self.d_a, self.d_a)

        # 2. Cross-attention onto memory (stance + trajectory queries + optional peer graph)
        self.ln2 = nn.LayerNorm(self.d_a, elementwise_affine=False)
        self.ln_mem = nn.LayerNorm(self.d_a)
        self.cross_q = nn.Linear(self.d_a, self.d_a)
        self.cross_kv = nn.Linear(self.d_a, 2 * self.d_a)
        self.cross_out = nn.Linear(self.d_a, self.d_a)

        # 3. FFN
        self.ln3 = nn.LayerNorm(self.d_a, elementwise_affine=False)
        self.ff = nn.Sequential(
            nn.Linear(self.d_a, self.d_a * ff_mult),
            nn.SiLU(),
            nn.Linear(self.d_a * ff_mult, self.d_a),
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        r_cond: torch.Tensor,
        *,
        edge_bias: torch.Tensor | None = None,
        mem_key_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, M, C = x.shape
        L_mem = memory.shape[1]

        mods = self.ada_mlp(r_cond).unsqueeze(1).chunk(9, dim=-1)
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = mods

        # 1. Unmasked edge-biased self-attention
        h1 = self.ln1(x) * (1.0 + sc1) + s1
        qkv = self.self_qkv(h1).view(B, M, 3, self.n_heads, self.d_head)
        sq, sk, sv = qkv.unbind(dim=2)
        sq, sk, sv = sq.transpose(1, 2), sk.transpose(1, 2), sv.transpose(1, 2)
        logits = torch.matmul(sq, sk.transpose(-2, -1)) / math.sqrt(self.d_head)
        if edge_bias is not None:
            logits = logits + edge_bias
        attn = F.softmax(logits, dim=-1)
        out1 = torch.matmul(attn, sv).transpose(1, 2).reshape(B, M, C)
        x = x + (1.0 + g1) * self.self_out(out1)

        # 2. Cross-attention onto memory with mem_key_bias
        h2 = self.ln2(x) * (1.0 + sc2) + s2
        mem_n = self.ln_mem(memory)
        cq = self.cross_q(h2).view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        ck, cv = self.cross_kv(mem_n).view(B, L_mem, 2, self.n_heads, self.d_head).unbind(dim=2)
        ck, cv = ck.transpose(1, 2), cv.transpose(1, 2)
        c_logits = torch.matmul(cq, ck.transpose(-2, -1)) / math.sqrt(self.d_head)
        if mem_key_bias is not None:
            c_logits = c_logits + mem_key_bias[:, None, None, :]
        c_attn = F.softmax(c_logits, dim=-1)
        out2 = torch.matmul(c_attn, cv).transpose(1, 2).reshape(B, M, C)
        x = x + (1.0 + g2) * self.cross_out(out2)

        # 3. FFN
        h3 = self.ln3(x) * (1.0 + sc3) + s3
        x = x + (1.0 + g3) * self.ff(h3)
        return x


class IterativeGraphArchitect(nn.Module):
    """Parallel, permutation-equivariant Iterative Graph Transformer (A_phi).

    Reads a draft StrategyGraph + slot telemetry + stance + Perceiver-compressed trajectory evidence
    + optional peer graph, and emits uniform gated residual updates canonicalized onto the (K, U, E, b) manifold.
    """

    def __init__(
        self,
        d_z: int = 64,
        d_u: int = 16,
        d_a: int = 128,
        n_rounds: int = 3,
        n_heads: int = 4,
        n_queries: int = 12,
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.d_u = int(d_u)
        self.d_a = int(d_a)
        self.n_rounds = int(n_rounds)
        self.n_heads = int(n_heads)

        self.stance_proj = nn.Linear(3, self.d_a)  # [beta_opt, alpha_cvar, lambda_pars]
        # Content-based permutation-equivariant projection for active_node_proj = p_t @ Linear([K, U, b/8.0])
        self.active_node_proj = nn.Linear(self.d_z + self.d_u + 1, 32)
        # frame_seq: [z, u_local, u_wide, mean_logstd_wide, d_pol/S, d_env/S, kappa, sigma_epi/S, active_node_proj(32)]
        self.d_frame = self.d_z + 2 * self.d_u + 5 + 32
        self.reader = PerceiverTrajectoryReader(d_frame=self.d_frame, d_a=self.d_a, n_queries=n_queries)
        self.peer_proj = nn.Linear(self.d_z + self.d_u + 1, self.d_a)
        self.type_emb = nn.Embedding(3, self.d_a)

        # Scaled slot input [K, U, b/8.0, fire_rate, mean_V/S, min_dpol/S, var_V/S] + LayerNorm
        self.slot_in = nn.Sequential(nn.Linear(self.d_z + self.d_u + 1 + 4, self.d_a), nn.LayerNorm(self.d_a))
        self.round_emb = nn.Linear(1, self.d_a)
        self.edge_bias = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, self.n_heads))
        self.block = AdaLNEdgeCrossBlock(self.d_a, n_heads=self.n_heads, ff_mult=2)

        self.dk_head, self.gk_logit = nn.Linear(self.d_a, self.d_z), nn.Linear(self.d_a, self.d_z)
        self.du_head, self.gu_logit = nn.Linear(self.d_a, self.d_u), nn.Linear(self.d_a, self.d_u)
        self.db_head, self.gb_logit = nn.Linear(self.d_a, 1), nn.Linear(self.d_a, 1)

        self.eq_proj, self.ek_proj = nn.Linear(self.d_a, 32), nn.Linear(self.d_a, 32)
        self.ee_mlp = nn.Linear(1, 1)
        self.ge_logit = nn.Linear(65, 1)

    def compute_active_node_proj(self, p_seq: torch.Tensor, G: StrategyGraph) -> torch.Tensor:
        """Compute permutation-equivariant `active_node_proj = p_t @ Linear([K, U, b/8.0])`.

        Args:
            p_seq: [B_ep, T, M] routing probabilities
            G: StrategyGraph with batch size B_ep (or 1)
        Returns:
            [B_ep, T, 32]
        """
        node_raw = torch.cat([G.K, G.U, (G.b / 8.0).unsqueeze(-1)], dim=-1)  # [B_g, M, d_z+d_u+1]
        node_emb = self.active_node_proj(node_raw)  # [B_g, M, 32]
        if node_emb.shape[0] == 1 and p_seq.shape[0] > 1:
            node_emb = node_emb.expand(p_seq.shape[0], -1, -1)
        return torch.einsum("btm,bmd->btd", p_seq, node_emb)

    def forward(
        self,
        G_draft: StrategyGraph,
        telem: torch.Tensor,
        stance: torch.Tensor,
        *,
        traj_frames: torch.Tensor | None = None,
        traj_mask: torch.Tensor | None = None,
        rel_ret: torch.Tensor | None = None,
        peer_G: StrategyGraph | None = None,
        sym_noise_std: float = 0.05,
    ) -> StrategyGraph:
        """
        Args:
            G_draft: [B, M, ...]
            telem: [B, M, 4] scaled slot telemetry [fire_rate, mean_V/S, min_dpol/S, var_V/S]
            stance: [B, 3] = [beta_opt, alpha_cvar, lambda_pars]
            traj_frames: optional [B * K_ep, T, d_frame]
            traj_mask: optional [B * K_ep, T]
            rel_ret: optional [B * K_ep, 1]
            peer_G: optional [B, M_peer, ...]
        """
        B, M, _ = G_draft.K.shape
        device = G_draft.K.device
        dtype = G_draft.K.dtype
        cond = self.stance_proj(stance)

        mem_parts = [cond.unsqueeze(1) + self.type_emb.weight[0]]
        mem_bias_parts = [torch.zeros(B, 1, device=device, dtype=dtype)]

        if traj_frames is not None:
            assert traj_mask is not None and rel_ret is not None
            c_traj = self.reader(traj_frames, traj_mask, rel_ret).reshape(B, -1, cond.shape[-1])
            mem_parts.append(c_traj + self.type_emb.weight[1])
            mem_bias_parts.append(torch.zeros(B, c_traj.shape[1], device=device, dtype=dtype))

        if peer_G is not None:
            p_in = torch.cat([peer_G.K, peer_G.U, (peer_G.b / 8.0).unsqueeze(-1)], dim=-1)
            mem_parts.append(self.peer_proj(p_in) + self.type_emb.weight[2])
            # Suppress unused peer slots in cross-attention so they don't outnumber trajectory tokens
            mem_bias_parts.append(-8.0 * F.relu(-6.0 - peer_G.b))

        memory = torch.cat(mem_parts, dim=1)
        mem_key_bias = torch.cat(mem_bias_parts, dim=1)  # [B, L_mem]

        # Post-LayerNorm scale-invariant 0.05 symmetry breaking; self-attention stays unmasked
        x = self.slot_in(torch.cat([G_draft.K, G_draft.U, (G_draft.b / 8.0).unsqueeze(-1), telem], dim=-1))
        if sym_noise_std > 0.0:
            x = x + sym_noise_std * torch.randn_like(x)

        e_b = self.edge_bias(G_draft.E.clamp(-2.5, 2.5).unsqueeze(-1)).permute(0, 3, 1, 2)
        for r in range(self.n_rounds):
            r_frac = torch.full((B, 1), r / max(1, self.n_rounds), device=device, dtype=dtype)
            r_cond = cond + self.round_emb(r_frac)
            x = self.block(x, memory, r_cond, edge_bias=e_b, mem_key_bias=mem_key_bias)

        K_new = G_draft.K + torch.sigmoid(self.gk_logit(x) - 2.0) * self.dk_head(x)
        U_new = G_draft.U + torch.sigmoid(self.gu_logit(x) - 2.0) * self.du_head(x)
        b_new = G_draft.b + torch.sigmoid(self.gb_logit(x) - 2.0).squeeze(-1) * self.db_head(x).squeeze(-1)

        q_e, k_e = self.eq_proj(x), self.ek_proj(x)
        dE = (
            torch.einsum("bid,bjd->bij", q_e, k_e) / math.sqrt(32.0)
            + self.ee_mlp(G_draft.E.unsqueeze(-1)).squeeze(-1)
        )
        ge_in = torch.cat(
            [
                q_e.unsqueeze(2).expand(-1, -1, M, -1),
                k_e.unsqueeze(1).expand(-1, M, -1, -1),
                G_draft.E.unsqueeze(-1),
            ],
            dim=-1,
        )
        E_new = G_draft.E + torch.sigmoid(self.ge_logit(ge_in).squeeze(-1) - 2.0) * dE

        return StrategyGraph(K=K_new, U=U_new, E=E_new, b=b_new).canonicalize()


def build_trajectory_evidence(
    wm_ema: WorldMotorSubstrate,
    critic: PopArtTQCStrategyCritic,
    architect: IterativeGraphArchitect,
    G_draft: StrategyGraph,
    episodes: list[EpisodeRecord],
    *,
    device: torch.device | str = "cpu",
    gamma: float = 0.99,
    max_len: int = 128,
    tau_r: float = 0.2,
    blame_mode: str = "decomposed",
    ref_mean_return: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build Perceiver frame tensors and per-slot telemetry for a batch of (G_draft, episode) pairs.

    Args:
        G_draft: StrategyGraph [B, M, ...]
        episodes: list of B EpisodeRecords (one evidence trajectory per draft)
        blame_mode: "decomposed" (Δ_pol/S, Δ_env/S, κ) or "raw_td" (Ablation A2: raw δ_t/S only)
    Returns:
        traj_frames: [B, T_max, d_frame] (active_node_proj keeps grad w.r.t. architect.active_node_proj)
        traj_mask: [B, T_max]
        rel_ret: [B, 1]
        telem: [B, M, 4] = [fire_rate, mean_V/S, min_dpol/S, var_V/S]
    """
    B = len(episodes)
    assert G_draft.batch_size == B
    M = G_draft.m_max
    s_ret = max(float(critic.ret_popart.scale.item()), 1e-2)

    raw_base_list: list[torch.Tensor] = []
    p_seq_list: list[torch.Tensor] = []
    lengths: list[int] = []
    telem = torch.zeros(B, M, 4, device=device)
    rel_ret = torch.zeros(B, 1, device=device)

    with torch.no_grad():
        for i, ep in enumerate(episodes):
            L = min(ep.ep_len, max_len)
            L_obs = min(ep.obs.shape[0], L + 1)
            obs_i = ep.obs[:L_obs].to(device).unsqueeze(0)
            act_i = ep.act[:L_obs].to(device).unsqueeze(0)
            first_i = ep.is_first[:L_obs].to(device).unsqueeze(0)
            rew_i = ep.rew[:L].to(device)
            cont_i = ep.cont[:L].to(device)

            z_all, _, _, kappa_all, _, _, _ = wm_ema.encode_sequence(obs_i, act_i, first_i)
            z_t = z_all[0, :L]                     # [L, d_z]
            z_next = z_all[0, 1 : L + 1]           # [L, d_z]
            a_t = act_i[0, :L]                     # [L, d_act]
            kappa_t = kappa_all[0, :L]             # [L]

            u_local, _ = wm_ema.infer_sliding_intents(z_t, a_t, window_len=8, valid_len=L)
            u_wide, logstd_wide = wm_ema.infer_sliding_intents(z_t, a_t, window_len=32, valid_len=L)
            mean_ls_wide = logstd_wide.mean(dim=-1, keepdim=True)  # [L, 1]

            d_pol, d_env, v_mean = critic.compute_blame_signals(z_t, a_t, rew_i, cont_i, z_next, gamma=gamma)
            if blame_mode == "raw_td":
                td_err = (d_pol + d_env) / s_ret
                b1 = td_err.clamp(-5.0, 5.0).unsqueeze(-1)
                b2 = torch.zeros_like(b1)
                b3 = torch.zeros_like(b1)
            else:
                b1 = (d_pol / s_ret).clamp(-5.0, 5.0).unsqueeze(-1)
                b2 = (d_env / s_ret).clamp(-5.0, 5.0).unsqueeze(-1)
                b3 = kappa_t.clamp(0.0, 50.0).log1p().unsqueeze(-1)

            g_i = G_draft.slice_single(i).to(device)
            _, p_seq_i = g_i.route_sequence(z_t.unsqueeze(0), is_first=first_i[:, :L], tau_r=tau_r)
            p_i = p_seq_i[0]  # [L, M]

            # Evaluate sigma_epi/S using pre-encoded graph nodes (1 GT pass per episode!)
            H_n, g_G = critic.encode_graph_nodes(g_i)
            raw_n, g_raw_m = critic._raw_node_features(g_i)
            _, _, _, sig_epi = critic.forward_quantiles_from_encoded(
                z_t,
                a_t,
                p_i,
                g_i.expand_batch(L),
                H_n.expand(L, -1, -1),
                g_G.expand(L, -1),
                raw_nodes=raw_n.expand(L, -1, -1),
                g_raw_mean=g_raw_m.expand(L, -1),
            )
            b4 = (sig_epi / s_ret).clamp(0.0, 5.0).unsqueeze(-1)

            base_feat = torch.cat([z_t, u_local, u_wide, mean_ls_wide, b1, b2, b3, b4], dim=-1)  # [L, d_z+2d_u+5]
            raw_base_list.append(base_feat)
            p_seq_list.append(p_i)
            lengths.append(L)

            # Slot telemetry [fire_rate, mean_V/S, min_dpol/S, var_V/S]
            p_sum = p_i.sum(dim=0).clamp(min=1e-6)  # [M]
            fire_rate = p_i.mean(dim=0)  # [M]
            v_norm = (v_mean / s_ret).clamp(-5.0, 5.0)  # [L]
            mean_v = (p_i * v_norm.unsqueeze(-1)).sum(dim=0) / p_sum
            var_v = (p_i * (v_norm.unsqueeze(-1) - mean_v.unsqueeze(0)).pow(2)).sum(dim=0) / p_sum
            # Soft weighted worst policy regret per slot (only where slot has meaningful activation)
            dpol_norm = (d_pol / s_ret).clamp(-5.0, 5.0)  # [L]
            weighted_dpol = torch.where(p_i > 0.05, dpol_norm.unsqueeze(-1).expand(-1, M), torch.zeros_like(p_i))
            min_dpol = weighted_dpol.min(dim=0).values
            telem[i] = torch.stack([fire_rate, mean_v, min_dpol, var_v.sqrt()], dim=-1)
            rel_ret[i, 0] = max(-5.0, min(5.0, (ep.ep_return - ref_mean_return) / s_ret))

    T_max = max(1, max(lengths))
    base_dim = raw_base_list[0].shape[-1]
    base_pad = torch.zeros(B, T_max, base_dim, device=device)
    p_pad = torch.zeros(B, T_max, M, device=device)
    traj_mask = torch.zeros(B, T_max, device=device)

    for i, L in enumerate(lengths):
        base_pad[i, :L] = raw_base_list[i]
        p_pad[i, :L] = p_seq_list[i]
        traj_mask[i, :L] = 1.0

    # Compute learnable permutation-equivariant active_node_proj outside no_grad so architect learns it
    act_node_proj = architect.compute_active_node_proj(p_pad, G_draft.detach().to(device))
    traj_frames = torch.cat([base_pad, act_node_proj], dim=-1)
    return traj_frames, traj_mask, rel_ret, telem


def compute_behavioral_supervision_loss(
    architect: IterativeGraphArchitect,
    wm_ema: WorldMotorSubstrate,
    G_draft: StrategyGraph,
    telem: torch.Tensor,
    stance: torch.Tensor,
    target_z: torch.Tensor,
    target_act: torch.Tensor,
    target_is_first: torch.Tensor,
    target_valid_act: torch.Tensor,
    *,
    traj_frames: torch.Tensor | None = None,
    traj_mask: torch.Tensor | None = None,
    rel_ret: torch.Tensor | None = None,
    peer_G: StrategyGraph | None = None,
    sample_weights: torch.Tensor | None = None,
    tau_r: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Real-Data Behavioral Supervision (L_beh): Blank Compilation & Advantage-Weighted Expert Iteration (AWR).

    Unrolls G' = A_phi(...) through continuous routing + frozen Pi_theta on real buffer sequences
    to minimize unweighted action MSE + graph-wide usage entropy lambda_pars * H(p_bar).
    """
    G_new = architect(
        G_draft,
        telem,
        stance,
        traj_frames=traj_frames,
        traj_mask=traj_mask,
        rel_ret=rel_ret,
        peer_G=peer_G,
    )
    u_seq, p_seq = G_new.route_sequence(target_z, is_first=target_is_first, tau_r=tau_r)
    a_mu, _ = wm_ema.execute_dist(target_z, u_seq)

    # Unweighted action MSE per sample over valid action steps
    mse_step = (a_mu - target_act).pow(2).mean(dim=-1)  # [B, T]
    denom = target_valid_act.sum(dim=-1).clamp(min=1.0)
    per_sample_mse = (mse_step * target_valid_act).sum(dim=-1) / denom  # [B]

    # Graph-wide usage entropy H(p_bar) averaged across full valid sequence length T
    p_bar = (p_seq * target_valid_act.unsqueeze(-1)).sum(dim=1) / denom.unsqueeze(-1)  # [B, M]
    h_usage = StrategyGraph.usage_entropy(p_bar)  # [B]
    lambda_pars = stance[:, 2]  # [B]

    per_sample_loss = per_sample_mse + lambda_pars * h_usage
    if sample_weights is not None:
        w = sample_weights.detach().to(per_sample_loss.dtype)
        loss = (per_sample_loss * w).sum() / w.sum().clamp(min=1e-6)
    else:
        loss = per_sample_loss.mean()

    return loss, {
        "l_beh": float(loss.item()),
        "beh_mse": float(per_sample_mse.mean().item()),
        "beh_h_usage": float(h_usage.mean().item()),
        "beh_eff_nodes": float(torch.exp(h_usage).mean().item()),
    }


def compute_imagination_objective(
    wm: WorldMotorSubstrate,
    critic: PopArtTQCStrategyCritic,
    G_cand: StrategyGraph,
    h_start: torch.Tensor,
    w_start: torch.Tensor,
    z_start: torch.Tensor,
    p_start: torch.Tensor,
    stance: torch.Tensor,
    *,
    gamma: float = 0.99,
    horizon: int = 4,
    s_particles: int = 4,
    alpha_q_blend: float = 0.0,
    drop_top_frac: float = 0.125,
    tau_r: float = 0.2,
    record_step_grad_norms: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stochastic Particle Imagination objective J_imag (to MAXIMIZE) shared by A1 Control & A_phi.

    Args:
        G_cand: [B, M, ...] candidate graphs (with grad flowing into G_cand)
        h_start: [B, M_start, d_h]
        w_start: [B, M_start, d_w]
        z_start: [B, M_start, d_z]
        p_start: [B, M_start, M] warmed-up routing state p_{-1}
        stance: [B, 3] = [beta_opt, alpha_cvar, lambda_pars]
    Returns:
        (j_imag_per_graph [B], metrics dict; if record_step_grad_norms=True, metrics includes `_action_tensors`)
    """
    B, M_start, _ = z_start.shape
    S = int(s_particles)
    H = int(horizon)
    N_p = M_start * S
    device = z_start.device
    s_ret = float(critic.ret_popart.scale.detach().clamp(min=1e-2).item())

    # Flatten (B, M_start, S) -> [B * N_p, ...]
    h_cur = h_start.unsqueeze(2).expand(B, M_start, S, -1).reshape(B * N_p, -1)
    w_cur = w_start.unsqueeze(2).expand(B, M_start, S, -1).reshape(B * N_p, -1)
    z_cur = z_start.unsqueeze(2).expand(B, M_start, S, -1).reshape(B * N_p, -1)
    p_prev = p_start.unsqueeze(2).expand(B, M_start, S, -1).reshape(B * N_p, -1)
    G_rep = G_cand.repeat_interleave(N_p)

    # Pre-encode each candidate graph ONCE (not B*M_start*S times!)
    H_nodes, g_G = critic.encode_graph_nodes(G_cand)
    raw_nodes, g_raw_mean = critic._raw_node_features(G_cand)
    H_nodes_rep = H_nodes.repeat_interleave(N_p, dim=0)
    g_G_rep = g_G.repeat_interleave(N_p, dim=0)
    raw_nodes_rep = raw_nodes.repeat_interleave(N_p, dim=0)
    g_raw_mean_rep = g_raw_mean.repeat_interleave(N_p, dim=0)

    total_rew = torch.zeros(B * N_p, device=device, dtype=z_start.dtype)
    disc = torch.ones(B * N_p, device=device, dtype=z_start.dtype)
    p_accum = torch.zeros(B, G_cand.m_max, device=device, dtype=z_start.dtype)
    action_tensors: list[torch.Tensor] = []

    for _h in range(H):
        u_h, p_h = G_rep.route_step(z_cur, p_prev, tau_r=tau_r)
        a_h, _ = wm.execute_dist(z_cur, u_h)
        if record_step_grad_norms and a_h.requires_grad:
            a_h.retain_grad()
            action_tensors.append(a_h)

        # Accumulate routing probs across all M_start * S * H states per candidate graph
        p_accum = p_accum + p_h.view(B, N_p, G_cand.m_max).mean(dim=1) / float(H)

        h_cur, w_cur, z_cur, r_hat, c_hat = wm.imagine_step(h_cur, w_cur, a_h)
        total_rew = total_rew + disc * r_hat
        disc = disc * gamma * c_hat
        p_prev = p_h

    # Step-H terminal bootstrap: blend conservative V_ref_min -> Q_psi(TQC/CVaR + beta_opt * sigma_epi)
    u_H, p_H = G_rep.route_step(z_cur, p_prev, tau_r=tau_r)
    a_H, _ = wm.execute_dist(z_cur, u_H)

    _, _, v_ref_min = critic.ref_values(z_cur, a_H)
    alpha_q = max(0.0, min(1.0, float(alpha_q_blend)))

    if alpha_q > 0.0:
        _, q_real, _, sigma_epi = critic.forward_quantiles_from_encoded(
            z_cur,
            a_H,
            p_H,
            G_rep,
            H_nodes_rep,
            g_G_rep,
            raw_nodes=raw_nodes_rep,
            g_raw_mean=g_raw_mean_rep,
        )
        alpha_cvar_rep = stance[:, 1].repeat_interleave(N_p)
        beta_opt_rep = stance[:, 0].repeat_interleave(N_p)
        q_term = critic.truncated_or_cvar(q_real, drop_top_frac=drop_top_frac, alpha_cvar=alpha_cvar_rep)
        q_term = q_term + beta_opt_rep * sigma_epi.clamp(max=3.0 * s_ret)
        v_term = (1.0 - alpha_q) * v_ref_min + alpha_q * q_term
        sigma_epi_mean = float(sigma_epi.mean().item())
    else:
        v_term = v_ref_min
        sigma_epi_mean = 0.0

    ret_particles = (total_rew + disc * v_term).view(B, N_p).mean(dim=1)  # [B]
    h_usage = StrategyGraph.usage_entropy(p_accum)  # [B]
    lambda_pars = stance[:, 2]  # [B]
    j_imag = (ret_particles / s_ret) - lambda_pars * h_usage

    metrics: dict = {
        "j_imag": float(j_imag.mean().item()),
        "imag_ret_real": float(ret_particles.mean().item()),
        "imag_h_usage": float(h_usage.mean().item()),
        "imag_eff_nodes": float(torch.exp(h_usage).mean().item()),
        "imag_sigma_epi": sigma_epi_mean,
        "alpha_q_blend": alpha_q,
    }
    if record_step_grad_norms:
        metrics["_action_tensors"] = action_tensors
    return j_imag, metrics
