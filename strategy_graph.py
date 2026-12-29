"""High-Capacity Modular StrategyGraph (v3).

Architecture (per docs/MASTER_PLAN.md Section 2.1):
  - Scalable M-node graph (default M=64, 1-flag ablatable to M=16 flat).
  - Sparse top-k concurrent routing (default k=4, O(k) execution per step).
  - Low-rank factorized transition matrix E = (E_out @ E_in^T) / sqrt(r_e) (O(M * r_e)).
  - Zero-init bottleneck micro-expert nodes:
        a_j(z_t, s_t) = U_j + B_j @ SiLU(LN(A_j @ [z_t, s_t]))
    with B_j zero-initialized for clean, stable startup (r=8 default; r=0 for flat rank-0 ablation).
  - Explicit gated strategy registers s_t in R^{d_s} (d_s=16 default; d_s=0 ablatable):
        s_{t+1} = (1 - g_t) * s_t + g_t * ds_t
  - Post-mix squashing: a_t = tanh(sum_{j in top-k} p_{t,j} * a_j(z_t, s_t)).
  - MoE load-balancing regularizer & zero-regression Node Mitosis primitive.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class StrategyGraph:
    """Batched high-capacity modular Strategy Graph.

    Shapes (with d_in = d_z + d_s):
        K:     [B, M, d_in]       unit-norm trigger keys
        U:     [B, M, d_a]        action bias atoms in [-4.0, 4.0]
        E_out: [B, M, r_e]        outgoing low-rank transition embeddings in [-2.5, 2.5]
        E_in:  [B, M, r_e]        incoming low-rank transition embeddings in [-2.5, 2.5]
        b:     [B, M]             trigger biases in [-8.0, 0.0] (max-shifted)
        A:     [B, M, r, d_in]    micro-expert input projections in [-2.0, 2.0] (r=0 => empty)
        B_w:   [B, M, d_a, r]     micro-expert output projections in [-2.0, 2.0] (zero-init)
        S_g:   [B, M, d_s]        strategy register gate logits in [-4.0, 4.0] (d_s=0 => empty)
        S_u:   [B, M, d_s]        strategy register candidate updates in [-4.0, 4.0]
    """

    K: torch.Tensor
    U: torch.Tensor
    E_out: torch.Tensor
    E_in: torch.Tensor
    b: torch.Tensor
    A: torch.Tensor
    B_w: torch.Tensor
    S_g: torch.Tensor
    S_u: torch.Tensor
    top_k: int = 4
    log_std: torch.Tensor | None = None

    @property
    def batch_size(self) -> int:
        return int(self.K.shape[0])

    @property
    def m_max(self) -> int:
        return int(self.K.shape[1])

    @property
    def d_in(self) -> int:
        return int(self.K.shape[2])

    @property
    def d_s(self) -> int:
        return int(self.S_g.shape[2])

    @property
    def d_z(self) -> int:
        return self.d_in - self.d_s

    @property
    def d_a(self) -> int:
        return int(self.U.shape[2])

    @property
    def edge_rank(self) -> int:
        return int(self.E_out.shape[2])

    @property
    def mlp_rank(self) -> int:
        return int(self.A.shape[2])

    @property
    def device(self) -> torch.device:
        return self.K.device

    @property
    def dtype(self) -> torch.dtype:
        return self.K.dtype

    def num_parameters(self) -> int:
        """Structured parameter count per single graph (batch element)."""
        return sum(t.numel() // self.batch_size for t in self.tensors())

    def tensors(self) -> tuple[torch.Tensor, ...]:
        base = (self.K, self.U, self.E_out, self.E_in, self.b, self.A, self.B_w, self.S_g, self.S_u)
        return base + (self.log_std,) if self.log_std is not None else base

    def edge_matrix(self) -> torch.Tensor:
        """Materialize low-rank transition matrix [B, M, M] = (E_out @ E_in^T) / r_e."""
        scale = 1.0 / float(max(1, self.edge_rank))
        return torch.einsum("bir,bjr->bij", self.E_out, self.E_in) * scale

    def to(self, device: torch.device | str) -> "StrategyGraph":
        return StrategyGraph(
            K=self.K.to(device),
            U=self.U.to(device),
            E_out=self.E_out.to(device),
            E_in=self.E_in.to(device),
            b=self.b.to(device),
            A=self.A.to(device),
            B_w=self.B_w.to(device),
            S_g=self.S_g.to(device),
            S_u=self.S_u.to(device),
            top_k=self.top_k,
            log_std=self.log_std.to(device) if self.log_std is not None else None,
        )

    def detach(self) -> "StrategyGraph":
        return StrategyGraph(
            K=self.K.detach(),
            U=self.U.detach(),
            E_out=self.E_out.detach(),
            E_in=self.E_in.detach(),
            b=self.b.detach(),
            A=self.A.detach(),
            B_w=self.B_w.detach(),
            S_g=self.S_g.detach(),
            S_u=self.S_u.detach(),
            top_k=self.top_k,
            log_std=self.log_std.detach() if self.log_std is not None else None,
        )

    def clone(self) -> "StrategyGraph":
        return StrategyGraph(
            K=self.K.clone(),
            U=self.U.clone(),
            E_out=self.E_out.clone(),
            E_in=self.E_in.clone(),
            b=self.b.clone(),
            A=self.A.clone(),
            B_w=self.B_w.clone(),
            S_g=self.S_g.clone(),
            S_u=self.S_u.clone(),
            top_k=self.top_k,
            log_std=self.log_std.clone() if self.log_std is not None else None,
        )

    def canonicalize(self) -> "StrategyGraph":
        """Enforce unit-norm keys and bounded modular parameters after every edit or gradient step."""
        K = self.K / self.K.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        U = self.U.clamp(-4.0, 4.0)
        E_out = self.E_out.clamp(-2.5, 2.5)
        E_in = self.E_in.clamp(-2.5, 2.5)
        b_shift = self.b - self.b.max(dim=-1, keepdim=True).values
        b = b_shift.clamp(-16.0, 0.0)
        A = self.A.clamp(-2.0, 2.0)
        B_w = self.B_w.clamp(-2.0, 2.0)
        S_g = self.S_g.clamp(-4.0, 4.0)
        S_u = self.S_u.clamp(-4.0, 4.0)
        ls = self.log_std.clamp(-3.0, 0.0) if self.log_std is not None else None
        return StrategyGraph(
            K=K, U=U, E_out=E_out, E_in=E_in, b=b, A=A, B_w=B_w, S_g=S_g, S_u=S_u, top_k=self.top_k, log_std=ls
        )

    def slice_single(self, idx: int) -> "StrategyGraph":
        s = slice(idx, idx + 1)
        return StrategyGraph(
            K=self.K[s], U=self.U[s], E_out=self.E_out[s], E_in=self.E_in[s],
            b=self.b[s], A=self.A[s], B_w=self.B_w[s], S_g=self.S_g[s], S_u=self.S_u[s],
            top_k=self.top_k,
            log_std=self.log_std[s] if self.log_std is not None else None,
        )

    def expand_batch(self, batch_size: int) -> "StrategyGraph":
        assert self.batch_size == 1, "expand_batch expects batch_size == 1"
        B = int(batch_size)
        return StrategyGraph(
            K=self.K.expand(B, -1, -1),
            U=self.U.expand(B, -1, -1),
            E_out=self.E_out.expand(B, -1, -1),
            E_in=self.E_in.expand(B, -1, -1),
            b=self.b.expand(B, -1),
            A=self.A.expand(B, -1, -1, -1),
            B_w=self.B_w.expand(B, -1, -1, -1),
            S_g=self.S_g.expand(B, -1, -1),
            S_u=self.S_u.expand(B, -1, -1),
            top_k=self.top_k,
            log_std=self.log_std.expand(B, -1, -1) if self.log_std is not None else None,
        )

    def repeat_interleave(self, repeats: int) -> "StrategyGraph":
        r = int(repeats)
        return StrategyGraph(
            K=self.K.repeat_interleave(r, dim=0),
            U=self.U.repeat_interleave(r, dim=0),
            E_out=self.E_out.repeat_interleave(r, dim=0),
            E_in=self.E_in.repeat_interleave(r, dim=0),
            b=self.b.repeat_interleave(r, dim=0),
            A=self.A.repeat_interleave(r, dim=0),
            B_w=self.B_w.repeat_interleave(r, dim=0),
            S_g=self.S_g.repeat_interleave(r, dim=0),
            S_u=self.S_u.repeat_interleave(r, dim=0),
            top_k=self.top_k,
            log_std=self.log_std.repeat_interleave(r, dim=0) if self.log_std is not None else None,
        )

    def permute_slots(self, perm: torch.Tensor) -> "StrategyGraph":
        """Apply a node permutation `perm [M]` to verify exact permutation equivariance."""
        return StrategyGraph(
            K=self.K[:, perm, :],
            U=self.U[:, perm, :],
            E_out=self.E_out[:, perm, :],
            E_in=self.E_in[:, perm, :],
            b=self.b[:, perm],
            A=self.A[:, perm, :, :],
            B_w=self.B_w[:, perm, :, :],
            S_g=self.S_g[:, perm, :],
            S_u=self.S_u[:, perm, :],
            top_k=self.top_k,
            log_std=self.log_std[:, perm, :] if self.log_std is not None else None,
        )

    @staticmethod
    def cat(graphs: list["StrategyGraph"]) -> "StrategyGraph":
        has_ls = any(g.log_std is not None for g in graphs)
        ls_cat = (
            torch.cat(
                [
                    g.log_std
                    if g.log_std is not None
                    else torch.full((g.batch_size, g.m_max, g.d_a), -0.7, device=g.device, dtype=g.dtype)
                    for g in graphs
                ],
                dim=0,
            )
            if has_ls
            else None
        )
        return StrategyGraph(
            K=torch.cat([g.K for g in graphs], dim=0),
            U=torch.cat([g.U for g in graphs], dim=0),
            E_out=torch.cat([g.E_out for g in graphs], dim=0),
            E_in=torch.cat([g.E_in for g in graphs], dim=0),
            b=torch.cat([g.b for g in graphs], dim=0),
            A=torch.cat([g.A for g in graphs], dim=0),
            B_w=torch.cat([g.B_w for g in graphs], dim=0),
            S_g=torch.cat([g.S_g for g in graphs], dim=0),
            S_u=torch.cat([g.S_u for g in graphs], dim=0),
            top_k=graphs[0].top_k,
            log_std=ls_cat,
        )

    @staticmethod
    def random_init(
        batch_size: int,
        m_max: int,
        d_z: int,
        d_a: int,
        *,
        top_k: int = 4,
        edge_rank: int = 8,
        node_mlp_rank: int = 8,
        d_s: int = 16,
        n_active: int | None = None,
        stochastic: bool = False,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "StrategyGraph":
        """Initialize a modular StrategyGraph with zero-init micro-expert output B_w."""
        B, M = int(batch_size), int(m_max)
        r_e = max(1, int(edge_rank))
        r_m = max(0, int(node_mlp_rank))
        ds = max(0, int(d_s))
        d_in = int(d_z) + ds
        k_eff = max(1, min(M, int(top_k)))
        n_act = M if n_active is None else max(1, min(M, int(n_active)))

        K = torch.randn(B, M, d_in, device=device, dtype=dtype)
        U = torch.zeros(B, M, d_a, device=device, dtype=dtype)
        U[:, :n_act] = torch.randn(B, n_act, d_a, device=device, dtype=dtype) * 0.7
        E_out = torch.zeros(B, M, r_e, device=device, dtype=dtype)
        E_in = torch.zeros(B, M, r_e, device=device, dtype=dtype)
        E_out[:, :n_act] = torch.randn(B, n_act, r_e, device=device, dtype=dtype) * 0.15
        E_in[:, :n_act] = torch.randn(B, n_act, r_e, device=device, dtype=dtype) * 0.15
        b = torch.full((B, M), -16.0, device=device, dtype=dtype)
        b[:, :n_act] = 0.0

        A = torch.zeros(B, M, r_m, d_in, device=device, dtype=dtype)
        B_w = torch.zeros(B, M, d_a, r_m, device=device, dtype=dtype)  # zero-init residual!
        if r_m > 0:
            A[:, :n_act] = torch.randn(B, n_act, r_m, d_in, device=device, dtype=dtype) / math.sqrt(d_in)

        S_g = torch.full((B, M, ds), -2.0, device=device, dtype=dtype)
        S_u = torch.zeros(B, M, ds, device=device, dtype=dtype)
        if ds > 0:
            S_u[:, :n_act] = torch.randn(B, n_act, ds, device=device, dtype=dtype) * 0.2

        ls = torch.full((B, M, d_a), -0.7, device=device, dtype=dtype) if stochastic else None

        return StrategyGraph(
            K=K, U=U, E_out=E_out, E_in=E_in, b=b, A=A, B_w=B_w, S_g=S_g, S_u=S_u, top_k=k_eff, log_std=ls
        ).canonicalize()

    def init_state(self, batch_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return zero-initialized `(p_prev [B, M], s_prev [B, d_s])`."""
        B = self.batch_size if batch_size is None else int(batch_size)
        p0 = torch.zeros(B, self.m_max, device=self.device, dtype=self.dtype)
        s0 = torch.zeros(B, self.d_s, device=self.device, dtype=self.dtype)
        return p0, s0

    def _route_core(
        self,
        z_t: torch.Tensor,
        p_prev: torch.Tensor,
        s_prev: torch.Tensor | None = None,
        *,
        tau_r: float = 0.2,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Shared O(k) sparse top-k modular routing core returning (a_pre, p_t, s_next, p_dense, log_std_mix)."""
        B, M = self.batch_size, self.m_max
        ds = self.d_s
        if s_prev is None:
            s_prev = torch.zeros(B, ds, device=z_t.device, dtype=z_t.dtype)

        x_in = torch.cat([z_t, s_prev], dim=-1) if ds > 0 else z_t  # [B, d_in]
        x_norm = x_in / x_in.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        k_norm = self.K / self.K.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        cos_sim = torch.einsum("bd,bjd->bj", x_norm, k_norm) / float(tau_r)

        # Low-rank factorized transition bias: O(M * r_e), scaled to match cos_sim range
        e_out_c = self.E_out.clamp(-2.5, 2.5)
        e_in_c = self.E_in.clamp(-2.5, 2.5)
        msg = torch.einsum("bi,bir->br", p_prev, e_out_c)
        edge_bias = torch.einsum("br,bjr->bj", msg, e_in_c) / float(max(1, self.edge_rank))

        logits = cos_sim + edge_bias + self.b.clamp(-16.0, 0.0)
        p_dense = F.softmax(logits, dim=-1)

        k_eff = min(self.top_k, M)
        r_m = self.mlp_rank
        U_c = self.U.clamp(-4.0, 4.0)
        ls_mix: torch.Tensor | None = None

        if k_eff < M:
            topk_vals, topk_idx = torch.topk(logits, k=k_eff, dim=-1)  # [B, k]
            p_k = F.softmax(topk_vals, dim=-1)  # [B, k]
            p_t = torch.zeros_like(logits).scatter_(-1, topk_idx, p_k)

            # Gather strictly top-k active nodes -> O(k) micro-expert execution
            b_idx = torch.arange(B, device=z_t.device).unsqueeze(1).expand(B, k_eff)
            U_k = U_c[b_idx, topk_idx]  # [B, k, d_a]
            if r_m > 0:
                A_k = self.A.clamp(-2.0, 2.0)[b_idx, topk_idx]    # [B, k, r, d_in]
                B_k = self.B_w.clamp(-2.0, 2.0)[b_idx, topk_idx]  # [B, k, d_a, r]
                pre_h = torch.einsum("bkrd,bd->bkr", A_k, x_in)
                h_k = F.silu(F.layer_norm(pre_h, (r_m,)))
                a_k = U_k + torch.einsum("bkar,bkr->bka", B_k, h_k)
            else:
                a_k = U_k

            a_pre = torch.einsum("bk,bka->ba", p_k, a_k)
            if self.log_std is not None:
                ls_k = self.log_std.clamp(-3.0, 0.0)[b_idx, topk_idx]
                ls_mix = torch.einsum("bk,bka->ba", p_k, ls_k).clamp(-3.0, 0.0)
            if ds > 0:
                Sg_k = self.S_g.clamp(-4.0, 4.0)[b_idx, topk_idx]
                Su_k = self.S_u.clamp(-4.0, 4.0)[b_idx, topk_idx]
                g_t = torch.sigmoid(torch.einsum("bk,bks->bs", p_k, Sg_k))
                ds_t = torch.tanh(torch.einsum("bk,bks->bs", p_k, Su_k))
                s_next = (1.0 - g_t) * s_prev + g_t * ds_t
            else:
                s_next = s_prev
        else:
            p_t = p_dense
            if r_m > 0:
                pre_h = torch.einsum("bmrd,bd->bmr", self.A.clamp(-2.0, 2.0), x_in)
                h_m = F.silu(F.layer_norm(pre_h, (r_m,)))
                a_m = U_c + torch.einsum("bmar,bmr->bma", self.B_w.clamp(-2.0, 2.0), h_m)
            else:
                a_m = U_c
            a_pre = torch.einsum("bm,bma->ba", p_t, a_m)
            if self.log_std is not None:
                ls_mix = torch.einsum("bm,bma->ba", p_t, self.log_std.clamp(-3.0, 0.0)).clamp(-3.0, 0.0)
            if ds > 0:
                g_t = torch.sigmoid(torch.einsum("bm,bms->bs", p_t, self.S_g.clamp(-4.0, 4.0)))
                ds_t = torch.tanh(torch.einsum("bm,bms->bs", p_t, self.S_u.clamp(-4.0, 4.0)))
                s_next = (1.0 - g_t) * s_prev + g_t * ds_t
            else:
                s_next = s_prev

        return a_pre, p_t, s_next, p_dense, ls_mix

    def route_step(
        self,
        z_t: torch.Tensor,
        p_prev: torch.Tensor,
        s_prev: torch.Tensor | None = None,
        *,
        tau_r: float = 0.2,
        return_dense_p: bool = False,
    ):
        """Single O(k) sparse top-k modular routing step.

        Args:
            z_t:    [B, d_z]
            p_prev: [B, M]   previous node occupancy (zeros at episode start)
            s_prev: [B, d_s] previous strategy register state (optional; zeros if None)
        Returns:
            `(a_t, p_t, s_next)` (or `(a_t, p_t, s_next, p_dense)` when `return_dense_p=True`).
        """
        a_pre, p_t, s_next, p_dense, _ = self._route_core(z_t, p_prev, s_prev, tau_r=tau_r)
        a_t = torch.tanh(a_pre)
        if return_dense_p:
            return a_t, p_t, s_next, p_dense
        return a_t, p_t, s_next

    def route_step_stochastic(
        self,
        z_t: torch.Tensor,
        p_prev: torch.Tensor,
        s_prev: torch.Tensor | None = None,
        *,
        tau_r: float = 0.2,
        default_log_std: float = -0.7,
        return_dense_p: bool = False,
    ):
        """Stochastic tanh-Normal routing step for imagined REINFORCE (`--actor-grad reinforce`).

        Samples `raw ~ Normal(a_pre, std)` (detached sample for score-function gradient) and evaluates
        exact `log_prob(a_t)` + Gaussian entropy `H` wrt `(a_pre, log_std)` so log_prob has full gradient.
        """
        a_pre, p_t, s_next, p_dense, ls_mix = self._route_core(z_t, p_prev, s_prev, tau_r=tau_r)
        if ls_mix is None:
            ls_mix = torch.full_like(a_pre, float(default_log_std))
        std = ls_mix.clamp(-3.0, 0.0).exp()
        dist = torch.distributions.Normal(a_pre, std)
        raw = dist.sample()  # score-function sample: detached from (a_pre, std)
        a_t = torch.tanh(raw)
        log_det = 2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))
        log_prob = (dist.log_prob(raw) - log_det).sum(dim=-1)  # [B]
        entropy = dist.entropy().sum(dim=-1)  # [B]
        if return_dense_p:
            return a_t, p_t, s_next, p_dense, log_prob, entropy
        return a_t, p_t, s_next, log_prob, entropy

    def route_sequence(
        self,
        z_seq: torch.Tensor,
        is_first: torch.Tensor | None = None,
        p_init: torch.Tensor | None = None,
        s_init: torch.Tensor | None = None,
        *,
        tau_r: float = 0.2,
        return_dense_p: bool = False,
    ):
        """Roll modular routing across z_seq [B, T, d_z], resetting (p, s) = 0 where is_first == 1."""
        B, T, _ = z_seq.shape
        p_prev = (
            torch.zeros(B, self.m_max, device=z_seq.device, dtype=z_seq.dtype)
            if p_init is None
            else p_init
        )
        s_prev = (
            torch.zeros(B, self.d_s, device=z_seq.device, dtype=z_seq.dtype)
            if s_init is None
            else s_init
        )
        a_list: list[torch.Tensor] = []
        p_list: list[torch.Tensor] = []
        s_list: list[torch.Tensor] = []
        pd_list: list[torch.Tensor] = []
        for t in range(T):
            if is_first is not None:
                keep = 1.0 - is_first[:, t : t + 1].to(z_seq.dtype)
                p_prev = p_prev * keep
                if self.d_s > 0:
                    s_prev = s_prev * keep
            if return_dense_p:
                a_t, p_t, s_t, pd_t = self.route_step(
                    z_seq[:, t], p_prev, s_prev, tau_r=tau_r, return_dense_p=True
                )
                pd_list.append(pd_t)
            else:
                a_t, p_t, s_t = self.route_step(z_seq[:, t], p_prev, s_prev, tau_r=tau_r)
            a_list.append(a_t)
            p_list.append(p_t)
            s_list.append(s_t)
            p_prev, s_prev = p_t, s_t
        a_seq = torch.stack(a_list, dim=1)
        p_seq = torch.stack(p_list, dim=1)
        s_seq = torch.stack(s_list, dim=1)
        if return_dense_p:
            return a_seq, p_seq, s_seq, torch.stack(pd_list, dim=1)
        return a_seq, p_seq, s_seq

    def mitosis_split(self, slot_src: int, slot_dst: int, *, eps: float = 0.02) -> "StrategyGraph":
        """Zero-regression Node Mitosis: split `slot_src` into siblings `(slot_src, slot_dst)`.

        At eps=0 (with top_k >= 2), shifting both biases by -ln(2) preserves the exact sum of
        routing probabilities, edge messages, action mix, and register updates bit-for-bit.
        Small orthogonal eps breaks symmetry so subsequent edits specialize the two halves.
        """
        assert self.batch_size == 1, "mitosis_split operates on a single graph (batch_size == 1)"
        g = self.clone()
        s, d = int(slot_src), int(slot_dst)
        assert s != d and 0 <= s < self.m_max and 0 <= d < self.m_max
        with torch.no_grad():
            k_src = g.K[0, s].clone()
            if eps > 0.0:
                noise = torch.randn_like(k_src)
                noise = noise - (noise * k_src).sum() * k_src
                noise = noise / noise.norm().clamp(min=1e-6)
                g.K[0, s] = F.normalize(k_src + eps * noise, dim=-1, eps=1e-6)
                g.K[0, d] = F.normalize(k_src - eps * noise, dim=-1, eps=1e-6)
            else:
                g.K[0, d].copy_(k_src)
            g.U[0, d].copy_(g.U[0, s])
            g.E_out[0, d].copy_(g.E_out[0, s])
            g.E_in[0, d].copy_(g.E_in[0, s])
            g.A[0, d].copy_(g.A[0, s])
            g.B_w[0, d].copy_(g.B_w[0, s])
            g.S_g[0, d].copy_(g.S_g[0, s])
            g.S_u[0, d].copy_(g.S_u[0, s])
            if g.log_std is not None:
                g.log_std[0, d].copy_(g.log_std[0, s])
            b_split = g.b[0, s] - math.log(2.0)
            g.b[0, s] = b_split
            g.b[0, d] = b_split
        return g.canonicalize()

    @staticmethod
    def usage_entropy(p_bar: torch.Tensor) -> torch.Tensor:
        p = p_bar.clamp(min=1e-8)
        return -(p * p.log()).sum(dim=-1)

    @staticmethod
    def normalized_usage_entropy(p_bar: torch.Tensor) -> torch.Tensor:
        """Scale-free usage entropy H(p_bar) / ln(M_max) in [0, 1]."""
        m_max = max(2, int(p_bar.shape[-1]))
        return StrategyGraph.usage_entropy(p_bar) / math.log(m_max)

    @staticmethod
    def effective_active_nodes(p_bar: torch.Tensor) -> torch.Tensor:
        return torch.exp(StrategyGraph.usage_entropy(p_bar))

    @staticmethod
    def load_balance_loss(p_sparse_bar: torch.Tensor, p_dense_bar: torch.Tensor) -> torch.Tensor:
        """MoE load-balancing regularizer: M * sum_j(f_j.detach() * P_j) - 1.0 (>= 0; 0 at uniform)."""
        m = float(p_sparse_bar.shape[-1])
        return (m * (p_sparse_bar.detach() * p_dense_bar).sum(dim=-1) - 1.0).clamp(min=0.0)

    def state_dict(self) -> dict:
        d = {
            "K": self.K.detach().cpu(),
            "U": self.U.detach().cpu(),
            "E_out": self.E_out.detach().cpu(),
            "E_in": self.E_in.detach().cpu(),
            "b": self.b.detach().cpu(),
            "A": self.A.detach().cpu(),
            "B_w": self.B_w.detach().cpu(),
            "S_g": self.S_g.detach().cpu(),
            "S_u": self.S_u.detach().cpu(),
            "top_k": int(self.top_k),
        }
        if self.log_std is not None:
            d["log_std"] = self.log_std.detach().cpu()
        return d

    @staticmethod
    def from_state_dict(d: dict, device: torch.device | str = "cpu") -> "StrategyGraph":
        return StrategyGraph(
            K=d["K"].to(device),
            U=d["U"].to(device),
            E_out=d["E_out"].to(device),
            E_in=d["E_in"].to(device),
            b=d["b"].to(device),
            A=d["A"].to(device),
            B_w=d["B_w"].to(device),
            S_g=d["S_g"].to(device),
            S_u=d["S_u"].to(device),
            top_k=int(d.get("top_k", 4)),
            log_std=d["log_std"].to(device) if d.get("log_std") is not None else None,
        )


def st_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Straight-through clamp: exact forward bounds [lo, hi] with unit gradient everywhere."""
    return x + (x.clamp(lo, hi) - x).detach()


def apply_graph_delta_diff(
    G_parent: StrategyGraph,
    dK_raw: torch.Tensor,
    dU_raw: torch.Tensor,
    dE_out_raw: torch.Tensor,
    dE_in_raw: torch.Tensor,
    db_raw: torch.Tensor,
    gate: torch.Tensor | tuple[torch.Tensor, ...],
    *,
    dA_raw: torch.Tensor | None = None,
    dB_raw: torch.Tensor | None = None,
    dSg_raw: torch.Tensor | None = None,
    dSu_raw: torch.Tensor | None = None,
    edit_mask: torch.Tensor | None = None,
    scales: tuple[float, ...] = (0.5, 2.0, 1.0, 1.0, 4.0, 0.5, 0.5, 1.5, 1.5),
) -> tuple[StrategyGraph, torch.Tensor]:
    """Differentiable tangent-space + ST-clamp sparse masked residual update on modular StrategyGraph.

    When `edit_mask [B, M]` (in {0, 1}) is provided, all nodes with `edit_mask == 0` remain
    bit-for-bit identical to `G_parent` (surgical sparse patching).
    """
    sk, su, seo, sei, sb, sa, sbw, ssg, ssu = scales

    if isinstance(gate, tuple):
        g_K, g_U, g_Eo, g_Ei, g_b = gate[:5]
        g_A = gate[5] if len(gate) > 5 else g_U
        g_B = gate[6] if len(gate) > 6 else g_U
        g_Sg = gate[7] if len(gate) > 7 else g_U
        g_Su = gate[8] if len(gate) > 8 else g_U
    else:
        g_K = g_U = g_Eo = g_Ei = g_b = g_A = g_B = g_Sg = g_Su = gate

    if edit_mask is not None:
        m = edit_mask.to(G_parent.dtype)
        g_K, g_U, g_Eo, g_Ei, g_b = g_K * m, g_U * m, g_Eo * m, g_Ei * m, g_b * m
        g_A, g_B, g_Sg, g_Su = g_A * m, g_B * m, g_Sg * m, g_Su * m

    def _u1(g: torch.Tensor) -> torch.Tensor:
        return g.unsqueeze(-1) if g.ndim == 2 else g

    def _u2(g: torch.Tensor) -> torch.Tensor:
        return g.unsqueeze(-1).unsqueeze(-1) if g.ndim == 2 else g

    # Tangent-plane update on K (exact unit norm, bit-exact on masked nodes)
    dK = sk * dK_raw
    dot = (dK * G_parent.K).sum(dim=-1, keepdim=True)
    dK_tan = dK - dot * G_parent.K
    K_upd = F.normalize(G_parent.K + _u1(g_K) * dK_tan, dim=-1, eps=1e-6)
    K_new = torch.where(edit_mask.unsqueeze(-1) > 0.5, K_upd, G_parent.K) if edit_mask is not None else K_upd

    U_raw = G_parent.U + _u1(g_U) * (su * dU_raw)
    Eo_raw = G_parent.E_out + _u1(g_Eo) * (seo * dE_out_raw)
    Ei_raw = G_parent.E_in + _u1(g_Ei) * (sei * dE_in_raw)
    b_pre = G_parent.b + g_b * (sb * db_raw)
    b_shifted = b_pre - b_pre.max(dim=-1, keepdim=True).values

    U_new = st_clamp(U_raw, -4.0, 4.0)
    Eo_new = st_clamp(Eo_raw, -2.5, 2.5)
    Ei_new = st_clamp(Ei_raw, -2.5, 2.5)
    b_new = st_clamp(b_shifted, -16.0, 0.0)

    if edit_mask is not None:
        m1 = edit_mask.unsqueeze(-1) > 0.5
        U_new = torch.where(m1, U_new, G_parent.U)
        Eo_new = torch.where(m1, Eo_new, G_parent.E_out)
        Ei_new = torch.where(m1, Ei_new, G_parent.E_in)
        b_new = torch.where(edit_mask > 0.5, b_new, G_parent.b)

    ov_loss = (
        F.relu(U_raw.abs() - 4.0).pow(2).mean()
        + F.relu(Eo_raw.abs() - 2.5).pow(2).mean()
        + F.relu(Ei_raw.abs() - 2.5).pow(2).mean()
        + F.relu(-16.0 - b_shifted).pow(2).mean()
    )

    if dA_raw is not None and G_parent.mlp_rank > 0:
        A_raw = G_parent.A + _u2(g_A) * (sa * dA_raw)
        A_new = st_clamp(A_raw, -2.0, 2.0)
        if edit_mask is not None:
            A_new = torch.where(edit_mask.unsqueeze(-1).unsqueeze(-1) > 0.5, A_new, G_parent.A)
        ov_loss = ov_loss + F.relu(A_raw.abs() - 2.0).pow(2).mean()
    else:
        A_new = G_parent.A

    if dB_raw is not None and G_parent.mlp_rank > 0:
        B_raw = G_parent.B_w + _u2(g_B) * (sbw * dB_raw)
        B_new = st_clamp(B_raw, -2.0, 2.0)
        if edit_mask is not None:
            B_new = torch.where(edit_mask.unsqueeze(-1).unsqueeze(-1) > 0.5, B_new, G_parent.B_w)
        ov_loss = ov_loss + F.relu(B_raw.abs() - 2.0).pow(2).mean()
    else:
        B_new = G_parent.B_w

    if dSg_raw is not None and G_parent.d_s > 0:
        Sg_raw = G_parent.S_g + _u1(g_Sg) * (ssg * dSg_raw)
        Sg_new = st_clamp(Sg_raw, -4.0, 4.0)
        if edit_mask is not None:
            Sg_new = torch.where(edit_mask.unsqueeze(-1) > 0.5, Sg_new, G_parent.S_g)
        ov_loss = ov_loss + F.relu(Sg_raw.abs() - 4.0).pow(2).mean()
    else:
        Sg_new = G_parent.S_g

    if dSu_raw is not None and G_parent.d_s > 0:
        Su_raw = G_parent.S_u + _u1(g_Su) * (ssu * dSu_raw)
        Su_new = st_clamp(Su_raw, -4.0, 4.0)
        if edit_mask is not None:
            Su_new = torch.where(edit_mask.unsqueeze(-1) > 0.5, Su_new, G_parent.S_u)
        ov_loss = ov_loss + F.relu(Su_raw.abs() - 4.0).pow(2).mean()
    else:
        Su_new = G_parent.S_u

    g_out = StrategyGraph(
        K=K_new, U=U_new, E_out=Eo_new, E_in=Ei_new, b=b_new,
        A=A_new, B_w=B_new, S_g=Sg_new, S_u=Su_new, top_k=G_parent.top_k,
        log_std=G_parent.log_std,
    )
    return g_out, ov_loss
