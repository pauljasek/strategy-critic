"""High-Capacity Stochastic Modular StrategyGraph (v4.0).

Preserves v3's proven M=64, top_k=4, low-rank E, zero-init bottleneck micro-experts, and gated
strategy registers, while adding:
  - Per-node bounded log_std [B, M, d_a] for native tanh-normal stochastic policy execution
    (supporting DreamerV3-style Imagined REINFORCE + entropy regularization).
  - Bit-exact edit_mask preservation on b_new and all tensors inside apply_graph_delta_diff.
  - Constant-energy node-subset VP-SDE mutation primitive for Tier-0 pool exploration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch.distributions import Normal
import torch.nn.functional as F


def tanh_normal_sample_and_logprob(
    mu: torch.Tensor,
    log_std: torch.Tensor,
    *,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reparameterized tanh-squashed Gaussian sample, per-element log_prob, and raw Gaussian entropy."""
    ls = log_std.clamp(-3.0, 0.0)
    std = ls.exp()
    dist = Normal(mu, std)
    raw = mu if deterministic else dist.rsample()
    a = torch.tanh(raw)
    log_det = 2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))
    log_prob = dist.log_prob(raw) - log_det
    ent = 0.5 + 0.5 * math.log(2.0 * math.pi) + ls
    return a, log_prob, ent


@dataclass
class StrategyGraph:
    """Batched high-capacity stochastic modular Strategy Graph."""

    K: torch.Tensor
    U: torch.Tensor
    E_out: torch.Tensor
    E_in: torch.Tensor
    b: torch.Tensor
    A: torch.Tensor
    B_w: torch.Tensor
    S_g: torch.Tensor
    S_u: torch.Tensor
    log_std: torch.Tensor
    top_k: int = 4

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
        return sum(t.numel() // self.batch_size for t in self.tensors())

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.K, self.U, self.E_out, self.E_in, self.b, self.A, self.B_w, self.S_g, self.S_u, self.log_std)

    def edge_matrix(self) -> torch.Tensor:
        scale = 1.0 / float(max(1, self.edge_rank))
        return torch.einsum("bir,bjr->bij", self.E_out, self.E_in) * scale

    def to(self, device: torch.device | str) -> "StrategyGraph":
        return StrategyGraph(*[t.to(device) for t in self.tensors()], top_k=self.top_k)

    def detach(self) -> "StrategyGraph":
        return StrategyGraph(*[t.detach() for t in self.tensors()], top_k=self.top_k)

    def clone(self) -> "StrategyGraph":
        return StrategyGraph(*[t.clone() for t in self.tensors()], top_k=self.top_k)

    def canonicalize(self) -> "StrategyGraph":
        K = self.K / self.K.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        U = self.U.clamp(-4.0, 4.0)
        E_out = self.E_out.clamp(-2.5, 2.5)
        E_in = self.E_in.clamp(-2.5, 2.5)
        b = (self.b - self.b.max(dim=-1, keepdim=True).values).clamp(-16.0, 0.0)
        A = self.A.clamp(-2.0, 2.0)
        B_w = self.B_w.clamp(-2.0, 2.0)
        S_g = self.S_g.clamp(-4.0, 4.0)
        S_u = self.S_u.clamp(-4.0, 4.0)
        ls = self.log_std.clamp(-3.0, 0.0)
        return StrategyGraph(K, U, E_out, E_in, b, A, B_w, S_g, S_u, ls, top_k=self.top_k)

    def slice_single(self, idx: int) -> "StrategyGraph":
        s = slice(idx, idx + 1)
        return StrategyGraph(*[t[s] for t in self.tensors()], top_k=self.top_k)

    def expand_batch(self, batch_size: int) -> "StrategyGraph":
        assert self.batch_size == 1
        B = int(batch_size)
        return StrategyGraph(*[t.expand(B, *([-1] * (t.ndim - 1))) for t in self.tensors()], top_k=self.top_k)

    def repeat_interleave(self, repeats: int) -> "StrategyGraph":
        r = int(repeats)
        return StrategyGraph(*[t.repeat_interleave(r, dim=0) for t in self.tensors()], top_k=self.top_k)

    def permute_slots(self, perm: torch.Tensor) -> "StrategyGraph":
        return StrategyGraph(*[t[:, perm] for t in self.tensors()], top_k=self.top_k)

    @staticmethod
    def cat(graphs: list["StrategyGraph"]) -> "StrategyGraph":
        cols = [torch.cat([g.tensors()[i] for g in graphs], dim=0) for i in range(10)]
        return StrategyGraph(*cols, top_k=graphs[0].top_k)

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
        init_log_std: float = -1.2,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "StrategyGraph":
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
        B_w = torch.zeros(B, M, d_a, r_m, device=device, dtype=dtype)
        if r_m > 0:
            A[:, :n_act] = torch.randn(B, n_act, r_m, d_in, device=device, dtype=dtype) / math.sqrt(d_in)

        S_g = torch.full((B, M, ds), -2.0, device=device, dtype=dtype)
        S_u = torch.zeros(B, M, ds, device=device, dtype=dtype)
        if ds > 0:
            S_u[:, :n_act] = torch.randn(B, n_act, ds, device=device, dtype=dtype) * 0.2

        ls = torch.full((B, M, d_a), float(init_log_std), device=device, dtype=dtype)
        return StrategyGraph(K, U, E_out, E_in, b, A, B_w, S_g, S_u, ls, top_k=k_eff).canonicalize()

    def init_state(self, batch_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B = self.batch_size if batch_size is None else int(batch_size)
        return (
            torch.zeros(B, self.m_max, device=self.device, dtype=self.dtype),
            torch.zeros(B, self.d_s, device=self.device, dtype=self.dtype),
        )

    def _route_pre(
        self,
        z_t: torch.Tensor,
        p_prev: torch.Tensor,
        s_prev: torch.Tensor | None = None,
        *,
        tau_r: float = 0.2,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M = self.batch_size, self.m_max
        ds = self.d_s
        if s_prev is None:
            s_prev = torch.zeros(B, ds, device=z_t.device, dtype=z_t.dtype)

        x_in = torch.cat([z_t, s_prev], dim=-1) if ds > 0 else z_t
        x_norm = x_in / x_in.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        k_norm = self.K / self.K.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        cos_sim = torch.einsum("bd,bjd->bj", x_norm, k_norm) / float(tau_r)

        e_out_c = self.E_out.clamp(-2.5, 2.5)
        e_in_c = self.E_in.clamp(-2.5, 2.5)
        msg = torch.einsum("bi,bir->br", p_prev, e_out_c)
        edge_bias = torch.einsum("br,bjr->bj", msg, e_in_c) / float(max(1, self.edge_rank))

        logits = cos_sim + edge_bias + self.b.clamp(-16.0, 0.0)
        p_dense = F.softmax(logits, dim=-1)

        k_eff = min(self.top_k, M)
        r_m = self.mlp_rank
        U_c = self.U.clamp(-4.0, 4.0)
        ls_c = self.log_std.clamp(-3.0, 0.0)

        if k_eff < M:
            topk_vals, topk_idx = torch.topk(logits, k=k_eff, dim=-1)
            p_k = F.softmax(topk_vals, dim=-1)
            p_t = torch.zeros_like(logits).scatter_(-1, topk_idx, p_k)

            b_idx = torch.arange(B, device=z_t.device).unsqueeze(1).expand(B, k_eff)
            U_k = U_c[b_idx, topk_idx]
            ls_k = ls_c[b_idx, topk_idx]
            if r_m > 0:
                A_k = self.A.clamp(-2.0, 2.0)[b_idx, topk_idx]
                B_k = self.B_w.clamp(-2.0, 2.0)[b_idx, topk_idx]
                pre_h = torch.einsum("bkrd,bd->bkr", A_k, x_in)
                h_k = F.silu(F.layer_norm(pre_h, (r_m,)))
                a_k = U_k + torch.einsum("bkar,bkr->bka", B_k, h_k)
            else:
                a_k = U_k

            a_pre = torch.einsum("bk,bka->ba", p_k, a_k)
            ls_pre = torch.einsum("bk,bka->ba", p_k, ls_k)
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
            ls_pre = torch.einsum("bm,bma->ba", p_t, ls_c)
            if ds > 0:
                g_t = torch.sigmoid(torch.einsum("bm,bms->bs", p_t, self.S_g.clamp(-4.0, 4.0)))
                ds_t = torch.tanh(torch.einsum("bm,bms->bs", p_t, self.S_u.clamp(-4.0, 4.0)))
                s_next = (1.0 - g_t) * s_prev + g_t * ds_t
            else:
                s_next = s_prev

        return a_pre, ls_pre, p_t, s_next, p_dense

    def route_step(
        self,
        z_t: torch.Tensor,
        p_prev: torch.Tensor,
        s_prev: torch.Tensor | None = None,
        *,
        tau_r: float = 0.2,
        deterministic: bool = True,
        return_dense_p: bool = False,
        return_dist: bool = False,
    ):
        a_pre, ls_pre, p_t, s_next, p_dense = self._route_pre(z_t, p_prev, s_prev, tau_r=tau_r)
        if return_dist:
            a_t, lp, ent = tanh_normal_sample_and_logprob(a_pre, ls_pre, deterministic=deterministic)
            return a_t, lp.sum(dim=-1), ent.sum(dim=-1), p_t, s_next, p_dense
        if deterministic:
            a_t = torch.tanh(a_pre)
        else:
            a_t, _, _ = tanh_normal_sample_and_logprob(a_pre, ls_pre, deterministic=False)
        if return_dense_p:
            return a_t, p_t, s_next, p_dense
        return a_t, p_t, s_next

    def route_sequence(
        self,
        z_seq: torch.Tensor,
        is_first: torch.Tensor | None = None,
        p_init: torch.Tensor | None = None,
        s_init: torch.Tensor | None = None,
        *,
        tau_r: float = 0.2,
        deterministic: bool = True,
        return_dense_p: bool = False,
    ):
        B, T, _ = z_seq.shape
        p_prev = torch.zeros(B, self.m_max, device=z_seq.device, dtype=z_seq.dtype) if p_init is None else p_init
        s_prev = torch.zeros(B, self.d_s, device=z_seq.device, dtype=z_seq.dtype) if s_init is None else s_init
        a_list, p_list, s_list, pd_list = [], [], [], []
        for t in range(T):
            if is_first is not None:
                keep = 1.0 - is_first[:, t : t + 1].to(z_seq.dtype)
                p_prev = p_prev * keep
                if self.d_s > 0:
                    s_prev = s_prev * keep
            if return_dense_p:
                a_t, p_t, s_t, pd_t = self.route_step(
                    z_seq[:, t], p_prev, s_prev, tau_r=tau_r, deterministic=deterministic, return_dense_p=True
                )
                pd_list.append(pd_t)
            else:
                a_t, p_t, s_t = self.route_step(
                    z_seq[:, t], p_prev, s_prev, tau_r=tau_r, deterministic=deterministic
                )
            a_list.append(a_t)
            p_list.append(p_t)
            s_list.append(s_t)
            p_prev, s_prev = p_t, s_t
        a_seq, p_seq, s_seq = torch.stack(a_list, dim=1), torch.stack(p_list, dim=1), torch.stack(s_list, dim=1)
        if return_dense_p:
            return a_seq, p_seq, s_seq, torch.stack(pd_list, dim=1)
        return a_seq, p_seq, s_seq

    @staticmethod
    def usage_entropy(p_bar: torch.Tensor) -> torch.Tensor:
        p = p_bar.clamp(min=1e-8)
        return -(p * p.log()).sum(dim=-1)

    @staticmethod
    def effective_active_nodes(p_bar: torch.Tensor) -> torch.Tensor:
        return torch.exp(StrategyGraph.usage_entropy(p_bar))

    @staticmethod
    def load_balance_loss(p_sparse_bar: torch.Tensor, p_dense_bar: torch.Tensor) -> torch.Tensor:
        m = float(p_sparse_bar.shape[-1])
        return (m * (p_sparse_bar.detach() * p_dense_bar).sum(dim=-1) - 1.0).clamp(min=0.0)

    def state_dict(self) -> dict:
        names = ("K", "U", "E_out", "E_in", "b", "A", "B_w", "S_g", "S_u", "log_std")
        d = {n: t.detach().cpu() for n, t in zip(names, self.tensors())}
        d["top_k"] = int(self.top_k)
        return d

    @staticmethod
    def from_state_dict(d: dict, device: torch.device | str = "cpu") -> "StrategyGraph":
        U = d["U"].to(device)
        ls = d["log_std"].to(device) if "log_std" in d else torch.full_like(U, -1.2)
        return StrategyGraph(
            K=d["K"].to(device), U=U, E_out=d["E_out"].to(device), E_in=d["E_in"].to(device),
            b=d["b"].to(device), A=d["A"].to(device), B_w=d["B_w"].to(device),
            S_g=d["S_g"].to(device), S_u=d["S_u"].to(device), log_std=ls,
            top_k=int(d.get("top_k", 4)),
        )


def st_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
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
    dls_raw: torch.Tensor | None = None,
    edit_mask: torch.Tensor | None = None,
    scales: tuple[float, ...] = (0.5, 2.0, 1.0, 1.0, 4.0, 0.5, 0.5, 1.5, 1.5, 0.5),
) -> tuple[StrategyGraph, torch.Tensor]:
    """Differentiable tangent-space + ST-clamp sparse masked residual update (bit-exact on edit_mask==0)."""
    sk, su, seo, sei, sb, sa, sbw, ssg, ssu, sls = scales
    if isinstance(gate, tuple):
        g_K, g_U, g_Eo, g_Ei, g_b = gate[:5]
        g_A = gate[5] if len(gate) > 5 else g_U
        g_B = gate[6] if len(gate) > 6 else g_U
        g_Sg = gate[7] if len(gate) > 7 else g_U
        g_Su = gate[8] if len(gate) > 8 else g_U
        g_ls = gate[9] if len(gate) > 9 else g_U
    else:
        g_K = g_U = g_Eo = g_Ei = g_b = g_A = g_B = g_Sg = g_Su = g_ls = gate

    if edit_mask is not None:
        m = edit_mask.to(G_parent.dtype)
        g_K, g_U, g_Eo, g_Ei, g_b = g_K * m, g_U * m, g_Eo * m, g_Ei * m, g_b * m
        g_A, g_B, g_Sg, g_Su, g_ls = g_A * m, g_B * m, g_Sg * m, g_Su * m, g_ls * m

    def _u1(g: torch.Tensor) -> torch.Tensor:
        return g.unsqueeze(-1) if g.ndim == 2 else g

    def _u2(g: torch.Tensor) -> torch.Tensor:
        return g.unsqueeze(-1).unsqueeze(-1) if g.ndim == 2 else g

    dK = sk * dK_raw
    dot = (dK * G_parent.K).sum(dim=-1, keepdim=True)
    K_upd = F.normalize(G_parent.K + _u1(g_K) * (dK - dot * G_parent.K), dim=-1, eps=1e-6)
    K_new = torch.where(edit_mask.unsqueeze(-1) > 0.5, K_upd, G_parent.K) if edit_mask is not None else K_upd

    U_raw = G_parent.U + _u1(g_U) * (su * dU_raw)
    Eo_raw = G_parent.E_out + _u1(g_Eo) * (seo * dE_out_raw)
    Ei_raw = G_parent.E_in + _u1(g_Ei) * (sei * dE_in_raw)
    b_pre = G_parent.b + g_b * (sb * db_raw)
    b_clamped = st_clamp(b_pre, -16.0, 0.0)
    b_new = (
        torch.where(edit_mask > 0.5, b_clamped, G_parent.b)
        if edit_mask is not None
        else st_clamp(b_pre - b_pre.max(dim=-1, keepdim=True).values, -16.0, 0.0)
    )

    U_new = st_clamp(U_raw, -4.0, 4.0)
    Eo_new = st_clamp(Eo_raw, -2.5, 2.5)
    Ei_new = st_clamp(Ei_raw, -2.5, 2.5)
    if edit_mask is not None:
        m1 = edit_mask.unsqueeze(-1) > 0.5
        U_new = torch.where(m1, U_new, G_parent.U)
        Eo_new = torch.where(m1, Eo_new, G_parent.E_out)
        Ei_new = torch.where(m1, Ei_new, G_parent.E_in)

    ov_loss = (
        F.relu(U_raw.abs() - 4.0).pow(2).mean()
        + F.relu(Eo_raw.abs() - 2.5).pow(2).mean()
        + F.relu(Ei_raw.abs() - 2.5).pow(2).mean()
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

    if dls_raw is not None:
        ls_raw = G_parent.log_std + _u1(g_ls) * (sls * dls_raw)
        ls_new = st_clamp(ls_raw, -3.0, 0.0)
        if edit_mask is not None:
            ls_new = torch.where(edit_mask.unsqueeze(-1) > 0.5, ls_new, G_parent.log_std)
    else:
        ls_new = G_parent.log_std

    return StrategyGraph(K_new, U_new, Eo_new, Ei_new, b_new, A_new, B_new, Sg_new, Su_new, ls_new, top_k=G_parent.top_k), ov_loss


@torch.no_grad()
def mutate_graph_node_subset(parent: StrategyGraph, *, sigma0: float = 0.25, max_nodes: int = 8) -> StrategyGraph:
    """Constant-energy VP-SDE node-subset mutation on a single StrategyGraph (B=1)."""
    assert parent.batch_size == 1
    M = parent.m_max
    k_mut = int(torch.randint(1, min(M, max(2, int(max_nodes))) + 1, (1,)).item())
    p_frac = float(k_mut) / float(M)
    u = min(1.0, (1.0 - math.sqrt(max(0.0, 1.0 - sigma0 * sigma0))) / max(p_frac, 1e-4))
    keep = max(0.0, 1.0 - u)
    alpha = math.sqrt(max(0.0, 2.0 * u - u * u))

    fresh = StrategyGraph.random_init(
        1, M, parent.d_z, parent.d_a,
        top_k=parent.top_k, edge_rank=parent.edge_rank,
        node_mlp_rank=parent.mlp_rank, d_s=parent.d_s,
        device=parent.device, dtype=parent.dtype,
    )
    idx = torch.randperm(M, device=parent.device)[:k_mut]
    out = parent.clone()
    for attr in ("K", "U", "E_out", "E_in", "b", "A", "B_w", "S_g", "S_u", "log_std"):
        t_o = getattr(out, attr)
        t_f = getattr(fresh, attr)
        t_o[:, idx] = keep * t_o[:, idx] + alpha * t_f[:, idx]
    return out.canonicalize()
