"""Self-contained direct-action StrategyGraph(K, U, E, b) (rank = 0).

Each policy is a stationary, permutation-equivariant M-slot soft finite state machine that
emits bounded continuous actions directly: a_t = sum_j p_t[j] * tanh(U_j) in [-1, 1]^{d_a}.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class StrategyGraph:
    """Batched M-slot direct-action Strategy Graph: (K, U, E, b, W).

    Each node j is a local linear-feedback mode:
        a_j(z_t) = tanh(U_j + (W_j @ z_t) / sqrt(d_z)) in [-1, 1]^{d_a}
    When W == 0, reduces identically to piecewise-constant action atoms tanh(U_j).

    Shapes:
        K: [B, M, d_z]       unit-norm trigger keys
        U: [B, M, d_a]       action bias atoms in [-4.0, 4.0]
        E: [B, M, M]         transition logits in [-2.5, 2.5]
        b: [B, M]            trigger biases in [-8.0, 8.0]
        W: [B, M, d_a, d_z]  local linear feedback gains in [-3.0, 3.0]
    """

    K: torch.Tensor
    U: torch.Tensor
    E: torch.Tensor
    b: torch.Tensor
    W: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.W is None:
            self.W = torch.zeros(
                self.K.shape[0], self.K.shape[1], self.U.shape[2], self.K.shape[2],
                device=self.K.device, dtype=self.K.dtype,
            )

    @property
    def batch_size(self) -> int:
        return int(self.K.shape[0])

    @property
    def m_max(self) -> int:
        return int(self.K.shape[1])

    @property
    def d_z(self) -> int:
        return int(self.K.shape[2])

    @property
    def d_a(self) -> int:
        return int(self.U.shape[2])

    @property
    def device(self) -> torch.device:
        return self.K.device

    @property
    def dtype(self) -> torch.dtype:
        return self.K.dtype

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.W is not None
        return self.K, self.U, self.E, self.b, self.W

    def to(self, device: torch.device | str) -> "StrategyGraph":
        assert self.W is not None
        return StrategyGraph(
            K=self.K.to(device),
            U=self.U.to(device),
            E=self.E.to(device),
            b=self.b.to(device),
            W=self.W.to(device),
        )

    def detach(self) -> "StrategyGraph":
        assert self.W is not None
        return StrategyGraph(
            K=self.K.detach(),
            U=self.U.detach(),
            E=self.E.detach(),
            b=self.b.detach(),
            W=self.W.detach(),
        )

    def clone(self) -> "StrategyGraph":
        assert self.W is not None
        return StrategyGraph(
            K=self.K.clone(),
            U=self.U.clone(),
            E=self.E.clone(),
            b=self.b.clone(),
            W=self.W.clone(),
        )

    def canonicalize(self) -> "StrategyGraph":
        """Enforce unit-norm keys and bounded (U, E, b, W) after every edit or gradient step."""
        assert self.W is not None
        K = self.K / self.K.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        U = self.U.clamp(-4.0, 4.0)
        E = self.E.clamp(-2.5, 2.5)
        b = self.b.clamp(-8.0, 8.0)
        W = self.W.clamp(-3.0, 3.0)
        return StrategyGraph(K=K, U=U, E=E, b=b, W=W)

    def slice_single(self, idx: int) -> "StrategyGraph":
        assert self.W is not None
        return StrategyGraph(
            K=self.K[idx : idx + 1],
            U=self.U[idx : idx + 1],
            E=self.E[idx : idx + 1],
            b=self.b[idx : idx + 1],
            W=self.W[idx : idx + 1],
        )

    def expand_batch(self, batch_size: int) -> "StrategyGraph":
        assert self.batch_size == 1, "expand_batch expects a single graph (batch_size == 1)"
        assert self.W is not None
        return StrategyGraph(
            K=self.K.expand(batch_size, -1, -1),
            U=self.U.expand(batch_size, -1, -1),
            E=self.E.expand(batch_size, -1, -1),
            b=self.b.expand(batch_size, -1),
            W=self.W.expand(batch_size, -1, -1, -1),
        )

    def repeat_interleave(self, repeats: int) -> "StrategyGraph":
        assert self.W is not None
        return StrategyGraph(
            K=self.K.repeat_interleave(repeats, dim=0),
            U=self.U.repeat_interleave(repeats, dim=0),
            E=self.E.repeat_interleave(repeats, dim=0),
            b=self.b.repeat_interleave(repeats, dim=0),
            W=self.W.repeat_interleave(repeats, dim=0),
        )

    def permute_slots(self, perm: torch.Tensor) -> "StrategyGraph":
        """Apply a node permutation `perm [M]` to verify permutation equivariance."""
        assert self.W is not None
        return StrategyGraph(
            K=self.K[:, perm, :],
            U=self.U[:, perm, :],
            E=self.E[:, perm, :][:, :, perm],
            b=self.b[:, perm],
            W=self.W[:, perm, :, :],
        )

    @staticmethod
    def cat(graphs: list["StrategyGraph"]) -> "StrategyGraph":
        return StrategyGraph(
            K=torch.cat([g.K for g in graphs], dim=0),
            U=torch.cat([g.U for g in graphs], dim=0),
            E=torch.cat([g.E for g in graphs], dim=0),
            b=torch.cat([g.b for g in graphs], dim=0),
            W=torch.cat([g.W for g in graphs], dim=0),
        )

    @staticmethod
    def random_init(
        batch_size: int,
        m_max: int,
        d_z: int,
        d_a: int,
        *,
        n_active: int | None = None,
        use_linear_feedback: bool = True,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "StrategyGraph":
        """Initialize with `n_active` active slots (b=0, U~N(0,0.9), W~N(0,0.15)) and inactive slots suppressed."""
        B, M = int(batch_size), int(m_max)
        n_act = M if n_active is None else max(1, min(M, int(n_active)))
        K = torch.randn(B, M, d_z, device=device, dtype=dtype)
        U = torch.zeros(B, M, d_a, device=device, dtype=dtype)
        U[:, :n_act] = torch.randn(B, n_act, d_a, device=device, dtype=dtype) * 0.9
        E = torch.zeros(B, M, M, device=device, dtype=dtype)
        E[:, :n_act, :n_act] = torch.randn(B, n_act, n_act, device=device, dtype=dtype) * 0.15
        b = torch.full((B, M), -8.0, device=device, dtype=dtype)
        b[:, :n_act] = 0.0
        W = torch.zeros(B, M, d_a, d_z, device=device, dtype=dtype)
        if use_linear_feedback:
            W[:, :n_act] = torch.randn(B, n_act, d_a, d_z, device=device, dtype=dtype) * 0.15
        return StrategyGraph(K=K, U=U, E=E, b=b, W=W).canonicalize()

    def route_step(
        self,
        z_t: torch.Tensor,
        p_prev: torch.Tensor,
        tau_r: float = 0.2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single soft-FSM routing step with per-node local linear feedback.

        Args:
            z_t:    [B, d_z]
            p_prev: [B, M] (zeros on episode start)
            tau_r:  routing softmax temperature (default 0.2)
        Returns:
            a_t: [B, d_a] bounded action in [-1, 1]^{d_a}
            p_t: [B, M]   node occupancy simplex
        """
        assert self.W is not None
        z_norm = z_t / z_t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        k_norm = self.K / self.K.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        cos_sim = torch.einsum("bd,bjd->bj", z_norm, k_norm) / tau_r
        edge_bias = torch.einsum("bi,bij->bj", p_prev, self.E.clamp(-2.5, 2.5))
        logits = cos_sim + edge_bias + self.b.clamp(-8.0, 8.0)
        p_t = F.softmax(logits, dim=-1)
        fb = torch.einsum("bjad,bd->bja", self.W.clamp(-3.0, 3.0), z_t) / math.sqrt(self.d_z)
        a_atoms = torch.tanh(self.U.clamp(-4.0, 4.0) + fb)
        a_t = torch.einsum("bj,bja->ba", p_t, a_atoms)
        return a_t, p_t

    def route_sequence(
        self,
        z_seq: torch.Tensor,
        is_first: torch.Tensor | None = None,
        p_init: torch.Tensor | None = None,
        tau_r: float = 0.2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll soft-FSM routing across a sequence z_seq [B, T, d_z], resetting p_prev=0 where is_first == 1."""
        B, T, _ = z_seq.shape
        p_prev = (
            torch.zeros(B, self.m_max, device=z_seq.device, dtype=z_seq.dtype)
            if p_init is None
            else p_init
        )
        a_list: list[torch.Tensor] = []
        p_list: list[torch.Tensor] = []
        for t in range(T):
            if is_first is not None:
                keep = (1.0 - is_first[:, t : t + 1].to(z_seq.dtype))
                p_prev = p_prev * keep
            a_t, p_t = self.route_step(z_seq[:, t], p_prev, tau_r=tau_r)
            a_list.append(a_t)
            p_list.append(p_t)
            p_prev = p_t
        return torch.stack(a_list, dim=1), torch.stack(p_list, dim=1)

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

    def state_dict(self) -> dict[str, torch.Tensor]:
        assert self.W is not None
        return {
            "K": self.K.detach().cpu(),
            "U": self.U.detach().cpu(),
            "E": self.E.detach().cpu(),
            "b": self.b.detach().cpu(),
            "W": self.W.detach().cpu(),
        }

    @staticmethod
    def from_state_dict(d: dict[str, torch.Tensor], device: torch.device | str = "cpu") -> "StrategyGraph":
        return StrategyGraph(
            K=d["K"].to(device),
            U=d["U"].to(device),
            E=d["E"].to(device),
            b=d["b"].to(device),
            W=d["W"].to(device) if "W" in d and d["W"] is not None else None,
        )


def st_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Straight-through clamp: exact forward bounds [lo, hi] with unit gradient everywhere."""
    return x + (x.clamp(lo, hi) - x).detach()


def apply_graph_delta_diff(
    G_parent: StrategyGraph,
    dK_raw: torch.Tensor,
    dU_raw: torch.Tensor,
    dE_raw: torch.Tensor,
    db_raw: torch.Tensor,
    gate: torch.Tensor | tuple[torch.Tensor, ...],
    scales: tuple[float, ...] = (0.5, 2.0, 1.5, 4.0),
    dW_raw: torch.Tensor | None = None,
    w_scale: float = 1.5,
):
    """Differentiable tangent-space + straight-through bounded residual update on StrategyGraph.

    Preserves exact forward bounds with stored graphs (||K||=1, U in [-4,4], E in [-2.5,2.5],
    b in [-8,0] with b.max()==0, W in [-3,3]) and finite gradients everywhere.
    Returns `(K, U, E, b, ov_loss)` when `dW_raw is None`, or `(K, U, E, b, W, ov_loss)` when `dW_raw` is provided.
    """
    sk, su, se, sb = scales[:4]
    dK, dU, dE, db = sk * dK_raw, su * dU_raw, se * dE_raw, sb * db_raw

    if isinstance(gate, tuple):
        g_K, g_U, g_E, g_b = gate[:4]
        g_W = gate[4] if len(gate) >= 5 else g_U
    else:
        g_K = g_U = g_E = g_b = g_W = gate

    g_K_u = g_K.unsqueeze(-1) if g_K.ndim == 2 else g_K
    g_U_u = g_U.unsqueeze(-1) if g_U.ndim == 2 else g_U
    g_E_mat = (0.5 * (g_E.unsqueeze(-1) + g_E.unsqueeze(-2))) if g_E.ndim == 2 else g_E

    # Tangent-plane update on K: ||K_p + gate * dK_tan||^2 = 1 + ||gate * dK_tan||^2 >= 1
    dot = (dK * G_parent.K).sum(dim=-1, keepdim=True)
    dK_tan = dK - dot * G_parent.K
    K_new = F.normalize(G_parent.K + g_K_u * dK_tan, dim=-1, eps=1e-6)

    # Pre-clamp raw tensors (used for soft overshoot penalty)
    U_raw = G_parent.U + g_U_u * dU
    E_raw = G_parent.E + g_E_mat * dE
    b_pre = G_parent.b + g_b * db
    b_shifted = b_pre - b_pre.max(dim=-1, keepdim=True).values

    # Exact forward bounds with straight-through gradients
    U_new = st_clamp(U_raw, -4.0, 4.0)
    E_new = st_clamp(E_raw, -2.5, 2.5)
    b_new = st_clamp(b_shifted, -8.0, 0.0)

    ov_loss = (
        F.relu(U_raw.abs() - 4.0).pow(2).mean()
        + F.relu(E_raw.abs() - 2.5).pow(2).mean()
        + F.relu(-8.0 - b_shifted).pow(2).mean()
    )
    if dW_raw is None:
        return K_new, U_new, E_new, b_new, ov_loss

    assert G_parent.W is not None
    g_W_u = g_W.unsqueeze(-1).unsqueeze(-1) if g_W.ndim == 2 else g_W
    W_raw = G_parent.W + g_W_u * (w_scale * dW_raw)
    W_new = st_clamp(W_raw, -3.0, 3.0)
    ov_loss = ov_loss + F.relu(W_raw.abs() - 3.0).pow(2).mean()
    return K_new, U_new, E_new, b_new, W_new, ov_loss

