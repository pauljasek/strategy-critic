"""Strategy Graph (K, U, E, b) — compact, unordered, editable latent state machine."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class StrategyGraph:
    """Unordered sparse state machine in shared (z, u) coordinates.

    Shapes:
        K: [B, M, d_z] unit-norm trigger keys
        U: [B, M, d_u] motor intents in [-6, 6] (soft-clamped via 4*tanh(U/4) on execution)
        E: [B, M, M]   directed transition logits in [-2.5, 2.5]
        b: [B, M]      max-shifted trigger biases in [-8.0, 0.0]
    """

    K: torch.Tensor
    U: torch.Tensor
    E: torch.Tensor
    b: torch.Tensor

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
    def d_u(self) -> int:
        return int(self.U.shape[2])

    @property
    def device(self) -> torch.device:
        return self.K.device

    @property
    def dtype(self) -> torch.dtype:
        return self.K.dtype

    def canonicalize(self) -> "StrategyGraph":
        """Differentiable canonical manifold projection.

        Called at the end of A_phi.forward() AND after every inner-loop Adam step so
        A1 Control and A1 Treatment live on the exact same parameter manifold.
        Max-shifting b is strictly shift-invariant in softmax and pins the dominant slot to 0.0.
        """
        b_shifted = (self.b - self.b.max(dim=-1, keepdim=True).values).clamp(-8.0, 0.0)
        return StrategyGraph(
            K=F.normalize(self.K, dim=-1, eps=1e-6),
            U=self.U.clamp(-6.0, 6.0),
            E=self.E.clamp(-2.5, 2.5),
            b=b_shifted,
        )

    @torch.no_grad()
    def canonicalize_(self) -> "StrategyGraph":
        """In-place manifold projection for direct parameter optimization (inner-loop Adam)."""
        canon = self.canonicalize()
        self.K.copy_(canon.K)
        self.U.copy_(canon.U)
        self.E.copy_(canon.E)
        self.b.copy_(canon.b)
        return self

    def clone(self) -> "StrategyGraph":
        return StrategyGraph(
            K=self.K.clone(),
            U=self.U.clone(),
            E=self.E.clone(),
            b=self.b.clone(),
        )

    def detach(self) -> "StrategyGraph":
        return StrategyGraph(
            K=self.K.detach(),
            U=self.U.detach(),
            E=self.E.detach(),
            b=self.b.detach(),
        )

    def to(self, device: torch.device | str) -> "StrategyGraph":
        return StrategyGraph(
            K=self.K.to(device),
            U=self.U.to(device),
            E=self.E.to(device),
            b=self.b.to(device),
        )

    def requires_grad_(self, mode: bool = True) -> "StrategyGraph":
        self.K.requires_grad_(mode)
        self.U.requires_grad_(mode)
        self.E.requires_grad_(mode)
        self.b.requires_grad_(mode)
        return self

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.K, self.U, self.E, self.b)

    def index_select(self, indices: torch.Tensor | list[int]) -> "StrategyGraph":
        if not isinstance(indices, torch.Tensor):
            indices = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        else:
            indices = indices.to(device=self.device, dtype=torch.long)
        return StrategyGraph(
            K=self.K.index_select(0, indices),
            U=self.U.index_select(0, indices),
            E=self.E.index_select(0, indices),
            b=self.b.index_select(0, indices),
        )

    def slice_single(self, idx: int) -> "StrategyGraph":
        return StrategyGraph(
            K=self.K[idx : idx + 1],
            U=self.U[idx : idx + 1],
            E=self.E[idx : idx + 1],
            b=self.b[idx : idx + 1],
        )

    def expand_batch(self, batch_size: int) -> "StrategyGraph":
        assert self.batch_size == 1, f"expand_batch requires B=1, got {self.batch_size}"
        return StrategyGraph(
            K=self.K.expand(batch_size, -1, -1),
            U=self.U.expand(batch_size, -1, -1),
            E=self.E.expand(batch_size, -1, -1),
            b=self.b.expand(batch_size, -1),
        )

    def repeat_interleave(self, repeats: int) -> "StrategyGraph":
        return StrategyGraph(
            K=self.K.repeat_interleave(repeats, dim=0),
            U=self.U.repeat_interleave(repeats, dim=0),
            E=self.E.repeat_interleave(repeats, dim=0),
            b=self.b.repeat_interleave(repeats, dim=0),
        )

    @staticmethod
    def cat(graphs: list["StrategyGraph"]) -> "StrategyGraph":
        return StrategyGraph(
            K=torch.cat([g.K for g in graphs], dim=0),
            U=torch.cat([g.U for g in graphs], dim=0),
            E=torch.cat([g.E for g in graphs], dim=0),
            b=torch.cat([g.b for g in graphs], dim=0),
        )

    def permute_slots(self, perm: torch.Tensor) -> "StrategyGraph":
        """Apply slot permutation `perm` ([M] or [B, M]) to verify permutation equivariance."""
        if perm.dim() == 1:
            return StrategyGraph(
                K=self.K[:, perm, :],
                U=self.U[:, perm, :],
                E=self.E[:, perm, :][:, :, perm],
                b=self.b[:, perm],
            )
        # Batched permutation [B, M]
        B, M = perm.shape
        batch_idx = torch.arange(B, device=self.device).unsqueeze(1)
        K_p = self.K[batch_idx, perm]
        U_p = self.U[batch_idx, perm]
        b_p = self.b[batch_idx, perm]
        E_row = self.E[batch_idx, perm]  # [B, M, M]
        E_p = E_row.gather(2, perm.unsqueeze(1).expand(B, M, M))
        return StrategyGraph(K=K_p, U=U_p, E=E_p, b=b_p)

    @staticmethod
    def random_init(
        batch_size: int,
        m_max: int,
        d_z: int,
        d_u: int,
        n_active: int | list[int] = 3,
        device: torch.device | str = "cpu",
    ) -> "StrategyGraph":
        """Random unit-norm K on all slots so unused slots can match uncovered states;
        unused slots start at b = -8.0, U = 0.0, and E = 0.0 outside [:n_active, :n_active].

        `n_active` may be an int or a list of length `batch_size` (e.g. varied across [2, M_max]).
        """
        K = F.normalize(torch.randn(batch_size, m_max, d_z, device=device), dim=-1)
        U = torch.zeros(batch_size, m_max, d_u, device=device)
        E = torch.zeros(batch_size, m_max, m_max, device=device)
        b = torch.full((batch_size, m_max), -8.0, device=device)

        if isinstance(n_active, int):
            k = max(1, min(int(n_active), m_max))
            U[:, :k] = torch.randn(batch_size, k, d_u, device=device) * 0.5
            E[:, :k, :k] = (
                torch.randn(batch_size, k, k, device=device) * 0.2
                + torch.eye(k, device=device).unsqueeze(0) * 1.0
            )
            b[:, :k] = 0.0
        else:
            assert len(n_active) == batch_size
            for i, na in enumerate(n_active):
                k = max(1, min(int(na), m_max))
                U[i, :k] = torch.randn(k, d_u, device=device) * 0.5
                E[i, :k, :k] = (
                    torch.randn(k, k, device=device) * 0.2
                    + torch.eye(k, device=device) * 1.0
                )
                b[i, :k] = 0.0

        return StrategyGraph(K=K, U=U, E=E, b=b).canonicalize()

    @staticmethod
    def blank_init(
        batch_size: int,
        m_max: int,
        d_z: int,
        d_u: int,
        device: torch.device | str = "cpu",
    ) -> "StrategyGraph":
        """Neutral draft for Blank Compilation: all slots live (b=0), symmetry-broken by random K."""
        return StrategyGraph(
            K=F.normalize(torch.randn(batch_size, m_max, d_z, device=device), dim=-1),
            U=torch.zeros(batch_size, m_max, d_u, device=device),
            E=torch.zeros(batch_size, m_max, m_max, device=device),
            b=torch.zeros(batch_size, m_max, device=device),
        )

    def route_step(
        self,
        z_t: torch.Tensor,
        p_prev: torch.Tensor,
        tau_r: float = 0.2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly continuous routing. Pass p_prev = zeros(B, M) at t = 0 (is_first == 1).

        Cosine width [-5, +5] overrides edge width [-2.5, +2.5]; pruned/unused slots at b = -8
        have <0.05% normal-flight leakage yet receive ~0.7% wake-up weight in uncovered states.
        """
        z_norm = F.normalize(z_t, dim=-1, eps=1e-6)
        k_norm = F.normalize(self.K, dim=-1, eps=1e-6)
        cos_sim = torch.einsum("bd,bjd->bj", z_norm, k_norm) / tau_r
        edge_bias = torch.einsum("bi,bij->bj", p_prev, self.E.clamp(-2.5, 2.5))
        p_t = F.softmax(cos_sim + edge_bias + self.b, dim=-1)
        u_t = torch.einsum("bj,bju->bu", p_t, 4.0 * torch.tanh(self.U / 4.0))
        return u_t, p_t

    def route_sequence(
        self,
        z_seq: torch.Tensor,
        is_first: torch.Tensor | None = None,
        p_init: torch.Tensor | None = None,
        tau_r: float = 0.2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unroll continuous routing over a sequence z_seq [B, T, d_z].

        Resets p_prev = 0 wherever is_first[:, t] == 1.
        Returns (u_seq [B, T, d_u], p_seq [B, T, M]).
        """
        B, T, _ = z_seq.shape
        if p_init is None:
            p_prev = torch.zeros(B, self.m_max, device=z_seq.device, dtype=z_seq.dtype)
        else:
            p_prev = p_init
        u_list, p_list = [], []
        for t in range(T):
            if is_first is not None:
                reset = (1.0 - is_first[:, t : t + 1]).to(p_prev.dtype)
                p_prev = p_prev * reset
            u_t, p_t = self.route_step(z_seq[:, t], p_prev, tau_r=tau_r)
            u_list.append(u_t)
            p_list.append(p_t)
            p_prev = p_t
        return torch.stack(u_list, dim=1), torch.stack(p_list, dim=1)

    @staticmethod
    def usage_entropy(p_bar: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Graph-wide usage entropy H(p_bar) = -sum_j p_bar_j log(p_bar_j).

        Expects p_bar of shape [..., M] (mean routing probabilities averaged across all steps/states).
        """
        p_safe = p_bar.clamp(min=eps)
        return -(p_safe * p_safe.log()).sum(dim=-1)

    @staticmethod
    def normalized_usage_entropy(p_bar: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Scale-invariant usage entropy H(p_bar) / log(M_max) in [0, 1], decoupled from slot count M_max."""
        m_max = max(2, int(p_bar.shape[-1]))
        return StrategyGraph.usage_entropy(p_bar, eps=eps) / float(torch.log(torch.tensor(float(m_max))).item())

    def active_slot_count(self, b_thresh: float = -6.0) -> torch.Tensor:
        """Number of slots with trigger bias above `b_thresh` per graph [B]."""
        return (self.b >= b_thresh).sum(dim=-1)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "K": self.K.detach().cpu(),
            "U": self.U.detach().cpu(),
            "E": self.E.detach().cpu(),
            "b": self.b.detach().cpu(),
        }

    @staticmethod
    def from_state_dict(d: dict[str, torch.Tensor], device: torch.device | str = "cpu") -> "StrategyGraph":
        return StrategyGraph(
            K=d["K"].to(device),
            U=d["U"].to(device),
            E=d["E"].to(device),
            b=d["b"].to(device),
        )
