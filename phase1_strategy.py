"""Phase 1 Nodes 2, 3, and 4: Strategy MLP (S), Raw-Weight Graph Transformer Critic (Q), & Architect (A_phi).

- Node 2 (`build_strategy_spec`, `batched_strategy_dist`, `sample_random_strategy_params`,
  `bound_strategy_weights`):
  Plain, stateless 2-layer MLP mapping anchored belief z_t to a squashed diagonal Gaussian
  (mu, sigma) over bounded local target displacements ||Delta z_t||_2 <= r_k.

- Node 3 (`Phase1StrategyCriticEnsemble`):
  Original v1's plain scalar k-step Graph Transformer Critic ensemble Q(z_tau, Delta z_tau, S)
  operating directly on the raw 2-layer MLP weights of S. Trained with standard off-policy
  k-step discounted reward TD backups (no PopArt, no symlog two-hot, no probe encoders,
  no TD-JEPA successor heads).

- Node 4 (`StrategyArchitect`, `DIAL_PROFILES`, `compute_architect_loss`):
  From-scratch conditional hypernetwork A_phi(xi, d) -> theta_S trained via gradients through
  frozen Q and FeasibilityEnsemble d_hat_e across the 5 fixed Phase 1 dial profiles:
    1. exploit          (beta <= 0, pure conservative value maximization)
    2. safe-feasible    (penalizes predicted Skill arrival error mu_skill)
    3. strategy-explore (positive beta rewarding clipped Critic disagreement sigma_Q)
    4. skill-frontier   (positive lambda_skill rewarding Skill uncertainty sigma_skill)
    5. novel-basin      (positive lambda_div repelling Delta z(z) outputs from elite archive)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from policy_graph import PolicyGraphSpec
from skill_layer import FeasibilityEnsemble
from strategy_critic_model import StrategyCriticModel, pairwise_ranking_loss


# ---------------------------------------------------------------------------
# Node 2: Plain Stateless 2-Layer MLP Strategy (S)
# ---------------------------------------------------------------------------


def build_strategy_spec(
    d_z: int,
    hidden_dim: int = 32,
    activation: str = "tanh",
    noise_dim: int = 1,
    noise_scale: float = 0.5,
) -> PolicyGraphSpec:
    """Build exact PolicyGraphSpec for a plain stateless 2-layer MLP Strategy S.

    - When `noise_dim > 0` (v23 default: scalar `noise_dim=1, noise_scale=0.5`):
      Noise-injected stochastic Strategy S(z, eps) -> Delta z with topology
      `(d_z + noise_dim) -> hidden_dim -> hidden_dim -> d_z`, where
      `eps ~ N(0, noise_scale^2 I_{noise_dim})`.
      Scalar `eps` needs zero extra permutation-symmetry handling in GraphCritic,
      starts gentle (~0.03-0.04x noise/state at init), and still maps through the 2-layer
      nonlinear MLP to arbitrarily correlated, multi-modal latent displacements across all `d_z`.
    - When `noise_dim == 0` (legacy diagonal Gaussian):
      Topology `d_z -> hidden_dim -> hidden_dim -> 2 * d_z` (mean raw + log_std raw).
    """
    n_dim = max(0, int(noise_dim))
    if n_dim > 0:
        spec = PolicyGraphSpec(
            layer_dims=(int(d_z) + n_dim, int(hidden_dim), int(hidden_dim), int(d_z)),
            activation=str(activation),
        )
    else:
        spec = PolicyGraphSpec(
            layer_dims=(int(d_z), int(hidden_dim), int(hidden_dim), 2 * int(d_z)),
            activation=str(activation),
        )
    spec.strategy_noise_dim = n_dim
    spec.strategy_noise_scale = float(noise_scale)
    return spec


def squash_to_ball(raw_mu: torch.Tensor, r_k: float, eps: float = 1e-6) -> torch.Tensor:
    """Smoothly squash displacement vector into Euclidean ball ||Delta z||_2 <= r_k.

    Uses dimension-invariant RMS norm (`norm / sqrt(d_z)`) inside `tanh` so radial gradients
    never vanish when `r_k` is small (e.g. 0.27) or latent dimension `d_z` is large.
    """
    d_z = max(1, int(raw_mu.shape[-1]))
    norm = torch.sqrt(raw_mu.pow(2).sum(dim=-1, keepdim=True) + eps * eps)
    rms = norm / math.sqrt(float(d_z))
    scale = (float(r_k) * torch.tanh(rms)) / (norm + eps)
    return raw_mu * scale


def project_to_ball(dz: torch.Tensor, r_k: float, eps: float = 1e-6) -> torch.Tensor:
    """Hard project displacement vector onto ||Delta z||_2 <= r_k."""
    norm = torch.sqrt(dz.pow(2).sum(dim=-1, keepdim=True) + eps * eps)
    scale = torch.clamp(float(r_k) / norm, max=1.0)
    return dz * scale


def bound_strategy_weights(
    flat_params: torch.Tensor,
    spec: PolicyGraphSpec,
    *,
    max_row_norm: float = 2.0,
    max_bias: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Anti-hacking guardrail: apply differentiable hard per-row weight-norm and bias bounds.

    Inside the norm ball weights pass through linearly with zero distortion; outside, each
    neuron's incoming weight vector is smoothly projected to norm `max_row_norm`.
    """
    single = flat_params.ndim == 1
    fp = flat_params.unsqueeze(0) if single else flat_params
    B = fp.shape[0]
    parts: list[torch.Tensor] = []
    for sl in spec.param_slices:
        w = fp[:, sl.w_start : sl.w_end].view(B, sl.out_dim, sl.in_dim)
        b = fp[:, sl.b_start : sl.b_end]
        row_norm = torch.sqrt(w.pow(2).sum(dim=-1, keepdim=True) + eps * eps)
        w_scale = float(max_row_norm) / torch.clamp(row_norm, min=float(max_row_norm))
        w_b = (w * w_scale).reshape(B, -1)
        b_b = float(max_bias) * torch.tanh(b / max(float(max_bias), eps))
        parts.append(w_b)
        parts.append(b_b)
    out = torch.cat(parts, dim=-1)
    return out.squeeze(0) if single else out


def batched_strategy_dist(
    flat_params: torch.Tensor,
    spec: PolicyGraphSpec,
    z: torch.Tensor,
    *,
    r_k: float = 2.0,
    log_std_min: float = -3.0,
    log_std_max: float = -1.0,
    eps: torch.Tensor | None = None,
    shared_eps: bool = False,
    deterministic: bool = False,
    noise_scale: float | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward pass of B 2-layer MLP strategies over states z.

    Supports both:
      1. Noise-injected stochastic Strategy S(z, eps) -> Delta z (`spec.layer_dims[0] > d_z`),
         where `eps ~ N(0, noise_scale^2 * I_{noise_dim})` is concatenated to `z`. Pass
         `shared_eps=True` (or an explicit `[1, M, noise_dim]` tensor `eps`) for Common Random
         Numbers (CRN) across the B strategies.
      2. Legacy diagonal-Gaussian Strategy S(z) -> (mu, sigma) (`spec.layer_dims[0] == d_z`).

    Returns:
        `(dz, zeros)` for noise-injected S(z, eps) (already stochastic via `eps`), or
        `(mu, sigma)` for legacy diagonal-Gaussian S(z).
    """
    if flat_params.ndim == 1:
        flat_params = flat_params.unsqueeze(0)
    B = flat_params.shape[0]
    if z.ndim == 2:
        x = z.unsqueeze(0).expand(B, -1, -1)
    elif z.ndim == 3:
        x = z
    else:
        raise ValueError(f"Expected z with 2 or 3 dims, got shape {tuple(z.shape)}")

    M = x.shape[1]
    d_z = int(x.shape[-1])
    in_dim = int(spec.layer_dims[0])
    out_dim = int(spec.layer_dims[-1])
    noise_dim = in_dim - d_z

    if noise_dim > 0:
        n_scale = float(noise_scale if noise_scale is not None else getattr(spec, "strategy_noise_scale", 0.5))
        if eps is not None:
            if eps.ndim == 2:
                eps_in = eps.unsqueeze(0).expand(B, M, noise_dim)
            elif eps.shape[0] == 1 and B > 1:
                eps_in = eps.expand(B, M, noise_dim)
            else:
                eps_in = eps
        elif deterministic:
            eps_in = torch.zeros(B, M, noise_dim, device=x.device, dtype=x.dtype)
        elif shared_eps:
            e1 = torch.randn(1, M, noise_dim, device=x.device, dtype=x.dtype, generator=generator) * n_scale
            eps_in = e1.expand(B, M, noise_dim)
        else:
            eps_in = torch.randn(B, M, noise_dim, device=x.device, dtype=x.dtype, generator=generator) * n_scale
        x = torch.cat([x, eps_in], dim=-1)

    num_slices = len(spec.param_slices)
    for idx, sl in enumerate(spec.param_slices):
        w = flat_params[:, sl.w_start : sl.w_end].view(B, sl.out_dim, sl.in_dim)
        b = flat_params[:, sl.b_start : sl.b_end].unsqueeze(1)  # [B, 1, out_dim]
        x = torch.bmm(x, w.transpose(1, 2)) + b
        if idx < num_slices - 1:
            if spec.activation == "tanh":
                x = torch.tanh(x)
            elif spec.activation == "relu":
                x = F.relu(x)
            elif spec.activation == "silu":
                x = F.silu(x)
            elif spec.activation == "gelu":
                x = F.gelu(x)

    r_unit = float(r_k) / math.sqrt(float(d_z))
    if out_dim == d_z:
        dz = x * r_unit
        return dz, torch.zeros_like(dz)

    raw_mu = x[..., :d_z]
    raw_log_std = x[..., d_z:]
    mu = raw_mu * r_unit
    log_std = log_std_min + 0.5 * (torch.tanh(raw_log_std) + 1.0) * (log_std_max - log_std_min)
    sigma = r_unit * torch.exp(log_std)
    return mu, sigma


@torch.no_grad()
def sample_strategy_displacement(
    flat_params: torch.Tensor,
    spec: PolicyGraphSpec,
    z_t: torch.Tensor,
    *,
    r_k: float = 2.0,
    deterministic: bool = False,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Evaluate a single strategy S on state z_t ([d_z] or [1, d_z]) -> Delta z_t ([d_z])."""
    fp = flat_params.unsqueeze(0) if flat_params.ndim == 1 else flat_params
    z_in = z_t.view(1, 1, -1)
    d_z = int(z_in.shape[-1])
    if int(spec.layer_dims[0]) > d_z:
        dz, _ = batched_strategy_dist(
            fp, spec, z_in, r_k=r_k, deterministic=deterministic, generator=generator
        )
        return dz[0, 0]
    mu, sigma = batched_strategy_dist(fp, spec, z_in, r_k=r_k)
    if deterministic:
        dz = mu[0, 0]
    else:
        if generator is not None:
            eps = torch.randn(mu[0, 0].shape, dtype=mu.dtype, device=mu.device, generator=generator)
        else:
            eps = torch.randn_like(mu[0, 0])
        dz = mu[0, 0] + sigma[0, 0] * eps
    return dz


def sample_random_strategy_params(
    spec: PolicyGraphSpec,
    *,
    rng: np.random.Generator | None = None,
    max_row_norm: float = 2.0,
    max_bias: float = 1.0,
    gain: float = 0.8,
) -> torch.Tensor:
    """Sample a random bounded 2-layer MLP strategy parameter vector (for Stage 0 warmup)."""
    parts: list[torch.Tensor] = []
    for idx, sl in enumerate(spec.param_slices):
        scale = float(gain) / math.sqrt(float(sl.in_dim))
        if idx == len(spec.param_slices) - 1:
            scale *= 0.6
        if rng is not None:
            w_np = rng.normal(0.0, scale, size=(sl.out_dim * sl.in_dim,)).astype(np.float32)
            b_np = rng.normal(0.0, 0.1, size=(sl.out_dim,)).astype(np.float32)
            w = torch.from_numpy(w_np)
            b = torch.from_numpy(b_np)
        else:
            w = torch.randn(sl.out_dim * sl.in_dim) * scale
            b = torch.randn(sl.out_dim) * 0.1
        parts.append(w)
        parts.append(b)
    flat = torch.cat(parts, dim=0)
    return bound_strategy_weights(flat, spec, max_row_norm=max_row_norm, max_bias=max_bias)


# ---------------------------------------------------------------------------
# Node 3: Plain Scalar Raw-Weight Graph Transformer Strategy Critic Ensemble (V/Q)
# ---------------------------------------------------------------------------


class PlainScalarQHead(nn.Module):
    """Unbounded plain scalar V_m(z_tau, readout(S)) or legacy Q_m(z_tau, Delta z_tau, readout(S)) head.

    Strictly plain scalar output in R (no PopArt, no symlog two-hot, no +/-12 clamp).
    Default `use_dz=False` predicts pure Strategy Value V(theta_S, z) to eliminate spurious
    `||Delta z||` magnitude shortcuts while relying on the GT weight encoder + WM physics Jacobian.
    """

    def __init__(
        self,
        readout_dim: int,
        d_z: int,
        hidden_dim: int = 128,
        *,
        use_dz: bool = False,
        use_time: bool = False,
    ):
        super().__init__()
        self.use_dz = bool(use_dz)
        self.use_time = bool(use_time)
        self.policy_proj = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        sa_in_dim = (2 * d_z if self.use_dz else d_z) + (1 if self.use_time else 0)
        self.sa_proj = nn.Sequential(
            nn.Linear(sa_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        readout: torch.Tensor,
        z: torch.Tensor,
        dz: torch.Tensor | None = None,
        tau: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute scalar V/Q [B, M] given readout [B, D_ro], z [B, M, d_z], optional dz, optional tau [B, M]."""
        B, M, _ = z.shape
        z_pol = self.policy_proj(readout).unsqueeze(1).expand(B, M, -1)
        parts = [z]
        if self.use_dz:
            if dz is None:
                raise ValueError("PlainScalarQHead(use_dz=True) requires `dz`.")
            parts.append(dz)
        if self.use_time:
            if tau is None:
                t_feat = torch.full((B, M, 1), -1.0, device=z.device, dtype=z.dtype)
            else:
                t_in = tau if tau.ndim == 3 else tau.unsqueeze(-1)
                if t_in.shape[0] == 1 and B > 1:
                    t_in = t_in.expand(B, -1, -1)
                t_feat = 2.0 * t_in.to(device=z.device, dtype=z.dtype).clamp(0.0, 1.0) - 1.0
            parts.append(t_feat)
        z_sa = self.sa_proj(torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0])
        h = torch.cat([z_pol, z_sa, z_pol * z_sa], dim=-1)
        return self.fusion(h).squeeze(-1)


class PlainScalarGTCriticMember(nn.Module):
    """Single ensemble member: v1 raw-weight Graph Transformer encoder + plain scalar V/Q head."""

    def __init__(
        self,
        graph_spec: PolicyGraphSpec,
        d_z: int,
        *,
        d_model: int = 32,
        num_layers: int = 2,
        num_heads: int = 4,
        q_hidden_dim: int = 128,
        critic_arch: str = "hier_gt",
        use_dz: bool = False,
        use_time: bool = False,
    ):
        super().__init__()
        self.use_dz = bool(use_dz)
        self.use_time = bool(use_time)
        # Reuse original v1's empirically validated raw-weight Graph Transformer encoder
        # (permutation-invariant over hidden neurons of S, zero behavioral probe encoders).
        self.gt_encoder = StrategyCriticModel(
            graph_spec=graph_spec,
            d_model=int(d_model),
            d_edge=8,
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            ffn_mult=2,
            dropout=0.0,
            head_dropout=0.0,
            update_edges=False,
            use_signed_mp=True,
            return_transform="raw",
            num_value_heads=1,
            prior_scale=0.0,
            critic_arch=str(critic_arch),
            use_node_probes=False,
            enable_state_critic=False,
            arch_agnostic=False,
        )
        # Drop unused scalar readout heads from StrategyCriticModel to keep params lean
        self.gt_encoder.readout_heads = None
        self.gt_encoder.prior_heads = None
        self.q_head = PlainScalarQHead(
            readout_dim=self.gt_encoder.readout_dim,
            d_z=int(d_z),
            hidden_dim=int(q_hidden_dim),
            use_dz=self.use_dz,
            use_time=self.use_time,
        )

    def encode_strategy(self, flat_params: torch.Tensor) -> torch.Tensor:
        return self.gt_encoder.encode_policy(flat_params)

    def forward(
        self,
        flat_params: torch.Tensor,
        z: torch.Tensor,
        dz: torch.Tensor | None = None,
        tau: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ro = self.encode_strategy(flat_params)
        return self.q_head(ro, z, dz, tau=tau)


class Phase1StrategyCriticEnsemble(nn.Module):
    """Node 3: Plain Scalar k-Step Graph Transformer Strategy Value Critic Ensemble V(z_tau, S)
    (or time-aware V(z_tau, tau_t, S) when `use_time=True`; legacy Q(z_tau, Delta z_tau, S) when `use_dz=True`).

    Operates directly on the raw 2-layer MLP weights of S.
    Provides ensemble mean V_mean, epistemic disagreement sigma_Q, EMA target ensemble, and
    standard off-policy k-step reward TD + MC + RankNet backups.
    """

    def __init__(
        self,
        graph_spec: PolicyGraphSpec,
        d_z: int,
        *,
        num_members: int = 5,
        d_model: int = 32,
        num_layers: int = 2,
        num_heads: int = 4,
        q_hidden_dim: int = 128,
        critic_arch: str = "hier_gt",
        r_k: float = 2.0,
        use_dz: bool = False,
        use_time: bool = False,
    ):
        super().__init__()
        self.graph_spec = graph_spec
        self.d_z = int(d_z)
        self.num_members = max(2, int(num_members))
        self.r_k = float(r_k)
        self.use_dz = bool(use_dz)
        self.use_time = bool(use_time)

        self.members = nn.ModuleList(
            [
                PlainScalarGTCriticMember(
                    graph_spec=graph_spec,
                    d_z=self.d_z,
                    d_model=d_model,
                    num_layers=num_layers,
                    num_heads=num_heads,
                    q_hidden_dim=q_hidden_dim,
                    critic_arch=critic_arch,
                    use_dz=self.use_dz,
                    use_time=self.use_time,
                )
                for _ in range(self.num_members)
            ]
        )
        self.target_members = copy.deepcopy(self.members)
        for p in self.target_members.parameters():
            p.requires_grad_(False)
        self.target_members.eval()

        # Linear PopArt return standardization buffers (exact plain scalar output via denormalize_return;
        # no symlog compression, persisted in state_dict for bit-exact checkpoint resume).
        self.register_buffer("return_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("return_std", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("return_stats_init", torch.tensor(0, dtype=torch.int64))

    @torch.no_grad()
    def set_return_stats_from_raw(self, raw_returns: torch.Tensor) -> None:
        """Update linear return standardization with exact PopArt head rescaling.

        Rescales the final linear layer `(W, b)` of BOTH online and target heads whenever
        `(return_mean, return_std)` shifts after initial calibration, guaranteeing exact raw-value
        invariance so target network TD backups and Critic rankings are never warped by scale shifts.
        """
        if raw_returns is None or raw_returns.numel() < 2:
            return
        vals = raw_returns.detach().float()
        mean = float(vals.mean().item())
        std = max(float(vals.std(unbiased=False).item()), 1.0)
        old_mean = float(self.return_mean.item())
        old_std = float(self.return_std.item())
        initialized = int(self.return_stats_init.item()) > 0
        self.return_mean.fill_(mean)
        self.return_std.fill_(std)
        self.return_stats_init.fill_(1)
        if initialized:
            scale = old_std / std
            shift = (old_mean - mean) / std
            for net in (*self.members, *self.target_members):
                out_lin = net.q_head.fusion[-1]
                out_lin.weight.mul_(scale)
                out_lin.bias.mul_(scale).add_(shift)

    def normalize_return(self, raw_returns: torch.Tensor) -> torch.Tensor:
        return (raw_returns - self.return_mean) / self.return_std

    def denormalize_return(self, norm_returns: torch.Tensor) -> torch.Tensor:
        return norm_returns * self.return_std + self.return_mean

    @torch.no_grad()
    def hard_update_target(self) -> None:
        self.target_members.load_state_dict(self.members.state_dict())
        for p in self.target_members.parameters():
            p.requires_grad_(False)
        self.target_members.eval()

    @torch.no_grad()
    def soft_update_target(self, tau: float = 0.01) -> None:
        for online, target in zip(self.members, self.target_members):
            for po, pt in zip(online.parameters(), target.parameters()):
                pt.data.mul_(1.0 - tau).add_(po.data, alpha=tau)

    def _norm_dz(self, dz: torch.Tensor | None) -> torch.Tensor | None:
        if not self.use_dz or dz is None:
            return None
        return dz / max(float(self.r_k), 1e-3)

    def forward_all_norm(
        self,
        flat_params: torch.Tensor,
        z: torch.Tensor,
        dz: torch.Tensor | None = None,
        *,
        tau: torch.Tensor | None = None,
        use_target: bool = False,
    ) -> torch.Tensor:
        """Return standardized V/Q predictions `[B, M, E]` across all E ensemble members."""
        nets = self.target_members if use_target else self.members
        dz_n = self._norm_dz(dz)
        qs = [net(flat_params, z, dz_n, tau=tau) for net in nets]
        return torch.stack(qs, dim=-1)

    def forward_all(
        self,
        flat_params: torch.Tensor,
        z: torch.Tensor,
        dz: torch.Tensor | None = None,
        *,
        tau: torch.Tensor | None = None,
        use_target: bool = False,
    ) -> torch.Tensor:
        """Return plain raw scalar V/Q predictions `[B, M, E]` across all E ensemble members."""
        return self.denormalize_return(
            self.forward_all_norm(flat_params, z, dz, tau=tau, use_target=use_target)
        )

    def forward_from_readouts(
        self,
        readouts: Sequence[torch.Tensor],
        z: torch.Tensor,
        dz: torch.Tensor | None = None,
        *,
        tau: torch.Tensor | None = None,
        use_target: bool = False,
    ) -> torch.Tensor:
        """Fast raw scalar V/Q predictions `[B, M, E]` using pre-encoded GT strategy readouts."""
        nets = self.target_members if use_target else self.members
        dz_n = self._norm_dz(dz)
        qs = [net.q_head(ro, z, dz_n, tau=tau) for net, ro in zip(nets, readouts)]
        return self.denormalize_return(torch.stack(qs, dim=-1))

    def forward_mean_std(
        self,
        flat_params: torch.Tensor,
        z: torch.Tensor,
        dz: torch.Tensor | None = None,
        *,
        tau: torch.Tensor | None = None,
        use_target: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(v_mean [B, M], sigma_Q [B, M])` in plain raw return units (differentiable)."""
        q_all = self.forward_all(flat_params, z, dz, tau=tau, use_target=use_target)
        q_mean = q_all.mean(dim=-1)
        q_std = torch.sqrt(q_all.var(dim=-1, unbiased=False) + 1e-6)
        return q_mean, q_std

    def td_loss(
        self,
        flat_params: torch.Tensor,
        z_tau: torch.Tensor,
        dz_tau: torch.Tensor | None,
        r_k: torch.Tensor,
        z_next: torch.Tensor,
        done: torch.Tensor,
        steps_taken: torch.Tensor,
        *,
        rtg: torch.Tensor | None = None,
        init_z: torch.Tensor | None = None,
        init_dz: torch.Tensor | None = None,
        init_rtg: torch.Tensor | None = None,
        tau: torch.Tensor | None = None,
        tau_next: torch.Tensor | None = None,
        init_tau: torch.Tensor | None = None,
        gamma: float = 1.0,
        mc_weight: float = 0.75,
        td_weight: float = 0.25,
        init_weight: float = 0.5,
        rank_loss_weight: float = 0.5,
        rank_margin_eps: float = 0.05,
        td_lcb_beta: float = 0.0,
        bootstrap_prob: float = 0.85,
        huber_delta: float = 2.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Unified main-branch Strategy Critic loss (single GT readout encode per member):
          1. Exact unbiased MC return-to-go Huber loss on generating strategy's transitions.
          2. Initial-state Huber + pairwise RankNet across B strategies in the batch.
          3. Off-policy LCB-clipped k-step Bellman TD backup.

        When `rtg` is None (e.g., imagined Critic weight coverage), gracefully computes LCB-TD only.
        """
        device = flat_params.device
        # Encode each strategy's raw MLP weight graph ONCE per online member
        online_readouts = [net.encode_strategy(flat_params) for net in self.members]
        dz_tau_n = self._norm_dz(dz_tau)
        q_pred_norm = torch.stack(
            [net.q_head(ro, z_tau, dz_tau_n, tau=tau) for net, ro in zip(self.members, online_readouts)],
            dim=-1,
        )  # [B, M, E]

        # 1. Exact empirical MC return-to-go supervision
        mc_loss = torch.tensor(0.0, device=device)
        if mc_weight > 0.0 and rtg is not None:
            t_mc_norm = self.normalize_return(rtg).unsqueeze(-1).expand_as(q_pred_norm)
            mc_loss = F.huber_loss(q_pred_norm, t_mc_norm, delta=float(huber_delta))

        # 2. Initial-state Huber + scale-invariant pairwise RankNet across B distinct strategies
        init_loss = torch.tensor(0.0, device=device)
        init_rank_val = 0.0
        has_init_inputs = (init_z is not None) and (not self.use_dz or init_dz is not None)
        if (
            init_weight > 0.0
            and has_init_inputs
            and init_rtg is not None
            and init_rtg.numel() >= 2
        ):
            init_dz_n = self._norm_dz(init_dz)
            init_dz_in = init_dz_n.unsqueeze(1) if init_dz_n is not None else None
            init_tau_in = init_tau.unsqueeze(1) if init_tau is not None else None
            q_init_norm = torch.stack(
                [
                    net.q_head(ro, init_z.unsqueeze(1), init_dz_in, tau=init_tau_in).squeeze(1)
                    for net, ro in zip(self.members, online_readouts)
                ],
                dim=-1,
            )  # [B, E]
            t_init_norm = self.normalize_return(init_rtg)  # [B]
            b_size, e_heads = q_init_norm.shape
            use_boot = (bootstrap_prob < 1.0) and (b_size >= 6) and (e_heads > 1)
            p_losses, r_losses = [], []
            for e in range(e_heads):
                pe = q_init_norm[:, e]
                if use_boot:
                    bmask = torch.rand(b_size, device=device) < float(bootstrap_prob)
                    if int(bmask.sum().item()) < 4:
                        bmask = torch.ones(b_size, dtype=torch.bool, device=device)
                    pe_m, tg_m = pe[bmask], t_init_norm[bmask]
                else:
                    pe_m, tg_m = pe, t_init_norm
                p_losses.append(F.huber_loss(pe_m, tg_m, delta=float(huber_delta)))
                if rank_loss_weight > 0.0:
                    r_losses.append(
                        pairwise_ranking_loss(pe_m, tg_m, margin_eps=float(rank_margin_eps))
                    )
            init_huber = torch.stack(p_losses).mean()
            init_rank = torch.stack(r_losses).mean() if r_losses else torch.tensor(0.0, device=device)
            init_loss = init_huber + float(rank_loss_weight) * init_rank
            init_rank_val = float(init_rank.detach().item())

        # 3. Off-policy LCB-clipped k-step Bellman TD backup
        td_loss_term = torch.tensor(0.0, device=device)
        eff_td_w = float(td_weight) if (rtg is not None) else 1.0
        with torch.no_grad():
            if self.use_dz:
                mu_next, sig_next = batched_strategy_dist(flat_params, self.graph_spec, z_next, r_k=self.r_k)
                dz_next_td = mu_next + sig_next * torch.randn_like(mu_next)
            else:
                dz_next_td = None
            q_next_raw = self.forward_all(
                flat_params, z_next, dz_next_td, tau=tau_next, use_target=True
            )  # [B, M, E]
            qn_mean = q_next_raw.mean(dim=-1)
            qn_std = (
                torch.sqrt(q_next_raw.var(dim=-1, unbiased=False) + 1e-6)
                if q_next_raw.shape[-1] > 1
                else torch.zeros_like(qn_mean)
            )
            qn_lcb = qn_mean - float(td_lcb_beta) * qn_std if float(td_lcb_beta) > 0.0 else qn_mean
            disc = torch.pow(float(gamma), steps_taken) if float(gamma) < 1.0 else torch.ones_like(steps_taken)
            y_td_raw = r_k + disc * (1.0 - done) * qn_lcb  # [B, M]
            t_td_norm = self.normalize_return(y_td_raw).unsqueeze(-1).expand_as(q_pred_norm)

        if eff_td_w > 0.0:
            td_loss_term = F.huber_loss(q_pred_norm, t_td_norm, delta=float(huber_delta))

        eff_mc_w = float(mc_weight) if (rtg is not None) else 0.0
        eff_init_w = float(init_weight) if (init_rtg is not None and init_rtg.numel() >= 2) else 0.0
        loss = eff_mc_w * mc_loss + eff_td_w * td_loss_term + eff_init_w * init_loss

        with torch.no_grad():
            q_pred_raw = self.denormalize_return(q_pred_norm)
            q_mean = q_pred_raw.mean(dim=-1)
            q_std = torch.sqrt(q_pred_raw.var(dim=-1, unbiased=False) + 1e-6)
            ref_raw = rtg if rtg is not None else y_td_raw
            td_err = (q_mean - ref_raw).abs().mean()
            stats = {
                "q_loss": float(loss.item()),
                "q_mc_loss": float(mc_loss.item()),
                "q_td_loss": float(td_loss_term.item()),
                "q_init_loss": float(init_loss.item()),
                "q_rank_loss": init_rank_val,
                "q_td_mae": float(td_err.item()),
                "q_mean": float(q_mean.mean().item()),
                "q_std": float(q_std.mean().item()),
                "q_target_mean": float(ref_raw.mean().item()),
            }
        return loss, stats


# ---------------------------------------------------------------------------
# Node 4: Conditional Hypernetwork Strategy Architect (A_phi) & 5 Dial Profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DialProfile:
    name: str
    index: int
    beta_q: float          # weight on clipped sigma_Q (negative = conservative, positive = explore)
    lambda_skill: float    # weight on U_skill
    skill_mode: str        # "none" | "safe_feasible" (-mu_skill) | "skill_frontier" (+sigma_skill)
    lambda_div: float      # weight on cross-basin originality R_div({Delta z(z)} vs ref)
    lambda_peer_div: float = 0.0  # weight on within-profile xi peer repulsion (prevents mode collapse)


DIAL_PROFILES: tuple[DialProfile, ...] = (
    DialProfile(
        name="exploit",
        index=0,
        beta_q=-0.25,
        lambda_skill=0.0,
        skill_mode="none",
        lambda_div=0.0,
        lambda_peer_div=0.0,
    ),
    DialProfile(
        name="safe-feasible",
        index=1,
        beta_q=0.0,
        lambda_skill=1.0,
        skill_mode="safe_feasible",
        lambda_div=0.0,
        lambda_peer_div=0.0,
    ),
    DialProfile(
        name="strategy-explore",
        index=2,
        beta_q=1.0,
        lambda_skill=0.0,
        skill_mode="none",
        lambda_div=0.0,
        lambda_peer_div=0.50,
    ),
    DialProfile(
        name="skill-frontier",
        index=3,
        beta_q=0.0,
        lambda_skill=1.0,
        skill_mode="skill_frontier",
        lambda_div=0.0,
        lambda_peer_div=0.35,
    ),
    DialProfile(
        name="novel-basin",
        index=4,
        beta_q=0.0,
        lambda_skill=0.0,
        skill_mode="none",
        lambda_div=1.0,
        lambda_peer_div=0.50,
    ),
)

DIAL_NAME_TO_PROFILE: dict[str, DialProfile] = {p.name: p for p in DIAL_PROFILES}
NUM_DIAL_PROFILES: int = len(DIAL_PROFILES)
DEFAULT_ACTIVE_DIALS: tuple[str, ...] = ("exploit", "safe-feasible", "strategy-explore", "novel-basin")
DIAL_VEC_DIM: int = 3  # (beta_q in [-0.25, 1.0], lam_feas in [-1, 1], lam_div in [0, 1])


def resolve_active_profiles(names: str | Sequence[str] | None) -> tuple[DialProfile, ...]:
    """Resolve comma-separated dial names or sequence into active DialProfile objects."""
    if names is None:
        return tuple(DIAL_NAME_TO_PROFILE[n] for n in DEFAULT_ACTIVE_DIALS)
    if isinstance(names, str):
        raw = [s.strip() for s in names.split(",") if s.strip()]
    else:
        raw = [str(s).strip() for s in names if str(s).strip()]
    if not raw or raw == ["all"]:
        return DIAL_PROFILES
    out = []
    for n in raw:
        if n not in DIAL_NAME_TO_PROFILE:
            raise ValueError(f"Unknown dial profile '{n}'. Valid: {list(DIAL_NAME_TO_PROFILE.keys())}")
        out.append(DIAL_NAME_TO_PROFILE[n])
    return tuple(out)


def profile_to_dial_vec(prof: DialProfile) -> tuple[float, float, float]:
    """Convert a discrete DialProfile into its continuous 3D dial vector `(beta_q, lam_feas, lam_div)`."""
    if prof.skill_mode == "safe_feasible":
        lam_feas = float(prof.lambda_skill)
    elif prof.skill_mode == "skill_frontier":
        lam_feas = -float(prof.lambda_skill)
    else:
        lam_feas = 0.0
    return (float(prof.beta_q), lam_feas, float(prof.lambda_div))


_PROFILE_DIAL_VECS: tuple[tuple[float, float, float], ...] = tuple(
    profile_to_dial_vec(p) for p in DIAL_PROFILES
)


def dial_ids_to_vec(
    dials: torch.Tensor | Sequence[int] | Sequence[Sequence[float]],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert discrete dial indices `[B]` OR continuous dial vectors `[B, 3]` into `[B, 3]` float tensor."""
    if torch.is_tensor(dials):
        if dials.ndim == 2 and dials.shape[-1] == DIAL_VEC_DIM:
            return dials.to(device=device or dials.device, dtype=dtype)
        idx = dials.long()
        dev = device or idx.device
        table = torch.tensor(_PROFILE_DIAL_VECS, device=dev, dtype=dtype)
        return table[idx.to(dev)]
    if len(dials) > 0 and isinstance(dials[0], (tuple, list)):
        return torch.as_tensor(dials, device=device, dtype=dtype)
    idx = torch.tensor(list(dials), device=device, dtype=torch.long)
    table = torch.tensor(_PROFILE_DIAL_VECS, device=idx.device, dtype=dtype)
    return table[idx]


def normalize_dial_vec(dial_vec: torch.Tensor) -> torch.Tensor:
    """Map raw continuous dial vector `(beta_q, lam_feas, lam_div)` smoothly into ~[-1, 1]^3."""
    b_norm = (dial_vec[..., 0] - 0.375) / 0.625  # [-0.25, 1.0] -> [-1, 1]
    f_norm = dial_vec[..., 1].clamp(-1.0, 1.0)   # [-1, 1]
    d_norm = 2.0 * dial_vec[..., 2].clamp(0.0, 1.0) - 1.0  # [0, 1] -> [-1, 1]
    return torch.stack([b_norm, f_norm, d_norm], dim=-1)


def sample_continuous_dials(
    batch_size: int,
    *,
    exploit_frac: float = 0.25,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample continuous dial vectors `[B, 3]` across the Pareto continuum `(beta_q, lam_feas, lam_div)`.

    - Keeps `exploit_frac` (at least 1) anchored at pure `exploit = (-0.25, 0.0, 0.0)` with zero
      diversity repulsion.
    - Samples remaining dials using exact arcsine `Beta(0.5, 0.5)` (`sin^2(pi/2 * U)`) with
      sparse axis masking so pure edges/corners AND smooth interior blends are all covered.
    """
    B = max(1, int(batch_size))
    dev = torch.device(device)
    n_exp = max(1, min(B, int(round(B * float(exploit_frac)))))
    out = torch.zeros((B, DIAL_VEC_DIM), device=dev, dtype=dtype)
    out[:n_exp, 0] = -0.25  # pure exploit anchor: beta_q=-0.25, lam_feas=0, lam_div=0

    n_rem = B - n_exp
    if n_rem > 0:
        u = torch.rand((n_rem, 3), device=dev, dtype=dtype, generator=generator)
        # Exact Beta(0.5, 0.5) (U-shaped on [0, 1]) puts rich coverage at corners AND smoothly across (0, 1)
        s = torch.sin(0.5 * math.pi * u).pow(2)
        # Sparse axis masking so single-axis edges & interior blends both occur
        keep = (torch.rand((n_rem, 3), device=dev, dtype=dtype, generator=generator) < 0.55)
        none_kept = ~keep.any(dim=-1)
        if none_kept.any():
            rand_ax = torch.randint(0, 3, (int(none_kept.sum().item()),), device=dev, generator=generator)
            keep[none_kept, rand_ax] = True
        s = s * keep.to(dtype)
        beta_raw = torch.where(keep[:, 0], -0.25 + 1.25 * s[:, 0], torch.zeros_like(s[:, 0]))
        feas_raw = s[:, 1]  # [0, 1] safe-feasible continuum
        div_raw = s[:, 2]   # [0, 1] behavioral/trajectory novelty continuum
        out[n_exp:, 0] = beta_raw
        out[n_exp:, 1] = feas_raw
        out[n_exp:, 2] = div_raw
    return out


def label_continuous_dial(vec: Sequence[float] | torch.Tensor) -> str:
    """Bucket a continuous 3D dial vector into a concise human-readable telemetry label."""
    if torch.is_tensor(vec):
        v = vec.detach().cpu().tolist()
    else:
        v = list(vec)
    b, f, d = float(v[0]), float(v[1]), float(v[2])
    if b <= 0.05 and abs(f) < 0.25 and d < 0.20:
        return "exploit"
    axes = [
        ("strategy-explore", max(0.0, b)),
        ("safe-feasible", max(0.0, f)),
        ("novel-basin", max(0.0, d)),
    ]
    axes.sort(key=lambda kv: kv[1], reverse=True)
    if axes[0][1] < 0.20:
        return "exploit"
    if axes[1][1] >= 0.40:
        return "mixed"
    return axes[0][0]


class StrategyArchitect(nn.Module):
    """Node 4: Single Conditional Hypernetwork A_phi(xi, c) -> theta_S with FiLM dial conditioning.

    Maps random latent seed xi ~ N(0, I) and continuous dial vector c = (beta_q, lam_feas, lam_div)
    (or legacy discrete dial index d in {0..4}) directly to hard-norm-bounded 2-layer MLP weights theta_S.
    FiLM modulation at both trunk layers lets a single hypernetwork cleanly separate exploit and
    exploration subspaces across the continuous dial manifold without cross-dial gradient collision.
    """

    def __init__(
        self,
        graph_spec: PolicyGraphSpec,
        *,
        seed_dim: int = 32,
        dial_embed_dim: int = 32,
        hidden_dim: int = 256,
        num_profiles: int = NUM_DIAL_PROFILES,
        max_row_norm: float = 2.0,
        max_bias: float = 1.0,
    ):
        super().__init__()
        self.graph_spec = graph_spec
        self.seed_dim = int(seed_dim)
        self.dial_embed_dim = int(dial_embed_dim)
        self.num_profiles = int(num_profiles)
        self.max_row_norm = float(max_row_norm)
        self.max_bias = float(max_bias)

        # Continuous dial encoder -> smooth representation for FiLM modulation at every trunk layer
        self.dial_mlp = nn.Sequential(
            nn.Linear(DIAL_VEC_DIM, self.dial_embed_dim),
            nn.SiLU(),
            nn.Linear(self.dial_embed_dim, self.dial_embed_dim),
            nn.SiLU(),
        )
        self.fc1 = nn.Linear(self.seed_dim + self.dial_embed_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.film1 = nn.Linear(self.dial_embed_dim, 2 * hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.film2 = nn.Linear(self.dial_embed_dim, 2 * hidden_dim)

        # Initialize FiLM near identity (gamma=0 -> scale 1+0=1, beta=0) for clean early conditioning
        nn.init.normal_(self.film1.weight, std=0.02)
        nn.init.zeros_(self.film1.bias)
        nn.init.normal_(self.film2.weight, std=0.02)
        nn.init.zeros_(self.film2.bias)

        # Per-layer weight & bias synthesis heads so scaling stays clean per layer
        self.weight_heads = nn.ModuleList()
        self.bias_heads = nn.ModuleList()
        for idx, sl in enumerate(graph_spec.param_slices):
            w_head = nn.Linear(hidden_dim, sl.out_dim * sl.in_dim)
            b_head = nn.Linear(hidden_dim, sl.out_dim)
            init_scale = 0.5 / math.sqrt(float(sl.in_dim))
            if idx == len(graph_spec.param_slices) - 1:
                init_scale *= 0.25
            nn.init.normal_(w_head.weight, std=init_scale / math.sqrt(float(hidden_dim)))
            nn.init.normal_(w_head.bias, std=init_scale * 0.25)
            nn.init.normal_(b_head.weight, std=0.02)
            nn.init.zeros_(b_head.bias)
            self.weight_heads.append(w_head)
            self.bias_heads.append(b_head)

    def forward(self, xi: torch.Tensor, dials: torch.Tensor) -> torch.Tensor:
        """Emit hard-norm-bounded flat strategy parameter vectors theta_S `[B, P]`.

        `dials` can be either discrete dial indices `[B]` (legacy) or continuous `[B, 3]` vectors.
        """
        c_vec = dial_ids_to_vec(dials, device=xi.device, dtype=xi.dtype)  # [B, 3]
        d_feat = self.dial_mlp(normalize_dial_vec(c_vec))  # [B, dial_embed_dim]

        h = self.ln1(self.fc1(torch.cat([xi, d_feat], dim=-1)))
        g1, b1 = self.film1(d_feat).chunk(2, dim=-1)
        h = F.silu(h * (1.0 + g1) + b1)

        h = self.ln2(self.fc2(h))
        g2, b2 = self.film2(d_feat).chunk(2, dim=-1)
        h = F.silu(h * (1.0 + g2) + b2)

        parts: list[torch.Tensor] = []
        for w_head, b_head in zip(self.weight_heads, self.bias_heads):
            parts.append(w_head(h))
            parts.append(b_head(h))
        raw_params = torch.cat(parts, dim=-1)
        return bound_strategy_weights(
            raw_params,
            self.graph_spec,
            max_row_norm=self.max_row_norm,
            max_bias=self.max_bias,
        )

    @torch.no_grad()
    def sample_strategies(
        self,
        dials: torch.Tensor | Sequence[int] | Sequence[Sequence[float]],
        *,
        device: torch.device | str = "cpu",
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        dev = torch.device(device)
        c_vec = dial_ids_to_vec(dials, device=dev, dtype=torch.float32)
        B = c_vec.shape[0]
        if rng is not None:
            xi = torch.randn((B, self.seed_dim), generator=rng, device=dev, dtype=torch.float32)
        else:
            xi = torch.randn((B, self.seed_dim), device=dev, dtype=torch.float32)
        return self.forward(xi, c_vec)


def _unit_delta_z(dz: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize latent displacement vectors to unit directions."""
    return dz / torch.sqrt(dz.pow(2).sum(dim=-1, keepdim=True) + eps)


def compute_wm_zero_action_drift(
    z_states: torch.Tensor,
    wm,
    anchor_e: torch.Tensor,
    anchor_h: torch.Tensor,
    *,
    macro_k: int = 1,
) -> torch.Tensor:
    """Compute passive zero-action world-model drift `dz_drift = f_WM(z_t, 0) - z_t` -> `[M, d_z]`.

    - Continuous envs: exact zero-torque/zero-thrust `a = 0` forward rollout (`k` steps).
    - Discrete envs: mean over all `|A|` in-distribution one-hot actions (cancels symmetric
      control forces and isolates passive gravity/momentum drift without feeding OOD all-zero actions).
    Strictly detached (no gradients into WM).
    """
    M, d_z = z_states.shape
    device, dtype = z_states.device, z_states.dtype
    k_step = max(1, int(macro_k))
    with torch.no_grad():
        if wm.action_type == "discrete":
            K = int(wm.d_act)
            eye_a = torch.eye(K, device=device, dtype=dtype)
            a_cand = eye_a.unsqueeze(0).expand(M, K, K).reshape(M * K, K)
            e_cur = anchor_e.unsqueeze(1).expand(M, K, -1).reshape(M * K, -1)
            h_cur = anchor_h.unsqueeze(1).expand(M, K, -1).reshape(M * K, -1)
            z_cur = z_states.unsqueeze(1).expand(M, K, -1).reshape(M * K, -1)
            for _ in range(k_step):
                e_cur, h_cur, z_cur, _ = wm.imagine_step(
                    e_cur, h_cur, z_cur, a_cand, mode_sampling="argmax"
                )
            dz_wm = z_cur.view(M, K, d_z) - z_states.unsqueeze(1)
            return dz_wm.mean(dim=1)
        a_zero = torch.zeros((M, wm.d_act), device=device, dtype=dtype)
        e_cur, h_cur, z_cur = anchor_e, anchor_h, z_states
        for _ in range(k_step):
            e_cur, h_cur, z_cur, _ = wm.imagine_step(
                e_cur, h_cur, z_cur, a_zero, mode_sampling="soft"
            )
        return z_cur - z_states


def compute_output_space_diversity(
    dz_batch: torch.Tensor,
    elite_dz: torch.Tensor | None,
    *,
    r_k: float = 2.0,
    dz_drift: torch.Tensor | None = None,
) -> torch.Tensor:
    """Repel strategies strictly in latent Delta z(z) DIRECTION space (NEVER raw weight or action space).

    When `dz_drift` (`[M, d_z]`, zero-action WM passive drift) is provided, centers each command
    on the passive drift (`mu_dz - dz_drift`) before taking unit directions so diversity pushes
    strategies apart along causal control effects rather than fighting passive gravity/momentum.

    Uses magnitude-invariant cosine directional distance `0.5 * (1 - cos(u_i, u_j))` in `[0, 1]`:
      - Eliminates magnitude cheating (inflating ||dz|| gives 0 extra diversity).
      - Preserves full diversity gradient for small realistic on-manifold deltas.

    Args:
        dz_batch: [B, M, d_z] generated strategy outputs on shared replay states
        elite_dz: [E, M, d_z] or None (current reference/elite outputs on the same M states)
        dz_drift: [M, d_z] or None passive zero-action WM drift

    Returns:
        div_score: [B] bounded directional diversity reward in [0, 1]
    """
    _ = r_k  # retained for signature compatibility; directional cosine distance is scale-free
    B = dz_batch.shape[0]
    drift_b = dz_drift.detach().unsqueeze(0) if dz_drift is not None else None
    dz_eff = dz_batch - drift_b if drift_b is not None else dz_batch
    u_batch = _unit_delta_z(dz_eff)  # [B, M, d_z]
    if elite_dz is not None and elite_dz.shape[0] > 0:
        ref_raw = elite_dz.detach()
        ref_eff = ref_raw - drift_b if drift_b is not None else ref_raw
        u_ref = _unit_delta_z(ref_eff)  # [E, M, d_z]
        cos_ref = (u_batch.unsqueeze(1) * u_ref.unsqueeze(0)).sum(dim=-1).clamp(-1.0, 1.0)  # [B, E, M]
        dir_dist_ref = (0.5 * (1.0 - cos_ref)).mean(dim=-1)  # [B, E] in [0, 1]
        elite_term = dir_dist_ref.min(dim=-1).values  # [B]
    else:
        elite_term = torch.zeros(B, device=dz_batch.device, dtype=dz_batch.dtype)

    if B >= 2:
        cos_p = (u_batch.unsqueeze(1) * u_batch.unsqueeze(0).detach()).sum(dim=-1).clamp(-1.0, 1.0)  # [B, B, M]
        dir_dist_p = (0.5 * (1.0 - cos_p)).mean(dim=-1)  # [B, B] in [0, 1]
        eye = torch.eye(B, device=dz_batch.device, dtype=torch.bool)
        dir_dist_p = dir_dist_p.masked_fill(eye, 1e9)
        peer_term = dir_dist_p.min(dim=-1).values  # [B]
    else:
        peer_term = torch.zeros(B, device=dz_batch.device, dtype=dz_batch.dtype)

    if elite_dz is not None and elite_dz.shape[0] > 0:
        return 0.7 * elite_term + 0.3 * peer_term
    return peer_term


def compute_within_profile_peer_diversity(
    dz_batch: torch.Tensor,
    dial_ids: torch.Tensor,
    *,
    r_k: float = 2.0,
    dz_drift: torch.Tensor | None = None,
) -> torch.Tensor:
    """Within-profile xi directional peer repulsion in drift-centered latent space (zero self-comparison).

    For each generated policy i with dial d_i, computes
    `min_{j != i, d_j == d_i} E_z[0.5 * (1 - cos(u_i(z), sg(u_j(z))))]` in `[0, 1]`,
    where `u_i(z) = unit(dz_i(z) - dz_drift(z))` when `dz_drift` is provided.
    """
    _ = r_k
    B = dz_batch.shape[0]
    if B < 2:
        return torch.zeros(B, device=dz_batch.device, dtype=dz_batch.dtype)
    dz_eff = dz_batch - dz_drift.detach().unsqueeze(0) if dz_drift is not None else dz_batch
    u_batch = _unit_delta_z(dz_eff)  # [B, M, d_z]
    cos_p = (u_batch.unsqueeze(1) * u_batch.unsqueeze(0).detach()).sum(dim=-1).clamp(-1.0, 1.0)  # [B, B, M]
    pair_d = (0.5 * (1.0 - cos_p)).mean(dim=-1)  # [B, B] in [0, 1]
    same_dial = dial_ids.unsqueeze(1) == dial_ids.unsqueeze(0)
    eye = torch.eye(B, device=dz_batch.device, dtype=torch.bool)
    valid_peer = same_dial & (~eye)
    has_peer = valid_peer.any(dim=-1)
    masked_d = pair_d.masked_fill(~valid_peer, 1e9)
    nearest_peer = masked_d.min(dim=-1).values
    return torch.where(has_peer, nearest_peer, torch.zeros_like(nearest_peer))


def compute_wm_manifold_realism_error(
    mu_dz: torch.Tensor,
    z_states: torch.Tensor,
    wm,
    anchor_e: torch.Tensor,
    anchor_h: torch.Tensor,
    *,
    skill=None,
    anchor_dz_real: torch.Tensor | None = None,
    r_k: float = 2.0,
    macro_k: int = 1,
    num_action_samples: int = 8,
    return_drift: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute nearest-achievable MoP-JEPA manifold distance d_real(z, mu_dz) / r_k -> `[B]`.

    Uses frozen MoP-JEPA forward dynamics (strictly stop-grad targets) to project Strategy
    commands `mu_dz` onto physically realizable `macro_k`-step latent displacements in ANY
    latent dimension `d_z` and ANY discrete or continuous action space:
      - Discrete envs: evaluates ALL `|A|` exact actions (+ real replay delta).
      - Continuous envs: evaluates `K` sampled actions + zero action + real replay delta
        + O(1) cycle-consistent `f_WM(z_t, pi_theta(z_t, z_t + mu_dz))` (scales to high-DOF).

    When `return_drift=True`, also returns detached passive zero-action WM drift `[M, d_z]`
    at zero extra forward-pass cost.
    """
    B, M, d_z = mu_dz.shape
    device, dtype = mu_dz.device, mu_dz.dtype
    k_step = max(1, int(macro_k))
    r_scale = max(float(r_k), 1e-3)

    with torch.no_grad():
        if wm.action_type == "discrete":
            K = int(wm.d_act)
            eye_a = torch.eye(K, device=device, dtype=dtype)  # [K, d_act]
            a_cand = eye_a.unsqueeze(0).expand(M, K, K).reshape(M * K, K)
            e_cur = anchor_e.unsqueeze(1).expand(M, K, -1).reshape(M * K, -1)
            h_cur = anchor_h.unsqueeze(1).expand(M, K, -1).reshape(M * K, -1)
            z_cur = z_states.unsqueeze(1).expand(M, K, -1).reshape(M * K, -1)
            for _ in range(k_step):
                e_cur, h_cur, z_cur, _ = wm.imagine_step(
                    e_cur, h_cur, z_cur, a_cand, mode_sampling="argmax"
                )
            dz_wm = z_cur.view(M, K, d_z) - z_states.unsqueeze(1)  # [M, K, d_z]
            dz_drift = dz_wm.mean(dim=1)  # [M, d_z] in-distribution passive drift across |A| actions
        else:
            K = max(1, int(num_action_samples))
            a_rand = torch.empty((M, K, wm.d_act), device=device, dtype=dtype).uniform_(-1.0, 1.0)
            a_zero = torch.zeros((M, 1, wm.d_act), device=device, dtype=dtype)
            a_all = torch.cat([a_rand, a_zero], dim=1)  # [M, K+1, d_act]
            Kc = K + 1
            a_flat = a_all.reshape(M * Kc, wm.d_act)
            e_cur = anchor_e.unsqueeze(1).expand(M, Kc, -1).reshape(M * Kc, -1)
            h_cur = anchor_h.unsqueeze(1).expand(M, Kc, -1).reshape(M * Kc, -1)
            z_cur = z_states.unsqueeze(1).expand(M, Kc, -1).reshape(M * Kc, -1)
            for _ in range(k_step):
                e_cur, h_cur, z_cur, _ = wm.imagine_step(
                    e_cur, h_cur, z_cur, a_flat, mode_sampling="soft"
                )
            dz_wm = z_cur.view(M, Kc, d_z) - z_states.unsqueeze(1)  # [M, K+1, d_z]
            dz_drift = dz_wm[:, -1, :]  # [M, d_z] exact zero-action passive drift (for diversity centering only)
            dz_wm = dz_wm[:, :-1, :]    # [M, K, d_z] active sampled actions only (exclude a=0 coasting sink!)

        if anchor_dz_real is not None:
            shared_cands = torch.cat([dz_wm, anchor_dz_real.detach().unsqueeze(1)], dim=1)  # [M, K_s, d_z]
        else:
            shared_cands = dz_wm

        dz_cycle: torch.Tensor | None = None
        if skill is not None and wm.action_type == "continuous":
            e_c = anchor_e.unsqueeze(0).expand(B, M, -1).reshape(B * M, -1)
            h_c = anchor_h.unsqueeze(0).expand(B, M, -1).reshape(B * M, -1)
            z_c = z_states.unsqueeze(0).expand(B, M, -1).reshape(B * M, -1)
            z_goal = z_c + mu_dz.detach().reshape(B * M, d_z)
            for _ in range(k_step):
                a_sk = skill.act(z_c, z_goal, deterministic=True)
                e_c, h_c, z_c, _ = wm.imagine_step(e_c, h_c, z_c, a_sk, mode_sampling="soft")
            dz_cycle = (z_c - z_states.unsqueeze(0).expand(B, M, -1).reshape(B * M, -1)).view(B, M, d_z)

    # Differentiable L2 distance from mu_dz [B, M, d_z] to nearest detached realizable delta
    diff_s = mu_dz.unsqueeze(2) - shared_cands.unsqueeze(0)  # [B, M, K_s, d_z]
    d_min = torch.sqrt(diff_s.pow(2).sum(dim=-1) + 1e-6).min(dim=-1).values  # [B, M]
    if dz_cycle is not None:
        d_cyc = torch.sqrt((mu_dz - dz_cycle).pow(2).sum(dim=-1) + 1e-6)  # [B, M]
        d_min = torch.minimum(d_min, d_cyc)
    err = d_min.mean(dim=-1) / r_scale  # [B]
    if return_drift:
        return err, dz_drift.detach()
    return err


def compute_architect_loss(
    architect: StrategyArchitect,
    critic: Phase1StrategyCriticEnsemble,
    feasibility: FeasibilityEnsemble,
    z_states: torch.Tensor,
    *,
    elite_params: torch.Tensor | None = None,
    batch_per_profile: int = 2,
    r_k: float = 2.0,
    sigma_q_clip: float = 50.0,
    skill_weight_scale: float = 0.5,
    div_weight_scale: float = 1.5,
    profiles: Sequence[DialProfile] = DIAL_PROFILES,
    wm=None,
    skill=None,
    anchor_e: torch.Tensor | None = None,
    anchor_h: torch.Tensor | None = None,
    anchor_dz_real: torch.Tensor | None = None,
    realism_weight_scale: float = 0.0,
    realism_action_samples: int = 8,
    macro_k: int = 1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute negative Architect objective -J(phi) through frozen Q and Feasibility Ensemble.

    J(phi) = E[ Q_mean(z, S(z), S)
                + beta_d * clip(sigma_Q)
                + lambda_skill_d * q_scale * U_skill(z, z + S(z))
                + lambda_div_d * div_mult * R_div({S(z) - dz_drift} vs ref)
                + lambda_peer_div_d * div_mult * R_peer({S(z) - dz_drift} within dial)
                - realism_weight_scale * real_mult * d_real(z, S(z)) / r_k ]
    """
    device = z_states.device
    dial_list: list[int] = []
    profile_objs: list[DialProfile] = []
    for prof in profiles:
        for _ in range(int(batch_per_profile)):
            dial_list.append(prof.index)
            profile_objs.append(prof)

    B = len(dial_list)
    M = z_states.shape[0]
    xi = torch.randn(B, architect.seed_dim, device=device, dtype=z_states.dtype)
    dial_ids = torch.tensor(dial_list, device=device, dtype=torch.long)

    # Synthesize B bounded 2-layer MLP strategies directly from A_phi(xi, d)
    theta_s = architect(xi, dial_ids)  # [B, P]
    z_exp = z_states.unsqueeze(0).expand(B, M, -1)  # [B, M, d_z]
    noise_dim_a = max(0, int(architect.graph_spec.layer_dims[0]) - int(z_states.shape[-1]))
    mu_dz, _ = batched_strategy_dist(
        theta_s, architect.graph_spec, z_exp, r_k=r_k, shared_eps=True
    )  # [B, M, d_z]
    # Measure behavioral diversity on the deterministic core strategy S(z, 0) so policies cannot
    # earn diversity reward by mapping orthogonal W_eps weights onto random noise eps.
    if noise_dim_a > 0:
        dz_div, _ = batched_strategy_dist(
            theta_s, architect.graph_spec, z_exp, r_k=r_k, deterministic=True
        )
    else:
        dz_div = mu_dz
    z_cmd = z_exp + mu_dz

    # Freeze critic and feasibility parameters during Architect backward pass (saves CPU & ensures no leakage)
    critic_req = [p.requires_grad for p in critic.parameters()]
    feas_req = [p.requires_grad for p in feasibility.parameters()]
    for p in critic.parameters():
        p.requires_grad_(False)
    for p in feasibility.parameters():
        p.requires_grad_(False)

    try:
        q_mean, sigma_q = critic.forward_mean_std(theta_s, z_exp, mu_dz, use_target=False)  # [B, M]
        mu_skill, sigma_skill = feasibility.predict_mean_std(z_exp, z_cmd)  # [B, M]
    finally:
        for p, r in zip(critic.parameters(), critic_req):
            p.requires_grad_(r)
        for p, r in zip(feasibility.parameters(), feas_req):
            p.requires_grad_(r)

    q_mean_b = q_mean.mean(dim=-1)  # [B]
    sigma_q_b = torch.clamp(sigma_q.mean(dim=-1), 0.0, float(sigma_q_clip))  # [B]
    mu_skill_b = mu_skill.mean(dim=-1)  # [B]
    sigma_skill_b = sigma_skill.mean(dim=-1)  # [B]

    with torch.no_grad():
        if elite_params is not None and elite_params.shape[0] > 0:
            e_z = z_states.unsqueeze(0).expand(elite_params.shape[0], M, -1)
            ref_dz, _ = batched_strategy_dist(
                elite_params.to(device), architect.graph_spec, e_z, r_k=r_k, deterministic=True
            )
        else:
            ref_idx = [i for i, p in enumerate(profile_objs) if p.name in ("exploit", "safe-feasible")]
            ref_dz = dz_div[ref_idx].detach() if ref_idx else None
        # Detached scale factor adapts auxiliary dials cleanly across all env return magnitudes
        q_scale = torch.maximum(
            q_mean_b.std(unbiased=False),
            0.1 * q_mean_b.abs().mean(),
        ).clamp(min=1.0)

    r_scale = max(float(r_k), 1e-3)
    real_mult_val = float(q_scale.item())
    div_mult_val = float(q_scale.item())
    has_wm_anchors = wm is not None and anchor_e is not None and anchor_h is not None
    use_realism = float(realism_weight_scale) > 0.0 and has_wm_anchors
    dz_drift: torch.Tensor | None = None
    if use_realism:
        realism_err_b, dz_drift = compute_wm_manifold_realism_error(
            mu_dz,
            z_states,
            wm,
            anchor_e,
            anchor_h,
            skill=skill,
            anchor_dz_real=anchor_dz_real,
            r_k=r_k,
            macro_k=macro_k,
            num_action_samples=realism_action_samples,
            return_drift=True,
        )  # [B], [M, d_z]
    else:
        realism_err_b = torch.zeros(B, device=device, dtype=z_states.dtype)
        if has_wm_anchors:
            dz_drift = compute_wm_zero_action_drift(
                z_states, wm, anchor_e, anchor_h, macro_k=macro_k
            )

    div_b = compute_output_space_diversity(dz_div, ref_dz, r_k=r_k, dz_drift=dz_drift)  # [B]
    peer_div_b = compute_within_profile_peer_diversity(dz_div, dial_ids, r_k=r_k, dz_drift=dz_drift)  # [B]

    beta_vec = torch.tensor([p.beta_q for p in profile_objs], device=device, dtype=z_states.dtype)
    l_skill_vec = torch.tensor([p.lambda_skill for p in profile_objs], device=device, dtype=z_states.dtype)
    l_div_vec = torch.tensor([p.lambda_div for p in profile_objs], device=device, dtype=z_states.dtype)
    l_peer_div_vec = torch.tensor([p.lambda_peer_div for p in profile_objs], device=device, dtype=z_states.dtype)
    div_raw_b = l_div_vec * div_b + l_peer_div_vec * peer_div_b

    # Exact mu_dz-level gradient-norm balancing for both realism and directional diversity
    g_q_dz = torch.autograd.grad(-q_mean_b.mean(), mu_dz, retain_graph=True, allow_unused=True)[0]
    if g_q_dz is not None:
        gq_n = float(g_q_dz.detach().norm().item())
        if use_realism:
            g_r_dz = torch.autograd.grad(realism_err_b.mean(), mu_dz, retain_graph=True, allow_unused=True)[0]
            if g_r_dz is not None:
                gr_floor = 0.25 / (math.sqrt(float(B * M)) * r_scale)
                gr_n = max(float(g_r_dz.detach().norm().item()), gr_floor)
                real_mult_val = max(float(q_scale.item()), min(gq_n / gr_n, 50.0 * float(q_scale.item())))
        if float(div_weight_scale) > 0.0 and float((l_div_vec + l_peer_div_vec).sum().item()) > 0.0:
            g_d_dz = torch.autograd.grad(-div_raw_b.mean(), dz_div, retain_graph=True, allow_unused=True)[0]
            if g_d_dz is not None:
                gd_floor = 0.05 / (math.sqrt(float(B * M)) * r_scale)
                gd_n = max(float(g_d_dz.detach().norm().item()), gd_floor)
                div_mult_val = max(float(q_scale.item()), min(gq_n / gd_n, 50.0 * float(q_scale.item())))

    u_skill_parts = []
    for i, prof in enumerate(profile_objs):
        if prof.skill_mode == "safe_feasible":
            u_skill_parts.append(-mu_skill_b[i] / r_scale)
        elif prof.skill_mode == "skill_frontier":
            u_skill_parts.append(sigma_skill_b[i] / r_scale)
        else:
            u_skill_parts.append(torch.zeros((), device=device, dtype=z_states.dtype))
    u_skill_b = torch.stack(u_skill_parts, dim=0)

    j_per_sample = (
        q_mean_b
        + beta_vec * sigma_q_b
        + l_skill_vec * float(skill_weight_scale) * q_scale * u_skill_b
        + float(div_weight_scale) * float(div_mult_val) * div_raw_b
        - float(realism_weight_scale) * float(real_mult_val) * realism_err_b
    )
    loss = -j_per_sample.mean()

    with torch.no_grad():
        stats = {
            "arch_loss": float(loss.item()),
            "arch_J": float(j_per_sample.mean().item()),
            "arch_q_mean": float(q_mean_b.mean().item()),
            "arch_q_scale": float(q_scale.item()),
            "arch_sigma_q": float(sigma_q_b.mean().item()),
            "arch_mu_skill": float(mu_skill_b.mean().item()),
            "arch_sigma_skill": float(sigma_skill_b.mean().item()),
            "arch_div": float(div_b.mean().item()),
            "arch_peer_div": float(peer_div_b.mean().item()),
            "arch_realism_err": float(realism_err_b.mean().item()),
            "arch_real_mult": float(real_mult_val),
            "arch_div_mult": float(div_mult_val),
        }
    return loss, stats
