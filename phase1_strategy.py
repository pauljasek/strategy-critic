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
from strategy_critic_model import StrategyCriticModel


# ---------------------------------------------------------------------------
# Node 2: Plain Stateless 2-Layer MLP Strategy (S)
# ---------------------------------------------------------------------------


def build_strategy_spec(
    d_z: int,
    hidden_dim: int = 32,
    activation: str = "tanh",
) -> PolicyGraphSpec:
    """Build exact PolicyGraphSpec for a plain stateless 2-layer MLP Strategy S.

    Topology: d_z -> hidden_dim -> hidden_dim -> 2 * d_z (mean raw + log_std raw).
    """
    return PolicyGraphSpec(
        layer_dims=(int(d_z), int(hidden_dim), int(hidden_dim), 2 * int(d_z)),
        activation=str(activation),
    )


def squash_to_ball(raw_mu: torch.Tensor, r_k: float, eps: float = 1e-6) -> torch.Tensor:
    """Smoothly squash displacement vector into Euclidean ball ||Delta z||_2 <= r_k."""
    norm = torch.sqrt(raw_mu.pow(2).sum(dim=-1, keepdim=True) + eps * eps)
    scale = (float(r_k) * torch.tanh(norm / max(float(r_k), eps))) / (norm + eps)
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
    log_std_max: float = -0.3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward pass of B 2-layer MLP strategies over states z.

    Args:
        flat_params: [B, P] raw strategy MLP parameters
        spec:        PolicyGraphSpec with layer_dims = (d_z, H, H, 2*d_z)
        z:           [B, M, d_z] or [M, d_z] anchored belief states
        r_k:         maximum local target displacement norm ||Delta z||_2 <= r_k

    Returns:
        mu:    [B, M, d_z] bounded mean displacement ||mu||_2 <= r_k
        sigma: [B, M, d_z] positive diagonal Gaussian std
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

    d_z = spec.layer_dims[0]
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

    raw_mu = x[..., :d_z]
    raw_log_std = x[..., d_z:]
    mu = squash_to_ball(raw_mu, r_k=r_k)
    log_std = log_std_min + 0.5 * (torch.tanh(raw_log_std) + 1.0) * (log_std_max - log_std_min)
    sigma = torch.exp(log_std)
    return mu, sigma


@torch.no_grad()
def sample_strategy_displacement(
    flat_params: torch.Tensor,
    spec: PolicyGraphSpec,
    z_t: torch.Tensor,
    *,
    r_k: float = 2.0,
    deterministic: bool = False,
) -> torch.Tensor:
    """Evaluate a single strategy S on state z_t ([d_z] or [1, d_z]) -> Delta z_t ([d_z])."""
    fp = flat_params.unsqueeze(0) if flat_params.ndim == 1 else flat_params
    z_in = z_t.view(1, 1, -1)
    mu, sigma = batched_strategy_dist(fp, spec, z_in, r_k=r_k)
    if deterministic:
        dz = mu[0, 0]
    else:
        dz = project_to_ball(mu[0, 0] + sigma[0, 0] * torch.randn_like(mu[0, 0]), r_k=r_k)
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
# Node 3: Plain Scalar Raw-Weight Graph Transformer Strategy Critic Ensemble (Q)
# ---------------------------------------------------------------------------


class PlainScalarQHead(nn.Module):
    """Unbounded plain scalar Q_m(z_tau, Delta z_tau, readout(S)) head.

    Strictly plain scalar output in R (no PopArt, no symlog two-hot, no +/-12 clamp).
    """

    def __init__(self, readout_dim: int, d_z: int, hidden_dim: int = 128):
        super().__init__()
        self.policy_proj = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.sa_proj = nn.Sequential(
            nn.Linear(2 * d_z, hidden_dim),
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

    def forward(self, readout: torch.Tensor, z: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
        """Compute scalar Q [B, M] given readout [B, D_ro], z [B, M, d_z], dz [B, M, d_z]."""
        B, M, _ = z.shape
        z_pol = self.policy_proj(readout).unsqueeze(1).expand(B, M, -1)
        z_sa = self.sa_proj(torch.cat([z, dz], dim=-1))
        h = torch.cat([z_pol, z_sa, z_pol * z_sa], dim=-1)
        return self.fusion(h).squeeze(-1)


class PlainScalarGTCriticMember(nn.Module):
    """Single ensemble member: v1 raw-weight Graph Transformer encoder + plain scalar Q head."""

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
    ):
        super().__init__()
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
        )

    def encode_strategy(self, flat_params: torch.Tensor) -> torch.Tensor:
        return self.gt_encoder.encode_policy(flat_params)

    def forward(
        self,
        flat_params: torch.Tensor,
        z: torch.Tensor,
        dz: torch.Tensor,
    ) -> torch.Tensor:
        ro = self.encode_strategy(flat_params)
        return self.q_head(ro, z, dz)


class Phase1StrategyCriticEnsemble(nn.Module):
    """Node 3: Plain Scalar k-Step Graph Transformer Strategy Critic Ensemble Q(z_tau, Delta z_tau, S).

    Operates directly on the raw 2-layer MLP weights of S.
    Provides ensemble mean Q_mean, epistemic disagreement sigma_Q, EMA target ensemble, and
    standard off-policy k-step discounted reward TD backups.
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
    ):
        super().__init__()
        self.graph_spec = graph_spec
        self.d_z = int(d_z)
        self.num_members = max(2, int(num_members))
        self.r_k = float(r_k)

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
                )
                for _ in range(self.num_members)
            ]
        )
        self.target_members = copy.deepcopy(self.members)
        for p in self.target_members.parameters():
            p.requires_grad_(False)
        self.target_members.eval()

    @torch.no_grad()
    def hard_update_target(self) -> None:
        self.target_members.load_state_dict(self.members.state_dict())
        for p in self.target_members.parameters():
            p.requires_grad_(False)
        self.target_members.eval()

    @torch.no_grad()
    def soft_update_target(self, tau: float = 0.005) -> None:
        for online, target in zip(self.members, self.target_members):
            for po, pt in zip(online.parameters(), target.parameters()):
                pt.data.mul_(1.0 - tau).add_(po.data, alpha=tau)

    def forward_all(
        self,
        flat_params: torch.Tensor,
        z: torch.Tensor,
        dz: torch.Tensor,
        *,
        use_target: bool = False,
    ) -> torch.Tensor:
        """Return Q predictions `[B, M, E]` across all E ensemble members."""
        nets = self.target_members if use_target else self.members
        qs = [net(flat_params, z, dz) for net in nets]
        return torch.stack(qs, dim=-1)

    def forward_mean_std(
        self,
        flat_params: torch.Tensor,
        z: torch.Tensor,
        dz: torch.Tensor,
        *,
        use_target: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(q_mean [B, M], sigma_Q [B, M])` differentiable w.r.t. flat_params & dz."""
        q_all = self.forward_all(flat_params, z, dz, use_target=use_target)
        q_mean = q_all.mean(dim=-1)
        q_std = torch.sqrt(q_all.var(dim=-1, unbiased=False) + 1e-6)
        return q_mean, q_std

    def td_loss(
        self,
        flat_params: torch.Tensor,
        z_tau: torch.Tensor,
        dz_tau: torch.Tensor,
        r_k: torch.Tensor,
        z_next: torch.Tensor,
        done: torch.Tensor,
        steps_taken: torch.Tensor,
        *,
        gamma: float = 0.99,
        huber_delta: float = 10.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Standard off-policy k-step discounted reward TD backup for strategy S.

        Target:
            y_tau = r_k + gamma^{steps_taken} * (1 - done) * Q_target(z_next, mu_S(z_next), S)
        Each ensemble member bootstraps from its paired target member to preserve epistemic spread.
        """
        with torch.no_grad():
            mu_next, _ = batched_strategy_dist(flat_params, self.graph_spec, z_next, r_k=self.r_k)
            q_next_all = self.forward_all(flat_params, z_next, mu_next, use_target=True)  # [B, M, E]
            disc = torch.pow(float(gamma), steps_taken).unsqueeze(-1)  # [B, M, 1]
            not_done = (1.0 - done).unsqueeze(-1)
            targets = r_k.unsqueeze(-1) + disc * not_done * q_next_all  # [B, M, E]

        q_pred = self.forward_all(flat_params, z_tau, dz_tau, use_target=False)  # [B, M, E]
        loss = F.huber_loss(q_pred, targets, delta=float(huber_delta))

        with torch.no_grad():
            td_err = (q_pred - targets).abs().mean()
            q_mean = q_pred.mean(dim=-1)
            q_std = torch.sqrt(q_pred.var(dim=-1, unbiased=False) + 1e-6)
            stats = {
                "q_loss": float(loss.item()),
                "q_td_mae": float(td_err.item()),
                "q_mean": float(q_mean.mean().item()),
                "q_std": float(q_std.mean().item()),
                "q_target_mean": float(targets.mean().item()),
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
    lambda_div: float      # weight on output-space diversity R_div({Delta z(z)})


DIAL_PROFILES: tuple[DialProfile, ...] = (
    DialProfile(
        name="exploit",
        index=0,
        beta_q=-0.25,
        lambda_skill=0.0,
        skill_mode="none",
        lambda_div=0.0,
    ),
    DialProfile(
        name="safe-feasible",
        index=1,
        beta_q=0.0,
        lambda_skill=1.0,
        skill_mode="safe_feasible",
        lambda_div=0.0,
    ),
    DialProfile(
        name="strategy-explore",
        index=2,
        beta_q=1.0,
        lambda_skill=0.0,
        skill_mode="none",
        lambda_div=0.0,
    ),
    DialProfile(
        name="skill-frontier",
        index=3,
        beta_q=0.0,
        lambda_skill=1.0,
        skill_mode="skill_frontier",
        lambda_div=0.0,
    ),
    DialProfile(
        name="novel-basin",
        index=4,
        beta_q=0.0,
        lambda_skill=0.0,
        skill_mode="none",
        lambda_div=1.0,
    ),
)

DIAL_NAME_TO_PROFILE: dict[str, DialProfile] = {p.name: p for p in DIAL_PROFILES}
NUM_DIAL_PROFILES: int = len(DIAL_PROFILES)


class StrategyArchitect(nn.Module):
    """Node 4: From-scratch Conditional Hypernetwork A_phi(xi, d) -> theta_S.

    Maps random latent seed xi ~ N(0, I) and discrete dial profile d in {0..4} directly to
    hard-norm-bounded 2-layer MLP weights theta_S.
    """

    def __init__(
        self,
        graph_spec: PolicyGraphSpec,
        *,
        seed_dim: int = 32,
        dial_embed_dim: int = 16,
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

        self.dial_emb = nn.Embedding(self.num_profiles, self.dial_embed_dim)
        self.trunk = nn.Sequential(
            nn.Linear(self.seed_dim + self.dial_embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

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

    def forward(self, xi: torch.Tensor, dial_ids: torch.Tensor) -> torch.Tensor:
        """Emit hard-norm-bounded flat strategy parameter vectors theta_S `[B, P]`."""
        d_vec = self.dial_emb(dial_ids.long())
        h = self.trunk(torch.cat([xi, d_vec], dim=-1))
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
        dial_ids: Sequence[int],
        *,
        device: torch.device | str = "cpu",
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        dev = torch.device(device)
        B = len(dial_ids)
        if rng is not None:
            xi = torch.randn((B, self.seed_dim), generator=rng, device=dev, dtype=torch.float32)
        else:
            xi = torch.randn((B, self.seed_dim), device=dev, dtype=torch.float32)
        d = torch.tensor(list(dial_ids), device=dev, dtype=torch.long)
        return self.forward(xi, d)


def compute_output_space_diversity(
    dz_batch: torch.Tensor,
    elite_dz: torch.Tensor | None,
    *,
    r_k: float = 2.0,
) -> torch.Tensor:
    """Repel strategies strictly in Delta z(z) output space (NEVER raw weight space).

    Args:
        dz_batch: [B, M, d_z] generated strategy outputs on shared replay states
        elite_dz: [E, M, d_z] or None (current elite archive outputs on the same M states)

    Returns:
        div_score: [B] bounded output-space behavioral distance reward in [0, 1]
    """
    B = dz_batch.shape[0]
    scale = max(float(r_k), 1e-3)
    if elite_dz is not None and elite_dz.shape[0] > 0:
        # Mean L2 behavioral distance to nearest elite (encourages leaving existing elite basins)
        # diff: [B, E, M, d_z]
        diff = dz_batch.unsqueeze(1) - elite_dz.unsqueeze(0).detach()
        per_state_l2 = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-6)  # [B, E, M]
        dist_to_elites = per_state_l2.mean(dim=-1)  # [B, E]
        min_elite_dist = dist_to_elites.min(dim=-1).values  # [B]
        elite_term = torch.tanh(min_elite_dist / scale)
    else:
        elite_term = torch.zeros(B, device=dz_batch.device, dtype=dz_batch.dtype)

    if B >= 2:
        # Pairwise repulsion across generated batch members so seeds don't collapse to one point
        diff_p = dz_batch.unsqueeze(1) - dz_batch.unsqueeze(0).detach()  # [B, B, M, d_z]
        per_state_p = torch.sqrt(diff_p.pow(2).sum(dim=-1) + 1e-6).mean(dim=-1)  # [B, B]
        eye = torch.eye(B, device=dz_batch.device, dtype=torch.bool)
        per_state_p = per_state_p.masked_fill(eye, 1e9)
        nearest_peer = per_state_p.min(dim=-1).values
        peer_term = torch.tanh(nearest_peer / scale)
    else:
        peer_term = torch.zeros(B, device=dz_batch.device, dtype=dz_batch.dtype)

    if elite_dz is not None and elite_dz.shape[0] > 0:
        return 0.7 * elite_term + 0.3 * peer_term
    return peer_term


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
    div_weight_scale: float = 0.5,
    profiles: Sequence[DialProfile] = DIAL_PROFILES,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute negative Architect objective -J(phi) through frozen Q and Feasibility Ensemble.

    J(phi) = E[ Q_mean(z, S(z), S)
                + beta_d * clip(sigma_Q)
                + lambda_skill_d * q_scale * U_skill(z, z + S(z))
                + lambda_div_d * q_scale * R_div({S(z)}) ]
    where U_skill is normalized by r_k and q_scale adapts to Q's batch magnitude/spread so
    auxiliary dials never swamp Q on low-return tasks or vanish on high-return tasks.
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
    mu_dz, _ = batched_strategy_dist(theta_s, architect.graph_spec, z_exp, r_k=r_k)  # [B, M, d_z]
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
            ref_dz, _ = batched_strategy_dist(elite_params.to(device), architect.graph_spec, e_z, r_k=r_k)
        else:
            ref_idx = [i for i, p in enumerate(profile_objs) if p.name in ("exploit", "safe-feasible")]
            ref_dz = mu_dz[ref_idx].detach() if ref_idx else None
        # Detached scale factor adapts auxiliary dials cleanly across all env return magnitudes
        q_scale = torch.maximum(
            q_mean_b.std(unbiased=False),
            0.1 * q_mean_b.abs().mean(),
        ).clamp(min=1.0)

    div_b = compute_output_space_diversity(mu_dz, ref_dz, r_k=r_k)  # [B]

    beta_vec = torch.tensor([p.beta_q for p in profile_objs], device=device, dtype=z_states.dtype)
    l_skill_vec = torch.tensor([p.lambda_skill for p in profile_objs], device=device, dtype=z_states.dtype)
    l_div_vec = torch.tensor([p.lambda_div for p in profile_objs], device=device, dtype=z_states.dtype)

    r_scale = max(float(r_k), 1e-3)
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
        + l_div_vec * float(div_weight_scale) * q_scale * div_b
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
        }
    return loss, stats
