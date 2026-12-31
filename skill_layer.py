"""Phase 1 Node 1: Closed-Loop Skill Layer (pi_theta), Contrastive Action Lift, & Feasibility Ensemble.

Implements:
1. `decompose_delta_z`: Inexact-Delta-z conditioning (unit direction + clamped radius, DCP/FuN style).
2. `SkillController` (pi_theta): Closed-loop goal-conditioned motor controller supporting both
   continuous and discrete action spaces.
3. `sample_hindsight_batch`: On-the-fly capped geometric hindsight (WGCSL-style) directly from
   raw stored trajectories (O(1) storage overhead), with distance-scaled Gaussian jitter and
   strictly cross-trajectory negative sampling.
4. `ContrastiveActionLift` (f_psi, f_0): Smooth metric-head BCE classifiers computing exact
   causal action lift A(z_t, a_t, z_{t+Delta}) = f_psi - f_0 (cancels q(z') and log K identically).
5. `FeasibilityEnsemble` (d_hat_e): Ensemble predicting expected latent L2 arrival distance
   mu_skill(z_t, z') and epistemic uncertainty sigma_skill(z_t, z'), trained EXCLUSIVELY on
   real commanded skill attempts (zero hindsight label leakage).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mop_jepa import EpisodeTrajectory


def decompose_delta_z(
    z_cur: torch.Tensor,
    z_goal: torch.Tensor,
    r_max: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose target residual (z_goal - z_cur) into unit direction and clamped radius.

    Args:
        z_cur:  [..., d_z] current anchored latent belief
        z_goal: [..., d_z] target latent belief
        r_max:  maximum radius clamp for smooth handling of oversized/off-manifold targets

    Returns:
        unit_dir: [..., d_z] = (z_goal - z_cur) / (||z_goal - z_cur||_2 + eps)
        clamped_r: [..., 1]  = min(||z_goal - z_cur||_2, r_max)
    """
    delta = z_goal - z_cur
    dist = torch.sqrt(delta.pow(2).sum(dim=-1, keepdim=True) + eps * eps)
    unit_dir = delta / (dist + eps)
    clamped_r = torch.clamp(dist, max=float(r_max))
    return unit_dir, clamped_r


class SkillController(nn.Module):
    """Node 1.1: Closed-loop Skill Controller pi_theta(a_t | z_t, unit_dir, clamped_r).

    Supports both continuous (diagonal Gaussian over [-1, 1]) and discrete (Categorical) actions.
    """

    def __init__(
        self,
        d_z: int,
        action_dim: int,
        *,
        action_type: str = "continuous",
        hidden_dim: int = 128,
        r_max: float = 4.0,
        log_std_min: float = -3.0,
        log_std_max: float = 0.5,
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.action_dim = int(action_dim)
        self.action_type = str(action_type)
        self.r_max = float(r_max)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        in_dim = 2 * self.d_z + 1  # [z_t, unit_dir, clamped_r]
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        if self.action_type == "continuous":
            self.mean_head = nn.Linear(hidden_dim, self.action_dim)
            self.log_std_head = nn.Linear(hidden_dim, self.action_dim)
            nn.init.normal_(self.mean_head.weight, std=0.02)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.zeros_(self.log_std_head.weight)
            nn.init.constant_(self.log_std_head.bias, -0.7)
            self.logits_head = None
        elif self.action_type == "discrete":
            self.logits_head = nn.Linear(hidden_dim, self.action_dim)
            nn.init.normal_(self.logits_head.weight, std=0.02)
            nn.init.zeros_(self.logits_head.bias)
            self.mean_head = None
            self.log_std_head = None
        else:
            raise ValueError(f"Unsupported action_type '{self.action_type}'.")

    def _encode_inputs(self, z_t: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        unit_dir, clamped_r = decompose_delta_z(z_t, z_goal, r_max=self.r_max)
        return self.trunk(torch.cat([z_t, unit_dir, clamped_r], dim=-1))

    def distribution_params(self, z_t: torch.Tensor, z_goal: torch.Tensor):
        h = self._encode_inputs(z_t, z_goal)
        if self.action_type == "continuous":
            mean = torch.tanh(self.mean_head(h))
            log_std = torch.clamp(self.log_std_head(h), self.log_std_min, self.log_std_max)
            return mean, log_std
        logits = self.logits_head(h)
        return (logits,)

    def log_prob(self, z_t: torch.Tensor, z_goal: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Compute log pi_theta(a_t | z_t, z_goal) -> [B]."""
        if self.action_type == "continuous":
            mean, log_std = self.distribution_params(z_t, z_goal)
            std = torch.exp(log_std)
            var = std.pow(2)
            lp = -0.5 * (((action - mean).pow(2) / (var + 1e-8)) + 2.0 * log_std + math.log(2.0 * math.pi))
            return lp.sum(dim=-1)
        (logits,) = self.distribution_params(z_t, z_goal)
        if action.ndim == 2 and action.shape[-1] == self.action_dim:
            act_idx = action.argmax(dim=-1).long()
        else:
            act_idx = action.long().reshape(-1)
        return -F.cross_entropy(logits, act_idx, reduction="none")

    @torch.no_grad()
    def act(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Sample or take deterministic action for env execution.

        Returns:
            continuous: [..., action_dim] in [-1, 1]
            discrete:   [...] int64 action index
        """
        if self.action_type == "continuous":
            mean, log_std = self.distribution_params(z_t, z_goal)
            if deterministic:
                return mean
            eps = torch.randn_like(mean)
            return torch.clamp(mean + torch.exp(log_std) * eps, -1.0, 1.0)
        (logits,) = self.distribution_params(z_t, z_goal)
        if deterministic:
            return logits.argmax(dim=-1)
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)


class ContrastiveActionLift(nn.Module):
    """Node 1.1: Default-On BCE Contrastive Action Lift (Stochasticity / Luck Filter).

    Trains two lightweight binary classifiers with smooth negative-L2 metric heads:
      1. Action-conditioned scorer: f_psi(z, a, z') = -||phi_za(z, a) - psi_1(z')||_2 + b_psi
      2. Action-free baseline:      f_0(z, z')      = -||phi_z(z)     - psi_0(z')||_2 + b_0
    on identical positive (z_t, z_{t+Delta}) and cross-trajectory negative {z_j^-} pairs.
    Subtracting logits cancels q(z') and log K identically:
      A(z_t, a_t, z_{t+Delta}) = f_psi(z_t, a_t, z_{t+Delta}) - f_0(z_t, z_{t+Delta})
    """

    def __init__(
        self,
        d_z: int,
        action_dim: int,
        *,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        metric_eps: float = 1e-4,
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.action_dim = int(action_dim)
        self.embed_dim = int(embed_dim)
        self.metric_eps = float(metric_eps)

        # Action-conditioned branch f_psi(z, a, z')
        self.phi_za = nn.Sequential(
            nn.Linear(self.d_z + self.action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.psi_1 = nn.Sequential(
            nn.Linear(self.d_z, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.bias_psi = nn.Parameter(torch.zeros(()))

        # Action-free baseline branch f_0(z, z')
        self.phi_z = nn.Sequential(
            nn.Linear(self.d_z, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.psi_0 = nn.Sequential(
            nn.Linear(self.d_z, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.bias_0 = nn.Parameter(torch.zeros(()))

    def _neg_l2(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return -torch.sqrt((u - v).pow(2).sum(dim=-1) + self.metric_eps)

    def score_f_psi(self, z: torch.Tensor, act_vec: torch.Tensor, z_future: torch.Tensor) -> torch.Tensor:
        """Compute f_psi(z, a, z_future). Supports z_future shape [B, d_z] or [B, K, d_z]."""
        u = self.phi_za(torch.cat([z, act_vec], dim=-1))
        v = self.psi_1(z_future)
        if v.ndim == 3:
            u = u.unsqueeze(1)
        return self._neg_l2(u, v) + self.bias_psi

    def score_f_0(self, z: torch.Tensor, z_future: torch.Tensor) -> torch.Tensor:
        """Compute f_0(z, z_future). Supports z_future shape [B, d_z] or [B, K, d_z]."""
        u = self.phi_z(z)
        v = self.psi_0(z_future)
        if v.ndim == 3:
            u = u.unsqueeze(1)
        return self._neg_l2(u, v) + self.bias_0

    def action_lift(self, z: torch.Tensor, act_vec: torch.Tensor, z_pos: torch.Tensor) -> torch.Tensor:
        """Return causal action lift A(z, a, z_pos) = f_psi(z, a, z_pos) - f_0(z, z_pos) -> [B]."""
        return self.score_f_psi(z, act_vec, z_pos) - self.score_f_0(z, z_pos)

    def bce_loss(
        self,
        z: torch.Tensor,
        act_vec: torch.Tensor,
        z_pos: torch.Tensor,
        z_negs: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Train f_psi and f_0 with exact matched BCE over 1 positive + K cross-trajectory negatives."""
        # Positive logits [B] and negative logits [B, K]
        pos_psi = self.score_f_psi(z, act_vec, z_pos)
        neg_psi = self.score_f_psi(z, act_vec, z_negs)
        all_psi = torch.cat([pos_psi.unsqueeze(1), neg_psi], dim=1)  # [B, 1 + K]

        pos_0 = self.score_f_0(z, z_pos)
        neg_0 = self.score_f_0(z, z_negs)
        all_0 = torch.cat([pos_0.unsqueeze(1), neg_0], dim=1)  # [B, 1 + K]

        targets = torch.zeros_like(all_psi)
        targets[:, 0] = 1.0

        # Averaging over [B, 1 + K] preserves the exact Bayes-optimal logit log(p / (K * q))
        loss_psi = F.binary_cross_entropy_with_logits(all_psi, targets)
        loss_0 = F.binary_cross_entropy_with_logits(all_0, targets)
        total = loss_psi + loss_0

        with torch.no_grad():
            lift = pos_psi - pos_0
            stats = {
                "lift_loss_psi": float(loss_psi.item()),
                "lift_loss_0": float(loss_0.item()),
                "lift_mean": float(lift.mean().item()),
                "lift_std": float(lift.std(unbiased=False).item()),
                "lift_p10": float(torch.quantile(lift, 0.10).item()),
                "lift_p90": float(torch.quantile(lift, 0.90).item()),
            }
        return total, stats


def sample_hindsight_batch(
    episodes: list[EpisodeTrajectory],
    batch_size: int,
    *,
    k_max: int = 12,
    gamma: float = 0.99,
    num_negatives: int = 16,
    jitter_scale: float = 0.05,
    jitter_min: float = 1e-3,
    rng: np.random.Generator,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """On-the-fly capped geometric hindsight sampling (WGCSL-style) from raw stored trajectories.

    Guarantees:
    - O(1) storage overhead (pairs are generated dynamically from raw trajectories).
    - Future offset Delta in {1, ..., min(k_max, T - t)} sampled from truncated Geom(gamma).
    - Small distance-scaled Gaussian jitter z_tilde^+ = z_{t+Delta} + eps_jitter.
    - Cross-trajectory negatives {z_j^-} drawn STRICTLY from other trajectories (never from
      the anchor's own trajectory), provided >= 2 valid episodes exist.
    """
    valid = [e for e in episodes if e.length >= 1]
    if not valid:
        raise RuntimeError("No valid episodes for hindsight sampling.")

    n_eps = len(valid)
    d_z = valid[0].z.shape[1]
    d_act = valid[0].act_vec.shape[1]
    B = int(batch_size)
    K = int(num_negatives)
    k_cap = max(1, int(k_max))

    # Precompute truncated geometric distribution weights for each possible max offset m in [1, k_cap]
    geom_tables: dict[int, np.ndarray] = {}
    for m in range(1, k_cap + 1):
        w = np.array([gamma ** (d - 1) for d in range(1, m + 1)], dtype=np.float64)
        w /= w.sum()
        geom_tables[m] = w

    # Weight episode sampling proportionally to episode length so every timestep is uniform
    lengths = np.array([e.length for e in valid], dtype=np.float64)
    ep_probs = lengths / lengths.sum()
    anchor_ep_idx = rng.choice(n_eps, size=B, p=ep_probs)

    z_t = np.zeros((B, d_z), dtype=np.float32)
    z_pos = np.zeros((B, d_z), dtype=np.float32)
    act_vec = np.zeros((B, d_act), dtype=np.float32)
    act_raw_list = []
    deltas = np.zeros(B, dtype=np.int64)
    ep_ids = np.zeros(B, dtype=np.int64)
    z_negs = np.zeros((B, K, d_z), dtype=np.float32)

    for i in range(B):
        ei = int(anchor_ep_idx[i])
        ep = valid[ei]
        T = ep.length
        t = int(rng.integers(0, T))
        max_delta = min(k_cap, T - t)
        delta = int(rng.choice(np.arange(1, max_delta + 1), p=geom_tables[max_delta]))

        z_t[i] = ep.z[t]
        z_pos[i] = ep.z[t + delta]
        act_vec[i] = ep.act_vec[t]
        act_raw_list.append(ep.act_raw[t])
        deltas[i] = delta
        ep_ids[i] = ep.episode_id

        # Draw K negatives strictly from OTHER trajectories (never the anchor trajectory!)
        if n_eps >= 2:
            # Sample from all episodes excluding ei
            neg_raw = rng.integers(0, n_eps - 1, size=K)
            neg_eis = np.where(neg_raw >= ei, neg_raw + 1, neg_raw)
        else:
            # Fallback only when buffer has literally 1 episode (e.g. tiny unit test)
            neg_eis = np.zeros(K, dtype=np.int64)

        for j in range(K):
            nep = valid[int(neg_eis[j])]
            nt = int(rng.integers(1, nep.length + 1))  # future state z_{nt}
            z_negs[i, j] = nep.z[nt]

    # Distance-scaled Gaussian jitter on z_pos -> z_pos_jittered
    dist = np.linalg.norm(z_pos - z_t, axis=-1, keepdims=True)
    sigma_jit = float(jitter_scale) * dist + float(jitter_min)
    noise = rng.standard_normal(size=z_pos.shape).astype(np.float32) / math.sqrt(float(d_z))
    z_pos_jit = z_pos + sigma_jit.astype(np.float32) * noise

    gamma_pow = np.power(float(gamma), deltas.astype(np.float32)).astype(np.float32)
    act_raw = np.stack(act_raw_list, axis=0)

    dev = torch.device(device)
    return {
        "z_t": torch.from_numpy(z_t).to(dev),
        "z_pos": torch.from_numpy(z_pos).to(dev),
        "z_pos_jit": torch.from_numpy(z_pos_jit).to(dev),
        "z_negs": torch.from_numpy(z_negs).to(dev),
        "act_vec": torch.from_numpy(act_vec).to(dev),
        "act_raw": torch.from_numpy(act_raw).to(dev),
        "delta": torch.from_numpy(deltas).to(dev),
        "gamma_pow": torch.from_numpy(gamma_pow).to(dev),
        "ep_ids": torch.from_numpy(ep_ids).to(dev),
    }


def compute_skill_wgcsl_loss(
    skill: SkillController,
    lift_model: ContrastiveActionLift,
    batch: dict[str, torch.Tensor],
    *,
    tau: float = 1.0,
    w_max: float = 10.0,
    use_action_lift: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Advantage-weighted hindsight behavioral cloning loss (WGCSL + BCE Action Lift)."""
    z_t = batch["z_t"]
    z_pos = batch["z_pos"]
    z_pos_jit = batch["z_pos_jit"]
    act_vec = batch["act_vec"]
    act_raw = batch["act_raw"]
    gamma_pow = batch["gamma_pow"]

    with torch.no_grad():
        if use_action_lift:
            adv = lift_model.action_lift(z_t, act_vec, z_pos)
            exp_w = torch.clamp(torch.exp(torch.clamp(adv / max(1e-3, float(tau)), -20.0, 20.0)), 0.0, float(w_max))
        else:
            adv = torch.zeros_like(gamma_pow)
            exp_w = torch.ones_like(gamma_pow)
        weights = gamma_pow * exp_w

    act_target = act_raw if skill.action_type == "discrete" else act_vec
    logp = skill.log_prob(z_t, z_pos_jit, act_target)
    loss = -(weights * logp).mean()

    stats = {
        "skill_loss": float(loss.item()),
        "skill_logp": float(logp.detach().mean().item()),
        "skill_w_mean": float(weights.mean().item()),
        "skill_w_max": float(weights.max().item()),
        "skill_adv_mean": float(adv.mean().item()),
    }
    return loss, stats


class FeasibilityEnsemble(nn.Module):
    """Node 1.2: Arrival-Distance Feasibility Ensemble (d_hat_e).

    Predicts expected latent L2 arrival distance mu_skill(z_t, z') (competence) and
    epistemic uncertainty sigma_skill(z_t, z') (skill frontier).

    STRICT DATA BOUNDARY: Must ONLY be trained on REAL commanded skill attempts
    (z_t, z'_cmd, ||z_{t+k} - z'_cmd||_2). Never feed hindsight pairs.
    """

    def __init__(
        self,
        d_z: int,
        *,
        num_members: int = 5,
        hidden_dim: int = 128,
        r_max: float = 4.0,
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.num_members = max(2, int(num_members))
        self.r_max = float(r_max)

        in_dim = 2 * self.d_z + 1  # [z_t, unit_dir, clamped_r]
        self.members = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(self.num_members)
            ]
        )

    def _featurize(self, z_start: torch.Tensor, z_cmd: torch.Tensor) -> torch.Tensor:
        unit_dir, clamped_r = decompose_delta_z(z_start, z_cmd, r_max=self.r_max)
        return torch.cat([z_start, unit_dir, clamped_r], dim=-1)

    def forward_all(self, z_start: torch.Tensor, z_cmd: torch.Tensor) -> torch.Tensor:
        """Return non-negative predicted arrival distances `[..., E]` (differentiable w.r.t. z_cmd)."""
        x = self._featurize(z_start, z_cmd)
        preds = [F.softplus(m(x)).squeeze(-1) for m in self.members]
        return torch.stack(preds, dim=-1)

    def predict_mean_std(
        self, z_start: torch.Tensor, z_cmd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(mu_skill, sigma_skill)` with full gradient flow through `z_cmd`."""
        all_d = self.forward_all(z_start, z_cmd)
        mu = all_d.mean(dim=-1)
        std = torch.sqrt(all_d.var(dim=-1, unbiased=False) + 1e-6)
        return mu, std

    def loss(
        self,
        z_start: torch.Tensor,
        z_cmd: torch.Tensor,
        arrival_dist: torch.Tensor,
        *,
        bootstrap_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Train ensemble on real commanded attempts `(z_start, z_cmd, arrival_dist)`."""
        preds = self.forward_all(z_start, z_cmd)  # [B, E]
        tgt = arrival_dist.unsqueeze(-1).expand_as(preds)
        elem = F.smooth_l1_loss(preds, tgt, reduction="none")
        if bootstrap_mask is not None:
            m = bootstrap_mask.to(device=preds.device, dtype=preds.dtype)
            loss = (elem * m).sum() / m.sum().clamp(min=1.0)
        else:
            loss = elem.mean()
        with torch.no_grad():
            mu = preds.mean(dim=-1)
            sigma = torch.sqrt(preds.var(dim=-1, unbiased=False) + 1e-6)
            mae = (mu - arrival_dist).abs().mean()
            stats = {
                "feas_loss": float(loss.item()),
                "feas_mae": float(mae.item()),
                "feas_pred_mean": float(mu.mean().item()),
                "feas_true_mean": float(arrival_dist.mean().item()),
                "feas_sigma_mean": float(sigma.mean().item()),
            }
        return loss, stats
