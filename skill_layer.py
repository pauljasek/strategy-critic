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
        log_std_min: float = -1.8,
        log_std_max: float = 0.5,
        label_smoothing: float = 0.02,
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.action_dim = int(action_dim)
        self.action_type = str(action_type)
        self.r_max = float(r_max)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.label_smoothing = float(label_smoothing)

        in_dim = 2 * self.d_z  # [z_t, (z_goal - z_t) / r_scale]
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
            self.log_std_head = None
            nn.init.normal_(self.mean_head.weight, std=0.02)
            nn.init.zeros_(self.mean_head.bias)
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
        r_scale = max(float(self.r_max), 1e-3)
        dz_norm = (z_goal - z_t) / r_scale
        return self.trunk(torch.cat([z_t, dz_norm], dim=-1))

    def distribution_params(self, z_t: torch.Tensor, z_goal: torch.Tensor):
        h = self._encode_inputs(z_t, z_goal)
        if self.action_type == "continuous":
            mean = torch.tanh(self.mean_head(h))
            log_std = torch.full_like(mean, -10.0)
            return mean, log_std
        logits = self.logits_head(h)
        return (logits,)

    def differentiable_action(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        discrete_temp: float = 1.0,
        stochastic: bool = False,
    ) -> torch.Tensor:
        """Differentiable deterministic action vector `[..., action_dim]` for closed-loop WM imagination.

        All policy stochasticity lives in Strategy S(z, eps); SkillController is a deterministic
        goal-conditioned actuator mapping `(z_t, z_goal) -> a_t`:
        - Continuous: deterministic `tanh(mean_head(h))` in (-1, 1).
        - Discrete:   straight-through `argmax` one-hot (`one_hot - probs.detach() + probs`),
                      feeding exact one-hot vectors into MoP-JEPA in the forward pass while
                      propagating smooth softmax gradients in the backward pass.
        """
        if self.action_type == "continuous":
            mean, _ = self.distribution_params(z_t, z_goal)
            return mean
        (logits,) = self.distribution_params(z_t, z_goal)
        tau = max(float(discrete_temp), 1e-3)
        if stochastic:
            return F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
        probs = F.softmax(logits / tau, dim=-1)
        idx = logits.argmax(dim=-1)
        one_hot = F.one_hot(idx, num_classes=self.action_dim).to(logits.dtype)
        return one_hot - probs.detach() + probs

    def log_prob(self, z_t: torch.Tensor, z_goal: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Compute per-sample WGCSL negative loss score `[B]` (higher is better).

        - Continuous: negative Smooth-L1 (Huber, beta=0.25) regression loss summed over action dims
          so deterministic `SkillController` trains cleanly with zero forced noise floor and
          outlier robustness at larger `k_max`.
        - Discrete:   negative cross-entropy with `label_smoothing`.
        """
        if self.action_type == "continuous":
            pred, _ = self.distribution_params(z_t, z_goal)
            return -F.smooth_l1_loss(pred, action, reduction="none", beta=0.25).sum(dim=-1)
        (logits,) = self.distribution_params(z_t, z_goal)
        if action.ndim == 2 and action.shape[-1] == self.action_dim:
            act_idx = action.argmax(dim=-1).long()
        else:
            act_idx = action.long().reshape(-1)
        return -F.cross_entropy(logits, act_idx, reduction="none", label_smoothing=self.label_smoothing)

    @torch.no_grad()
    def act(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        deterministic: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Deterministic goal-conditioned actuator execution (stochasticity lives in Strategy S(z, eps)).

        Returns:
            continuous: [..., action_dim] in (-1, 1)
            discrete:   [...] int64 action index
        """
        if self.action_type == "continuous":
            mean, _ = self.distribution_params(z_t, z_goal)
            return mean
        (logits,) = self.distribution_params(z_t, z_goal)
        if not deterministic:
            probs = F.softmax(logits, dim=-1)
            return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        return logits.argmax(dim=-1)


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

    def _pairwise_neg_l2(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Fast BLAS pairwise smooth negative-L2 matrix `[B, B]` between `u` and `v`."""
        sq = (
            u.pow(2).sum(dim=-1, keepdim=True)
            + v.pow(2).sum(dim=-1).unsqueeze(0)
            - 2.0 * (u @ v.t())
        ).clamp(min=0.0)
        return -torch.sqrt(sq + self.metric_eps)

    def bce_loss_inbatch(
        self,
        z: torch.Tensor,
        act_vec: torch.Tensor,
        z_pos: torch.Tensor,
        ep_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Fast O(B) exact BCE loss using strictly cross-trajectory in-batch negatives.

        Encodes each future state z_pos once through psi_1 and psi_0 (instead of B*K times),
        and masks all negative pairs strictly to `ep_ids[i] != ep_ids[j]` so no same-trajectory
        state is ever penalized as a negative. Both f_psi and f_0 share the exact same mask and
        negative distribution q(z'), so q(z') and log K_i cancel identically in f_psi - f_0.
        """
        u_psi = self.phi_za(torch.cat([z, act_vec], dim=-1))
        v_psi = self.psi_1(z_pos)
        mat_psi = self._pairwise_neg_l2(u_psi, v_psi) + self.bias_psi  # [B, B]

        u_0 = self.phi_z(z)
        v_0 = self.psi_0(z_pos)
        mat_0 = self._pairwise_neg_l2(u_0, v_0) + self.bias_0  # [B, B]

        pos_psi = torch.diagonal(mat_psi)
        pos_0 = torch.diagonal(mat_0)
        neg_mask = ep_ids.unsqueeze(1) != ep_ids.unsqueeze(0)

        # Fallback only if degenerate batch comes from a single trajectory
        if not bool(neg_mask.any().item()):
            B = z.shape[0]
            neg_mask = ~torch.eye(B, device=z.device, dtype=torch.bool)

        n_pos = float(pos_psi.numel())
        n_neg = float(neg_mask.sum().item())
        denom = max(1.0, n_pos + n_neg)

        ones = torch.ones_like(pos_psi)
        neg_psi = mat_psi[neg_mask]
        neg_0 = mat_0[neg_mask]
        zeros = torch.zeros_like(neg_psi)

        loss_psi = (
            F.binary_cross_entropy_with_logits(pos_psi, ones, reduction="sum")
            + F.binary_cross_entropy_with_logits(neg_psi, zeros, reduction="sum")
        ) / denom
        loss_0 = (
            F.binary_cross_entropy_with_logits(pos_0, ones, reduction="sum")
            + F.binary_cross_entropy_with_logits(neg_0, zeros, reduction="sum")
        ) / denom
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

    def bce_loss(
        self,
        z: torch.Tensor,
        act_vec: torch.Tensor,
        z_pos: torch.Tensor,
        z_negs: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Train f_psi and f_0 with exact matched BCE over 1 positive + K explicit cross-trajectory negatives."""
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
    - When `num_negatives > 0`, draws K explicit negatives strictly from other trajectories.
      When `num_negatives == 0`, skips explicit negative materialization (for fast in-batch
      cross-trajectory negatives via `ContrastiveActionLift.bce_loss_inbatch`).
    """
    valid = [e for e in episodes if e.length >= 1]
    if not valid:
        raise RuntimeError("No valid episodes for hindsight sampling.")

    n_eps = len(valid)
    d_z = valid[0].z.shape[1]
    d_act = valid[0].act_vec.shape[1]
    B = int(batch_size)
    K = max(0, int(num_negatives))
    k_cap = int(k_max)

    # Weight episode sampling proportionally to episode length so every timestep is uniform
    lengths = np.fromiter((e.length for e in valid), dtype=np.int64, count=n_eps)
    cum_len = np.cumsum(lengths)
    total_steps = int(cum_len[-1])
    flat_idx = rng.integers(0, total_steps, size=B)
    anchor_ep_idx = np.searchsorted(cum_len, flat_idx, side="right")
    ep_starts = cum_len - lengths
    ts = flat_idx - ep_starts[anchor_ep_idx]
    ep_lens = lengths[anchor_ep_idx]
    # k_max <= 0: uncapped soft geometric horizon over entire remaining episode (T - t)
    max_deltas = np.minimum(k_cap, ep_lens - ts) if k_cap > 0 else (ep_lens - ts)

    # Vectorized analytic inverse-CDF sampling of truncated Geom(gamma) on {1, ..., max_delta}
    u = rng.random(B)
    if gamma < 1.0 - 1e-7:
        g_pow = np.power(float(gamma), max_deltas.astype(np.float64))
        deltas = np.floor(np.log(np.clip(1.0 - u * (1.0 - g_pow), 1e-12, 1.0)) / math.log(float(gamma))).astype(np.int64) + 1
        deltas = np.clip(deltas, 1, max_deltas)
    else:
        deltas = np.floor(u * max_deltas).astype(np.int64) + 1
        deltas = np.clip(deltas, 1, max_deltas)

    z_t = np.empty((B, d_z), dtype=np.float32)
    z_pos = np.empty((B, d_z), dtype=np.float32)
    act_vec = np.empty((B, d_act), dtype=np.float32)
    is_discrete_raw = valid[0].act_raw.ndim == 1
    act_raw = np.empty((B,), dtype=np.int64) if is_discrete_raw else np.empty((B, d_act), dtype=np.float32)
    ep_ids = np.empty(B, dtype=np.int64)

    for i in range(B):
        ep = valid[int(anchor_ep_idx[i])]
        t = int(ts[i])
        d = int(deltas[i])
        z_t[i] = ep.z[t]
        z_pos[i] = ep.z[t + d]
        act_vec[i] = ep.act_vec[t]
        act_raw[i] = ep.act_raw[t]
        ep_ids[i] = ep.episode_id

    # Distance-scaled Gaussian jitter on z_pos -> z_pos_jittered
    dist = np.linalg.norm(z_pos - z_t, axis=-1, keepdims=True)
    sigma_jit = float(jitter_scale) * dist + float(jitter_min)
    noise = rng.standard_normal(size=z_pos.shape).astype(np.float32) / math.sqrt(float(d_z))
    z_pos_jit = z_pos + sigma_jit.astype(np.float32) * noise

    gamma_pow = np.power(float(gamma), deltas.astype(np.float32)).astype(np.float32)

    dev = torch.device(device)
    out: dict[str, torch.Tensor] = {
        "z_t": torch.from_numpy(z_t).to(dev),
        "z_pos": torch.from_numpy(z_pos).to(dev),
        "z_pos_jit": torch.from_numpy(z_pos_jit).to(dev),
        "act_vec": torch.from_numpy(act_vec).to(dev),
        "act_raw": torch.from_numpy(act_raw).to(dev),
        "delta": torch.from_numpy(deltas).to(dev),
        "gamma_pow": torch.from_numpy(gamma_pow).to(dev),
        "ep_ids": torch.from_numpy(ep_ids).to(dev),
    }

    if K > 0:
        z_negs = np.empty((B, K, d_z), dtype=np.float32)
        if n_eps >= 2:
            neg_raw = rng.integers(0, n_eps - 1, size=(B, K))
            neg_eis = np.where(neg_raw >= anchor_ep_idx[:, None], neg_raw + 1, neg_raw)
        else:
            neg_eis = np.zeros((B, K), dtype=np.int64)
        neg_lens = lengths[neg_eis]
        neg_ts = (rng.random((B, K)) * neg_lens).astype(np.int64) + 1
        for i in range(B):
            for j in range(K):
                z_negs[i, j] = valid[int(neg_eis[i, j])].z[int(neg_ts[i, j])]
        out["z_negs"] = torch.from_numpy(z_negs).to(dev)

    return out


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
    (z_t, z'_cmd, arrival_dist). Never feed hindsight pairs.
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

        in_dim = 2 * self.d_z  # [z_start, (z_cmd - z_start) / r_scale]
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
        r_scale = max(float(self.r_max), 1e-3)
        return torch.cat([z_start, (z_cmd - z_start) / r_scale], dim=-1)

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


# ---------------------------------------------------------------------------
# Optional Skill Layer Acceleration: MoP-JEPA Imagination (pi_theta ONLY)
# ---------------------------------------------------------------------------
# HARD BOUNDARY: Imagined rollouts are used strictly to train pi_theta.
# FeasibilityEnsemble (d_hat_e) and ContrastiveActionLift (f_psi, f_0) NEVER
# consume imagined transitions.


@torch.no_grad()
def rollout_imagined_skill_branches(
    wm,
    skill: SkillController,
    e0: torch.Tensor,
    h0: torch.Tensor,
    z0: torch.Tensor,
    *,
    horizon: int = 8,
    r_k: float = 2.0,
    policy_branch_frac: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Roll out short 1..k step imagined branches inside frozen MoP-JEPA from real anchor states.

    Uses a 50/50 mix of:
      - Temporally-correlated random exploratory actions (ensures diverse reachable trajectories)
      - Noisy skill-controller actions aimed at random bounded local targets z0 + dz_rand
    """
    B = e0.shape[0]
    H = max(1, int(horizon))
    device, dtype = e0.device, e0.dtype
    d_z = z0.shape[-1]
    d_act = skill.action_dim

    n_pol = int(round(B * float(policy_branch_frac)))
    use_pol_mask = torch.zeros(B, device=device, dtype=torch.bool)
    if n_pol > 0:
        use_pol_mask[:n_pol] = True

    # Random bounded local targets z_goal = z0 + dz_rand (||dz_rand||_2 <= r_k) for policy-guided branches
    raw_dir = torch.randn(B, d_z, device=device, dtype=dtype)
    raw_dir = F.normalize(raw_dir, dim=-1, eps=1e-6)
    radii = torch.rand(B, 1, device=device, dtype=dtype) * float(r_k)
    z_goals = z0 + raw_dir * radii

    z_seq = [z0]
    alive_seq = [torch.ones(B, device=device, dtype=dtype)]
    conf_seq = [torch.ones(B, device=device, dtype=dtype)]
    act_vec_seq: list[torch.Tensor] = []
    act_raw_seq: list[torch.Tensor] = []

    e_cur, h_cur, z_cur = e0, h0, z0
    alive_cur = alive_seq[0]
    conf_cur = conf_seq[0]
    r_scale = max(float(r_k), 1e-3)

    # Temporally-correlated AR(1) exploratory action state for continuous random branches
    if skill.action_type == "continuous":
        a_rand_cur = torch.empty(B, d_act, device=device, dtype=dtype).uniform_(-1.0, 1.0)
    else:
        a_rand_cur = None

    for _ in range(H):
        if skill.action_type == "continuous":
            # Smooth AR(1) exploratory actions so random branches displace cleanly across k steps
            a_rand_cur = torch.clamp(
                0.7 * a_rand_cur + 0.6 * torch.randn(B, d_act, device=device, dtype=dtype),
                -1.0,
                1.0,
            )
            a_pol = skill.act(z_cur, z_goals, deterministic=True)
            # Add mild exploration noise to policy branches too
            a_pol = torch.clamp(a_pol + 0.15 * torch.randn_like(a_pol), -1.0, 1.0)
            a_vec = torch.where(use_pol_mask.unsqueeze(-1), a_pol, a_rand_cur)
            a_raw = a_vec
        else:
            a_rand_int = torch.randint(0, d_act, (B,), device=device)
            a_pol_int = skill.act(z_cur, z_goals, deterministic=True)
            # 15% exploratory flip on discrete policy branches (matches continuous +0.15 noise)
            flip_mask = torch.rand(B, device=device) < 0.15
            a_pol_int = torch.where(flip_mask, a_rand_int, a_pol_int)
            a_raw = torch.where(use_pol_mask, a_pol_int, a_rand_int)
            a_vec = F.one_hot(a_raw, num_classes=d_act).to(dtype)

        if hasattr(wm, "imagine_step_full"):
            e_next, h_next, z_next, _, c_hat, wm_unc = wm.imagine_step_full(
                e_cur, h_cur, z_cur, a_vec, mode_sampling="categorical", detach_gru_action=True
            )
            step_conf = torch.exp(-(wm_unc.clamp(min=0.0) / r_scale))
        else:
            e_next, h_next, z_next, c_hat = wm.imagine_step(
                e_cur, h_cur, z_cur, a_vec, mode_sampling="categorical", detach_gru_action=True
            )
            step_conf = torch.ones_like(alive_cur)
        alive_next = alive_cur * c_hat.clamp(0.0, 1.0)
        conf_next = conf_cur * step_conf

        act_vec_seq.append(a_vec)
        act_raw_seq.append(a_raw)
        z_seq.append(z_next)
        alive_seq.append(alive_next)
        conf_seq.append(conf_next)

        e_cur, h_cur, z_cur, alive_cur, conf_cur = e_next, h_next, z_next, alive_next, conf_next

    return {
        "z_seq": torch.stack(z_seq, dim=1),          # [B, H + 1, d_z]
        "act_vec": torch.stack(act_vec_seq, dim=1),  # [B, H, d_act]
        "act_raw": torch.stack(act_raw_seq, dim=1),  # [B, H, d_act] or [B, H]
        "alive": torch.stack(alive_seq, dim=1),      # [B, H + 1]
        "conf": torch.stack(conf_seq, dim=1),        # [B, H + 1] cumulative exp(-wm_unc / r_k)
    }


def compute_skill_imagined_hindsight_loss(
    skill: SkillController,
    branches: dict[str, torch.Tensor],
    *,
    batch_size: int = 128,
    gamma: float = 0.99,
    jitter_scale: float = 0.05,
    jitter_min: float = 1e-3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Plain gamma^Delta-weighted hindsight WGCSL loss on imagined branches for pi_theta ONLY.

    Never uses ContrastiveActionLift or FeasibilityEnsemble (hard real-data boundary).
    Attenuates pairs across uncertain open-loop steps via cumulative WM epistemic confidence.
    """
    z_seq = branches["z_seq"]        # [N, H + 1, d_z]
    act_vec = branches["act_vec"]    # [N, H, d_act]
    act_raw = branches["act_raw"]    # [N, H, ...]
    alive = branches["alive"]        # [N, H + 1]
    conf = branches.get("conf", None)

    N, Hp1, d_z = z_seq.shape
    H = Hp1 - 1
    device = z_seq.device
    B = int(batch_size)

    b_idx = torch.randint(0, N, (B,), device=device)
    t_idx = torch.randint(0, H, (B,), device=device)
    max_delta = H - t_idx  # in [1, H]
    # Uniformly sample Delta in [1, max_delta] and weight explicitly by gamma^Delta
    u = torch.rand(B, device=device)
    delta = torch.floor(u * max_delta.to(torch.float32)).long().clamp(min=0) + 1
    delta = torch.minimum(delta, max_delta)
    f_idx = t_idx + delta

    z_t = z_seq[b_idx, t_idx]            # [B, d_z]
    z_pos = z_seq[b_idx, f_idx]          # [B, d_z]
    alive_w = alive[b_idx, f_idx].detach()
    if conf is not None:
        # Exact interval confidence exp(-sum_{s=t}^{f-1} wm_unc_s / r_k) in (0, 1]
        conf_w = (conf[b_idx, f_idx] / conf[b_idx, t_idx].clamp(min=1e-4)).clamp(0.0, 1.0).detach()
    else:
        conf_w = torch.ones_like(alive_w)

    # Small distance-scaled jitter matching real hindsight conditioning
    dist = torch.linalg.vector_norm(z_pos - z_t, ord=2, dim=-1, keepdim=True)
    sigma_jit = float(jitter_scale) * dist + float(jitter_min)
    z_pos_jit = z_pos + sigma_jit * (torch.randn_like(z_pos) / math.sqrt(float(d_z)))

    act_tgt = act_raw[b_idx, t_idx] if skill.action_type == "discrete" else act_vec[b_idx, t_idx]
    logp = skill.log_prob(z_t, z_pos_jit, act_tgt)
    gamma_w = torch.pow(float(gamma), delta.to(logp.dtype))
    weights = gamma_w * alive_w * conf_w
    loss = -(weights * logp).mean()

    with torch.no_grad():
        stats = {
            "imag_hs_loss": float(loss.item()),
            "imag_hs_logp": float(logp.mean().item()),
            "imag_hs_alive": float(alive_w.mean().item()),
            "imag_hs_conf": float(conf_w.mean().item()),
            "imag_hs_dist": float(dist.mean().item()),
        }
    return loss, stats


def compute_skill_imagined_backprop_loss(
    skill: SkillController,
    wm,
    e0: torch.Tensor,
    h0: torch.Tensor,
    z0: torch.Tensor,
    z_goal: torch.Tensor,
    *,
    horizon: int = 8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Direct continuous-action backprop of k-step latent arrival error through frozen MoP-JEPA into pi_theta.

    Freezes all MoP-JEPA parameters during the rollout so zero gradients leak into wm.
    Uses `detach_gru_action=True` in `imagine_step` so pi_theta must steer real predicted
    dynamics e_{t+1} rather than exploiting direct a_t -> m_t shortcuts.
    """
    if skill.action_type != "continuous":
        raise RuntimeError("Direct imagined backprop requires continuous actions; use 'hindsight' for discrete envs.")

    H = max(1, int(horizon))
    wm_req = [p.requires_grad for p in wm.parameters()]
    for p in wm.parameters():
        p.requires_grad_(False)

    try:
        e_cur, h_cur, z_cur = e0.detach(), h0.detach(), z0.detach()
        z_tgt = z_goal.detach()
        for _ in range(H):
            mean, _ = skill.distribution_params(z_cur, z_tgt)
            e_cur, h_cur, z_cur, _ = wm.imagine_step(
                e_cur, h_cur, z_cur, mean, mode_sampling="soft", detach_gru_action=True
            )
        arr_dist = torch.sqrt((z_cur - z_tgt).pow(2).sum(dim=-1) + 1e-6)
        loss = arr_dist.mean()
    finally:
        for p, r in zip(wm.parameters(), wm_req):
            p.requires_grad_(r)

    with torch.no_grad():
        init_dist = torch.linalg.vector_norm(z0 - z_goal, ord=2, dim=-1).mean()
        stats = {
            "imag_bp_loss": float(loss.item()),
            "imag_bp_init_dist": float(init_dist.item()),
            "imag_bp_ratio": float((loss / init_dist.clamp(min=1e-4)).item()),
        }
    return loss, stats

