"""Phase 1 World-Model (MoP-JEPA) Acceleration Suite.

Implements 6 modular, 1-flag ablatable world-model accelerations (complementing
MoP-JEPA Skill Imagination in `skill_layer.py`):

1. `JumpyMacroPredictor` (Idea 7 + Idea 6):
   Distills a k-step macro transition & reward model
     (z_tau, Delta z_tau) -> (z_hat_{tau+k}, r_hat_macro, c_hat_macro, sigma_wm)
   strictly from REAL k-step MacroTransitions to bypass inner micro-step unrolls
   during rehearsal, while exposing ensemble disagreement sigma_WM as World-Model Curiosity.

2. `rehearse_strategies_jumpy` & `rehearse_strategies_micro` (Idea 2):
   Short Critic-bootstrapped macro rollouts (H_macro steps) returning discounted
   bootstrapped returns G_hat_H, imagined state trajectories z_hat_{1:H}, and sigma_WM.

3. `compute_trajectory_diversity` (Idea 5):
   Measures novel-basin behavioral divergence over short imagined state trajectories
   z_hat_{1:H} instead of single-step Delta z commands (permutation-invariant).

4. `compute_architect_rehearsal_loss` (Ideas 2, 4, 5, 6, 7):
   Direct gradient updates to Strategy Architect A_phi through frozen JumpyMacroPredictor,
   frozen Graph Transformer Critic Q, and frozen Feasibility Ensemble d_hat_e, incorporating
   Crash-Rewound states, Trajectory-Level Diversity, and World-Model Curiosity (sigma_WM).

5. `screen_strategy_candidates` (Idea 2b):
   Rehearsal-based candidate screening per dial profile before spending real env rollouts.

6. `compute_critic_weight_coverage_loss` (Idea 3):
   Unrolls varied MLPs (random, Architect-generated, perturbed elites) on short imagined
   macro branches to broaden weight-graph coverage for Critic Q (always mixed with real replay).

STRICT REAL-DATA BOUNDARY:
  Feasibility (d_hat_e), Contrastive Action Lift (f_psi, f_0), elite promotion,
  and per-profile telemetry NEVER consume imagined transitions.
"""

from __future__ import annotations

import math

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase1_strategy import (
    DIAL_PROFILES,
    DialProfile,
    Phase1StrategyCriticEnsemble,
    StrategyArchitect,
    batched_strategy_dist,
    bound_strategy_weights,
    compute_output_space_diversity,
    compute_within_profile_peer_diversity,
    compute_wm_zero_action_drift,
    sample_continuous_dials,
    sample_random_strategy_params,
)
from skill_layer import FeasibilityEnsemble, SkillController, decompose_delta_z


# ---------------------------------------------------------------------------
# Idea 7 + Idea 6: Jumpy Macro Predictor Ensemble & World-Model Curiosity
# ---------------------------------------------------------------------------


class JumpyMacroPredictor(nn.Module):
    """Ensemble k-step macro predictor: (z_tau, Delta z_tau) -> (z_next, r_macro, c_macro, sigma_wm).

    Trained strictly on REAL k-step MacroTransitions from replay.
    Ensemble disagreement across members provides a calibrated, differentiable World-Model
    Curiosity signal sigma_WM(z_tau, Delta z_tau).
    """

    def __init__(
        self,
        d_z: int,
        *,
        num_members: int = 3,
        hidden_dim: int = 128,
        r_max: float = 8.0,
    ):
        super().__init__()
        self.d_z = int(d_z)
        self.num_members = max(2, int(num_members))
        self.r_max = float(r_max)

        in_dim = 2 * self.d_z  # [z_tau, dz_tau / r_scale]
        self.trunks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                )
                for _ in range(self.num_members)
            ]
        )
        self.dz_heads = nn.ModuleList([nn.Linear(hidden_dim, self.d_z) for _ in range(self.num_members)])
        self.rew_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(self.num_members)])
        self.cont_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(self.num_members)])

        for h in self.dz_heads:
            nn.init.normal_(h.weight, std=0.02)
            nn.init.zeros_(h.bias)
        for h in self.rew_heads:
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    def _featurize(self, z_tau: torch.Tensor, dz_tau: torch.Tensor) -> torch.Tensor:
        r_scale = max(float(self.r_max), 1e-3)
        return torch.cat([z_tau, dz_tau / r_scale], dim=-1)

    def forward_all(
        self, z_tau: torch.Tensor, dz_tau: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return per-member predictions:
        z_next_all:     [..., E, d_z]
        r_macro_all:    [..., E]
        c_logits_all:   [..., E]
        """
        x = self._featurize(z_tau, dz_tau)
        z_preds, r_preds, c_logits = [], [], []
        for trunk, dz_h, r_h, c_h in zip(self.trunks, self.dz_heads, self.rew_heads, self.cont_heads):
            h = trunk(x)
            z_preds.append(z_tau + dz_h(h))
            r_preds.append(r_h(h).squeeze(-1))
            c_logits.append(c_h(h).squeeze(-1))
        return (
            torch.stack(z_preds, dim=-2),
            torch.stack(r_preds, dim=-1),
            torch.stack(c_logits, dim=-1),
        )

    def predict(
        self, z_tau: torch.Tensor, dz_tau: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ensemble-mean `(z_next, r_macro, c_macro, sigma_wm)` (all differentiable w.r.t. z_tau & dz_tau)."""
        z_all, r_all, c_logits_all = self.forward_all(z_tau, dz_tau)
        z_next = z_all.mean(dim=-2)
        r_macro = r_all.mean(dim=-1)
        c_macro = torch.sigmoid(c_logits_all).mean(dim=-1)
        # Differentiable World-Model Curiosity: RMS latent disagreement + reward spread across members
        z_var = z_all.var(dim=-2, unbiased=False).sum(dim=-1)  # [...]
        sigma_wm = torch.sqrt(z_var + 1e-6)
        return z_next, r_macro, c_macro, sigma_wm

    def loss(
        self,
        z_tau: torch.Tensor,
        dz_tau: torch.Tensor,
        z_next_tgt: torch.Tensor,
        r_k_tgt: torch.Tensor,
        done_tgt: torch.Tensor,
        *,
        huber_delta: float = 10.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Train ensemble strictly on REAL k-step MacroTransitions."""
        z_all, r_all, c_logits_all = self.forward_all(z_tau, dz_tau)
        cont_tgt = (1.0 - done_tgt).unsqueeze(-1).expand_as(c_logits_all)

        l_z = F.mse_loss(z_all, z_next_tgt.unsqueeze(-2).expand_as(z_all))
        l_r = F.huber_loss(r_all, r_k_tgt.unsqueeze(-1).expand_as(r_all), delta=float(huber_delta))
        l_c = F.binary_cross_entropy_with_logits(c_logits_all, cont_tgt)
        total = l_z + 0.25 * l_r + 0.5 * l_c

        with torch.no_grad():
            z_mean = z_all.mean(dim=-2)
            r_mean = r_all.mean(dim=-1)
            z_err_l2 = torch.linalg.vector_norm(z_mean - z_next_tgt, ord=2, dim=-1).mean()
            step_norm = torch.linalg.vector_norm(z_next_tgt - z_tau, ord=2, dim=-1).mean().clamp(min=1e-3)
            r_mae = (r_mean - r_k_tgt).abs().mean()
            r_scale = torch.maximum(r_k_tgt.std(unbiased=False), r_k_tgt.abs().mean()).clamp(min=1.0)
            sig_wm = torch.sqrt(z_all.var(dim=-2, unbiased=False).sum(dim=-1) + 1e-6).mean()
            stats = {
                "jumpy_loss": float(total.item()),
                "jumpy_z_mse": float(l_z.item()),
                "jumpy_z_l2": float(z_err_l2.item()),
                "jumpy_z_rel_err": float((z_err_l2 / step_norm).item()),
                "jumpy_r_mae": float(r_mae.item()),
                "jumpy_r_rel_err": float((r_mae / r_scale).item()),
                "jumpy_c_bce": float(l_c.item()),
                "jumpy_sigma_wm": float(sig_wm.item()),
            }
        return total, stats


# ---------------------------------------------------------------------------
# Idea 2: Short Critic-Bootstrapped Macro Strategy Rehearsal (Jumpy & Micro)
# ---------------------------------------------------------------------------


def rehearse_strategies_jumpy(
    theta_s: torch.Tensor,
    strategy_spec,
    jumpy: JumpyMacroPredictor,
    critic: Phase1StrategyCriticEnsemble,
    z0: torch.Tensor,
    *,
    horizon: int = 2,
    macro_k: int = 8,
    r_k: float = 4.0,
    gamma: float = 0.99,
) -> dict[str, torch.Tensor]:
    """Unroll B strategies over H jumpy macro steps from M start states z0, bootstrapped by Critic Q.

    Args:
        theta_s: [B, P] strategy weight vectors (differentiable w.r.t. A_phi)
        z0:      [M, d_z] or [B, M, d_z] start states (replay + crash-rewound states)
        horizon: number of imagined macro steps H >= 1

    Returns dict of:
        g_hat:       [B, M] Critic-bootstrapped H-step macro return
        sigma_q:     [B, M] Critic epistemic uncertainty at bootstrap state (or z0)
        z_traj:      [B, H, M, d_z] imagined latent state trajectory z_hat_{1..H}
        dz0:         [B, M, d_z] initial strategy command at z0
        sigma_wm:    [B, M] mean World-Model Curiosity across the H macro steps
    """
    B = theta_s.shape[0]
    if z0.ndim == 2:
        z_cur = z0.unsqueeze(0).expand(B, -1, -1)  # [B, M, d_z]
    else:
        z_cur = z0
    H = max(1, int(horizon))
    gamma_k = float(gamma) ** int(macro_k)

    # Freeze jumpy & critic params during rehearsal backward pass
    j_req = [p.requires_grad for p in jumpy.parameters()]
    c_req = [p.requires_grad for p in critic.parameters()]
    for p in jumpy.parameters():
        p.requires_grad_(False)
    for p in critic.parameters():
        p.requires_grad_(False)

    try:
        g_acc = torch.zeros(z_cur.shape[:2], device=z_cur.device, dtype=z_cur.dtype)
        disc_alive = torch.ones(z_cur.shape[:2], device=z_cur.device, dtype=z_cur.dtype)
        wm_unc_acc = torch.zeros_like(g_acc)
        z_traj_list: list[torch.Tensor] = []
        dz0_out = None

        for h in range(H):
            dz_h, _ = batched_strategy_dist(theta_s, strategy_spec, z_cur, r_k=r_k)
            if h == 0:
                dz0_out = dz_h
            z_next, r_h, c_h, sig_wm_h = jumpy.predict(z_cur, dz_h)
            g_acc = g_acc + disc_alive * r_h
            wm_unc_acc = wm_unc_acc + sig_wm_h
            disc_alive = disc_alive * (gamma_k * c_h.clamp(0.0, 1.0))
            z_traj_list.append(z_next)
            z_cur = z_next

        # Critic bootstrap at terminal imagined state z_H
        dz_term, _ = batched_strategy_dist(theta_s, strategy_spec, z_cur, r_k=r_k)
        q_term, sigma_q_term = critic.forward_mean_std(theta_s, z_cur, dz_term, use_target=False)
        g_hat = g_acc + disc_alive * q_term
    finally:
        for p, r in zip(jumpy.parameters(), j_req):
            p.requires_grad_(r)
        for p, r in zip(critic.parameters(), c_req):
            p.requires_grad_(r)

    return {
        "g_hat": g_hat,                              # [B, M]
        "sigma_q": sigma_q_term,                     # [B, M]
        "z_traj": torch.stack(z_traj_list, dim=1),   # [B, H, M, d_z]
        "dz0": dz0_out,                              # [B, M, d_z]
        "sigma_wm": wm_unc_acc / float(H),           # [B, M]
    }


@torch.no_grad()
def rehearse_strategies_micro(
    theta_s: torch.Tensor,
    strategy_spec,
    wm,
    skill: SkillController,
    critic: Phase1StrategyCriticEnsemble,
    e0: torch.Tensor,
    h0: torch.Tensor,
    z0: torch.Tensor,
    *,
    horizon_macro: int = 1,
    macro_k: int = 8,
    r_k: float = 4.0,
    gamma: float = 0.99,
) -> dict[str, torch.Tensor]:
    """Micro-step MoP-JEPA rehearsal (runs Strategy S + Skill pi_theta directly inside MoP-JEPA).

    Useful for candidate screening or verifying JumpyMacroPredictor fidelity.
    Args:
        theta_s: [B, P]
        e0, h0, z0: [M, d_e/d_h/d_z] real warmed-up prefix states
    """
    B = theta_s.shape[0]
    M = z0.shape[0]
    H_m = max(1, int(horizon_macro))
    device, dtype = z0.device, z0.dtype

    e_cur = e0.unsqueeze(0).expand(B, M, -1).reshape(B * M, -1)
    h_cur = h0.unsqueeze(0).expand(B, M, -1).reshape(B * M, -1)
    z_cur = z0.unsqueeze(0).expand(B, M, -1).reshape(B * M, -1)

    g_acc = torch.zeros(B * M, device=device, dtype=dtype)
    disc_alive = torch.ones(B * M, device=device, dtype=dtype)
    wm_unc_acc = torch.zeros(B * M, device=device, dtype=dtype)
    z_traj_list: list[torch.Tensor] = []
    dz0_out = None
    total_micro = H_m * int(macro_k)

    for hm in range(H_m):
        z_bm = z_cur.view(B, M, -1)
        mu_bm, sig_bm = batched_strategy_dist(
            theta_s, strategy_spec, z_bm, r_k=r_k, shared_eps=True
        )
        # For legacy diagonal-Gaussian specs (sig_bm > 0), add CRN shared noise; for noise-injected S(z, eps), sig_bm == 0
        if int(strategy_spec.layer_dims[0]) == int(z_bm.shape[-1]):
            eps_crn = torch.randn(1, M, z_bm.shape[-1], device=device, dtype=dtype).expand(B, M, -1)
            dz_bm = mu_bm + sig_bm * eps_crn
        else:
            dz_bm = mu_bm
        if hm == 0:
            dz0_out = dz_bm
        z_cmd = (z_bm + dz_bm).reshape(B * M, -1)

        for _ in range(int(macro_k)):
            a_out = skill.act(z_cur, z_cmd, deterministic=True)
            if skill.action_type == "discrete":
                a_vec = F.one_hot(a_out, num_classes=skill.action_dim).to(dtype)
            else:
                a_vec = a_out
            e_cur, h_cur, z_cur, r_hat, c_hat, wm_unc = wm.imagine_step_full(
                e_cur, h_cur, z_cur, a_vec, mode_sampling="soft", detach_gru_action=True
            )
            g_acc = g_acc + disc_alive * r_hat
            wm_unc_acc = wm_unc_acc + wm_unc
            disc_alive = disc_alive * (float(gamma) * c_hat.clamp(0.0, 1.0))

        z_traj_list.append(z_cur.view(B, M, -1))

    z_term = z_cur.view(B, M, -1)
    if getattr(critic, "use_dz", True):
        mu_term, sig_term = batched_strategy_dist(
            theta_s, strategy_spec, z_term, r_k=r_k, shared_eps=True
        )
        dz_term = mu_term + sig_term * torch.randn_like(mu_term)
    else:
        dz_term = None
    q_term, sigma_q_term = critic.forward_mean_std(theta_s, z_term, dz_term, use_target=False)
    g_hat = g_acc.view(B, M) + disc_alive.view(B, M) * q_term

    return {
        "g_hat": g_hat,
        "sigma_q": sigma_q_term,
        "z_traj": torch.stack(z_traj_list, dim=1),  # [B, H_m, M, d_z]
        "dz0": dz0_out,
        "sigma_wm": wm_unc_acc.view(B, M) / float(max(1, total_micro)),
    }


def rehearse_strategies_wm_skill(
    theta_s: torch.Tensor,
    strategy_spec,
    wm,
    skill: SkillController,
    critic: Phase1StrategyCriticEnsemble,
    e0: torch.Tensor,
    h0: torch.Tensor,
    z0: torch.Tensor,
    *,
    horizon_macro: int = 4,
    macro_k: int = 1,
    r_k: float = 4.0,
    gamma: float = 1.0,
    discrete_temp: float = 1.0,
    stochastic: bool = True,
    direct_critic_weight: float = 1.0,
    imag_lambda: float = 1.0,
    tau0: torch.Tensor | None = None,
    dt_norm: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Differentiable closed-loop MoP-JEPA rehearsal: Stochastic Strategy S(z, eps) -> Deterministic Skill -> MoP-JEPA -> V.

    Uses Common Random Numbers (CRN: `shared_eps=True`) across the B strategies in the batch so
    each strategy experiences fresh stochasticity across steps/states while identical strategies
    cannot cheat trajectory diversity by amplifying noise.

    - `direct_critic_weight`: scales direct weight-graph gradient `dV(theta_S, z)/dtheta_S`
      (0.0 = pure Generalized Policy Iteration `V(sg(theta_S), z_h)` eliminating adversarial
      weight-space hacking; 1.0 = full direct + physics gradient).
    - `imag_lambda`: TD(lambda) mixing across imagined steps `h=1..H` (1.0 = terminal bootstrap only).
    - `tau0`, `dt_norm`: anchor normalized episode time `[M]` and per-micro-step increment `1/T_max`
      for exact deterministic time advancement into a time-aware Critic `V(theta_S, z, tau)`.
    """
    B = theta_s.shape[0]
    M = z0.shape[0]
    H_m = max(1, int(horizon_macro))
    device, dtype = z0.device, z0.dtype
    is_noise_injected = int(strategy_spec.layer_dims[0]) > int(z0.shape[-1])
    use_time = bool(getattr(critic, "use_time", False))
    dt_step = max(0.0, float(dt_norm))

    wm_req = [p.requires_grad for p in wm.parameters()]
    sk_req = [p.requires_grad for p in skill.parameters()]
    cr_req = [p.requires_grad for p in critic.parameters()]
    for p in wm.parameters():
        p.requires_grad_(False)
    for p in skill.parameters():
        p.requires_grad_(False)
    for p in critic.parameters():
        p.requires_grad_(False)

    try:
        e_cur = e0.unsqueeze(0).expand(B, M, -1).reshape(B * M, -1)
        h_cur = h0.unsqueeze(0).expand(B, M, -1).reshape(B * M, -1)
        z_cur = z0.unsqueeze(0).expand(B, M, -1).reshape(B * M, -1)
        if tau0 is not None:
            tau_cur = tau0.to(device=device, dtype=dtype).unsqueeze(0).expand(B, M).reshape(B * M)
        else:
            tau_cur = torch.zeros(B * M, device=device, dtype=dtype)

        g_acc = torch.zeros(B * M, device=device, dtype=dtype)
        disc_alive = torch.ones(B * M, device=device, dtype=dtype)
        wm_unc_acc = torch.zeros(B * M, device=device, dtype=dtype)
        z_traj_list: list[torch.Tensor] = []
        tau_traj_list: list[torch.Tensor] = []
        r_macro_list: list[torch.Tensor] = []
        c_macro_list: list[torch.Tensor] = []
        dz0_out = None
        total_micro = H_m * max(1, int(macro_k))

        for hm in range(H_m):
            z_bm = z_cur.view(B, M, -1)
            mu_bm, sig_bm = batched_strategy_dist(
                theta_s,
                strategy_spec,
                z_bm,
                r_k=r_k,
                shared_eps=True,
                deterministic=(not stochastic),
            )
            if (not is_noise_injected) and stochastic:
                eps_crn = torch.randn(1, M, z_bm.shape[-1], device=device, dtype=dtype).expand(B, M, -1)
                dz_bm = mu_bm + sig_bm * eps_crn
            else:
                dz_bm = mu_bm
            if hm == 0:
                dz0_out = dz_bm
            z_cmd = (z_bm + dz_bm).reshape(B * M, -1)

            r_m = torch.zeros(B * M, device=device, dtype=dtype)
            c_m = torch.ones(B * M, device=device, dtype=dtype)
            for _ in range(max(1, int(macro_k))):
                a_vec = skill.differentiable_action(
                    z_cur, z_cmd, discrete_temp=discrete_temp, stochastic=False
                )
                e_cur, h_cur, z_cur, r_hat, c_hat, wm_unc = wm.imagine_step_full(
                    e_cur, h_cur, z_cur, a_vec, mode_sampling="soft", detach_gru_action=True
                )
                r_m = r_m + c_m * r_hat
                c_step = float(gamma) * c_hat.clamp(0.0, 1.0)
                if dt_step > 0.0:
                    tau_cur = (tau_cur + dt_step).clamp(0.0, 1.0)
                    c_step = c_step * (tau_cur < 1.0 - 1e-6).to(dtype)
                c_m = c_m * c_step
                g_acc = g_acc + disc_alive * r_hat
                wm_unc_acc = wm_unc_acc + wm_unc
                disc_alive = disc_alive * c_step

            z_traj_list.append(z_cur.view(B, M, -1))
            tau_traj_list.append(tau_cur.view(B, M))
            r_macro_list.append(r_m.view(B, M))
            c_macro_list.append(c_m.view(B, M))

        dw = float(direct_critic_weight)
        if dw <= 0.0:
            th_v = theta_s.detach()
        elif dw >= 1.0:
            th_v = theta_s
        else:
            th_v = theta_s.detach() + dw * (theta_s - theta_s.detach())

        z_traj_stack = torch.stack(z_traj_list, dim=1)  # [B, H_m, M, d_z]
        tau_traj_stack = torch.stack(tau_traj_list, dim=1) if use_time else None  # [B, H_m, M]
        lam = float(imag_lambda)
        if lam < 1.0 and H_m > 1 and not getattr(critic, "use_dz", True):
            readouts = [net.encode_strategy(th_v) for net in critic.members]
            z_all = z_traj_stack.reshape(B, H_m * M, -1)
            tau_all = tau_traj_stack.reshape(B, H_m * M) if tau_traj_stack is not None else None
            q_all = critic.forward_from_readouts(readouts, z_all, None, tau=tau_all, use_target=False)  # [B, H_m*M, E]
            v_all = q_all.mean(dim=-1).view(B, H_m, M)
            sig_all = torch.sqrt(q_all.var(dim=-1, unbiased=False) + 1e-6).view(B, H_m, M)
            g_lam = v_all[:, -1]
            for hm in reversed(range(H_m)):
                nxt = v_all[:, hm] if hm == H_m - 1 else ((1.0 - lam) * v_all[:, hm] + lam * g_lam)
                g_lam = r_macro_list[hm] + c_macro_list[hm] * nxt
            g_hat = g_lam
            sigma_q_term = sig_all.mean(dim=1)
        else:
            z_term = z_cur.view(B, M, -1)
            tau_term = tau_cur.view(B, M) if use_time else None
            if getattr(critic, "use_dz", True):
                mu_term, sig_term = batched_strategy_dist(
                    theta_s,
                    strategy_spec,
                    z_term,
                    r_k=r_k,
                    shared_eps=True,
                    deterministic=(not stochastic),
                )
                dz_term = (mu_term + sig_term * torch.randn_like(mu_term)) if (not is_noise_injected and stochastic) else mu_term
            else:
                dz_term = None
            q_term, sigma_q_term = critic.forward_mean_std(th_v, z_term, dz_term, tau=tau_term, use_target=False)
            g_hat = g_acc.view(B, M) + disc_alive.view(B, M) * q_term
    finally:
        for p, r in zip(wm.parameters(), wm_req):
            p.requires_grad_(r)
        for p, r in zip(skill.parameters(), sk_req):
            p.requires_grad_(r)
        for p, r in zip(critic.parameters(), cr_req):
            p.requires_grad_(r)

    return {
        "g_hat": g_hat,
        "r_imag": g_acc.view(B, M),
        "sigma_q": sigma_q_term,
        "z_traj": z_traj_stack,  # [B, H_m, M, d_z]
        "dz0": dz0_out,
        "sigma_wm": wm_unc_acc.view(B, M) / float(max(1, total_micro)),
    }


# ---------------------------------------------------------------------------
# Idea 5: Trajectory-Level Diversity (Strictly Behavioral State-Trajectory Space)
# ---------------------------------------------------------------------------


def compute_trajectory_diversity(
    z_traj_batch: torch.Tensor,
    elite_z_traj: torch.Tensor | None,
    *,
    r_k: float = 4.0,
) -> torch.Tensor:
    """Measure novel-basin behavioral divergence over short imagined state trajectories z_hat_{1:H}.

    Strictly invariant to raw strategy weight permutations (cannot cheat via neuron swaps).
    Args:
        z_traj_batch: [B, H, M, d_z]
        elite_z_traj: [E, H, M, d_z] or None

    Returns:
        div_score: [B] bounded behavioral trajectory diversity in [0, 1]
    """
    B, H, M, _ = z_traj_batch.shape
    scale = max(float(r_k) * (float(H) ** 0.5), 1e-3)

    if elite_z_traj is not None and elite_z_traj.shape[0] > 0:
        # diff: [B, E, H, M, d_z]
        diff = z_traj_batch.unsqueeze(1) - elite_z_traj.unsqueeze(0).detach()
        # Mean L2 state distance across H steps and M start states
        per_step_l2 = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-6)  # [B, E, H, M]
        dist_to_elites = per_step_l2.mean(dim=(-1, -2))  # [B, E]
        min_elite_dist = dist_to_elites.min(dim=-1).values  # [B]
        elite_term = torch.tanh(min_elite_dist / scale)
    else:
        elite_term = torch.zeros(B, device=z_traj_batch.device, dtype=z_traj_batch.dtype)

    if B >= 2:
        diff_p = z_traj_batch.unsqueeze(1) - z_traj_batch.unsqueeze(0).detach()  # [B, B, H, M, d_z]
        dist_p = torch.sqrt(diff_p.pow(2).sum(dim=-1) + 1e-6).mean(dim=(-1, -2))  # [B, B]
        eye = torch.eye(B, device=z_traj_batch.device, dtype=torch.bool)
        dist_p = dist_p.masked_fill(eye, 1e9)
        nearest_peer = dist_p.min(dim=-1).values
        peer_term = torch.tanh(nearest_peer / scale)
    else:
        peer_term = torch.zeros(B, device=z_traj_batch.device, dtype=z_traj_batch.dtype)

    if elite_z_traj is not None and elite_z_traj.shape[0] > 0:
        return 0.7 * elite_term + 0.3 * peer_term
    return peer_term


def compute_within_profile_trajectory_diversity(
    z_traj_batch: torch.Tensor,
    dial_ids: torch.Tensor,
    *,
    r_k: float = 4.0,
) -> torch.Tensor:
    """Within-dial peer repulsion over realized imagined trajectories `z_traj_batch [B, H, M, d_z]`."""
    B, H, _, _ = z_traj_batch.shape
    if B < 2:
        return torch.zeros(B, device=z_traj_batch.device, dtype=z_traj_batch.dtype)
    scale = max(float(r_k) * (float(H) ** 0.5), 1e-3)
    diff_p = z_traj_batch.unsqueeze(1) - z_traj_batch.unsqueeze(0).detach()  # [B, B, H, M, d_z]
    dist_p = torch.sqrt(diff_p.pow(2).sum(dim=-1) + 1e-6).mean(dim=(-1, -2))  # [B, B]
    same_dial = dial_ids.unsqueeze(1) == dial_ids.unsqueeze(0)
    eye = torch.eye(B, device=z_traj_batch.device, dtype=torch.bool)
    valid_peer = same_dial & (~eye)
    has_peer = valid_peer.any(dim=-1)
    masked = dist_p.masked_fill(~valid_peer, 1e9)
    nearest = masked.min(dim=-1).values
    peer_div = torch.tanh(nearest / scale)
    return torch.where(has_peer, peer_div, torch.zeros_like(peer_div))


def compute_architect_wm_rehearsal_loss(
    architect: StrategyArchitect,
    wm,
    skill: SkillController,
    critic: Phase1StrategyCriticEnsemble,
    feasibility: FeasibilityEnsemble,
    e0: torch.Tensor,
    h0: torch.Tensor,
    z0: torch.Tensor,
    *,
    elite_params: torch.Tensor | None = None,
    batch_per_profile: int = 3,
    horizon: int = 4,
    macro_k: int = 1,
    r_k: float = 4.0,
    gamma: float = 1.0,
    sigma_q_clip: float = 50.0,
    skill_weight_scale: float = 0.5,
    div_weight_scale: float = 0.6,
    wm_curiosity_scale: float = 0.0,
    discrete_temp: float = 1.0,
    direct_critic_weight: float = 1.0,
    imag_lambda: float = 1.0,
    continuous_dials: bool = False,
    div_mult_max: float = 5.0,
    tau0: torch.Tensor | None = None,
    dt_norm: float = 0.0,
    profiles: Sequence[DialProfile] = DIAL_PROFILES,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Train Strategy Architect A_phi via differentiable closed-loop (S -> Skill -> MoP-JEPA -> Q) rollouts.

    Because every commanded Delta z passes through frozen SkillController and frozen MoP-JEPA,
    reachability is enforced by construction (zero 48D realism hack) and trajectory diversity over
    `z_traj` is strictly uncheatable.
    """
    device = z0.device
    M = z0.shape[0]
    if continuous_dials:
        B = max(4, int(batch_per_profile) * max(1, len(profiles)))
        xi = torch.randn(B, architect.seed_dim, device=device, dtype=z0.dtype)
        dial_vecs = sample_continuous_dials(B, exploit_frac=0.25, device=device, dtype=z0.dtype)
        dial_ids = None
        profile_objs: list[DialProfile] = []
        theta_s = architect(xi, dial_vecs)  # [B, P]
    else:
        dial_list: list[int] = []
        profile_objs = []
        for prof in profiles:
            for _ in range(int(batch_per_profile)):
                dial_list.append(prof.index)
                profile_objs.append(prof)
        B = len(dial_list)
        xi = torch.randn(B, architect.seed_dim, device=device, dtype=z0.dtype)
        dial_ids = torch.tensor(dial_list, device=device, dtype=torch.long)
        dial_vecs = None
        theta_s = architect(xi, dial_ids)  # [B, P]

    reh = rehearse_strategies_wm_skill(
        theta_s,
        architect.graph_spec,
        wm,
        skill,
        critic,
        e0,
        h0,
        z0,
        horizon_macro=horizon,
        macro_k=macro_k,
        r_k=r_k,
        gamma=gamma,
        discrete_temp=discrete_temp,
        direct_critic_weight=direct_critic_weight,
        imag_lambda=imag_lambda,
        tau0=tau0,
        dt_norm=dt_norm,
    )

    g_hat_b = reh["g_hat"].mean(dim=-1)  # [B]
    sigma_q_b = torch.clamp(reh["sigma_q"].mean(dim=-1), 0.0, float(sigma_q_clip))  # [B]
    sigma_wm_b = reh["sigma_wm"].mean(dim=-1)  # [B]
    dz0 = reh["dz0"]  # [B, M, d_z]
    z_traj = reh["z_traj"]  # [B, H, M, d_z]
    z_exp = z0.unsqueeze(0).expand(B, M, -1)

    # Freeze Feasibility Ensemble while backpropagating into A_phi
    feas_req = [p.requires_grad for p in feasibility.parameters()]
    for p in feasibility.parameters():
        p.requires_grad_(False)
    try:
        mu_skill, sigma_skill = feasibility.predict_mean_std(z_exp, z_exp + dz0)
    finally:
        for p, r in zip(feasibility.parameters(), feas_req):
            p.requires_grad_(r)

    mu_skill_b = mu_skill.mean(dim=-1)
    sigma_skill_b = sigma_skill.mean(dim=-1)

    # Combine imagined trajectory diversity with deterministic-core S(z0, 0) directional diversity
    # (centered by zero-action WM drift so zero gradient ever leaks into W_eps and discrete softmax
    # saturation cannot starve exploration profiles of diversity signal).
    dz0_det, _ = batched_strategy_dist(
        theta_s, architect.graph_spec, z_exp, r_k=r_k, deterministic=True
    )
    with torch.no_grad():
        dz_drift = compute_wm_zero_action_drift(z0, wm, e0, h0, macro_k=macro_k)
        q_scale = torch.maximum(
            g_hat_b.std(unbiased=False),
            0.1 * g_hat_b.abs().mean(),
        ).clamp(min=1.0)
        if elite_params is not None and elite_params.shape[0] > 0:
            ep_dev = elite_params.to(device)
            ref_reh = rehearse_strategies_micro(
                ep_dev,
                architect.graph_spec,
                wm,
                skill,
                critic,
                e0,
                h0,
                z0,
                horizon_macro=horizon,
                macro_k=macro_k,
                r_k=r_k,
                gamma=gamma,
            )
            ref_z_traj = ref_reh["z_traj"].detach()
            e_z = z0.unsqueeze(0).expand(ep_dev.shape[0], M, -1)
            ref_dz_det, _ = batched_strategy_dist(
                ep_dev, architect.graph_spec, e_z, r_k=r_k, deterministic=True
            )
        elif continuous_dials:
            ref_mask = (dial_vecs[:, 2] < 0.05) & (dial_vecs[:, 0] <= 0.05)
            ref_idx = torch.nonzero(ref_mask, as_tuple=False).squeeze(-1)
            if ref_idx.numel() > 0:
                ref_z_traj = z_traj[ref_idx].detach()
                ref_dz_det = dz0_det[ref_idx].detach()
            else:
                ref_z_traj = None
                ref_dz_det = None
        else:
            ref_idx = [i for i, p in enumerate(profile_objs) if p.name in ("exploit", "safe-feasible")]
            ref_z_traj = z_traj[ref_idx].detach() if ref_idx else None
            ref_dz_det = dz0_det[ref_idx].detach() if ref_idx else None

    r_scale = max(float(r_k), 1e-3)
    div_traj = compute_trajectory_diversity(z_traj, ref_z_traj, r_k=r_scale)
    div_dir = compute_output_space_diversity(dz0_det, ref_dz_det, r_k=r_scale, dz_drift=dz_drift)
    div_b = 0.5 * div_traj + 0.5 * div_dir

    if continuous_dials:
        beta_vec = dial_vecs[:, 0]
        lam_feas_vec = dial_vecs[:, 1]
        l_skill_vec = lam_feas_vec.abs()
        u_skill_b = torch.where(
            lam_feas_vec >= 0.0,
            -mu_skill_b / r_scale,
            sigma_skill_b / r_scale,
        )
        l_div_vec = dial_vecs[:, 2]
        l_peer_div_vec = torch.zeros_like(l_div_vec)
        peer_div_b = torch.zeros_like(div_b)
        wm_cur_vec = ((beta_vec > 0.05) | (l_div_vec > 0.05)).to(z0.dtype)
        # Note: compute_trajectory_diversity / compute_output_space_diversity already blend
        # 0.7 * dist_to_exploit_ref + 0.3 * dist_to_nearest_batch_peer (both detached),
        # weighted smoothly by l_div_vec (and strictly 0.0 at pure exploit where l_div_vec == 0.0).
        div_raw_b = l_div_vec * div_b
    else:
        peer_traj = compute_within_profile_trajectory_diversity(z_traj, dial_ids, r_k=r_scale)
        peer_dir = compute_within_profile_peer_diversity(dz0_det, dial_ids, r_k=r_scale, dz_drift=dz_drift)
        peer_div_b = 0.5 * peer_traj + 0.5 * peer_dir

        beta_vec = torch.tensor([p.beta_q for p in profile_objs], device=device, dtype=z0.dtype)
        l_skill_vec = torch.tensor([p.lambda_skill for p in profile_objs], device=device, dtype=z0.dtype)
        l_div_vec = torch.tensor([p.lambda_div for p in profile_objs], device=device, dtype=z0.dtype)
        l_peer_div_vec = torch.tensor([p.lambda_peer_div for p in profile_objs], device=device, dtype=z0.dtype)
        wm_cur_vec = torch.tensor(
            [1.0 if p.name in ("strategy-explore", "skill-frontier", "novel-basin") else 0.0 for p in profile_objs],
            device=device,
            dtype=z0.dtype,
        )

        u_skill_parts = []
        for i, prof in enumerate(profile_objs):
            if prof.skill_mode == "safe_feasible":
                u_skill_parts.append(-mu_skill_b[i] / r_scale)
            elif prof.skill_mode == "skill_frontier":
                u_skill_parts.append(sigma_skill_b[i] / r_scale)
            else:
                u_skill_parts.append(torch.zeros((), device=device, dtype=z0.dtype))
        u_skill_b = torch.stack(u_skill_parts, dim=0)
        div_raw_b = l_div_vec * div_b + l_peer_div_vec * peer_div_b

    wm_cur_term = torch.tanh(sigma_wm_b / r_scale)

    # Exact theta_S-level gradient-norm balancing so diversity actually prevents hypernetwork
    # mode collapse while capping div_mult to avoid drowning out exploit value gradients.
    div_mult_val = float(q_scale.item())
    if float(div_weight_scale) > 0.0 and float((l_div_vec + l_peer_div_vec).sum().item()) > 0.0:
        g_q_th = torch.autograd.grad(-g_hat_b.mean(), theta_s, retain_graph=True, allow_unused=True)[0]
        g_d_th = torch.autograd.grad(-div_raw_b.mean(), theta_s, retain_graph=True, allow_unused=True)[0]
        if g_q_th is not None and g_d_th is not None:
            gq_n = float(g_q_th.detach().norm().item())
            gd_floor = 0.05 / math.sqrt(float(max(1, B)))
            gd_n = max(float(g_d_th.detach().norm().item()), gd_floor)
            cap_mult = max(1.0, float(div_mult_max))
            div_mult_val = max(float(q_scale.item()), min(gq_n / gd_n, cap_mult * float(q_scale.item())))

    j_per_sample = (
        g_hat_b
        + beta_vec * sigma_q_b
        + l_skill_vec * float(skill_weight_scale) * q_scale * u_skill_b
        + float(div_weight_scale) * div_mult_val * div_raw_b
        + wm_cur_vec * float(wm_curiosity_scale) * q_scale * wm_cur_term
    )
    loss = -j_per_sample.mean()

    with torch.no_grad():
        stats = {
            "arch_loss": float(loss.item()),
            "arch_J": float(j_per_sample.mean().item()),
            "arch_q_mean": float(g_hat_b.mean().item()),
            "arch_r_imag": float(reh["r_imag"].mean().item()),
            "arch_q_scale": float(q_scale.item()),
            "arch_div_mult": float(div_mult_val),
            "arch_sigma_q": float(sigma_q_b.mean().item()),
            "arch_sigma_wm": float(sigma_wm_b.mean().item()),
            "arch_mu_skill": float(mu_skill_b.mean().item()),
            "arch_sigma_skill": float(sigma_skill_b.mean().item()),
            "arch_div": float(div_b.mean().item()),
            "arch_peer_div": float(peer_div_b.mean().item()),
            "arch_realism_err": 0.0,
        }
    return loss, stats


# ---------------------------------------------------------------------------
# Ideas 2, 4, 5, 6, 7 Unified: Architect Rehearsal Objective & Candidate Screening
# ---------------------------------------------------------------------------


def compute_architect_rehearsal_loss(
    architect: StrategyArchitect,
    jumpy: JumpyMacroPredictor,
    critic: Phase1StrategyCriticEnsemble,
    feasibility: FeasibilityEnsemble,
    z_states: torch.Tensor,
    *,
    elite_params: torch.Tensor | None = None,
    batch_per_profile: int = 2,
    horizon: int = 2,
    macro_k: int = 8,
    r_k: float = 4.0,
    gamma: float = 0.99,
    sigma_q_clip: float = 50.0,
    skill_weight_scale: float = 0.5,
    div_weight_scale: float = 1.5,
    wm_curiosity_scale: float = 0.3,
    use_traj_diversity: bool = True,
    profiles: Sequence[DialProfile] = DIAL_PROFILES,
    wm=None,
    skill=None,
    anchor_e: torch.Tensor | None = None,
    anchor_h: torch.Tensor | None = None,
    anchor_dz_real: torch.Tensor | None = None,
    realism_weight_scale: float = 0.0,
    realism_action_samples: int = 8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Train Strategy Architect A_phi via multi-step Critic-bootstrapped Jumpy Rehearsal,
    Trajectory-Level Diversity, and World-Model Curiosity (sigma_WM)."""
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

    theta_s = architect(xi, dial_ids)  # [B, P]
    reh = rehearse_strategies_jumpy(
        theta_s,
        architect.graph_spec,
        jumpy,
        critic,
        z_states,
        horizon=horizon,
        macro_k=macro_k,
        r_k=r_k,
        gamma=gamma,
    )

    g_hat_b = reh["g_hat"].mean(dim=-1)  # [B]
    sigma_q_b = torch.clamp(reh["sigma_q"].mean(dim=-1), 0.0, float(sigma_q_clip))  # [B]
    sigma_wm_b = reh["sigma_wm"].mean(dim=-1)  # [B]
    dz0 = reh["dz0"]  # [B, M, d_z]
    z_exp = z_states.unsqueeze(0).expand(B, M, -1)

    # Freeze Feasibility Ensemble while backpropagating into A_phi
    feas_req = [p.requires_grad for p in feasibility.parameters()]
    for p in feasibility.parameters():
        p.requires_grad_(False)
    try:
        mu_skill, sigma_skill = feasibility.predict_mean_std(z_exp, z_exp + dz0)
    finally:
        for p, r in zip(feasibility.parameters(), feas_req):
            p.requires_grad_(r)

    mu_skill_b = mu_skill.mean(dim=-1)
    sigma_skill_b = sigma_skill.mean(dim=-1)

    with torch.no_grad():
        q_scale = torch.maximum(
            g_hat_b.std(unbiased=False),
            0.1 * g_hat_b.abs().mean(),
        ).clamp(min=1.0)

        ref_z_traj = None
        ref_dz = None
        if elite_params is not None and elite_params.shape[0] > 0:
            ep_dev = elite_params.to(device)
            if use_traj_diversity:
                e_cur = z_states.unsqueeze(0).expand(ep_dev.shape[0], M, -1)
                e_list = []
                for _ in range(max(1, int(horizon))):
                    e_dz, _ = batched_strategy_dist(ep_dev, architect.graph_spec, e_cur, r_k=r_k)
                    e_next, _, _, _ = jumpy.predict(e_cur, e_dz)
                    e_list.append(e_next)
                    e_cur = e_next
                ref_z_traj = torch.stack(e_list, dim=1)  # [E, H, M, d_z]
            else:
                e_z = z_states.unsqueeze(0).expand(ep_dev.shape[0], M, -1)
                ref_dz, _ = batched_strategy_dist(ep_dev, architect.graph_spec, e_z, r_k=r_k)
        else:
            ref_idx = [i for i, p in enumerate(profile_objs) if p.name in ("exploit", "safe-feasible")]
            if ref_idx:
                if use_traj_diversity:
                    ref_z_traj = reh["z_traj"][ref_idx].detach()
                else:
                    ref_dz = dz0[ref_idx].detach()

    from phase1_strategy import (
        compute_output_space_diversity,
        compute_within_profile_peer_diversity,
        compute_wm_manifold_realism_error,
        compute_wm_zero_action_drift,
    )

    beta_vec = torch.tensor([p.beta_q for p in profile_objs], device=device, dtype=z_states.dtype)
    l_skill_vec = torch.tensor([p.lambda_skill for p in profile_objs], device=device, dtype=z_states.dtype)
    l_div_vec = torch.tensor([p.lambda_div for p in profile_objs], device=device, dtype=z_states.dtype)
    l_peer_div_vec = torch.tensor([p.lambda_peer_div for p in profile_objs], device=device, dtype=z_states.dtype)
    # World-Model Curiosity (sigma_WM) activates on exploratory profiles (strategy-explore, skill-frontier, novel-basin)
    wm_cur_vec = torch.tensor(
        [1.0 if p.name in ("strategy-explore", "skill-frontier", "novel-basin") else 0.0 for p in profile_objs],
        device=device,
        dtype=z_states.dtype,
    )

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

    # Smoothly bounded curiosity bonus in [0, 1] * q_scale
    wm_cur_term = torch.tanh(sigma_wm_b / r_scale)

    real_mult_val = float(q_scale.item())
    div_mult_val = float(q_scale.item())
    has_wm_anchors = wm is not None and anchor_e is not None and anchor_h is not None
    use_realism = float(realism_weight_scale) > 0.0 and has_wm_anchors
    dz_drift: torch.Tensor | None = None
    if use_realism:
        realism_err_b, dz_drift = compute_wm_manifold_realism_error(
            dz0,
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
        )
    else:
        realism_err_b = torch.zeros(B, device=device, dtype=z_states.dtype)
        if has_wm_anchors:
            dz_drift = compute_wm_zero_action_drift(
                z_states, wm, anchor_e, anchor_h, macro_k=macro_k
            )

    if use_traj_diversity:
        div_b = compute_trajectory_diversity(reh["z_traj"], ref_z_traj, r_k=r_k)
    else:
        div_b = compute_output_space_diversity(dz0, ref_dz, r_k=r_k, dz_drift=dz_drift)
    peer_div_b = compute_within_profile_peer_diversity(dz0, dial_ids, r_k=r_k, dz_drift=dz_drift)
    div_raw_b = l_div_vec * div_b + l_peer_div_vec * peer_div_b

    g_q_dz = torch.autograd.grad(-g_hat_b.mean(), dz0, retain_graph=True, allow_unused=True)[0]
    if g_q_dz is not None:
        gq_n = float(g_q_dz.detach().norm().item())
        if use_realism:
            g_r_dz = torch.autograd.grad(realism_err_b.mean(), dz0, retain_graph=True, allow_unused=True)[0]
            if g_r_dz is not None:
                gr_floor = 0.25 / (math.sqrt(float(B * M)) * r_scale)
                gr_n = max(float(g_r_dz.detach().norm().item()), gr_floor)
                real_mult_val = max(float(q_scale.item()), min(gq_n / gr_n, 50.0 * float(q_scale.item())))
        if float(div_weight_scale) > 0.0 and float((l_div_vec + l_peer_div_vec).sum().item()) > 0.0:
            g_d_dz = torch.autograd.grad(-div_raw_b.mean(), dz0, retain_graph=True, allow_unused=True)[0]
            if g_d_dz is not None:
                gd_floor = 0.05 / (math.sqrt(float(B * M)) * r_scale)
                gd_n = max(float(g_d_dz.detach().norm().item()), gd_floor)
                div_mult_val = max(float(q_scale.item()), min(gq_n / gd_n, 50.0 * float(q_scale.item())))

    j_per_sample = (
        g_hat_b
        + beta_vec * sigma_q_b
        + l_skill_vec * float(skill_weight_scale) * q_scale * u_skill_b
        + float(div_weight_scale) * float(div_mult_val) * div_raw_b
        + wm_cur_vec * float(wm_curiosity_scale) * q_scale * wm_cur_term
        - float(realism_weight_scale) * float(real_mult_val) * realism_err_b
    )
    loss = -j_per_sample.mean()

    with torch.no_grad():
        stats = {
            "arch_loss": float(loss.item()),
            "arch_J": float(j_per_sample.mean().item()),
            "arch_q_mean": float(g_hat_b.mean().item()),
            "arch_q_scale": float(q_scale.item()),
            "arch_sigma_q": float(sigma_q_b.mean().item()),
            "arch_sigma_wm": float(sigma_wm_b.mean().item()),
            "arch_mu_skill": float(mu_skill_b.mean().item()),
            "arch_sigma_skill": float(sigma_skill_b.mean().item()),
            "arch_div": float(div_b.mean().item()),
            "arch_peer_div": float(peer_div_b.mean().item()),
            "arch_realism_err": float(realism_err_b.mean().item()),
            "arch_real_mult": float(real_mult_val),
            "arch_div_mult": float(div_mult_val),
        }
    return loss, stats


@torch.no_grad()
def screen_strategy_candidates(
    architect: StrategyArchitect,
    jumpy: JumpyMacroPredictor,
    critic: Phase1StrategyCriticEnsemble,
    feasibility: FeasibilityEnsemble,
    z_states: torch.Tensor,
    *,
    rollouts_per_profile: int,
    candidate_mult: int = 3,
    elite_params: torch.Tensor | None = None,
    horizon: int = 2,
    macro_k: int = 8,
    r_k: float = 4.0,
    gamma: float = 0.99,
    sigma_q_clip: float = 50.0,
    skill_weight_scale: float = 0.5,
    div_weight_scale: float = 0.5,
    wm_curiosity_scale: float = 0.3,
    use_traj_diversity: bool = True,
    profiles: Sequence[DialProfile] = DIAL_PROFILES,
) -> tuple[torch.Tensor, list[int]]:
    """Idea 2b: Rehearsal-based candidate screening before spending real env rollouts.

    Generates `candidate_mult * rollouts_per_profile` candidates per dial profile, rehearses
    them in frozen `JumpyMacroPredictor` + `Critic`, scores each under its own profile objective,
    and returns the top `rollouts_per_profile` selected strategies per profile.
    """
    device = z_states.device
    k_keep = max(1, int(rollouts_per_profile))
    mult = max(1, int(candidate_mult))
    n_per_prof = k_keep * mult

    cand_dials: list[int] = []
    for prof in profiles:
        cand_dials.extend([prof.index] * n_per_prof)
    cand_params = architect.sample_strategies(cand_dials, device=device)  # [B_all, P]
    if mult == 1:
        return cand_params, cand_dials

    reh = rehearse_strategies_jumpy(
        cand_params,
        architect.graph_spec,
        jumpy,
        critic,
        z_states,
        horizon=horizon,
        macro_k=macro_k,
        r_k=r_k,
        gamma=gamma,
    )
    g_hat_b = reh["g_hat"].mean(dim=-1)
    sigma_q_b = torch.clamp(reh["sigma_q"].mean(dim=-1), 0.0, float(sigma_q_clip))
    sigma_wm_b = reh["sigma_wm"].mean(dim=-1)
    dz0 = reh["dz0"]
    B_all, M, _ = dz0.shape
    z_exp = z_states.unsqueeze(0).expand(B_all, M, -1)
    mu_skill, sigma_skill = feasibility.predict_mean_std(z_exp, z_exp + dz0)
    mu_skill_b = mu_skill.mean(dim=-1)
    sigma_skill_b = sigma_skill.mean(dim=-1)

    q_scale = torch.maximum(g_hat_b.std(unbiased=False), 0.1 * g_hat_b.abs().mean()).clamp(min=1.0)
    r_scale = max(float(r_k), 1e-3)

    ref_z_traj = None
    if elite_params is not None and elite_params.shape[0] > 0 and use_traj_diversity:
        ep_dev = elite_params.to(device)
        e_cur = z_states.unsqueeze(0).expand(ep_dev.shape[0], M, -1)
        e_list = []
        for _ in range(max(1, int(horizon))):
            e_dz, _ = batched_strategy_dist(ep_dev, architect.graph_spec, e_cur, r_k=r_k)
            e_next, _, _, _ = jumpy.predict(e_cur, e_dz)
            e_list.append(e_next)
            e_cur = e_next
        ref_z_traj = torch.stack(e_list, dim=1)
    elif use_traj_diversity:
        ref_idx = [i for i, did in enumerate(cand_dials) if DIAL_PROFILES[did].name in ("exploit", "safe-feasible")]
        if ref_idx:
            ref_z_traj = reh["z_traj"][ref_idx].detach()

    div_b = compute_trajectory_diversity(reh["z_traj"], ref_z_traj, r_k=r_k)

    selected_params: list[torch.Tensor] = []
    selected_dials: list[int] = []
    offset = 0
    for prof in profiles:
        sl = slice(offset, offset + n_per_prof)
        offset += n_per_prof
        score = g_hat_b[sl] + prof.beta_q * sigma_q_b[sl]
        if prof.skill_mode == "safe_feasible":
            score = score - float(skill_weight_scale) * q_scale * (mu_skill_b[sl] / r_scale)
        elif prof.skill_mode == "skill_frontier":
            score = score + float(skill_weight_scale) * q_scale * (sigma_skill_b[sl] / r_scale)
        if prof.lambda_div > 0.0:
            score = score + prof.lambda_div * float(div_weight_scale) * q_scale * div_b[sl]
        if prof.name in ("strategy-explore", "skill-frontier", "novel-basin") and wm_curiosity_scale > 0.0:
            score = score + float(wm_curiosity_scale) * q_scale * torch.tanh(sigma_wm_b[sl] / r_scale)

        top_idx = torch.topk(score, k=k_keep, largest=True).indices
        selected_params.append(cand_params[sl][top_idx])
        selected_dials.extend([prof.index] * k_keep)

    return torch.cat(selected_params, dim=0), selected_dials


# ---------------------------------------------------------------------------
# Idea 3: Critic (Q) Weight Coverage via Varied MLP Imagined Branches
# ---------------------------------------------------------------------------


def compute_critic_weight_coverage_loss(
    critic: Phase1StrategyCriticEnsemble,
    jumpy: JumpyMacroPredictor,
    architect: StrategyArchitect,
    z_start: torch.Tensor,
    *,
    num_strategies: int = 8,
    horizon: int = 2,
    macro_k: int = 8,
    r_k: float = 4.0,
    gamma: float = 0.99,
    elite_params: torch.Tensor | None = None,
    max_row_norm: float = 2.0,
    max_bias: float = 1.0,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Idea 3: Roll out a varied batch of MLPs on short imagined macro branches inside frozen
    `JumpyMacroPredictor` to broaden the set of weight graphs seen during Critic Q training.

    Always mixed alongside REAL replay transitions in `train_phase1.py` (never replaces real data).
    Varied MLP mix: ~1/3 random bounded MLPs, ~1/3 Architect samples, ~1/3 perturbed elites (or random).
    """
    device = z_start.device
    spec = critic.graph_spec
    B = max(2, int(num_strategies))
    H = max(1, int(horizon))
    M0 = z_start.shape[0]

    with torch.no_grad():
        fps: list[torch.Tensor] = []
        n_rand = max(1, B // 3)
        n_arch = max(1, B // 3)
        n_pert = max(0, B - n_rand - n_arch)

        for _ in range(n_rand):
            gain = float(rng.uniform(0.3, 1.3)) if rng is not None else float(torch.empty(()).uniform_(0.3, 1.3).item())
            fps.append(
                sample_random_strategy_params(
                    spec, rng=rng, max_row_norm=max_row_norm, max_bias=max_bias, gain=gain
                ).to(device)
            )

        arch_dials = [int(i % len(DIAL_PROFILES)) for i in range(n_arch)]
        arch_fps = architect.sample_strategies(arch_dials, device=device)
        for i in range(n_arch):
            fps.append(arch_fps[i])

        if n_pert > 0:
            base_pool = (
                elite_params.to(device)
                if (elite_params is not None and elite_params.shape[0] > 0)
                else arch_fps
            )
            for _ in range(n_pert):
                idx = (
                    int(rng.integers(0, base_pool.shape[0]))
                    if rng is not None
                    else int(torch.randint(0, base_pool.shape[0], (1,)).item())
                )
                noise_std = 0.05 if rng is None else float(rng.uniform(0.02, 0.15))
                p_noisy = bound_strategy_weights(
                    base_pool[idx] + noise_std * torch.randn_like(base_pool[idx]),
                    spec,
                    max_row_norm=max_row_norm,
                    max_bias=max_bias,
                )
                fps.append(p_noisy)

        flat_params = torch.stack(fps, dim=0)  # [B, P]

        # Roll out H imagined macro transitions per strategy -> [B, H * M0, ...]
        z_cur = z_start.unsqueeze(0).expand(B, M0, -1)
        z_taus, dz_taus, r_ks, z_nexts, dones = [], [], [], [], []
        for _ in range(H):
            dz_h, _ = batched_strategy_dist(flat_params, spec, z_cur, r_k=r_k)
            z_next_h, r_h, c_h, _ = jumpy.predict(z_cur, dz_h)
            z_taus.append(z_cur)
            dz_taus.append(dz_h)
            r_ks.append(r_h)
            z_nexts.append(z_next_h)
            dones.append((1.0 - c_h).clamp(0.0, 1.0))
            z_cur = z_next_h

        z_tau_b = torch.cat(z_taus, dim=1)        # [B, H*M0, d_z]
        dz_tau_b = torch.cat(dz_taus, dim=1)      # [B, H*M0, d_z]
        r_k_b = torch.cat(r_ks, dim=1)            # [B, H*M0]
        z_next_b = torch.cat(z_nexts, dim=1)      # [B, H*M0, d_z]
        done_b = torch.cat(dones, dim=1)          # [B, H*M0]
        steps_b = torch.full_like(r_k_b, float(macro_k))

    loss, td_stats = critic.td_loss(
        flat_params,
        z_tau_b,
        dz_tau_b,
        r_k_b,
        z_next_b,
        done_b,
        steps_b,
        gamma=gamma,
    )
    stats = {
        "cov_q_loss": float(loss.item()),
        "cov_q_td_mae": td_stats["q_td_mae"],
    }
    return loss, stats
