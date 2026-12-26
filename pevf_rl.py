"""R20 (PeVFA-SAC / TD3 / PPO with Diverse Population) & R21 (Mid-Episode Switching Bootstrap + GPI Distillation).

Model-free reinforcement learning extensions powered directly by the unified state+parameter-conditioned
Graph Transformer critic Q_psi(s, a, theta) / V_psi(s, theta) inside StrategyCriticModel — no RSSM required.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from policy_graph import PolicyGraphSpec
from rssm_world_model import SequenceTrajectoryBuffer, normalize_action_tensor, normalize_obs_tensor
from strategy_critic_model import (
    StrategyCriticEnsemble,
    _apply_policy_activation,
    batched_policy_action_dist,
)


def batched_policy_logits(
    flat_params: torch.Tensor,
    graph_spec: PolicyGraphSpec,
    norm_obs: torch.Tensor,
) -> torch.Tensor:
    """Vectorized differentiable MLP forward pass returning raw output logits [B, M, A].

    Differentiable with respect to BOTH flat_params [B, P] and norm_obs [B, M, D] (or [M, D]).
    """
    node_biases, spatial_blocks = graph_spec.unpack_to_spatial_graph(flat_params)
    b_size = flat_params.shape[0]
    h = norm_obs.unsqueeze(0).expand(b_size, -1, -1) if norm_obs.ndim == 2 else norm_obs
    num_w = len(spatial_blocks)
    skips = getattr(graph_spec, "incoming_skips", None)
    h_cache = [h] if skips else None
    for l_idx, w4 in enumerate(spatial_blocks):
        w = w4.squeeze(-1)  # [B, out, in]
        ls, le = graph_spec.layer_offsets[l_idx + 1]
        bias = node_biases[:, ls:le].unsqueeze(1)  # [B, 1, out]
        h = torch.einsum("boi,bmi->bmo", w, h) + bias
        if l_idx < num_w - 1:
            h = _apply_policy_activation(h, graph_spec.activation)
            if h_cache is not None:
                srcs = skips.get(l_idx + 1)
                if srcs:
                    for s_l in srcs:
                        h = h + h_cache[s_l]
        if h_cache is not None:
            h_cache.append(h)
    return h


def _reduce_q_heads(
    q_all: torch.Tensor,
    lcb_beta: float = 0.5,
    head_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce epistemic head axis (last dim K_tot) to (mean, std, objective) using LCB or Thompson head pick."""
    q_mean = q_all.mean(dim=-1)
    q_std = torch.zeros_like(q_mean) if q_all.shape[-1] <= 1 else torch.sqrt(q_all.var(dim=-1, unbiased=False) + 1e-6)
    if head_indices is not None and q_all.shape[-1] > 1:
        b_idx = torch.arange(q_all.shape[0], device=q_all.device)
        k_idx = head_indices.to(q_all.device).clamp(0, q_all.shape[-1] - 1)
        if q_all.ndim == 3:
            q_obj = q_all[b_idx, :, k_idx]
        elif q_all.ndim == 4:
            q_obj = q_all[b_idx, :, :, k_idx]
        else:
            q_obj = q_all.select(-1, int(k_idx[0].item()))
    else:
        q_obj = q_mean - lcb_beta * q_std if (lcb_beta > 0.0 and q_all.shape[-1] > 1) else q_mean
    return q_mean, q_std, q_obj


def _forward_state_q_from_readouts(
    critic: StrategyCriticEnsemble,
    readouts: list[torch.Tensor],
    norm_obs_3d: torch.Tensor,
    act_dist_3d: torch.Tensor,
    lcb_beta: float = 0.5,
    head_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate unified Q_psi(s, a, theta) reusing precomputed Graph Transformer readouts (zero extra GNN passes)."""
    q_blocks = [
        member.forward_state_v_heads_from_readout(ro, norm_obs_3d, act_dist_3d, target=False)
        for member, ro in zip(critic.critics, readouts)
    ]
    return _reduce_q_heads(torch.cat(q_blocks, dim=-1), lcb_beta=lcb_beta, head_indices=head_indices)


def _forward_discrete_all_q_from_readouts(
    critic: StrategyCriticEnsemble,
    readouts: list[torch.Tensor],
    norm_obs_3d: torch.Tensor,
    lcb_beta: float = 0.5,
    head_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate exact Dueling Q_psi(s, e_a, theta) for all A discrete actions [B, M, A] from cached readouts."""
    q_blocks = [
        member.forward_discrete_all_q_from_readout(ro, norm_obs_3d, target=False)
        for member, ro in zip(critic.critics, readouts)
    ]
    return _reduce_q_heads(torch.cat(q_blocks, dim=-1), lcb_beta=lcb_beta, head_indices=head_indices)


def _forward_state_v_only_with_grad(
    critic: StrategyCriticEnsemble,
    flat_params: torch.Tensor,
    norm_obs_3d: torch.Tensor,
    lcb_beta: float = 0.5,
    head_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate pure Dueling state-policy value stream V_psi(s, theta) [B, M] (pure structural GT gradient, no dQ/da)."""
    v_blocks = []
    for member in critic.critics:
        readout = member.encode_policy(flat_params)
        v_blocks.append(member.forward_state_v_only_from_readout(readout, norm_obs_3d, target=False))
    return _reduce_q_heads(torch.cat(v_blocks, dim=-1), lcb_beta=lcb_beta, head_indices=head_indices)


def _forward_state_q_with_grad_control(
    critic: StrategyCriticEnsemble,
    flat_params: torch.Tensor,
    norm_obs_3d: torch.Tensor,
    act_dist_3d: torch.Tensor,
    lcb_beta: float = 0.5,
    use_param_grad: bool = True,
    head_indices: torch.Tensor | None = None,
    spec: PolicyGraphSpec | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate unified Q_psi(s, a, theta) with optional stop-grad on encode_policy(theta) for R20c ablation.

    Args:
        flat_params: [B, P] policy parameter vectors (requires_grad=True).
        norm_obs_3d: [B, M, D_obs] normalized observations.
        act_dist_3d: [B, M, A] differentiable actions / categorical probs.
        lcb_beta: epistemic LCB coefficient across ensemble heads.
        use_param_grad: True = exact 2-term PBVF gradient (dQ/da * da/dtheta + dQ/dtheta);
                        False = 1-term standard DPG/SAC gradient (stop_grad on GT(theta)).
        head_indices: optional [B] Thompson head indices (if set, picks specific head per actor).
    Returns:
        (q_mean [B, M], q_std [B, M], q_obj [B, M])
    """
    params_for_enc = flat_params if use_param_grad else flat_params.detach()
    readouts = [member.encode_policy(params_for_enc, spec=spec) for member in critic.critics]
    return _forward_state_q_from_readouts(
        critic=critic,
        readouts=readouts,
        norm_obs_3d=norm_obs_3d,
        act_dist_3d=act_dist_3d,
        lcb_beta=lcb_beta,
        head_indices=head_indices,
    )


def _continuous_squashed_sample_and_logp(
    mean: torch.Tensor,
    log_std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reparameterized tanh-squashed Gaussian sample a in (-1, 1) and exact log pi(a|s) [B, M]."""
    clamped_ls = log_std.clamp(-3.5, -0.7)
    std = clamped_ls.exp()
    eps = torch.randn_like(mean)
    z = mean + std * eps
    act = torch.tanh(z)
    log_prob_z = -0.5 * (((z - mean) / (std + 1e-8)) ** 2 + 2.0 * clamped_ls + math.log(2.0 * math.pi))
    log_det = torch.log((1.0 - act * act).clamp(min=1e-6))
    log_prob = (log_prob_z - log_det).sum(dim=-1)
    return act, log_prob


def _continuous_gaussian_logp(
    mean_act: torch.Tensor,
    log_std: torch.Tensor,
    action_norm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-prob and entropy for continuous PPO Gaussian policy centered at tanh(logits) in [-1, 1]."""
    clamped_ls = log_std.clamp(-3.5, 0.2)
    std = clamped_ls.exp()
    logp = -0.5 * (((action_norm - mean_act) / (std + 1e-8)) ** 2 + 2.0 * clamped_ls + math.log(2.0 * math.pi))
    ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + clamped_ls).sum(dim=-1)
    return logp.sum(dim=-1), ent


class PeVFActorPopulation:
    """Diverse persistent population of M RL actors trained via PeVFA-MPO, PeVFA-SAC, PeVFA-TD3, or PeVFA-PPO.

    Preserves exact PolicyModel weight format and supports exact bit-for-bit checkpoint save/load.
    """

    def __init__(
        self,
        algo: str,
        pop_size: int,
        param_dim: int,
        action_dim: int,
        action_type: str,
        actor_lr: float = 5e-4,
        alpha_lr: float = 3e-3,
        init_alpha: float = 0.03,
        ppo_clip: float = 0.2,
        ppo_epochs: int = 4,
        ppo_entropy_coef: float = 0.01,
        ppo_pbvf_weight: float = 0.05,
        mpo_num_samples: int = 16,
        mpo_temp: float = 1.0,
        mpo_kl_mean: float = 0.5,
        mpo_kl_std: float = 2.0,
        mpo_pbvf_weight: float = 0.10,
        actor_trust_reg: float = 0.005,
        max_iter_delta_rms: float = 0.25,
        use_param_grad: bool = True,
        device: torch.device | None = None,
    ):
        assert algo in ("sac", "td3", "ppo", "mpo"), f"Unsupported RL algo: {algo}"
        self.algo = str(algo)
        self.pop_size = max(1, int(pop_size))
        self.param_dim = int(param_dim)
        self.action_dim = int(action_dim)
        self.action_type = str(action_type)
        self.actor_lr = float(actor_lr)
        self.alpha_lr = float(alpha_lr)
        self.ppo_clip = float(ppo_clip)
        self.ppo_epochs = max(1, int(ppo_epochs))
        self.ppo_entropy_coef = float(ppo_entropy_coef)
        self.ppo_pbvf_weight = float(ppo_pbvf_weight)
        self.mpo_num_samples = max(4, int(mpo_num_samples))
        self.mpo_temp = max(0.05, float(mpo_temp))
        self.mpo_kl_mean = max(0.0, float(mpo_kl_mean))
        self.mpo_kl_std = max(0.0, float(mpo_kl_std))
        self.mpo_pbvf_weight = max(0.0, float(mpo_pbvf_weight))
        self.actor_trust_reg = max(0.0, float(actor_trust_reg))
        self.max_iter_delta_rms = max(0.0, float(max_iter_delta_rms))
        self.use_param_grad = bool(use_param_grad)
        self.device = device if device is not None else torch.device("cpu")

        # Per-actor persistent parameters & Adam optimizers
        self.actor_params: list[nn.Parameter] = [
            nn.Parameter(torch.zeros(self.param_dim, dtype=torch.float32, device=self.device))
            for _ in range(self.pop_size)
        ]
        # Distinct initial exploration log_stds across the population (actor 0 tightest -> actor M-1 broadest)
        init_stds = np.linspace(0.12, 0.35, self.pop_size).tolist()
        self.actor_log_stds: list[nn.Parameter] = [
            nn.Parameter(torch.full((self.action_dim,), math.log(s), dtype=torch.float32, device=self.device))
            for s in init_stds
        ]
        self.actor_optimizers: list[torch.optim.Adam] = []
        for p, ls in zip(self.actor_params, self.actor_log_stds):
            opt_vars = [p, ls] if (self.action_type == "continuous" and self.algo in ("sac", "ppo", "mpo")) else [p]
            self.actor_optimizers.append(torch.optim.Adam(opt_vars, lr=self.actor_lr))

        # Auto-tuned SAC entropy temperature alpha calibrated to standardized O(1) critic Q units
        self.log_alpha = nn.Parameter(torch.tensor(math.log(max(init_alpha, 1e-4)), dtype=torch.float32, device=self.device))
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.alpha_lr)
        if self.action_type == "continuous":
            # Dimensionless per-action-dim target entropy so 1-D IDP, 3-D Hopper, and 17-D Humanoid share one O(1) scale
            self.target_entropy = -1.0
        else:
            self.target_entropy = 0.45 * math.log(max(2, self.action_dim))

        # Per-actor acquisition diversity: actor 0 uses conservative LCB, others span Thompson / exploration betas
        self.actor_lcb_betas: list[float] = [
            0.5 if i == 0 else (0.25 if i == 1 else (0.0 if i == 2 else -0.20))
            for i in range(self.pop_size)
        ]
        self.initialized = False
        self.update_steps = 0

    def init_from_policies(self, init_thetas: torch.Tensor) -> None:
        """Seed the M persistent actors from diverse initial policies [>=M, P]."""
        with torch.no_grad():
            n_src = int(init_thetas.shape[0])
            for i in range(self.pop_size):
                src = init_thetas[i % n_src].detach().to(self.device, dtype=torch.float32)
                self.actor_params[i].copy_(src)
        self.initialized = True

    def reset_actor(self, idx: int, new_theta: torch.Tensor) -> None:
        """Reseed one stalled actor from a stepping stone and reset its Adam momentum cleanly."""
        with torch.no_grad():
            self.actor_params[idx].copy_(new_theta.detach().to(self.device, dtype=torch.float32))
        opt_vars = (
            [self.actor_params[idx], self.actor_log_stds[idx]]
            if (self.action_type == "continuous" and self.algo in ("sac", "ppo", "mpo"))
            else [self.actor_params[idx]]
        )
        self.actor_optimizers[idx] = torch.optim.Adam(opt_vars, lr=self.actor_lr)

    def get_params_cpu(self) -> torch.Tensor:
        """Return stacked actor parameter matrix [M, P] on CPU."""
        return torch.stack([p.detach().cpu().clone() for p in self.actor_params], dim=0)

    def get_exploration_noise_stds(self) -> list[float]:
        """Return per-actor rollout action noise stds (used for stochastic continuous rollouts)."""
        if self.action_type != "continuous":
            return [0.0 for _ in range(self.pop_size)]
        if self.algo == "td3":
            return [float(s) for s in np.linspace(0.08, 0.25, self.pop_size)]
        return [float(ls.detach().clamp(-3.5, -0.7).exp().mean().item()) for ls in self.actor_log_stds]

    def update_offpolicy(
        self,
        critic: StrategyCriticEnsemble,
        buffer: SequenceTrajectoryBuffer,
        obs_mean: np.ndarray | None,
        obs_std: np.ndarray | None,
        num_steps: int = 16,
        batch_states: int = 48,
        param_scale: torch.Tensor | None = None,
        grad_clip: float = 2.0,
    ) -> dict[str, float]:
        """Update all M persistent actors via 100% off-policy PeVFA-MPO, PeVFA-SAC, or PeVFA-TD3 using Q_psi(s, a, theta)."""
        if len(buffer) == 0 or num_steps <= 0 or not critic.has_state_critic:
            return {"actor_loss": float("nan"), "alpha": float(self.log_alpha.exp().item())}

        was_training = critic.training
        prev_req = [p.requires_grad for p in critic.parameters()]
        critic.eval()
        for p in critic.parameters():
            p.requires_grad_(False)

        scale_dev = None if param_scale is None else param_scale.detach().to(device=self.device, dtype=torch.float32)
        safe_scale = None if scale_dev is None else scale_dev.clamp(min=1e-3)
        rel_scale = None if safe_scale is None else (safe_scale / safe_scale.mean().clamp(min=1e-6))
        start_params = [p.detach().clone() for p in self.actor_params]
        start_log_stds = [ls.detach().clone() for ls in self.actor_log_stds]

        # Pre-encode snapshot actor readouts ONCE for fast vectorized MPO E-step queries (zero extra GNN passes!)
        old_readouts_all = None
        if self.algo == "mpo":
            with torch.no_grad():
                old_readouts_all = critic.encode_policy_readouts(torch.stack(start_params, dim=0))

        losses, entropies, kls = [], [], []
        try:
            for step_idx in range(num_steps):
                raw_s = buffer.sample_states(batch_states, device=self.device, init_frac=0.25)
                if raw_s.shape[0] == 0:
                    break
                norm_s = normalize_obs_tensor(raw_s, obs_mean, obs_std)  # [S, D_obs]
                alpha = self.log_alpha.detach().exp().clamp(1e-4, 0.25)
                step_ents: list[float] = []

                # Update each actor with its own persistent optimizer and epistemic beta
                for i in range(self.pop_size):
                    opt = self.actor_optimizers[i]
                    p_var = self.actor_params[i]
                    ls_var = self.actor_log_stds[i]
                    beta_i = self.actor_lcb_betas[i]
                    head_idx = None
                    if i >= 2 and critic.total_heads > 1:
                        # Thompson sampling over epistemic heads for exploratory actors
                        h_pick = (step_idx + i * 3) % critic.total_heads
                        head_idx = torch.tensor([h_pick], dtype=torch.long, device=self.device)

                    flat_b = p_var.unsqueeze(0)  # [1, P]
                    obs_3d = norm_s.unsqueeze(0)  # [1, S, D_obs]

                    if self.algo == "mpo":
                        # 100% Off-Policy PeVFA-MPO: KL-constrained E/M-step + direct Dueling V_psi(s, theta) PBVF gradient
                        assert old_readouts_all is not None
                        old_flat = start_params[i].unsqueeze(0)
                        old_ro = [ro[i : i + 1] for ro in old_readouts_all]
                        with torch.no_grad():
                            old_logits = batched_policy_logits(old_flat, critic.graph_spec, obs_3d)  # [1, S, A]
                            if self.action_type == "discrete":
                                old_lp = F.log_softmax(old_logits, dim=-1)
                                old_probs = old_lp.exp()
                                q_m_a, q_s_a, q_obj_a = _forward_discrete_all_q_from_readouts(
                                    critic=critic,
                                    readouts=old_ro,
                                    norm_obs_3d=obs_3d,
                                    lcb_beta=max(beta_i, 0.0),
                                    head_indices=head_idx,
                                )
                                if beta_i < 0.0 and head_idx is None:
                                    q_obj_a = q_m_a - beta_i * q_s_a
                                v_old = (old_probs * q_obj_a).sum(dim=-1, keepdim=True)
                                adv = q_obj_a - v_old  # [1, S, A]
                                adv_scale = adv.std(unbiased=False).clamp(min=0.1)
                                q_target = F.softmax(old_lp + adv / (self.mpo_temp * adv_scale), dim=-1)
                            else:
                                mu_old = torch.tanh(old_logits)  # [1, S, A]
                                ls_old = start_log_stds[i].clamp(-3.5, -0.7).view(1, 1, -1)
                                std_old = ls_old.exp()
                                var_old = (std_old * std_old).clamp(min=1e-6)
                                half_n = max(2, self.mpo_num_samples // 2)
                                eps_half = torch.randn(
                                    1, obs_3d.shape[1], half_n, self.action_dim, device=self.device, dtype=obs_3d.dtype
                                )
                                eps_full = torch.cat([eps_half, -eps_half], dim=2)  # [1, S, N, A] antithetic
                                n_samp = int(eps_full.shape[2])
                                cand_a = (mu_old.unsqueeze(2) + std_old.unsqueeze(2) * eps_full).clamp(-0.999, 0.999)
                                obs_sn = obs_3d.unsqueeze(2).expand(1, obs_3d.shape[1], n_samp, obs_3d.shape[-1]).reshape(
                                    1, obs_3d.shape[1] * n_samp, obs_3d.shape[-1]
                                )
                                act_sn = cand_a.reshape(1, obs_3d.shape[1] * n_samp, self.action_dim)
                                q_m_sn, q_s_sn, q_obj_sn = _forward_state_q_from_readouts(
                                    critic=critic,
                                    readouts=old_ro,
                                    norm_obs_3d=obs_sn,
                                    act_dist_3d=act_sn,
                                    lcb_beta=max(beta_i, 0.0),
                                    head_indices=head_idx,
                                )
                                if beta_i < 0.0 and head_idx is None:
                                    q_obj_sn = q_m_sn - beta_i * q_s_sn
                                q_obj_sn = q_obj_sn.view(1, obs_3d.shape[1], n_samp)
                                adv = q_obj_sn - q_obj_sn.mean(dim=-1, keepdim=True)  # [1, S, N]
                                adv_scale = adv.std(unbiased=False).clamp(min=0.1)
                                w_sn = F.softmax(adv / (self.mpo_temp * adv_scale), dim=-1)  # [1, S, N]

                        # M-step: KL-regularized weighted projection back onto pi_theta
                        cur_logits = batched_policy_logits(flat_b, critic.graph_spec, obs_3d)  # [1, S, A]
                        if self.action_type == "discrete":
                            cur_lp = F.log_softmax(cur_logits, dim=-1)
                            cur_probs = cur_lp.exp()
                            ce_loss = -(q_target * cur_lp).sum(dim=-1).mean()
                            kl_val = (old_probs * (old_lp - cur_lp)).sum(dim=-1).mean()
                            ent_val = -(cur_probs * cur_lp).sum(dim=-1).mean()
                            actor_loss = ce_loss + self.mpo_kl_mean * kl_val - 0.01 * ent_val
                            kls.append(float(kl_val.detach().item()))
                        else:
                            mu_cur = torch.tanh(cur_logits)
                            ls_cur = ls_var.clamp(-3.5, -0.7).view(1, 1, -1)
                            var_cur = (ls_cur.exp().pow(2)).clamp(min=1e-6)
                            nll_mean = (
                                w_sn
                                * (0.5 * ((cand_a - mu_cur.unsqueeze(2)).pow(2) / var_old.unsqueeze(2)).mean(dim=-1))
                            ).sum(dim=-1).mean()
                            kl_m = (0.5 * ((mu_cur - mu_old).pow(2) / var_old).mean(dim=-1)).mean()
                            nll_std = (
                                w_sn
                                * (
                                    ls_cur.unsqueeze(2)
                                    + 0.5 * ((cand_a - mu_old.unsqueeze(2)).pow(2) / var_cur.unsqueeze(2))
                                ).mean(dim=-1)
                            ).sum(dim=-1).mean()
                            kl_s = (ls_cur - ls_old + 0.5 * (var_old / var_cur - 1.0)).mean()
                            actor_loss = nll_mean + self.mpo_kl_mean * kl_m + nll_std + self.mpo_kl_std * kl_s
                            kls.append(float((kl_m + kl_s).detach().item()))
                            ent_val = (0.5 + 0.5 * math.log(2.0 * math.pi) + ls_cur).mean().detach()

                        # Direct Graph-Transformer structural gradient through pure Dueling V_psi(s, theta) (Term 2 only!)
                        if self.use_param_grad and self.mpo_pbvf_weight > 0.0:
                            v_obs = obs_3d[:, : min(16, obs_3d.shape[1]), :]
                            v_m, v_s, v_obj = _forward_state_v_only_with_grad(
                                critic=critic,
                                flat_params=flat_b,
                                norm_obs_3d=v_obs,
                                lcb_beta=max(beta_i, 0.0),
                                head_indices=head_idx,
                            )
                            if beta_i < 0.0 and head_idx is None:
                                v_obj = v_m - beta_i * v_s
                            actor_loss = actor_loss - self.mpo_pbvf_weight * v_obj.mean()

                    elif self.algo == "sac":
                        logits = batched_policy_logits(flat_b, critic.graph_spec, obs_3d)  # [1, S, A]
                        if self.action_type == "continuous":
                            act_3d, logp = _continuous_squashed_sample_and_logp(logits, ls_var.view(1, 1, -1))
                            q_m, q_s, q_obj = _forward_state_q_with_grad_control(
                                critic=critic,
                                flat_params=flat_b,
                                norm_obs_3d=obs_3d,
                                act_dist_3d=act_3d,
                                lcb_beta=max(beta_i, 0.0),
                                use_param_grad=self.use_param_grad,
                                head_indices=head_idx,
                            )
                            if beta_i < 0.0 and head_idx is None:
                                q_obj = q_m - beta_i * q_s
                            # Per-dimension normalized entropy matched to standardized O(1) critic Q scale
                            logp_per_dim = logp / float(max(1, self.action_dim))
                            actor_loss = (alpha * logp_per_dim - q_obj).mean()
                            ent_val = -logp_per_dim.detach().mean()
                        else:
                            probs = F.softmax(logits, dim=-1)
                            log_probs = F.log_softmax(logits, dim=-1)
                            ent = -(probs * log_probs).sum(dim=-1)  # [1, S]
                            params_for_enc = flat_b if self.use_param_grad else flat_b.detach()
                            ro_cur = [member.encode_policy(params_for_enc) for member in critic.critics]
                            q_m_a, q_s_a, q_obj_a = _forward_discrete_all_q_from_readouts(
                                critic=critic,
                                readouts=ro_cur,
                                norm_obs_3d=obs_3d,
                                lcb_beta=max(beta_i, 0.0),
                                head_indices=head_idx,
                            )
                            if beta_i < 0.0 and head_idx is None:
                                q_obj_a = q_m_a - beta_i * q_s_a
                            q_exp = (probs * q_obj_a).sum(dim=-1)  # [1, S]
                            actor_loss = (-q_exp - alpha * ent).mean()
                            ent_val = ent.detach().mean()
                    else:
                        # PeVFA-TD3: deterministic continuous action tanh(logits) or discrete exact expected-Q
                        logits = batched_policy_logits(flat_b, critic.graph_spec, obs_3d)  # [1, S, A]
                        act_3d = torch.tanh(logits) if self.action_type == "continuous" else F.softmax(logits, dim=-1)
                        q_m, q_s, q_obj = _forward_state_q_with_grad_control(
                            critic=critic,
                            flat_params=flat_b,
                            norm_obs_3d=obs_3d,
                            act_dist_3d=act_3d,
                            lcb_beta=max(beta_i, 0.0),
                            use_param_grad=self.use_param_grad,
                            head_indices=head_idx,
                        )
                        if beta_i < 0.0 and head_idx is None:
                            q_obj = q_m - beta_i * q_s
                        actor_loss = -q_obj.mean()
                        ent_val = torch.tensor(0.0, device=self.device)

                    # Per-iteration trust-region anchor prevents over-optimizing into critic blind spots
                    if self.actor_trust_reg > 0.0:
                        diff = p_var - start_params[i]
                        if safe_scale is not None:
                            diff = diff / safe_scale
                        actor_loss = actor_loss + self.actor_trust_reg * diff.pow(2).mean()

                    opt.zero_grad()
                    actor_loss.backward()
                    opt_vars = (
                        [p_var, ls_var]
                        if (self.action_type == "continuous" and self.algo in ("sac", "mpo"))
                        else [p_var]
                    )
                    if grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(opt_vars, grad_clip)
                    prev_p = p_var.detach().clone()
                    opt.step()
                    # Apply layerwise fan-in scaling AFTER Adam so Adam's RMS denominator does not cancel it
                    if rel_scale is not None:
                        with torch.no_grad():
                            p_var.copy_(prev_p + (p_var - prev_p) * rel_scale)
                    if self.action_type == "continuous" and self.algo in ("sac", "mpo"):
                        with torch.no_grad():
                            ls_var.clamp_(-3.5, -0.7)
                    losses.append(float(actor_loss.detach().item()))
                    if self.algo in ("sac", "mpo"):
                        e_f = float(ent_val.item())
                        entropies.append(e_f)
                        step_ents.append(e_f)

                # Auto-tune SAC entropy temperature alpha on POPULATION-MEAN entropy (calibrated to O(1) Q scale)
                if self.algo == "sac" and step_ents:
                    mean_ent = sum(step_ents) / float(len(step_ents))
                    alpha_loss = self.log_alpha.exp() * (mean_ent - self.target_entropy)
                    self.alpha_optimizer.zero_grad()
                    alpha_loss.backward()
                    self.alpha_optimizer.step()
                    with torch.no_grad():
                        self.log_alpha.clamp_(-7.0, math.log(0.25))

                self.update_steps += 1

            # Soft trust-ball projection per iteration in scale-normalized coordinates
            if self.max_iter_delta_rms > 0.0:
                with torch.no_grad():
                    for i, p_var in enumerate(self.actor_params):
                        delta = p_var - start_params[i]
                        scaled_delta = delta if safe_scale is None else (delta / safe_scale)
                        rms = float(scaled_delta.pow(2).mean().sqrt().item())
                        if rms > self.max_iter_delta_rms:
                            p_var.copy_(start_params[i] + delta * (self.max_iter_delta_rms / rms))
        finally:
            for p, req in zip(critic.parameters(), prev_req):
                p.requires_grad_(req)
            critic.train(was_training)

        return {
            "actor_loss": float(sum(losses) / max(1, len(losses))) if losses else float("nan"),
            "alpha": float(self.log_alpha.detach().exp().item()),
            "entropy": float(sum(entropies) / max(1, len(entropies))) if entropies else float("nan"),
            "mpo_kl": float(sum(kls) / max(1, len(kls))) if kls else float("nan"),
        }

    def update_ppo(
        self,
        critic: StrategyCriticEnsemble,
        actor_trajectories: list[list[dict]],
        obs_mean: np.ndarray | None,
        obs_std: np.ndarray | None,
        action_low: np.ndarray | None,
        action_high: np.ndarray | None,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        param_scale: torch.Tensor | None = None,
        grad_clip: float = 1.0,
    ) -> dict[str, float]:
        """PeVFA-PPO: Zero-lag multi-policy PPO using unified Graph-Transformer V_psi(s, theta) for GAE."""
        if not critic.has_state_critic:
            return {"ppo_loss": float("nan"), "ppo_kl": float("nan")}

        was_training = critic.training
        prev_req = [p.requires_grad for p in critic.parameters()]
        critic.eval()
        for p in critic.parameters():
            p.requires_grad_(False)

        scale_dev = None if param_scale is None else param_scale.detach().to(device=self.device, dtype=torch.float32)
        safe_scale = None if scale_dev is None else scale_dev.clamp(min=1e-3)
        rel_scale = None if safe_scale is None else (safe_scale / safe_scale.mean().clamp(min=1e-6))
        ppo_losses, approx_kls = [], []

        try:
            for i in range(min(self.pop_size, len(actor_trajectories))):
                trajs = actor_trajectories[i]
                if not trajs:
                    continue
                p_var = self.actor_params[i]
                ls_var = self.actor_log_stds[i]
                opt = self.actor_optimizers[i]
                p_start = p_var.detach().clone()
                flat_old = p_start.unsqueeze(0)  # [1, P]

                obs_chunks, act_chunks, adv_chunks, old_logp_chunks = [], [], [], []
                with torch.no_grad():
                    for tr in trajs:
                        o_raw = torch.as_tensor(tr["obs"], dtype=torch.float32, device=self.device).reshape(-1, critic.critics[0].state_obs_dim)
                        no_raw = torch.as_tensor(tr["next_obs"], dtype=torch.float32, device=self.device).reshape(-1, critic.critics[0].state_obs_dim)
                        r_t = torch.as_tensor(tr["reward"], dtype=torch.float32, device=self.device).reshape(-1)
                        term_t = torch.as_tensor(tr["terminated"], dtype=torch.float32, device=self.device).reshape(-1)
                        trunc_t = torch.as_tensor(tr.get("truncated", torch.zeros_like(term_t)), dtype=torch.float32, device=self.device).reshape(-1)
                        n_t = int(o_raw.shape[0])
                        if n_t < 2:
                            continue

                        o_norm = normalize_obs_tensor(o_raw, obs_mean, obs_std)
                        no_norm = normalize_obs_tensor(no_raw, obs_mean, obs_std)
                        a_raw = torch.as_tensor(tr["action"], dtype=torch.float32, device=self.device)
                        if self.action_type == "discrete":
                            a_store = a_raw.reshape(n_t).long()
                        else:
                            a_store = normalize_action_tensor(
                                a_raw.reshape(n_t, self.action_dim), self.action_type, self.action_dim, action_low, action_high
                            )

                        # Unified PeVFA state values V_psi(s, theta_i) -> denormalized raw return scale!
                        v_norm, _, _ = critic.forward_state_v_lcb(flat_old, o_norm, lcb_beta=0.0, target=False)
                        vn_norm, _, _ = critic.forward_state_v_lcb(flat_old, no_norm, lcb_beta=0.0, target=False)
                        v_raw = critic.denormalize_return(v_norm.squeeze(0))
                        vn_raw = critic.denormalize_return(vn_norm.squeeze(0))

                        # Exact GAE(gamma, lambda), cleanly stopping at terminated/truncated boundaries
                        adv = torch.zeros(n_t, dtype=torch.float32, device=self.device)
                        gae = 0.0
                        for t in range(n_t - 1, -1, -1):
                            non_term = 1.0 - float(term_t[t].item())
                            non_done = 1.0 - float(max(term_t[t].item(), trunc_t[t].item()))
                            delta = float(r_t[t].item()) + gamma * non_term * float(vn_raw[t].item()) - float(v_raw[t].item())
                            gae = delta + gamma * gae_lambda * non_done * gae
                            adv[t] = gae

                        # Old log-probs under theta_old
                        logits_old = batched_policy_logits(flat_old, critic.graph_spec, o_norm.unsqueeze(0)).squeeze(0)
                        if self.action_type == "discrete":
                            lp_old = F.log_softmax(logits_old, dim=-1).gather(-1, a_store.unsqueeze(-1)).squeeze(-1)
                        else:
                            lp_old, _ = _continuous_gaussian_logp(torch.tanh(logits_old), ls_var.detach().view(1, -1), a_store)

                        obs_chunks.append(o_norm)
                        act_chunks.append(a_store)
                        adv_chunks.append(adv)
                        old_logp_chunks.append(lp_old)

                if not obs_chunks:
                    continue
                obs_all = torch.cat(obs_chunks, dim=0)
                act_all = torch.cat(act_chunks, dim=0)
                adv_all = torch.cat(adv_chunks, dim=0)
                old_lp_all = torch.cat(old_logp_chunks, dim=0)
                if adv_all.numel() > 1:
                    adv_all = (adv_all - adv_all.mean()) / (adv_all.std(unbiased=False) + 1e-6)
                adv_all = adv_all.clamp(-5.0, 5.0)

                n_tot = int(obs_all.shape[0])
                mb_size = min(64, n_tot)
                for _ in range(self.ppo_epochs):
                    perm = torch.randperm(n_tot, device=self.device)
                    for start in range(0, n_tot, mb_size):
                        idx = perm[start : start + mb_size]
                        o_mb = obs_all[idx]
                        a_mb = act_all[idx]
                        adv_mb = adv_all[idx]
                        old_lp_mb = old_lp_all[idx]

                        flat_cur = p_var.unsqueeze(0)
                        logits = batched_policy_logits(flat_cur, critic.graph_spec, o_mb.unsqueeze(0)).squeeze(0)
                        if self.action_type == "discrete":
                            log_probs = F.log_softmax(logits, dim=-1)
                            probs = log_probs.exp()
                            new_lp = log_probs.gather(-1, a_mb.unsqueeze(-1)).squeeze(-1)
                            ent = -(probs * log_probs).sum(dim=-1).mean()
                        else:
                            new_lp, ent_vec = _continuous_gaussian_logp(torch.tanh(logits), ls_var.view(1, -1), a_mb)
                            ent = ent_vec.mean()

                        log_ratio = (new_lp - old_lp_mb).clamp(-10.0, 10.0)
                        ratio = log_ratio.exp()
                        surr1 = ratio * adv_mb
                        surr2 = ratio.clamp(1.0 - self.ppo_clip, 1.0 + self.ppo_clip) * adv_mb
                        loss = -torch.min(surr1, surr2).mean() - self.ppo_entropy_coef * ent

                        # Auxiliary off-policy PBVF direct Q_psi(s, pi_theta(s), theta) gradient (exact discrete expected-Q!)
                        if self.use_param_grad and self.ppo_pbvf_weight > 0.0:
                            pb_obs = o_mb[: min(16, o_mb.shape[0])].unsqueeze(0)
                            pb_act = batched_policy_action_dist(flat_cur, critic.graph_spec, pb_obs, self.action_type)
                            _, _, q_pb = _forward_state_q_with_grad_control(
                                critic, flat_cur, pb_obs, pb_act, lcb_beta=0.5, use_param_grad=True
                            )
                            loss = loss - self.ppo_pbvf_weight * q_pb.mean()

                        opt.zero_grad()
                        loss.backward()
                        if grad_clip > 0.0:
                            torch.nn.utils.clip_grad_norm_(
                                [p_var, ls_var] if self.action_type == "continuous" else [p_var],
                                grad_clip,
                            )
                        prev_p = p_var.detach().clone()
                        opt.step()
                        if rel_scale is not None:
                            with torch.no_grad():
                                p_var.copy_(prev_p + (p_var - prev_p) * rel_scale)
                        ppo_losses.append(float(loss.detach().item()))
                        approx_kls.append(float(((ratio - 1.0) - log_ratio).mean().detach().item()))
                if self.max_iter_delta_rms > 0.0:
                    with torch.no_grad():
                        delta = p_var - p_start
                        scaled_delta = delta if safe_scale is None else (delta / safe_scale)
                        rms = float(scaled_delta.pow(2).mean().sqrt().item())
                        if rms > self.max_iter_delta_rms:
                            p_var.copy_(p_start + delta * (self.max_iter_delta_rms / rms))
                self.update_steps += 1
        finally:
            for p, req in zip(critic.parameters(), prev_req):
                p.requires_grad_(req)
            critic.train(was_training)

        return {
            "ppo_loss": float(sum(ppo_losses) / max(1, len(ppo_losses))) if ppo_losses else float("nan"),
            "ppo_kl": float(sum(approx_kls) / max(1, len(approx_kls))) if approx_kls else float("nan"),
        }

    def state_dict(self) -> dict:
        return {
            "algo": self.algo,
            "pop_size": self.pop_size,
            "actor_params": [p.detach().cpu().clone() for p in self.actor_params],
            "actor_log_stds": [ls.detach().cpu().clone() for ls in self.actor_log_stds],
            "actor_optimizers": [opt.state_dict() for opt in self.actor_optimizers],
            "log_alpha": self.log_alpha.detach().cpu().clone(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "initialized": self.initialized,
            "update_steps": self.update_steps,
        }

    def load_state_dict(self, state: dict) -> None:
        with torch.no_grad():
            for p, saved in zip(self.actor_params, state.get("actor_params", [])):
                p.copy_(saved.to(self.device))
            for ls, saved in zip(self.actor_log_stds, state.get("actor_log_stds", [])):
                ls.copy_(saved.to(self.device))
            if "log_alpha" in state:
                self.log_alpha.copy_(state["log_alpha"].to(self.device))
        for opt, saved_opt in zip(self.actor_optimizers, state.get("actor_optimizers", [])):
            opt.load_state_dict(saved_opt)
        if "alpha_optimizer" in state:
            self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        self.initialized = bool(state.get("initialized", self.initialized))
        self.update_steps = int(state.get("update_steps", self.update_steps))


# ---------------------------------------------------------------------------
# R21: Exact Mid-Episode Policy Switching Return Bootstrap & GPI Distillation
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_switched_return_targets(
    obs: torch.Tensor,
    reward: torch.Tensor,
    terminated: torch.Tensor,
    step_policy_idx: torch.Tensor,
    pool_params: torch.Tensor | Sequence[torch.Tensor],
    critic: StrategyCriticEnsemble | None,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
    device: torch.device,
    mode: str = "blend",
    gamma: float = 0.99,
    uncertainty_tau: float = 0.5,
    switch_lambda: float = 1.0,
    cached_pool_readouts: Sequence[torch.Tensor] | None = None,
    oracle_v_fn=None,
    pool_spec: PolicyGraphSpec | None = None,
    pool_specs: Sequence[PolicyGraphSpec] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int]]]:
    """Compute exact return targets for a mid-episode switched trajectory.

    Supports all 4 modes via the exact unified backward recursion at every switch boundary tau_j:
        acc <- v_before[j] + (switch_lambda * w_j) * (acc - v_after[j])
    where:
        - mode == "none":      suffix-only MC (mc_mask=1 only after the last switch; 0 before)
        - mode == "trunc":     Method A (w_j = 0): exact truncated n-step bootstrap
        - mode == "telescope": Method B (w_j = 1): exact multi-switch telescoping value-difference correction
                               (cancels shared state-level critic bias b(s_tau)!)
        - mode == "blend":     Method C (w_j = exp(-sigma_after_norm[j] / uncertainty_tau)):
                               epistemic-uncertainty-gated interpolation between B (low uncertainty) and A (high uncertainty),
                               optionally damped by switch_lambda in [0, 1] to bound variance across 20-40+ switches.

    Args:
        obs: [T, D_obs] raw observations.
        reward: [T] rewards.
        terminated: [T] termination flags (0 or 1).
        step_policy_idx: [T] integer policy index active at each step t.
        pool_params: [P, D_param] tensor or length-P sequence of heterogeneous policy parameter tensors.
        critic: StrategyCriticEnsemble with state critic enabled (ignored if oracle_v_fn is provided).
        switch_lambda: optional TD(lambda)-style damping across switch boundaries (1.0 = undamped; e.g. 0.85 for 20+ switches).
        cached_pool_readouts: optional precomputed critic.encode_policy_readouts(pool_params) to skip redundant GNN passes.
        oracle_v_fn: optional callable (obs_raw [K, D], policy_indices [K]) -> (v_raw [K], sigma_norm [K]) for exact tests.
    Returns:
        (targets [T] float32, mc_mask [T] float32, segments list of (start, end, policy_idx))
    """
    assert mode in ("none", "trunc", "telescope", "blend"), f"Unknown switch bootstrap mode: {mode}"
    lam = float(np.clip(switch_lambda, 0.0, 1.0))
    n_t = int(reward.shape[0])
    pids = step_policy_idx.reshape(n_t).long().cpu()
    rews = reward.reshape(n_t).float().cpu()
    terms = terminated.reshape(n_t).float().cpu()

    # Identify exact contiguous policy segments [(start, end, pid), ...]
    segments: list[tuple[int, int, int]] = []
    seg_start = 0
    for t in range(1, n_t):
        if int(pids[t].item()) != int(pids[t - 1].item()):
            segments.append((seg_start, t, int(pids[seg_start].item())))
            seg_start = t
    segments.append((seg_start, n_t, int(pids[seg_start].item())))

    # Un-switched episode (or mode == "none" suffix-only)
    switch_steps = [seg[0] for seg in segments[1:]]
    if not switch_steps:
        targets = torch.zeros(n_t, dtype=torch.float32)
        acc = 0.0
        for t in range(n_t - 1, -1, -1):
            acc = float(rews[t].item()) + (0.0 if float(terms[t].item()) > 0.5 else gamma * acc)
            targets[t] = acc
        return targets, torch.ones(n_t, dtype=torch.float32), segments

    if mode == "none":
        last_sw = switch_steps[-1]
        targets = torch.zeros(n_t, dtype=torch.float32)
        mc_mask = torch.zeros(n_t, dtype=torch.float32)
        acc = 0.0
        for t in range(n_t - 1, -1, -1):
            acc = float(rews[t].item()) + (0.0 if float(terms[t].item()) > 0.5 else gamma * acc)
            targets[t] = acc
            if t >= last_sw:
                mc_mask[t] = 1.0
        return targets, mc_mask, segments

    # Batch-evaluate V_targ(s_tau, theta_before) and V_targ(s_tau, theta_after) across all M switches in ONE pass!
    m_sw = len(switch_steps)
    sw_obs_raw = obs[switch_steps].to(device=device, dtype=torch.float32)  # [M, D_obs]
    before_pids = torch.tensor([int(pids[tau - 1].item()) for tau in switch_steps], dtype=torch.long)
    after_pids = torch.tensor([int(pids[tau].item()) for tau in switch_steps], dtype=torch.long)

    if oracle_v_fn is not None:
        v_before, _ = oracle_v_fn(sw_obs_raw, before_pids)
        v_after, sigma_after_norm = oracle_v_fn(sw_obs_raw, after_pids)
        v_before = v_before.detach().cpu().float()
        v_after = v_after.detach().cpu().float()
        sigma_after_norm = sigma_after_norm.detach().cpu().float()
    else:
        assert critic is not None and critic.has_state_critic
        was_training = critic.training
        critic.eval()
        try:
            sw_obs_norm = normalize_obs_tensor(sw_obs_raw, obs_mean, obs_std)  # [M, D_obs]
            idx_both = torch.cat([before_pids, after_pids], dim=0)  # [2M]
            o_both = torch.cat([sw_obs_norm, sw_obs_norm], dim=0).unsqueeze(1)  # [2M, 1, D_obs]
            if pool_specs is not None:
                idx_list = idx_both.tolist()
                p_both_list = [pool_params[k].to(device) for k in idx_list]
                specs_both = [pool_specs[k] for k in idx_list]
                if cached_pool_readouts is not None:
                    idx_dev = idx_both.to(device)
                    ro_both = [ro[idx_dev] for ro in cached_pool_readouts]
                else:
                    uniq_pids, inv_idx = torch.unique(idx_both, return_inverse=True)
                    u_list = uniq_pids.tolist()
                    uniq_ro = critic.encode_policy_readouts_hetero(
                        [pool_specs[k] for k in u_list],
                        [pool_params[k].to(device) for k in u_list],
                    )
                    inv_dev = inv_idx.to(device)
                    ro_both = [ro[inv_dev] for ro in uniq_ro]
                v_norm, std_norm, _ = critic.forward_state_v_lcb_from_readout_hetero(
                    readouts=ro_both,
                    specs=specs_both,
                    flat_params_list=p_both_list,
                    norm_obs=o_both,
                    lcb_beta=0.0,
                    target=True,
                )
            else:
                assert isinstance(pool_params, torch.Tensor)
                p_both = pool_params[idx_both].to(device)  # [2M, P]
                if cached_pool_readouts is not None:
                    idx_dev = idx_both.to(device)
                    ro_both = [ro[idx_dev] for ro in cached_pool_readouts]
                else:
                    # Deduplicate policy GNN encoding across repeated policies in high-frequency switched trajectories
                    uniq_pids, inv_idx = torch.unique(idx_both, return_inverse=True)
                    uniq_ro = critic.encode_policy_readouts(pool_params[uniq_pids].to(device), spec=pool_spec)
                    inv_dev = inv_idx.to(device)
                    ro_both = [ro[inv_dev] for ro in uniq_ro]
                v_norm, std_norm, _ = critic.forward_state_v_lcb_from_readout(
                    readouts=ro_both,
                    flat_params=p_both,
                    norm_obs=o_both,
                    lcb_beta=0.0,
                    target=True,
                    spec=pool_spec,
                )
            v_raw_both = critic.denormalize_return(v_norm.squeeze(1)).cpu().float()
            std_norm_both = std_norm.squeeze(1).cpu().float()
            v_before = v_raw_both[:m_sw]
            v_after = v_raw_both[m_sw:]
            sigma_after_norm = std_norm_both[m_sw:]
        finally:
            critic.train(was_training)

    # Map switch step -> (v_before, v_after, effective blend weight lam * w_j)
    sw_map: dict[int, tuple[float, float, float]] = {}
    for j, tau in enumerate(switch_steps):
        if mode == "trunc":
            w_j = 0.0
        elif mode == "telescope":
            w_j = lam
        else:
            w_j = lam * math.exp(-float(sigma_after_norm[j].item()) / max(uncertainty_tau, 1e-4))
        sw_map[tau] = (float(v_before[j].item()), float(v_after[j].item()), w_j)

    # Exact unified O(T) backward recursion!
    targets = torch.zeros(n_t, dtype=torch.float32)
    acc = 0.0
    for t in range(n_t - 1, -1, -1):
        acc = float(rews[t].item()) + (0.0 if float(terms[t].item()) > 0.5 else gamma * acc)
        targets[t] = acc
        if t in sw_map:
            vb, va, w_j = sw_map[t]
            acc = vb + w_j * (acc - va)

    return targets, torch.ones(n_t, dtype=torch.float32), segments


def ingest_switched_trajectories(
    buffer: SequenceTrajectoryBuffer,
    switched_trajs: Sequence[dict],
    pool_params: torch.Tensor | Sequence[torch.Tensor],
    critic: StrategyCriticEnsemble | None,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
    device: torch.device,
    bootstrap_mode: str = "blend",
    gamma: float = 0.99,
    switch_lambda: float = 1.0,
    pool_spec: PolicyGraphSpec | None = None,
    pool_specs: Sequence[PolicyGraphSpec] | None = None,
) -> int:
    """Reconstruct switched return targets and ingest each policy-pure segment into SequenceTrajectoryBuffer."""
    from policy_nas import arch_dict_from_spec

    total_added = 0
    n_pool = len(pool_specs) if pool_specs is not None else int(pool_params.shape[0])  # type: ignore[union-attr]
    if pool_specs is not None:
        pool_arch_dicts = [arch_dict_from_spec(sp) for sp in pool_specs]
    elif pool_spec is not None:
        pool_arch_dicts = [arch_dict_from_spec(pool_spec)] * n_pool
    else:
        pool_arch_dicts = None

    # Pre-encode the entire pool ONCE for the whole batch of switched trajectories (huge speedup for 20-40 switches/ep!)
    cached_pool_ro = None
    if critic is not None and critic.has_state_critic and bootstrap_mode != "none" and len(switched_trajs) > 0:
        was_training = critic.training
        critic.eval()
        try:
            with torch.no_grad():
                if pool_specs is not None:
                    cached_pool_ro = critic.encode_policy_readouts_hetero(
                        pool_specs, [pool_params[i].to(device) for i in range(n_pool)]
                    )
                else:
                    assert isinstance(pool_params, torch.Tensor)
                    cached_pool_ro = critic.encode_policy_readouts(pool_params.to(device), spec=pool_spec)
        finally:
            critic.train(was_training)

    for tr in switched_trajs:
        if not tr or "obs" not in tr or "step_policy_idx" not in tr:
            continue
        obs = torch.as_tensor(tr["obs"], dtype=torch.float32).reshape(-1, buffer.obs_dim)
        next_obs = torch.as_tensor(tr["next_obs"], dtype=torch.float32).reshape(-1, buffer.obs_dim)
        act_cols = 1 if buffer.action_type == "discrete" else buffer.action_dim
        action = torch.as_tensor(tr["action"], dtype=torch.float32).reshape(-1, act_cols)
        reward = torch.as_tensor(tr["reward"], dtype=torch.float32).reshape(-1)
        terminated = torch.as_tensor(tr["terminated"], dtype=torch.float32).reshape(-1)
        pids = torch.as_tensor(tr["step_policy_idx"], dtype=torch.long).reshape(-1)
        if obs.shape[0] < 2:
            continue

        targets, mc_mask, segments = compute_switched_return_targets(
            obs=obs,
            reward=reward,
            terminated=terminated,
            step_policy_idx=pids,
            pool_params=pool_params,
            critic=critic,
            obs_mean=obs_mean,
            obs_std=obs_std,
            device=device,
            mode=bootstrap_mode,
            gamma=gamma,
            switch_lambda=switch_lambda,
            cached_pool_readouts=cached_pool_ro,
            pool_spec=pool_spec,
            pool_specs=pool_specs,
        )
        seg_dicts = []
        for s_start, s_end, pid in segments:
            if s_end - s_start < 2 or pid < 0 or pid >= n_pool:
                continue
            seg_dicts.append(
                {
                    "obs": obs[s_start:s_end],
                    "next_obs": next_obs[s_start:s_end],
                    "action": action[s_start:s_end],
                    "reward": reward[s_start:s_end],
                    "terminated": terminated[s_start:s_end],
                    "rtg": targets[s_start:s_end],
                    "mc_mask": mc_mask[s_start:s_end],
                    "init_obs": obs[s_start],
                    "init_action": action[s_start],
                    "init_rtg": targets[s_start],
                    "is_switched_seg": 1,
                    "policy_idx": torch.tensor(pid, dtype=torch.long),
                }
            )
        if seg_dicts:
            total_added += buffer.add_trajectories(seg_dicts, pool_params, arch_dicts=pool_arch_dicts)
    return total_added


def distill_switched_trajectories(
    init_theta: torch.Tensor,
    winning_trajs: Sequence[dict],
    critic: StrategyCriticEnsemble,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
    action_low: np.ndarray | None,
    action_high: np.ndarray | None,
    action_type: str,
    action_dim: int,
    device: torch.device,
    num_steps: int = 30,
    lr: float = 3e-3,
    q_refine_weight: float = 0.05,
    max_rel_radius: float = 0.35,
    param_scale: torch.Tensor | None = None,
    target_spec: PolicyGraphSpec | None = None,
) -> torch.Tensor:
    """R21c: Distill high-return switched GPI trajectories into a SINGLE deployable policy theta_distill."""
    active_spec = critic.graph_spec if target_spec is None else target_spec
    obs_list, act_list = [], []
    for tr in winning_trajs:
        if not tr or "obs" not in tr:
            continue
        o = torch.as_tensor(tr["obs"], dtype=torch.float32)
        a = torch.as_tensor(tr["action"], dtype=torch.float32)
        if o.shape[0] < 2:
            continue
        obs_list.append(o)
        act_list.append(a)
    if not obs_list:
        return init_theta.detach().cpu().clone()

    obs_all = normalize_obs_tensor(torch.cat(obs_list, dim=0).to(device), obs_mean, obs_std)
    if action_type == "discrete":
        act_all = torch.cat([a.reshape(-1) for a in act_list], dim=0).long().to(device)
    else:
        act_raw = torch.cat([a.reshape(-1, action_dim) for a in act_list], dim=0).to(device)
        act_all = normalize_action_tensor(act_raw, action_type, action_dim, action_low, action_high)

    was_training = critic.training
    prev_req = [p.requires_grad for p in critic.parameters()]
    critic.eval()
    for p in critic.parameters():
        p.requires_grad_(False)

    try:
        anchor = init_theta.detach().to(device, dtype=torch.float32)
        p_var = anchor.clone().requires_grad_(True)
        opt = torch.optim.Adam([p_var], lr=lr)
        scale_dev = None if param_scale is None else param_scale.detach().to(device=device, dtype=torch.float32)
        safe_scale = None if scale_dev is None else scale_dev.clamp(min=1e-3)
        rel_scale = None if safe_scale is None else (safe_scale / safe_scale.mean().clamp(min=1e-6))
        max_r = max_rel_radius * max(float(anchor.norm().item()), 1.0)
        n_tot = int(obs_all.shape[0])
        mb = min(64, n_tot)

        for _ in range(num_steps):
            idx = torch.randint(0, n_tot, (mb,), device=device)
            o_mb = obs_all[idx]
            a_mb = act_all[idx]
            flat_b = p_var.unsqueeze(0)
            logits = batched_policy_logits(flat_b, active_spec, o_mb.unsqueeze(0)).squeeze(0)
            if action_type == "discrete":
                bc_loss = F.cross_entropy(logits, a_mb)
            else:
                bc_loss = F.smooth_l1_loss(torch.tanh(logits), a_mb, beta=0.5)

            loss = bc_loss
            if q_refine_weight > 0.0 and critic.has_state_critic:
                q_obs = o_mb[: min(16, mb)].unsqueeze(0)
                q_act = torch.tanh(logits[: min(16, mb)]).unsqueeze(0) if action_type == "continuous" else F.softmax(logits[: min(16, mb)], dim=-1).unsqueeze(0)
                _, _, q_lcb = _forward_state_q_with_grad_control(
                    critic, flat_b, q_obs, q_act, lcb_beta=0.5, use_param_grad=True, spec=active_spec
                )
                loss = loss - q_refine_weight * q_lcb.mean()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_var], 2.0)
            prev_p = p_var.detach().clone()
            opt.step()
            if rel_scale is not None:
                with torch.no_grad():
                    p_var.copy_(prev_p + (p_var - prev_p) * rel_scale)

            with torch.no_grad():
                delta = p_var - anchor
                norm = delta.norm().clamp(min=1e-8)
                if float(norm.item()) > max_r:
                    p_var.copy_(anchor + delta * (max_r / norm))

        return p_var.detach().cpu()
    finally:
        for p, req in zip(critic.parameters(), prev_req):
            p.requires_grad_(req)
        critic.train(was_training)


def distill_population_gpi(
    init_theta: torch.Tensor,
    pop_params: torch.Tensor | Sequence[torch.Tensor],
    critic: StrategyCriticEnsemble,
    buffer: SequenceTrajectoryBuffer,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
    action_type: str,
    device: torch.device,
    num_states: int = 256,
    num_steps: int = 32,
    lr: float = 3e-3,
    lcb_beta: float = 0.5,
    max_rel_radius: float = 0.35,
    param_scale: torch.Tensor | None = None,
    pop_specs: Sequence[PolicyGraphSpec] | None = None,
    target_spec: PolicyGraphSpec | None = None,
) -> torch.Tensor:
    """Pure Off-Policy Population GPI Stitching across a diverse elite population (discrete & continuous unified).

    For M states sampled from the off-policy buffer, evaluates V_psi^LCB(s, theta_k) across all K elites in one
    vectorized pass, selects the state-wise best specialist theta*(s) = argmax_k V_psi^LCB(s, theta_k), and distills
    pi_{theta*(s)}(s) into a single deployable candidate policy in function space (immune to neuron permutations
    and seamlessly bridging heterogeneous NAS architectures when `pop_specs` is provided).
    """
    k_pop = int(pop_params.shape[0]) if isinstance(pop_params, torch.Tensor) else len(pop_params)
    if k_pop < 2 or len(buffer) == 0 or not critic.has_state_critic:
        return init_theta.detach().cpu().clone()

    was_training = critic.training
    prev_req = [p.requires_grad for p in critic.parameters()]
    critic.eval()
    for p in critic.parameters():
        p.requires_grad_(False)

    active_target_spec = critic.graph_spec if target_spec is None else target_spec

    try:
        with torch.no_grad():
            raw_s = buffer.sample_states(num_states, device=device, init_frac=0.25)
            if raw_s.shape[0] < 4:
                return init_theta.detach().cpu().clone()
            norm_s = normalize_obs_tensor(raw_s, obs_mean, obs_std)  # [M, D_obs]
            m_states = int(norm_s.shape[0])
            obs_km = norm_s.unsqueeze(0).expand(k_pop, -1, -1)

            if pop_specs is not None:
                from rssm_world_model import _compute_hetero_action_dist

                pop_list_dev = [p.detach().to(device=device, dtype=torch.float32) for p in pop_params]
                ro_pop = critic.encode_policy_readouts_hetero(pop_specs, pop_list_dev)
                pop_acts = _compute_hetero_action_dist(pop_specs, pop_list_dev, obs_km, action_type)  # [K, M, A]
                _, _, v_lcb = critic.forward_state_v_lcb_from_readout(
                    readouts=ro_pop,
                    flat_params=None,
                    norm_obs=norm_s,
                    lcb_beta=lcb_beta,
                    target=False,
                    act_dist=pop_acts,
                )  # [K, M]
            else:
                pop_dev = pop_params.detach().to(device=device, dtype=torch.float32)  # [K, P]
                ro_pop = critic.encode_policy_readouts(pop_dev, spec=active_target_spec)
                pop_acts = batched_policy_action_dist(pop_dev, active_target_spec, obs_km, action_type)  # [K, M, A]
                _, _, v_lcb = critic.forward_state_v_lcb_from_readout(
                    readouts=ro_pop,
                    flat_params=pop_dev,
                    norm_obs=norm_s,
                    lcb_beta=lcb_beta,
                    target=False,
                    spec=active_target_spec,
                    act_dist=pop_acts,
                )  # [K, M]
            best_k = v_lcb.argmax(dim=0)  # [M]
            m_idx = torch.arange(m_states, device=device)

            # Emphasize states where another specialist beats incumbent (index 0) while preserving full state coverage
            best_v = v_lcb[best_k, m_idx]
            gain = (best_v - v_lcb[0]).clamp(min=0.0)
            state_w = 1.0 + gain / (gain.mean().clamp(min=0.1))  # [M]
            state_w = state_w / state_w.mean().clamp(min=1e-6)

            target_acts = pop_acts[best_k, m_idx].detach()  # [M, A]

        anchor = init_theta.detach().to(device=device, dtype=torch.float32)
        p_var = anchor.clone().requires_grad_(True)
        opt = torch.optim.Adam([p_var], lr=lr)
        scale_dev = None if param_scale is None else param_scale.detach().to(device=device, dtype=torch.float32)
        safe_scale = None if scale_dev is None else scale_dev.clamp(min=1e-3)
        rel_scale = None if safe_scale is None else (safe_scale / safe_scale.mean().clamp(min=1e-6))
        max_r = max_rel_radius * max(float(anchor.norm().item()), 1.0)
        mb = min(64, m_states)

        for _ in range(num_steps):
            idx = torch.randint(0, m_states, (mb,), device=device)
            o_mb = norm_s[idx]
            t_mb = target_acts[idx]
            w_mb = state_w[idx]
            logits = batched_policy_logits(p_var.unsqueeze(0), active_target_spec, o_mb.unsqueeze(0)).squeeze(0)
            if action_type == "discrete":
                per_s = -(t_mb * F.log_softmax(logits, dim=-1)).sum(dim=-1)
            else:
                per_s = F.smooth_l1_loss(torch.tanh(logits), t_mb, beta=0.5, reduction="none").mean(dim=-1)
            loss = (per_s * w_mb).mean()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_var], 2.0)
            prev_p = p_var.detach().clone()
            opt.step()
            if rel_scale is not None:
                with torch.no_grad():
                    p_var.copy_(prev_p + (p_var - prev_p) * rel_scale)
            with torch.no_grad():
                delta = p_var - anchor
                norm = delta.norm().clamp(min=1e-8)
                if float(norm.item()) > max_r:
                    p_var.copy_(anchor + delta * (max_r / norm))

        return p_var.detach().cpu()
    finally:
        for p, req in zip(critic.parameters(), prev_req):
            p.requires_grad_(req)
        critic.train(was_training)

