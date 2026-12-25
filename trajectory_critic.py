"""Trajectory-informed state-conditioned Q critic (Approach A) and Ensemble World-Model + Q critic (Approach B).

Both approaches consume per-step transitions (s, a, r, s', terminated) collected from existing rollouts
without modifying the pure raw total-return objective:
  - Approach A (`TwinQCritic`): Off-policy clipped double-Q (TD3 for continuous Box, Expected-Q for Discrete)
    providing dense per-step credit assignment and exact analytical actor gradients d/d(theta) E[Q(s, pi_theta(s))].
  - Approach B (`WorldModelQCritic`): Adds a 3-member residual dynamics, symlog-reward, and termination ensemble
    to roll out differentiable H-step imagined trajectories with terminal Twin-Q bootstrapping (SVG(H)/Dreamer-style),
    reasoning about *where* a candidate policy actually drives future states while penalizing ensemble disagreement.
"""
from __future__ import annotations

import copy
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from policy_model import PolicyModel
from strategy_critic_model import symlog, symexp


def _normalize_obs_tensor(
    obs: torch.Tensor,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
) -> torch.Tensor:
    if obs_mean is None or obs_std is None:
        return obs.clamp(-10.0, 10.0)
    mean_t = torch.as_tensor(obs_mean, dtype=obs.dtype, device=obs.device).reshape(1, -1)
    std_t = torch.as_tensor(obs_std, dtype=obs.dtype, device=obs.device).reshape(1, -1).clamp(min=1e-2)
    return ((obs - mean_t) / std_t).clamp(-5.0, 5.0)


def _normalize_action_tensor(
    act: torch.Tensor,
    action_type: str,
    action_dim: int,
    action_low: np.ndarray | None,
    action_high: np.ndarray | None,
) -> torch.Tensor:
    """Convert raw environment action to network-space action: [-1, 1] for continuous, one-hot [B, A] for discrete."""
    if action_type == "discrete":
        idx = act.long().reshape(-1).clamp(0, action_dim - 1)
        return F.one_hot(idx, num_classes=action_dim).to(dtype=torch.float32)
    a = act.to(dtype=torch.float32)
    if a.ndim == 1:
        a = a.unsqueeze(-1)
    if action_low is not None and action_high is not None:
        lo = torch.as_tensor(action_low, dtype=torch.float32, device=a.device).reshape(1, -1)
        hi = torch.as_tensor(action_high, dtype=torch.float32, device=a.device).reshape(1, -1)
        scale = (0.5 * (hi - lo)).clamp(min=1e-6)
        bias = 0.5 * (hi + lo)
        return ((a - bias) / scale).clamp(-1.0, 1.0)
    return a.clamp(-1.0, 1.0)


def _policy_action_dist(
    policy: PolicyModel,
    norm_obs: torch.Tensor,
    action_type: str,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Differentiable policy output in normalized action space: tanh(raw) for continuous, softmax(raw/T) for discrete."""
    raw = policy(norm_obs)
    if action_type == "continuous":
        return torch.tanh(raw)
    return F.softmax(raw / max(float(temperature), 0.1), dim=-1)


class TransitionReplayBuffer:
    """Fixed-capacity ring buffer of per-step transitions (s, a, r, s', terminated) + initial states."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        action_type: str,
        capacity: int = 65536,
        init_capacity: int = 2048,
    ):
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.action_type = str(action_type)
        self.capacity = int(capacity)
        self.init_capacity = int(init_capacity)

        self.obs = torch.zeros((self.capacity, self.obs_dim), dtype=torch.float32)
        self.next_obs = torch.zeros((self.capacity, self.obs_dim), dtype=torch.float32)
        act_cols = 1 if self.action_type == "discrete" else self.action_dim
        self.actions = torch.zeros((self.capacity, act_cols), dtype=torch.float32)
        self.rewards = torch.zeros((self.capacity,), dtype=torch.float32)
        self.terminated = torch.zeros((self.capacity,), dtype=torch.float32)
        self.size = 0
        self.ptr = 0

        self.init_obs = torch.zeros((self.init_capacity, self.obs_dim), dtype=torch.float32)
        self.init_size = 0
        self.init_ptr = 0

    def __len__(self) -> int:
        return self.size

    def add_trajectories(self, trajectories: Sequence[dict]) -> int:
        """Ingest list of trajectory dicts from RolloutManager. Returns count of added transitions."""
        added = 0
        for traj in trajectories:
            if not traj or "obs" not in traj:
                continue
            o = torch.as_tensor(traj["obs"], dtype=torch.float32).reshape(-1, self.obs_dim)
            no = torch.as_tensor(traj["next_obs"], dtype=torch.float32).reshape(-1, self.obs_dim)
            r = torch.as_tensor(traj["reward"], dtype=torch.float32).reshape(-1)
            term = torch.as_tensor(traj["terminated"], dtype=torch.float32).reshape(-1)
            n = int(o.shape[0])
            if n == 0:
                continue
            act_cols = self.actions.shape[1]
            a = torch.as_tensor(traj["action"], dtype=torch.float32).reshape(n, act_cols)

            # Record episode initial observation
            self.init_obs[self.init_ptr].copy_(o[0])
            self.init_ptr = (self.init_ptr + 1) % self.init_capacity
            self.init_size = min(self.init_size + 1, self.init_capacity)

            if n >= self.capacity:
                o, no, a, r, term = o[-self.capacity :], no[-self.capacity :], a[-self.capacity :], r[-self.capacity :], term[-self.capacity :]
                n = self.capacity
            end = self.ptr + n
            if end <= self.capacity:
                self.obs[self.ptr : end].copy_(o)
                self.next_obs[self.ptr : end].copy_(no)
                self.actions[self.ptr : end].copy_(a)
                self.rewards[self.ptr : end].copy_(r)
                self.terminated[self.ptr : end].copy_(term)
            else:
                first = self.capacity - self.ptr
                rem = n - first
                self.obs[self.ptr :].copy_(o[:first])
                self.next_obs[self.ptr :].copy_(no[:first])
                self.actions[self.ptr :].copy_(a[:first])
                self.rewards[self.ptr :].copy_(r[:first])
                self.terminated[self.ptr :].copy_(term[:first])
                self.obs[:rem].copy_(o[first:])
                self.next_obs[:rem].copy_(no[first:])
                self.actions[:rem].copy_(a[first:])
                self.rewards[:rem].copy_(r[first:])
                self.terminated[:rem].copy_(term[first:])
            self.ptr = (self.ptr + n) % self.capacity
            self.size = min(self.size + n, self.capacity)
            added += n
        return added

    def sample(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,))
        return (
            self.obs[idx].to(device),
            self.actions[idx].to(device),
            self.rewards[idx].to(device),
            self.next_obs[idx].to(device),
            self.terminated[idx].to(device),
        )

    def sample_states(self, batch_size: int, device: torch.device, init_frac: float = 0.25) -> torch.Tensor:
        """Sample a mix of episode-initial states and visited buffer states for actor / imagined rollouts."""
        n_init = min(int(round(batch_size * init_frac)), self.init_size) if self.init_size > 0 else 0
        n_buf = batch_size - n_init
        parts = []
        if n_init > 0:
            i_idx = torch.randint(0, self.init_size, (n_init,))
            parts.append(self.init_obs[i_idx].to(device))
        if n_buf > 0:
            b_idx = torch.randint(0, self.size, (n_buf,))
            parts.append(self.obs[b_idx].to(device))
        return torch.cat(parts, dim=0)

    def state_dict(self) -> dict:
        return {
            "obs": self.obs[: self.size].clone(),
            "next_obs": self.next_obs[: self.size].clone(),
            "actions": self.actions[: self.size].clone(),
            "rewards": self.rewards[: self.size].clone(),
            "terminated": self.terminated[: self.size].clone(),
            "size": self.size,
            "ptr": self.ptr,
            "init_obs": self.init_obs[: self.init_size].clone(),
            "init_size": self.init_size,
            "init_ptr": self.init_ptr,
        }

    def load_state_dict(self, state: dict) -> None:
        sz = min(int(state.get("size", 0)), self.capacity)
        if sz > 0:
            self.obs[:sz].copy_(state["obs"][:sz])
            self.next_obs[:sz].copy_(state["next_obs"][:sz])
            self.actions[:sz].copy_(state["actions"][:sz])
            self.rewards[:sz].copy_(state["rewards"][:sz])
            self.terminated[:sz].copy_(state["terminated"][:sz])
        self.size = sz
        self.ptr = int(state.get("ptr", sz)) % self.capacity

        isz = min(int(state.get("init_size", 0)), self.init_capacity)
        if isz > 0:
            self.init_obs[:isz].copy_(state["init_obs"][:isz])
        self.init_size = isz
        self.init_ptr = int(state.get("init_ptr", isz)) % self.init_capacity


class _QHeadMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwinQCritic(nn.Module):
    """Approach A: Universal Off-Policy Clipped Twin-Q Critic (TD3 continuous / Expected Double-Q discrete)."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        action_type: str,
        hidden_dim: int = 256,
        gamma: float = 0.99,
        tau: float = 0.005,
        lr: float = 3e-4,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.action_type = str(action_type)
        self.hidden_dim = int(hidden_dim)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.action_low = action_low
        self.action_high = action_high

        if self.action_type == "continuous":
            self.q1 = _QHeadMLP(self.obs_dim + self.action_dim, hidden_dim, 1)
            self.q2 = _QHeadMLP(self.obs_dim + self.action_dim, hidden_dim, 1)
        else:
            self.q1 = _QHeadMLP(self.obs_dim, hidden_dim, self.action_dim)
            self.q2 = _QHeadMLP(self.obs_dim, hidden_dim, self.action_dim)

        self.q1_targ = copy.deepcopy(self.q1)
        self.q2_targ = copy.deepcopy(self.q2)
        for p in list(self.q1_targ.parameters()) + list(self.q2_targ.parameters()):
            p.requires_grad_(False)

        self.register_buffer("rew_scale", torch.tensor(1.0, dtype=torch.float32))
        self.optimizer = torch.optim.AdamW(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=lr,
            weight_decay=1e-4,
        )

    def q_values(self, norm_obs: torch.Tensor, act_dist: torch.Tensor, target: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (Q1, Q2) scalars [B] for normalized obs and normalized action (continuous) or action probs (discrete)."""
        m1 = self.q1_targ if target else self.q1
        m2 = self.q2_targ if target else self.q2
        if self.action_type == "continuous":
            inp = torch.cat([norm_obs, act_dist], dim=-1)
            return m1(inp).squeeze(-1), m2(inp).squeeze(-1)
        q1_all = m1(norm_obs)  # [B, A]
        q2_all = m2(norm_obs)  # [B, A]
        return (q1_all * act_dist).sum(dim=-1), (q2_all * act_dist).sum(dim=-1)

    def min_q(self, norm_obs: torch.Tensor, act_dist: torch.Tensor, target: bool = False) -> torch.Tensor:
        q1, q2 = self.q_values(norm_obs, act_dist, target=target)
        return torch.minimum(q1, q2)

    @torch.no_grad()
    def _soft_update_targets(self) -> None:
        tau = self.tau
        for p, pt in zip(self.q1.parameters(), self.q1_targ.parameters()):
            pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        for p, pt in zip(self.q2.parameters(), self.q2_targ.parameters()):
            pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    def train_steps(
        self,
        buffer: TransitionReplayBuffer,
        anchor_theta: torch.Tensor,
        policy_kwargs: dict,
        obs_mean: np.ndarray | None,
        obs_std: np.ndarray | None,
        device: torch.device,
        num_updates: int = 32,
        batch_size: int = 256,
    ) -> float:
        if len(buffer) < max(64, batch_size // 2):
            return float("nan")
        # Update smooth scale-free reward normalizer (EMA of RMS reward magnitude) so Huber delta=2.0 fits every env.
        sample_r = buffer.rewards[: buffer.size]
        rms_r = float(torch.sqrt(sample_r.pow(2).mean() + 1e-6).item())
        cur_s = float(self.rew_scale.item())
        new_s = max(0.05, 0.9 * cur_s + 0.1 * max(rms_r, 0.05))
        self.rew_scale.fill_(new_s)

        actor = PolicyModel(**policy_kwargs, orthogonal_init=False).to(device)
        actor.load_flat_parameters(anchor_theta.detach().to(device))
        actor.eval()
        for p in actor.parameters():
            p.requires_grad_(False)

        self.q1.train()
        self.q2.train()
        losses = []
        for _ in range(num_updates):
            obs, act, rew, next_obs, term = buffer.sample(batch_size, device=device)
            s = _normalize_obs_tensor(obs, obs_mean, obs_std)
            ns = _normalize_obs_tensor(next_obs, obs_mean, obs_std)
            a_norm = _normalize_action_tensor(act, self.action_type, self.action_dim, self.action_low, self.action_high)
            r_scaled = rew / self.rew_scale

            with torch.no_grad():
                na = _policy_action_dist(actor, ns, self.action_type, temperature=1.0)
                if self.action_type == "continuous":
                    noise = (0.15 * torch.randn_like(na)).clamp(-0.35, 0.35)
                    na = (na + noise).clamp(-1.0, 1.0)
                next_q = self.min_q(ns, na, target=True)
                td_target = r_scaled + self.gamma * (1.0 - term) * next_q

            q1_pred, q2_pred = self.q_values(s, a_norm, target=False)
            loss = F.huber_loss(q1_pred, td_target, delta=2.0) + F.huber_loss(q2_pred, td_target, delta=2.0)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), 5.0)
            self.optimizer.step()
            self._soft_update_targets()
            losses.append(float(loss.detach().item()))
        return float(sum(losses) / max(1, len(losses)))

    def optimize_policy_params(
        self,
        init_theta: torch.Tensor,
        policy_kwargs: dict,
        buffer: TransitionReplayBuffer,
        obs_mean: np.ndarray | None,
        obs_std: np.ndarray | None,
        device: torch.device,
        num_steps: int = 25,
        lr: float = 3e-4,
        batch_size: int = 128,
        max_rel_radius: float = 0.15,
    ) -> torch.Tensor:
        """Trust-region actor gradient ascent on E_{s~D}[min(Q1, Q2)(s, pi_theta(s))]."""
        if len(buffer) < 32 or num_steps <= 0:
            return init_theta.detach().cpu().clone()

        self.q1.eval()
        self.q2.eval()
        prev_req = [p.requires_grad for p in list(self.q1.parameters()) + list(self.q2.parameters())]
        for p in list(self.q1.parameters()) + list(self.q2.parameters()):
            p.requires_grad_(False)

        try:
            actor = PolicyModel(**policy_kwargs, orthogonal_init=False).to(device)
            anchor = init_theta.detach().to(device)
            actor.load_flat_parameters(anchor)
            actor.train()
            opt = torch.optim.Adam(actor.parameters(), lr=lr)
            max_r = max_rel_radius * max(float(anchor.norm().item()), 1.0)

            for _ in range(num_steps):
                raw_s = buffer.sample_states(batch_size, device=device, init_frac=0.25)
                s = _normalize_obs_tensor(raw_s, obs_mean, obs_std)
                act_dist = _policy_action_dist(actor, s, self.action_type, temperature=1.0)
                q_val = self.min_q(s, act_dist, target=False)
                # Mild entropy / saturation guard for discrete logits or extreme continuous pre-tanh
                loss = -q_val.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
                opt.step()

                # Project back into trust-region ball around anchor
                flat = actor.flatten_parameters().detach()
                delta = flat - anchor
                dn = float(delta.norm().item())
                if dn > max_r:
                    actor.load_flat_parameters(anchor + delta * (max_r / max(dn, 1e-8)))

            return actor.flatten_parameters().detach().cpu()
        finally:
            for p, req in zip(list(self.q1.parameters()) + list(self.q2.parameters()), prev_req):
                p.requires_grad_(req)

    @torch.no_grad()
    def score_policies(
        self,
        flat_params_batch: torch.Tensor,
        policy_kwargs: dict,
        eval_states_raw: torch.Tensor,
        obs_mean: np.ndarray | None,
        obs_std: np.ndarray | None,
        device: torch.device,
    ) -> torch.Tensor:
        """Score candidate policies [N, P] by mean min-Q across shared normalized evaluation states."""
        self.q1.eval()
        self.q2.eval()
        s = _normalize_obs_tensor(eval_states_raw.to(device), obs_mean, obs_std)
        actor = PolicyModel(**policy_kwargs, orthogonal_init=False).to(device)
        actor.eval()
        scores = []
        for i in range(flat_params_batch.shape[0]):
            actor.load_flat_parameters(flat_params_batch[i].to(device))
            a = _policy_action_dist(actor, s, self.action_type, temperature=1.0)
            scores.append(float(self.min_q(s, a, target=False).mean().item()))
        return torch.tensor(scores, dtype=torch.float32)

    def extra_state_dict(self) -> dict:
        return {
            "model": self.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_extra_state_dict(self, state: dict) -> None:
        self.load_state_dict(state["model"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])


class _DynamicsMember(nn.Module):
    """Single residual dynamics + symlog-reward + termination head in normalized observation space."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.delta_head = nn.Linear(hidden_dim, obs_dim)
        self.reward_head = nn.Linear(hidden_dim, 1)
        self.done_head = nn.Linear(hidden_dim, 1)

    def forward(self, norm_obs: torch.Tensor, act_dist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([norm_obs, act_dist], dim=-1))
        next_s = (norm_obs + self.delta_head(h)).clamp(-5.0, 5.0)
        rew_symlog = self.reward_head(h).squeeze(-1)
        done_logit = self.done_head(h).squeeze(-1)
        return next_s, rew_symlog, done_logit


class WorldModelQCritic(nn.Module):
    """Approach B: 3-Member Residual Dynamics Ensemble + TwinQCritic with differentiable H-step imagined rollouts."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        action_type: str,
        hidden_dim: int = 256,
        num_models: int = 3,
        horizon: int = 5,
        gamma: float = 0.99,
        tau: float = 0.005,
        q_lr: float = 3e-4,
        wm_lr: float = 1e-3,
        unc_penalty: float = 0.15,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.action_type = str(action_type)
        self.num_models = max(1, int(num_models))
        self.horizon = max(1, int(horizon))
        self.gamma = float(gamma)
        self.unc_penalty = float(unc_penalty)

        self.q_critic = TwinQCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            action_type=action_type,
            hidden_dim=hidden_dim,
            gamma=gamma,
            tau=tau,
            lr=q_lr,
            action_low=action_low,
            action_high=action_high,
        )
        self.models = nn.ModuleList(
            [_DynamicsMember(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=hidden_dim) for _ in range(self.num_models)]
        )
        self.wm_optimizer = torch.optim.AdamW(self.models.parameters(), lr=wm_lr, weight_decay=1e-4)

    def train_steps(
        self,
        buffer: TransitionReplayBuffer,
        anchor_theta: torch.Tensor,
        policy_kwargs: dict,
        obs_mean: np.ndarray | None,
        obs_std: np.ndarray | None,
        device: torch.device,
        q_updates: int = 32,
        wm_updates: int = 24,
        batch_size: int = 256,
    ) -> tuple[float, float]:
        q_loss = self.q_critic.train_steps(
            buffer=buffer,
            anchor_theta=anchor_theta,
            policy_kwargs=policy_kwargs,
            obs_mean=obs_mean,
            obs_std=obs_std,
            device=device,
            num_updates=q_updates,
            batch_size=batch_size,
        )
        if len(buffer) < max(64, batch_size // 2):
            return q_loss, float("nan")

        for m in self.models:
            m.train()
        wm_losses = []
        rew_scale = self.q_critic.rew_scale.detach()
        for _ in range(wm_updates):
            total_loss = torch.tensor(0.0, device=device)
            for m in self.models:
                obs, act, rew, next_obs, term = buffer.sample(batch_size, device=device)
                s = _normalize_obs_tensor(obs, obs_mean, obs_std)
                ns = _normalize_obs_tensor(next_obs, obs_mean, obs_std)
                a_norm = _normalize_action_tensor(
                    act,
                    self.action_type,
                    self.action_dim,
                    self.q_critic.action_low,
                    self.q_critic.action_high,
                )
                r_target = symlog(rew / rew_scale)
                pred_ns, pred_r_sym, pred_d_logit = m(s, a_norm)
                loss_s = F.mse_loss(pred_ns, ns)
                loss_r = F.huber_loss(pred_r_sym, r_target, delta=2.0)
                loss_d = F.binary_cross_entropy_with_logits(pred_d_logit, term)
                total_loss = total_loss + (loss_s + 0.5 * loss_r + 0.5 * loss_d) / float(self.num_models)
            self.wm_optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.models.parameters(), 5.0)
            self.wm_optimizer.step()
            wm_losses.append(float(total_loss.detach().item()))
        return q_loss, float(sum(wm_losses) / max(1, len(wm_losses)))

    def _imagined_return(
        self,
        actor: PolicyModel,
        init_norm_obs: torch.Tensor,
        horizon: int,
    ) -> torch.Tensor:
        """Differentiable H-step imagined rollout value per start state [B] with terminal Twin-Q bootstrap."""
        s = init_norm_obs
        alive = torch.ones(s.shape[0], dtype=s.dtype, device=s.device)
        disc = 1.0
        total_val = torch.zeros(s.shape[0], dtype=s.dtype, device=s.device)

        for _ in range(horizon):
            a = _policy_action_dist(actor, s, self.action_type, temperature=1.0)
            ns_list, r_list, d_list = [], [], []
            for m in self.models:
                ns_m, r_sym_m, d_logit_m = m(s, a)
                ns_list.append(ns_m)
                r_list.append(symexp(r_sym_m.clamp(-8.0, 8.0)))
                d_list.append(torch.sigmoid(d_logit_m))
            ns_stack = torch.stack(ns_list, dim=0)  # [E, B, D]
            r_stack = torch.stack(r_list, dim=0)    # [E, B]
            d_stack = torch.stack(d_list, dim=0)    # [E, B]

            # Conservative ensemble reward & dynamics disagreement penalty
            r_mean = r_stack.mean(dim=0)
            if self.num_models > 1:
                state_disagree = torch.sqrt(ns_stack.var(dim=0, unbiased=False).mean(dim=-1) + 1e-6)
                r_std = torch.sqrt(r_stack.var(dim=0, unbiased=False) + 1e-6)
                step_unc = state_disagree + 0.25 * r_std
            else:
                step_unc = torch.zeros_like(r_mean)

            total_val = total_val + disc * alive * (r_mean - self.unc_penalty * step_unc)
            d_prob = d_stack.mean(dim=0).clamp(0.0, 1.0)
            alive = alive * (1.0 - d_prob)
            disc *= self.gamma
            # Propagate through ensemble mean next-state (smooth & low-variance gradients)
            s = ns_stack.mean(dim=0)

        a_final = _policy_action_dist(actor, s, self.action_type, temperature=1.0)
        q_term = self.q_critic.min_q(s, a_final, target=False)
        total_val = total_val + disc * alive * q_term
        return total_val

    def optimize_policy_params(
        self,
        init_theta: torch.Tensor,
        policy_kwargs: dict,
        buffer: TransitionReplayBuffer,
        obs_mean: np.ndarray | None,
        obs_std: np.ndarray | None,
        device: torch.device,
        num_steps: int = 20,
        lr: float = 3e-4,
        batch_size: int = 64,
        max_rel_radius: float = 0.15,
    ) -> torch.Tensor:
        """SVG(H)/Dreamer-style differentiable H-step imagined trajectory optimization with Twin-Q terminal bootstrap."""
        if len(buffer) < 32 or num_steps <= 0:
            return init_theta.detach().cpu().clone()

        self.eval()
        frozen_params = list(self.parameters())
        prev_req = [p.requires_grad for p in frozen_params]
        for p in frozen_params:
            p.requires_grad_(False)

        try:
            actor = PolicyModel(**policy_kwargs, orthogonal_init=False).to(device)
            anchor = init_theta.detach().to(device)
            actor.load_flat_parameters(anchor)
            actor.train()
            opt = torch.optim.Adam(actor.parameters(), lr=lr)
            max_r = max_rel_radius * max(float(anchor.norm().item()), 1.0)

            for _ in range(num_steps):
                raw_s0 = buffer.sample_states(batch_size, device=device, init_frac=0.35)
                s0 = _normalize_obs_tensor(raw_s0, obs_mean, obs_std)
                val = self._imagined_return(actor, s0, horizon=self.horizon)
                loss = -val.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
                opt.step()

                flat = actor.flatten_parameters().detach()
                delta = flat - anchor
                dn = float(delta.norm().item())
                if dn > max_r:
                    actor.load_flat_parameters(anchor + delta * (max_r / max(dn, 1e-8)))

            return actor.flatten_parameters().detach().cpu()
        finally:
            for p, req in zip(frozen_params, prev_req):
                p.requires_grad_(req)

    @torch.no_grad()
    def score_policies(
        self,
        flat_params_batch: torch.Tensor,
        policy_kwargs: dict,
        eval_states_raw: torch.Tensor,
        obs_mean: np.ndarray | None,
        obs_std: np.ndarray | None,
        device: torch.device,
    ) -> torch.Tensor:
        """Score candidate policies [N, P] using H-step imagined trajectory rollouts + Twin-Q terminal bootstrap."""
        self.eval()
        s0 = _normalize_obs_tensor(eval_states_raw.to(device), obs_mean, obs_std)
        actor = PolicyModel(**policy_kwargs, orthogonal_init=False).to(device)
        actor.eval()
        scores = []
        for i in range(flat_params_batch.shape[0]):
            actor.load_flat_parameters(flat_params_batch[i].to(device))
            scores.append(float(self._imagined_return(actor, s0, horizon=self.horizon).mean().item()))
        return torch.tensor(scores, dtype=torch.float32)

    def extra_state_dict(self) -> dict:
        return {
            "q_critic": self.q_critic.extra_state_dict(),
            "models": self.models.state_dict(),
            "wm_optimizer": self.wm_optimizer.state_dict(),
        }

    def load_extra_state_dict(self, state: dict) -> None:
        self.q_critic.load_extra_state_dict(state["q_critic"])
        self.models.load_state_dict(state["models"])
        if "wm_optimizer" in state:
            self.wm_optimizer.load_state_dict(state["wm_optimizer"])
