"""Contiguous trajectory sequence buffer, Dreamer-v3 style RSSM world model, and unified PAVF/RSSM policy optimizers.

Implements BOTH trajectory-informed paradigms from docs/RESEARCH_IDEAS.md cleanly on top of ONE unified
parameter-and-state-conditioned StrategyCriticEnsemble (NO separate bolted-on Twin-Q):
  - Mode `pavf` (Path A): Unified Q_psi(s, a, theta) trained with blended exact MC returns-to-go G_t +
    cross-policy off-policy Bellman stitching at high effective UTD, optimizing theta via the unified 2-term gradient
    (local per-step action credit + global Graph Transformer weight foresight).
  - Mode `rssm` (Path B): Dreamer-v3 style Recurrent State-Space Model (GRU deterministic state + discrete unimix
    categorical latents with straight-through gradients + KL balancing w/ free bits + symlog decoders) trained on
    contiguous un-strided trajectory sequences, unrolling H-step differentiable imagined rollouts bootstrapped
    by the LIVE unified Strategy Critic V_psi(s_H, theta).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from strategy_critic_model import (
    StrategyCriticEnsemble,
    batched_policy_action_dist,
    symlog,
    symexp,
)


def normalize_obs_tensor(
    obs: torch.Tensor,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
) -> torch.Tensor:
    if obs_mean is None or obs_std is None:
        return obs.clamp(-10.0, 10.0)
    mean_t = torch.as_tensor(obs_mean, dtype=obs.dtype, device=obs.device)
    std_t = torch.as_tensor(obs_std, dtype=obs.dtype, device=obs.device).clamp(min=1e-2)
    while mean_t.ndim < obs.ndim:
        mean_t = mean_t.unsqueeze(0)
        std_t = std_t.unsqueeze(0)
    return ((obs - mean_t) / std_t).clamp(-5.0, 5.0)


def normalize_action_tensor(
    act: torch.Tensor,
    action_type: str,
    action_dim: int,
    action_low: np.ndarray | None,
    action_high: np.ndarray | None,
) -> torch.Tensor:
    """Convert raw environment action to [-1, 1] (continuous) or one-hot [..., A] (discrete)."""
    if action_type == "discrete":
        idx = act.long().squeeze(-1).clamp(0, action_dim - 1)
        return F.one_hot(idx, num_classes=action_dim).to(dtype=torch.float32)
    a = act.to(dtype=torch.float32)
    if action_low is not None and action_high is not None:
        lo = torch.as_tensor(action_low, dtype=torch.float32, device=a.device)
        hi = torch.as_tensor(action_high, dtype=torch.float32, device=a.device)
        while lo.ndim < a.ndim:
            lo = lo.unsqueeze(0)
            hi = hi.unsqueeze(0)
        scale = (0.5 * (hi - lo)).clamp(min=1e-6)
        bias = 0.5 * (hi + lo)
        return ((a - bias) / scale).clamp(-1.0, 1.0)
    return a.clamp(-1.0, 1.0)


class SequenceTrajectoryBuffer:
    """Ring buffer storing contiguous trajectory windows paired with exact full-episode RTG and generating policy weights."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        action_type: str,
        param_dim: int,
        max_episodes: int = 400,
    ):
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.action_type = str(action_type)
        self.param_dim = int(param_dim)
        self.max_episodes = int(max_episodes)
        self.episodes: list[dict[str, torch.Tensor]] = []
        self.ptr = 0
        self.total_transitions = 0

    def __len__(self) -> int:
        return len(self.episodes)

    def add_trajectories(
        self,
        trajectories: Sequence[dict],
        candidate_params: torch.Tensor,
    ) -> int:
        """Ingest contiguous trajectory dicts tagged with policy_idx into the ring buffer."""
        added = 0
        for traj in trajectories:
            if not traj or "obs" not in traj:
                continue
            o = torch.as_tensor(traj["obs"], dtype=torch.float32).reshape(-1, self.obs_dim)
            n = int(o.shape[0])
            if n < 2:
                continue
            p_idx = int(torch.as_tensor(traj.get("policy_idx", -1)).item())
            if p_idx < 0 or p_idx >= candidate_params.shape[0]:
                continue
            act_cols = 1 if self.action_type == "discrete" else self.action_dim
            act_t = torch.as_tensor(traj["action"], dtype=torch.float32).reshape(n, act_cols).cpu().clone()
            rtg_t = torch.as_tensor(traj["rtg"], dtype=torch.float32).reshape(n).cpu().clone()
            init_act = (
                torch.as_tensor(traj["init_action"], dtype=torch.float32).reshape(act_cols).cpu().clone()
                if "init_action" in traj
                else act_t[0].clone()
            )
            init_rtg = (
                torch.as_tensor(traj["init_rtg"], dtype=torch.float32).reshape(()).cpu().clone()
                if "init_rtg" in traj
                else rtg_t[0].clone()
            )
            entry = {
                "obs": o.cpu().clone(),
                "next_obs": torch.as_tensor(traj["next_obs"], dtype=torch.float32).reshape(n, self.obs_dim).cpu().clone(),
                "action": act_t,
                "reward": torch.as_tensor(traj["reward"], dtype=torch.float32).reshape(n).cpu().clone(),
                "terminated": torch.as_tensor(traj["terminated"], dtype=torch.float32).reshape(n).cpu().clone(),
                "rtg": rtg_t,
                "mc_mask": (
                    torch.as_tensor(traj["mc_mask"], dtype=torch.float32).reshape(n).cpu().clone()
                    if "mc_mask" in traj
                    else torch.ones(n, dtype=torch.float32)
                ),
                "init_obs": torch.as_tensor(traj.get("init_obs", o[0]), dtype=torch.float32).reshape(self.obs_dim).cpu().clone(),
                "init_action": init_act,
                "init_rtg": init_rtg,
                "is_switched_seg": torch.tensor(int(traj.get("is_switched_seg", 0)), dtype=torch.int64),
                "params": candidate_params[p_idx].detach().cpu().float().clone(),
            }
            if len(self.episodes) < self.max_episodes:
                self.episodes.append(entry)
                self.total_transitions += n
            else:
                self.total_transitions -= int(self.episodes[self.ptr]["obs"].shape[0])
                self.episodes[self.ptr] = entry
                self.total_transitions += n
                self.ptr = (self.ptr + 1) % self.max_episodes
            added += n
        return added

    def sample_init_obs(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample true episode initial states s_0 ~ rho_0 [batch_size, obs_dim] (preferring un-switched episodes)."""
        n_eps = len(self.episodes)
        if n_eps == 0:
            return torch.zeros((0, self.obs_dim), dtype=torch.float32, device=device)
        unswitched = [i for i, ep in enumerate(self.episodes) if int(ep.get("is_switched_seg", 0)) == 0]
        src = unswitched if unswitched else list(range(n_eps))
        picks = [src[int(torch.randint(0, len(src), (1,)).item())] for _ in range(batch_size)]
        return torch.stack([self.episodes[i]["init_obs"] for i in picks], dim=0).to(device)

    def sample_rtgs(self, max_samples: int = 2048) -> torch.Tensor:
        """Collect discounted RTG samples across buffer episodes to fit the single consistent state-Q normalizer."""
        n_eps = len(self.episodes)
        if n_eps == 0:
            return torch.zeros((1,), dtype=torch.float32)
        per_ep = max(4, max_samples // n_eps)
        chunks = []
        for ep in self.episodes:
            rtg = ep["rtg"]
            ep_mask = ep.get("mc_mask")
            if ep_mask is not None:
                valid = rtg[ep_mask > 0.5]
            else:
                valid = rtg
            if valid.numel() == 0:
                continue
            if valid.numel() <= per_ep:
                chunks.append(valid)
            else:
                idx = torch.linspace(0, valid.numel() - 1, steps=per_ep).long()
                chunks.append(valid[idx])
        if not chunks:
            return torch.zeros((1,), dtype=torch.float32)
        return torch.cat(chunks, dim=0)

    def sample_states(self, batch_size: int, device: torch.device, init_frac: float = 0.25) -> torch.Tensor:
        """Sample a mix of episode-initial states and visited trajectory states [batch_size, obs_dim]."""
        n_eps = len(self.episodes)
        if n_eps == 0:
            return torch.zeros((0, self.obs_dim), dtype=torch.float32, device=device)
        n_init = int(round(batch_size * init_frac))
        n_buf = batch_size - n_init
        out = []
        if n_init > 0:
            out.append(self.sample_init_obs(n_init, device=torch.device("cpu")))
        if n_buf > 0:
            ep_ids = torch.randint(0, n_eps, (n_buf,)).tolist()
            picks = []
            for i in ep_ids:
                ep = self.episodes[i]
                t = int(torch.randint(0, ep["obs"].shape[0], (1,)).item())
                picks.append(ep["obs"][t])
            out.append(torch.stack(picks, dim=0))
        return torch.cat(out, dim=0).to(device)

    def sample_policy_mc_td_batch(
        self,
        num_policies: int,
        mc_states_per_pol: int,
        td_states_per_pol: int,
        obs_mean: np.ndarray | None,
        obs_std: np.ndarray | None,
        action_low: np.ndarray | None,
        action_high: np.ndarray | None,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Sample B policies with initial-state (s0, a0, G0) + M interior MC transitions + M_td cross-policy TD transitions."""
        n_eps = len(self.episodes)
        b_size = min(num_policies, n_eps)
        ep_ids = torch.randint(0, n_eps, (b_size,)).tolist()

        params_list = []
        init_obs_l, init_act_l, init_rtg_l = [], [], []
        mc_obs_l, mc_act_l, mc_rtg_l, mc_mask_l = [], [], [], []
        td_obs_l, td_act_l, td_rew_l, td_nobs_l, td_term_l = [], [], [], [], []

        for eid in ep_ids:
            ep = self.episodes[eid]
            params_list.append(ep["params"])
            init_obs_l.append(ep["init_obs"])
            init_act_l.append(ep.get("init_action", ep["action"][0]))
            init_rtg_l.append(ep.get("init_rtg", ep["rtg"][0]))
            n_t = ep["obs"].shape[0]
            mc_idx = torch.randint(0, n_t, (mc_states_per_pol,))
            mc_obs_l.append(ep["obs"][mc_idx])
            mc_act_l.append(ep["action"][mc_idx])
            mc_rtg_l.append(ep["rtg"][mc_idx])
            ep_mask = ep.get("mc_mask")
            mc_mask_l.append(ep_mask[mc_idx] if ep_mask is not None else torch.ones(mc_states_per_pol, dtype=torch.float32))

            # Cross-policy off-policy TD transitions sampled from arbitrary episodes in buffer
            src_eids = torch.randint(0, n_eps, (td_states_per_pol,)).tolist()
            o_b, a_b, r_b, no_b, t_b = [], [], [], [], []
            for sid in src_eids:
                sep = self.episodes[sid]
                st = int(torch.randint(0, sep["obs"].shape[0], (1,)).item())
                o_b.append(sep["obs"][st])
                a_b.append(sep["action"][st])
                r_b.append(sep["reward"][st])
                no_b.append(sep["next_obs"][st])
                t_b.append(sep["terminated"][st])
            td_obs_l.append(torch.stack(o_b, dim=0))
            td_act_l.append(torch.stack(a_b, dim=0))
            td_rew_l.append(torch.stack(r_b, dim=0))
            td_nobs_l.append(torch.stack(no_b, dim=0))
            td_term_l.append(torch.stack(t_b, dim=0))

        flat_params = torch.stack(params_list, dim=0).to(device)
        init_obs = normalize_obs_tensor(torch.stack(init_obs_l, dim=0).to(device), obs_mean, obs_std)
        init_act = normalize_action_tensor(torch.stack(init_act_l, dim=0).to(device), self.action_type, self.action_dim, action_low, action_high)
        init_rtg = torch.stack(init_rtg_l, dim=0).to(device)

        mc_obs = normalize_obs_tensor(torch.stack(mc_obs_l, dim=0).to(device), obs_mean, obs_std)
        mc_act = normalize_action_tensor(torch.stack(mc_act_l, dim=0).to(device), self.action_type, self.action_dim, action_low, action_high)
        mc_rtg = torch.stack(mc_rtg_l, dim=0).to(device)
        mc_mask = torch.stack(mc_mask_l, dim=0).to(device)

        td_obs = normalize_obs_tensor(torch.stack(td_obs_l, dim=0).to(device), obs_mean, obs_std)
        td_act = normalize_action_tensor(torch.stack(td_act_l, dim=0).to(device), self.action_type, self.action_dim, action_low, action_high)
        td_rew = torch.stack(td_rew_l, dim=0).to(device)
        td_nobs = normalize_obs_tensor(torch.stack(td_nobs_l, dim=0).to(device), obs_mean, obs_std)
        td_term = torch.stack(td_term_l, dim=0).to(device)

        return {
            "flat_params": flat_params,
            "init_obs": init_obs,
            "init_act": init_act,
            "init_rtg": init_rtg,
            "mc_obs": mc_obs,
            "mc_act": mc_act,
            "mc_rtg": mc_rtg,
            "mc_mask": mc_mask,
            "td_obs": td_obs,
            "td_act": td_act,
            "td_rew": td_rew,
            "td_nobs": td_nobs,
            "td_term": td_term,
        }

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        obs_mean: np.ndarray | None,
        obs_std: np.ndarray | None,
        action_low: np.ndarray | None,
        action_high: np.ndarray | None,
        device: torch.device,
    ) -> dict[str, torch.Tensor] | None:
        """Sample B contiguous length-L sequences [B, L, ...] for Dreamer RSSM training or posterior warm-start."""
        valid = [i for i, ep in enumerate(self.episodes) if ep["obs"].shape[0] >= seq_len]
        if not valid:
            # Fallback to shortest available length >= 2
            valid = [i for i, ep in enumerate(self.episodes) if ep["obs"].shape[0] >= 2]
            if not valid:
                return None
            seq_len = min(seq_len, min(int(self.episodes[i]["obs"].shape[0]) for i in valid))

        picks = [valid[int(torch.randint(0, len(valid), (1,)).item())] for _ in range(batch_size)]
        o_l, no_l, a_l, r_l, d_l = [], [], [], [], []
        for eid in picks:
            ep = self.episodes[eid]
            n_t = int(ep["obs"].shape[0])
            start = int(torch.randint(0, n_t - seq_len + 1, (1,)).item())
            end = start + seq_len
            o_l.append(ep["obs"][start:end])
            no_l.append(ep["next_obs"][start:end])
            a_l.append(ep["action"][start:end])
            r_l.append(ep["reward"][start:end])
            d_l.append(ep["terminated"][start:end])

        return {
            "obs": normalize_obs_tensor(torch.stack(o_l, dim=0).to(device), obs_mean, obs_std),
            "next_obs": normalize_obs_tensor(torch.stack(no_l, dim=0).to(device), obs_mean, obs_std),
            "action": normalize_action_tensor(torch.stack(a_l, dim=0).to(device), self.action_type, self.action_dim, action_low, action_high),
            "reward": torch.stack(r_l, dim=0).to(device),
            "terminated": torch.stack(d_l, dim=0).to(device),
        }

    def state_dict(self) -> dict:
        return {
            "episodes": [
                {k: v.clone() for k, v in ep.items()}
                for ep in self.episodes
            ],
            "ptr": self.ptr,
            "total_transitions": self.total_transitions,
        }

    def load_state_dict(self, state: dict) -> None:
        eps = state.get("episodes", [])
        self.episodes = [{k: v.detach().cpu().clone() for k, v in ep.items()} for ep in eps[: self.max_episodes]]
        self.ptr = int(state.get("ptr", len(self.episodes))) % max(1, self.max_episodes)
        self.total_transitions = int(sum(int(ep["obs"].shape[0]) for ep in self.episodes))


def _unimix_probs(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    if unimix > 0.0:
        n_cls = logits.shape[-1]
        probs = (1.0 - unimix) * probs + (unimix / float(n_cls))
    return probs


def _sample_st_categorical(logits: torch.Tensor, unimix: float = 0.01) -> tuple[torch.Tensor, torch.Tensor]:
    """DreamerV3 unimix categorical sample with straight-through gradients [..., C, K] -> (z_flat, probs)."""
    probs = _unimix_probs(logits, unimix=unimix)
    flat_p = probs.reshape(-1, probs.shape[-1])
    idx = torch.multinomial(flat_p, num_samples=1).squeeze(-1)
    one_hot = F.one_hot(idx, num_classes=probs.shape[-1]).to(dtype=probs.dtype).reshape_as(probs)
    st_sample = one_hot + probs - probs.detach()
    return st_sample.reshape(*logits.shape[:-2], -1), probs


def _categorical_kl(p_probs: torch.Tensor, q_probs: torch.Tensor) -> torch.Tensor:
    """KL(P || Q) summed over categorical groups and classes -> [...]."""
    p = p_probs.clamp(min=1e-6)
    q = q_probs.clamp(min=1e-6)
    return (p * (torch.log(p) - torch.log(q))).sum(dim=(-2, -1))


class DreamerRSSM(nn.Module):
    """Dreamer-v3 style Recurrent State-Space Model (GRU + unimix discrete categorical latents + symlog decoders).

    Strictly external to the policy so theta -> V_psi(s, theta) stays stationary, and trained on contiguous
    un-strided trajectory windows. During imagination, unrolls candidate policy pi_theta for H differentiable
    steps and bootstraps at step H with the LIVE unified Strategy Critic V_psi(s_H, theta).
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        action_type: str,
        deter_dim: int = 128,
        num_cats: int = 8,
        num_classes: int = 8,
        hidden_dim: int = 192,
        lr: float = 1e-3,
        free_nats: float = 1.0,
        kl_dyn_scale: float = 0.8,
        kl_rep_scale: float = 0.2,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.action_type = str(action_type)
        self.deter_dim = int(deter_dim)
        self.num_cats = int(num_cats)
        self.num_classes = int(num_classes)
        self.stoch_dim = self.num_cats * self.num_classes
        self.free_nats = float(free_nats)
        self.kl_dyn_scale = float(kl_dyn_scale)
        self.kl_rep_scale = float(kl_rep_scale)

        self.obs_encoder = nn.Sequential(
            nn.Linear(self.obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.pre_gru = nn.Sequential(
            nn.Linear(self.stoch_dim + self.action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(hidden_dim, self.deter_dim)

        self.prior_net = nn.Sequential(
            nn.Linear(self.deter_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.stoch_dim),
        )
        self.post_net = nn.Sequential(
            nn.Linear(self.deter_dim + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.stoch_dim),
        )

        feat_dim = self.deter_dim + self.stoch_dim
        self.obs_decoder = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.obs_dim),
        )
        self.rew_decoder = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.cont_decoder = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros((batch_size, self.deter_dim), dtype=torch.float32, device=device)
        z = torch.zeros((batch_size, self.stoch_dim), dtype=torch.float32, device=device)
        return h, z

    def prior_step(
        self,
        h_prev: torch.Tensor,
        z_prev: torch.Tensor,
        act_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance recurrent deterministic state and sample prior categorical latent (differentiable via ST)."""
        x = self.pre_gru(torch.cat([z_prev, act_prev], dim=-1))
        h = self.gru(x, h_prev)
        prior_logits = self.prior_net(h).reshape(-1, self.num_cats, self.num_classes)
        z, prior_probs = _sample_st_categorical(prior_logits)
        return h, z, prior_probs

    def observe_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run RSSM posterior inference over contiguous sequence obs_seq [B, L, D], act_seq [B, L, A]."""
        b_size, seq_len, _ = obs_seq.shape
        device = obs_seq.device
        h, z = self.init_state(b_size, device)
        zero_a = torch.zeros((b_size, self.action_dim), dtype=obs_seq.dtype, device=device)

        hs, zs, prior_ps, post_ps = [], [], [], []
        enc_seq = self.obs_encoder(obs_seq)
        for t in range(seq_len):
            a_in = zero_a if t == 0 else act_seq[:, t - 1]
            x = self.pre_gru(torch.cat([z, a_in], dim=-1))
            h = self.gru(x, h)
            prior_logits = self.prior_net(h).reshape(b_size, self.num_cats, self.num_classes)
            prior_p = _unimix_probs(prior_logits)

            post_logits = self.post_net(torch.cat([h, enc_seq[:, t]], dim=-1)).reshape(b_size, self.num_cats, self.num_classes)
            z, post_p = _sample_st_categorical(post_logits)

            hs.append(h)
            zs.append(z)
            prior_ps.append(prior_p)
            post_ps.append(post_p)

        return (
            torch.stack(hs, dim=1),
            torch.stack(zs, dim=1),
            torch.stack(prior_ps, dim=1),
            torch.stack(post_ps, dim=1),
        )

    def train_steps(
        self,
        buffer: SequenceTrajectoryBuffer,
        obs_mean: np.ndarray | None,
        obs_std: np.ndarray | None,
        action_low: np.ndarray | None,
        action_high: np.ndarray | None,
        device: torch.device,
        num_updates: int = 48,
        batch_size: int = 24,
        seq_len: int = 16,
    ) -> dict[str, float]:
        if len(buffer) < 4:
            return {"wm_loss": float("nan"), "obs_loss": float("nan"), "rew_loss": float("nan"), "kl_loss": float("nan")}
        self.train()
        tot_l, obs_l, rew_l, kl_l = [], [], [], []
        for _ in range(num_updates):
            batch = buffer.sample_sequences(batch_size, seq_len, obs_mean, obs_std, action_low, action_high, device)
            if batch is None:
                break
            obs_seq = batch["obs"]          # [B, L, D]
            act_seq = batch["action"]       # [B, L, A]
            rew_seq = batch["reward"]       # [B, L]
            term_seq = batch["terminated"]  # [B, L]

            hs, zs, prior_p, post_p = self.observe_sequence(obs_seq, act_seq)
            feats = torch.cat([hs, zs], dim=-1)  # [B, L, D_h + D_z]

            pred_obs = self.obs_decoder(feats)
            obs_loss = F.mse_loss(pred_obs, obs_seq)

            # Predict r_t and cont_t from transition (h_{t+1}, z_{t+1}) aligned with action a_t -> next state o_{t+1}
            if feats.shape[1] >= 2:
                trans_feats = feats[:, 1:]
                rew_target = symlog(rew_seq[:, :-1])
                cont_target = 1.0 - term_seq[:, :-1]
                pred_rew = self.rew_decoder(trans_feats).squeeze(-1)
                pred_cont_logit = self.cont_decoder(trans_feats).squeeze(-1)
                rew_loss = F.huber_loss(pred_rew, rew_target, delta=2.0)
                cont_loss = F.binary_cross_entropy_with_logits(pred_cont_logit, cont_target)
            else:
                rew_loss = torch.tensor(0.0, device=device)
                cont_loss = torch.tensor(0.0, device=device)

            # DreamerV3 KL balancing with free bits
            kl_dyn = _categorical_kl(post_p.detach(), prior_p).clamp(min=self.free_nats).mean()
            kl_rep = _categorical_kl(post_p, prior_p.detach()).clamp(min=self.free_nats).mean()
            kl_loss = self.kl_dyn_scale * kl_dyn + self.kl_rep_scale * kl_rep

            loss = obs_loss + rew_loss + 0.5 * cont_loss + 0.25 * kl_loss
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 10.0)
            self.optimizer.step()

            tot_l.append(float(loss.detach().item()))
            obs_l.append(float(obs_loss.detach().item()))
            rew_l.append(float(rew_loss.detach().item()))
            kl_l.append(float(kl_loss.detach().item()))

        return {
            "wm_loss": float(sum(tot_l) / max(1, len(tot_l))) if tot_l else float("nan"),
            "obs_loss": float(sum(obs_l) / max(1, len(obs_l))) if obs_l else float("nan"),
            "rew_loss": float(sum(rew_l) / max(1, len(rew_l))) if rew_l else float("nan"),
            "kl_loss": float(sum(kl_l) / max(1, len(kl_l))) if kl_l else float("nan"),
        }

    def imagine_return_with_live_critic(
        self,
        flat_params: torch.Tensor,
        critic: StrategyCriticEnsemble,
        h0: torch.Tensor,
        z0: torch.Tensor,
        s0_obs: torch.Tensor,
        horizon: int = 6,
        gamma: float = 0.99,
        lcb_beta: float = 0.5,
    ) -> torch.Tensor:
        """Unroll B policies over M posterior latent start states for H differentiable RSSM steps + live V_psi(s_H, theta).

        Args:
            flat_params: [B, P] candidate policies (may require grad).
            critic: Unified StrategyCriticEnsemble with state-conditioned head enabled.
            h0: [M, D_h], z0: [M, D_z], s0_obs: [M, D_obs] grounded posterior context states.
        Returns:
            imagined_norm_val: [B] mean normalized imagined return per policy (differentiable in flat_params!).
        """
        b_size = flat_params.shape[0]
        m_states = h0.shape[0]
        h = h0.unsqueeze(0).expand(b_size, -1, -1).reshape(b_size * m_states, self.deter_dim)
        z = z0.unsqueeze(0).expand(b_size, -1, -1).reshape(b_size * m_states, self.stoch_dim)
        s_obs = s0_obs.unsqueeze(0).expand(b_size, -1, -1)  # [B, M, D_obs]

        alive = torch.ones((b_size, m_states), dtype=flat_params.dtype, device=flat_params.device)
        disc = 1.0
        total_raw = torch.zeros((b_size, m_states), dtype=flat_params.dtype, device=flat_params.device)

        for _ in range(horizon):
            act = batched_policy_action_dist(flat_params, critic.graph_spec, s_obs, self.action_type)  # [B, M, A]
            act_flat = act.reshape(b_size * m_states, self.action_dim)
            h, z, _ = self.prior_step(h, z, act_flat)
            feat = torch.cat([h, z], dim=-1)

            r_sym = self.rew_decoder(feat).squeeze(-1).reshape(b_size, m_states)
            r_raw = symexp(r_sym.clamp(-8.0, 8.0))
            cont = torch.sigmoid(self.cont_decoder(feat).squeeze(-1)).reshape(b_size, m_states)
            s_obs = self.obs_decoder(feat).reshape(b_size, m_states, self.obs_dim).clamp(-5.0, 5.0)

            total_raw = total_raw + disc * alive * r_raw
            alive = alive * cont
            disc *= gamma

        # LIVE parameter-and-state-conditioned Strategy Critic terminal bootstrap V_psi(s_H, theta)!
        _, _, v_term_norm = critic.forward_state_v_lcb(flat_params, s_obs, lcb_beta=lcb_beta, target=False)
        v_term_raw = critic.denormalize_return(v_term_norm)
        total_raw = total_raw + disc * alive * v_term_raw
        # Return in smooth normalized symlog space for stable, scale-free gradients across all envs!
        return critic.normalize_return(total_raw).mean(dim=-1)  # [B]

    def extra_state_dict(self) -> dict:
        return {
            "model": self.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_extra_state_dict(self, state: dict) -> None:
        self.load_state_dict(state["model"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])


def optimize_policies_via_state_critic(
    critic: StrategyCriticEnsemble,
    init_params: torch.Tensor,
    buffer: SequenceTrajectoryBuffer,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
    device: torch.device,
    num_steps: int = 24,
    lr: float = 1e-3,
    lcb_beta: float = 0.5,
    max_step_radii: torch.Tensor | None = None,
    param_scale: torch.Tensor | None = None,
    batch_states: int = 32,
    grad_clip: float = 2.0,
) -> torch.Tensor:
    """Path A (PAVF): Optimize B policies simultaneously via unified 2-term gradient d/d(theta) E_s[Q_LCB(s, pi_theta(s), theta)]."""
    if init_params.shape[0] == 0 or len(buffer) == 0 or num_steps <= 0:
        return init_params.detach().cpu().clone()

    was_training = critic.training
    prev_req = [p.requires_grad for p in critic.parameters()]
    critic.eval()
    for p in critic.parameters():
        p.requires_grad_(False)

    try:
        anchor = init_params.detach().to(device)
        params_var = anchor.clone().requires_grad_(True)
        radii_dev = None if max_step_radii is None else max_step_radii.detach().to(device=device, dtype=torch.float32)
        scale_dev = None if param_scale is None else param_scale.detach().to(device=device, dtype=torch.float32).unsqueeze(0)
        optimizer = torch.optim.Adam([params_var], lr=lr)

        for _ in range(num_steps):
            raw_s = buffer.sample_states(batch_states, device=device, init_frac=0.30)
            norm_s = normalize_obs_tensor(raw_s, obs_mean, obs_std)
            _, _, v_lcb = critic.forward_state_v_lcb(params_var, norm_s, lcb_beta=lcb_beta, target=False)
            loss = -v_lcb.mean(dim=-1).sum()
            optimizer.zero_grad()
            loss.backward()
            if scale_dev is not None and params_var.grad is not None:
                params_var.grad.mul_(scale_dev)
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_([params_var], grad_clip)
            optimizer.step()

            if radii_dev is not None:
                with torch.no_grad():
                    delta = params_var - anchor
                    norms = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    max_r = radii_dev.unsqueeze(-1)
                    params_var.copy_(anchor + delta * torch.clamp(max_r / norms, max=1.0))

        return params_var.detach().cpu()
    finally:
        for p, req in zip(critic.parameters(), prev_req):
            p.requires_grad_(req)
        critic.train(was_training)


def optimize_policies_via_rssm(
    rssm: DreamerRSSM,
    critic: StrategyCriticEnsemble,
    init_params: torch.Tensor,
    buffer: SequenceTrajectoryBuffer,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
    action_low: np.ndarray | None,
    action_high: np.ndarray | None,
    device: torch.device,
    num_steps: int = 20,
    lr: float = 1e-3,
    horizon: int = 6,
    gamma: float = 0.99,
    lcb_beta: float = 0.5,
    max_step_radii: torch.Tensor | None = None,
    param_scale: torch.Tensor | None = None,
    batch_contexts: int = 16,
    ctx_len: int = 4,
    grad_clip: float = 2.0,
) -> torch.Tensor:
    """Path B (Dreamer RSSM + Live V_psi(s_H, theta)): Differentiable H-step imagined trajectory optimization."""
    if init_params.shape[0] == 0 or len(buffer) == 0 or num_steps <= 0:
        return init_params.detach().cpu().clone()

    was_c_train = critic.training
    was_w_train = rssm.training
    c_req = [p.requires_grad for p in critic.parameters()]
    w_req = [p.requires_grad for p in rssm.parameters()]
    critic.eval()
    rssm.eval()
    for p in critic.parameters():
        p.requires_grad_(False)
    for p in rssm.parameters():
        p.requires_grad_(False)

    try:
        anchor = init_params.detach().to(device)
        params_var = anchor.clone().requires_grad_(True)
        radii_dev = None if max_step_radii is None else max_step_radii.detach().to(device=device, dtype=torch.float32)
        scale_dev = None if param_scale is None else param_scale.detach().to(device=device, dtype=torch.float32).unsqueeze(0)
        optimizer = torch.optim.Adam([params_var], lr=lr)

        for _ in range(num_steps):
            seq = buffer.sample_sequences(batch_contexts, ctx_len, obs_mean, obs_std, action_low, action_high, device)
            if seq is None:
                break
            with torch.no_grad():
                hs, zs, _, _ = rssm.observe_sequence(seq["obs"], seq["action"])
                h0 = hs[:, -1].detach()
                z0 = zs[:, -1].detach()
                s0_obs = seq["obs"][:, -1].detach()
            imag_vals = rssm.imagine_return_with_live_critic(
                flat_params=params_var,
                critic=critic,
                h0=h0,
                z0=z0,
                s0_obs=s0_obs,
                horizon=horizon,
                gamma=gamma,
                lcb_beta=lcb_beta,
            )
            loss = -imag_vals.sum()
            optimizer.zero_grad()
            loss.backward()
            if scale_dev is not None and params_var.grad is not None:
                params_var.grad.mul_(scale_dev)
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_([params_var], grad_clip)
            optimizer.step()

            if radii_dev is not None:
                with torch.no_grad():
                    delta = params_var - anchor
                    norms = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    max_r = radii_dev.unsqueeze(-1)
                    params_var.copy_(anchor + delta * torch.clamp(max_r / norms, max=1.0))

        return params_var.detach().cpu()
    finally:
        for p, req in zip(critic.parameters(), c_req):
            p.requires_grad_(req)
        for p, req in zip(rssm.parameters(), w_req):
            p.requires_grad_(req)
        critic.train(was_c_train)
        rssm.train(was_w_train)


def train_unified_state_critic_steps(
    critic: StrategyCriticEnsemble,
    critic_optimizers: list[torch.optim.Optimizer],
    state_head_optimizers: list[torch.optim.Optimizer],
    buffer: SequenceTrajectoryBuffer,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
    action_low: np.ndarray | None,
    action_high: np.ndarray | None,
    device: torch.device,
    joint_updates: int = 6,
    head_updates: int = 96,
    num_policies_per_batch: int = 12,
    mc_states_per_pol: int = 16,
    td_states_per_pol: int = 16,
    gamma: float = 0.99,
    lcb_beta: float = 0.5,
    grad_clip: float = 2.0,
    rank_loss_weight: float = 0.5,
) -> dict[str, float]:
    """High-UTD training for the unified single-head state-conditioned StrategyCriticEnsemble.

    Phase 1: Joint Graph Transformer + state-Q updates (Initial-state RankNet+Huber + MC RTG + cross-policy TD).
    Phase 2: Fast state-head-only updates over cached policy embeddings (achieving ~50k transition updates/iter on CPU).
    """
    if len(buffer) < 4 or not critic.has_state_critic:
        return {"mc_loss": float("nan"), "td_loss": float("nan"), "state_q_loss": float("nan")}

    critic.train()
    mc_vals, td_vals, tot_vals = [], [], []

    # Phase 1: Joint GT + State-Q updates
    for _ in range(joint_updates):
        batch = buffer.sample_policy_mc_td_batch(
            num_policies=num_policies_per_batch,
            mc_states_per_pol=mc_states_per_pol,
            td_states_per_pol=td_states_per_pol,
            obs_mean=obs_mean,
            obs_std=obs_std,
            action_low=action_low,
            action_high=action_high,
            device=device,
        )
        for member, opt in zip(critic.critics, critic_optimizers):
            opt.zero_grad()
            readout = member.encode_policy(batch["flat_params"])
            loss, metrics = member.compute_state_q_loss_from_readout(
                readout=readout,
                flat_params=batch["flat_params"],
                norm_obs=batch["mc_obs"],
                act_norm=batch["mc_act"],
                raw_rtg=batch["mc_rtg"],
                td_norm_obs=batch["td_obs"],
                td_act_norm=batch["td_act"],
                td_raw_rew=batch["td_rew"],
                td_next_norm_obs=batch["td_nobs"],
                td_terminated=batch["td_term"],
                gamma=gamma,
                td_lcb_beta=lcb_beta,
                mc_mask=batch.get("mc_mask"),
                init_norm_obs=batch.get("init_obs"),
                init_act_norm=batch.get("init_act"),
                init_raw_rtg=batch.get("init_rtg"),
                rank_loss_weight=rank_loss_weight,
            )
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(member.parameters(), grad_clip)
            opt.step()
            member.soft_update_state_target(tau=0.01)
            mc_vals.append(metrics["mc_loss"])
            td_vals.append(metrics["td_loss"])
            tot_vals.append(metrics["state_q_loss"])

    # Phase 2: High-UTD state-head refinement over cached policy readouts
    if head_updates > 0 and len(state_head_optimizers) == len(critic.critics):
        n_eps = len(buffer.episodes)
        cache_n = min(n_eps, 64)
        cache_eids = torch.randint(0, n_eps, (cache_n,)).tolist()
        cache_params = torch.stack([buffer.episodes[i]["params"] for i in cache_eids], dim=0).to(device)
        with torch.no_grad():
            cached_readouts = [member.encode_policy(cache_params).detach() for member in critic.critics]

        b_head = min(num_policies_per_batch, cache_n)
        for _ in range(head_updates):
            sub_idx = torch.randint(0, cache_n, (b_head,))
            sub_eids = [cache_eids[int(k)] for k in sub_idx.tolist()]
            flat_p = cache_params[sub_idx]

            init_obs_l, init_act_l, init_rtg_l = [], [], []
            mc_obs_l, mc_act_l, mc_rtg_l, mc_mask_l = [], [], [], []
            td_obs_l, td_act_l, td_rew_l, td_nobs_l, td_term_l = [], [], [], [], []
            for eid in sub_eids:
                ep = buffer.episodes[eid]
                init_obs_l.append(ep["init_obs"])
                init_act_l.append(ep.get("init_action", ep["action"][0]))
                init_rtg_l.append(ep.get("init_rtg", ep["rtg"][0]))
                n_t = ep["obs"].shape[0]
                mi = torch.randint(0, n_t, (mc_states_per_pol,))
                mc_obs_l.append(ep["obs"][mi])
                mc_act_l.append(ep["action"][mi])
                mc_rtg_l.append(ep["rtg"][mi])
                ep_mask = ep.get("mc_mask")
                mc_mask_l.append(ep_mask[mi] if ep_mask is not None else torch.ones(mc_states_per_pol, dtype=torch.float32))

                src_eids = torch.randint(0, n_eps, (td_states_per_pol,)).tolist()
                o_b, a_b, r_b, no_b, t_b = [], [], [], [], []
                for sid in src_eids:
                    sep = buffer.episodes[sid]
                    st = int(torch.randint(0, sep["obs"].shape[0], (1,)).item())
                    o_b.append(sep["obs"][st])
                    a_b.append(sep["action"][st])
                    r_b.append(sep["reward"][st])
                    no_b.append(sep["next_obs"][st])
                    t_b.append(sep["terminated"][st])
                td_obs_l.append(torch.stack(o_b, dim=0))
                td_act_l.append(torch.stack(a_b, dim=0))
                td_rew_l.append(torch.stack(r_b, dim=0))
                td_nobs_l.append(torch.stack(no_b, dim=0))
                td_term_l.append(torch.stack(t_b, dim=0))

            init_obs = normalize_obs_tensor(torch.stack(init_obs_l, dim=0).to(device), obs_mean, obs_std)
            init_act = normalize_action_tensor(
                torch.stack(init_act_l, dim=0).to(device), buffer.action_type, buffer.action_dim, action_low, action_high
            )
            init_rtg = torch.stack(init_rtg_l, dim=0).to(device)
            mc_obs = normalize_obs_tensor(torch.stack(mc_obs_l, dim=0).to(device), obs_mean, obs_std)
            mc_act = normalize_action_tensor(
                torch.stack(mc_act_l, dim=0).to(device), buffer.action_type, buffer.action_dim, action_low, action_high
            )
            mc_rtg = torch.stack(mc_rtg_l, dim=0).to(device)
            mc_mask = torch.stack(mc_mask_l, dim=0).to(device)
            td_obs = normalize_obs_tensor(torch.stack(td_obs_l, dim=0).to(device), obs_mean, obs_std)
            td_act = normalize_action_tensor(
                torch.stack(td_act_l, dim=0).to(device), buffer.action_type, buffer.action_dim, action_low, action_high
            )
            td_rew = torch.stack(td_rew_l, dim=0).to(device)
            td_nobs = normalize_obs_tensor(torch.stack(td_nobs_l, dim=0).to(device), obs_mean, obs_std)
            td_term = torch.stack(td_term_l, dim=0).to(device)

            for member, h_opt, c_ro in zip(critic.critics, state_head_optimizers, cached_readouts):
                h_opt.zero_grad()
                loss, metrics = member.compute_state_q_loss_from_readout(
                    readout=c_ro[sub_idx],
                    flat_params=flat_p,
                    norm_obs=mc_obs,
                    act_norm=mc_act,
                    raw_rtg=mc_rtg,
                    td_norm_obs=td_obs,
                    td_act_norm=td_act,
                    td_raw_rew=td_rew,
                    td_next_norm_obs=td_nobs,
                    td_terminated=td_term,
                    gamma=gamma,
                    td_lcb_beta=lcb_beta,
                    mc_mask=mc_mask,
                    init_norm_obs=init_obs,
                    init_act_norm=init_act,
                    init_raw_rtg=init_rtg,
                    rank_loss_weight=rank_loss_weight,
                )
                loss.backward()
                if grad_clip > 0.0 and member.state_q_head is not None:
                    torch.nn.utils.clip_grad_norm_(member.state_q_head.parameters(), grad_clip)
                h_opt.step()
                member.soft_update_state_target(tau=0.01)
                mc_vals.append(metrics["mc_loss"])
                td_vals.append(metrics["td_loss"])
                tot_vals.append(metrics["state_q_loss"])

    return {
        "mc_loss": float(sum(mc_vals) / max(1, len(mc_vals))) if mc_vals else float("nan"),
        "td_loss": float(sum(td_vals) / max(1, len(td_vals))) if td_vals else float("nan"),
        "state_q_loss": float(sum(tot_vals) / max(1, len(tot_vals))) if tot_vals else float("nan"),
    }


@torch.no_grad()
def score_policies_unified(
    critic: StrategyCriticEnsemble,
    flat_params_batch: torch.Tensor,
    buffer: SequenceTrajectoryBuffer,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
    action_low: np.ndarray | None,
    action_high: np.ndarray | None,
    device: torch.device,
    rssm: DreamerRSSM | None = None,
    horizon: int = 6,
    lcb_beta: float = 0.0,
    gamma: float = 0.99,
) -> torch.Tensor:
    """Out-of-sample evaluation of candidate policies using unified V_psi(s_0, theta) or Dreamer RSSM + live V_psi(s_H, theta)."""
    critic.eval()
    if rssm is not None:
        rssm.eval()
        seq = buffer.sample_sequences(16, 4, obs_mean, obs_std, action_low, action_high, device)
        if seq is not None:
            hs, zs, _, _ = rssm.observe_sequence(seq["obs"], seq["action"])
            h0, z0, s0_obs = hs[:, -1], zs[:, -1], seq["obs"][:, -1]
            return rssm.imagine_return_with_live_critic(
                flat_params=flat_params_batch.to(device),
                critic=critic,
                h0=h0,
                z0=z0,
                s0_obs=s0_obs,
                horizon=horizon,
                gamma=gamma,
                lcb_beta=lcb_beta,
            ).cpu()
    raw_s = buffer.sample_init_obs(24, device=device)
    norm_s = normalize_obs_tensor(raw_s, obs_mean, obs_std)
    v_mean, _, v_lcb = critic.forward_state_v_lcb(flat_params_batch.to(device), norm_s, lcb_beta=lcb_beta, target=False)
    return (v_lcb if lcb_beta > 0.0 else v_mean).mean(dim=-1).cpu()

