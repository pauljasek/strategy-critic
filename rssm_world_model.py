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

import copy
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from policy_graph import PolicyGraphSpec
from policy_nas import get_cached_param_scales, group_by_arch, spec_from_arch_dict
from strategy_critic_model import (
    StrategyCriticEnsemble,
    batched_policy_action_dist,
    batched_policy_action_dist_hetero,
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


def _maybe_compress_fp16(t: torch.Tensor, enabled: bool) -> torch.Tensor:
    if (not enabled) or t.numel() == 0:
        return t.float()
    t32 = t.float()
    if torch.isfinite(t32).all() and float(t32.abs().max().item()) < 5.0e4:
        return t32.to(torch.float16)
    return t32


class SequenceTrajectoryBuffer:
    """Off-policy trajectory buffer pairing contiguous trajectory windows with discounted RTGs and policy weights.

    Supports two retention policies:
      - 'fifo': simple ring buffer up to max_episodes.
      - 'stratified' (default): two-zone off-policy retention splitting capacity into:
            * Recent FIFO window (~40%): recent un-switched full episodes (25%) + recent switched segments (15%).
            * Return-stratified off-policy archive (~60%): historical un-switched full episodes (35%) +
              historical switched segments (25%), each balanced across 4 return quartiles so short switched
              segments never crowd out full episodes and early/diverse/elite off-policy policies stay retained.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        action_type: str,
        param_dim: int,
        max_episodes: int = 400,
        buffer_mode: str = "stratified",
        recent_frac: float = 0.40,
        compress_fp16: bool = True,
    ):
        assert buffer_mode in ("fifo", "stratified"), f"Unknown buffer_mode: {buffer_mode}"
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.action_type = str(action_type)
        self.param_dim = int(param_dim)
        self.max_episodes = max(4, int(max_episodes))
        self.buffer_mode = str(buffer_mode)
        self.recent_frac = float(np.clip(recent_frac, 0.1, 0.9))
        self.compress_fp16 = bool(compress_fp16)

        # Zone capacities (used in 'stratified' mode)
        recent_cap = max(2, int(round(self.max_episodes * self.recent_frac)))
        archive_cap = max(2, self.max_episodes - recent_cap)
        self._cap_recent_full = max(1, int(round(recent_cap * 0.625)))
        self._cap_recent_sw = max(1, recent_cap - self._cap_recent_full)
        self._cap_archive_full = max(1, int(round(archive_cap * 0.583)))
        self._cap_archive_sw = max(1, archive_cap - self._cap_archive_full)

        # Backing lists
        self._fifo: list[dict[str, torch.Tensor]] = []
        self._recent_full: list[dict[str, torch.Tensor]] = []
        self._recent_sw: list[dict[str, torch.Tensor]] = []
        self._archive_full: list[dict[str, torch.Tensor]] = []
        self._archive_sw: list[dict[str, torch.Tensor]] = []
        self.ptr = 0
        self._ptr_recent_full = 0
        self._ptr_recent_sw = 0
        self.total_transitions = 0
        self._dirty = True
        self._episodes_cache: list[dict[str, torch.Tensor]] = []

    @property
    def episodes(self) -> list[dict[str, torch.Tensor]]:
        if self._dirty:
            if self.buffer_mode == "fifo":
                self._episodes_cache = list(self._fifo)
            else:
                self._episodes_cache = (
                    self._recent_full + self._archive_full + self._recent_sw + self._archive_sw
                )
            self._dirty = False
        return self._episodes_cache

    def __len__(self) -> int:
        return len(self.episodes)

    def _insert_stratified_archive(
        self,
        archive: list[dict[str, torch.Tensor]],
        cap: int,
        entry: dict[str, torch.Tensor],
    ) -> None:
        """Insert an evicted recent episode into a 4-quartile return-stratified off-policy archive."""
        n_new = int(entry["obs"].shape[0])
        if len(archive) < cap:
            archive.append(entry)
            self.total_transitions += n_new
            return
        # Bucket existing archive entries into 4 return quartiles by init_rtg and evict from the fullest bucket
        rets = np.array([float(ep["init_rtg"].item()) for ep in archive], dtype=np.float64)
        q25, q50, q75 = np.quantile(rets, [0.25, 0.50, 0.75])
        buckets: list[list[int]] = [[], [], [], []]
        for idx, r in enumerate(rets):
            if r <= q25:
                buckets[0].append(idx)
            elif r <= q50:
                buckets[1].append(idx)
            elif r <= q75:
                buckets[2].append(idx)
            else:
                buckets[3].append(idx)
        # Prefer replacing from the bucket with the largest population (breaks ties toward middle buckets to preserve extremes)
        best_b = max(range(4), key=lambda b: (len(buckets[b]), 1 if b in (1, 2) else 0))
        victims = buckets[best_b] if buckets[best_b] else list(range(len(archive)))
        vic_idx = victims[int(torch.randint(0, len(victims), (1,)).item())]
        self.total_transitions -= int(archive[vic_idx]["obs"].shape[0])
        archive[vic_idx] = entry
        self.total_transitions += n_new

    def add_trajectories(
        self,
        trajectories: Sequence[dict],
        candidate_params: torch.Tensor | Sequence[torch.Tensor],
        seed_group: int = -1,
        arch_dicts: Sequence[dict | None] | None = None,
    ) -> int:
        """Ingest contiguous trajectory dicts tagged with policy_idx (and optional CRN seed_group / NAS arch_dict) into the off-policy buffer."""
        added = 0
        num_cands = int(candidate_params.shape[0]) if isinstance(candidate_params, torch.Tensor) else len(candidate_params)
        for traj in trajectories:
            if not traj or "obs" not in traj:
                continue
            o = torch.as_tensor(traj["obs"], dtype=torch.float32).reshape(-1, self.obs_dim)
            n = int(o.shape[0])
            if n < 2:
                continue
            p_idx = int(torch.as_tensor(traj.get("policy_idx", -1)).item())
            if p_idx < 0 or p_idx >= num_cands:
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
            obs_store = _maybe_compress_fp16(o.cpu(), self.compress_fp16)
            nobs_store = _maybe_compress_fp16(
                torch.as_tensor(traj["next_obs"], dtype=torch.float32).reshape(n, self.obs_dim).cpu(),
                self.compress_fp16,
            )
            act_store = (
                _maybe_compress_fp16(act_t, self.compress_fp16)
                if self.action_type == "continuous"
                else act_t
            )
            is_sw = int(traj.get("is_switched_seg", 0))
            if "seed_group" in traj:
                ep_sg = int(torch.as_tensor(traj["seed_group"]).item())
            elif int(seed_group) >= 0 and "ep_idx" in traj:
                ep_sg = int(seed_group) * 100 + int(torch.as_tensor(traj["ep_idx"]).item())
            else:
                ep_sg = int(seed_group)
            entry = {
                "obs": obs_store,
                "next_obs": nobs_store,
                "action": act_store,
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
                "is_switched_seg": torch.tensor(is_sw, dtype=torch.int64),
                "seed_group": torch.tensor(ep_sg, dtype=torch.int64),
                "params": candidate_params[p_idx].detach().cpu().float().clone(),
            }
            if arch_dicts is not None and p_idx < len(arch_dicts) and arch_dicts[p_idx] is not None:
                entry["arch_dict"] = copy.deepcopy(arch_dicts[p_idx])
            elif "arch_dict" in traj and traj["arch_dict"] is not None:
                entry["arch_dict"] = copy.deepcopy(traj["arch_dict"])
            if self.buffer_mode == "fifo":
                if len(self._fifo) < self.max_episodes:
                    self._fifo.append(entry)
                    self.total_transitions += n
                else:
                    self.total_transitions -= int(self._fifo[self.ptr]["obs"].shape[0])
                    self._fifo[self.ptr] = entry
                    self.total_transitions += n
                    self.ptr = (self.ptr + 1) % self.max_episodes
            else:
                if is_sw == 0:
                    if len(self._recent_full) < self._cap_recent_full:
                        self._recent_full.append(entry)
                        self.total_transitions += n
                    else:
                        evicted = self._recent_full[self._ptr_recent_full]
                        self.total_transitions -= int(evicted["obs"].shape[0])
                        self._recent_full[self._ptr_recent_full] = entry
                        self.total_transitions += n
                        self._ptr_recent_full = (self._ptr_recent_full + 1) % self._cap_recent_full
                        self._insert_stratified_archive(self._archive_full, self._cap_archive_full, evicted)
                else:
                    if len(self._recent_sw) < self._cap_recent_sw:
                        self._recent_sw.append(entry)
                        self.total_transitions += n
                    else:
                        evicted = self._recent_sw[self._ptr_recent_sw]
                        self.total_transitions -= int(evicted["obs"].shape[0])
                        self._recent_sw[self._ptr_recent_sw] = entry
                        self.total_transitions += n
                        self._ptr_recent_sw = (self._ptr_recent_sw + 1) % self._cap_recent_sw
                        self._insert_stratified_archive(self._archive_sw, self._cap_archive_sw, evicted)
            self._dirty = True
            added += n
        return added

    def sample_episode_indices(self, batch_size: int) -> list[int]:
        """Sample episode indices into `self.episodes` balancing recent vs. off-policy archive & full vs. switched."""
        eps = self.episodes
        n_eps = len(eps)
        if n_eps == 0 or batch_size <= 0:
            return []
        if self.buffer_mode == "fifo":
            return torch.randint(0, n_eps, (batch_size,)).tolist()

        # Slices into self.episodes = _recent_full + _archive_full + _recent_sw + _archive_sw
        n_rf = len(self._recent_full)
        n_af = len(self._archive_full)
        n_rs = len(self._recent_sw)
        n_as = len(self._archive_sw)
        off_rf = 0
        off_af = n_rf
        off_rs = off_af + n_af
        off_as = off_rs + n_rs

        # Target balanced mixture: 30% recent_full, 30% archive_full, 20% recent_sw, 20% archive_sw
        zones = [
            (off_rf, n_rf, 0.30),
            (off_af, n_af, 0.30),
            (off_rs, n_rs, 0.20),
            (off_as, n_as, 0.20),
        ]
        active = [(off, cnt, w) for off, cnt, w in zones if cnt > 0]
        if not active:
            return torch.randint(0, n_eps, (batch_size,)).tolist()
        w_sum = sum(w for _, _, w in active)
        probs = torch.tensor([w / w_sum for _, _, w in active], dtype=torch.float32)
        zone_picks = torch.multinomial(probs, num_samples=batch_size, replacement=True).tolist()
        out = []
        for zp in zone_picks:
            off, cnt, _ = active[zp]
            out.append(off + int(torch.randint(0, cnt, (1,)).item()))
        return out

    def sample_init_obs(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample true episode initial states s_0 ~ rho_0 [batch_size, obs_dim] (preferring un-switched episodes)."""
        eps = self.episodes
        n_eps = len(eps)
        if n_eps == 0:
            return torch.zeros((0, self.obs_dim), dtype=torch.float32, device=device)
        if self.buffer_mode == "stratified":
            n_full = len(self._recent_full) + len(self._archive_full)
            if n_full > 0:
                picks = torch.randint(0, n_full, (batch_size,)).tolist()
                return torch.stack([eps[i]["init_obs"].float() for i in picks], dim=0).to(device)
        unswitched = [i for i, ep in enumerate(eps) if int(ep.get("is_switched_seg", 0)) == 0]
        src = unswitched if unswitched else list(range(n_eps))
        picks = [src[int(torch.randint(0, len(src), (1,)).item())] for _ in range(batch_size)]
        return torch.stack([eps[i]["init_obs"].float() for i in picks], dim=0).to(device)

    def sample_rtgs(self, max_samples: int = 2048) -> torch.Tensor:
        """Collect discounted RTG samples across buffer episodes to fit the single consistent state-Q normalizer."""
        eps = self.episodes
        n_eps = len(eps)
        if n_eps == 0:
            return torch.zeros((1,), dtype=torch.float32)
        # Subsample episodes evenly if buffer is large so fitting stays O(1) fast
        if n_eps > 256:
            ep_idx = torch.linspace(0, n_eps - 1, steps=256).long().tolist()
            src_eps = [eps[i] for i in ep_idx]
        else:
            src_eps = eps
        per_ep = max(4, max_samples // max(1, len(src_eps)))
        chunks = []
        for ep in src_eps:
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
        eps = self.episodes
        n_eps = len(eps)
        if n_eps == 0:
            return torch.zeros((0, self.obs_dim), dtype=torch.float32, device=device)
        n_init = int(round(batch_size * init_frac))
        n_buf = batch_size - n_init
        out = []
        if n_init > 0:
            out.append(self.sample_init_obs(n_init, device=torch.device("cpu")))
        if n_buf > 0:
            ep_ids = self.sample_episode_indices(n_buf)
            picks = []
            for i in ep_ids:
                ep = eps[i]
                t = int(torch.randint(0, ep["obs"].shape[0], (1,)).item())
                picks.append(ep["obs"][t].float())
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
        eps = self.episodes
        n_eps = len(eps)
        b_size = min(num_policies, n_eps)
        ep_ids = self.sample_episode_indices(b_size)

        params_list = []
        arch_dict_list: list[dict | None] = []
        has_hetero_arch = False
        init_obs_l, init_act_l, init_rtg_l, sg_l = [], [], [], []
        mc_obs_l, mc_act_l, mc_rtg_l, mc_mask_l = [], [], [], []
        td_obs_l, td_act_l, td_rew_l, td_nobs_l, td_term_l = [], [], [], [], []

        for eid in ep_ids:
            ep = eps[eid]
            params_list.append(ep["params"])
            ad = ep.get("arch_dict")
            arch_dict_list.append(ad)
            if ad is not None:
                has_hetero_arch = True
            init_obs_l.append(ep["init_obs"].float())
            init_act_l.append(ep.get("init_action", ep["action"][0]).float())
            init_rtg_l.append(ep.get("init_rtg", ep["rtg"][0]).float())
            sg_val = ep.get("seed_group")
            sg_l.append(int(sg_val.item()) if sg_val is not None else -1)
            n_t = ep["obs"].shape[0]
            mc_idx = torch.randint(0, n_t, (mc_states_per_pol,))
            mc_obs_l.append(ep["obs"][mc_idx].float())
            mc_act_l.append(ep["action"][mc_idx].float())
            mc_rtg_l.append(ep["rtg"][mc_idx].float())
            ep_mask = ep.get("mc_mask")
            mc_mask_l.append(ep_mask[mc_idx].float() if ep_mask is not None else torch.ones(mc_states_per_pol, dtype=torch.float32))

            # Cross-policy off-policy TD transitions sampled across both recent & archived episodes
            src_eids = self.sample_episode_indices(td_states_per_pol)
            o_b, a_b, r_b, no_b, t_b = [], [], [], [], []
            for sid in src_eids:
                sep = eps[sid]
                st = int(torch.randint(0, sep["obs"].shape[0], (1,)).item())
                o_b.append(sep["obs"][st].float())
                a_b.append(sep["action"][st].float())
                r_b.append(sep["reward"][st].float())
                no_b.append(sep["next_obs"][st].float())
                t_b.append(sep["terminated"][st].float())
            td_obs_l.append(torch.stack(o_b, dim=0))
            td_act_l.append(torch.stack(a_b, dim=0))
            td_rew_l.append(torch.stack(r_b, dim=0))
            td_nobs_l.append(torch.stack(no_b, dim=0))
            td_term_l.append(torch.stack(t_b, dim=0))

        same_param_len = all(p.shape == params_list[0].shape for p in params_list)
        if has_hetero_arch or not same_param_len:
            flat_params = None
            flat_params_list = [p.to(device) for p in params_list]
        else:
            flat_params = torch.stack(params_list, dim=0).to(device)
            flat_params_list = None
        init_obs = normalize_obs_tensor(torch.stack(init_obs_l, dim=0).to(device), obs_mean, obs_std)
        init_act = normalize_action_tensor(torch.stack(init_act_l, dim=0).to(device), self.action_type, self.action_dim, action_low, action_high)
        init_rtg = torch.stack(init_rtg_l, dim=0).to(device)
        seed_groups = torch.tensor(sg_l, dtype=torch.long, device=device)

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
            "flat_params_list": flat_params_list,
            "arch_dicts": arch_dict_list if has_hetero_arch else None,
            "init_obs": init_obs,
            "init_act": init_act,
            "init_rtg": init_rtg,
            "seed_groups": seed_groups,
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
        eps = self.episodes
        valid = [i for i, ep in enumerate(eps) if ep["obs"].shape[0] >= seq_len]
        if not valid:
            # Fallback to shortest available length >= 2
            valid = [i for i, ep in enumerate(eps) if ep["obs"].shape[0] >= 2]
            if not valid:
                return None
            seq_len = min(seq_len, min(int(eps[i]["obs"].shape[0]) for i in valid))

        picks = [valid[int(torch.randint(0, len(valid), (1,)).item())] for _ in range(batch_size)]
        o_l, no_l, a_l, r_l, d_l = [], [], [], [], []
        for eid in picks:
            ep = eps[eid]
            n_t = int(ep["obs"].shape[0])
            start = int(torch.randint(0, n_t - seq_len + 1, (1,)).item())
            end = start + seq_len
            o_l.append(ep["obs"][start:end].float())
            no_l.append(ep["next_obs"][start:end].float())
            a_l.append(ep["action"][start:end].float())
            r_l.append(ep["reward"][start:end].float())
            d_l.append(ep["terminated"][start:end].float())

        return {
            "obs": normalize_obs_tensor(torch.stack(o_l, dim=0).to(device), obs_mean, obs_std),
            "next_obs": normalize_obs_tensor(torch.stack(no_l, dim=0).to(device), obs_mean, obs_std),
            "action": normalize_action_tensor(torch.stack(a_l, dim=0).to(device), self.action_type, self.action_dim, action_low, action_high),
            "reward": torch.stack(r_l, dim=0).to(device),
            "terminated": torch.stack(d_l, dim=0).to(device),
        }

    def state_dict(self) -> dict:
        def _clone_val(v):
            return v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)

        def _clone_list(lst: list[dict]) -> list[dict]:
            return [{k: _clone_val(v) for k, v in ep.items()} for ep in lst]

        return {
            "buffer_mode": self.buffer_mode,
            "fifo": _clone_list(self._fifo),
            "recent_full": _clone_list(self._recent_full),
            "recent_sw": _clone_list(self._recent_sw),
            "archive_full": _clone_list(self._archive_full),
            "archive_sw": _clone_list(self._archive_sw),
            "ptr": self.ptr,
            "ptr_recent_full": self._ptr_recent_full,
            "ptr_recent_sw": self._ptr_recent_sw,
            "total_transitions": self.total_transitions,
        }

    def load_state_dict(self, state: dict) -> None:
        def _load_val(v):
            return v.detach().cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)

        def _load_list(lst: list[dict], cap: int) -> list[dict]:
            return [{k: _load_val(v) for k, v in ep.items()} for ep in lst[:cap]]

        if "recent_full" in state or "fifo" in state:
            self.buffer_mode = str(state.get("buffer_mode", self.buffer_mode))
            self._fifo = _load_list(state.get("fifo", []), self.max_episodes)
            self._recent_full = _load_list(state.get("recent_full", []), self._cap_recent_full)
            self._recent_sw = _load_list(state.get("recent_sw", []), self._cap_recent_sw)
            self._archive_full = _load_list(state.get("archive_full", []), self._cap_archive_full)
            self._archive_sw = _load_list(state.get("archive_sw", []), self._cap_archive_sw)
            self.ptr = int(state.get("ptr", len(self._fifo))) % max(1, self.max_episodes)
            self._ptr_recent_full = int(state.get("ptr_recent_full", len(self._recent_full))) % max(1, self._cap_recent_full)
            self._ptr_recent_sw = int(state.get("ptr_recent_sw", len(self._recent_sw))) % max(1, self._cap_recent_sw)
        else:
            # Backward compatibility with legacy checkpoints storing flat "episodes"
            eps = state.get("episodes", [])
            if self.buffer_mode == "fifo":
                self._fifo = _load_list(eps, self.max_episodes)
                self.ptr = int(state.get("ptr", len(self._fifo))) % max(1, self.max_episodes)
            else:
                self._recent_full, self._recent_sw, self._archive_full, self._archive_sw = [], [], [], []
                for ep in eps[: self.max_episodes]:
                    ep_c = {k: _load_val(v) for k, v in ep.items()}
                    if int(ep_c.get("is_switched_seg", 0)) == 0:
                        if len(self._recent_full) < self._cap_recent_full:
                            self._recent_full.append(ep_c)
                        elif len(self._archive_full) < self._cap_archive_full:
                            self._archive_full.append(ep_c)
                    else:
                        if len(self._recent_sw) < self._cap_recent_sw:
                            self._recent_sw.append(ep_c)
                        elif len(self._archive_sw) < self._cap_archive_sw:
                            self._archive_sw.append(ep_c)
                self._ptr_recent_full = len(self._recent_full) % max(1, self._cap_recent_full)
                self._ptr_recent_sw = len(self._recent_sw) % max(1, self._cap_recent_sw)
        self._dirty = True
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
        per_policy_betas: torch.Tensor | None = None,
        thompson_head_ids: torch.Tensor | None = None,
        discrete_stochastic: bool = True,
        spec: PolicyGraphSpec | None = None,
    ) -> torch.Tensor:
        """Unroll B policies over M posterior latent start states for H differentiable RSSM steps + live V_psi(s_H, theta).

        Uses Straight-Through one-hot categorical actions for discrete envs (sampled via Categorical when
        discrete_stochastic=True to match stochastic rollouts, or argmax when False) so prior_step always
        receives in-distribution one-hot actions while preserving smooth gradients through softmax probabilities.
        """
        active_spec = critic.graph_spec if spec is None else spec
        b_size = flat_params.shape[0]
        m_states = h0.shape[0]
        h = h0.unsqueeze(0).expand(b_size, -1, -1).reshape(b_size * m_states, self.deter_dim)
        z = z0.unsqueeze(0).expand(b_size, -1, -1).reshape(b_size * m_states, self.stoch_dim)
        s_obs = s0_obs.unsqueeze(0).expand(b_size, -1, -1)  # [B, M, D_obs]

        alive = torch.ones((b_size, m_states), dtype=flat_params.dtype, device=flat_params.device)
        disc = 1.0
        total_raw = torch.zeros((b_size, m_states), dtype=flat_params.dtype, device=flat_params.device)

        for _ in range(horizon):
            act = batched_policy_action_dist(flat_params, active_spec, s_obs, self.action_type)  # [B, M, A]
            if self.action_type == "discrete":
                if discrete_stochastic:
                    a_idx = torch.distributions.Categorical(probs=act.clamp(min=1e-6)).sample()
                else:
                    a_idx = act.argmax(dim=-1)
                one_hot = F.one_hot(a_idx, num_classes=self.action_dim).to(dtype=act.dtype)
                act_in = act + (one_hot - act).detach()
            else:
                act_in = act
            act_flat = act_in.reshape(b_size * m_states, self.action_dim)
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
        _, _, v_term_norm = critic.forward_state_v_lcb(
            flat_params,
            s_obs,
            lcb_beta=lcb_beta,
            target=False,
            per_policy_betas=per_policy_betas,
            thompson_head_ids=thompson_head_ids,
            spec=active_spec,
        )
        v_term_raw = critic.denormalize_return(v_term_norm)
        total_raw = total_raw + disc * alive * v_term_raw
        # Return in smooth normalized symlog space for stable, scale-free gradients across all envs!
        return critic.normalize_return(total_raw).mean(dim=-1)  # [B]

    def imagine_return_with_live_critic_hetero(
        self,
        specs: Sequence[PolicyGraphSpec],
        flat_params_list: Sequence[torch.Tensor],
        critic: StrategyCriticEnsemble,
        h0: torch.Tensor,
        z0: torch.Tensor,
        s0_obs: torch.Tensor,
        horizon: int = 6,
        gamma: float = 0.99,
        lcb_beta: float = 0.5,
        per_policy_betas: torch.Tensor | None = None,
        thompson_head_ids: torch.Tensor | None = None,
        discrete_stochastic: bool = True,
    ) -> torch.Tensor:
        """Jointly unroll B heterogeneous NAS policies in ONE batched RSSM pass + ONE batched live critic call."""
        b_size = len(flat_params_list)
        if b_size == 0:
            return torch.zeros((0,), dtype=h0.dtype, device=h0.device)
        m_states = h0.shape[0]
        h = h0.unsqueeze(0).expand(b_size, -1, -1).reshape(b_size * m_states, self.deter_dim)
        z = z0.unsqueeze(0).expand(b_size, -1, -1).reshape(b_size * m_states, self.stoch_dim)
        s_obs = s0_obs.unsqueeze(0).expand(b_size, -1, -1)

        alive = torch.ones((b_size, m_states), dtype=h0.dtype, device=h0.device)
        disc = 1.0
        total_raw = torch.zeros((b_size, m_states), dtype=h0.dtype, device=h0.device)

        for _ in range(horizon):
            act = batched_policy_action_dist_hetero(specs, flat_params_list, s_obs, self.action_type)  # [B, M, A]
            if self.action_type == "discrete":
                if discrete_stochastic:
                    a_idx = torch.distributions.Categorical(probs=act.clamp(min=1e-6)).sample()
                else:
                    a_idx = act.argmax(dim=-1)
                one_hot = F.one_hot(a_idx, num_classes=self.action_dim).to(dtype=act.dtype)
                act_in = act + (one_hot - act).detach()
            else:
                act_in = act
            act_flat = act_in.reshape(b_size * m_states, self.action_dim)
            h, z, _ = self.prior_step(h, z, act_flat)
            feat = torch.cat([h, z], dim=-1)

            r_sym = self.rew_decoder(feat).squeeze(-1).reshape(b_size, m_states)
            r_raw = symexp(r_sym.clamp(-8.0, 8.0))
            cont = torch.sigmoid(self.cont_decoder(feat).squeeze(-1)).reshape(b_size, m_states)
            s_obs = self.obs_decoder(feat).reshape(b_size, m_states, self.obs_dim).clamp(-5.0, 5.0)

            total_raw = total_raw + disc * alive * r_raw
            alive = alive * cont
            disc *= gamma

        _, _, v_term_norm = critic.forward_state_v_lcb_hetero(
            specs=specs,
            flat_params_list=flat_params_list,
            norm_obs=s_obs,
            lcb_beta=lcb_beta,
            target=False,
            per_policy_betas=per_policy_betas,
            thompson_head_ids=thompson_head_ids,
        )
        v_term_raw = critic.denormalize_return(v_term_norm)
        total_raw = total_raw + disc * alive * v_term_raw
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
    per_policy_steps: torch.Tensor | None = None,
    per_policy_betas: torch.Tensor | None = None,
    thompson_head_ids: torch.Tensor | None = None,
    spec: PolicyGraphSpec | None = None,
) -> torch.Tensor:
    """Path A (Model-Free H=0): Optimize B policies via unified 2-term gradient d/d(theta) E_s[V_psi(s, theta)].

    Supports per-policy ascent depths T_i (T_i=0 stays untouched), post-Adam normalized layerwise fan-in scaling,
    and Batch Thompson / epistemic spectrum across heads.
    """
    if init_params.shape[0] == 0 or len(buffer) == 0 or num_steps <= 0:
        return init_params.detach().cpu().clone()

    steps_vec = None if per_policy_steps is None else per_policy_steps.detach().to(device=device, dtype=torch.long)
    max_steps = int(steps_vec.max().item()) if steps_vec is not None else int(num_steps)
    if max_steps <= 0:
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
        scale_dev = None if param_scale is None else param_scale.detach().to(device=device, dtype=torch.float32).clamp(min=1e-3)
        rel_scale = None if scale_dev is None else (scale_dev / scale_dev.mean().clamp(min=1e-6)).unsqueeze(0)
        betas_dev = None if per_policy_betas is None else per_policy_betas.detach().to(device=device, dtype=torch.float32)
        ts_dev = None if thompson_head_ids is None else thompson_head_ids.detach().to(device=device, dtype=torch.long)
        optimizer = torch.optim.Adam([params_var], lr=lr)

        for step_idx in range(max_steps):
            if steps_vec is not None:
                act_idx = torch.nonzero(steps_vec > step_idx, as_tuple=False).squeeze(-1)
                if act_idx.numel() == 0:
                    break
                p_act = params_var[act_idx]
                betas_act = None if betas_dev is None else betas_dev[act_idx]
                ts_act = None if ts_dev is None else ts_dev[act_idx]
            else:
                act_idx = None
                p_act = params_var
                betas_act = betas_dev
                ts_act = ts_dev

            raw_s = buffer.sample_states(batch_states, device=device, init_frac=0.30)
            norm_s = normalize_obs_tensor(raw_s, obs_mean, obs_std)
            _, _, v_obj = critic.forward_state_v_lcb(
                p_act,
                norm_s,
                lcb_beta=lcb_beta,
                target=False,
                per_policy_betas=betas_act,
                thompson_head_ids=ts_act,
                spec=spec,
            )
            loss = -v_obj.mean(dim=-1).sum()
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_([params_var], grad_clip)
            prev_p = params_var.detach().clone()
            optimizer.step()
            # Post-Adam layerwise fan-in scaling + exact freezing of finished/0-step policies
            with torch.no_grad():
                step_delta = params_var - prev_p
                if rel_scale is not None:
                    step_delta = step_delta * rel_scale
                if act_idx is not None:
                    active_mask = (steps_vec > step_idx).to(dtype=step_delta.dtype).unsqueeze(-1)
                    step_delta = step_delta * active_mask
                params_var.copy_(prev_p + step_delta)
                if radii_dev is not None:
                    delta = params_var - anchor
                    norms = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    max_r = radii_dev.unsqueeze(-1)
                    params_var.copy_(anchor + delta * torch.clamp(max_r / norms, max=1.0))

        return params_var.detach().cpu()
    finally:
        for p, req in zip(critic.parameters(), prev_req):
            p.requires_grad_(req)
        critic.train(was_training)


def optimize_policies_via_state_critic_hetero(
    critic: StrategyCriticEnsemble,
    init_specs: Sequence[PolicyGraphSpec],
    init_params_list: Sequence[torch.Tensor],
    buffer: SequenceTrajectoryBuffer,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
    device: torch.device,
    use_layerwise_scale: bool = True,
    num_steps: int = 24,
    lr: float = 1e-3,
    lcb_beta: float = 0.5,
    max_step_radii: torch.Tensor | None = None,
    batch_states: int = 32,
    grad_clip: float = 2.0,
    per_policy_steps: torch.Tensor | None = None,
    per_policy_betas: torch.Tensor | None = None,
    thompson_head_ids: torch.Tensor | None = None,
    **kwargs,
) -> list[torch.Tensor]:
    """Jointly optimize B heterogeneous NAS policies via unified V_psi(s, theta) in ONE batched state-Q loop."""
    n = len(init_params_list)
    if n == 0 or len(buffer) == 0 or num_steps <= 0:
        return [p.detach().cpu().clone() for p in init_params_list]
    buckets = group_by_arch(init_specs)
    if len(buckets) == 1:
        b_spec, _ = buckets[0]
        sub_p = torch.stack([p.detach().cpu().float() for p in init_params_list], dim=0)
        p_scale = get_cached_param_scales(b_spec) if use_layerwise_scale else None
        opt_sub = optimize_policies_via_state_critic(
            critic=critic,
            init_params=sub_p,
            buffer=buffer,
            obs_mean=obs_mean,
            obs_std=obs_std,
            device=device,
            num_steps=num_steps,
            lr=lr,
            lcb_beta=lcb_beta,
            max_step_radii=max_step_radii,
            param_scale=p_scale,
            batch_states=batch_states,
            grad_clip=grad_clip,
            per_policy_steps=per_policy_steps,
            per_policy_betas=per_policy_betas,
            thompson_head_ids=thompson_head_ids,
            spec=b_spec,
        )
        return [opt_sub[i].clone() for i in range(n)]

    steps_vec = None if per_policy_steps is None else per_policy_steps.detach().to(device=device, dtype=torch.long)
    max_steps = int(steps_vec.max().item()) if steps_vec is not None else int(num_steps)
    if max_steps <= 0:
        return [p.detach().cpu().clone() for p in init_params_list]

    was_training = critic.training
    prev_req = [p.requires_grad for p in critic.parameters()]
    critic.eval()
    for p in critic.parameters():
        p.requires_grad_(False)

    try:
        radii_dev = None if max_step_radii is None else max_step_radii.detach().to(device=device, dtype=torch.float32)
        betas_dev = None if per_policy_betas is None else per_policy_betas.detach().to(device=device, dtype=torch.float32)
        ts_dev = None if thompson_head_ids is None else thompson_head_ids.detach().to(device=device, dtype=torch.long)

        b_info = []
        b_vars = []
        for b_spec, idxs in buckets:
            idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
            anc = torch.stack([init_params_list[i].detach().float() for i in idxs], dim=0).to(device)
            var = anc.clone().requires_grad_(True)
            rel_s = None
            if use_layerwise_scale:
                sc = get_cached_param_scales(b_spec).to(device=device, dtype=torch.float32).clamp(min=1e-3)
                rel_s = (sc / sc.mean().clamp(min=1e-6)).unsqueeze(0)
            b_steps = None if steps_vec is None else steps_vec[idx_t]
            b_rad = None if radii_dev is None else radii_dev[idx_t]
            b_info.append((b_spec, idxs, anc, var, rel_s, b_steps, b_rad))
            b_vars.append(var)

        optimizer = torch.optim.Adam(b_vars, lr=lr)
        for step_idx in range(max_steps):
            act_specs: list[PolicyGraphSpec] = []
            act_params: list[torch.Tensor] = []
            act_orig_idx: list[int] = []
            for b_spec, idxs, _, var, _, b_steps, _ in b_info:
                for loc_i, orig_i in enumerate(idxs):
                    if b_steps is None or int(b_steps[loc_i].item()) > step_idx:
                        act_specs.append(b_spec)
                        act_params.append(var[loc_i])
                        act_orig_idx.append(orig_i)
            if not act_params:
                break
            act_orig_t = torch.tensor(act_orig_idx, dtype=torch.long, device=device)
            betas_act = None if betas_dev is None else betas_dev[act_orig_t]
            ts_act = None if ts_dev is None else ts_dev[act_orig_t]

            raw_s = buffer.sample_states(batch_states, device=device)
            if raw_s.shape[0] == 0:
                break
            norm_s = normalize_obs_tensor(raw_s, obs_mean, obs_std)
            _, _, v_obj = critic.forward_state_v_lcb_hetero(
                specs=act_specs,
                flat_params_list=act_params,
                norm_obs=norm_s,
                lcb_beta=lcb_beta,
                target=False,
                per_policy_betas=betas_act,
                thompson_head_ids=ts_act,
            )
            loss = -v_obj.mean(dim=-1).sum()
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(b_vars, grad_clip)
            prev_list = [var.detach().clone() for var in b_vars]
            optimizer.step()
            with torch.no_grad():
                for (_, _, anc, var, rel_s, b_steps, b_rad), prev_p in zip(b_info, prev_list):
                    step_delta = var - prev_p
                    if rel_s is not None:
                        step_delta = step_delta * rel_s
                    if b_steps is not None:
                        step_delta = step_delta * (b_steps > step_idx).to(dtype=step_delta.dtype).unsqueeze(-1)
                    var.copy_(prev_p + step_delta)
                    if b_rad is not None:
                        delta = var - anc
                        norms = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                        var.copy_(anc + delta * torch.clamp(b_rad.unsqueeze(-1) / norms, max=1.0))

        out: list[torch.Tensor | None] = [None] * n
        for _, idxs, _, var, _, _, _ in b_info:
            cpu_v = var.detach().cpu()
            for loc_i, orig_i in enumerate(idxs):
                out[orig_i] = cpu_v[loc_i].clone()
        return [t for t in out if t is not None]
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
    batch_contexts: int = 20,
    ctx_len: int = 4,
    grad_clip: float = 2.0,
    per_policy_steps: torch.Tensor | None = None,
    per_policy_betas: torch.Tensor | None = None,
    thompson_head_ids: torch.Tensor | None = None,
    ctx_refresh_every: int = 1,
    discrete_stochastic: bool = True,
    spec: PolicyGraphSpec | None = None,
) -> torch.Tensor:
    """Path B (Dreamer RSSM H=6 + Live V_psi(s_H, theta)): Differentiable short-horizon imagined policy ascent.

    Supports active-policy slicing for per-policy depths T_i (2.4x faster, identical math), cached posterior
    context refreshes, post-Adam normalized layerwise fan-in scaling, and Batch Thompson / epistemic spectrum.
    """
    if init_params.shape[0] == 0 or len(buffer) == 0 or num_steps <= 0:
        return init_params.detach().cpu().clone()

    steps_vec = None if per_policy_steps is None else per_policy_steps.detach().to(device=device, dtype=torch.long)
    max_steps = int(steps_vec.max().item()) if steps_vec is not None else int(num_steps)
    if max_steps <= 0:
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
        scale_dev = None if param_scale is None else param_scale.detach().to(device=device, dtype=torch.float32).clamp(min=1e-3)
        rel_scale = None if scale_dev is None else (scale_dev / scale_dev.mean().clamp(min=1e-6)).unsqueeze(0)
        betas_dev = None if per_policy_betas is None else per_policy_betas.detach().to(device=device, dtype=torch.float32)
        ts_dev = None if thompson_head_ids is None else thompson_head_ids.detach().to(device=device, dtype=torch.long)
        optimizer = torch.optim.Adam([params_var], lr=lr)
        refresh_k = max(1, int(ctx_refresh_every))
        h0 = None
        z0 = None
        s0_obs = None

        for step_idx in range(max_steps):
            if steps_vec is not None:
                act_idx = torch.nonzero(steps_vec > step_idx, as_tuple=False).squeeze(-1)
                if act_idx.numel() == 0:
                    break
                p_act = params_var[act_idx]
                betas_act = None if betas_dev is None else betas_dev[act_idx]
                ts_act = None if ts_dev is None else ts_dev[act_idx]
            else:
                act_idx = None
                p_act = params_var
                betas_act = betas_dev
                ts_act = ts_dev

            if h0 is None or (step_idx % refresh_k == 0):
                seq = buffer.sample_sequences(batch_contexts, ctx_len, obs_mean, obs_std, action_low, action_high, device)
                if seq is None:
                    break
                with torch.no_grad():
                    hs, zs, _, _ = rssm.observe_sequence(seq["obs"], seq["action"])
                    h0 = hs[:, -1].detach()
                    z0 = zs[:, -1].detach()
                    s0_obs = seq["obs"][:, -1].detach()
            imag_vals = rssm.imagine_return_with_live_critic(
                flat_params=p_act,
                critic=critic,
                h0=h0,
                z0=z0,
                s0_obs=s0_obs,
                horizon=horizon,
                gamma=gamma,
                lcb_beta=lcb_beta,
                per_policy_betas=betas_act,
                thompson_head_ids=ts_act,
                discrete_stochastic=discrete_stochastic,
                spec=spec,
            )
            loss = -imag_vals.sum()
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_([params_var], grad_clip)
            prev_p = params_var.detach().clone()
            optimizer.step()
            # Post-Adam layerwise fan-in scaling + exact freezing of finished/0-step policies
            with torch.no_grad():
                step_delta = params_var - prev_p
                if rel_scale is not None:
                    step_delta = step_delta * rel_scale
                if act_idx is not None:
                    active_mask = (steps_vec > step_idx).to(dtype=step_delta.dtype).unsqueeze(-1)
                    step_delta = step_delta * active_mask
                params_var.copy_(prev_p + step_delta)
                if radii_dev is not None:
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


def optimize_policies_via_rssm_hetero(
    rssm: DreamerRSSM,
    critic: StrategyCriticEnsemble,
    init_specs: Sequence[PolicyGraphSpec],
    init_params_list: Sequence[torch.Tensor],
    buffer: SequenceTrajectoryBuffer,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
    action_low: np.ndarray | None,
    action_high: np.ndarray | None,
    device: torch.device,
    use_layerwise_scale: bool = True,
    num_steps: int = 20,
    lr: float = 1e-3,
    horizon: int = 6,
    gamma: float = 0.99,
    lcb_beta: float = 0.5,
    max_step_radii: torch.Tensor | None = None,
    batch_contexts: int = 20,
    ctx_len: int = 4,
    grad_clip: float = 2.0,
    per_policy_steps: torch.Tensor | None = None,
    per_policy_betas: torch.Tensor | None = None,
    thompson_head_ids: torch.Tensor | None = None,
    ctx_refresh_every: int = 1,
    discrete_stochastic: bool = True,
    **kwargs,
) -> list[torch.Tensor]:
    """Jointly optimize B heterogeneous NAS policies in ONE batched Dreamer RSSM imagination loop (zero redundant RSSM unrolls)."""
    n = len(init_params_list)
    if n == 0 or len(buffer) == 0 or num_steps <= 0:
        return [p.detach().cpu().clone() for p in init_params_list]
    buckets = group_by_arch(init_specs)
    if len(buckets) == 1:
        b_spec, _ = buckets[0]
        sub_p = torch.stack([p.detach().cpu().float() for p in init_params_list], dim=0)
        p_scale = get_cached_param_scales(b_spec) if use_layerwise_scale else None
        opt_sub = optimize_policies_via_rssm(
            rssm=rssm,
            critic=critic,
            init_params=sub_p,
            buffer=buffer,
            obs_mean=obs_mean,
            obs_std=obs_std,
            action_low=action_low,
            action_high=action_high,
            device=device,
            num_steps=num_steps,
            lr=lr,
            horizon=horizon,
            gamma=gamma,
            lcb_beta=lcb_beta,
            max_step_radii=max_step_radii,
            param_scale=p_scale,
            batch_contexts=batch_contexts,
            ctx_len=ctx_len,
            grad_clip=grad_clip,
            per_policy_steps=per_policy_steps,
            per_policy_betas=per_policy_betas,
            thompson_head_ids=thompson_head_ids,
            ctx_refresh_every=ctx_refresh_every,
            discrete_stochastic=discrete_stochastic,
            spec=b_spec,
        )
        return [opt_sub[i].clone() for i in range(n)]

    steps_vec = None if per_policy_steps is None else per_policy_steps.detach().to(device=device, dtype=torch.long)
    max_steps = int(steps_vec.max().item()) if steps_vec is not None else int(num_steps)
    if max_steps <= 0:
        return [p.detach().cpu().clone() for p in init_params_list]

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
        radii_dev = None if max_step_radii is None else max_step_radii.detach().to(device=device, dtype=torch.float32)
        betas_dev = None if per_policy_betas is None else per_policy_betas.detach().to(device=device, dtype=torch.float32)
        ts_dev = None if thompson_head_ids is None else thompson_head_ids.detach().to(device=device, dtype=torch.long)

        b_info = []
        b_vars = []
        for b_spec, idxs in buckets:
            idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
            anc = torch.stack([init_params_list[i].detach().float() for i in idxs], dim=0).to(device)
            var = anc.clone().requires_grad_(True)
            rel_s = None
            if use_layerwise_scale:
                sc = get_cached_param_scales(b_spec).to(device=device, dtype=torch.float32).clamp(min=1e-3)
                rel_s = (sc / sc.mean().clamp(min=1e-6)).unsqueeze(0)
            b_steps = None if steps_vec is None else steps_vec[idx_t]
            b_rad = None if radii_dev is None else radii_dev[idx_t]
            b_info.append((b_spec, idxs, anc, var, rel_s, b_steps, b_rad))
            b_vars.append(var)

        optimizer = torch.optim.Adam(b_vars, lr=lr)
        refresh_k = max(1, int(ctx_refresh_every))
        h0 = z0 = s0_obs = None

        for step_idx in range(max_steps):
            act_specs: list[PolicyGraphSpec] = []
            act_params: list[torch.Tensor] = []
            act_orig_idx: list[int] = []
            for b_spec, idxs, _, var, _, b_steps, _ in b_info:
                for loc_i, orig_i in enumerate(idxs):
                    if b_steps is None or int(b_steps[loc_i].item()) > step_idx:
                        act_specs.append(b_spec)
                        act_params.append(var[loc_i])
                        act_orig_idx.append(orig_i)
            if not act_params:
                break
            act_orig_t = torch.tensor(act_orig_idx, dtype=torch.long, device=device)
            betas_act = None if betas_dev is None else betas_dev[act_orig_t]
            ts_act = None if ts_dev is None else ts_dev[act_orig_t]

            if h0 is None or (step_idx % refresh_k == 0):
                seq = buffer.sample_sequences(batch_contexts, ctx_len, obs_mean, obs_std, action_low, action_high, device)
                if seq is None:
                    break
                with torch.no_grad():
                    hs, zs, _, _ = rssm.observe_sequence(seq["obs"], seq["action"])
                    h0 = hs[:, -1].detach()
                    z0 = zs[:, -1].detach()
                    s0_obs = seq["obs"][:, -1].detach()

            imag_vals = rssm.imagine_return_with_live_critic_hetero(
                specs=act_specs,
                flat_params_list=act_params,
                critic=critic,
                h0=h0,
                z0=z0,
                s0_obs=s0_obs,
                horizon=horizon,
                gamma=gamma,
                lcb_beta=lcb_beta,
                per_policy_betas=betas_act,
                thompson_head_ids=ts_act,
                discrete_stochastic=discrete_stochastic,
            )
            loss = -imag_vals.sum()
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(b_vars, grad_clip)
            prev_list = [var.detach().clone() for var in b_vars]
            optimizer.step()
            with torch.no_grad():
                for (_, _, anc, var, rel_s, b_steps, b_rad), prev_p in zip(b_info, prev_list):
                    step_delta = var - prev_p
                    if rel_s is not None:
                        step_delta = step_delta * rel_s
                    if b_steps is not None:
                        step_delta = step_delta * (b_steps > step_idx).to(dtype=step_delta.dtype).unsqueeze(-1)
                    var.copy_(prev_p + step_delta)
                    if b_rad is not None:
                        delta = var - anc
                        norms = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                        var.copy_(anc + delta * torch.clamp(b_rad.unsqueeze(-1) / norms, max=1.0))

        out: list[torch.Tensor | None] = [None] * n
        for _, idxs, _, var, _, _, _ in b_info:
            cpu_v = var.detach().cpu()
            for loc_i, orig_i in enumerate(idxs):
                out[orig_i] = cpu_v[loc_i].clone()
        return [t for t in out if t is not None]
    finally:
        for p, req in zip(critic.parameters(), c_req):
            p.requires_grad_(req)
        for p, req in zip(rssm.parameters(), w_req):
            p.requires_grad_(req)
        critic.train(was_c_train)
        rssm.train(was_w_train)


def _compute_hetero_action_dist(
    specs: Sequence[PolicyGraphSpec],
    flat_params_list: Sequence[torch.Tensor],
    norm_obs_3d: torch.Tensor,
    action_type: str,
) -> torch.Tensor:
    """Compute pi_theta(a | s) [B, M, A] across B heterogeneous architectures via architecture bucketing."""
    b_size, m_states, _ = norm_obs_3d.shape
    action_dim = specs[0].layer_dims[-1]
    out = torch.empty((b_size, m_states, action_dim), dtype=norm_obs_3d.dtype, device=norm_obs_3d.device)
    for b_spec, idxs in group_by_arch(specs):
        idx_t = torch.tensor(idxs, dtype=torch.long, device=norm_obs_3d.device)
        sub_p = torch.stack([flat_params_list[i].to(norm_obs_3d.device) for i in idxs], dim=0)
        sub_a = batched_policy_action_dist(sub_p, b_spec, norm_obs_3d[idx_t], action_type)
        out[idx_t] = sub_a
    return out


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

    Phase 1: Joint Graph Transformer + state-Q updates (Initial-state counterfactual RankNet+Huber + MC RTG + TD).
    Phase 2: Fast state-head-only updates over cached policy embeddings (achieving ~50k transition updates/iter on CPU).
    Automatically handles heterogeneous NAS architectures when buffer episodes carry `arch_dict`.
    """
    if len(buffer) < 4 or not critic.has_state_critic:
        return {"mc_loss": float("nan"), "td_loss": float("nan"), "state_q_loss": float("nan")}

    critic.train()
    mc_vals, td_vals, tot_vals = [], [], []
    default_spec = critic.graph_spec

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
        is_hetero = batch["flat_params"] is None
        batch_specs = (
            [default_spec if ad is None else spec_from_arch_dict(ad) for ad in batch["arch_dicts"]]
            if is_hetero and batch.get("arch_dicts") is not None
            else None
        )
        td_next_act = None
        if is_hetero:
            assert batch_specs is not None and batch["flat_params_list"] is not None
            with torch.no_grad():
                td_next_act = _compute_hetero_action_dist(
                    batch_specs, batch["flat_params_list"], batch["td_nobs"], buffer.action_type
                )
        for member, opt in zip(critic.critics, critic_optimizers):
            opt.zero_grad()
            if is_hetero:
                readout = member.encode_policy_hetero(batch_specs, batch["flat_params_list"])
            else:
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
                seed_groups=batch.get("seed_groups"),
                td_next_act_dist=td_next_act,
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
        eps_all = buffer.episodes
        n_eps = len(eps_all)
        cache_n = min(n_eps, 64)
        cache_eids = buffer.sample_episode_indices(cache_n)
        cache_params_list = [eps_all[i]["params"] for i in cache_eids]
        cache_arch_dicts = [eps_all[i].get("arch_dict") for i in cache_eids]
        cache_is_hetero = any(ad is not None for ad in cache_arch_dicts) or any(
            p.shape != cache_params_list[0].shape for p in cache_params_list
        )
        if cache_is_hetero:
            cache_specs = [default_spec if ad is None else spec_from_arch_dict(ad) for ad in cache_arch_dicts]
            cache_params_dev = [p.to(device) for p in cache_params_list]
            cache_params = None
            with torch.no_grad():
                cached_readouts = [
                    member.encode_policy_hetero(cache_specs, cache_params_dev).detach() for member in critic.critics
                ]
        else:
            cache_specs = None
            cache_params_dev = None
            cache_params = torch.stack(cache_params_list, dim=0).to(device)
            with torch.no_grad():
                cached_readouts = [member.encode_policy(cache_params).detach() for member in critic.critics]

        b_head = min(num_policies_per_batch, cache_n)
        for _ in range(head_updates):
            sub_idx = torch.randint(0, cache_n, (b_head,))
            sub_idx_list = sub_idx.tolist()
            sub_eids = [cache_eids[int(k)] for k in sub_idx_list]
            flat_p = None if cache_is_hetero else cache_params[sub_idx]

            init_obs_l, init_act_l, init_rtg_l, sg_l = [], [], [], []
            mc_obs_l, mc_act_l, mc_rtg_l, mc_mask_l = [], [], [], []
            td_obs_l, td_act_l, td_rew_l, td_nobs_l, td_term_l = [], [], [], [], []
            for eid in sub_eids:
                ep = eps_all[eid]
                init_obs_l.append(ep["init_obs"].float())
                init_act_l.append(ep.get("init_action", ep["action"][0]).float())
                init_rtg_l.append(ep.get("init_rtg", ep["rtg"][0]).float())
                sg_val = ep.get("seed_group")
                sg_l.append(int(sg_val.item()) if sg_val is not None else -1)
                n_t = ep["obs"].shape[0]
                mi = torch.randint(0, n_t, (mc_states_per_pol,))
                mc_obs_l.append(ep["obs"][mi].float())
                mc_act_l.append(ep["action"][mi].float())
                mc_rtg_l.append(ep["rtg"][mi].float())
                ep_mask = ep.get("mc_mask")
                mc_mask_l.append(ep_mask[mi].float() if ep_mask is not None else torch.ones(mc_states_per_pol, dtype=torch.float32))

                src_eids = buffer.sample_episode_indices(td_states_per_pol)
                o_b, a_b, r_b, no_b, t_b = [], [], [], [], []
                for sid in src_eids:
                    sep = eps_all[sid]
                    st = int(torch.randint(0, sep["obs"].shape[0], (1,)).item())
                    o_b.append(sep["obs"][st].float())
                    a_b.append(sep["action"][st].float())
                    r_b.append(sep["reward"][st].float())
                    no_b.append(sep["next_obs"][st].float())
                    t_b.append(sep["terminated"][st].float())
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
            seed_groups = torch.tensor(sg_l, dtype=torch.long, device=device)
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

            td_next_act_h = None
            if cache_is_hetero:
                assert cache_specs is not None and cache_params_dev is not None
                sub_specs = [cache_specs[k] for k in sub_idx_list]
                sub_params = [cache_params_dev[k] for k in sub_idx_list]
                with torch.no_grad():
                    td_next_act_h = _compute_hetero_action_dist(sub_specs, sub_params, td_nobs, buffer.action_type)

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
                    seed_groups=seed_groups,
                    td_next_act_dist=td_next_act_h,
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
    flat_params_batch: torch.Tensor | Sequence[torch.Tensor],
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
    discrete_stochastic: bool = True,
    policy_specs: Sequence[PolicyGraphSpec] | None = None,
) -> torch.Tensor:
    """Out-of-sample evaluation of candidate policies using unified V_psi(s_0, theta) or Dreamer RSSM + live V_psi(s_H, theta)."""
    critic.eval()
    if policy_specs is not None:
        n = len(policy_specs)
        if n == 0:
            return torch.zeros((0,), dtype=torch.float32)
        fp_dev = [flat_params_batch[i].detach().float().to(device) for i in range(n)]
        if rssm is not None:
            rssm.eval()
            seq = buffer.sample_sequences(16, 4, obs_mean, obs_std, action_low, action_high, device)
            if seq is not None:
                hs, zs, _, _ = rssm.observe_sequence(seq["obs"], seq["action"])
                return rssm.imagine_return_with_live_critic_hetero(
                    specs=policy_specs,
                    flat_params_list=fp_dev,
                    critic=critic,
                    h0=hs[:, -1],
                    z0=zs[:, -1],
                    s0_obs=seq["obs"][:, -1],
                    horizon=horizon,
                    gamma=gamma,
                    lcb_beta=lcb_beta,
                    discrete_stochastic=discrete_stochastic,
                ).cpu()
        raw_s = buffer.sample_init_obs(24, device=device)
        norm_s = normalize_obs_tensor(raw_s, obs_mean, obs_std)
        v_mean, _, v_lcb = critic.forward_state_v_lcb_hetero(
            specs=policy_specs,
            flat_params_list=fp_dev,
            norm_obs=norm_s,
            lcb_beta=lcb_beta,
            target=False,
        )
        return (v_lcb if lcb_beta > 0.0 else v_mean).mean(dim=-1).cpu()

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
                discrete_stochastic=discrete_stochastic,
            ).cpu()
    raw_s = buffer.sample_init_obs(24, device=device)
    norm_s = normalize_obs_tensor(raw_s, obs_mean, obs_std)
    v_mean, _, v_lcb = critic.forward_state_v_lcb(flat_params_batch.to(device), norm_s, lcb_beta=lcb_beta, target=False)
    return (v_lcb if lcb_beta > 0.0 else v_mean).mean(dim=-1).cpu()

