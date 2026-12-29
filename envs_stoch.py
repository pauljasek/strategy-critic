"""Stochastic continuous-control environments, Episode-Boundary Storage Invariant,
Stratified Replay Buffer, and Adaptive 2-Stage CRN Racing Panel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Callable

import gymnasium as gym
import numpy as np
import torch

from popart import symlog
from strategy_graph import StrategyGraph


@dataclass
class BenchmarkConfig:
    env_name: str
    d_obs: int
    d_act: int
    d_e: int
    d_h: int
    n_w: int = 32
    k_w: int = 16
    d_z: int = 64
    d_u: int = 16
    m_max: int = 16
    n_ens: int = 5
    n_quant: int = 16
    n_vref: int = 3
    imag_horizon: int = 4
    m_start: int = 8
    s_particles: int = 4
    wind_power: float = 15.0
    turbulence_power: float = 1.5
    enable_wind: bool = True
    enable_gust: bool = False
    gust_prob: float = 0.02
    gust_impulse: float = 8.0
    gamma: float = 0.99
    max_episode_steps: int | None = None


def get_benchmark_config(env_name: str) -> BenchmarkConfig:
    if env_name == "LunarLanderContinuous-v3":
        return BenchmarkConfig(
            env_name=env_name,
            d_obs=8,
            d_act=2,
            d_e=16,
            d_h=128,
            n_w=32,
            k_w=16,
            d_z=32,   # [e_t (16), m_t (16)]
            d_u=16,
            m_max=16,
            wind_power=15.0,
            turbulence_power=1.5,
            enable_wind=True,
        )
    if env_name == "BipedalWalkerHardcore-v3":
        return BenchmarkConfig(
            env_name=env_name,
            d_obs=24,
            d_act=4,
            d_e=24,
            d_h=192,
            n_w=32,
            k_w=16,
            d_z=48,   # [e_t (24), m_t (24)]
            d_u=24,
            m_max=32,
            enable_wind=False,
        )
    env = gym.make(env_name)
    try:
        d_obs = int(np.prod(env.observation_space.shape))
        d_act = int(np.prod(env.action_space.shape))
    finally:
        env.close()
    d_e = min(64, max(16, d_obs))
    return BenchmarkConfig(
        env_name=env_name,
        d_obs=d_obs,
        d_act=d_act,
        d_e=d_e,
        d_h=128,
        d_z=2 * d_e,
        d_u=min(24, max(16, d_act * 4)),
        m_max=16,
        enable_wind=False,
    )


class GustImpulseWrapper(gym.Wrapper):
    """Optional stochastic gust impulse wrapper for LunarLanderContinuous-v3.

    Applies occasional horizontal linear impulses to the lander body using a seeded RNG
    so CRN seeds remain reproducible across candidate policies.
    """

    def __init__(self, env: gym.Env, gust_prob: float = 0.02, gust_impulse: float = 8.0):
        super().__init__(env)
        self.gust_prob = float(gust_prob)
        self.gust_impulse = float(gust_impulse)
        self._rng = np.random.default_rng(0)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(int(seed) + 100003)
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        lander = getattr(self.env.unwrapped, "lander", None)
        if lander is not None and self._rng.random() < self.gust_prob:
            direction = -1.0 if self._rng.random() < 0.5 else 1.0
            mag = float(self._rng.uniform(0.5, 1.0) * self.gust_impulse) * direction
            try:
                lander.ApplyLinearImpulse((mag, 0.0), lander.worldCenter, True)
            except Exception:
                pass
        return self.env.step(action)


def make_stoch_env(
    env_name: str = "LunarLanderContinuous-v3",
    *,
    enable_wind: bool = True,
    wind_power: float = 15.0,
    turbulence_power: float = 1.5,
    enable_gust: bool = False,
    gust_prob: float = 0.02,
    gust_impulse: float = 8.0,
    max_episode_steps: int | None = None,
) -> gym.Env:
    kwargs: dict = {}
    if env_name.startswith("LunarLander"):
        kwargs["enable_wind"] = bool(enable_wind)
        if enable_wind:
            kwargs["wind_power"] = float(wind_power)
            kwargs["turbulence_power"] = float(turbulence_power)
    if max_episode_steps is not None:
        kwargs["max_episode_steps"] = int(max_episode_steps)
    env = gym.make(env_name, **kwargs)
    if enable_gust and env_name.startswith("LunarLander"):
        env = GustImpulseWrapper(env, gust_prob=gust_prob, gust_impulse=gust_impulse)
    return env


def scale_action_to_env(action_norm: np.ndarray, action_space: gym.spaces.Box) -> np.ndarray:
    """Map normalized actions in [-1, 1] to the environment's Box bounds."""
    low = np.asarray(action_space.low, dtype=np.float32)
    high = np.asarray(action_space.high, dtype=np.float32)
    a = np.clip(np.asarray(action_norm, dtype=np.float32), -1.0, 1.0)
    return low + 0.5 * (a + 1.0) * (high - low)


def normalize_action_from_env(action_env: np.ndarray, action_space: gym.spaces.Box) -> np.ndarray:
    """Map environment Box actions back to [-1, 1]."""
    low = np.asarray(action_space.low, dtype=np.float32)
    high = np.asarray(action_space.high, dtype=np.float32)
    span = np.maximum(high - low, 1e-6)
    return np.clip(2.0 * (np.asarray(action_env, dtype=np.float32) - low) / span - 1.0, -1.0, 1.0)


@dataclass
class EpisodeRecord:
    """Single episode obeying the Episode-Boundary Storage Invariant.

    For an episode of `ep_len` transitions `(o_0, a_0) -> ... -> (o_{L-1}, a_{L-1}) -> o_L`:
      - All tensors have length `L + 1`.
      - Index `0` has `is_first = 1.0` (`o_reset`).
      - Index `L` (`o_terminal` or `o_last`) has `is_first = 0.0` and `is_valid_act = 0.0`
        (dummy trailing action/reward/cont = 0).
      - Transition `t -> t+1` (`t in [0, L-1]`) stores `r_t = rew[t]`, `c_t = cont[t]`
        (where `c_{L-1} = 0.0` if `terminated` and `1.0` if `truncated`), with `is_first[t+1] == 0.0`
        preserving the terminal `-100` transition while masking `o_terminal -> next o_reset`.
    """

    obs: torch.Tensor          # [L + 1, d_obs] float32 CPU
    act: torch.Tensor          # [L + 1, d_act] float32 CPU in [-1, 1]
    rew: torch.Tensor          # [L + 1] float32 CPU
    cont: torch.Tensor         # [L + 1] float32 CPU
    is_first: torch.Tensor     # [L + 1] float32 CPU (1 at t=0, 0 elsewhere incl. o_terminal)
    is_valid_act: torch.Tensor # [L + 1] float32 CPU (1 on [0..L-1], 0 on final o_terminal row)
    ep_return: float
    ep_len: int
    seed: int = 0
    iteration: int = 0
    policy_id: int = -1
    graph_state: dict[str, torch.Tensor] | None = None
    is_exploratory: bool = False
    is_switched: bool = False
    terminated: bool = False
    truncated: bool = False

    def compute_rtg(self, gamma: float = 0.99) -> torch.Tensor:
        """Compute discounted returns-to-go G_t for all rows [L + 1] (0 at terminal row L)."""
        n = self.rew.shape[0]
        rtg = torch.zeros(n, dtype=torch.float32)
        running = 0.0
        for t in range(self.ep_len - 1, -1, -1):
            running = float(self.rew[t].item()) + gamma * float(self.cont[t].item()) * running
            rtg[t] = running
        return rtg


@dataclass
class SequenceBatch:
    obs: torch.Tensor           # [B, T, d_obs]
    act: torch.Tensor           # [B, T, d_act]
    rew: torch.Tensor           # [B, T]
    cont: torch.Tensor          # [B, T]
    is_first: torch.Tensor      # [B, T]
    is_valid_act: torch.Tensor  # [B, T]
    rtg: torch.Tensor           # [B, T]
    ep_ret: torch.Tensor | None = None  # [B, T] episode return of the episode owning each step

    def to(self, device: torch.device | str) -> "SequenceBatch":
        return SequenceBatch(
            obs=self.obs.to(device),
            act=self.act.to(device),
            rew=self.rew.to(device),
            cont=self.cont.to(device),
            is_first=self.is_first.to(device),
            is_valid_act=self.is_valid_act.to(device),
            rtg=self.rtg.to(device),
            ep_ret=self.ep_ret.to(device) if self.ep_ret is not None else None,
        )


def build_episode_record(
    obs_list: list[np.ndarray],
    act_list: list[np.ndarray],
    rew_list: list[float],
    cont_list: list[float],
    *,
    seed: int = 0,
    iteration: int = 0,
    policy_id: int = -1,
    graph_state: dict[str, torch.Tensor] | None = None,
    is_exploratory: bool = False,
    is_switched: bool = False,
    terminated: bool = False,
    truncated: bool = False,
) -> EpisodeRecord:
    """Pack raw rollout lists (with len(obs_list) == len(act_list) + 1) into an EpisodeRecord."""
    ep_len = len(act_list)
    assert len(obs_list) == ep_len + 1, f"Expected obs_list len {ep_len + 1}, got {len(obs_list)}"
    d_act = int(np.asarray(act_list[0]).shape[-1]) if ep_len > 0 else 1

    obs_arr = np.asarray(obs_list, dtype=np.float32)
    act_arr = np.zeros((ep_len + 1, d_act), dtype=np.float32)
    if ep_len > 0:
        act_arr[:ep_len] = np.asarray(act_list, dtype=np.float32)
    rew_arr = np.zeros((ep_len + 1,), dtype=np.float32)
    if ep_len > 0:
        rew_arr[:ep_len] = np.asarray(rew_list, dtype=np.float32)
    cont_arr = np.zeros((ep_len + 1,), dtype=np.float32)
    if ep_len > 0:
        cont_arr[:ep_len] = np.asarray(cont_list, dtype=np.float32)

    is_first_arr = np.zeros((ep_len + 1,), dtype=np.float32)
    is_first_arr[0] = 1.0
    is_valid_act_arr = np.zeros((ep_len + 1,), dtype=np.float32)
    is_valid_act_arr[:ep_len] = 1.0

    return EpisodeRecord(
        obs=torch.from_numpy(obs_arr),
        act=torch.from_numpy(act_arr),
        rew=torch.from_numpy(rew_arr),
        cont=torch.from_numpy(cont_arr),
        is_first=torch.from_numpy(is_first_arr),
        is_valid_act=torch.from_numpy(is_valid_act_arr),
        ep_return=float(sum(rew_list)),
        ep_len=ep_len,
        seed=int(seed),
        iteration=int(iteration),
        policy_id=int(policy_id),
        graph_state=graph_state,
        is_exploratory=bool(is_exploratory),
        is_switched=bool(is_switched),
        terminated=bool(terminated),
        truncated=bool(truncated),
    )


class StratifiedEpisodeBuffer:
    """Two-zone stratified episode buffer: Recent FIFO window + 4-quartile return-stratified archive.

    Never pure FIFO, ensuring the Compilation Ratchet retains historical motor primitives
    and diverse failure/recovery episodes across training.
    """

    def __init__(self, max_episodes: int = 800, recent_frac: float = 0.4, seed: int = 0):
        self.max_episodes = max(8, int(max_episodes))
        self.recent_cap = max(4, int(round(self.max_episodes * recent_frac)))
        self.archive_cap = max(4, self.max_episodes - self.recent_cap)
        self.recent: list[EpisodeRecord] = []
        self.archive: list[EpisodeRecord] = []
        self._rng = random.Random(seed)
        self.total_added = 0

    def __len__(self) -> int:
        return len(self.recent) + len(self.archive)

    def all_episodes(self) -> list[EpisodeRecord]:
        return self.recent + self.archive

    def total_transitions(self) -> int:
        return sum(ep.ep_len for ep in self.recent) + sum(ep.ep_len for ep in self.archive)

    def add_episode(self, ep: EpisodeRecord) -> None:
        self.total_added += 1
        self.recent.append(ep)
        if len(self.recent) > self.recent_cap:
            evicted = self.recent.pop(0)
            self._insert_archive(evicted)

    def add_episodes(self, eps: list[EpisodeRecord]) -> None:
        for ep in eps:
            self.add_episode(ep)

    def _insert_archive(self, ep: EpisodeRecord) -> None:
        if len(self.archive) < self.archive_cap:
            self.archive.append(ep)
            return
        # 4-quartile return-stratified eviction: keep quartiles balanced by evicting from
        # the densest quartile (or matching quartile of incoming episode).
        rets = np.array([e.ep_return for e in self.archive], dtype=np.float64)
        q25, q50, q75 = np.quantile(rets, [0.25, 0.50, 0.75])
        bins: list[list[int]] = [[], [], [], []]
        for idx, r in enumerate(rets):
            if r <= q25:
                bins[0].append(idx)
            elif r <= q50:
                bins[1].append(idx)
            elif r <= q75:
                bins[2].append(idx)
            else:
                bins[3].append(idx)
        # Find incoming quartile; if that bin is at/above target quota, replace random member in it;
        # otherwise evict from the largest bin to maintain quartile balance.
        if ep.ep_return <= q25:
            in_bin = 0
        elif ep.ep_return <= q50:
            in_bin = 1
        elif ep.ep_return <= q75:
            in_bin = 2
        else:
            in_bin = 3
        target_per_bin = max(1, self.archive_cap // 4)
        if len(bins[in_bin]) >= target_per_bin:
            victim = self._rng.choice(bins[in_bin])
        else:
            largest_bin = max(range(4), key=lambda b: len(bins[b]))
            victim = self._rng.choice(bins[largest_bin])
        self.archive[victim] = ep

    def get_recent_episodes(self, min_iteration: int | None = None) -> list[EpisodeRecord]:
        if min_iteration is None:
            return list(self.recent)
        return [ep for ep in self.all_episodes() if ep.iteration >= min_iteration]

    def _pick_episode(self, recent_only: bool = False, recent_prob: float = 0.5) -> EpisodeRecord:
        if recent_only or not self.archive:
            return self._rng.choice(self.recent)
        if not self.recent:
            return self._rng.choice(self.archive)
        if self._rng.random() < recent_prob:
            return self._rng.choice(self.recent)
        return self._rng.choice(self.archive)

    def sample_episodes(
        self,
        n: int,
        *,
        recent_only: bool = False,
        recent_prob: float = 0.5,
        with_graph_only: bool = False,
        min_iteration: int | None = None,
    ) -> list[EpisodeRecord]:
        if min_iteration is not None:
            pool = [ep for ep in self.all_episodes() if ep.iteration >= min_iteration]
        elif recent_only:
            pool = list(self.recent)
        else:
            pool = self.all_episodes()
        if with_graph_only:
            pool = [ep for ep in pool if ep.graph_state is not None]
        if not pool:
            return []
        return [self._rng.choice(pool) for _ in range(n)]

    def recent_median_return(self) -> float:
        """Scale-free recent median return P_50(D_R) for SPEAR/TSIL advantage recalibration."""
        pool = self.recent if self.recent else self.archive
        if not pool:
            return -float("inf")
        return float(np.median([ep.ep_return for ep in pool]))

    def buffer_percentile_return(self, q: float = 0.85) -> float:
        """Scale-free quantile return P_q across the full buffer (recent + archive)."""
        pool = self.all_episodes()
        if not pool:
            return -float("inf")
        q_clamped = max(0.0, min(1.0, float(q)))
        return float(np.quantile([ep.ep_return for ep in pool], q_clamped))

    def _top_quartile_pool(self, top_frac: float = 0.10) -> list[EpisodeRecord]:
        pool = self.all_episodes()
        if len(pool) <= 4:
            return pool
        rets = np.asarray([ep.ep_return for ep in pool], dtype=np.float64)
        q_cut = float(np.quantile(rets, max(0.0, min(0.99, 1.0 - float(top_frac)))))
        top = [ep for ep in pool if ep.ep_return >= q_cut]
        return top if top else pool

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device | str = "cpu",
        *,
        recent_only: bool = False,
        recent_prob: float = 0.5,
        tail_frac: float = 0.0,
        top_quartile_prob: float = 0.0,
        top_pool_frac: float = 0.10,
        gamma: float = 0.99,
    ) -> SequenceBatch:
        """Sample [B, T] contiguous sequences, packing episodes back-to-back across boundaries.

        Preserves the exact Episode-Boundary Storage Invariant:
          - Every episode ends with its `o_terminal` row (`is_first=0, is_valid_act=0`)
          - The immediately following episode begins with `o_reset` (`is_first=1, is_valid_act=1`)
        When `tail_frac > 0`, that fraction of sequences anchor their initial slice to include the
        episode's final transition so sparse terminal dynamics/rewards/continuations stay well-covered.
        When `top_quartile_prob > 0`, that fraction of sequences draw episodes from the top
        `top_pool_frac` (default 10%, P_90 top decile) return pool of the full buffer (100% scale-free).
        """
        assert len(self) > 0, "Cannot sample from an empty StratifiedEpisodeBuffer."
        sample_ep = self.recent[0] if self.recent else self.archive[0]
        d_obs = int(sample_ep.obs.shape[-1])
        d_act = int(sample_ep.act.shape[-1])
        top_q_pool = self._top_quartile_pool(top_frac=top_pool_frac) if top_quartile_prob > 0.0 else []

        obs_b = torch.zeros(batch_size, seq_len, d_obs, dtype=torch.float32)
        act_b = torch.zeros(batch_size, seq_len, d_act, dtype=torch.float32)
        rew_b = torch.zeros(batch_size, seq_len, dtype=torch.float32)
        cont_b = torch.zeros(batch_size, seq_len, dtype=torch.float32)
        is_first_b = torch.zeros(batch_size, seq_len, dtype=torch.float32)
        is_valid_act_b = torch.zeros(batch_size, seq_len, dtype=torch.float32)
        rtg_b = torch.zeros(batch_size, seq_len, dtype=torch.float32)
        ep_ret_b = torch.zeros(batch_size, seq_len, dtype=torch.float32)

        for b in range(batch_size):
            filled = 0
            first_chunk = True
            anchor_tail = tail_frac > 0.0 and (self._rng.random() < tail_frac)
            use_top_q = bool(top_q_pool) and (self._rng.random() < top_quartile_prob)
            while filled < seq_len:
                if use_top_q:
                    ep = self._rng.choice(top_q_pool)
                else:
                    ep = self._pick_episode(recent_only=recent_only, recent_prob=recent_prob)
                n_rows = ep.obs.shape[0]
                rtg_ep = ep.compute_rtg(gamma=gamma)
                if first_chunk and n_rows > 1:
                    if anchor_tail:
                        lo = max(0, n_rows - seq_len)
                        hi = max(lo, n_rows - 2)
                        start = self._rng.randint(lo, hi)
                    else:
                        max_start = max(0, n_rows - 2)
                        start = self._rng.randint(0, max_start)
                else:
                    start = 0
                take = min(seq_len - filled, n_rows - start)
                end = filled + take
                obs_b[b, filled:end] = ep.obs[start : start + take]
                act_b[b, filled:end] = ep.act[start : start + take]
                rew_b[b, filled:end] = ep.rew[start : start + take]
                cont_b[b, filled:end] = ep.cont[start : start + take]
                is_first_b[b, filled:end] = ep.is_first[start : start + take]
                is_valid_act_b[b, filled:end] = ep.is_valid_act[start : start + take]
                rtg_b[b, filled:end] = rtg_ep[start : start + take]
                ep_ret_b[b, filled:end] = float(ep.ep_return)
                filled = end
                first_chunk = False

        return SequenceBatch(
            obs=obs_b,
            act=act_b,
            rew=rew_b,
            cont=cont_b,
            is_first=is_first_b,
            is_valid_act=is_valid_act_b,
            rtg=rtg_b,
            ep_ret=ep_ret_b,
        ).to(device)

    def collect_targets_for_popart(self, gamma: float = 0.99) -> tuple[torch.Tensor, torch.Tensor]:
        """Collect all valid step rewards and returns-to-go for PopArt cold-start init."""
        rews = []
        rtgs = []
        for ep in self.all_episodes():
            if ep.ep_len > 0:
                rews.append(ep.rew[: ep.ep_len])
                rtgs.append(ep.compute_rtg(gamma=gamma)[: ep.ep_len])
        if not rews:
            return torch.zeros(1), torch.zeros(1)
        return torch.cat(rews, dim=0), torch.cat(rtgs, dim=0)


def rollout_random_episode(
    env: gym.Env,
    *,
    seed: int | None = None,
    iteration: int = 0,
    smooth_corr: float = 0.5,
    mode: str = "mixed",
) -> EpisodeRecord:
    """Collect an exploratory episode obeying the Episode-Boundary Storage Invariant.

    Modes:
      - "ar1": correlated random walk controlled by `smooth_corr`
      - "linear": random closed-loop tanh-linear policy (diverse persistent behaviors)
      - "piecewise": piecewise-constant action segments switching every 4..24 steps
      - "mixed": rotates across ("linear", "piecewise", "ar1")
    """
    if seed is None:
        obs, _ = env.reset()
        action_seed = random.getrandbits(63)
        rec_seed = -1
    else:
        obs, _ = env.reset(seed=int(seed))
        action_seed = int(seed) + 7919
        rec_seed = int(seed)
    rng = np.random.default_rng(action_seed)
    d_obs = int(np.prod(env.observation_space.shape))
    d_act = int(np.prod(env.action_space.shape))
    prev_a = np.zeros(d_act, dtype=np.float32)

    chosen_mode = mode
    if mode == "mixed":
        chosen_mode = ("linear", "piecewise", "ar1")[int(abs(action_seed)) % 3]

    W = rng.normal(0.0, 0.8, size=(d_act, d_obs)).astype(np.float32)
    b = rng.normal(0.0, 0.5, size=(d_act,)).astype(np.float32)
    hold_action = rng.uniform(-1.0, 1.0, size=(d_act,)).astype(np.float32)
    hold_left = int(rng.integers(4, 25))

    obs_list = [np.asarray(obs, dtype=np.float32).reshape(-1)]
    act_list: list[np.ndarray] = []
    rew_list: list[float] = []
    cont_list: list[float] = []

    terminated = False
    truncated = False
    while not (terminated or truncated):
        if chosen_mode == "linear":
            noise = rng.normal(0.0, 0.1, size=(d_act,)).astype(np.float32)
            a_norm = np.clip(np.tanh(W @ obs_list[-1] + b) + noise, -1.0, 1.0).astype(np.float32)
        elif chosen_mode == "piecewise":
            if hold_left <= 0:
                hold_action = rng.uniform(-1.0, 1.0, size=(d_act,)).astype(np.float32)
                hold_left = int(rng.integers(4, 25))
            hold_left -= 1
            noise = rng.normal(0.0, 0.08, size=(d_act,)).astype(np.float32)
            a_norm = np.clip(hold_action + noise, -1.0, 1.0).astype(np.float32)
        else:
            raw_a = rng.uniform(-1.0, 1.0, size=(d_act,)).astype(np.float32)
            a_norm = np.clip(smooth_corr * prev_a + (1.0 - smooth_corr) * raw_a, -1.0, 1.0)
        prev_a = a_norm
        a_env = scale_action_to_env(a_norm, env.action_space)
        next_obs, r, terminated, truncated, _ = env.step(a_env)
        obs_list.append(np.asarray(next_obs, dtype=np.float32).reshape(-1))
        act_list.append(a_norm)
        rew_list.append(float(r))
        cont_list.append(0.0 if terminated else 1.0)

    return build_episode_record(
        obs_list,
        act_list,
        rew_list,
        cont_list,
        seed=rec_seed,
        iteration=iteration,
        is_exploratory=True,
        terminated=terminated,
        truncated=truncated,
    )

