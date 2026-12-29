"""Parallel Seed-Free Rollout Workers (Strategy Critic v3.1).

Executes a batch of StrategyGraph episodes across persistent `spawn` CPU workers with:
  - Strict single-thread BLAS/PyTorch per worker (`OMP/MKL/OPENBLAS=1`, `torch.set_num_threads(1)`).
  - One-time worker environment RNG initialization (`base_seed + worker_id * 10007`); every rollout
    calls plain `env.reset()` with ZERO `seed` argument (strictly seed-free training invariant).
  - Chunked IPC: splits `B_ep` tasks into `n_workers` chunks so `wm.state_dict()` is pickled once
    per worker per iteration rather than once per episode.
  - Clean `--num-workers 1` in-process fallback for unit tests, debugging, and bit-exact resume parity.
"""

from __future__ import annotations

from dataclasses import dataclass
import multiprocessing as mp
import os
import random

import numpy as np
import torch

from envs_stoch import EpisodeRecord, build_episode_record, make_stoch_env, scale_action_to_env
from strategy_graph import StrategyGraph
from world_motor import WorldModel

# Worker-local state (populated once per spawned process in _init_worker)
_W_ENV = None
_W_WM: WorldModel | None = None
_W_RNG: np.random.Generator | None = None


def seed_env_rng_once(env, seed: int) -> None:
    """Initialize environment RNGs once at construction so training calls plain `env.reset()`."""
    env.unwrapped._np_random = np.random.default_rng(int(seed))
    if hasattr(env, "_rng") and isinstance(env._rng, np.random.Generator):
        env._rng = np.random.default_rng(int(seed) + 100003)


def get_env_rng_state(env) -> dict:
    st = {"np_random_bg": env.unwrapped.np_random.bit_generator.state}
    if hasattr(env, "_rng") and isinstance(env._rng, np.random.Generator):
        st["wrapper_rng_bg"] = env._rng.bit_generator.state
    return st


def set_env_rng_state(env, st: dict | None) -> None:
    if not st:
        return
    if "np_random_bg" in st:
        if getattr(env.unwrapped, "_np_random", None) is None:
            env.unwrapped._np_random = np.random.default_rng(0)
        env.unwrapped._np_random.bit_generator.state = st["np_random_bg"]
    if "wrapper_rng_bg" in st and hasattr(env, "_rng") and isinstance(env._rng, np.random.Generator):
        env._rng.bit_generator.state = st["wrapper_rng_bg"]


@dataclass
class RolloutTask:
    task_idx: int
    graph_state: dict
    policy_id: int
    iteration: int
    action_noise_std: float = 0.0
    tau_r: float = 0.2


@dataclass
class RolloutResult:
    task_idx: int
    episode: EpisodeRecord
    eff_nodes: float
    active_slots: float
    occ: torch.Tensor  # [M] float32 CPU mean node occupancy


@torch.no_grad()
def _execute_single_unseeded(
    env,
    wm: WorldModel,
    graph: StrategyGraph,
    *,
    policy_id: int,
    iteration: int,
    action_noise_std: float = 0.0,
    tau_r: float = 0.2,
    device: torch.device | str = "cpu",
    noise_rng: np.random.Generator | None = None,
) -> tuple[EpisodeRecord, float, float, torch.Tensor]:
    """Execute one strictly unseeded training episode (`env.reset()` with zero seed arg)."""
    was_train = wm.training
    wm.eval()
    g = graph.to(device)
    obs, _ = env.reset()

    obs_list = [np.asarray(obs, dtype=np.float32)]
    act_list: list[np.ndarray] = []
    rew_list: list[float] = []
    cont_list: list[float] = []

    h_cur = torch.zeros(1, wm.d_h, device=device)
    a_prev = torch.zeros(1, wm.d_act, device=device)
    p_cur, s_cur = g.init_state(1)
    p_hist: list[torch.Tensor] = []

    terminated = False
    truncated = False
    is_first = True
    while not (terminated or truncated):
        obs_t = torch.as_tensor(obs_list[-1], dtype=torch.float32, device=device).unsqueeze(0)
        z_t, h_cur, _ = wm.step_belief(obs_t, a_prev, h_cur, is_first=is_first, use_ema=True)
        if is_first:
            p_in, s_in = g.init_state(1)
        else:
            p_in, s_in = p_cur, s_cur
        a_t, p_cur, s_cur = g.route_step(z_t, p_in, s_in, tau_r=tau_r)
        is_first = False
        p_hist.append(p_cur[0].cpu())

        if action_noise_std > 0.0:
            if noise_rng is not None:
                eps = torch.from_numpy(
                    noise_rng.normal(0.0, action_noise_std, size=tuple(a_t.shape)).astype(np.float32)
                ).to(device=device, dtype=a_t.dtype)
                a_exec = (a_t + eps).clamp(-1.0, 1.0)
            else:
                a_exec = (a_t + torch.randn_like(a_t) * action_noise_std).clamp(-1.0, 1.0)
        else:
            a_exec = a_t
        a_prev = a_exec
        a_np = a_exec[0].cpu().numpy().astype(np.float32)
        next_obs, rew, terminated, truncated, _ = env.step(scale_action_to_env(a_np, env.action_space))
        obs_list.append(np.asarray(next_obs, dtype=np.float32))
        act_list.append(a_np)
        rew_list.append(float(rew))
        cont_list.append(0.0 if terminated else 1.0)

    if was_train:
        wm.train()
    p_bar = torch.stack(p_hist, dim=0).mean(dim=0) if p_hist else torch.full((g.m_max,), 1.0 / g.m_max)
    eff_nodes = float(StrategyGraph.effective_active_nodes(p_bar).item())
    active_slots = float((p_bar > (0.25 / float(g.m_max))).float().sum().item())
    ep = build_episode_record(
        obs_list,
        act_list,
        rew_list,
        cont_list,
        policy_id=policy_id,
        seed=-1,
        iteration=iteration,
        is_exploratory=(action_noise_std > 0.0),
        terminated=terminated,
        truncated=truncated,
    )
    return ep, eff_nodes, active_slots, p_bar.float().cpu()


def _init_worker(env_cfg: dict, wm_cfg: dict, base_seed: int, id_queue) -> None:
    """Spawned worker initializer: 1 thread per worker + one-time env RNG seed."""
    global _W_ENV, _W_WM, _W_RNG
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    worker_id = int(id_queue.get())
    w_seed = int(base_seed) + (worker_id + 1) * 10007
    random.seed(w_seed)
    np.random.seed(w_seed % (2**31 - 1))
    torch.manual_seed(w_seed)
    _W_RNG = np.random.default_rng(w_seed + 555)

    _W_ENV = make_stoch_env(**env_cfg)
    seed_env_rng_once(_W_ENV, w_seed)
    _W_WM = WorldModel(**wm_cfg)
    _W_WM.eval()


def _tensors_to_numpy(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy()
    if isinstance(obj, dict):
        return {k: _tensors_to_numpy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_tensors_to_numpy(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_tensors_to_numpy(v) for v in obj)
    return obj


def _numpy_to_tensors(obj):
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj.copy())
    if isinstance(obj, dict):
        return {k: _numpy_to_tensors(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_numpy_to_tensors(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_numpy_to_tensors(v) for v in obj)
    return obj


def _pack_episode_np(ep: EpisodeRecord) -> dict:
    return {
        "obs": ep.obs.detach().cpu().numpy(),
        "act": ep.act.detach().cpu().numpy(),
        "rew": ep.rew.detach().cpu().numpy(),
        "cont": ep.cont.detach().cpu().numpy(),
        "is_first": ep.is_first.detach().cpu().numpy(),
        "is_valid_act": ep.is_valid_act.detach().cpu().numpy(),
        "ep_return": ep.ep_return,
        "ep_len": ep.ep_len,
        "seed": ep.seed,
        "iteration": ep.iteration,
        "policy_id": ep.policy_id,
        "is_exploratory": ep.is_exploratory,
        "is_switched": ep.is_switched,
        "terminated": ep.terminated,
        "truncated": ep.truncated,
    }


def _unpack_episode_np(d: dict) -> EpisodeRecord:
    return EpisodeRecord(
        obs=torch.from_numpy(d["obs"].copy()),
        act=torch.from_numpy(d["act"].copy()),
        rew=torch.from_numpy(d["rew"].copy()),
        cont=torch.from_numpy(d["cont"].copy()),
        is_first=torch.from_numpy(d["is_first"].copy()),
        is_valid_act=torch.from_numpy(d["is_valid_act"].copy()),
        ep_return=float(d["ep_return"]),
        ep_len=int(d["ep_len"]),
        seed=int(d["seed"]),
        iteration=int(d["iteration"]),
        policy_id=int(d["policy_id"]),
        graph_state=None,
        is_exploratory=bool(d["is_exploratory"]),
        is_switched=bool(d["is_switched"]),
        terminated=bool(d["terminated"]),
        truncated=bool(d["truncated"]),
    )


def _run_worker_chunk(payload: tuple[dict, list[tuple]]) -> list[tuple]:
    """Load `wm_state_dict` (NumPy) once per chunk, execute unseeded rollouts, return plain NumPy payloads (zero FDs)."""
    assert _W_ENV is not None and _W_WM is not None
    wm_sd_np, tasks = payload
    _W_WM.load_state_dict(_numpy_to_tensors(wm_sd_np))
    _W_WM.eval()
    results: list[tuple] = []
    for task_idx, g_sd_np, policy_id, iteration, action_noise_std, tau_r in tasks:
        g = StrategyGraph.from_state_dict(_numpy_to_tensors(g_sd_np), device="cpu")
        ep, eff, act_s, occ = _execute_single_unseeded(
            _W_ENV,
            _W_WM,
            g,
            policy_id=policy_id,
            iteration=iteration,
            action_noise_std=action_noise_std,
            tau_r=tau_r,
            device="cpu",
            noise_rng=_W_RNG,
        )
        results.append((task_idx, _pack_episode_np(ep), eff, act_s, occ.detach().cpu().numpy()))
    return results


class ParallelRolloutPool:
    """Chunked multiprocessing `spawn` pool (with `--num-workers 1` in-process fallback).

    All IPC payloads use plain NumPy arrays so zero PyTorch `/dev/shm` file descriptors are ever allocated.
    """

    def __init__(
        self,
        env_cfg: dict,
        wm_cfg: dict,
        *,
        num_workers: int = 4,
        base_seed: int = 0,
        local_env=None,
    ):
        self.env_cfg = dict(env_cfg)
        self.wm_cfg = dict(wm_cfg)
        self.num_workers = max(1, int(num_workers))
        self.base_seed = int(base_seed)
        self._owns_local_env = False
        self._local_env = local_env
        self._pool = None
        self._id_queue = None

        if self.num_workers == 1:
            if self._local_env is None:
                self._local_env = make_stoch_env(**self.env_cfg)
                seed_env_rng_once(self._local_env, self.base_seed * 10007 + 17)
                self._owns_local_env = True
        else:
            ctx = mp.get_context("spawn")
            self._id_queue = ctx.Queue()
            for wid in range(self.num_workers):
                self._id_queue.put(wid)
            self._pool = ctx.Pool(
                processes=self.num_workers,
                initializer=_init_worker,
                initargs=(self.env_cfg, self.wm_cfg, self.base_seed, self._id_queue),
            )

    def run_batch(
        self,
        wm: WorldModel,
        tasks: list[RolloutTask],
        *,
        device: torch.device | str = "cpu",
    ) -> list[RolloutResult]:
        """Run all `tasks` unseeded and return results sorted by `task_idx`."""
        if not tasks:
            return []
        if self.num_workers == 1 or self._pool is None:
            assert self._local_env is not None
            out: list[RolloutResult] = []
            for t in tasks:
                g = StrategyGraph.from_state_dict(t.graph_state, device=device)
                ep, eff, act_s, occ = _execute_single_unseeded(
                    self._local_env,
                    wm,
                    g,
                    policy_id=t.policy_id,
                    iteration=t.iteration,
                    action_noise_std=t.action_noise_std,
                    tau_r=t.tau_r,
                    device=device,
                )
                out.append(RolloutResult(task_idx=t.task_idx, episode=ep, eff_nodes=eff, active_slots=act_s, occ=occ))
            out.sort(key=lambda r: r.task_idx)
            return out

        wm_sd_np = _tensors_to_numpy(wm.state_dict())
        n_chunks = min(self.num_workers, len(tasks))
        buckets: list[list[tuple]] = [[] for _ in range(n_chunks)]
        for i, t in enumerate(tasks):
            buckets[i % n_chunks].append(
                (t.task_idx, _tensors_to_numpy(t.graph_state), t.policy_id, t.iteration, t.action_noise_std, t.tau_r)
            )
        payloads = [(wm_sd_np, b) for b in buckets if b]
        chunk_results = self._pool.map(_run_worker_chunk, payloads)
        flat = [
            RolloutResult(
                task_idx=int(t_idx),
                episode=_unpack_episode_np(ep_np),
                eff_nodes=float(eff),
                active_slots=float(act_s),
                occ=torch.from_numpy(occ_np.copy()),
            )
            for chunk in chunk_results
            for (t_idx, ep_np, eff, act_s, occ_np) in chunk
        ]
        flat.sort(key=lambda r: r.task_idx)
        return flat

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None
        if self._id_queue is not None:
            self._id_queue.close()
            self._id_queue = None
        if self._owns_local_env and self._local_env is not None:
            self._local_env.close()
            self._local_env = None
