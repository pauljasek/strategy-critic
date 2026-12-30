"""Parallel Chunked Seed-Free Rollout Workers for Strategy Critic v4.0.

Each worker initializes its environment RNG once at process startup and calls plain `env.reset()`
with zero seed argument during training. All IPC payloads across `spawn` worker pipes are converted
to plain NumPy arrays (zero PyTorch shared-memory file-descriptor leaks on Linux).
"""

from __future__ import annotations

import multiprocessing
import os
import random
from typing import Sequence

import numpy as np
import torch

from envs_stoch import EpisodeRecord, build_episode_record, make_stoch_env, scale_action_to_env
from strategy_graph import StrategyGraph
from world_motor import WorldModel


_WORKER_ENV = None
_WORKER_WM = None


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


def _init_worker(env_cfg: dict, wm_cfg: dict, base_seed: int):
    global _WORKER_ENV, _WORKER_WM
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    ident = multiprocessing.current_process()._identity
    wid = int(ident[0]) if ident else 0
    w_seed = int(base_seed) + wid * 10007 + 17
    random.seed(w_seed)
    np.random.seed(w_seed % (2**31 - 1))
    torch.manual_seed(w_seed)

    _WORKER_ENV = make_stoch_env(**env_cfg)
    seed_env_rng_once(_WORKER_ENV, w_seed)
    _WORKER_WM = WorldModel(**wm_cfg).eval()


@torch.no_grad()
def run_single_episode(
    env,
    wm: WorldModel,
    graph: StrategyGraph,
    *,
    policy_id: int = -1,
    iteration: int = 0,
    deterministic: bool = False,
    tau_r: float = 0.2,
    seed: int | None = None,
    device: torch.device | str = "cpu",
    return_occ: bool = False,
):
    g = graph.to(device)
    if seed is None:
        obs, _ = env.reset()
        rec_seed = -1
    else:
        obs, _ = env.reset(seed=int(seed))
        rec_seed = int(seed)

    obs_list = [np.asarray(obs, dtype=np.float32)]
    act_list, rew_list, cont_list, p_hist = [], [], [], []
    h_cur = torch.zeros(1, wm.d_h, device=device)
    a_prev = torch.zeros(1, wm.d_act, device=device)
    p_cur, s_cur = g.init_state(1)

    terminated = truncated = False
    is_first = True
    while not (terminated or truncated):
        obs_t = torch.as_tensor(obs_list[-1], dtype=torch.float32, device=device).unsqueeze(0)
        z_t, h_cur, _ = wm.step_belief(obs_t, a_prev, h_cur, is_first=is_first, use_ema=True)
        p_in, s_in = g.init_state(1) if is_first else (p_cur, s_cur)
        a_t, p_cur, s_cur = g.route_step(z_t, p_in, s_in, tau_r=tau_r, deterministic=deterministic)
        is_first = False
        p_hist.append(p_cur[0].cpu())
        a_prev = a_t
        a_np = a_t[0].cpu().numpy().astype(np.float32)
        next_obs, rew, terminated, truncated, _ = env.step(scale_action_to_env(a_np, env.action_space))
        obs_list.append(np.asarray(next_obs, dtype=np.float32))
        act_list.append(a_np)
        rew_list.append(float(rew))
        cont_list.append(0.0 if terminated else 1.0)

    p_bar = torch.stack(p_hist, dim=0).mean(dim=0) if p_hist else torch.full((g.m_max,), 1.0 / g.m_max)
    eff_nodes = float(StrategyGraph.effective_active_nodes(p_bar).item())
    active_slots = float((p_bar > (0.25 / float(g.m_max))).float().sum().item())
    ep = build_episode_record(
        obs_list, act_list, rew_list, cont_list,
        policy_id=policy_id, seed=rec_seed, iteration=iteration,
        is_exploratory=(not deterministic), terminated=terminated, truncated=truncated,
    )
    if return_occ:
        return ep, eff_nodes, active_slots, p_bar.float().cpu()
    return ep, eff_nodes, active_slots


def _worker_run_chunk(args):
    wm_sd_np, items, iteration, deterministic, tau_r = args
    _WORKER_WM.load_state_dict(_numpy_to_tensors(wm_sd_np))
    _WORKER_WM.eval()
    results = []
    for idx_in_batch, policy_id, g_sd_np in items:
        g = StrategyGraph.from_state_dict(_numpy_to_tensors(g_sd_np), device="cpu")
        ep, eff, act, occ = run_single_episode(
            _WORKER_ENV, _WORKER_WM, g,
            policy_id=policy_id, iteration=iteration, deterministic=deterministic,
            tau_r=tau_r, seed=None, device="cpu", return_occ=True,
        )
        results.append((idx_in_batch, _pack_episode_np(ep), eff, act, occ.numpy()))
    return results


class ParallelRolloutPool:
    """Chunked seed-free parallel rollout pool with NumPy IPC (zero FD leaks) and in-process fallback."""

    def __init__(self, env_cfg: dict, wm_cfg: dict, *, num_workers: int = 4, base_seed: int = 0, local_env=None):
        self.env_cfg = dict(env_cfg)
        self.wm_cfg = dict(wm_cfg)
        self.num_workers = max(1, int(num_workers))
        self.pool = None
        self._local_env = None
        self._owns_local_env = False
        if self.num_workers > 1:
            ctx = multiprocessing.get_context("spawn")
            self.pool = ctx.Pool(
                processes=self.num_workers,
                initializer=_init_worker,
                initargs=(self.env_cfg, self.wm_cfg, int(base_seed)),
            )
        else:
            if local_env is not None:
                self._local_env = local_env
                self._owns_local_env = False
            else:
                self._local_env = make_stoch_env(**self.env_cfg)
                seed_env_rng_once(self._local_env, int(base_seed) + 17)
                self._owns_local_env = True

    def rollout_batch(
        self,
        wm: WorldModel,
        graphs: Sequence[StrategyGraph],
        policy_ids: Sequence[int],
        *,
        iteration: int,
        deterministic: bool = False,
        tau_r: float = 0.2,
        return_occ: bool = False,
    ) -> list[tuple]:
        n = len(graphs)
        if n == 0:
            return []
        if self.pool is None:
            was_t = wm.training
            wm.eval()
            dev = next(wm.parameters()).device
            out = [
                run_single_episode(
                    self._local_env, wm, g, policy_id=pid, iteration=iteration,
                    deterministic=deterministic, tau_r=tau_r, seed=None, device=dev, return_occ=return_occ,
                )
                for g, pid in zip(graphs, policy_ids)
            ]
            if was_t:
                wm.train()
            return out

        wm_sd_np = _tensors_to_numpy(wm.state_dict())
        items = [(i, int(policy_ids[i]), _tensors_to_numpy(graphs[i].state_dict())) for i in range(n)]
        k_chunks = min(self.num_workers, n)
        chunks = [items[i::k_chunks] for i in range(k_chunks)]
        tasks = [(wm_sd_np, ch, int(iteration), bool(deterministic), float(tau_r)) for ch in chunks]
        ordered: list[tuple | None] = [None] * n
        for ch_res in self.pool.map(_worker_run_chunk, tasks):
            for idx_b, ep_np, eff, act, occ_np in ch_res:
                ep = _unpack_episode_np(ep_np)
                if return_occ:
                    ordered[idx_b] = (ep, eff, act, torch.from_numpy(occ_np.copy()))
                else:
                    ordered[idx_b] = (ep, eff, act)
        return [r for r in ordered if r is not None]

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None
        if self._local_env is not None and self._owns_local_env:
            self._local_env.close()
            self._local_env = None
