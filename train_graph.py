#!/usr/bin/env python3
"""Strategy Critic v2 Minimal Core Trainer.

Features:
  - Self-contained direct-action StrategyGraph(K, U, E, b) (rank=0, stationary meaning)
  - Single-objective WorldModel (frozen Step-0 obs stats, belief-factored residual dynamics)
  - Plain PopArt-TQC Q_psi(z, a) + scalar V_zeta(z) + G^(0..4) Adam optimization
  - Lean 8 eps/iter single-stream rollout budget (4 screen + 2 confirm/explore + 2 noisy explore)
  - Separate fixed-seed ID (wind=15) & OOD (wind=20) evaluations
  - Clean A_phi plug-in (mixed 6 Adam + 6 A_phi portfolio, pure AWR, winner_source tracking)
  - Atomic periodic full-state checkpointing and bit-exact resume
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

from envs_stoch import (
    EpisodeRecord,
    StratifiedEpisodeBuffer,
    build_episode_record,
    get_benchmark_config,
    make_stoch_env,
    rollout_random_episode,
    scale_action_to_env,
)
from strategy_architect import (
    StrategyArchitect,
    build_imagined_trace,
    compute_architect_j_imag_loss,
    compute_awr_loss,
    generate_architect_candidates,
)
from strategy_critic import (
    LiveGraphActor,
    PopArtTQCCritic,
    compute_critic_loss,
    optimize_graphs_adam,
    soft_update_target,
)
from strategy_graph import StrategyGraph
from world_motor import WorldModel, compute_world_model_loss


@dataclass
class EliteEntry:
    policy_id: int
    graph: StrategyGraph
    mean_return: float
    source: str
    iteration: int
    returns: list[float] = field(default_factory=list)
    episodes: list[EpisodeRecord] = field(default_factory=list)

    def record_episode(self, ep: EpisodeRecord, *, window: int = 16, max_episodes: int = 6) -> None:
        self.returns = (self.returns + [float(ep.ep_return)])[-window:]
        self.mean_return = float(np.mean(self.returns))
        self.episodes = (self.episodes + [ep])[-max_episodes:]


@dataclass
class AWRPair:
    parent_graph: StrategyGraph
    parent_ep: EpisodeRecord
    winner_ep: EpisodeRecord
    advantage: float


def buffer_return_std(buf: StratifiedEpisodeBuffer) -> float:
    """Running episode-return standard deviation across the replay buffer (scale-invariant prior)."""
    eps = buf.all_episodes()
    if len(eps) < 2:
        return 1.0
    rets = np.asarray([ep.ep_return for ep in eps], dtype=np.float64)
    return max(float(rets.std()), 1e-3)


def policy_ucb_lcb(
    returns: list[float],
    sigma_buf: float,
    *,
    n0: float = 2.0,
    z: float = 1.0,
) -> tuple[float, float, float, float]:
    """Empirical-Bayes shrunk `(mu, sigma_hat, lcb, ucb)` for a policy's sliding return window.

    At `n = 1`, `sigma_hat == sigma_buf` identically (no zero-variance fluke or divide-by-zero).
    As `n` grows, `sigma_hat` smoothly tracks the policy's own return spread.
    """
    n = len(returns)
    sb = max(float(sigma_buf), 1e-3)
    if n == 0:
        return -1e9, sb, -1e9, 1e9
    arr = np.asarray(returns, dtype=np.float64)
    mu = float(arr.mean())
    sse = float(((arr - mu) ** 2).sum())
    var_hat = (float(n0) * (sb ** 2) + sse) / (float(n0) + max(n - 1, 0))
    sigma_hat = math.sqrt(max(var_hat, 1e-12))
    se = sigma_hat / math.sqrt(n)
    return mu, sigma_hat, mu - float(z) * se, mu + float(z) * se


def ucb_lcb_select_challenger(
    incumbent: EliteEntry,
    contenders: list[EliteEntry],
    sigma_buf: float,
    *,
    eval_window: int = 16,
    n0: float = 2.0,
    z: float = 1.0,
) -> EliteEntry | None:
    """Return the highest-mean contender with `UCB(G) > LCB(incumbent)` and `n < eval_window`, or None."""
    if not contenders:
        return None
    _, _, inc_lcb, _ = policy_ucb_lcb(incumbent.returns, sigma_buf, n0=n0, z=z)
    best_c: EliteEntry | None = None
    best_mu = -float("inf")
    for c in contenders:
        if len(c.returns) >= eval_window:
            continue
        c_mu, _, _, c_ucb = policy_ucb_lcb(c.returns, sigma_buf, n0=n0, z=z)
        if c_ucb > inc_lcb and c_mu > best_mu:
            best_mu = c_mu
            best_c = c
    return best_c


def ucb_lcb_update_elites_and_prune(
    elites: list[EliteEntry],
    contenders: list[EliteEntry],
    sigma_buf: float,
    *,
    n_min: int = 4,
    max_elites: int = 6,
    max_contenders: int = 6,
    eval_window: int = 16,
    n0: float = 2.0,
    z: float = 1.0,
) -> tuple[list[EliteEntry], list[EliteEntry], EliteEntry | None, EliteEntry | None]:
    """Apply `n_min`-gated LCB promotion, elite re-ranking, and dominated-contender pruning.

    Returns `(elites, contenders, promoted_contender_or_None, displaced_incumbent_or_None)`.
    """
    any_mature = any(len(e.returns) >= n_min for e in elites) or any(len(c.returns) >= n_min for c in contenders)

    def _elite_sort_key(e: EliteEntry) -> tuple[int, float]:
        _, _, lcb, _ = policy_ucb_lcb(e.returns, sigma_buf, n0=n0, z=z)
        mature_flag = 1 if (len(e.returns) >= n_min) else 0
        return (mature_flag if any_mature else 1, lcb)

    # First re-rank existing elites (handles incumbent regressing after refresh)
    elites = sorted(elites, key=_elite_sort_key, reverse=True)
    promoted: EliteEntry | None = None
    displaced: EliteEntry | None = None

    if elites and contenders:
        inc = elites[0]
        inc_key = _elite_sort_key(inc)
        eligible = [c for c in contenders if (len(c.returns) >= n_min)] if any_mature else list(contenders)
        if eligible:
            best_c = max(eligible, key=_elite_sort_key)
            if _elite_sort_key(best_c) > inc_key:
                promoted = best_c
                displaced = inc
                contenders = [c for c in contenders if c is not best_c]
                elites = [best_c] + elites
                elites = sorted(elites, key=_elite_sort_key, reverse=True)[:max_elites]
    elif not elites and contenders:
        best_c = max(contenders, key=_elite_sort_key)
        promoted = best_c
        contenders = [c for c in contenders if c is not best_c]
        elites = [best_c]

    elites = elites[:max_elites]

    # Prune dominated (UCB <= LCB(elites[0])) or exhausted (n >= eval_window) contenders; cap top-K by empirical mean
    if elites and contenders:
        _, _, inc_lcb, _ = policy_ucb_lcb(elites[0].returns, sigma_buf, n0=n0, z=z)
        scored = []
        for c in contenders:
            if len(c.returns) >= eval_window:
                continue
            c_mu, _, _, c_ucb = policy_ucb_lcb(c.returns, sigma_buf, n0=n0, z=z)
            if c_ucb > inc_lcb:
                scored.append((c_mu, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        contenders = [c for _, c in scored[:max_contenders]]
    else:
        contenders = contenders[:max_contenders]

    return elites, contenders, promoted, displaced


def _seed_env_rng_once(env, seed: int) -> None:
    """Initialize environment RNGs once at construction so training calls plain `env.reset()`."""
    env.unwrapped._np_random = np.random.default_rng(int(seed))
    if hasattr(env, "_rng") and isinstance(env._rng, np.random.Generator):
        env._rng = np.random.default_rng(int(seed) + 100003)


def _get_env_rng_state(env) -> dict:
    st = {"np_random_bg": env.unwrapped.np_random.bit_generator.state}
    if hasattr(env, "_rng") and isinstance(env._rng, np.random.Generator):
        st["wrapper_rng_bg"] = env._rng.bit_generator.state
    return st


def _set_env_rng_state(env, st: dict | None) -> None:
    if not st:
        return
    if "np_random_bg" in st:
        if getattr(env.unwrapped, "_np_random", None) is None:
            env.unwrapped._np_random = np.random.default_rng(0)
        env.unwrapped._np_random.bit_generator.state = st["np_random_bg"]
    if "wrapper_rng_bg" in st and hasattr(env, "_rng") and isinstance(env._rng, np.random.Generator):
        env._rng.bit_generator.state = st["wrapper_rng_bg"]


@torch.no_grad()
def rollout_graph(
    env,
    wm: WorldModel,
    graph: StrategyGraph,
    *,
    seed: int | None = None,
    policy_id: int = -1,
    iteration: int = 0,
    action_noise_std: float = 0.0,
    tau_r: float = 0.2,
    device: torch.device | str = "cpu",
) -> tuple[EpisodeRecord, float]:
    """Roll out a direct-action StrategyGraph in `env`; returns `(EpisodeRecord, eff_nodes)`.

    When `seed is None` (all training rollouts), calls plain `env.reset()` with no seed argument.
    """
    was_train = wm.training
    wm.eval()
    g = graph.to(device)
    if seed is None:
        obs, _ = env.reset()
        rec_seed = -1
    else:
        obs, _ = env.reset(seed=int(seed))
        rec_seed = int(seed)
    obs_list = [np.asarray(obs, dtype=np.float32)]
    act_list: list[np.ndarray] = []
    rew_list: list[float] = []
    cont_list: list[float] = []

    h_cur = torch.zeros(1, wm.d_h, device=device)
    a_prev = torch.zeros(1, wm.d_act, device=device)
    p_cur = torch.zeros(1, g.m_max, device=device)
    p_hist: list[torch.Tensor] = []

    terminated = False
    truncated = False
    is_first = True
    while not (terminated or truncated):
        obs_t = torch.as_tensor(obs_list[-1], dtype=torch.float32, device=device).unsqueeze(0)
        z_t, h_cur, _ = wm.step_belief(obs_t, a_prev, h_cur, is_first=is_first)
        p_in = torch.zeros_like(p_cur) if is_first else p_cur
        a_t, p_cur = g.route_step(z_t, p_in, tau_r=tau_r)
        is_first = False
        p_hist.append(p_cur[0].cpu())

        if action_noise_std > 0.0:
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
    ep = build_episode_record(
        obs_list, act_list, rew_list, cont_list,
        policy_id=policy_id, seed=rec_seed, iteration=iteration,
        terminated=terminated, truncated=truncated,
    )
    return ep, eff_nodes


def sample_critic_batch(
    buf: StratifiedEpisodeBuffer,
    wm: WorldModel,
    target_graph: StrategyGraph,
    *,
    batch_size: int = 64,
    warmup: int = 4,
    tau_r: float = 0.2,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample valid transitions `(z_t, a_t, r_t, c_t, z_{t+1}, a'_{t+1})` backed up strictly by `target_graph` (`elites[0]`).

    Samples contiguous windows of length `warmup + 2` and sequentially unrolls `target_graph.route_sequence`
    (resetting `p = 0` wherever `is_first == 1`) so `a'_{t+1}` uses `target_graph`'s own warmed-up routing state.
    """
    seq_len = warmup + 2
    seq = buf.sample_sequences(batch_size, seq_len, device=device)
    with torch.no_grad():
        z_seq, _, _, _ = wm.encode_sequence(seq.obs, seq.act, seq.is_first)

    # Pick the last step t = seq_len - 2 where transition t -> t+1 is valid
    valid_idx = torch.where((1.0 - seq.is_first[:, -1]) > 0.5)[0]
    if valid_idx.numel() == 0:
        valid_idx = torch.arange(batch_size, device=device)

    z_sub = z_seq[valid_idx]
    f_sub = seq.is_first[valid_idx]
    g_batch = target_graph.to(device).repeat_interleave(z_sub.shape[0])
    with torch.no_grad():
        a_next_seq, _ = g_batch.route_sequence(z_sub, is_first=f_sub, tau_r=tau_r)

    z_t = z_sub[:, -2]
    a_t = seq.act[valid_idx, -2]
    r_t = seq.rew[valid_idx, -2]
    c_t = seq.cont[valid_idx, -2]
    z_next = z_sub[:, -1]
    a_next = a_next_seq[:, -1]
    return z_t, a_t, r_t, c_t, z_next, a_next


@torch.no_grad()
def sample_imagination_starts(
    buf: StratifiedEpisodeBuffer,
    wm: WorldModel,
    critic: PopArtTQCCritic,
    seed_graphs: StrategyGraph,
    *,
    m_start: int = 32,
    tau_r: float = 0.2,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample M_start uniform start states from StratifiedEpisodeBuffer (shared across batch B)."""
    del critic  # Kept in signature for compatibility; buffer stratification handles return coverage.
    B = seed_graphs.batch_size
    seq = buf.sample_sequences(m_start, 6, device=device)
    z_seq, h_seq, e_seq, _ = wm.encode_sequence(seq.obs, seq.act, seq.is_first)

    t_idx = 4
    e_s = e_seq[:, t_idx].unsqueeze(0).expand(B, -1, -1).contiguous()
    h_s = h_seq[:, t_idx].unsqueeze(0).expand(B, -1, -1).contiguous()
    z_s = z_seq[:, t_idx].unsqueeze(0).expand(B, -1, -1).contiguous()

    # Warm up p_{t-1} for each candidate graph over steps 0..t_idx-1
    z_warm = z_seq[:, :t_idx].unsqueeze(0).expand(B, -1, -1, -1).reshape(B * m_start, t_idx, wm.d_z)
    f_warm = seq.is_first[:, :t_idx].unsqueeze(0).expand(B, -1, -1).reshape(B * m_start, t_idx)
    g_rep = seed_graphs.repeat_interleave(m_start)
    _, p_warm = g_rep.route_sequence(z_warm, is_first=f_warm, tau_r=tau_r)
    p_prev = p_warm[:, -1].view(B, m_start, seed_graphs.m_max)
    keep_s = (1.0 - seq.is_first[:, t_idx]).view(1, m_start, 1)
    p_s = (p_prev * keep_s).contiguous()
    return e_s, h_s, z_s, p_s


@torch.no_grad()
def build_rollout_frames(
    wm: WorldModel,
    critic: PopArtTQCCritic,
    graphs: StrategyGraph,
    episodes: list[EpisodeRecord],
    *,
    max_len: int = 64,
    tau_r: float = 0.2,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Perceiver input frames `[B, T, d_z + d_a + 2 + M]` using scalar advantage `A_t = Q - V`."""
    B = len(episodes)
    T = max(1, min(max_len, max(ep.ep_len for ep in episodes)))
    frames = torch.zeros(B, T, wm.d_z + wm.d_act + 2 + graphs.m_max, device=device)
    mask = torch.zeros(B, T, device=device)
    s_rew = wm.rew_popart.scale.clamp(min=1e-2)
    s_ret = critic.ret_popart.scale.clamp(min=1e-2)

    for i, ep in enumerate(episodes):
        L = min(T, ep.ep_len)
        obs = ep.obs[:L].to(device).unsqueeze(0)
        act = ep.act[:L].to(device).unsqueeze(0)
        fir = ep.is_first[:L].to(device).unsqueeze(0)
        rew = ep.rew[:L].to(device)
        z, _, _, _ = wm.encode_sequence(obs, act, fir)
        _, p_seq = graphs.slice_single(i).route_sequence(z, is_first=fir, tau_r=tau_r)
        q_m = critic.q_mean(z[0], act[0])
        _, v_m = critic.v_value(z[0])
        adv_norm = ((q_m - v_m) / s_ret).clamp(-5.0, 5.0).unsqueeze(-1)
        r_norm = (rew / s_rew).clamp(-5.0, 5.0).unsqueeze(-1)
        frames[i, :L] = torch.cat([z[0], act[0], r_norm, adv_norm, p_seq[0]], dim=-1)
        mask[i, :L] = 1.0
    return frames, mask


def pack_winner_episodes(
    wm: WorldModel,
    episodes: list[EpisodeRecord],
    *,
    max_len: int = 64,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(episodes)
    T = max(1, min(max_len, max(ep.ep_len for ep in episodes)))
    z_out = torch.zeros(B, T, wm.d_z, device=device)
    a_out = torch.zeros(B, T, wm.d_act, device=device)
    f_out = torch.zeros(B, T, device=device)
    v_out = torch.zeros(B, T, device=device)
    with torch.no_grad():
        for i, ep in enumerate(episodes):
            L = min(T, ep.ep_len)
            z, _, _, _ = wm.encode_sequence(
                ep.obs[:L].to(device).unsqueeze(0),
                ep.act[:L].to(device).unsqueeze(0),
                ep.is_first[:L].to(device).unsqueeze(0),
            )
            z_out[i, :L] = z[0]
            a_out[i, :L] = ep.act[:L].to(device)
            f_out[i, :L] = ep.is_first[:L].to(device)
            v_out[i, :L] = 1.0
    return z_out, a_out, f_out, v_out


@torch.no_grad()
def select_diverse_top_k(
    wm: WorldModel,
    buf: StratifiedEpisodeBuffer,
    cands: list[StrategyGraph],
    scores: list[float],
    *,
    k: int = 4,
    tau_r: float = 0.2,
    device: torch.device | str = "cpu",
) -> list[int]:
    """Greedy diversity-aware top-k selection by J_imag score + action L2 separation."""
    if len(cands) <= k:
        return list(range(len(cands)))
    seq = buf.sample_sequences(min(8, len(buf)), 8, device=device)
    z_p, _, _, _ = wm.encode_sequence(seq.obs, seq.act, seq.is_first)
    sigs = []
    for g in cands:
        a_s, _ = g.to(device).expand_batch(z_p.shape[0]).route_sequence(z_p, is_first=seq.is_first, tau_r=tau_r)
        sigs.append(a_s.reshape(-1))
    sig_mat = torch.stack(sigs, dim=0)  # [N, D]
    order = sorted(range(len(cands)), key=lambda i: scores[i], reverse=True)
    selected = [order[0]]
    remaining = order[1:]
    sc_std = max(float(np.std(scores)), 1e-3)
    while len(selected) < k and remaining:
        sel_sigs = sig_mat[selected]
        best_idx = remaining[0]
        best_val = -1e9
        for idx in remaining:
            min_dist = float((sig_mat[idx].unsqueeze(0) - sel_sigs).pow(2).mean(dim=-1).sqrt().min().item())
            val = (scores[idx] - scores[order[0]]) / sc_std + 0.5 * min_dist
            if val > best_val:
                best_val = val
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)
    return selected


def run_training(args: argparse.Namespace) -> dict:
    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = get_benchmark_config(args.env)
    device = torch.device(args.device)
    m_max = args.m_max if args.m_max > 0 else cfg.m_max
    d_h = args.d_h if args.d_h > 0 else cfg.d_h
    d_m = args.d_m if args.d_m > 0 else min(16, max(8, cfg.d_obs))

    def env_factory(wind_power_override: float | None = None):
        return make_stoch_env(
            cfg.env_name,
            enable_wind=cfg.enable_wind,
            wind_power=cfg.wind_power if wind_power_override is None else wind_power_override,
            turbulence_power=cfg.turbulence_power,
            enable_gust=args.enable_gust,
            max_episode_steps=args.max_episode_steps,
        )

    wm = WorldModel(cfg.d_obs, cfg.d_act, d_m=d_m, d_h=d_h, n_w=args.n_w, k_w=args.k_w).to(device)
    critic = PopArtTQCCritic(
        wm.d_z, cfg.d_act, d_hid=args.d_c, n_ens=args.n_ens, n_quant=args.n_quant, drop_top_k=2
    ).to(device)
    target_critic = critic.make_target_copy()

    is_arch_only = args.mode == "architect_only"
    is_arch_polish = args.mode == "architect_polish"
    use_arch = is_arch_only or is_arch_polish
    use_lin_fb = not getattr(args, "no_linear_feedback", False)
    wm_tail_frac = float(getattr(args, "wm_tail_frac", 0.25))
    obs_var_floor = float(getattr(args, "obs_var_floor", 0.1))
    architect: StrategyArchitect | None = None
    opt_arch: torch.optim.Optimizer | None = None
    if use_arch:
        architect = StrategyArchitect(
            wm.d_z, cfg.d_act, m_max, d_model=args.d_a, use_linear_feedback=use_lin_fb
        ).to(device)
        opt_arch = torch.optim.Adam(
            architect.parameters(),
            lr=args.arch_j_lr if is_arch_only else args.arch_lr,
        )

    opt_wm = torch.optim.Adam(wm.parameters(), lr=args.wm_lr)
    opt_critic = torch.optim.Adam([p for p in critic.parameters() if p.requires_grad], lr=args.critic_lr)
    buf = StratifiedEpisodeBuffer(max_episodes=args.buffer_episodes, seed=args.seed)

    live_actor: LiveGraphActor | None = None
    if not is_arch_only:
        live_init = StrategyGraph.random_init(
            1, m_max, wm.d_z, cfg.d_act, n_active=max(2, min(8, m_max)), use_linear_feedback=use_lin_fb, device=device
        )
        live_actor = LiveGraphActor(live_init, lr=args.live_lr, use_linear_feedback=use_lin_fb)

    elites: list[EliteEntry] = []
    contenders: list[EliteEntry] = []
    awr_queue: list[AWRPair] = []
    winner_counts: dict[str, int] = {
        "incumbent": 0, "adam": 0, "arch_raw": 0, "arch_polish": 0, "arch_elite": 0, "arch_rand": 0
    }
    next_policy_id = 1
    total_env_steps = 0
    history: list[dict] = []
    start_iter = 1

    env_train = env_factory()
    _seed_env_rng_once(env_train, args.seed * 10007 + 17)

    def _entry_to_dict(e: EliteEntry) -> dict:
        return {
            "policy_id": e.policy_id,
            "graph": e.graph.state_dict(),
            "mean_return": e.mean_return,
            "source": e.source,
            "iteration": e.iteration,
            "returns": list(e.returns),
            "episodes": e.episodes,
        }

    def _entry_from_dict(e: dict) -> EliteEntry:
        rets = [float(x) for x in e.get("returns", [])]
        if not rets:
            rets = [float(e["mean_return"])]
        return EliteEntry(
            policy_id=int(e["policy_id"]),
            graph=StrategyGraph.from_state_dict(e["graph"], device="cpu"),
            mean_return=float(np.mean(rets)),
            source=str(e["source"]),
            iteration=int(e["iteration"]),
            returns=rets,
            episodes=list(e["episodes"]),
        )

    try:
        if getattr(args, "resume_ckpt", ""):
            ckpt = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
            wm.load_state_dict(ckpt["wm"])
            critic.load_state_dict(ckpt["critic"])
            target_critic.load_state_dict(ckpt["target_critic"])
            if architect is not None and ckpt.get("architect") is not None:
                architect.load_state_dict(ckpt["architect"])
            if live_actor is not None and ckpt.get("live_actor") is not None:
                live_actor.load_state_dict(ckpt["live_actor"])
            opt_wm.load_state_dict(ckpt["opt_wm"])
            opt_critic.load_state_dict(ckpt["opt_critic"])
            if opt_arch is not None and ckpt.get("opt_arch") is not None:
                opt_arch.load_state_dict(ckpt["opt_arch"])

            bs = ckpt["buf"]
            buf.recent = list(bs["recent"])
            buf.archive = list(bs["archive"])
            buf.total_added = int(bs["total_added"])
            buf._rng.setstate(bs["rng_state"])

            elites = [_entry_from_dict(e) for e in ckpt["elites"]]
            contenders = [_entry_from_dict(c) for c in ckpt.get("contenders", [])]
            awr_queue = [
                AWRPair(
                    parent_graph=StrategyGraph.from_state_dict(p["parent_graph"], device="cpu"),
                    parent_ep=p["parent_ep"],
                    winner_ep=p["winner_ep"],
                    advantage=float(p["advantage"]),
                )
                for p in ckpt["awr_queue"]
            ]
            winner_counts = dict(ckpt["winner_counts"])
            next_policy_id = int(ckpt["next_policy_id"])
            total_env_steps = int(ckpt["total_env_steps"])
            history = list(ckpt["history"])
            start_iter = int(ckpt["iter"]) + 1

            random.setstate(ckpt["py_rng_state"])
            np.random.set_state(ckpt["np_rng_state"])
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
            _set_env_rng_state(env_train, ckpt.get("env_rng_state"))
            print(
                f"[v2 resume] ckpt={args.resume_ckpt} from_iter={start_iter - 1} steps={total_env_steps} "
                f"elites={len(elites)} contenders={len(contenders)}",
                flush=True,
            )
        else:
            # Step 0: Cold-Start Random Buffer + Freeze Obs Stats + PopArt Init + Warmup (seed-free resets)
            for _ in range(args.cold_start_episodes):
                ep = rollout_random_episode(env_train, seed=None, iteration=0, mode="mixed")
                buf.add_episode(ep)
                total_env_steps += ep.ep_len

            all_obs = torch.cat([ep.obs for ep in buf.all_episodes()], dim=0)
            wm.init_obs_stats(all_obs, var_floor=obs_var_floor)
            init_rews, init_rtgs = buf.collect_targets_for_popart(gamma=cfg.gamma)
            s_rew_0 = wm.rew_popart.init_from_targets(init_rews)
            s_ret_0 = critic.ret_popart.init_from_targets(init_rtgs, sync_peers=[target_critic.ret_popart])

            wm.train()
            for _ in range(args.wm_warmup_steps):
                b_w = buf.sample_sequences(
                    args.wm_batch_size, args.wm_seq_len, device=device, tail_frac=wm_tail_frac, gamma=cfg.gamma
                )
                opt_wm.zero_grad()
                lw, _ = compute_world_model_loss(wm, b_w)
                lw.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
                opt_wm.step()

            g_fb = StrategyGraph.random_init(
                1, m_max, wm.d_z, cfg.d_act, n_active=4, use_linear_feedback=use_lin_fb, device=device
            )
            wm.eval()
            critic.train()
            for _ in range(args.critic_warmup_steps):
                zt, at, rt, ct, zn, an = sample_critic_batch(
                    buf, wm, g_fb, batch_size=args.critic_batch_size, device=device
                )
                lc, y_real, _ = compute_critic_loss(critic, target_critic, zt, at, rt, ct, zn, an, gamma=cfg.gamma)
                opt_critic.zero_grad()
                lc.backward()
                torch.nn.utils.clip_grad_norm_([p for p in critic.parameters() if p.requires_grad], 10.0)
                opt_critic.step()
                soft_update_target(critic, target_critic, tau=0.98)
                critic.ret_popart.update(y_real, critic.all_popart_layers(target_critic), sync_peers=[target_critic.ret_popart])
            target_critic.load_state_dict(critic.state_dict())

            print(
                f"[v2 init] env={cfg.env_name} mode={args.mode} lin_fb={int(use_lin_fb)} tail={wm_tail_frac:.2f} "
                f"d_e={wm.d_e} d_m={wm.d_m} d_z={wm.d_z} M={m_max} s_rew={s_rew_0:.2f} s_ret={s_ret_0:.2f} "
                f"cold_eps={len(buf)} steps={total_env_steps}",
                flush=True,
            )

        def _build_summary() -> dict:
            return {
                "config": vars(args),
                "total_elapsed_s": round(time.time() - t_start, 2),
                "total_env_steps": total_env_steps,
                "best_elite_return": round(elites[0].mean_return, 2) if elites else None,
                "winner_counts": dict(winner_counts),
                "final_row": history[-1] if history else None,
                "history": history,
            }

        def _save_ckpt(cur_iter: int, path: str) -> None:
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            payload = {
                "version": "v2",
                "iter": int(cur_iter),
                "args": vars(args),
                "wm": wm.state_dict(),
                "critic": critic.state_dict(),
                "target_critic": target_critic.state_dict(),
                "architect": architect.state_dict() if architect is not None else None,
                "live_actor": live_actor.state_dict() if live_actor is not None else None,
                "opt_wm": opt_wm.state_dict(),
                "opt_critic": opt_critic.state_dict(),
                "opt_arch": opt_arch.state_dict() if opt_arch is not None else None,
                "buf": {
                    "recent": buf.recent,
                    "archive": buf.archive,
                    "total_added": buf.total_added,
                    "rng_state": buf._rng.getstate(),
                },
                "elites": [_entry_to_dict(e) for e in elites],
                "contenders": [_entry_to_dict(c) for c in contenders],
                "awr_queue": [
                    {
                        "parent_graph": p.parent_graph.state_dict(),
                        "parent_ep": p.parent_ep,
                        "winner_ep": p.winner_ep,
                        "advantage": p.advantage,
                    }
                    for p in awr_queue
                ],
                "winner_counts": dict(winner_counts),
                "next_policy_id": next_policy_id,
                "total_env_steps": total_env_steps,
                "history": list(history),
                "py_rng_state": random.getstate(),
                "np_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "env_rng_state": _get_env_rng_state(env_train),
            }
            tmp = path + ".tmp"
            torch.save(payload, tmp)
            os.replace(tmp, path)

        def _save_summary(path: str) -> None:
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(_build_summary(), f, indent=2)
            os.replace(tmp, path)

        for it in range(start_iter, args.iterations + 1):
            it_t0 = time.time()

            # 1. Update WorldModel (75% uniform + 25% episode-end anchored windows)
            wm.train()
            wm_m: dict[str, float] = {}
            for _ in range(args.wm_steps):
                b_w = buf.sample_sequences(
                    args.wm_batch_size, args.wm_seq_len, device=device, tail_frac=wm_tail_frac, gamma=cfg.gamma
                )
                opt_wm.zero_grad()
                lw, wm_m = compute_world_model_loss(wm, b_w)
                lw.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
                opt_wm.step()

            # 2. Update PopArt-TQC Q_psi(z, a) + Scalar V_zeta(z) backed up by live actor / elites[0]
            wm.eval()
            critic.train()
            g_target = (
                live_actor.graph()
                if (live_actor is not None and not is_arch_only)
                else (
                    elites[0].graph
                    if elites
                    else StrategyGraph.random_init(1, m_max, wm.d_z, cfg.d_act, n_active=4, use_linear_feedback=use_lin_fb)
                )
            )
            cr_m: dict[str, float] = {}
            for _ in range(args.critic_steps):
                zt, at, rt, ct, zn, an = sample_critic_batch(
                    buf, wm, g_target, batch_size=args.critic_batch_size, device=device
                )
                lc, y_real, cr_m = compute_critic_loss(
                    critic, target_critic, zt, at, rt, ct, zn, an, gamma=cfg.gamma
                )
                opt_critic.zero_grad()
                lc.backward()
                torch.nn.utils.clip_grad_norm_([p for p in critic.parameters() if p.requires_grad], 10.0)
                opt_critic.step()
                soft_update_target(critic, target_critic, tau=args.critic_tau)
                critic.ret_popart.update(
                    y_real, critic.all_popart_layers(target_critic), sync_peers=[target_critic.ret_popart]
                )

            def _pad_and_stack_traces(
                flist: list[torch.Tensor], mlist: list[torch.Tensor]
            ) -> tuple[torch.Tensor, torch.Tensor]:
                t_max = max(f.shape[1] for f in flist)
                d_f = flist[0].shape[-1]
                f_out = torch.zeros(len(flist), t_max, d_f, device=device, dtype=flist[0].dtype)
                m_out = torch.zeros(len(flist), t_max, device=device, dtype=mlist[0].dtype)
                for idx_t, (ft, mt) in enumerate(zip(flist, mlist)):
                    L_t = ft.shape[1]
                    f_out[idx_t, :L_t] = ft[0]
                    m_out[idx_t, :L_t] = mt[0]
                return f_out, m_out

            def _sample_starts(g_batch: StrategyGraph):
                return sample_imagination_starts(buf, wm, critic, g_batch, m_start=args.m_start, device=device)

            def _sample_explore_noise() -> float:
                if args.explore_noise > 0.0:
                    return float(args.explore_noise)
                return float(10.0 ** random.uniform(args.explore_log_min, args.explore_log_max))

            # 3. Update A_phi (either J_imag hyper-actor in architect_only, or pure AWR in architect_polish)
            awr_loss_val = 0.0
            arch_j_m: dict[str, float] = {}
            gen_m: dict[str, float] = {}

            if is_arch_only and architect is not None and opt_arch is not None:
                architect.train()
                critic.eval()
                wm.eval()
                for _ in range(args.arch_j_steps):
                    b_p = args.arch_b_parent
                    p_graphs: list[StrategyGraph] = []
                    p_is_elite: list[bool] = []
                    p_eps: list[EpisodeRecord | None] = []
                    for bi in range(b_p):
                        if bi > 0 and contenders and random.random() < 0.35:
                            el = contenders[0]
                            p_graphs.append(el.graph.to(device))
                            p_is_elite.append(True)
                            p_eps.append(random.choice(el.episodes) if el.episodes else None)
                        elif bool(elites) and (bi == 0 or random.random() < 0.72):
                            el = random.choice(elites)
                            p_graphs.append(el.graph.to(device))
                            p_is_elite.append(True)
                            p_eps.append(random.choice(el.episodes) if el.episodes else None)
                        else:
                            na = random.randint(2, m_max)
                            p_graphs.append(
                                StrategyGraph.random_init(
                                    1, m_max, wm.d_z, cfg.d_act, n_active=na, use_linear_feedback=use_lin_fb, device=device
                                )
                            )
                            p_is_elite.append(False)
                            p_eps.append(None)

                    g_par_b = StrategyGraph.cat(p_graphs)
                    peer_b = (
                        StrategyGraph.cat([random.choice(elites).graph for _ in range(b_p)]).to(device)
                        if len(elites) >= 2
                        else None
                    )
                    # Fresh resampled M_start start states on every A_phi gradient step
                    e_s_a, h_s_a, z_s_a, p_s_a = _sample_starts(g_par_b)
                    flist, mlist = [], []
                    for bi in range(b_p):
                        if p_is_elite[bi] and p_eps[bi] is not None:
                            fb, mb = build_rollout_frames(
                                wm, critic, g_par_b.slice_single(bi), [p_eps[bi]], device=device
                            )
                        else:
                            fb, mb = build_imagined_trace(
                                wm, critic, g_par_b.slice_single(bi),
                                e_s_a[bi : bi + 1], h_s_a[bi : bi + 1], z_s_a[bi : bi + 1], p_s_a[bi : bi + 1],
                                h_trace=args.imag_horizon,
                            )
                        flist.append(fb)
                        mlist.append(mb)
                    fr_b, fm_b = _pad_and_stack_traces(flist, mlist)

                    opt_arch.zero_grad()
                    l_arch, arch_j_m = compute_architect_j_imag_loss(
                        architect, wm, critic, g_par_b, fr_b, fm_b, e_s_a, h_s_a, z_s_a, p_s_a,
                        peer_G=peer_b, n_drafts=args.arch_n_draft, n_rounds=args.arch_rounds,
                        horizon=args.imag_horizon, h_trace=args.imag_horizon,
                        s_particles=args.s_particles, gamma=cfg.gamma,
                        alpha_cvar=args.alpha_cvar, beta_unc=args.beta_unc,
                        lambda_pars=args.lambda_pars, alpha_ent=args.alpha_ent,
                        lambda_div=args.lambda_div, lambda_ov=args.lambda_ov,
                    )
                    if args.arch_awr_weight > 0.0 and awr_queue:
                        s_ret_now = max(float(critic.ret_popart.scale.item()), 1e-2)
                        k_b = min(4, len(awr_queue))
                        pairs = random.sample(awr_queue, k_b)
                        gp_w = StrategyGraph.cat([p.parent_graph for p in pairs]).to(device)
                        fr_w, fm_w = build_rollout_frames(wm, critic, gp_w, [p.parent_ep for p in pairs], device=device)
                        wz, wa, wf, wv = pack_winner_episodes(wm, [p.winner_ep for p in pairs], device=device)
                        advs = torch.tensor([p.advantage / s_ret_now for p in pairs], device=device, dtype=torch.float32)
                        weights = torch.exp((advs / 0.5).clamp(-2.0, 3.0))
                        l_awr, m_awr = compute_awr_loss(
                            architect, gp_w, fr_w, fm_w, wz, wa, wf, wv, weights, lambda_pars=args.lambda_pars
                        )
                        l_arch = l_arch + args.arch_awr_weight * l_awr
                        awr_loss_val = m_awr["l_awr"]

                    l_arch.backward()
                    torch.nn.utils.clip_grad_norm_(architect.parameters(), 1.0)
                    opt_arch.step()

            elif is_arch_polish and architect is not None and opt_arch is not None and awr_queue:
                architect.train()
                critic.eval()
                s_ret_now = max(float(critic.ret_popart.scale.item()), 1e-2)
                for _ in range(args.arch_steps):
                    k_b = min(4, len(awr_queue))
                    pairs = random.sample(awr_queue, k_b)
                    g_par = StrategyGraph.cat([p.parent_graph for p in pairs]).to(device)
                    peer = (
                        StrategyGraph.cat([random.choice(elites).graph for _ in range(k_b)]).to(device)
                        if len(elites) >= 2
                        else None
                    )
                    frames, fmask = build_rollout_frames(
                        wm, critic, g_par, [p.parent_ep for p in pairs], device=device
                    )
                    wz, wa, wf, wv = pack_winner_episodes(wm, [p.winner_ep for p in pairs], device=device)
                    advs = torch.tensor([p.advantage / s_ret_now for p in pairs], device=device, dtype=torch.float32)
                    weights = torch.exp((advs / 0.5).clamp(-2.0, 3.0))
                    opt_arch.zero_grad()
                    l_awr, m_awr = compute_awr_loss(
                        architect, g_par, frames, fmask, wz, wa, wf, wv, weights,
                        peer_G=peer, lambda_pars=args.lambda_pars,
                    )
                    l_awr.backward()
                    torch.nn.utils.clip_grad_norm_(architect.parameters(), 10.0)
                    opt_arch.step()
                    awr_loss_val = m_awr["l_awr"]

            # 4. Candidate Generation
            critic.eval()
            n_pool = args.pool_size
            cand_graphs: list[StrategyGraph] = []
            cand_scores: list[float] = []
            cand_sources: list[str] = []
            cand_parents: list[EliteEntry | None] = []
            live_cand_idx: int | None = None

            if is_arch_only and architect is not None:
                # Zero post-generation Adam! Pure forward-only 1..R round stochastic drafts
                n_gen_p = max(1, n_pool // max(1, args.arch_n_draft))
                gen_p_graphs: list[StrategyGraph] = []
                gen_p_sources: list[str] = []
                gen_p_elites: list[EliteEntry | None] = []
                gen_p_eps: list[EpisodeRecord | None] = []
                for pi in range(n_gen_p):
                    if pi == 0 and elites:
                        el = elites[0]
                        gen_p_graphs.append(el.graph.to(device))
                        gen_p_sources.append("arch_elite")
                        gen_p_elites.append(el)
                        gen_p_eps.append(random.choice(el.episodes) if el.episodes else None)
                    elif pi == 1 and contenders and (n_gen_p >= 3 or (it % 2 == 0)):
                        ct = contenders[0]
                        gen_p_graphs.append(ct.graph.to(device))
                        gen_p_sources.append("arch_elite")
                        gen_p_elites.append(ct)
                        gen_p_eps.append(random.choice(ct.episodes) if ct.episodes else None)
                    elif elites and pi < max(1, n_gen_p - 1):
                        el = elites[pi % len(elites)]
                        gen_p_graphs.append(el.graph.to(device))
                        gen_p_sources.append("arch_elite")
                        gen_p_elites.append(el)
                        gen_p_eps.append(random.choice(el.episodes) if el.episodes else None)
                    else:
                        na = random.randint(2, m_max)
                        gen_p_graphs.append(
                            StrategyGraph.random_init(
                                1, m_max, wm.d_z, cfg.d_act, n_active=na, use_linear_feedback=use_lin_fb, device=device
                            )
                        )
                        gen_p_sources.append("arch_rand")
                        gen_p_elites.append(None)
                        gen_p_eps.append(None)

                g_gen_b = StrategyGraph.cat(gen_p_graphs)
                peer_gen = (
                    StrategyGraph.cat([random.choice(elites).graph for _ in range(n_gen_p)]).to(device)
                    if len(elites) >= 2
                    else None
                )
                e_g, h_g, z_g, p_g = _sample_starts(g_gen_b)
                flist_g, mlist_g = [], []
                for pi in range(n_gen_p):
                    if gen_p_eps[pi] is not None:
                        fb, mb = build_rollout_frames(
                            wm, critic, g_gen_b.slice_single(pi), [gen_p_eps[pi]], device=device
                        )
                    else:
                        fb, mb = build_imagined_trace(
                            wm, critic, g_gen_b.slice_single(pi),
                            e_g[pi : pi + 1], h_g[pi : pi + 1], z_g[pi : pi + 1], p_g[pi : pi + 1],
                            h_trace=args.imag_horizon,
                        )
                    flist_g.append(fb)
                    mlist_g.append(mb)
                fr_gen, fm_gen = _pad_and_stack_traces(flist_g, mlist_g)

                gen_out, gen_scores, gen_m = generate_architect_candidates(
                    architect, wm, critic, g_gen_b, fr_gen, fm_gen, e_g, h_g, z_g, p_g,
                    peer_G=peer_gen, n_drafts=args.arch_n_draft, n_rounds=args.arch_rounds,
                    horizon=args.imag_horizon, h_trace=args.imag_horizon,
                    s_particles=args.s_particles, gamma=cfg.gamma,
                    alpha_cvar=args.alpha_cvar, beta_unc=args.beta_unc, lambda_pars=args.lambda_pars,
                )
                for pi in range(n_gen_p):
                    for di in range(args.arch_n_draft):
                        flat_i = pi * args.arch_n_draft + di
                        cand_graphs.append(gen_out.slice_single(flat_i).to("cpu"))
                        cand_scores.append(float(gen_scores[flat_i].item()))
                        cand_sources.append(gen_p_sources[pi])
                        cand_parents.append(gen_p_elites[pi])
            else:
                n_adam = n_pool if not is_arch_polish else (n_pool // 2)
                n_arch = n_pool - n_adam
                n_act_grid = np.linspace(2, m_max, num=max(2, n_pool)).round().astype(int).tolist()

                # Slot 0: persistent LiveGraphActor updated smoothly on fresh minibatches
                if live_actor is not None and n_adam > 0:
                    live_sc = live_actor.update(
                        wm, critic, _sample_starts,
                        n_steps=args.n_opt, gamma=cfg.gamma, horizon=args.imag_horizon,
                        s_particles=args.s_particles, alpha_cvar=args.alpha_cvar, lambda_pars=args.lambda_pars,
                    )
                    live_cand_idx = 0
                    cand_graphs.append(live_actor.graph().to("cpu"))
                    cand_scores.append(live_sc)
                    cand_sources.append("adam")
                    cand_parents.append(elites[0] if elites else None)

                n_batch_adam = max(0, n_adam - (1 if live_cand_idx is not None else 0))
                if n_batch_adam > 0:
                    adam_seeds: list[StrategyGraph] = []
                    adam_parents: list[EliteEntry | None] = []
                    for idx_a in range(n_batch_adam):
                        if elites and idx_a < min(len(elites), max(1, (n_batch_adam + 1) // 2)):
                            el = elites[idx_a % len(elites)]
                            adam_seeds.append(el.graph.to(device))
                            adam_parents.append(el)
                        else:
                            na = int(n_act_grid[idx_a % len(n_act_grid)])
                            adam_seeds.append(
                                StrategyGraph.random_init(
                                    1, m_max, wm.d_z, cfg.d_act, n_active=na, use_linear_feedback=use_lin_fb, device=device
                                )
                            )
                            adam_parents.append(None)

                    adam_seed_batch = StrategyGraph.cat(adam_seeds)
                    e_s, h_s, z_s, p_s = _sample_starts(adam_seed_batch)
                    adam_out, adam_scores = optimize_graphs_adam(
                        wm, critic, adam_seed_batch, e_s, h_s, z_s, p_s,
                        n_steps=args.n_opt, lr=args.adam_opt_lr, gamma=cfg.gamma,
                        horizon=args.imag_horizon, s_particles=args.s_particles,
                        alpha_cvar=args.alpha_cvar, lambda_pars=args.lambda_pars,
                        use_linear_feedback=use_lin_fb, start_sampler=_sample_starts,
                    )

                    cand_graphs.extend([adam_out.slice_single(i).to("cpu") for i in range(n_batch_adam)])
                    cand_scores.extend([float(adam_scores[i].item()) for i in range(n_batch_adam)])
                    cand_sources.extend(["adam"] * n_batch_adam)
                    cand_parents.extend(adam_parents)

                if is_arch_polish and architect is not None and n_arch > 0:
                    architect.eval()
                    arch_seeds: list[StrategyGraph] = []
                    arch_eps: list[EpisodeRecord] = []
                    arch_pars: list[EliteEntry | None] = []
                    for idx_r in range(n_arch):
                        if elites and idx_r < min(len(elites), max(1, n_arch - 1)):
                            el = elites[idx_r % len(elites)]
                            arch_seeds.append(el.graph.to(device))
                            arch_eps.append(random.choice(el.episodes) if el.episodes else buf.sample_episodes(1)[0])
                            arch_pars.append(el)
                        else:
                            na = int(n_act_grid[(n_adam + idx_r) % len(n_act_grid)])
                            arch_seeds.append(
                                StrategyGraph.random_init(
                                    1, m_max, wm.d_z, cfg.d_act, n_active=na, use_linear_feedback=use_lin_fb, device=device
                                )
                            )
                            arch_eps.append(buf.sample_episodes(1)[0])
                            arch_pars.append(None)
                    arch_seed_b = StrategyGraph.cat(arch_seeds)
                    peer_b = (
                        StrategyGraph.cat([random.choice(elites).graph for _ in range(n_arch)]).to(device)
                        if len(elites) >= 2
                        else None
                    )
                    with torch.no_grad():
                        fr_g, fm_g = build_rollout_frames(wm, critic, arch_seed_b, arch_eps, device=device)
                        arch_drafts = architect(arch_seed_b, fr_g, fm_g, peer_G=peer_b, deterministic=True)

                    n_raw = n_arch // 2
                    n_pol = n_arch - n_raw
                    e_a, h_a, z_a, p_a = _sample_starts(arch_drafts)
                    if n_raw > 0:
                        raw_sub = StrategyGraph.cat([arch_drafts.slice_single(i) for i in range(n_raw)])
                        raw_out, raw_sc = optimize_graphs_adam(
                            wm, critic, raw_sub, e_a[:n_raw], h_a[:n_raw], z_a[:n_raw], p_a[:n_raw],
                            n_steps=0, gamma=cfg.gamma, horizon=args.imag_horizon,
                            s_particles=args.s_particles, alpha_cvar=args.alpha_cvar, lambda_pars=args.lambda_pars,
                            use_linear_feedback=use_lin_fb,
                        )
                        for i in range(n_raw):
                            cand_graphs.append(raw_out.slice_single(i).to("cpu"))
                            cand_scores.append(float(raw_sc[i].item()))
                            cand_sources.append("arch_raw")
                            cand_parents.append(arch_pars[i])
                    if n_pol > 0:
                        pol_sub = StrategyGraph.cat([arch_drafts.slice_single(n_raw + i) for i in range(n_pol)])
                        pol_out, pol_sc = optimize_graphs_adam(
                            wm, critic, pol_sub, e_a[n_raw:], h_a[n_raw:], z_a[n_raw:], p_a[n_raw:],
                            n_steps=args.n_opt, lr=args.adam_opt_lr, gamma=cfg.gamma,
                            horizon=args.imag_horizon, s_particles=args.s_particles,
                            alpha_cvar=args.alpha_cvar, lambda_pars=args.lambda_pars,
                            use_linear_feedback=use_lin_fb, start_sampler=_sample_starts,
                        )
                        for i in range(n_pol):
                            cand_graphs.append(pol_out.slice_single(i).to("cpu"))
                            cand_scores.append(float(pol_sc[i].item()))
                            cand_sources.append("arch_polish")
                            cand_parents.append(arch_pars[n_raw + i])

            # 5. Seed-Free UCB/LCB Racing (8 unseeded eps/iter: 1 refresh + 3 screen + 2 confirm + 2 explore)
            # Every training rollout uses plain env.reset() with no seed argument.
            eval_w = args.eval_window
            n_min = args.n_min_crown
            r_n0 = args.race_n0
            r_z = args.race_z

            # 5a. Unconditional Incumbent Refresh (1 unseeded ep)
            inc_eff = None
            if elites:
                inc0 = elites[0]
                ep_inc, inc_eff = rollout_graph(
                    env_train, wm, inc0.graph, seed=None, policy_id=inc0.policy_id, iteration=it, device=device
                )
                buf.add_episode(ep_inc)
                total_env_steps += ep_inc.ep_len
                inc0.record_episode(ep_inc, window=eval_w)

            # 5b. Screen New Drafts (3 unseeded eps; 4 on iter 1 when elites is empty)
            k_screen = args.screen_eps if elites else (args.screen_eps + 1)
            k_screen = min(k_screen, len(cand_graphs))
            sel_idx = select_diverse_top_k(wm, buf, cand_graphs, cand_scores, k=k_screen, device=device)
            if live_cand_idx is not None and live_cand_idx not in sel_idx and k_screen > 0:
                sel_idx = [live_cand_idx] + sel_idx[: k_screen - 1]
            screen_results: list[tuple[int, EpisodeRecord, float, int]] = []
            live_screen_ret: float | None = None
            live_screen_pid: int | None = None
            for ci in sel_idx:
                pid = next_policy_id
                next_policy_id += 1
                ep, eff = rollout_graph(
                    env_train, wm, cand_graphs[ci], seed=None, policy_id=pid, iteration=it, device=device
                )
                buf.add_episode(ep)
                total_env_steps += ep.ep_len
                screen_results.append((ci, ep, eff, pid))
                if ci == live_cand_idx:
                    live_screen_ret = float(ep.ep_return)
                    live_screen_pid = pid
                contenders.append(
                    EliteEntry(
                        policy_id=pid,
                        graph=cand_graphs[ci].clone(),
                        mean_return=float(ep.ep_return),
                        source=cand_sources[ci],
                        iteration=it,
                        returns=[float(ep.ep_return)],
                        episodes=[ep],
                    )
                )

            best_ci, best_ep, best_eff, best_pid = max(screen_results, key=lambda x: x[1].ep_return)
            iter_winner_src = "incumbent"
            iter_best_ret = best_ep.ep_return

            # Cold-start provisional crown on iter 1 so adaptive confirmation can race against elites[0]
            sigma_buf = buffer_return_std(buf)
            if not elites:
                elites, contenders, init_prom, _ = ucb_lcb_update_elites_and_prune(
                    elites, contenders, sigma_buf,
                    n_min=n_min, max_elites=args.max_elites, max_contenders=args.max_contenders,
                    eval_window=eval_w, n0=r_n0, z=r_z,
                )
                if init_prom is not None:
                    iter_winner_src = init_prom.source
                    if live_actor is not None and init_prom.policy_id != live_screen_pid:
                        live_actor.sync_from(init_prom.graph)

            # 5c. Adaptive UCB Confirmation (2 unseeded eps on highest-mean plausible challenger)
            confirm_eps_used = 0
            challenger = ucb_lcb_select_challenger(
                elites[0], contenders, sigma_buf, eval_window=eval_w, n0=r_n0, z=r_z
            )
            if challenger is not None and args.confirm_eps > 0:
                for _ in range(args.confirm_eps):
                    ep_c, _ = rollout_graph(
                        env_train, wm, challenger.graph, seed=None,
                        policy_id=challenger.policy_id, iteration=it, device=device,
                    )
                    buf.add_episode(ep_c)
                    total_env_steps += ep_c.ep_len
                    challenger.record_episode(ep_c, window=eval_w)
                    confirm_eps_used += 1
            else:
                for k_e in range(args.confirm_eps):
                    g_e = (
                        live_actor.graph()
                        if (live_actor is not None and k_e == 0)
                        else elites[k_e % len(elites)].graph
                    )
                    ep_x, _ = rollout_graph(
                        env_train, wm, g_e, seed=None,
                        iteration=it, action_noise_std=_sample_explore_noise(), device=device,
                    )
                    buf.add_episode(ep_x)
                    total_env_steps += ep_x.ep_len

            # 5d. LCB Promotion (n >= n_min once any policy is mature) & Dominated Contender Pruning
            sigma_buf = buffer_return_std(buf)
            elites, contenders, promoted, displaced = ucb_lcb_update_elites_and_prune(
                elites, contenders, sigma_buf,
                n_min=n_min, max_elites=args.max_elites, max_contenders=args.max_contenders,
                eval_window=eval_w, n0=r_n0, z=r_z,
            )
            if promoted is not None:
                iter_winner_src = promoted.source
                iter_best_ret = promoted.mean_return
                if displaced is not None and displaced.episodes and promoted.episodes:
                    adv = float(promoted.mean_return - displaced.mean_return)
                    if adv > 0.0:
                        awr_queue.append(
                            AWRPair(
                                parent_graph=displaced.graph.clone(),
                                parent_ep=displaced.episodes[-1],
                                winner_ep=promoted.episodes[-1],
                                advantage=adv,
                            )
                        )
                        if len(awr_queue) > 64:
                            awr_queue.pop(0)

            # Keep LiveGraphActor anchored: resync to elites[0] if another candidate won or if live drifted far below LCB
            if live_actor is not None and elites:
                _, _, cur_inc_lcb, _ = policy_ucb_lcb(elites[0].returns, sigma_buf, n0=r_n0, z=r_z)
                other_promoted = (promoted is not None) and (promoted.policy_id != live_screen_pid)
                live_crashed = (live_screen_ret is not None) and (live_screen_ret < cur_inc_lcb - sigma_buf)
                if other_promoted or live_crashed:
                    live_actor.sync_from(elites[0].graph)

            winner_counts[iter_winner_src] = winner_counts.get(iter_winner_src, 0) + 1

            # 5e. Multi-Scale Local Exploration (2 unseeded eps around live/incumbent policy)
            for k_ex in range(args.explore_eps):
                if live_actor is not None and k_ex == 0:
                    g_ex = live_actor.graph()
                elif elites:
                    g_ex = elites[k_ex % len(elites)].graph
                else:
                    g_ex = StrategyGraph.random_init(
                        1, m_max, wm.d_z, cfg.d_act, n_active=random.randint(2, m_max), use_linear_feedback=use_lin_fb
                    )
                ep_ex, _ = rollout_graph(
                    env_train, wm, g_ex, seed=None,
                    iteration=it, action_noise_std=_sample_explore_noise(), device=device,
                )
                buf.add_episode(ep_ex)
                total_env_steps += ep_ex.ep_len

            # 6. Separate Fixed-Seed ID (wind=15) & OOD (wind=20) Evaluations (strictly external to training)
            id_eval = None
            ood_eval = None
            eval_eff = inc_eff if inc_eff is not None else best_eff
            if args.eval_every > 0 and (it % args.eval_every == 0 or it == args.iterations):
                env_id = env_factory()
                try:
                    id_res = [rollout_graph(env_id, wm, elites[0].graph, seed=88800 + k, device=device) for k in range(args.eval_seeds)]
                    id_eval = round(float(np.mean([r[0].ep_return for r in id_res])), 2)
                    eval_eff = float(np.mean([r[1] for r in id_res]))
                finally:
                    env_id.close()
                if cfg.env_name.startswith("LunarLander"):
                    env_ood = env_factory(wind_power_override=20.0)
                    try:
                        ood_res = [rollout_graph(env_ood, wm, elites[0].graph, seed=77700 + k, device=device) for k in range(args.eval_seeds)]
                        ood_eval = round(float(np.mean([r[0].ep_return for r in ood_res])), 2)
                    finally:
                        env_ood.close()

            inc_mu, _, inc_lcb, _ = policy_ucb_lcb(elites[0].returns, sigma_buf, n0=r_n0, z=r_z)
            inc_n = len(elites[0].returns)

            row = {
                "iter": it,
                "env_steps": total_env_steps,
                "elapsed_s": round(time.time() - it_t0, 2),
                "screen_best": round(best_ep.ep_return, 2),
                "iter_best": round(iter_best_ret, 2),
                "elite_return": round(inc_mu, 2),
                "inc_lcb": round(inc_lcb, 2),
                "inc_n": inc_n,
                "contender_pool_size": len(contenders),
                "confirm_eps_used": confirm_eps_used,
                "winner_source": iter_winner_src,
                "eval_id_w15": id_eval,
                "eval_ood_w20": ood_eval,
                "eff_nodes": round(eval_eff, 2),
                "l_dyn": round(wm_m.get("l_dyn", 0.0), 4),
                "raw_kl": round(wm_m.get("raw_kl", 0.0), 2),
                "e_mse_post": round(wm_m.get("e_mse_post", 0.0), 5),
                "e_mse_prior": round(wm_m.get("e_mse_prior", 0.0), 5),
                "m_rms": round(wm_m.get("m_rms", 0.0), 3),
                "l_q": round(cr_m.get("l_q", 0.0), 4),
                "l_v": round(cr_m.get("l_v", 0.0), 4),
                "l_awr": round(awr_loss_val, 4),
                "ret_scale": round(cr_m.get("ret_scale", 1.0), 2),
                "buf_eps": len(buf),
                "arch_j_imag": round(arch_j_m["arch_j_imag"], 4) if is_arch_only and "arch_j_imag" in arch_j_m else None,
                "r_improve": round(arch_j_m["r_improve"], 4) if is_arch_only and "r_improve" in arch_j_m else None,
                "draft_act_rms": round(arch_j_m["draft_act_rms"], 4) if is_arch_only and "draft_act_rms" in arch_j_m else None,
                "arch_log_std": round(arch_j_m["arch_log_std"], 3) if is_arch_only and "arch_log_std" in arch_j_m else None,
                "arch_ov": round(arch_j_m["arch_ov"], 5) if is_arch_only and "arch_ov" in arch_j_m else None,
                "best_round": round(gen_m["best_round"], 2) if is_arch_only and "best_round" in gen_m else None,
            }
            history.append(row)
            id_s = "    -  " if id_eval is None else f"{id_eval:7.1f}"
            ood_s = "    -  " if ood_eval is None else f"{ood_eval:7.1f}"
            arch_s = ""
            if is_arch_only and row["arch_j_imag"] is not None:
                arch_s = (
                    f" j={row['arch_j_imag']:+.3f} rimp={row['r_improve']:+.3f} "
                    f"rms={row['draft_act_rms']:.3f} lstd={row['arch_log_std']:+.2f} br={row['best_round']:.2f}"
                )
            print(
                f"it={it:3d} steps={total_env_steps:6d} scr={row['screen_best']:7.1f} elite={row['elite_return']:7.1f} "
                f"lcb={row['inc_lcb']:7.1f}(n={inc_n:2d}) cpool={len(contenders)} cf={confirm_eps_used} "
                f"id15={id_s} ood20={ood_s} src={iter_winner_src:11s} nodes={row['eff_nodes']:.1f} "
                f"dyn={row['l_dyn']:.3f} kl={row['raw_kl']:4.1f}{arch_s} dt={row['elapsed_s']:.1f}s",
                flush=True,
            )

            if args.ckpt_every > 0 and (it % args.ckpt_every == 0):
                if args.save_ckpt:
                    _save_ckpt(it, args.save_ckpt)
                if args.summary_out:
                    _save_summary(args.summary_out)

        summary = _build_summary()
        if args.summary_out:
            _save_summary(args.summary_out)
        if args.save_ckpt:
            final_it = history[-1]["iter"] if history else (start_iter - 1)
            _save_ckpt(final_it, args.save_ckpt)
    finally:
        env_train.close()
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strategy Critic v2 Minimal Core Trainer")
    p.add_argument("--env", type=str, default="LunarLanderContinuous-v3")
    p.add_argument("--mode", type=str, default="adam_only", choices=["adam_only", "architect_polish", "architect_only"])
    p.add_argument("--enable-gust", action="store_true")
    p.add_argument("--max-episode-steps", type=int, default=None)

    p.add_argument("--m-max", type=int, default=0)
    p.add_argument("--d-m", type=int, default=0)
    p.add_argument("--d-h", type=int, default=128)
    p.add_argument("--n-w", type=int, default=16)
    p.add_argument("--k-w", type=int, default=16)
    p.add_argument("--d-c", type=int, default=128)
    p.add_argument("--d-a", type=int, default=96)
    p.add_argument("--n-ens", type=int, default=5)
    p.add_argument("--n-quant", type=int, default=16)
    p.add_argument("--no-linear-feedback", action="store_true", help="Ablation: disable per-node linear feedback W")
    p.add_argument("--wm-tail-frac", type=float, default=0.25, help="Fraction of WM windows anchored to episode ends")
    p.add_argument("--obs-var-floor", type=float, default=0.1, help="Variance floor added to Step-0 obs_std")

    p.add_argument("--iterations", type=int, default=80)
    p.add_argument("--cold-start-episodes", type=int, default=16)
    p.add_argument("--wm-warmup-steps", type=int, default=60)
    p.add_argument("--critic-warmup-steps", type=int, default=40)
    p.add_argument("--wm-steps", type=int, default=15)
    p.add_argument("--wm-batch-size", type=int, default=16)
    p.add_argument("--wm-seq-len", type=int, default=48)
    p.add_argument("--critic-steps", type=int, default=60)
    p.add_argument("--critic-batch-size", type=int, default=64)
    p.add_argument("--critic-tau", type=float, default=0.98)
    p.add_argument("--arch-steps", type=int, default=8)
    p.add_argument("--arch-j-steps", type=int, default=12)
    p.add_argument("--arch-b-parent", type=int, default=2)
    p.add_argument("--arch-n-draft", type=int, default=3)
    p.add_argument("--arch-rounds", type=int, default=2)
    p.add_argument("--arch-j-lr", type=float, default=3e-4)
    p.add_argument("--alpha-ent", type=float, default=1e-3)
    p.add_argument("--lambda-div", type=float, default=0.02)
    p.add_argument("--lambda-ov", type=float, default=1e-3)
    p.add_argument("--beta-unc", type=float, default=0.0)
    p.add_argument("--arch-awr-weight", type=float, default=0.0)
    p.add_argument("--pool-size", type=int, default=6)
    p.add_argument("--n-opt", type=int, default=24)
    p.add_argument("--m-start", type=int, default=32)
    p.add_argument("--imag-horizon", type=int, default=4)
    p.add_argument("--s-particles", type=int, default=1)
    p.add_argument("--alpha-cvar", type=float, default=0.85)
    p.add_argument("--lambda-pars", type=float, default=0.005)

    p.add_argument("--screen-eps", type=int, default=3)
    p.add_argument("--confirm-eps", type=int, default=2)
    p.add_argument("--explore-eps", type=int, default=2)
    p.add_argument("--explore-noise", type=float, default=0.0, help="Fixed explore std (>0) or 0.0 for log-uniform")
    p.add_argument("--explore-log-min", type=float, default=-1.2)
    p.add_argument("--explore-log-max", type=float, default=-0.2)
    p.add_argument("--eval-window", type=int, default=16)
    p.add_argument("--n-min-crown", type=int, default=4)
    p.add_argument("--max-contenders", type=int, default=6)
    p.add_argument("--race-n0", type=float, default=2.0)
    p.add_argument("--race-z", type=float, default=1.0)
    p.add_argument("--max-elites", type=int, default=6)
    p.add_argument("--buffer-episodes", type=int, default=800)

    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-seeds", type=int, default=4)

    p.add_argument("--wm-lr", type=float, default=1e-3)
    p.add_argument("--critic-lr", type=float, default=1e-3)
    p.add_argument("--arch-lr", type=float, default=3e-4)
    p.add_argument("--adam-opt-lr", type=float, default=1e-2)
    p.add_argument("--live-lr", type=float, default=5e-3)

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--summary-out", type=str, default="")
    p.add_argument("--save-ckpt", type=str, default="")
    p.add_argument("--ckpt-every", type=int, default=0)
    p.add_argument("--resume-ckpt", type=str, default="")
    return p


if __name__ == "__main__":
    run_training(build_parser().parse_args())
