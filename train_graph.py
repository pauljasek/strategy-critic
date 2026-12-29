#!/usr/bin/env python3
"""Strategy Critic v3 High-Capacity Trainer.

Implements docs/MASTER_PLAN.md:
  - High-capacity modular StrategyGraph (M=64, top_k=4, low-rank E, zero-init micro-expert r=8, registers d_s=16)
  - Decoder-free 32-d SimNorm EMA WorldModel with multi-step open-loop consistency (H_train=4) & Symlog Two-Hot rew
  - Behavioral Strategy Critic: 5-ensemble Symlog Two-Hot V_psi(z) + H=10-12 lambda-returns + Node/Edge Blame
  - Advantage-Weighted Real Strategy Consolidation (L_cons) + decoupled live deployment (6 noisy + 2 clean unseeded)
  - Seed-free Empirical-Bayes UCB/LCB archive (best_checkpoint, peer_G, A_phi parent selection)
  - Surgical blame-indexed sparse StrategyArchitect (K_ctx=16, K_edit=4, zero post-gen Adam in architect_only)
  - Standardized 16-seed ID/OOD evaluation indexed by real env-step milestones (25K, 50K, ..., 300K)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
import random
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
    build_imagined_trace_and_blame,
    compute_architect_j_imag_loss,
    compute_awr_loss,
    generate_architect_candidates,
)
from strategy_critic import (
    LiveGraphActor,
    ValueEnsembleCritic,
    compute_imagined_value_critic_loss,
    compute_lambda_returns,
    compute_value_critic_loss,
    optimize_graphs_adam,
    soft_update_target,
)
from strategy_graph import StrategyGraph
from world_motor import WorldModel, compute_world_model_loss, evaluate_wm_diagnostics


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


def compute_iqm(vals: list[float] | np.ndarray) -> float:
    a = np.sort(np.asarray(vals, dtype=np.float64))
    n = len(a)
    if n == 0:
        return 0.0
    lo = int(math.floor(0.25 * n))
    hi = int(math.ceil(0.75 * n))
    if hi <= lo:
        return float(a.mean())
    return float(a[lo:hi].mean())


def summarize_eval_returns(rets: list[float], *, success_threshold: float = 100.0) -> dict:
    a = np.asarray(rets, dtype=np.float64)
    n = len(a)
    se = float(a.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {
        "iqm": round(compute_iqm(a), 2),
        "mean": round(float(a.mean()), 2) if n else 0.0,
        "se": round(se, 2),
        "land_rate": round(float((a >= success_threshold).mean()), 3) if n else 0.0,
        "n_land": int((a >= success_threshold).sum()) if n else 0,
        "n_seeds": int(n),
    }


def buffer_return_std(buf: StratifiedEpisodeBuffer) -> float:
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
    """Empirical-Bayes shrunk `(mu, sigma_hat, lcb, ucb)` for a policy's sliding return window."""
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
    any_mature = any(len(e.returns) >= n_min for e in elites) or any(len(c.returns) >= n_min for c in contenders)

    def _elite_sort_key(e: EliteEntry) -> tuple[int, float]:
        _, _, lcb, _ = policy_ucb_lcb(e.returns, sigma_buf, n0=n0, z=z)
        mature_flag = 1 if (len(e.returns) >= n_min) else 0
        return (mature_flag if any_mature else 1, lcb)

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
) -> tuple[EpisodeRecord, float, float]:
    """Roll out a modular StrategyGraph in `env`; returns `(EpisodeRecord, eff_nodes, active_slots)`.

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
        obs_list, act_list, rew_list, cont_list,
        policy_id=policy_id, seed=rec_seed, iteration=iteration,
        is_exploratory=(action_noise_std > 0.0),
        terminated=terminated, truncated=truncated,
    )
    return ep, eff_nodes, active_slots


@torch.no_grad()
def sample_imagination_starts(
    buf: StratifiedEpisodeBuffer,
    wm: WorldModel,
    seed_graphs: StrategyGraph,
    *,
    m_start: int = 32,
    tail_frac: float = 0.15,
    tau_r: float = 0.2,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample M_start valid non-terminal start states `(e, h, z, p, s)` from buffer (shared across batch B)."""
    B = seed_graphs.batch_size
    seq = buf.sample_sequences(m_start, 6, device=device, tail_frac=tail_frac)
    z_seq, h_seq, e_seq, _ = wm.encode_sequence(seq.obs, seq.act, seq.is_first, use_ema=True)

    # Shift any lane where t=4 is a dead terminal frame (is_valid_act == 0) to t=3 (or t=5 if valid)
    t_idx = torch.full((m_start,), 4, device=device, dtype=torch.long)
    dead4 = seq.is_valid_act[:, 4] < 0.5
    if dead4.any():
        ok3 = seq.is_valid_act[:, 3] > 0.5
        ok5 = seq.is_valid_act[:, 5] > 0.5
        t_idx = torch.where(dead4 & ok3, torch.full_like(t_idx, 3), t_idx)
        t_idx = torch.where(dead4 & (~ok3) & ok5, torch.full_like(t_idx, 5), t_idx)

    m_ar = torch.arange(m_start, device=device)
    e_s = e_seq[m_ar, t_idx].unsqueeze(0).expand(B, -1, -1).contiguous()
    h_s = h_seq[m_ar, t_idx].unsqueeze(0).expand(B, -1, -1).contiguous()
    z_s = z_seq[m_ar, t_idx].unsqueeze(0).expand(B, -1, -1).contiguous()

    # Warm up (p, s) over all 6 steps and gather exact (p_{t_idx-1}, s_{t_idx-1}) per lane
    z_warm = z_seq[:, :5].unsqueeze(0).expand(B, -1, -1, -1).reshape(B * m_start, 5, wm.d_z)
    f_warm = seq.is_first[:, :5].unsqueeze(0).expand(B, -1, -1).reshape(B * m_start, 5)
    g_rep = seed_graphs.repeat_interleave(m_start)
    _, p_warm, s_warm = g_rep.route_sequence(z_warm, is_first=f_warm, tau_r=tau_r)
    p_warm = p_warm.view(B, m_start, 5, seed_graphs.m_max)
    s_warm = s_warm.view(B, m_start, 5, seed_graphs.d_s)
    prev_t = (t_idx - 1).clamp(min=0)
    p_prev = p_warm[:, m_ar, prev_t]  # [B, m_start, M]
    s_prev = s_warm[:, m_ar, prev_t]  # [B, m_start, d_s]
    keep_s = (1.0 - seq.is_first[m_ar, t_idx]).view(1, m_start, 1)
    p_s = (p_prev * keep_s).contiguous()
    s_s = (s_prev * keep_s).contiguous() if seed_graphs.d_s > 0 else s_prev.contiguous()
    return e_s, h_s, z_s, p_s, s_s


@torch.no_grad()
def build_rollout_frames_and_blame(
    wm: WorldModel,
    critic: ValueEnsembleCritic,
    target_critic: ValueEnsembleCritic,
    graphs: StrategyGraph,
    episodes: list[EpisodeRecord],
    *,
    max_len: int = 64,
    gamma: float = 0.99,
    lam: float = 0.95,
    tau_r: float = 0.2,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute Node/Edge Blame over FULL episodes and build tail-preserving Perceiver frames (16 start + 48 tail)."""
    B = len(episodes)
    M = graphs.m_max
    T = max(1, min(max_len, max(ep.ep_len for ep in episodes)))
    frames = torch.zeros(B, T, wm.d_z + wm.d_act + 2, device=device)
    mask = torch.zeros(B, T, device=device)
    occ = torch.zeros(B, M, device=device)
    node_blame = torch.zeros(B, M, device=device)
    edge_blame = torch.zeros(B, M, M, device=device)
    ret_s = critic.ret_scale.clamp(min=1.0)

    for i, ep in enumerate(episodes):
        L_full = ep.ep_len
        if L_full <= 0:
            continue
        obs = ep.obs[: L_full + 1].to(device).unsqueeze(0)
        act = ep.act[: L_full + 1].to(device).unsqueeze(0)
        fir = ep.is_first[: L_full + 1].to(device).unsqueeze(0)
        rew = ep.rew[:L_full].to(device).unsqueeze(0)
        cont = ep.cont[:L_full].to(device).unsqueeze(0)

        z_all, _, _, _ = wm.encode_sequence(obs, act, fir, use_ema=True)
        z_cur = z_all[:, :L_full]
        _, p_seq, _ = graphs.slice_single(i).route_sequence(z_cur, is_first=fir[:, :L_full], tau_r=tau_r)
        v_tgt = target_critic.v_mean(z_all)  # [1, L_full+1]
        g_lam = compute_lambda_returns(rew, cont, v_tgt[:, 1:], gamma=gamma, lam=lam)  # [1, L_full]
        v_cur = critic.v_mean(z_cur)
        adv = g_lam[0] - v_cur[0]  # [L_full]

        # Full-episode NodeBlame & EdgeBlame (never chops off late crashes/landings!)
        p_ep = p_seq[0]  # [L_full, M]
        p_prev = torch.cat([torch.zeros(1, M, device=device), p_ep[:-1]], dim=0)
        occ[i] = p_ep.mean(dim=0)
        node_blame[i] = (p_ep * adv.unsqueeze(-1)).sum(dim=0) / (p_ep.sum(dim=0) + 1e-6)
        em = torch.einsum("ti,tj->ij", p_prev, p_ep)
        edge_blame[i] = torch.einsum("ti,tj,t->ij", p_prev, p_ep, adv) / (em + 1e-6)

        # Preserve touchdown/crash tail in Perceiver frames: if L_full > T, take head (T//4) + tail (T - T//4)
        adv_norm = (adv / ret_s).clamp(-5.0, 5.0).unsqueeze(-1)
        r_norm = (rew[0] / ret_s).clamp(-5.0, 5.0).unsqueeze(-1)
        full_frames = torch.cat([z_cur[0], ep.act[:L_full].to(device), r_norm, adv_norm], dim=-1)
        if L_full <= T:
            frames[i, :L_full] = full_frames
            mask[i, :L_full] = 1.0
        else:
            n_head = max(1, T // 4)
            n_tail = T - n_head
            frames[i, :n_head] = full_frames[:n_head]
            frames[i, n_head:T] = full_frames[L_full - n_tail :]
            mask[i, :T] = 1.0

    return frames, mask, {"occ": occ, "node_blame": node_blame, "edge_blame": edge_blame}


def pack_winner_episodes(
    wm: WorldModel,
    episodes: list[EpisodeRecord],
    *,
    max_len: int = 64,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack tail-preserving windows (up to `max_len`) from full winner episodes with warmed-up belief z_t."""
    B = len(episodes)
    T = max(1, min(max_len, max(ep.ep_len for ep in episodes)))
    z_out = torch.zeros(B, T, wm.d_z, device=device)
    a_out = torch.zeros(B, T, wm.d_act, device=device)
    f_out = torch.zeros(B, T, device=device)
    v_out = torch.zeros(B, T, device=device)
    with torch.no_grad():
        for i, ep in enumerate(episodes):
            L_full = ep.ep_len
            if L_full <= 0:
                continue
            z_full, _, _, _ = wm.encode_sequence(
                ep.obs[:L_full].to(device).unsqueeze(0),
                ep.act[:L_full].to(device).unsqueeze(0),
                ep.is_first[:L_full].to(device).unsqueeze(0),
                use_ema=True,
            )
            take = min(T, L_full)
            start = L_full - take  # tail window preserves final approach & touchdown!
            z_out[i, :take] = z_full[0, start:L_full]
            a_out[i, :take] = ep.act[start:L_full].to(device)
            f_out[i, :take] = ep.is_first[start:L_full].to(device)
            v_out[i, :take] = 1.0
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
    if len(cands) <= k:
        return list(range(len(cands)))
    seq = buf.sample_sequences(min(8, len(buf)), 8, device=device)
    z_p, _, _, _ = wm.encode_sequence(seq.obs, seq.act, seq.is_first, use_ema=True)
    sigs = []
    for g in cands:
        a_s, _, _ = g.to(device).expand_batch(z_p.shape[0]).route_sequence(z_p, is_first=seq.is_first, tau_r=tau_r)
        sigs.append(a_s.reshape(-1))
    sig_mat = torch.stack(sigs, dim=0)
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


def _parse_milestones(spec: str) -> list[int]:
    if not spec or not spec.strip():
        return []
    return sorted(int(x.strip()) for x in spec.split(",") if x.strip())


def run_training(args: argparse.Namespace) -> dict:
    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = get_benchmark_config(args.env)
    device = torch.device(args.device)
    m_max = args.m_max if args.m_max > 0 else 64
    top_k = max(1, min(m_max, int(args.top_k)))
    edge_rank = max(1, int(args.edge_rank))
    node_mlp_rank = max(0, int(args.node_mlp_rank))
    d_s = max(0, int(args.d_s))
    d_e = int(args.d_e)
    simnorm_v = int(args.simnorm_v)
    d_m = int(args.d_m) if args.d_m > 0 else 16
    d_h = int(args.d_h) if args.d_h > 0 else cfg.d_h
    success_threshold = 200.0 if cfg.env_name.startswith("BipedalWalker") else 100.0
    step_milestones = _parse_milestones(getattr(args, "eval_step_milestones", ""))

    def env_factory(wind_power_override: float | None = None):
        return make_stoch_env(
            cfg.env_name,
            enable_wind=cfg.enable_wind,
            wind_power=cfg.wind_power if wind_power_override is None else wind_power_override,
            turbulence_power=cfg.turbulence_power,
            enable_gust=args.enable_gust,
            max_episode_steps=args.max_episode_steps,
        )

    wm = WorldModel(
        cfg.d_obs, cfg.d_act,
        d_e=d_e, simnorm_v=simnorm_v, d_m=d_m, d_h=d_h,
        n_w=args.n_w, k_w=args.k_w, rew_bins=args.rew_bins,
    ).to(device)
    critic = ValueEnsembleCritic(
        wm.d_z, d_hid=args.d_c, n_ens=args.n_ens, num_bins=args.val_bins
    ).to(device)
    target_critic = critic.make_target_copy()

    is_arch_only = args.mode == "architect_only"
    is_arch_polish = args.mode == "architect_polish"
    use_arch = is_arch_only or is_arch_polish
    architect: StrategyArchitect | None = None
    opt_arch: torch.optim.Optimizer | None = None
    if use_arch:
        architect = StrategyArchitect(
            wm.d_z, cfg.d_act, m_max,
            edge_rank=edge_rank, node_mlp_rank=node_mlp_rank, d_s=d_s,
            d_model=args.d_a, k_ctx=args.arch_k_ctx, k_edit=args.arch_k_edit,
        ).to(device)
        opt_arch = torch.optim.Adam(
            architect.parameters(),
            lr=args.arch_j_lr if is_arch_only else args.arch_lr,
        )

    opt_wm = torch.optim.Adam(wm.trainable_parameters(), lr=args.wm_lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)
    buf = StratifiedEpisodeBuffer(max_episodes=args.buffer_episodes, seed=args.seed)

    def _new_random_graph(n_act: int | None = None) -> StrategyGraph:
        return StrategyGraph.random_init(
            1, m_max, wm.d_z, cfg.d_act,
            top_k=top_k, edge_rank=edge_rank, node_mlp_rank=node_mlp_rank, d_s=d_s,
            n_active=n_act, device=device,
        )

    live_actor: LiveGraphActor | None = None
    if not is_arch_only:
        live_actor = LiveGraphActor(_new_random_graph(m_max), lr=args.live_lr)

    elites: list[EliteEntry] = []
    contenders: list[EliteEntry] = []
    awr_queue: list[AWRPair] = []
    winner_counts: dict[str, int] = {
        "incumbent": 0, "live": 0, "adam": 0, "arch_raw": 0, "arch_polish": 0, "arch_elite": 0, "arch_rand": 0
    }
    next_policy_id = 1
    total_env_steps = 0
    history: list[dict] = []
    milestones: list[dict] = []
    next_milestone_idx = 0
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
        rets = [float(x) for x in e.get("returns", [])] or [float(e["mean_return"])]
        return EliteEntry(
            policy_id=int(e["policy_id"]),
            graph=StrategyGraph.from_state_dict(e["graph"], device="cpu"),
            mean_return=float(np.mean(rets)),
            source=str(e["source"]),
            iteration=int(e["iteration"]),
            returns=rets,
            episodes=list(e["episodes"]),
        )

    def _run_external_eval(eval_graph: StrategyGraph, cur_iter: int, milestone_steps: int | None = None) -> dict:
        py_st = random.getstate()
        np_st = np.random.get_state()
        th_st = torch.get_rng_state()
        try:
            torch.manual_seed(1234567 + int(cur_iter))
            env_id = env_factory()
            try:
                id_res = [
                    rollout_graph(env_id, wm, eval_graph, seed=88800 + k, device=device)
                    for k in range(args.eval_seeds)
                ]
                id_stats = summarize_eval_returns([r[0].ep_return for r in id_res], success_threshold=success_threshold)
                eff_n = round(float(np.mean([r[1] for r in id_res])), 2)
                act_s = round(float(np.mean([r[2] for r in id_res])), 2)
            finally:
                env_id.close()

            ood_stats = None
            if cfg.env_name.startswith("LunarLander"):
                env_ood = env_factory(wind_power_override=20.0)
                try:
                    ood_res = [
                        rollout_graph(env_ood, wm, eval_graph, seed=77700 + k, device=device)
                        for k in range(args.eval_seeds)
                    ]
                    ood_stats = summarize_eval_returns([r[0].ep_return for r in ood_res], success_threshold=success_threshold)
                finally:
                    env_ood.close()

            wm_diag = evaluate_wm_diagnostics(wm, buf.recent[-40:], horizon=args.wm_train_horizon, device=device)
            return {
                "iter": cur_iter,
                "env_steps": total_env_steps,
                "milestone_steps": milestone_steps,
                "id15": id_stats,
                "ood20": ood_stats,
                "eff_nodes": eff_n,
                "active_slots": act_s,
                "m_max": m_max,
                **wm_diag,
            }
        finally:
            random.setstate(py_st)
            np.random.set_state(np_st)
            torch.set_rng_state(th_st)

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
            milestones = list(ckpt.get("milestones", []))
            next_milestone_idx = int(ckpt.get("next_milestone_idx", 0))
            start_iter = int(ckpt["iter"]) + 1

            random.setstate(ckpt["py_rng_state"])
            np.random.set_state(ckpt["np_rng_state"])
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
            _set_env_rng_state(env_train, ckpt.get("env_rng_state"))
            print(
                f"[v3 resume] ckpt={args.resume_ckpt} from_iter={start_iter - 1} steps={total_env_steps} "
                f"elites={len(elites)} contenders={len(contenders)}",
                flush=True,
            )
        else:
            # Step 0: Cold-Start Random Buffer (strictly unseeded) + WM & V_psi Warmup
            for _ in range(args.cold_start_episodes):
                ep = rollout_random_episode(env_train, seed=None, iteration=0, mode="mixed")
                buf.add_episode(ep)
                total_env_steps += ep.ep_len

            wm.train()
            for _ in range(args.wm_warmup_steps):
                b_w = buf.sample_sequences(
                    args.wm_batch_size, args.wm_seq_len, device=device, tail_frac=args.wm_tail_frac, gamma=cfg.gamma
                )
                opt_wm.zero_grad()
                lw, _ = compute_world_model_loss(
                    wm, b_w, train_horizon=args.wm_train_horizon,
                    gamma_wm=args.wm_gamma, l_coord_weight=args.l_coord_weight,
                    lambda_idm=args.lambda_idm, lambda_bt=args.lambda_bt,
                    lambda_val_aux=args.lambda_val_aux,
                )
                lw.backward()
                torch.nn.utils.clip_grad_norm_(wm.trainable_parameters(), 10.0)
                opt_wm.step()
                wm.sync_ema(tau=args.wm_ema_tau)
            wm.hard_sync_ema()

            wm.eval()
            critic.train()
            for _ in range(args.critic_warmup_steps):
                b_c = buf.sample_sequences(
                    args.critic_batch_size, args.critic_seq_len, device=device,
                    recent_prob=args.critic_recent_prob, tail_frac=args.wm_tail_frac, gamma=cfg.gamma,
                )
                with torch.no_grad():
                    z_c, _, _, _ = wm.encode_sequence(b_c.obs, b_c.act, b_c.is_first, use_ema=True)
                lv, g_lam_v, _ = compute_value_critic_loss(
                    critic, target_critic, z_c, b_c.rew, b_c.cont, b_c.is_first,
                    gamma=cfg.gamma, lam=args.td_lambda, slowreg_weight=args.v_slowreg,
                    d_e=wm.d_e, m_dropout=args.critic_m_dropout,
                )
                opt_critic.zero_grad()
                lv.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                opt_critic.step()
                soft_update_target(critic, target_critic, tau=args.critic_tau)
                critic.update_ret_scale(g_lam_v, sync_target=target_critic)
            target_critic.load_state_dict(critic.state_dict())

            n_graph_params = (live_actor.graph() if live_actor is not None else _new_random_graph(m_max)).num_parameters()
            print(
                f"[v3.0.3 init] env={cfg.env_name} mode={args.mode} M={m_max} top_k={top_k} r_e={edge_rank} "
                f"r_mlp={node_mlp_rank} d_s={d_s} graph_params={n_graph_params} d_e={wm.d_e} d_m={wm.d_m} "
                f"H_wm={args.wm_train_horizon} H_imag={args.imag_horizon} c_imag={args.critic_imag_frac:.2f}(H={args.critic_imag_horizon}) "
                f"m_drop={args.critic_m_dropout:.2f} beta_unc={args.beta_unc} lam_idm={args.lambda_idm} lam_bt={args.lambda_bt} "
                f"lam_vaux={args.lambda_val_aux} lam_cons={args.lambda_cons}(P{int(round(100*args.cons_gate_quantile))},adv>{args.cons_adv_thresh}) "
                f"ret_scale={float(critic.ret_scale.item()):.1f} cold_eps={len(buf)} steps={total_env_steps}",
                flush=True,
            )

        def _build_summary() -> dict:
            last3 = milestones[-3:] if milestones else []
            last3_id = round(float(np.mean([m["id15"]["iqm"] for m in last3])), 2) if last3 else None
            last3_land = round(float(np.mean([m["id15"]["land_rate"] for m in last3])), 3) if last3 else None
            last3_ood = (
                round(float(np.mean([m["ood20"]["iqm"] for m in last3 if m.get("ood20") is not None])), 2)
                if last3 and any(m.get("ood20") is not None for m in last3)
                else None
            )
            return {
                "version": "v3",
                "config": vars(args),
                "total_elapsed_s": round(time.time() - t_start, 2),
                "total_env_steps": total_env_steps,
                "best_elite_return": round(elites[0].mean_return, 2) if elites else None,
                "winner_counts": dict(winner_counts),
                "last3_id15_iqm": last3_id,
                "last3_id15_land_rate": last3_land,
                "last3_ood20_iqm": last3_ood,
                "milestones": milestones,
                "final_row": history[-1] if history else None,
                "history": history,
            }

        def _save_ckpt(cur_iter: int, path: str) -> None:
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            payload = {
                "version": "v3",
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
                "next_milestone_idx": next_milestone_idx,
                "milestones": list(milestones),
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

        def _sample_starts(g_batch: StrategyGraph):
            return sample_imagination_starts(
                buf, wm, g_batch, m_start=args.m_start, tail_frac=0.15, device=device
            )

        def _sample_cons():
            # Top-decile (P_90) + recent consolidation pool gated to R >= P_85 (100% scale-free) + full-ep rtg
            b_cs = buf.sample_sequences(
                args.cons_batch_size, args.cons_seq_len, device=device,
                recent_only=(args.cons_top_q_prob > 0.0),
                recent_prob=args.cons_recent_prob, tail_frac=args.wm_tail_frac,
                top_quartile_prob=args.cons_top_q_prob, top_pool_frac=args.cons_top_frac,
                gamma=cfg.gamma,
            )
            with torch.no_grad():
                z_cs, _, _, _ = wm.encode_sequence(b_cs.obs, b_cs.act, b_cs.is_first, use_ema=True)
            gate_ret = buf.buffer_percentile_return(args.cons_gate_quantile) if args.cons_top_q_prob > 0.0 else -float("inf")
            return z_cs, b_cs.act, b_cs.rew, b_cs.cont, b_cs.is_first, b_cs.is_valid_act, b_cs.ep_ret, gate_ret, b_cs.rtg

        def _sample_explore_noise() -> float:
            if args.explore_noise > 0.0:
                return float(args.explore_noise)
            return float(10.0 ** random.uniform(args.explore_log_min, args.explore_log_max))

        def _pad_and_stack_traces(
            flist: list[torch.Tensor], mlist: list[torch.Tensor], blist: list[dict[str, torch.Tensor]]
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
            t_max = max(f.shape[1] for f in flist)
            d_f = flist[0].shape[-1]
            f_out = torch.zeros(len(flist), t_max, d_f, device=device, dtype=flist[0].dtype)
            m_out = torch.zeros(len(flist), t_max, device=device, dtype=mlist[0].dtype)
            for idx_t, (ft, mt) in enumerate(zip(flist, mlist)):
                L_t = ft.shape[1]
                f_out[idx_t, :L_t] = ft[0]
                m_out[idx_t, :L_t] = mt[0]
            bl_cat = {
                "occ": torch.cat([b["occ"] for b in blist], dim=0),
                "node_blame": torch.cat([b["node_blame"] for b in blist], dim=0),
                "edge_blame": torch.cat([b["edge_blame"] for b in blist], dim=0),
            }
            return f_out, m_out, bl_cat

        for it in range(start_iter, args.iterations + 1):
            it_t0 = time.time()

            # 1. Update Decoder-Free SimNorm Multi-Step WorldModel (EP-IDM + pre-SimNorm L_BT + MC val_aux + dual k=1 rew/cont)
            wm.train()
            wm_m: dict[str, float] = {}
            for _ in range(args.wm_steps):
                b_w = buf.sample_sequences(
                    args.wm_batch_size, args.wm_seq_len, device=device, tail_frac=args.wm_tail_frac, gamma=cfg.gamma
                )
                opt_wm.zero_grad()
                lw, wm_m = compute_world_model_loss(
                    wm, b_w, train_horizon=args.wm_train_horizon,
                    gamma_wm=args.wm_gamma, l_coord_weight=args.l_coord_weight,
                    lambda_idm=args.lambda_idm, lambda_bt=args.lambda_bt,
                    lambda_val_aux=args.lambda_val_aux, v_targets=None,
                )
                lw.backward()
                torch.nn.utils.clip_grad_norm_(wm.trainable_parameters(), 10.0)
                opt_wm.step()
                wm.sync_ema(tau=args.wm_ema_tau)

            # 2. Update 5-Ensemble Symlog Two-Hot Value Critic V_psi(z): 75% On-Policy Imagined + 25% Real TD(lambda) + m_t dropout
            wm.eval()
            critic.train()
            cr_m: dict[str, float] = {}
            pi_eval: StrategyGraph | None = (
                live_actor.graph()
                if (live_actor is not None and not is_arch_only)
                else (elites[0].graph.to(device) if elites else None)
            )
            imag_frac = max(0.0, min(1.0, float(args.critic_imag_frac)))
            for c_step in range(args.critic_steps):
                use_imag = (
                    (pi_eval is not None)
                    and (imag_frac > 0.0)
                    and (int(math.floor((c_step + 1) * imag_frac + 1e-9)) > int(math.floor(c_step * imag_frac + 1e-9)))
                )
                if use_imag:
                    assert pi_eval is not None
                    e_ci, h_ci, z_ci, p_ci, s_ci = sample_imagination_starts(
                        buf, wm, pi_eval, m_start=args.critic_batch_size, tail_frac=0.15, device=device
                    )
                    lv, g_lam_v, cr_m = compute_imagined_value_critic_loss(
                        wm, critic, target_critic, pi_eval, e_ci, h_ci, z_ci, p_ci, s_ci,
                        horizon=args.critic_imag_horizon, gamma=cfg.gamma, lam=args.td_lambda,
                        slowreg_weight=args.v_slowreg, m_dropout=args.critic_m_dropout,
                    )
                else:
                    b_c = buf.sample_sequences(
                        args.critic_batch_size, args.critic_seq_len, device=device,
                        recent_prob=args.critic_recent_prob, tail_frac=args.wm_tail_frac, gamma=cfg.gamma,
                    )
                    with torch.no_grad():
                        z_c, _, _, _ = wm.encode_sequence(b_c.obs, b_c.act, b_c.is_first, use_ema=True)
                    lv, g_lam_v, cr_m = compute_value_critic_loss(
                        critic, target_critic, z_c, b_c.rew, b_c.cont, b_c.is_first,
                        gamma=cfg.gamma, lam=args.td_lambda, slowreg_weight=args.v_slowreg,
                        d_e=wm.d_e, m_dropout=args.critic_m_dropout,
                    )
                    critic.update_ret_scale(g_lam_v, sync_target=target_critic)
                opt_critic.zero_grad()
                lv.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                opt_critic.step()
                soft_update_target(critic, target_critic, tau=args.critic_tau)

            # 3 & 4 & 5: Policy Synthesis + Decoupled Deployment + Seed-Free Archive
            critic.eval()
            eval_w = args.eval_window
            n_min = args.n_min_crown
            r_n0 = args.race_n0
            r_z = args.race_z

            awr_loss_val = 0.0
            arch_j_m: dict[str, float] = {}
            gen_m: dict[str, float] = {}
            live_m: dict[str, float] = {}
            iter_winner_src = "incumbent"
            iter_best_ret = -1e9
            screen_best_ret = -1e9
            confirm_eps_used = 0
            last_eff = 0.0

            if is_arch_only and architect is not None and opt_arch is not None:
                # 3a. Train Surgical Sparse A_phi on J_imag + L_cons (Zero Post-Gen Adam!)
                architect.train()
                for _ in range(args.arch_j_steps):
                    b_p = args.arch_b_parent
                    p_graphs: list[StrategyGraph] = []
                    p_eps: list[EpisodeRecord | None] = []
                    for bi in range(b_p):
                        if bi > 0 and contenders and random.random() < 0.35:
                            el = contenders[0]
                            p_graphs.append(el.graph.to(device))
                            p_eps.append(random.choice(el.episodes) if el.episodes else None)
                        elif bool(elites) and (bi == 0 or random.random() < 0.72):
                            el = random.choice(elites)
                            p_graphs.append(el.graph.to(device))
                            p_eps.append(random.choice(el.episodes) if el.episodes else None)
                        else:
                            p_graphs.append(_new_random_graph(m_max))
                            p_eps.append(None)

                    g_par_b = StrategyGraph.cat(p_graphs)
                    peer_b = (
                        StrategyGraph.cat([random.choice(elites).graph for _ in range(b_p)]).to(device)
                        if len(elites) >= 2
                        else None
                    )
                    e_sa, h_sa, z_sa, p_sa, s_sa = _sample_starts(g_par_b)
                    flist, mlist, blist = [], [], []
                    for bi in range(b_p):
                        if p_eps[bi] is not None:
                            fb, mb, blb = build_rollout_frames_and_blame(
                                wm, critic, target_critic, g_par_b.slice_single(bi), [p_eps[bi]],
                                gamma=cfg.gamma, lam=args.td_lambda, device=device,
                            )
                        else:
                            fb, mb, blb = build_imagined_trace_and_blame(
                                wm, critic, g_par_b.slice_single(bi),
                                e_sa[bi : bi + 1], h_sa[bi : bi + 1], z_sa[bi : bi + 1],
                                p_sa[bi : bi + 1], s_sa[bi : bi + 1],
                                h_trace=min(8, args.imag_horizon), gamma=cfg.gamma, lam=args.td_lambda,
                            )
                        flist.append(fb)
                        mlist.append(mb)
                        blist.append(blb)
                    fr_b, fm_b, bl_b = _pad_and_stack_traces(flist, mlist, blist)
                    cons_b = _sample_cons() if args.lambda_cons > 0.0 else None

                    opt_arch.zero_grad()
                    l_arch, arch_j_m = compute_architect_j_imag_loss(
                        architect, wm, critic, target_critic, g_par_b, fr_b, fm_b, bl_b,
                        e_sa, h_sa, z_sa, p_sa, s_sa,
                        peer_G=peer_b, cons_batch=cons_b,
                        lambda_cons=args.lambda_cons, beta_cons=args.beta_cons,
                        cons_adv_thresh=args.cons_adv_thresh,
                        n_drafts=args.arch_n_draft, n_rounds=args.arch_rounds,
                        horizon=args.imag_horizon, h_trace=min(8, args.imag_horizon),
                        s_particles=args.s_particles, gamma=cfg.gamma, lam=args.td_lambda,
                        beta_unc=args.beta_unc, lambda_load=args.lambda_load,
                        alpha_ent=args.alpha_ent, lambda_div=args.lambda_div, lambda_ov=args.lambda_ov,
                    )
                    l_arch.backward()
                    torch.nn.utils.clip_grad_norm_(architect.parameters(), 1.0)
                    opt_arch.step()

                # 4a. Forward-Only Surgical Candidate Generation (Zero Post-Gen Adam!)
                n_gen_p = max(1, args.pool_size // max(1, args.arch_n_draft))
                gen_p_graphs, gen_p_sources, gen_p_eps = [], [], []
                for pi in range(n_gen_p):
                    if pi == 0 and elites:
                        el = elites[0]
                        gen_p_graphs.append(el.graph.to(device))
                        gen_p_sources.append("arch_elite")
                        gen_p_eps.append(random.choice(el.episodes) if el.episodes else None)
                    elif pi == 1 and contenders and (n_gen_p >= 3 or (it % 2 == 0)):
                        ct = contenders[0]
                        gen_p_graphs.append(ct.graph.to(device))
                        gen_p_sources.append("arch_elite")
                        gen_p_eps.append(random.choice(ct.episodes) if ct.episodes else None)
                    elif elites and pi < max(1, n_gen_p - 1):
                        el = elites[pi % len(elites)]
                        gen_p_graphs.append(el.graph.to(device))
                        gen_p_sources.append("arch_elite")
                        gen_p_eps.append(random.choice(el.episodes) if el.episodes else None)
                    else:
                        gen_p_graphs.append(_new_random_graph(m_max))
                        gen_p_sources.append("arch_rand")
                        gen_p_eps.append(None)

                g_gen_b = StrategyGraph.cat(gen_p_graphs)
                peer_gen = (
                    StrategyGraph.cat([random.choice(elites).graph for _ in range(n_gen_p)]).to(device)
                    if len(elites) >= 2
                    else None
                )
                e_g, h_g, z_g, p_g, s_g = _sample_starts(g_gen_b)
                flist_g, mlist_g, blist_g = [], [], []
                for pi in range(n_gen_p):
                    if gen_p_eps[pi] is not None:
                        fb, mb, blb = build_rollout_frames_and_blame(
                            wm, critic, target_critic, g_gen_b.slice_single(pi), [gen_p_eps[pi]],
                            gamma=cfg.gamma, lam=args.td_lambda, device=device,
                        )
                    else:
                        fb, mb, blb = build_imagined_trace_and_blame(
                            wm, critic, g_gen_b.slice_single(pi),
                            e_g[pi : pi + 1], h_g[pi : pi + 1], z_g[pi : pi + 1],
                            p_g[pi : pi + 1], s_g[pi : pi + 1],
                            h_trace=min(8, args.imag_horizon), gamma=cfg.gamma, lam=args.td_lambda,
                        )
                    flist_g.append(fb)
                    mlist_g.append(mb)
                    blist_g.append(blb)
                fr_gen, fm_gen, bl_gen = _pad_and_stack_traces(flist_g, mlist_g, blist_g)

                gen_out, gen_scores, gen_m = generate_architect_candidates(
                    architect, wm, critic, g_gen_b, fr_gen, fm_gen, bl_gen,
                    e_g, h_g, z_g, p_g, s_g,
                    peer_G=peer_gen, n_drafts=args.arch_n_draft, n_rounds=args.arch_rounds,
                    horizon=args.imag_horizon, h_trace=min(8, args.imag_horizon),
                    s_particles=args.s_particles, gamma=cfg.gamma, lam=args.td_lambda,
                    beta_unc=args.beta_unc, lambda_load=args.lambda_load,
                )
                cand_graphs = [gen_out.slice_single(i).to("cpu") for i in range(gen_out.batch_size)]
                cand_scores = [float(gen_scores[i].item()) for i in range(gen_out.batch_size)]
                cand_sources = [gen_p_sources[i // args.arch_n_draft] for i in range(gen_out.batch_size)]

                # 5a. Seed-Free UCB/LCB Racing (8 unseeded eps/iter)
                if elites:
                    ep_inc, last_eff, _ = rollout_graph(
                        env_train, wm, elites[0].graph, seed=None,
                        policy_id=elites[0].policy_id, iteration=it, device=device,
                    )
                    buf.add_episode(ep_inc)
                    total_env_steps += ep_inc.ep_len
                    elites[0].record_episode(ep_inc, window=eval_w)

                k_screen = min(args.screen_eps if elites else (args.screen_eps + 1), len(cand_graphs))
                sel_idx = select_diverse_top_k(wm, buf, cand_graphs, cand_scores, k=k_screen, device=device)
                screen_rets = []
                for ci in sel_idx:
                    pid = next_policy_id
                    next_policy_id += 1
                    ep, eff, _ = rollout_graph(
                        env_train, wm, cand_graphs[ci], seed=None, policy_id=pid, iteration=it, device=device
                    )
                    buf.add_episode(ep)
                    total_env_steps += ep.ep_len
                    screen_rets.append(float(ep.ep_return))
                    last_eff = eff
                    contenders.append(
                        EliteEntry(
                            policy_id=pid, graph=cand_graphs[ci].clone(),
                            mean_return=float(ep.ep_return), source=cand_sources[ci],
                            iteration=it, returns=[float(ep.ep_return)], episodes=[ep],
                        )
                    )
                screen_best_ret = max(screen_rets) if screen_rets else -1e9
                iter_best_ret = screen_best_ret

                sigma_buf = buffer_return_std(buf)
                if not elites:
                    elites, contenders, init_p, _ = ucb_lcb_update_elites_and_prune(
                        elites, contenders, sigma_buf,
                        n_min=n_min, max_elites=args.max_elites, max_contenders=args.max_contenders,
                        eval_window=eval_w, n0=r_n0, z=r_z,
                    )
                    if init_p is not None:
                        iter_winner_src = init_p.source

                challenger = ucb_lcb_select_challenger(
                    elites[0], contenders, sigma_buf, eval_window=eval_w, n0=r_n0, z=r_z
                )
                if challenger is not None and args.confirm_eps > 0:
                    for _ in range(args.confirm_eps):
                        ep_c, _, _ = rollout_graph(
                            env_train, wm, challenger.graph, seed=None,
                            policy_id=challenger.policy_id, iteration=it, device=device,
                        )
                        buf.add_episode(ep_c)
                        total_env_steps += ep_c.ep_len
                        challenger.record_episode(ep_c, window=eval_w)
                        confirm_eps_used += 1
                else:
                    for k_e in range(args.confirm_eps):
                        g_e = elites[k_e % len(elites)].graph
                        ep_x, _, _ = rollout_graph(
                            env_train, wm, g_e, seed=None,
                            iteration=it, action_noise_std=_sample_explore_noise(), device=device,
                        )
                        buf.add_episode(ep_x)
                        total_env_steps += ep_x.ep_len

                sigma_buf = buffer_return_std(buf)
                elites, contenders, promoted, _ = ucb_lcb_update_elites_and_prune(
                    elites, contenders, sigma_buf,
                    n_min=n_min, max_elites=args.max_elites, max_contenders=args.max_contenders,
                    eval_window=eval_w, n0=r_n0, z=r_z,
                )
                if promoted is not None:
                    iter_winner_src = promoted.source
                    iter_best_ret = promoted.mean_return

                for k_ex in range(args.explore_eps):
                    g_ex = elites[k_ex % len(elites)].graph if elites else _new_random_graph(m_max)
                    ep_ex, _, _ = rollout_graph(
                        env_train, wm, g_ex, seed=None,
                        iteration=it, action_noise_std=_sample_explore_noise(), device=device,
                    )
                    buf.add_episode(ep_ex)
                    total_env_steps += ep_ex.ep_len

                winner_counts[iter_winner_src] = winner_counts.get(iter_winner_src, 0) + 1
                active_eval_graph = elites[0].graph
            else:
                # 3b/4b. Decoupled Live Optimization (J_imag + L_cons) + Live Deployment (6 noisy + 2 clean unseeded)
                assert live_actor is not None
                live_m = live_actor.update(
                    wm, critic, target_critic, _sample_starts,
                    cons_sampler=_sample_cons if args.lambda_cons > 0.0 else None,
                    n_steps=args.n_opt, gamma=cfg.gamma, lam=args.td_lambda,
                    horizon=args.imag_horizon, s_particles=args.s_particles,
                    beta_unc=args.beta_unc, lambda_load=args.lambda_load,
                    lambda_cons=args.lambda_cons, beta_cons=args.beta_cons,
                    cons_adv_thresh=args.cons_adv_thresh,
                )
                g_live = live_actor.graph()

                # Optional AWR update in architect_polish mode
                if is_arch_polish and architect is not None and opt_arch is not None and awr_queue:
                    architect.train()
                    ret_s = max(float(critic.ret_scale.item()), 1.0)
                    for _ in range(args.arch_steps):
                        k_b = min(4, len(awr_queue))
                        pairs = random.sample(awr_queue, k_b)
                        g_par = StrategyGraph.cat([p.parent_graph for p in pairs]).to(device)
                        peer = (
                            StrategyGraph.cat([random.choice(elites).graph for _ in range(k_b)]).to(device)
                            if len(elites) >= 2
                            else None
                        )
                        frames, fmask, bl = build_rollout_frames_and_blame(
                            wm, critic, target_critic, g_par, [p.parent_ep for p in pairs],
                            gamma=cfg.gamma, lam=args.td_lambda, device=device,
                        )
                        wz, wa, wf, wv = pack_winner_episodes(wm, [p.winner_ep for p in pairs], device=device)
                        advs = torch.tensor([p.advantage / ret_s for p in pairs], device=device, dtype=torch.float32)
                        weights = torch.exp((advs / 0.5).clamp(-2.0, 3.0))
                        opt_arch.zero_grad()
                        l_awr, m_awr = compute_awr_loss(
                            architect, g_par, frames, fmask, wz, wa, wf, wv, weights,
                            occ=bl["occ"], node_blame=bl["node_blame"], edge_blame=bl["edge_blame"],
                            peer_G=peer, lambda_load=args.lambda_load,
                        )
                        l_awr.backward()
                        torch.nn.utils.clip_grad_norm_(architect.parameters(), 10.0)
                        opt_arch.step()
                        awr_loss_val = m_awr["l_awr"]

                # Decoupled Live Deployment: `live_noisy_eps` (default 6) noisy + `live_clean_eps` (default 2) clean unseeded
                clean_rets: list[float] = []
                live_clean_eps_recs: list[EpisodeRecord] = []
                pid_live = next_policy_id
                next_policy_id += 1
                n_clean = max(1, int(args.live_clean_eps))
                for c_idx in range(n_clean):
                    ep_cl, eff_cl, _ = rollout_graph(
                        env_train, wm, g_live, seed=None, policy_id=pid_live, iteration=it, device=device
                    )
                    buf.add_episode(ep_cl)
                    total_env_steps += ep_cl.ep_len
                    clean_rets.append(float(ep_cl.ep_return))
                    live_clean_eps_recs.append(ep_cl)
                    last_eff = eff_cl

                # Feed clean unseeded episodes into Seed-Free UCB/LCB Archive (strictly decoupled: NEVER snaps live_actor!)
                live_entry = EliteEntry(
                    policy_id=pid_live,
                    graph=g_live.to("cpu").clone(),
                    mean_return=float(np.mean(clean_rets)),
                    source="live",
                    iteration=it,
                    returns=list(clean_rets),
                    episodes=list(live_clean_eps_recs),
                )
                contenders.append(live_entry)

                # Refresh archive incumbent or top challenger with 1 clean ep when archive already exists?
                # Keep exact 8 eps/iter budget: n_noisy = live_noisy_eps (default 6)
                # Use 1 of the clean budget slots to refresh elites[0] on even iters so archive LCB stays fresh
                sigma_buf = buffer_return_std(buf)
                if elites and (it % 2 == 0):
                    ep_r, _, _ = rollout_graph(
                        env_train, wm, elites[0].graph, seed=None,
                        policy_id=elites[0].policy_id, iteration=it, device=device,
                    )
                    buf.add_episode(ep_r)
                    total_env_steps += ep_r.ep_len
                    elites[0].record_episode(ep_r, window=eval_w)
                    n_noisy = max(0, int(args.live_noisy_eps) - 1)
                else:
                    n_noisy = max(0, int(args.live_noisy_eps))

                # Also advance top plausible contender if ready so LCB archive matures cleanly
                challenger = (
                    ucb_lcb_select_challenger(elites[0], contenders, sigma_buf, eval_window=eval_w, n0=r_n0, z=r_z)
                    if elites
                    else None
                )
                if challenger is not None and challenger is not live_entry and n_noisy >= 2 and (it % 2 == 1):
                    ep_cf, _, _ = rollout_graph(
                        env_train, wm, challenger.graph, seed=None,
                        policy_id=challenger.policy_id, iteration=it, device=device,
                    )
                    buf.add_episode(ep_cf)
                    total_env_steps += ep_cf.ep_len
                    challenger.record_episode(ep_cf, window=eval_w)
                    confirm_eps_used = 1
                    n_noisy -= 1

                for _ in range(n_noisy):
                    ep_nx, _, _ = rollout_graph(
                        env_train, wm, g_live, seed=None,
                        policy_id=pid_live, iteration=it,
                        action_noise_std=_sample_explore_noise(), device=device,
                    )
                    buf.add_episode(ep_nx)
                    total_env_steps += ep_nx.ep_len

                sigma_buf = buffer_return_std(buf)
                elites, contenders, promoted, displaced = ucb_lcb_update_elites_and_prune(
                    elites, contenders, sigma_buf,
                    n_min=n_min, max_elites=args.max_elites, max_contenders=args.max_contenders,
                    eval_window=eval_w, n0=r_n0, z=r_z,
                )
                if promoted is not None:
                    iter_winner_src = promoted.source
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
                winner_counts[iter_winner_src] = winner_counts.get(iter_winner_src, 0) + 1
                screen_best_ret = float(np.mean(clean_rets))
                iter_best_ret = max(clean_rets)
                active_eval_graph = g_live

            # 6. Standardized Fixed-Seed 16-Seed ID/OOD External Evaluation (Env-Step Milestones + Optional eval_every)
            hit_milestone: int | None = None
            while next_milestone_idx < len(step_milestones) and total_env_steps >= step_milestones[next_milestone_idx]:
                hit_milestone = step_milestones[next_milestone_idx]
                next_milestone_idx += 1

            reach_max_steps = (args.max_env_steps > 0) and (total_env_steps >= args.max_env_steps)
            is_last_iter = (it == args.iterations) or reach_max_steps
            do_periodic = (args.eval_every > 0) and (it % args.eval_every == 0)

            eval_rec = None
            id_iqm = None
            ood_iqm = None
            eval_eff = last_eff
            if hit_milestone is not None or do_periodic or (is_last_iter and (args.eval_every > 0 or bool(step_milestones))):
                eval_rec = _run_external_eval(active_eval_graph, it, milestone_steps=hit_milestone)
                id_iqm = eval_rec["id15"]["iqm"]
                ood_iqm = eval_rec["ood20"]["iqm"] if eval_rec["ood20"] is not None else None
                eval_eff = eval_rec["eff_nodes"]
                if hit_milestone is not None or is_last_iter:
                    milestones.append(eval_rec)
                    ood_str = (
                        f" ood20_iqm={ood_iqm:+7.1f} (mean={eval_rec['ood20']['mean']:+6.1f}±{eval_rec['ood20']['se']:.1f} "
                        f"land={eval_rec['ood20']['n_land']}/{eval_rec['ood20']['n_seeds']})"
                        if eval_rec["ood20"] is not None
                        else ""
                    )
                    print(
                        f"  [MILESTONE {hit_milestone or total_env_steps}] it={it} steps={total_env_steps} "
                        f"id15_iqm={id_iqm:+7.1f} (mean={eval_rec['id15']['mean']:+6.1f}±{eval_rec['id15']['se']:.1f} "
                        f"land={eval_rec['id15']['n_land']}/{eval_rec['id15']['n_seeds']}){ood_str} "
                        f"nodes={eval_rec['eff_nodes']:.1f} (act={eval_rec['active_slots']:.0f}/{m_max}) "
                        f"wm_mae={eval_rec['wm_term_rew_mae']:.1f} (ex={eval_rec['wm_term_exact_e_mae']:.1f} "
                        f"pr={eval_rec['wm_term_prior_mean']:+.0f}/{eval_rec['wm_term_true_mean']:+.0f}) "
                        f"cont_rec={eval_rec['wm_term_cont_recall']:.2f} "
                        f"r2={eval_rec['e_to_obs_r2_mean']:.2f}(min={eval_rec['e_to_obs_r2_min']:.2f}) "
                        f"rank={eval_rec['e_eff_rank']:.1f}",
                        flush=True,
                    )

            sigma_buf = buffer_return_std(buf)
            inc_mu, _, inc_lcb, _ = policy_ucb_lcb(elites[0].returns, sigma_buf, n0=r_n0, z=r_z) if elites else (-1e9, 1.0, -1e9, 1e9)
            inc_n = len(elites[0].returns) if elites else 0

            row = {
                "iter": it,
                "env_steps": total_env_steps,
                "elapsed_s": round(time.time() - it_t0, 2),
                "screen_best": round(screen_best_ret, 2),
                "iter_best": round(iter_best_ret, 2),
                "elite_return": round(inc_mu, 2),
                "inc_lcb": round(inc_lcb, 2),
                "inc_n": inc_n,
                "contender_pool_size": len(contenders),
                "confirm_eps_used": confirm_eps_used,
                "winner_source": iter_winner_src,
                "eval_id_w15": id_iqm,
                "eval_ood_w20": ood_iqm,
                "eff_nodes": round(eval_eff, 2),
                "l_dyn": round(wm_m.get("l_dyn", 0.0), 4),
                "l_rew": round(wm_m.get("l_rew", 0.0), 4),
                "l_cont": round(wm_m.get("l_cont", 0.0), 4),
                "l_idm": round(wm_m.get("l_idm", 0.0), 4),
                "l_bt": round(wm_m.get("l_bt", 0.0), 4),
                "l_val_aux": round(wm_m.get("l_val_aux", 0.0), 4),
                "l_coord": round(wm_m.get("l_coord", 0.0), 4),
                "raw_kl": round(wm_m.get("raw_kl", 0.0), 2),
                "e_mse_open": round(wm_m.get("e_mse_open", 0.0), 5),
                "m_rms": round(wm_m.get("m_rms", 0.0), 3),
                "l_v": round(cr_m.get("l_v", 0.0), 4),
                "v_mean": round(cr_m.get("v_mean", 0.0), 2),
                "v_ens_std": round(cr_m.get("v_ens_std", 0.0), 2),
                "ret_scale": round(cr_m.get("ret_scale", 1.0), 2),
                "l_cons": round(live_m.get("l_cons", arch_j_m.get("arch_l_cons", 0.0)), 4),
                "cons_pos_frac": round(live_m.get("cons_pos_adv_frac", 0.0), 3),
                "topk_flip_rate": round(live_m.get("topk_flip_rate", 0.0), 3),
                "l_load": round(live_m.get("l_load", 0.0), 4),
                "l_awr": round(awr_loss_val, 4),
                "buf_eps": len(buf),
                "buf_max_ret": round(max((e.ep_return for e in buf.all_episodes()), default=0.0), 1),
                "arch_j_imag": round(arch_j_m["arch_j_imag"], 4) if is_arch_only and "arch_j_imag" in arch_j_m else None,
                "r_improve": round(arch_j_m["r_improve"], 4) if is_arch_only and "r_improve" in arch_j_m else None,
                "draft_act_rms": round(arch_j_m["draft_act_rms"], 4) if is_arch_only and "draft_act_rms" in arch_j_m else None,
                "arch_log_std": round(arch_j_m["arch_log_std"], 3) if is_arch_only and "arch_log_std" in arch_j_m else None,
                "arch_ov": round(arch_j_m["arch_ov"], 5) if is_arch_only and "arch_ov" in arch_j_m else None,
                "best_round": round(gen_m["best_round"], 2) if is_arch_only and "best_round" in gen_m else None,
            }
            history.append(row)
            id_s = "    -  " if id_iqm is None else f"{id_iqm:7.1f}"
            ood_s = "    -  " if ood_iqm is None else f"{ood_iqm:7.1f}"
            arch_s = ""
            if is_arch_only and row["arch_j_imag"] is not None:
                arch_s = (
                    f" j={row['arch_j_imag']:+.3f} rimp={row['r_improve']:+.3f} "
                    f"rms={row['draft_act_rms']:.3f} lstd={row['arch_log_std']:+.2f} br={row['best_round']:.2f}"
                )
            print(
                f"it={it:3d} steps={total_env_steps:6d} live={row['screen_best']:7.1f} elite={row['elite_return']:7.1f} "
                f"lcb={row['inc_lcb']:7.1f}(n={inc_n:2d}) id15={id_s} ood20={ood_s} nodes={row['eff_nodes']:.1f} "
                f"dyn={row['l_dyn']:.2f} idm={row['l_idm']:.2f} bt={row['l_bt']:.2f} rew={row['l_rew']:.2f} "
                f"lv={row['l_v']:.2f} cons={row['l_cons']:.3f} flip={row['topk_flip_rate']:.2f} "
                f"bmax={row['buf_max_ret']:+6.1f}{arch_s} dt={row['elapsed_s']:.1f}s",
                flush=True,
            )

            if args.ckpt_every > 0 and (it % args.ckpt_every == 0):
                if args.save_ckpt:
                    _save_ckpt(it, args.save_ckpt)
                if args.summary_out:
                    _save_summary(args.summary_out)

            if reach_max_steps:
                break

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
    p = argparse.ArgumentParser(description="Strategy Critic v3.0.3 High-Capacity Trainer")
    p.add_argument("--env", type=str, default="LunarLanderContinuous-v3")
    p.add_argument("--mode", type=str, default="adam_only", choices=["adam_only", "architect_polish", "architect_only"])
    p.add_argument("--enable-gust", action="store_true")
    p.add_argument("--max-episode-steps", type=int, default=None)

    # High-capacity modular StrategyGraph (1-flag ablatable to flat: --m-max 16 --top-k 16 --node-mlp-rank 0 --d-s 0)
    p.add_argument("--m-max", type=int, default=64)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--edge-rank", type=int, default=8)
    p.add_argument("--node-mlp-rank", type=int, default=8)
    p.add_argument("--d-s", type=int, default=16)

    # Decoder-free SimNorm EMA Multi-Step WorldModel + EP-IDM + Barlow Twins + val_aux (1-flag ablatable)
    p.add_argument("--d-e", type=int, default=32)
    p.add_argument("--simnorm-v", type=int, default=4)
    p.add_argument("--d-m", type=int, default=16)
    p.add_argument("--d-h", type=int, default=128)
    p.add_argument("--n-w", type=int, default=16)
    p.add_argument("--k-w", type=int, default=16)
    p.add_argument("--rew-bins", type=int, default=101)
    p.add_argument("--wm-train-horizon", type=int, default=4)
    p.add_argument("--wm-gamma", type=float, default=0.8)
    p.add_argument("--l-coord-weight", type=float, default=0.1)
    p.add_argument("--lambda-idm", type=float, default=4.0)
    p.add_argument("--lambda-bt", type=float, default=1.0)
    p.add_argument("--lambda-val-aux", type=float, default=0.1)
    p.add_argument("--wm-ema-tau", type=float, default=0.99)
    p.add_argument("--wm-tail-frac", type=float, default=0.25)

    # Behavioral Strategy Critic (5-Ensemble Symlog Two-Hot V_psi(z) + hybrid imagined TD(lambda) + m_t dropout)
    p.add_argument("--d-c", type=int, default=128)
    p.add_argument("--n-ens", type=int, default=5)
    p.add_argument("--val-bins", type=int, default=101)
    p.add_argument("--td-lambda", type=float, default=0.95)
    p.add_argument("--v-slowreg", type=float, default=1.0)
    p.add_argument("--critic-imag-frac", type=float, default=0.75, help="Fraction of critic steps on clean on-policy imagined rollouts (0=pure real)")
    p.add_argument("--critic-imag-horizon", type=int, default=10)
    p.add_argument("--critic-m-dropout", type=float, default=0.5, help="POMDP m_t modality dropout during critic training")
    p.add_argument("--imag-horizon", type=int, default=5)
    p.add_argument("--s-particles", type=int, default=1)
    p.add_argument("--beta-unc", type=float, default=0.25)
    p.add_argument("--lambda-load", type=float, default=0.01)

    # Recalibrated Advantage-Weighted Real Consolidation (P_90 pool + P_85 gate, 1-flag ablatable via --lambda-cons 0.0)
    p.add_argument("--lambda-cons", type=float, default=0.15)
    p.add_argument("--beta-cons", type=float, default=0.5)
    p.add_argument("--cons-adv-thresh", type=float, default=0.25)
    p.add_argument("--cons-gate-quantile", type=float, default=0.85)
    p.add_argument("--cons-top-frac", type=float, default=0.10)
    p.add_argument("--cons-batch-size", type=int, default=16)
    p.add_argument("--cons-seq-len", type=int, default=32)
    p.add_argument("--cons-recent-prob", type=float, default=0.5)
    p.add_argument("--cons-top-q-prob", type=float, default=0.5)

    # Surgical Sparse StrategyArchitect
    p.add_argument("--d-a", type=int, default=96)
    p.add_argument("--arch-k-ctx", type=int, default=16)
    p.add_argument("--arch-k-edit", type=int, default=4)
    p.add_argument("--arch-steps", type=int, default=8)
    p.add_argument("--arch-j-steps", type=int, default=12)
    p.add_argument("--arch-b-parent", type=int, default=2)
    p.add_argument("--arch-n-draft", type=int, default=3)
    p.add_argument("--arch-rounds", type=int, default=2)
    p.add_argument("--arch-j-lr", type=float, default=3e-4)
    p.add_argument("--alpha-ent", type=float, default=1e-3)
    p.add_argument("--lambda-div", type=float, default=0.02)
    p.add_argument("--lambda-ov", type=float, default=1e-3)

    # Training loop budgets
    p.add_argument("--iterations", type=int, default=250)
    p.add_argument("--max-env-steps", type=int, default=0, help="Optional real env-step stop budget (>0)")
    p.add_argument("--cold-start-episodes", type=int, default=16)
    p.add_argument("--wm-warmup-steps", type=int, default=80)
    p.add_argument("--critic-warmup-steps", type=int, default=60)
    p.add_argument("--wm-steps", type=int, default=20)
    p.add_argument("--wm-batch-size", type=int, default=16)
    p.add_argument("--wm-seq-len", type=int, default=32)
    p.add_argument("--critic-steps", type=int, default=40)
    p.add_argument("--critic-batch-size", type=int, default=16)
    p.add_argument("--critic-seq-len", type=int, default=32)
    p.add_argument("--critic-recent-prob", type=float, default=0.7)
    p.add_argument("--critic-tau", type=float, default=0.98)

    p.add_argument("--pool-size", type=int, default=6)
    p.add_argument("--n-opt", type=int, default=16)
    p.add_argument("--m-start", type=int, default=32)

    # Decoupled deployment + Seed-Free Archive
    p.add_argument("--live-noisy-eps", type=int, default=6)
    p.add_argument("--live-clean-eps", type=int, default=2)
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

    # Standardized external evaluation
    p.add_argument("--eval-every", type=int, default=0, help="Optional fixed-iter eval cadence (0 = step milestones only)")
    p.add_argument("--eval-step-milestones", type=str, default="25000,50000,75000,100000,150000,200000,300000")
    p.add_argument("--eval-seeds", type=int, default=16)

    # Learning rates
    p.add_argument("--wm-lr", type=float, default=1e-3)
    p.add_argument("--critic-lr", type=float, default=1e-3)
    p.add_argument("--arch-lr", type=float, default=3e-4)
    p.add_argument("--live-lr", type=float, default=2.5e-3)

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--summary-out", type=str, default="")
    p.add_argument("--save-ckpt", type=str, default="")
    p.add_argument("--ckpt-every", type=int, default=0)
    p.add_argument("--resume-ckpt", type=str, default="")
    return p


if __name__ == "__main__":
    run_training(build_parser().parse_args())
