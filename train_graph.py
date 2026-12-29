#!/usr/bin/env python3
"""Unified Training Loop: World-Motor Substrate (W_theta), Strategy Graph (K, U, E, b),
PopArt-TQC Strategy Critic (Q_psi + Q_ref/V_ref), and Iterative Graph Architect (A_phi).

Supports all core ablations A1-A5:
  - A1: --mode {adam_only, architect_only, architect_polish}
  - A2: --blame-mode {decomposed, raw_td}
  - A3: --n-quant {16, 1}
  - A4: --wm-seg-lengths "1,2,4,8,16,32,64" vs "4"
  - A5: --use-beh-supervision / --no-beh-supervision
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
import torch.nn as nn

from envs_stoch import (
    AdaptiveCRNPanel,
    BenchmarkConfig,
    EpisodeRecord,
    StratifiedEpisodeBuffer,
    get_benchmark_config,
    make_stoch_env,
    rollout_graph_episode,
    rollout_random_episode,
    rollout_switched_episode,
)
from strategy_architect import (
    IterativeGraphArchitect,
    build_trajectory_evidence,
    compute_behavioral_supervision_loss,
    compute_imagination_objective,
)
from strategy_critic import (
    PopArtTQCStrategyCritic,
    compute_offpolicy_td_loss,
    compute_onpolicy_mc_loss,
    compute_ref_iql_loss,
    crn_pairwise_ranking_loss,
)
from strategy_graph import StrategyGraph
from world_motor import (
    WorldMotorSubstrate,
    compute_elite_anchor_nll,
    compute_world_motor_loss,
    soft_update_ema,
    sync_elite_graph_to_wm,
)


@dataclass
class EliteEntry:
    policy_id: int
    graph: StrategyGraph          # [1, M, ...] on CPU
    mean_return: float
    cvar_02: float
    iteration: int
    episodes: list[EpisodeRecord] = field(default_factory=list)


@dataclass
class AWRPair:
    parent_graph: StrategyGraph   # [1, M, ...] CPU
    parent_ep: EpisodeRecord
    winner_ep: EpisodeRecord
    advantage: float


def pearson_corr(x: list[float], y: list[float]) -> float:
    if len(x) < 3 or len(x) != len(y):
        return float("nan")
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    sx = ax.std()
    sy = ay.std()
    if sx < 1e-8 or sy < 1e-8:
        return float("nan")
    return float(np.corrcoef(ax, ay)[0, 1])


def pack_episodes(
    episodes: list[EpisodeRecord],
    max_len: int,
    d_obs: int,
    d_act: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a list of EpisodeRecords into zero-padded [B, T, ...] tensors."""
    B = len(episodes)
    t_len = max(1, min(max_len, max(ep.obs.shape[0] for ep in episodes)))
    obs = torch.zeros(B, t_len, d_obs, device=device)
    act = torch.zeros(B, t_len, d_act, device=device)
    fir = torch.zeros(B, t_len, device=device)
    val = torch.zeros(B, t_len, device=device)
    for i, ep in enumerate(episodes):
        take = min(t_len, ep.obs.shape[0])
        obs[i, :take] = ep.obs[:take].to(device)
        act[i, :take] = ep.act[:take].to(device)
        fir[i, :take] = ep.is_first[:take].to(device)
        val[i, :take] = ep.is_valid_act[:take].to(device)
    return obs, act, fir, val


def sample_imagination_starts(
    buf: StratifiedEpisodeBuffer,
    wm_ema: WorldMotorSubstrate,
    critic: PopArtTQCStrategyCritic,
    graphs: StrategyGraph,
    *,
    m_start: int = 8,
    warmup_steps: int = 4,
    gamma: float = 0.99,
    device: torch.device | str = "cpu",
    tau_r: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample M_start independent buffer states (50% uniform, 50% prioritized by |d_pol|/S + sigma_epi/S)
    and warm up graph routing state p_{-1} over the preceding `warmup_steps` real frames.

    Returns (h_start [B, M_start, d_h], e_start [B, M_start, d_e],
             z_start [B, M_start, d_z], p_start [B, M_start, M]).
    """
    B = graphs.batch_size
    n_pool = max(m_start * 4, 24)
    seq_len = warmup_steps + 3
    seq = buf.sample_sequences(n_pool, seq_len, device=device, gamma=gamma)
    s_ret = max(float(critic.ret_popart.scale.item()), 1e-2)

    with torch.no_grad():
        z_seq, h_seq, _, _, e_seq, _, _ = wm_ema.encode_sequence(
            seq.obs, seq.act, seq.is_first, compute_dynamics=False
        )
        t_idx = warmup_steps
        d_pol, _, _ = critic.compute_blame_signals(
            z_seq[:, t_idx],
            seq.act[:, t_idx],
            seq.rew[:, t_idx],
            seq.cont[:, t_idx],
            z_seq[:, t_idx + 1],
            gamma=gamma,
        )
        g_probe = graphs.slice_single(0).expand_batch(n_pool)
        _, p_seq_probe = g_probe.route_sequence(
            z_seq[:, : t_idx + 1], is_first=seq.is_first[:, : t_idx + 1], tau_r=tau_r
        )
        _, _, _, sig_epi = critic.forward_quantiles(
            z_seq[:, t_idx], seq.act[:, t_idx], p_seq_probe[:, t_idx], g_probe
        )
        prio = (d_pol.abs() + sig_epi) / s_ret

        n_unif = m_start // 2
        n_prio = m_start - n_unif
        unif_idx = torch.randperm(n_pool, device=device)[:n_unif]
        _, top_idx = torch.topk(prio, k=min(n_prio, n_pool))
        sel = torch.cat([unif_idx, top_idx], dim=0)[:m_start]

        z_sel = z_seq[sel, : t_idx + 1]
        first_sel = seq.is_first[sel, : t_idx + 1]

        h_s = h_seq[sel, t_idx].unsqueeze(0).expand(B, -1, -1).contiguous()
        e_s = e_seq[sel, t_idx].unsqueeze(0).expand(B, -1, -1).contiguous()
        z_s = z_seq[sel, t_idx].unsqueeze(0).expand(B, -1, -1).contiguous()

        g_rep = graphs.repeat_interleave(m_start)
        z_warm = z_sel[:, :warmup_steps].unsqueeze(0).expand(B, -1, -1, -1).reshape(B * m_start, warmup_steps, -1)
        f_warm = first_sel[:, :warmup_steps].unsqueeze(0).expand(B, -1, -1).reshape(B * m_start, warmup_steps)
        _, p_warm = g_rep.route_sequence(z_warm, is_first=f_warm, tau_r=tau_r)
        p_prev = p_warm[:, -1]
        reset_t = (1.0 - first_sel[:, t_idx]).unsqueeze(0).expand(B, -1).reshape(B * m_start, 1)
        p_s = (p_prev * reset_t).view(B, m_start, graphs.m_max).contiguous()

    return h_s, e_s, z_s, p_s


def inner_loop_adam_optimize(
    wm: WorldMotorSubstrate,
    wm_ema: WorldMotorSubstrate,
    critic: PopArtTQCStrategyCritic,
    buf: StratifiedEpisodeBuffer,
    init_graphs: StrategyGraph,
    stance: torch.Tensor,
    *,
    n_steps: int = 12,
    lr: float = 4e-2,
    m_start: int = 8,
    horizon: int = 4,
    s_particles: int = 4,
    alpha_q_blend: float = 0.0,
    gamma: float = 0.99,
    device: torch.device | str = "cpu",
    tau_r: float = 0.2,
) -> tuple[StrategyGraph, torch.Tensor, dict[str, float]]:
    """Direct inner-loop Adam optimization on (K, U, E, b) maximizing J_imag.

    Calls `.canonicalize_()` after EVERY Adam step so A1 Control and A1 Treatment
    live on the exact same parameter manifold.
    """
    if n_steps <= 0:
        g_c = init_graphs.to(device).detach().canonicalize()
        with torch.no_grad():
            h_s, w_s, z_s, p_s = sample_imagination_starts(
                buf, wm_ema, critic, g_c, m_start=m_start, gamma=gamma, device=device, tau_r=tau_r
            )
            scores, m = compute_imagination_objective(
                wm, critic, g_c, h_s, w_s, z_s, p_s, stance,
                gamma=gamma, horizon=horizon, s_particles=s_particles,
                alpha_q_blend=alpha_q_blend, tau_r=tau_r,
            )
        return g_c, scores.detach(), m

    wm_was_train = wm.training
    cr_was_train = critic.training
    wm.eval()
    critic.eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    for p in critic.parameters():
        p.requires_grad_(False)

    try:
        g0 = init_graphs.to(device).detach().canonicalize()
        K = nn.Parameter(g0.K.clone())
        U = nn.Parameter(g0.U.clone())
        E = nn.Parameter(g0.E.clone())
        b = nn.Parameter(g0.b.clone())
        opt = torch.optim.Adam([K, U, E, b], lr=lr)

        last_scores = torch.zeros(g0.batch_size, device=device)
        last_m: dict[str, float] = {}
        for _ in range(n_steps):
            cur_g = StrategyGraph(K=K, U=U, E=E, b=b)
            h_s, w_s, z_s, p_s = sample_imagination_starts(
                buf, wm_ema, critic, cur_g.detach(), m_start=m_start, gamma=gamma, device=device, tau_r=tau_r
            )
            opt.zero_grad()
            scores, last_m = compute_imagination_objective(
                wm,
                critic,
                cur_g,
                h_s,
                w_s,
                z_s,
                p_s,
                stance,
                gamma=gamma,
                horizon=horizon,
                s_particles=s_particles,
                alpha_q_blend=alpha_q_blend,
                tau_r=tau_r,
            )
            loss = -scores.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([K, U, E, b], 5.0)
            opt.step()
            # Project onto canonical manifold after EVERY inner-loop Adam step!
            with torch.no_grad():
                canon = StrategyGraph(K=K.data, U=U.data, E=E.data, b=b.data).canonicalize()
                K.data.copy_(canon.K)
                U.data.copy_(canon.U)
                E.data.copy_(canon.E)
                b.data.copy_(canon.b)
            last_scores = scores.detach()

        final_g = StrategyGraph(K=K.detach(), U=U.detach(), E=E.detach(), b=b.detach()).canonicalize()
    finally:
        for p in wm.parameters():
            p.requires_grad_(True)
        for p in critic.parameters():
            p.requires_grad_(True)
        if wm_was_train:
            wm.train()
        if cr_was_train:
            critic.train()

    return final_g, last_scores, last_m


@torch.no_grad()
def select_diverse_portfolio(
    wm_ema: WorldMotorSubstrate,
    buf: StratifiedEpisodeBuffer,
    candidates: list[StrategyGraph],
    pred_scores: list[float],
    *,
    k_select: int,
    n_probe_snippets: int = 12,
    snippet_len: int = 4,
    diversity_weight: float = 0.35,
    device: torch.device | str = "cpu",
    tau_r: float = 0.2,
) -> tuple[list[int], float]:
    """Select a behaviorally diverse portfolio using functional action-space distance on executed a_mu
    over shared 4-step buffer probe snippets (never raw (K, U, E, b) tensors).
    """
    N = len(candidates)
    if N <= k_select:
        return list(range(N)), 0.0

    seq = buf.sample_sequences(n_probe_snippets, snippet_len, device=device)
    z_probe, _, _, _, _, _, _ = wm_ema.encode_sequence(seq.obs, seq.act, seq.is_first)  # [P, 4, d_z]

    # Compute functional action signature [N, P * 4 * d_act]
    sigs: list[torch.Tensor] = []
    for g in candidates:
        g_rep = g.to(device).canonicalize().expand_batch(n_probe_snippets)
        u_seq, _ = g_rep.route_sequence(z_probe, is_first=seq.is_first, tau_r=tau_r)
        a_mu, _ = wm_ema.execute_dist(z_probe, u_seq)
        sigs.append(a_mu.reshape(-1))
    sig_mat = torch.stack(sigs, dim=0)  # [N, D_sig]
    # Pairwise functional L2 distance normalized by sqrt(D_sig)
    dist_mat = torch.cdist(sig_mat, sig_mat, p=2) / math.sqrt(max(1, sig_mat.shape[1]))

    scores_t = torch.tensor(pred_scores, device=device, dtype=torch.float32)
    s_std = float(scores_t.std().item())
    scores_norm = (scores_t - scores_t.mean()) / max(s_std, 1e-4)

    # Always pick top predicted candidate first, then greedily balance score + functional distance
    selected = [int(torch.argmax(scores_t).item())]
    remaining = set(range(N)) - set(selected)

    while len(selected) < k_select and remaining:
        sel_t = torch.tensor(selected, device=device, dtype=torch.long)
        best_idx = -1
        best_val = -1e18
        for idx in remaining:
            min_d = float(dist_mat[idx, sel_t].min().item())
            val = float(scores_norm[idx].item()) + diversity_weight * min_d
            if val > best_val:
                best_val = val
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)

    # Compute average pairwise functional distance in chosen portfolio
    sel_t = torch.tensor(selected, device=device, dtype=torch.long)
    sub = dist_mat[sel_t][:, sel_t]
    tri = sub[torch.triu(torch.ones_like(sub, dtype=torch.bool), diagonal=1)]
    mean_div = float(tri.mean().item()) if tri.numel() > 0 else 0.0
    return selected, mean_div


@torch.no_grad()
def compute_graph_execution_diagnostics(
    wm_ema: WorldMotorSubstrate,
    graph: StrategyGraph,
    episodes: list[EpisodeRecord],
    *,
    device: torch.device | str = "cpu",
    tau_r: float = 0.2,
) -> dict[str, float]:
    """Track A4 Compilation Ratchet metrics: steps-per-node-switch, logstd_wide, effective active nodes exp(H(p_bar))."""
    if not episodes:
        return {"steps_per_switch": 0.0, "logstd_wide": 0.0, "eff_active_nodes": 0.0}
    g = graph.to(device).canonicalize()
    total_steps = 0
    total_switches = 0
    p_sum = torch.zeros(g.m_max, device=device)
    logstd_wides: list[float] = []

    for ep in episodes[:4]:
        L = ep.ep_len
        if L <= 0:
            continue
        obs = ep.obs[:L].to(device).unsqueeze(0)
        act = ep.act[:L].to(device).unsqueeze(0)
        first = ep.is_first[:L].to(device).unsqueeze(0)
        z, _, _, _, _, _, _ = wm_ema.encode_sequence(obs, act, first)
        _, p_seq = g.route_sequence(z, is_first=first, tau_r=tau_r)  # [1, L, M]
        p = p_seq[0]
        p_sum = p_sum + p.sum(dim=0)
        dom = p.argmax(dim=-1)
        if L > 1:
            total_switches += int((dom[1:] != dom[:-1]).sum().item())
        total_steps += L
        _, ls_w = wm_ema.infer_sliding_intents(z[0], act[0], window_len=32, valid_len=L)
        logstd_wides.append(float(ls_w.mean().item()))

    p_bar = p_sum / max(1, total_steps)
    h_u = float(StrategyGraph.usage_entropy(p_bar).item())
    return {
        "steps_per_switch": float(total_steps / max(1, total_switches)),
        "logstd_wide": float(sum(logstd_wides) / max(1, len(logstd_wides))),
        "eff_active_nodes": float(math.exp(h_u)),
    }


@torch.no_grad()
def compute_architect_context_sensitivity(
    architect: IterativeGraphArchitect,
    wm_ema: WorldMotorSubstrate,
    critic: PopArtTQCStrategyCritic,
    buf: StratifiedEpisodeBuffer,
    g_base: StrategyGraph,
    ep1: EpisodeRecord,
    ep2: EpisodeRecord,
    *,
    device: torch.device | str = "cpu",
    gamma: float = 0.99,
    blame_mode: str = "decomposed",
    tau_r: float = 0.2,
) -> float:
    """Measure A1 context sensitivity: E[||a(A_phi(G, C_1)) - a(A_phi(G, C_2))||] on shared buffer probes."""
    g2 = g_base.to(device).expand_batch(2)
    stance = torch.tensor([[0.0, 1.0, 0.02], [0.0, 1.0, 0.02]], device=device)
    frames, mask, rel_ret, telem = build_trajectory_evidence(
        wm_ema, critic, architect, g2, [ep1, ep2], device=device, gamma=gamma, max_len=64, blame_mode=blame_mode
    )
    g_out = architect(
        g2, telem, stance, traj_frames=frames, traj_mask=mask, rel_ret=rel_ret, sym_noise_std=0.0
    )
    seq = buf.sample_sequences(8, 8, device=device)
    z_p, _, _, _, _, _, _ = wm_ema.encode_sequence(seq.obs, seq.act, seq.is_first)
    u1, _ = g_out.slice_single(0).expand_batch(8).route_sequence(z_p, is_first=seq.is_first, tau_r=tau_r)
    u2, _ = g_out.slice_single(1).expand_batch(8).route_sequence(z_p, is_first=seq.is_first, tau_r=tau_r)
    a1, _ = wm_ema.execute_dist(z_p, u1)
    a2, _ = wm_ema.execute_dist(z_p, u2)
    return float((a1 - a2).norm(dim=-1).mean().item())


def build_stance_batch(n: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Generate diverse stances [beta_opt, alpha_cvar, lambda_pars] spanning safe/balanced/exploratory.

    lambda_pars multiplies normalized usage entropy H(p_bar) / ln(M_max) in [0, 1],
    so [0.0, 0.025] stays scale-invariant across any slot count M_max without premature 1-node collapse.
    """
    presets = [
        (0.0, 1.0, 0.005),    # balanced TQC + gentle parsimony
        (-0.25, 0.25, 0.010), # risk-averse CVaR_0.25
        (0.30, 1.0, 0.0),     # optimistic exploration (no parsimony drag)
        (0.0, 0.5, 0.020),    # parsimonious + lower-half CVaR
        (0.15, 1.0, 0.005),   # mild exploration + gentle parsimony
        (-0.15, 0.2, 0.015),  # conservative CVaR_0.2
    ]
    rows = [presets[i % len(presets)] for i in range(n)]
    return torch.tensor(rows, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_critic_neutral_scores(
    wm_ema: WorldMotorSubstrate,
    critic: PopArtTQCStrategyCritic,
    buf: StratifiedEpisodeBuffer,
    candidates: list[StrategyGraph],
    *,
    n_init_states: int = 8,
    device: torch.device | str = "cpu",
    tau_r: float = 0.2,
) -> list[float]:
    """Compute stance-free expected return E_{s_0}[Q_mean(z_0, a_0, p_0, G)] for unbiased OOS_r calibration."""
    if not candidates or len(buf) == 0:
        return [0.0] * len(candidates)
    probe_eps = buf.sample_episodes(n_init_states)
    z0_list = []
    for pe in probe_eps:
        z0_p, _, _, _, _, _, _ = wm_ema.encode_sequence(
            pe.obs[:1].to(device).unsqueeze(0),
            pe.act[:1].to(device).unsqueeze(0),
            pe.is_first[:1].to(device).unsqueeze(0),
        )
        z0_list.append(z0_p[0, 0])
    z0_cat = torch.stack(z0_list, dim=0)  # [N_s, d_z]
    n_s = z0_cat.shape[0]

    scores: list[float] = []
    for g in candidates:
        g_d = g.to(device).canonicalize()
        H_n, g_G = critic.encode_graph_nodes(g_d)
        raw_n, g_raw_m = critic._raw_node_features(g_d)
        g_rep = g_d.expand_batch(n_s)
        p0 = torch.zeros(n_s, g_d.m_max, device=device)
        u0, p_init = g_rep.route_step(z0_cat, p0, tau_r=tau_r)
        a0, _ = wm_ema.execute_dist(z0_cat, u0)
        _, _, q_m, _ = critic.forward_quantiles_from_encoded(
            z0_cat,
            a0,
            p_init,
            g_rep,
            H_n.expand(n_s, -1, -1),
            g_G.expand(n_s, -1),
            raw_nodes=raw_n.expand(n_s, -1, -1),
            g_raw_mean=g_raw_m.expand(n_s, -1),
        )
        scores.append(float(q_m.mean().item()))
    return scores


def run_training(args: argparse.Namespace) -> dict:
    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    cfg: BenchmarkConfig = get_benchmark_config(args.env)
    if args.max_episode_steps is not None:
        cfg.max_episode_steps = int(args.max_episode_steps)
    cfg.enable_gust = bool(args.enable_gust)
    device = torch.device(args.device)

    seg_lengths = tuple(int(s.strip()) for s in args.wm_seg_lengths.split(",") if s.strip())

    def env_factory(wind_power_override: float | None = None):
        return make_stoch_env(
            cfg.env_name,
            enable_wind=cfg.enable_wind,
            wind_power=cfg.wind_power if wind_power_override is None else wind_power_override,
            turbulence_power=cfg.turbulence_power,
            enable_gust=cfg.enable_gust,
            gust_prob=cfg.gust_prob,
            gust_impulse=cfg.gust_impulse,
            max_episode_steps=cfg.max_episode_steps,
        )

    # Core modules
    wm = WorldMotorSubstrate(
        d_obs=cfg.d_obs,
        d_act=cfg.d_act,
        d_e=cfg.d_e,
        d_h=args.d_h or cfg.d_h,
        n_w=args.n_w or cfg.n_w,
        k_w=args.k_w or cfg.k_w,
        d_z=args.d_z or cfg.d_z,
        d_u=args.d_u or cfg.d_u,
    ).to(device)
    wm_ema = wm.make_ema_copy()

    d_z = wm.d_z
    d_u = wm.d_u
    m_max = args.m_max or cfg.m_max

    critic = PopArtTQCStrategyCritic(
        d_z=d_z,
        d_act=cfg.d_act,
        d_u=d_u,
        d_c=args.d_c,
        n_ens=cfg.n_ens,
        n_quant=args.n_quant,
        n_vref=cfg.n_vref,
    ).to(device)
    target_critic = critic.make_target_copy()

    use_architect = args.mode in ("architect_only", "architect_polish")
    architect: IterativeGraphArchitect | None = None
    opt_arch: torch.optim.Optimizer | None = None
    if use_architect:
        architect = IterativeGraphArchitect(
            d_z=d_z, d_u=d_u, d_a=args.d_a, n_rounds=args.arch_rounds, n_heads=4
        ).to(device)
        opt_arch = torch.optim.Adam(architect.parameters(), lr=args.arch_lr)

    opt_wm = torch.optim.Adam(wm.parameters(), lr=args.wm_lr)
    opt_critic = torch.optim.Adam(
        [p for p in critic.parameters() if p.requires_grad], lr=args.critic_lr
    )

    buf = StratifiedEpisodeBuffer(max_episodes=args.buffer_episodes, seed=args.seed)
    crn_panel = AdaptiveCRNPanel(
        env_factory,
        n_stage1=args.n_stage1,
        n_stage2=args.n_stage2,
        base_seed=1000 + args.seed * 10000,
        rng_seed=args.seed,
    )

    elites: list[EliteEntry] = []
    awr_queue: list[AWRPair] = []
    recent_crn_eval: list[tuple[StrategyGraph, float]] = []
    unexecuted_pool: list[StrategyGraph] = []
    oos_window: list[tuple[float, float]] = []
    next_policy_id = 1
    ema_oos_r = 0.0
    history: list[dict] = []
    start_iter = 1

    if getattr(args, "resume_ckpt", ""):
        ckpt = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        wm.load_state_dict(ckpt["wm"])
        wm_ema.load_state_dict(ckpt["wm_ema"])
        critic.load_state_dict(ckpt["critic"])
        target_critic.load_state_dict(ckpt["target_critic"])
        if architect is not None and ckpt.get("architect") is not None:
            architect.load_state_dict(ckpt["architect"])
        if ckpt.get("opt_wm") is not None:
            opt_wm.load_state_dict(ckpt["opt_wm"])
        if ckpt.get("opt_critic") is not None:
            opt_critic.load_state_dict(ckpt["opt_critic"])
        if opt_arch is not None and ckpt.get("opt_arch") is not None:
            opt_arch.load_state_dict(ckpt["opt_arch"])

        buf_state = ckpt.get("buf")
        if buf_state is not None:
            buf.recent = list(buf_state["recent"])
            buf.archive = list(buf_state["archive"])
            buf.total_added = int(buf_state["total_added"])
            buf._rng.setstate(buf_state["rng_state"])
        if ckpt.get("crn_rng_state") is not None:
            crn_panel._rng.setstate(ckpt["crn_rng_state"])

        elites = [
            EliteEntry(
                policy_id=int(e["policy_id"]),
                graph=StrategyGraph.from_state_dict(e["graph"], device="cpu"),
                mean_return=float(e["mean_return"]),
                cvar_02=float(e.get("cvar_02", e["mean_return"])),
                iteration=int(e.get("iteration", 0)),
                episodes=list(e.get("episodes", [])),
            )
            for e in ckpt.get("elites", [])
        ]
        awr_queue = [
            AWRPair(
                parent_graph=StrategyGraph.from_state_dict(p["parent_graph"], device="cpu"),
                parent_ep=p["parent_ep"],
                winner_ep=p["winner_ep"],
                advantage=float(p["advantage"]),
            )
            for p in ckpt.get("awr_queue", [])
        ]
        recent_crn_eval = [
            (StrategyGraph.from_state_dict(gd, device="cpu"), float(ret))
            for gd, ret in ckpt.get("recent_crn_eval", [])
        ]
        unexecuted_pool = [
            StrategyGraph.from_state_dict(gd, device="cpu")
            for gd in ckpt.get("unexecuted_pool", [])
        ]
        oos_window = [(float(a), float(b)) for a, b in ckpt.get("oos_window", [])]
        ema_oos_r = float(ckpt.get("ema_oos_r", 0.0))
        next_policy_id = int(ckpt.get("next_policy_id", 1))
        history = list(ckpt.get("history", []))
        start_iter = int(ckpt.get("iter", 0)) + 1

        if ckpt.get("py_rng_state") is not None:
            random.setstate(ckpt["py_rng_state"])
        if ckpt.get("np_rng_state") is not None:
            np.random.set_state(ckpt["np_rng_state"])
        if ckpt.get("torch_rng_state") is not None:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if torch.cuda.is_available() and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng_state"]])

        print(
            f"[resume] ckpt={args.resume_ckpt} from_iter={start_iter - 1} target_iters={args.iterations} "
            f"elites={len(elites)} buf_eps={len(buf)} ema_oos_r={ema_oos_r:+.3f}",
            flush=True,
        )
    else:
        # ------------------------------------------------------------------
        # Step 0: Cold-Start Init
        # ------------------------------------------------------------------
        env_cs = env_factory()
        try:
            for i in range(args.cold_start_episodes):
                ep = rollout_random_episode(env_cs, seed=args.seed * 1000 + i, iteration=0, mode="mixed")
                buf.add_episode(ep)
        finally:
            env_cs.close()

        init_rews, init_rtgs = buf.collect_targets_for_popart(gamma=cfg.gamma)
        s_rew_0 = wm.rew_popart.init_from_targets(init_rews, sync_peers=[wm_ema.rew_popart])
        s_ret_0 = critic.ret_popart.init_from_targets(init_rtgs, sync_peers=[target_critic.ret_popart])

        # Step 0: Cold-Start WM warmup (l_coord = 0, l_anchor = 0, wm_lr = args.wm_lr) + hard-sync wm_ema once
        wm.train()
        for _ in range(args.wm_warmup_steps):
            batch = buf.sample_sequences(args.wm_batch_size, args.wm_seq_len, device=device, gamma=cfg.gamma)
            opt_wm.zero_grad()
            loss_w, _ = compute_world_motor_loss(
                wm, wm_ema, batch,
                coord_anchor_w=0.0,
                anchor_w=0.0,
                val_aux_w=0.0,
                segment_lengths=seg_lengths,
            )
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
            opt_wm.step()
            soft_update_ema(wm, wm_ema, tau=0.99)
        # Hard-sync wm_ema once after Step 0 warmup (no StrategyGraphs exist yet) & drop online wm_lr to 3e-4
        wm_ema.load_state_dict(wm.state_dict())
        for pg in opt_wm.param_groups:
            pg["lr"] = args.wm_online_lr

        # Cold-start warmup of Q_ref & 3-head V_ref (tau=0.7, V_ref_min backup) + hard-sync target_critic
        critic.train()
        wm_ema.eval()
        for _ in range(max(20, args.critic_steps * 2)):
            seq_c = buf.sample_sequences(args.critic_batch_size, 8, device=device, gamma=cfg.gamma)
            with torch.no_grad():
                z_c, _, _, _, _, _, _ = wm_ema.encode_sequence(
                    seq_c.obs, seq_c.act, seq_c.is_first, compute_dynamics=False
                )
            valid_c = (1.0 - seq_c.is_first[:, 1:]) > 0.5
            if valid_c.any():
                l_ref, _, _ = compute_ref_iql_loss(
                    critic,
                    target_critic,
                    z_c[:, :-1][valid_c],
                    seq_c.act[:, :-1][valid_c],
                    seq_c.rew[:, :-1][valid_c],
                    seq_c.cont[:, :-1][valid_c],
                    z_c[:, 1:][valid_c],
                    gamma=cfg.gamma,
                )
                opt_critic.zero_grad()
                l_ref.backward()
                torch.nn.utils.clip_grad_norm_([p for p in critic.parameters() if p.requires_grad], 10.0)
                opt_critic.step()
                soft_update_ema(critic, target_critic, tau=0.97)
        target_critic.load_state_dict(critic.state_dict())

        print(
            f"[init] env={cfg.env_name} mode={args.mode} blame={args.blame_mode} "
            f"n_quant={args.n_quant} segs={seg_lengths} beh={args.use_beh_supervision} "
            f"d_e={wm.d_e} d_z={wm.d_z} s_rew={s_rew_0:.3f} s_ret={s_ret_0:.3f} cold_eps={len(buf)}",
            flush=True,
        )

    def _save_full_checkpoint(cur_iter: int, path: str) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "version": 2,
            "iter": int(cur_iter),
            "args": vars(args),
            "wm": wm.state_dict(),
            "wm_ema": wm_ema.state_dict(),
            "critic": critic.state_dict(),
            "target_critic": target_critic.state_dict(),
            "architect": architect.state_dict() if architect is not None else None,
            "opt_wm": opt_wm.state_dict(),
            "opt_critic": opt_critic.state_dict(),
            "opt_arch": opt_arch.state_dict() if opt_arch is not None else None,
            "buf": {
                "recent": buf.recent,
                "archive": buf.archive,
                "total_added": buf.total_added,
                "rng_state": buf._rng.getstate(),
            },
            "crn_rng_state": crn_panel._rng.getstate(),
            "elites": [
                {
                    "policy_id": e.policy_id,
                    "graph": e.graph.state_dict(),
                    "mean_return": e.mean_return,
                    "cvar_02": e.cvar_02,
                    "iteration": e.iteration,
                    "episodes": e.episodes,
                }
                for e in elites
            ],
            "awr_queue": [
                {
                    "parent_graph": p.parent_graph.state_dict(),
                    "parent_ep": p.parent_ep,
                    "winner_ep": p.winner_ep,
                    "advantage": p.advantage,
                }
                for p in awr_queue
            ],
            "recent_crn_eval": [(g.state_dict(), float(r)) for g, r in recent_crn_eval],
            "unexecuted_pool": [g.state_dict() for g in unexecuted_pool],
            "oos_window": list(oos_window),
            "ema_oos_r": float(ema_oos_r),
            "next_policy_id": int(next_policy_id),
            "history": list(history),
            "py_rng_state": random.getstate(),
            "np_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        tmp_path = path + ".tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    def _build_summary() -> dict:
        return {
            "config": vars(args),
            "total_elapsed_s": round(time.time() - t_start, 2),
            "best_elite_crn": round(elites[0].mean_return, 2) if elites else None,
            "best_elite_cvar02": round(elites[0].cvar_02, 2) if elites else None,
            "final_row": history[-1] if history else None,
            "history": history,
        }

    # ------------------------------------------------------------------
    # Main Outer Training Loop
    # ------------------------------------------------------------------
    for it in range(start_iter, args.iterations + 1):
        it_t0 = time.time()

        # ==============================================================
        # Step 1: Update W_theta + wm_ema (tau=0.995) + Elite Drift Sync
        # ==============================================================
        wm.train()
        wm_metrics_last: dict[str, float] = {}
        for _ in range(args.wm_steps):
            batch = buf.sample_sequences(args.wm_batch_size, args.wm_seq_len, device=device, gamma=cfg.gamma)
            elite_anchor = None
            elites_with_eps = [el for el in elites if el.episodes]
            if elites_with_eps:
                k_anc = min(4, len(elites_with_eps))
                picked = random.sample(elites_with_eps, k_anc)
                obs_a, act_a, fir_a, val_a = pack_episodes(
                    [random.choice(el.episodes) for el in picked],
                    min(32, args.wm_seq_len),
                    cfg.d_obs,
                    cfg.d_act,
                    device,
                )
                el_g_cat = StrategyGraph.cat([el.graph for el in picked]).to(device)
                elite_anchor = (el_g_cat, obs_a, act_a, fir_a, val_a)

            opt_wm.zero_grad()
            loss_w, wm_metrics_last = compute_world_motor_loss(
                wm,
                wm_ema,
                batch,
                elite_anchor=elite_anchor,
                val_aux_target_critic=target_critic,
                coord_anchor_w=0.1,
                anchor_w=0.2,
                val_aux_w=0.25,
                segment_lengths=seg_lengths,
            )
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
            opt_wm.step()
            soft_update_ema(wm, wm_ema, tau=args.wm_tau_ema)

        # Check anchored elites for coordinate drift; run 2 local sync steps on any drifted elite
        n_synced = 0
        if elites:
            wm.eval()
            for el in elites:
                if not el.episodes:
                    continue
                ep = el.episodes[0]
                take = min(64, ep.obs.shape[0])
                obs_e = ep.obs[:take].to(device).unsqueeze(0)
                act_e = ep.act[:take].to(device).unsqueeze(0)
                fir_e = ep.is_first[:take].to(device).unsqueeze(0)
                val_e = ep.is_valid_act[:take].to(device).unsqueeze(0)
                with torch.no_grad():
                    _, per_nll = compute_elite_anchor_nll(wm, el.graph.to(device), obs_e, act_e, fir_e, val_e)
                if float(per_nll.item()) > args.elite_drift_thresh:
                    synced = sync_elite_graph_to_wm(
                        wm, el.graph.to(device), obs_e, act_e, fir_e, val_e, n_steps=2
                    )
                    el.graph = synced.to("cpu")
                    n_synced += 1

        # ==============================================================
        # Step 2: Update Q_psi & Reference Heads (Q_ref, 3-head V_ref)
        # ==============================================================
        critic.train()
        wm_ema.eval()
        cr_metrics_last: dict[str, float] = {}
        recent_graph_eps = buf.sample_episodes(
            64, with_graph_only=True, min_iteration=max(1, it - 2)
        )
        elite_graph_eps = [ep for el in elites for ep in el.episodes if ep.graph_state is not None]
        onpolicy_pool = recent_graph_eps + elite_graph_eps

        for _ in range(args.critic_steps):
            seq_c = buf.sample_sequences(args.critic_batch_size, 8, device=device, gamma=cfg.gamma)
            with torch.no_grad():
                z_c, _, _, _, _, _, _ = wm_ema.encode_sequence(seq_c.obs, seq_c.act, seq_c.is_first)

            # 2a. Reference IQL on 100% of replay buffer (valid transitions)
            valid_c = (1.0 - seq_c.is_first[:, 1:]) > 0.5
            if valid_c.any():
                z_ref_t = z_c[:, :-1][valid_c]
                a_ref_t = seq_c.act[:, :-1][valid_c]
                r_ref_t = seq_c.rew[:, :-1][valid_c]
                c_ref_t = seq_c.cont[:, :-1][valid_c]
                z_ref_n = z_c[:, 1:][valid_c]
                l_ref, y_ref_real, m_ref = compute_ref_iql_loss(
                    critic, target_critic, z_ref_t, a_ref_t, r_ref_t, c_ref_t, z_ref_n, gamma=cfg.gamma
                )
            else:
                l_ref = torch.zeros((), device=device)
                y_ref_real = torch.zeros(0, device=device)
                m_ref = {"l_q_ref": 0.0, "l_v_ref": 0.0}

            # 2b. Cross-policy off-policy Bellman TD on 4-step-warmed sequences
            active_graphs: list[StrategyGraph] = [el.graph for el in elites]
            if not active_graphs:
                active_graphs = [StrategyGraph.random_init(1, m_max, d_z, d_u, n_active=3)]

            td_graphs_list: list[StrategyGraph] = []
            # Cap unexecuted candidate graphs at <= 20% after critic warmup (it >= 2)
            n_unexec_max = int(round(args.critic_batch_size * 0.20)) if (it >= 2 and unexecuted_pool) else 0
            for j in range(args.critic_batch_size):
                if j < n_unexec_max:
                    td_graphs_list.append(random.choice(unexecuted_pool))
                else:
                    td_graphs_list.append(random.choice(active_graphs))
            td_graphs = StrategyGraph.cat(td_graphs_list).to(device)

            l_td, y_td_real, m_td = compute_offpolicy_td_loss(
                critic,
                target_critic,
                wm_ema,
                td_graphs,
                z_c,
                seq_c.act,
                seq_c.rew,
                seq_c.cont,
                seq_c.is_first,
                warmup_steps=4,
                gamma=cfg.gamma,
            )

            # 2c. On-policy MC RTG strictly on recent rollouts + anchored elites
            l_mc = torch.zeros((), device=device)
            m_mc = {"l_mc": 0.0, "mc_mae": 0.0}
            mc_rtg_targets = torch.zeros(0, device=device)
            if onpolicy_pool:
                k_mc = min(16, len(onpolicy_pool))
                picked_eps = random.sample(onpolicy_pool, k_mc)
                mc_z_list, mc_a_list, mc_p_list, mc_r_list, mc_g_list = [], [], [], [], []
                with torch.no_grad():
                    for ep in picked_eps:
                        if ep.ep_len <= 0 or ep.graph_state is None:
                            continue
                        t_pick = random.randint(0, ep.ep_len - 1)
                        w_start = max(0, t_pick - 4)
                        obs_w = ep.obs[w_start : t_pick + 1].to(device).unsqueeze(0)
                        act_w = ep.act[w_start : t_pick + 1].to(device).unsqueeze(0)
                        fir_w = ep.is_first[w_start : t_pick + 1].to(device).unsqueeze(0)
                        z_w, _, _, _, _, _, _ = wm_ema.encode_sequence(obs_w, act_w, fir_w)
                        g_ep = StrategyGraph.from_state_dict(ep.graph_state, device=device)
                        _, p_w = g_ep.route_sequence(z_w, is_first=fir_w)
                        rtg_ep = ep.compute_rtg(gamma=cfg.gamma)
                        mc_z_list.append(z_w[0, -1])
                        mc_a_list.append(act_w[0, -1])
                        mc_p_list.append(p_w[0, -1])
                        mc_r_list.append(rtg_ep[t_pick].to(device))
                        mc_g_list.append(g_ep)
                if mc_g_list:
                    mc_rtg_targets = torch.stack(mc_r_list, dim=0)
                    l_mc, m_mc = compute_onpolicy_mc_loss(
                        critic,
                        StrategyGraph.cat(mc_g_list),
                        torch.stack(mc_z_list, dim=0),
                        torch.stack(mc_a_list, dim=0),
                        torch.stack(mc_p_list, dim=0),
                        mc_rtg_targets,
                    )

            # 2d. CRN pairwise ranking on recent CRN-evaluated graphs
            l_rank = torch.zeros((), device=device)
            if len(recent_crn_eval) >= 3:
                k_rk = min(8, len(recent_crn_eval))
                rk_pairs = random.sample(recent_crn_eval, k_rk)
                rk_g = StrategyGraph.cat([g for (g, _) in rk_pairs]).to(device)
                rk_rets = torch.tensor([r for (_, r) in rk_pairs], device=device, dtype=torch.float32)
                # Evaluate on shared initial states from buffer
                probe_eps = buf.sample_episodes(4)
                z0_list = []
                with torch.no_grad():
                    for pe in probe_eps:
                        z0_p, _, _, _, _, _, _ = wm_ema.encode_sequence(
                            pe.obs[:1].to(device).unsqueeze(0),
                            pe.act[:1].to(device).unsqueeze(0),
                            pe.is_first[:1].to(device).unsqueeze(0),
                        )
                        z0_list.append(z0_p[0, 0])
                z0_cat = torch.stack(z0_list, dim=0)  # [4, d_z]
                # Evaluate all k_rk graphs on all 4 initial states -> mean predicted Q
                g_rep = rk_g.repeat_interleave(len(z0_list))
                z_rep = z0_cat.unsqueeze(0).expand(k_rk, -1, -1).reshape(-1, d_z)
                p0 = torch.zeros(z_rep.shape[0], m_max, device=device)
                with torch.no_grad():
                    u0, p_init = g_rep.route_step(z_rep, p0)
                    a0, _ = wm_ema.execute_dist(z_rep, u0)
                _, _, q_m_rk, _ = critic.forward_quantiles(z_rep, a0, p_init, g_rep)
                pred_rk = q_m_rk.view(k_rk, len(z0_list)).mean(dim=1)
                l_rank = crn_pairwise_ranking_loss(
                    pred_rk, rk_rets, scale=float(critic.ret_popart.scale.item())
                )

            loss_c = l_ref + l_td + l_mc + 0.25 * l_rank
            opt_critic.zero_grad()
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_([p for p in critic.parameters() if p.requires_grad], 10.0)
            opt_critic.step()
            soft_update_ema(critic, target_critic, tau=0.99)

            # Single lockstep PopArt scale update after optimizer & EMA step (preserves exact outputs for next step)
            popart_parts = [t for t in (y_ref_real, y_td_real, mc_rtg_targets) if t.numel() > 0]
            if popart_parts:
                critic.ret_popart.update(
                    torch.cat(popart_parts, dim=0),
                    critic.all_popart_layers(target_critic),
                    sync_peers=[target_critic.ret_popart],
                )

            cr_metrics_last = {
                **m_ref,
                **m_td,
                **m_mc,
                "l_rank": float(l_rank.item()),
                "ret_scale": float(critic.ret_popart.scale.item()),
            }

        # Structural-gradient gate alpha_q: 0.0 -> 1.0 as ema_oos_r climbs from 0.20 -> 0.60
        # (At alpha_q=0, Q_psi is STILL evaluated across h=0..4 with 100% action gradients dQ/da_h!)
        alpha_q_blend = max(0.0, min(1.0, (ema_oos_r - 0.20) / 0.40)) if it >= 2 else 0.0

        # ==============================================================
        # Step 3: Update A_phi (if enabled)
        # ==============================================================
        arch_metrics: dict[str, float] = {}
        st_grad_norms: list[float] = []
        ctx_sens = 0.0
        if use_architect and architect is not None and opt_arch is not None:
            wm.eval()
            critic.eval()
            for p in wm.parameters():
                p.requires_grad_(False)
            for p in critic.parameters():
                p.requires_grad_(False)
            architect.train()
            ref_ret_mean = float(np.mean([e.ep_return for e in buf.all_episodes()])) if len(buf) > 0 else 0.0

            try:
                for a_step in range(args.arch_steps):
                    opt_arch.zero_grad()
                    total_arch_loss = torch.zeros((), device=device)

                    if args.use_beh_supervision:
                        # (1) Blank Compilation: (blank_init(), tau_any) -> tau_any (active from iter 1)
                        b_comp = min(4, len(buf))
                        comp_eps = buf.sample_episodes(b_comp)
                        g_blank = StrategyGraph.blank_init(b_comp, m_max, d_z, d_u, device=device)
                        st_comp = build_stance_batch(b_comp, device=device)
                        frames_c, mask_c, rret_c, telem_c = build_trajectory_evidence(
                            wm_ema, critic, architect, g_blank, comp_eps,
                            device=device, gamma=cfg.gamma, max_len=64,
                            blame_mode=args.blame_mode, ref_mean_return=ref_ret_mean,
                        )
                        t_obs, t_act, t_fir, t_val = pack_episodes(comp_eps, 64, cfg.d_obs, cfg.d_act, device)
                        with torch.no_grad():
                            t_z, _, _, _, _, _, _ = wm_ema.encode_sequence(
                                t_obs, t_act, t_fir, compute_dynamics=False
                            )

                        l_comp, m_comp = compute_behavioral_supervision_loss(
                            architect, wm_ema, g_blank, telem_c, st_comp,
                            t_z, t_act, t_fir, t_val,
                            traj_frames=frames_c, traj_mask=mask_c, rel_ret=rret_c,
                        )
                        total_arch_loss = total_arch_loss + l_comp
                        arch_metrics.update(m_comp)

                        # (2) Advantage-Weighted Expert Iteration (AWR) on real promotions / winners
                        if awr_queue:
                            b_awr = min(4, len(awr_queue))
                            pairs = random.sample(awr_queue, b_awr)
                            g_par = StrategyGraph.cat([pr.parent_graph for pr in pairs]).to(device)
                            st_awr = build_stance_batch(b_awr, device=device)
                            frames_a, mask_a, rret_a, telem_a = build_trajectory_evidence(
                                wm_ema, critic, architect, g_par, [pr.parent_ep for pr in pairs],
                                device=device, gamma=cfg.gamma, max_len=64,
                                blame_mode=args.blame_mode, ref_mean_return=ref_ret_mean,
                            )
                            w_obs, w_act, w_fir, w_val = pack_episodes(
                                [pr.winner_ep for pr in pairs], 64, cfg.d_obs, cfg.d_act, device
                            )
                            with torch.no_grad():
                                w_z, _, _, _, _, _, _ = wm_ema.encode_sequence(
                                    w_obs, w_act, w_fir, compute_dynamics=False
                                )
                            s_ret_now = max(float(critic.ret_popart.scale.item()), 1e-2)
                            advs = torch.tensor(
                                [pr.advantage / s_ret_now for pr in pairs], device=device, dtype=torch.float32
                            )
                            awr_w = torch.exp(2.0 * advs).clamp(0.1, 10.0)
                            l_awr, m_awr = compute_behavioral_supervision_loss(
                                architect, wm_ema, g_par, telem_a, st_awr,
                                w_z, w_act, w_fir, w_val,
                                traj_frames=frames_a, traj_mask=mask_a, rel_ret=rret_a,
                                sample_weights=awr_w,
                            )
                            total_arch_loss = total_arch_loss + l_awr
                            arch_metrics["l_awr"] = m_awr["l_beh"]

                    # 3b. Unified Multi-Horizon Stochastic Particle Imagination (G^(0..H))
                    b_im = 4
                    draft_list: list[StrategyGraph] = []
                    ev_eps: list[EpisodeRecord] = []
                    for bi in range(b_im):
                        if elites and bi < 2:
                            el = random.choice(elites)
                            draft_list.append(el.graph.to(device))
                            ev_eps.append(random.choice(el.episodes) if el.episodes else buf.sample_episodes(1)[0])
                        else:
                            draft_list.append(
                                StrategyGraph.random_init(1, m_max, d_z, d_u, n_active=random.randint(2, m_max), device=device)
                            )
                            ev_eps.append(buf.sample_episodes(1)[0])
                    g_draft_im = StrategyGraph.cat(draft_list)
                    st_im = build_stance_batch(b_im, device=device)
                    peer_g = (
                        StrategyGraph.cat([random.choice(elites).graph for _ in range(b_im)]).to(device)
                        if len(elites) >= 2
                        else None
                    )
                    frames_i, mask_i, rret_i, telem_i = build_trajectory_evidence(
                        wm_ema, critic, architect, g_draft_im, ev_eps,
                        device=device, gamma=cfg.gamma, max_len=64,
                        blame_mode=args.blame_mode, ref_mean_return=ref_ret_mean,
                    )
                    g_prop = architect(
                        g_draft_im, telem_i, st_im,
                        traj_frames=frames_i, traj_mask=mask_i, rel_ret=rret_i, peer_G=peer_g,
                    )
                    h_s, e_s, z_s, p_s = sample_imagination_starts(
                        buf, wm_ema, critic, g_prop.detach(),
                        m_start=cfg.m_start, gamma=cfg.gamma, device=device,
                    )
                    rec_grads = (a_step == args.arch_steps - 1)
                    j_im, m_im = compute_imagination_objective(
                        wm, critic, g_prop, h_s, e_s, z_s, p_s, st_im,
                        gamma=cfg.gamma, horizon=cfg.imag_horizon, s_particles=cfg.s_particles,
                        alpha_q_blend=alpha_q_blend, record_step_grad_norms=rec_grads,
                    )
                    total_arch_loss = total_arch_loss - j_im.mean()
                    total_arch_loss.backward()

                    if rec_grads and "_action_tensors" in m_im:
                        st_grad_norms = [
                            float(a.grad.norm().item()) if a.grad is not None else 0.0
                            for a in m_im["_action_tensors"]
                        ]

                    torch.nn.utils.clip_grad_norm_(architect.parameters(), 10.0)
                    opt_arch.step()
                    for k, v in m_im.items():
                        if not k.startswith("_"):
                            arch_metrics[k] = v

                if len(buf) >= 2:
                    ep_pair = buf.sample_episodes(2)
                    g_ref = elites[0].graph if elites else StrategyGraph.blank_init(1, m_max, d_z, d_u)
                    ctx_sens = compute_architect_context_sensitivity(
                        architect, wm_ema, critic, buf, g_ref, ep_pair[0], ep_pair[1],
                        device=device, gamma=cfg.gamma, blame_mode=args.blame_mode,
                    )
            finally:
                for p in wm.parameters():
                    p.requires_grad_(True)
                for p in critic.parameters():
                    p.requires_grad_(True)

        # ==============================================================
        # Step 4: Candidate Generation, Polish, Diverse Selection, 2-Stage CRN & Rollouts
        # ==============================================================
        n_pool_gen = max(args.portfolio_size * 2, args.portfolio_size + 2)
        gen_stances = build_stance_batch(n_pool_gen, device=device)

        seed_graphs: list[StrategyGraph] = []
        parent_map: list[EliteEntry | None] = []
        n_active_grid = np.linspace(2, m_max, num=max(2, n_pool_gen)).round().astype(int).tolist()
        for idx_c in range(n_pool_gen):
            if elites and idx_c < min(len(elites), n_pool_gen // 2):
                el = elites[idx_c % len(elites)]
                seed_graphs.append(el.graph.to(device))
                parent_map.append(el)
            else:
                na = int(n_active_grid[idx_c % len(n_active_grid)])
                seed_graphs.append(StrategyGraph.random_init(1, m_max, d_z, d_u, n_active=na, device=device))
                parent_map.append(None)

        seed_batch = StrategyGraph.cat(seed_graphs)

        if args.mode == "adam_only":
            cand_batch, cand_scores_t, _ = inner_loop_adam_optimize(
                wm, wm_ema, critic, buf, seed_batch, gen_stances,
                n_steps=args.n_opt, lr=args.adam_opt_lr,
                m_start=cfg.m_start, horizon=cfg.imag_horizon, s_particles=cfg.s_particles,
                alpha_q_blend=alpha_q_blend, gamma=cfg.gamma, device=device,
            )
        else:
            assert architect is not None
            architect.eval()
            ev_list = [
                (random.choice(pm.episodes) if (pm is not None and pm.episodes) else buf.sample_episodes(1)[0])
                for pm in parent_map
            ]
            peer_batch = (
                StrategyGraph.cat([random.choice(elites).graph for _ in range(n_pool_gen)]).to(device)
                if len(elites) >= 2
                else None
            )
            with torch.no_grad():
                frames_g, mask_g, rret_g, telem_g = build_trajectory_evidence(
                    wm_ema, critic, architect, seed_batch, ev_list,
                    device=device, gamma=cfg.gamma, max_len=64, blame_mode=args.blame_mode,
                )
                draft_batch = architect(
                    seed_batch, telem_g, gen_stances,
                    traj_frames=frames_g, traj_mask=mask_g, rel_ret=rret_g, peer_G=peer_batch,
                )
            polish_steps = (args.n_opt // 2) if args.mode == "architect_polish" else 0
            cand_batch, cand_scores_t, _ = inner_loop_adam_optimize(
                wm, wm_ema, critic, buf, draft_batch, gen_stances,
                n_steps=polish_steps, lr=args.adam_opt_lr,
                m_start=cfg.m_start, horizon=cfg.imag_horizon, s_particles=cfg.s_particles,
                alpha_q_blend=alpha_q_blend, gamma=cfg.gamma, device=device,
            )

        cand_list = [cand_batch.slice_single(i).to("cpu") for i in range(n_pool_gen)]
        pred_scores = [float(cand_scores_t[i].item()) for i in range(n_pool_gen)]

        if elites:
            cand_list.insert(0, elites[0].graph.clone())
            pred_scores.insert(0, max(pred_scores) + 1e-3)
            parent_map.insert(0, elites[0])

        sel_indices, portfolio_div = select_diverse_portfolio(
            wm_ema, buf, cand_list, pred_scores,
            k_select=args.portfolio_size, device=device,
        )
        unexecuted_pool = [cand_list[i] for i in range(len(cand_list)) if i not in set(sel_indices)][:16]

        portfolio = [cand_list[i] for i in sel_indices]
        port_parents = [parent_map[i] for i in sel_indices]
        incumbent_id = elites[0].policy_id if elites else -1
        policy_ids = []
        for idx_sel in sel_indices:
            if elites and idx_sel == 0:
                policy_ids.append(incumbent_id)
            else:
                policy_ids.append(next_policy_id)
                next_policy_id += 1

        critic.eval()
        port_critic_preds = evaluate_critic_neutral_scores(
            wm_ema, critic, buf, portfolio, n_init_states=8, device=device
        )

        crn_results = crn_panel.evaluate_portfolio(
            wm_ema,
            portfolio,
            policy_ids=policy_ids,
            iteration=it,
            n_contenders=args.n_contenders,
            device=device,
        )

        emp_returns_all: list[float] = []
        recent_crn_eval = []
        elite_by_id = {e.policy_id: e for e in elites}
        for idx_p, res in enumerate(crn_results):
            buf.add_episodes(res.episodes)
            emp_returns_all.append(res.mean_return)
            recent_crn_eval.append((portfolio[idx_p], res.mean_return))

            par = port_parents[idx_p]
            if par is not None and par.episodes and res.advanced_to_stage2 and res.policy_id != par.policy_id:
                adv = res.mean_return - par.mean_return
                if adv > 0.0:
                    best_ep = max(res.episodes, key=lambda e: e.ep_return)
                    awr_queue.append(
                        AWRPair(
                            parent_graph=par.graph.clone(),
                            parent_ep=par.episodes[0],
                            winner_ep=best_ep,
                            advantage=adv,
                        )
                    )
                    if len(awr_queue) > 64:
                        awr_queue.pop(0)

            if res.advanced_to_stage2:
                if res.policy_id in elite_by_id:
                    existing = elite_by_id[res.policy_id]
                    existing.mean_return = 0.5 * existing.mean_return + 0.5 * res.mean_return
                    existing.cvar_02 = 0.5 * existing.cvar_02 + 0.5 * res.cvar(0.2)
                    existing.episodes = list(res.episodes[:4])
                else:
                    elites.append(
                        EliteEntry(
                            policy_id=res.policy_id,
                            graph=portfolio[idx_p].clone(),
                            mean_return=res.mean_return,
                            cvar_02=res.cvar(0.2),
                            iteration=it,
                            episodes=list(res.episodes[:4]),
                        )
                    )

        elites.sort(key=lambda e: e.mean_return, reverse=True)
        elites = elites[:16]

        for p_pred, emp_r in zip(port_critic_preds, emp_returns_all):
            oos_window.append((p_pred, emp_r))
        if len(oos_window) > 24:
            oos_window = oos_window[-24:]
        oos_r = pearson_corr([x for x, _ in oos_window], [y for _, y in oos_window])
        if math.isfinite(oos_r):
            ema_oos_r = oos_r if it == 1 else (0.75 * ema_oos_r + 0.25 * oos_r)

        # Unified log-uniform action-noisy exploration slice (sigma ~ LogUniform[0.1, 0.8])
        env_exp = env_factory()
        try:
            for e_i in range(args.explore_episodes):
                exp_seed = args.seed * 50000 + it * 100 + e_i
                g_exp = elites[e_i % len(elites)].graph if elites else portfolio[0]
                sig = float(10.0 ** np.random.uniform(math.log10(0.1), math.log10(0.8)))
                ep_exp = rollout_graph_episode(
                    env_exp,
                    wm_ema,
                    g_exp,
                    seed=exp_seed,
                    iteration=it,
                    device=device,
                    action_noise_std=sig,
                )
                buf.add_episode(ep_exp)

            if args.switch_episodes > 0 and len(elites) >= 2:
                sw_pool = [el.graph for el in elites[: min(4, len(elites))]]
                top_mean = elites[0].mean_return
                for sw_i in range(args.switch_episodes):
                    ep_sw, _ = rollout_switched_episode(
                        env_exp,
                        wm_ema,
                        sw_pool,
                        seed=args.seed * 90000 + it * 100 + sw_i,
                        iteration=it,
                        device=device,
                        switch_interval=args.switch_interval,
                        critic=critic if it >= 2 else None,
                    )
                    buf.add_episode(ep_sw)
                    if ep_sw.ep_return > top_mean and elites[0].episodes:
                        awr_queue.append(
                            AWRPair(
                                parent_graph=elites[0].graph.clone(),
                                parent_ep=elites[0].episodes[0],
                                winner_ep=ep_sw,
                                advantage=ep_sw.ep_return - top_mean,
                            )
                        )
                        if len(awr_queue) > 64:
                            awr_queue.pop(0)
        finally:
            env_exp.close()

        best_el = elites[0]
        exec_diag = compute_graph_execution_diagnostics(wm_ema, best_el.graph, best_el.episodes, device=device)

        # Read-only Compilation Ratchet telemetry: teacher_mse(L=16) - segmean_mse(L=16) on recent episodes
        recent_eps = [ep for ep in buf.get_recent_episodes()[-8:] if ep.ep_len >= 16][-4:]
        segmean_delta_l16 = float("nan")
        if recent_eps:
            t_mses_16, m_mses_16 = [], []
            with torch.no_grad():
                for ep_r in recent_eps:
                    T_r = ep_r.ep_len
                    z_r, _, _, _, _, _, _ = wm_ema.encode_sequence(
                        ep_r.obs[:T_r].unsqueeze(0).to(device),
                        ep_r.act[:T_r].unsqueeze(0).to(device),
                        ep_r.is_first[:T_r].unsqueeze(0).to(device),
                        compute_dynamics=False,
                    )
                    a_r = ep_r.act[:T_r].to(device)
                    n_win = T_r // 16
                    if n_win > 0:
                        z_w = z_r[0, : n_win * 16].view(n_win, 16, wm_ema.d_z)
                        a_w = a_r[: n_win * 16].view(n_win, 16, wm_ema.d_act)
                        mu_w, _ = wm_ema.infer_intent(z_w, a_w, torch.ones(n_win, 16, device=device))
                        am_w, _ = wm_ema.execute_dist(z_w, mu_w.unsqueeze(1).expand(-1, 16, -1))
                        t_mses_16.append(float((am_w - a_w).pow(2).mean().item()))
                        m_mses_16.append(float((a_w - a_w.mean(dim=1, keepdim=True)).pow(2).mean().item()))
            if t_mses_16:
                segmean_delta_l16 = float(np.mean(t_mses_16) - np.mean(m_mses_16))

        ood_mean = float("nan")
        if args.ood_eval_every > 0 and (it % args.ood_eval_every == 0 or it == args.iterations):
            if cfg.env_name.startswith("LunarLander"):
                env_ood = env_factory(wind_power_override=20.0)
                try:
                    ood_rets = [
                        rollout_graph_episode(
                            env_ood, wm_ema, best_el.graph, seed=77700 + k, device=device
                        ).ep_return
                        for k in range(args.ood_eval_seeds)
                    ]
                    ood_mean = float(np.mean(ood_rets))
                finally:
                    env_ood.close()

        stage2_results = [r for r in crn_results if r.advanced_to_stage2]
        iter_best = max(stage2_results, key=lambda r: r.mean_return) if stage2_results else crn_results[0]
        row = {
            "iter": it,
            "elapsed_s": round(time.time() - it_t0, 2),
            "iter_best_crn": round(iter_best.mean_return, 2),
            "iter_best_cvar02": round(iter_best.cvar(0.2), 2),
            "elite_best_crn": round(best_el.mean_return, 2),
            "elite_best_cvar02": round(best_el.cvar_02, 2),
            "ood_wind20": None if not math.isfinite(ood_mean) else round(ood_mean, 2),
            "oos_r": None if not math.isfinite(oos_r) else round(oos_r, 3),
            "ema_oos_r": round(ema_oos_r, 3),
            "alpha_q": round(alpha_q_blend, 3),
            "portfolio_div": round(portfolio_div, 3),
            "raw_kl_wm": round(wm_metrics_last.get("raw_kl_wm", 0.0), 2),
            "e_std": round(wm_metrics_last.get("e_std_mean", 0.0), 3),
            "l_idm1": round(wm_metrics_last.get("l_idm1", 0.0), 3),
            "l_epidm": round(wm_metrics_last.get("l_epidm", 0.0), 3),
            "l_coord": round(wm_metrics_last.get("l_coord", 0.0), 4),
            "nll_gain": round(wm_metrics_last.get("intent_nll_gain", 0.0), 3),
            "intent_sens": round(wm_metrics_last.get("intent_action_sens", 0.0), 3),
            "pi_state_sens": round(wm_metrics_last.get("pi_state_sens", 0.0), 4),
            "segmean_delta_L16": None if not math.isfinite(segmean_delta_l16) else round(segmean_delta_l16, 4),
            "ctx_sens": round(ctx_sens, 3),
            "eff_nodes": round(exec_diag["eff_active_nodes"], 2),
            "steps_per_sw": round(exec_diag["steps_per_switch"], 1),
            "logstd_wide": round(exec_diag["logstd_wide"], 3),
            "synced_elites": n_synced,
            "st_grad_norms": [round(g, 4) for g in st_grad_norms],
            "buf_eps": len(buf),
            "buf_trans": buf.total_transitions(),
            "ret_scale": round(cr_metrics_last.get("ret_scale", 1.0), 2),
        }
        history.append(row)
        sm16_str = "  nan " if row["segmean_delta_L16"] is None else f"{row['segmean_delta_L16']:+.3f}"
        print(
            f"it={it:3d} crn={row['iter_best_crn']:7.1f} cvar={row['iter_best_cvar02']:7.1f} "
            f"elite={row['elite_best_crn']:7.1f} oos_r={ema_oos_r:+.2f} aQ={alpha_q_blend:.2f} "
            f"kl={row['raw_kl_wm']:4.1f} nll_g={row['nll_gain']:+.2f} st_s={row['pi_state_sens']:.3f} "
            f"sm16={sm16_str} nodes={row['eff_nodes']:.1f} dt={row['elapsed_s']:.1f}s",
            flush=True,
        )

        if args.ckpt_every > 0 and (it % args.ckpt_every == 0):
            if args.save_ckpt:
                _save_full_checkpoint(it, args.save_ckpt)
            if args.summary_out:
                parent_s = os.path.dirname(os.path.abspath(args.summary_out))
                if parent_s:
                    os.makedirs(parent_s, exist_ok=True)
                tmp_s = args.summary_out + ".tmp"
                with open(tmp_s, "w") as f:
                    json.dump(_build_summary(), f, indent=2)
                os.replace(tmp_s, args.summary_out)

    summary = _build_summary()
    if args.summary_out:
        parent_s = os.path.dirname(os.path.abspath(args.summary_out))
        if parent_s:
            os.makedirs(parent_s, exist_ok=True)
        tmp_s = args.summary_out + ".tmp"
        with open(tmp_s, "w") as f:
            json.dump(summary, f, indent=2)
        os.replace(tmp_s, args.summary_out)
    if args.save_ckpt:
        final_it = history[-1]["iter"] if history else (start_iter - 1)
        _save_full_checkpoint(final_it, args.save_ckpt)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified World-Motor v1.1 + Strategy Graph + PopArt-TQC + Architect Trainer")
    p.add_argument("--env", type=str, default="LunarLanderContinuous-v3")
    p.add_argument("--enable-gust", action="store_true")
    p.add_argument("--max-episode-steps", type=int, default=None)

    # Core Ablation Switches (A1 - A5)
    p.add_argument("--mode", type=str, default="architect_polish", choices=["adam_only", "architect_only", "architect_polish"])
    p.add_argument("--blame-mode", type=str, default="decomposed", choices=["decomposed", "raw_td"])
    p.add_argument("--n-quant", type=int, default=16)
    p.add_argument("--wm-seg-lengths", type=str, default="1,2,4,8,16,32,64")
    p.add_argument("--use-beh-supervision", action=argparse.BooleanOptionalAction, default=True)

    # Dimensions (0 -> benchmark preset)
    p.add_argument("--d-h", type=int, default=0)
    p.add_argument("--n-w", type=int, default=0)
    p.add_argument("--k-w", type=int, default=0)
    p.add_argument("--d-z", type=int, default=0)
    p.add_argument("--d-u", type=int, default=0)
    p.add_argument("--m-max", type=int, default=0)
    p.add_argument("--d-c", type=int, default=96)
    p.add_argument("--d-a", type=int, default=128)
    p.add_argument("--arch-rounds", type=int, default=3)

    # Loop budgets
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--cold-start-episodes", type=int, default=20)
    p.add_argument("--wm-warmup-steps", type=int, default=60)
    p.add_argument("--wm-steps", type=int, default=20)
    p.add_argument("--wm-batch-size", type=int, default=32)
    p.add_argument("--wm-seq-len", type=int, default=64)
    p.add_argument("--critic-steps", type=int, default=25)
    p.add_argument("--critic-batch-size", type=int, default=32)
    p.add_argument("--arch-steps", type=int, default=10)
    p.add_argument("--n-opt", type=int, default=12)
    p.add_argument("--portfolio-size", type=int, default=8)
    p.add_argument("--n-contenders", type=int, default=4)
    p.add_argument("--n-stage1", type=int, default=2)
    p.add_argument("--n-stage2", type=int, default=6)
    p.add_argument("--explore-episodes", type=int, default=2)
    p.add_argument("--switch-episodes", type=int, default=2)
    p.add_argument("--switch-interval", type=int, default=40)
    p.add_argument("--buffer-episodes", type=int, default=800)
    p.add_argument("--elite-drift-thresh", type=float, default=2.5)
    p.add_argument("--ood-eval-every", type=int, default=5)
    p.add_argument("--ood-eval-seeds", type=int, default=4)

    # Optimization
    p.add_argument("--wm-lr", type=float, default=1e-3)
    p.add_argument("--wm-online-lr", type=float, default=3e-4)
    p.add_argument("--wm-tau-ema", type=float, default=0.995)
    p.add_argument("--critic-lr", type=float, default=1e-3)
    p.add_argument("--arch-lr", type=float, default=3e-4)
    p.add_argument("--adam-opt-lr", type=float, default=3e-2)

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--summary-out", type=str, default="")
    p.add_argument("--save-ckpt", type=str, default="")
    p.add_argument("--ckpt-every", type=int, default=0)
    p.add_argument("--resume-ckpt", type=str, default="")
    return p


if __name__ == "__main__":
    run_training(build_parser().parse_args())
