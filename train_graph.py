#!/usr/bin/env python3
"""Strategy Critic v4.0 Trainer: MoP-JEPA + Imagined REINFORCE + Parallel Thompson Pool.

Unifies v4.0 architecture:
  - 64-d continuous LayerNorm MoP-JEPA WorldModel with full EMA belief frontend (enc/gru/m_proj)
    and TC-SVReg + EP-IDM grounding.
  - Stochastic modular StrategyGraph (M=64, top_k=4) trained via DreamerV3 Imagined REINFORCE +
    entropy (default; `--actor-grad fog` 1-flag ablation preserved).
  - Hybrid 75% imagined (over diverse top-4 archive + live_actor pool) + 25% real TD(lambda) critic.
  - Staleness-decayed diverse TopKArchive (K=16, age_decay=0.85, empirical-Bayes shrunk ranking).
  - Standalone StrategyReturnPrior + calibrated Bayesian Thompson batch allocation across 48-candidate
    pool + seed-free chunked NumPy-IPC parallel rollout workers.
  - Full bit-exact `--ckpt-every` / `--save-ckpt` / `--resume-ckpt` checkpointing.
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
    get_benchmark_config,
    make_stoch_env,
    rollout_random_episode,
)
from rollout_workers import (
    ParallelRolloutPool,
    get_env_rng_state,
    run_single_episode,
    seed_env_rng_once,
    set_env_rng_state,
)
from strategy_architect import (
    StrategyArchitect,
    build_imagined_trace_and_blame,
    compute_architect_j_imag_loss,
    generate_architect_candidates,
)
from strategy_critic import (
    LiveGraphActor,
    PriorReplayBuffer,
    StrategyReturnPrior,
    ValueEnsembleCritic,
    compute_imagination_objective,
    compute_imagined_value_critic_loss,
    compute_lambda_returns,
    compute_value_critic_loss,
    extract_strategy_features,
    optimize_graphs_adam,
    soft_update_target,
    thompson_allocate_batch,
)
from strategy_graph import StrategyGraph, mutate_graph_node_subset
from world_motor import WorldModel, compute_world_model_loss, evaluate_wm_diagnostics


@dataclass
class ArchiveEntry:
    policy_id: int
    graph: StrategyGraph
    source: str
    iteration: int
    last_eval_iter: int = 0
    returns: list[float] = field(default_factory=list)
    episodes: list[EpisodeRecord] = field(default_factory=list)
    occ: torch.Tensor | None = None

    @property
    def mean_return(self) -> float:
        return float(np.mean(self.returns)) if self.returns else -1e9

    def record_episode(
        self,
        ep: EpisodeRecord,
        *,
        occ: torch.Tensor | None = None,
        iteration: int | None = None,
        window: int = 8,
        max_episodes: int = 6,
    ) -> None:
        self.returns = (self.returns + [float(ep.ep_return)])[-window:]
        self.episodes = (self.episodes + [ep])[-max_episodes:]
        if iteration is not None:
            self.last_eval_iter = int(iteration)
        if occ is not None:
            occ_c = occ.detach().float().cpu()
            self.occ = occ_c if self.occ is None else (0.7 * self.occ + 0.3 * occ_c)

    def to_dict(self) -> dict:
        return {
            "policy_id": int(self.policy_id),
            "graph": self.graph.state_dict(),
            "source": str(self.source),
            "iteration": int(self.iteration),
            "last_eval_iter": int(self.last_eval_iter),
            "returns": list(self.returns),
            "episodes": list(self.episodes),
            "occ": self.occ.detach().float().cpu() if self.occ is not None else None,
        }

    @staticmethod
    def from_dict(d: dict) -> "ArchiveEntry":
        occ_v = d.get("occ", None)
        return ArchiveEntry(
            policy_id=int(d["policy_id"]),
            graph=StrategyGraph.from_state_dict(d["graph"], device="cpu"),
            source=str(d["source"]),
            iteration=int(d["iteration"]),
            last_eval_iter=int(d.get("last_eval_iter", d["iteration"])),
            returns=[float(x) for x in d["returns"]],
            episodes=list(d["episodes"]),
            occ=occ_v.float().cpu() if occ_v is not None else None,
        )


class TopKArchive:
    """Top-K Diverse Elite Archive (K=16 default) with smooth staleness decay & empirical-Bayes ranking."""

    def __init__(
        self,
        max_size: int = 16,
        *,
        n_min_crown: int = 4,
        eval_window: int = 8,
        max_episodes: int = 6,
        age_decay: float = 0.85,
    ):
        self.max_size = max(1, int(max_size))
        self.n_min_crown = max(1, int(n_min_crown))
        self.eval_window = max(1, int(eval_window))
        self.max_episodes = max(1, int(max_episodes))
        self.age_decay = float(np.clip(age_decay, 0.1, 1.0))
        self.entries: list[ArchiveEntry] = []

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, policy_id: int) -> ArchiveEntry | None:
        for e in self.entries:
            if e.policy_id == policy_id:
                return e
        return None

    def effective_n(self, e: ArchiveEntry, cur_iter: int | None = None) -> float:
        n = float(len(e.returns))
        if cur_iter is None or self.age_decay >= 1.0:
            return n
        stale = max(0, int(cur_iter) - int(e.last_eval_iter))
        return n * (self.age_decay ** stale)

    def shrunk_mean(self, e: ArchiveEntry, cur_iter: int | None = None, mu_buf: float | None = None) -> float:
        if mu_buf is None or not math.isfinite(mu_buf):
            return float(e.mean_return)
        n_eff = self.effective_n(e, cur_iter)
        return float((float(mu_buf) + n_eff * float(e.mean_return)) / (1.0 + n_eff))

    def best(self, cur_iter: int | None = None, mu_buf: float | None = None) -> ArchiveEntry | None:
        if not self.entries:
            return None
        min_fresh = min(float(self.n_min_crown), 2.0)
        mature = [
            e for e in self.entries
            if len(e.returns) >= self.n_min_crown and self.effective_n(e, cur_iter) >= min_fresh
        ]
        if mature:
            return max(mature, key=lambda e: e.mean_return)
        semi = [
            e for e in self.entries
            if len(e.returns) >= 2 and self.effective_n(e, cur_iter) >= 1.25
        ]
        if semi:
            return max(semi, key=lambda e: self.shrunk_mean(e, cur_iter, mu_buf))
        return max(self.entries, key=lambda e: self.shrunk_mean(e, cur_iter, mu_buf))

    def top_k(self, k: int, *, cur_iter: int | None = None, mu_buf: float | None = None) -> list[ArchiveEntry]:
        if not self.entries:
            return []
        ranked = sorted(self.entries, key=lambda e: self.shrunk_mean(e, cur_iter, mu_buf), reverse=True)
        return ranked[: max(1, int(k))]

    def upsert(self, entry: ArchiveEntry) -> None:
        for i, e in enumerate(self.entries):
            if e.policy_id == entry.policy_id:
                self.entries[i] = entry
                return
        self.entries.append(entry)

    def prune(self, cur_iter: int | None = None, mu_buf: float | None = None) -> None:
        if not self.entries:
            return
        crowned = self.best(cur_iter=cur_iter, mu_buf=mu_buf)
        others = [e for e in self.entries if e is not crowned]
        others.sort(key=lambda e: self.shrunk_mean(e, cur_iter, mu_buf), reverse=True)
        kept = ([crowned] if crowned is not None else []) + others[: max(0, self.max_size - 1)]
        self.entries = kept[: self.max_size]

    def within_policy_std(self, sigma_buf: float) -> float:
        stds = [float(np.std(e.returns, ddof=1)) for e in self.entries if len(e.returns) >= 2]
        return float(np.median(stds)) / max(sigma_buf, 1e-3) if stds else 0.5

    def state_dict(self) -> dict:
        return {
            "max_size": self.max_size,
            "n_min_crown": self.n_min_crown,
            "eval_window": self.eval_window,
            "max_episodes": self.max_episodes,
            "age_decay": self.age_decay,
            "entries": [e.to_dict() for e in self.entries],
        }

    def load_state_dict(self, d: dict) -> None:
        self.max_size = int(d["max_size"])
        self.n_min_crown = int(d["n_min_crown"])
        self.eval_window = int(d["eval_window"])
        self.max_episodes = int(d["max_episodes"])
        self.age_decay = float(d.get("age_decay", 0.85))
        self.entries = [ArchiveEntry.from_dict(e) for e in d["entries"]]


def buffer_return_stats(buf: StratifiedEpisodeBuffer) -> tuple[float, float]:
    rets = np.asarray([e.ep_return for e in buf.all_episodes()], dtype=np.float64)
    if len(rets) == 0:
        return 0.0, 1.0
    mu = float(rets.mean())
    sd = max(float(rets.std()), 1.0) if len(rets) > 1 else 1.0
    return mu, sd


def compute_iqm(vals: list[float] | np.ndarray) -> float:
    a = np.sort(np.asarray(vals, dtype=np.float64))
    n = len(a)
    if n == 0:
        return 0.0
    lo, hi = int(math.floor(0.25 * n)), int(math.ceil(0.75 * n))
    return float(a[lo:hi].mean()) if hi > lo else float(a.mean())


def summarize_eval_returns(rets: list[float], *, success_threshold: float = 100.0) -> dict:
    a = np.asarray(rets, dtype=np.float64)
    n = len(a)
    se = float(a.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {
        "iqm": round(compute_iqm(a), 2), "mean": round(float(a.mean()), 2) if n else 0.0,
        "se": round(se, 2), "land_rate": round(float((a >= success_threshold).mean()), 3) if n else 0.0,
        "n_land": int((a >= success_threshold).sum()) if n else 0, "n_seeds": int(n),
    }


@torch.no_grad()
def sample_imagination_starts(
    buf: StratifiedEpisodeBuffer, wm: WorldModel, seed_graphs: StrategyGraph,
    *, m_start: int = 32, tail_frac: float = 0.15, tau_r: float = 0.2, device: torch.device | str = "cpu",
):
    B = seed_graphs.batch_size
    seq = buf.sample_sequences(m_start, 6, device=device, tail_frac=tail_frac)
    z_seq, h_seq, e_seq, _ = wm.encode_sequence(seq.obs, seq.act, seq.is_first, use_ema=True)
    t_idx = 4
    e_s = e_seq[:, t_idx].unsqueeze(0).expand(B, -1, -1).contiguous()
    h_s = h_seq[:, t_idx].unsqueeze(0).expand(B, -1, -1).contiguous()
    z_s = z_seq[:, t_idx].unsqueeze(0).expand(B, -1, -1).contiguous()
    z_warm = z_seq[:, :t_idx].unsqueeze(0).expand(B, -1, -1, -1).reshape(B * m_start, t_idx, wm.d_z)
    f_warm = seq.is_first[:, :t_idx].unsqueeze(0).expand(B, -1, -1).reshape(B * m_start, t_idx)
    _, p_warm, s_warm = seed_graphs.repeat_interleave(m_start).route_sequence(z_warm, is_first=f_warm, tau_r=tau_r)
    keep_s = (1.0 - seq.is_first[:, t_idx]).view(1, m_start, 1)
    p_s = (p_warm[:, -1].view(B, m_start, seed_graphs.m_max) * keep_s).contiguous()
    s_s = (
        (s_warm[:, -1].view(B, m_start, seed_graphs.d_s) * keep_s).contiguous()
        if seed_graphs.d_s > 0
        else s_warm[:, -1].view(B, m_start, 0).contiguous()
    )
    return e_s, h_s, z_s, p_s, s_s


@torch.no_grad()
def build_rollout_frames_and_blame(
    wm: WorldModel, critic: ValueEnsembleCritic, target_critic: ValueEnsembleCritic,
    graphs: StrategyGraph, episodes: list[EpisodeRecord],
    *, max_len: int = 64, gamma: float = 0.99, lam: float = 0.95, tau_r: float = 0.2, device: torch.device | str = "cpu",
):
    B, M = len(episodes), graphs.m_max
    T = max(1, min(max_len, max(ep.ep_len for ep in episodes)))
    frames = torch.zeros(B, T, wm.d_z + wm.d_act + 2, device=device)
    mask = torch.zeros(B, T, device=device)
    occ = torch.zeros(B, M, device=device)
    node_blame = torch.zeros(B, M, device=device)
    edge_blame = torch.zeros(B, M, M, device=device)
    ret_s = critic.ret_scale.clamp(min=1.0)
    for i, ep in enumerate(episodes):
        L = min(T, ep.ep_len)
        z_all, _, _, _ = wm.encode_sequence(
            ep.obs[: L + 1].to(device).unsqueeze(0), ep.act[: L + 1].to(device).unsqueeze(0),
            ep.is_first[: L + 1].to(device).unsqueeze(0), use_ema=True,
        )
        z_cur = z_all[:, :L]
        _, p_seq, _ = graphs.slice_single(i).route_sequence(z_cur, is_first=ep.is_first[:L].to(device).unsqueeze(0), tau_r=tau_r)
        v_tgt = target_critic.v_mean(z_all)
        g_lam = compute_lambda_returns(ep.rew[:L].to(device).unsqueeze(0), ep.cont[:L].to(device).unsqueeze(0), v_tgt[:, 1:], gamma=gamma, lam=lam)
        adv = g_lam[0] - critic.v_mean(z_cur)[0]
        frames[i, :L] = torch.cat([
            z_cur[0], ep.act[:L].to(device),
            (ep.rew[:L].to(device) / ret_s).clamp(-5.0, 5.0).unsqueeze(-1),
            (adv / ret_s).clamp(-5.0, 5.0).unsqueeze(-1),
        ], dim=-1)
        mask[i, :L] = 1.0
        p_ep = p_seq[0]
        p_prev = torch.cat([torch.zeros(1, M, device=device), p_ep[:-1]], dim=0)
        occ[i] = p_ep.mean(dim=0)
        node_blame[i] = (p_ep * adv.unsqueeze(-1)).sum(dim=0) / (p_ep.sum(dim=0) + 1e-6)
        edge_blame[i] = torch.einsum("ti,tj,t->ij", p_prev, p_ep, adv) / (torch.einsum("ti,tj->ij", p_prev, p_ep) + 1e-6)
    return frames, mask, {"occ": occ, "node_blame": node_blame, "edge_blame": edge_blame}


def run_training(args: argparse.Namespace) -> dict:
    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    np_rng = np.random.default_rng(args.seed + 1337)

    cfg = get_benchmark_config(args.env)
    device = torch.device(args.device)
    m_max, top_k = int(args.m_max), max(1, min(int(args.m_max), int(args.top_k)))
    success_threshold = 200.0 if cfg.env_name.startswith("BipedalWalker") else 100.0
    step_milestones = sorted(int(x.strip()) for x in args.eval_step_milestones.split(",") if x.strip())

    env_cfg = dict(
        env_name=cfg.env_name, enable_wind=cfg.enable_wind, wind_power=cfg.wind_power,
        turbulence_power=cfg.turbulence_power, enable_gust=args.enable_gust, max_episode_steps=args.max_episode_steps,
    )
    wm_cfg = dict(
        d_obs=cfg.d_obs, d_act=cfg.d_act, d_e=args.d_e, d_m=args.d_m, d_h=args.d_h,
        n_modes=args.n_modes, rew_bins=args.rew_bins,
    )

    wm = WorldModel(**wm_cfg).to(device)
    critic = ValueEnsembleCritic(wm.d_z, d_hid=args.d_c, n_ens=args.n_ens, num_bins=args.val_bins).to(device)
    target_critic = critic.make_target_copy()
    return_prior = StrategyReturnPrior().to(device)
    prior_buf = PriorReplayBuffer(max_size=args.prior_buffer_size)

    is_arch_only = args.mode == "architect_only"
    architect: StrategyArchitect | None = None
    opt_arch: torch.optim.Optimizer | None = None
    if is_arch_only:
        architect = StrategyArchitect(
            wm.d_z, cfg.d_act, m_max, edge_rank=args.edge_rank, node_mlp_rank=args.node_mlp_rank,
            d_s=args.d_s, d_model=args.d_a, k_ctx=args.arch_k_ctx, k_edit=args.arch_k_edit,
        ).to(device)
        opt_arch = torch.optim.Adam(architect.parameters(), lr=args.arch_j_lr)

    opt_wm = torch.optim.Adam(wm.trainable_parameters(), lr=args.wm_lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)
    opt_prior = torch.optim.Adam(return_prior.trainable_parameters(), lr=args.prior_lr)

    buf = StratifiedEpisodeBuffer(max_episodes=args.buffer_episodes, seed=args.seed)
    archive = TopKArchive(
        max_size=args.max_elites,
        n_min_crown=args.n_min_crown,
        eval_window=args.eval_window,
        age_decay=args.archive_age_decay,
    )

    def _new_random_graph() -> StrategyGraph:
        return StrategyGraph.random_init(
            1, m_max, wm.d_z, cfg.d_act, top_k=top_k, edge_rank=args.edge_rank,
            node_mlp_rank=args.node_mlp_rank, d_s=args.d_s, device=device,
        )

    live_actor: LiveGraphActor | None = None
    if not is_arch_only:
        live_actor = LiveGraphActor(_new_random_graph(), lr=args.live_lr)

    env_train = make_stoch_env(**env_cfg)
    seed_env_rng_once(env_train, args.seed * 10007 + 17)
    rollout_pool = ParallelRolloutPool(
        env_cfg, wm_cfg, num_workers=args.num_workers, base_seed=args.seed * 10007,
        local_env=env_train if args.num_workers <= 1 else None,
    )

    next_policy_id, total_env_steps, next_milestone_idx, new_steps_prev = 1, 0, 0, 0
    start_iter = 1
    history, milestones = [], []

    def _run_external_eval(eval_graph: StrategyGraph, cur_iter: int, milestone_steps: int | None = None) -> dict:
        py_st, np_st, th_st = random.getstate(), np.random.get_state(), torch.get_rng_state()
        try:
            torch.manual_seed(1234567 + int(cur_iter))
            env_id = make_stoch_env(**env_cfg)
            try:
                id_res = [
                    run_single_episode(env_id, wm, eval_graph, seed=88800 + k, deterministic=True, device=device)
                    for k in range(args.eval_seeds)
                ]
                id_stats = summarize_eval_returns([r[0].ep_return for r in id_res], success_threshold=success_threshold)
                eff_n = round(float(np.mean([r[1] for r in id_res])), 2)
                act_s = round(float(np.mean([r[2] for r in id_res])), 2)
            finally:
                env_id.close()

            ood_stats = None
            if cfg.env_name.startswith("LunarLander"):
                ood_cfg = dict(env_cfg, wind_power=20.0)
                env_ood = make_stoch_env(**ood_cfg)
                try:
                    ood_res = [
                        run_single_episode(env_ood, wm, eval_graph, seed=77700 + k, deterministic=True, device=device)
                        for k in range(args.eval_seeds)
                    ]
                    ood_stats = summarize_eval_returns([r[0].ep_return for r in ood_res], success_threshold=success_threshold)
                finally:
                    env_ood.close()

            wm_diag = evaluate_wm_diagnostics(wm, buf.recent[-40:], horizon=args.wm_train_horizon, device=device)
            return {
                "iter": cur_iter, "env_steps": total_env_steps, "milestone_steps": milestone_steps,
                "id15": id_stats, "ood20": ood_stats, "eff_nodes": eff_n, "active_slots": act_s, **wm_diag,
            }
        finally:
            random.setstate(py_st)
            np.random.set_state(np_st)
            torch.set_rng_state(th_st)

    def _build_summary() -> dict:
        last3 = milestones[-3:] if milestones else []
        last3_id = round(float(np.mean([m["id15"]["iqm"] for m in last3])), 2) if last3 else None
        last3_land = round(float(np.mean([m["id15"]["land_rate"] for m in last3])), 3) if last3 else None
        last3_ood = (
            round(float(np.mean([m["ood20"]["iqm"] for m in last3 if m.get("ood20") is not None])), 2)
            if last3 and any(m.get("ood20") is not None for m in last3)
            else None
        )
        last_it = history[-1]["iter"] if history else None
        mu_b_sum, _ = buffer_return_stats(buf)
        best_e = archive.best(cur_iter=last_it, mu_buf=mu_b_sum)
        return {
            "version": "v4.0",
            "config": vars(args),
            "total_elapsed_s": round(time.time() - t_start, 2),
            "total_env_steps": total_env_steps,
            "best_elite_return": round(best_e.mean_return, 2) if best_e is not None else None,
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
            "version": "v4.0",
            "iter": int(cur_iter),
            "args": vars(args),
            "wm": wm.state_dict(),
            "critic": critic.state_dict(),
            "target_critic": target_critic.state_dict(),
            "return_prior": return_prior.state_dict(),
            "opt_prior": opt_prior.state_dict(),
            "prior_buf": prior_buf.state_dict(),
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
            "archive": archive.state_dict(),
            "next_policy_id": next_policy_id,
            "total_env_steps": total_env_steps,
            "new_steps_prev": new_steps_prev,
            "next_milestone_idx": next_milestone_idx,
            "milestones": list(milestones),
            "history": list(history),
            "py_rng_state": random.getstate(),
            "np_rng_state": np.random.get_state(),
            "np_gen_state": np_rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
            "env_rng_state": get_env_rng_state(env_train),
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

    try:
        if args.resume_ckpt and os.path.exists(args.resume_ckpt):
            ck = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
            wm.load_state_dict(ck["wm"])
            critic.load_state_dict(ck["critic"])
            target_critic.load_state_dict(ck["target_critic"])
            return_prior.load_state_dict(ck["return_prior"])
            opt_prior.load_state_dict(ck["opt_prior"])
            prior_buf.load_state_dict(ck["prior_buf"])
            if architect is not None and ck.get("architect") is not None:
                architect.load_state_dict(ck["architect"])
            if opt_arch is not None and ck.get("opt_arch") is not None:
                opt_arch.load_state_dict(ck["opt_arch"])
            if live_actor is not None and ck.get("live_actor") is not None:
                live_actor.load_state_dict(ck["live_actor"], device=device)
            opt_wm.load_state_dict(ck["opt_wm"])
            opt_critic.load_state_dict(ck["opt_critic"])
            buf.recent = list(ck["buf"]["recent"])
            buf.archive = list(ck["buf"]["archive"])
            buf.total_added = int(ck["buf"]["total_added"])
            buf._rng.setstate(ck["buf"]["rng_state"])
            archive.load_state_dict(ck["archive"])
            next_policy_id = int(ck["next_policy_id"])
            total_env_steps = int(ck["total_env_steps"])
            new_steps_prev = int(ck["new_steps_prev"])
            next_milestone_idx = int(ck["next_milestone_idx"])
            milestones = list(ck["milestones"])
            history = list(ck["history"])
            start_iter = int(ck["iter"]) + 1
            random.setstate(ck["py_rng_state"])
            np.random.set_state(ck["np_rng_state"])
            np_rng.bit_generator.state = ck["np_gen_state"]
            torch.set_rng_state(ck["torch_rng_state"].cpu())
            set_env_rng_state(env_train, ck.get("env_rng_state"))
            print(
                f"[v4.0 resume] ckpt={args.resume_ckpt} from_iter={start_iter - 1} steps={total_env_steps} "
                f"archive={len(archive)} prior_buf={len(prior_buf)} scal={math.sqrt(float(return_prior.sigma_cal_sq.item())):.2f}",
                flush=True,
            )
        else:
            # Cold-start random buffer (unseeded) + WM & Critic warmup
            env_cold = make_stoch_env(**env_cfg)
            seed_env_rng_once(env_cold, args.seed * 7919 + 3)
            try:
                for _ in range(args.cold_start_episodes):
                    ep = rollout_random_episode(env_cold, seed=None, iteration=0, mode="mixed")
                    buf.add_episode(ep)
                    total_env_steps += ep.ep_len
            finally:
                env_cold.close()
            new_steps_prev = total_env_steps

            wm.train()
            for _ in range(args.wm_warmup_steps):
                b_w = buf.sample_sequences(args.wm_batch_size, args.wm_seq_len, device=device, tail_frac=0.25, gamma=cfg.gamma)
                opt_wm.zero_grad()
                lw, _ = compute_world_model_loss(
                    wm, b_w, train_horizon=args.wm_train_horizon, l_coord_weight=args.l_coord_weight,
                    lambda_idm=args.lambda_idm, lambda_svreg=args.lambda_svreg, lambda_val_aux=args.lambda_val_aux,
                )
                lw.backward()
                torch.nn.utils.clip_grad_norm_(wm.trainable_parameters(), 10.0)
                opt_wm.step()
                wm.sync_ema(tau=args.wm_ema_tau)
            wm.hard_sync_ema()

            wm.eval()
            critic.train()
            for _ in range(args.critic_warmup_steps):
                b_c = buf.sample_sequences(args.critic_batch_size, args.critic_seq_len, device=device, recent_prob=0.7, tail_frac=0.25, gamma=cfg.gamma)
                with torch.no_grad():
                    z_c, _, _, _ = wm.encode_sequence(b_c.obs, b_c.act, b_c.is_first, use_ema=True)
                lv, g_lam_v, _ = compute_value_critic_loss(
                    critic, target_critic, z_c, b_c.rew, b_c.cont, b_c.is_first,
                    gamma=cfg.gamma, lam=args.td_lambda, m_dropout=0.5, d_e=wm.d_e,
                )
                opt_critic.zero_grad()
                lv.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                opt_critic.step()
                soft_update_target(critic, target_critic, tau=args.critic_tau)
                critic.update_ret_scale(g_lam_v, sync_target=target_critic)
            target_critic.load_state_dict(critic.state_dict())

            n_graph_params = (live_actor.graph() if live_actor is not None else _new_random_graph()).num_parameters()
            print(
                f"[v4.0 init] env={cfg.env_name} mode={args.mode} actor_grad={args.actor_grad} "
                f"M={m_max} top_k={top_k} graph_params={n_graph_params} d_e={wm.d_e} d_m={wm.d_m} K_modes={wm.n_modes} "
                f"H_wm={args.wm_train_horizon} H_imag={args.imag_horizon} ema_tau={args.wm_ema_tau} "
                f"l_coord={args.l_coord_weight} lam_idm={args.lambda_idm} lam_svreg={args.lambda_svreg} lam_cons={args.lambda_cons} "
                f"pool={args.pool_size} eps/it={args.episodes_per_iter} workers={args.num_workers} "
                f"K_arch={args.max_elites}(age_dec={args.archive_age_decay},win={args.eval_window}) "
                f"ret_scale={float(critic.ret_scale.item()):.1f} cold_eps={len(buf)} steps={total_env_steps}",
                flush=True,
            )

        def _sample_starts(g_batch: StrategyGraph, m_override: int | None = None):
            return sample_imagination_starts(
                buf, wm, g_batch, m_start=(args.m_start if m_override is None else int(m_override)),
                tail_frac=0.15, device=device,
            )

        def _sample_cons():
            b_cs = buf.sample_sequences(
                16, 32, device=device, recent_only=True, tail_frac=0.25,
                top_quartile_prob=0.5, top_pool_frac=0.10, gamma=cfg.gamma,
            )
            with torch.no_grad():
                z_cs, _, _, _ = wm.encode_sequence(b_cs.obs, b_cs.act, b_cs.is_first, use_ema=True)
            p85 = buf.buffer_percentile_return(0.85)
            return z_cs, b_cs.act, b_cs.rew, b_cs.cont, b_cs.is_first, b_cs.is_valid_act, b_cs.ep_ret, p85

        def _sample_peer_batch(n_peers: int) -> tuple[StrategyGraph | None, torch.Tensor | None]:
            if len(archive.entries) < 2:
                return None, None
            chosen = [random.choice(archive.entries) for _ in range(n_peers)]
            g_peer = StrategyGraph.cat([e.graph for e in chosen]).to(device)
            if all(e.occ is not None for e in chosen):
                occ_peer = torch.stack([e.occ for e in chosen], dim=0).to(device)  # type: ignore[arg-type]
            else:
                occ_peer = None
            return g_peer, occ_peer

        for it in range(start_iter, args.iterations + 1):
            it_t0 = time.time()

            # Step-proportional UTD scaling (constant replay ratio across pool sizes)
            wm_steps_it = int(np.clip(new_steps_prev // 40, args.wm_steps, 240))
            cr_steps_it = int(np.clip(new_steps_prev // 20, args.critic_steps, 480))
            ar_steps_it = int(np.clip(new_steps_prev // 60, args.arch_j_steps, 64))

            # 1. Train MoP-JEPA WorldModel
            wm.train()
            target_critic.eval()
            wm_m: dict[str, float] = {}
            for _ in range(wm_steps_it):
                b_w = buf.sample_sequences(args.wm_batch_size, args.wm_seq_len, device=device, tail_frac=0.25, gamma=cfg.gamma)
                opt_wm.zero_grad()
                lw, wm_m = compute_world_model_loss(
                    wm, b_w, train_horizon=args.wm_train_horizon, l_coord_weight=args.l_coord_weight,
                    lambda_idm=args.lambda_idm, lambda_svreg=args.lambda_svreg, lambda_val_aux=args.lambda_val_aux,
                )
                lw.backward()
                torch.nn.utils.clip_grad_norm_(wm.trainable_parameters(), 10.0)
                opt_wm.step()
                wm.sync_ema(tau=args.wm_ema_tau)

            # 2. Train ValueEnsembleCritic (75% on-policy imagined over diverse top-4 pool + 25% real TD(lambda))
            wm.eval()
            critic.train()
            cr_m: dict[str, float] = {}
            mu_buf_c, _ = buffer_return_stats(buf)
            top_arch = archive.top_k(4, cur_iter=it, mu_buf=mu_buf_c)
            pi_eval_pool: list[StrategyGraph] = [e.graph.to(device) for e in top_arch]
            if live_actor is not None and not is_arch_only:
                pi_eval_pool.append(live_actor.graph())
            if not pi_eval_pool:
                pi_eval_pool.append(_new_random_graph())
            for step_c in range(cr_steps_it):
                if (step_c % 4 != 0) and len(buf) >= 8:
                    pi_step = random.choice(pi_eval_pool)
                    e_s, h_s, z_s, p_s, s_s = sample_imagination_starts(buf, wm, pi_step, m_start=args.critic_batch_size, device=device)
                    lv, g_lam_v, cr_m = compute_imagined_value_critic_loss(
                        wm, critic, target_critic, pi_step, e_s, h_s, z_s, p_s, s_s,
                        horizon=10, gamma=cfg.gamma, lam=args.td_lambda, m_dropout=0.5,
                    )
                else:
                    b_c = buf.sample_sequences(args.critic_batch_size, args.critic_seq_len, device=device, recent_prob=0.7, tail_frac=0.25, gamma=cfg.gamma)
                    with torch.no_grad():
                        z_c, _, _, _ = wm.encode_sequence(b_c.obs, b_c.act, b_c.is_first, use_ema=True)
                    lv, g_lam_v, cr_m = compute_value_critic_loss(
                        critic, target_critic, z_c, b_c.rew, b_c.cont, b_c.is_first,
                        gamma=cfg.gamma, lam=args.td_lambda, m_dropout=0.5, d_e=wm.d_e,
                    )
                    critic.update_ret_scale(g_lam_v, sync_target=target_critic)
                opt_critic.zero_grad()
                lv.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                opt_critic.step()
                soft_update_target(critic, target_critic, tau=args.critic_tau)

            # 3. Train Brief-Conditioned StrategyArchitect (if architect_only)
            critic.eval()
            arch_m: dict[str, float] = {}
            if is_arch_only and architect is not None and opt_arch is not None:
                architect.train()
                for _ in range(ar_steps_it):
                    b_p = 2
                    p_gs, p_eps = [], []
                    for bi in range(b_p):
                        if archive.entries and (bi == 0 or random.random() < 0.75):
                            el = random.choice(archive.entries)
                            p_gs.append(el.graph.to(device))
                            p_eps.append(random.choice(el.episodes) if el.episodes else None)
                        else:
                            p_gs.append(_new_random_graph())
                            p_eps.append(None)
                    g_par = StrategyGraph.cat(p_gs)
                    peer_b, peer_occ_b = _sample_peer_batch(b_p)
                    e_sa, h_sa, z_sa, p_sa, s_sa = _sample_starts(g_par)
                    flist, mlist, blist = [], [], []
                    for bi in range(b_p):
                        if p_eps[bi] is not None:
                            fb, mb, blb = build_rollout_frames_and_blame(
                                wm, critic, target_critic, g_par.slice_single(bi), [p_eps[bi]],
                                gamma=cfg.gamma, lam=args.td_lambda, device=device,
                            )
                        else:
                            fb, mb, blb = build_imagined_trace_and_blame(
                                wm, critic, g_par.slice_single(bi),
                                e_sa[bi : bi + 1], h_sa[bi : bi + 1], z_sa[bi : bi + 1],
                                p_sa[bi : bi + 1], s_sa[bi : bi + 1],
                                gamma=cfg.gamma, lam=args.td_lambda,
                            )
                        flist.append(fb)
                        mlist.append(mb)
                        blist.append(blb)
                    t_max = max(f.shape[1] for f in flist)
                    fr_b = torch.zeros(b_p, t_max, flist[0].shape[-1], device=device)
                    fm_b = torch.zeros(b_p, t_max, device=device)
                    for bi, (ft, mt) in enumerate(zip(flist, mlist)):
                        fr_b[bi, : ft.shape[1]], fm_b[bi, : ft.shape[1]] = ft[0], mt[0]
                    bl_b = {k: torch.cat([b[k] for b in blist], dim=0) for k in ("occ", "node_blame", "edge_blame")}
                    opt_arch.zero_grad()
                    l_ar, arch_m = compute_architect_j_imag_loss(
                        architect, wm, critic, target_critic, g_par, fr_b, fm_b, bl_b,
                        e_sa, h_sa, z_sa, p_sa, s_sa, peer_G=peer_b, peer_occ=peer_occ_b,
                        cons_batch=_sample_cons() if args.lambda_cons > 0.0 else None,
                        lambda_cons=args.lambda_cons, n_drafts=3, n_rounds=2, horizon=args.imag_horizon,
                        gamma=cfg.gamma, lam=args.td_lambda, actor_grad=args.actor_grad, eta_ent=args.eta_ent,
                    )
                    l_ar.backward()
                    torch.nn.utils.clip_grad_norm_(architect.parameters(), 1.0)
                    opt_arch.step()

            # 4. Build Unified Strategy Pool (Archive + Tier-0 Probes + Refined Candidates)
            pool_entries: list[ArchiveEntry] = list(archive.entries)
            pool_briefs: list[float] = [0.0] * len(pool_entries)

            n_t0 = max(2, args.pool_size // 4) if args.pool_size >= 4 else 1
            n_ref = max(2, args.pool_size - n_t0)
            pool_m_start = min(args.m_start, args.pool_m_start)

            for ti in range(n_t0):
                if archive.entries and (ti % 2 == 1):
                    g_t0 = mutate_graph_node_subset(random.choice(archive.entries).graph.to(device), sigma0=0.25)
                    src = "t0_mut"
                else:
                    g_t0 = _new_random_graph()
                    src = "t0_rand"
                pool_entries.append(ArchiveEntry(next_policy_id, g_t0.to("cpu"), src, it, last_eval_iter=it))
                pool_briefs.append(0.0)
                next_policy_id += 1

            live_m: dict[str, float] = {}
            if is_arch_only and architect is not None:
                n_gp = max(1, int(math.ceil(n_ref / 3.0)))
                gp_list = [
                    archive.entries[i % len(archive.entries)].graph.to(device)
                    if (archive.entries and (i < max(1, n_gp - 1)))
                    else _new_random_graph()
                    for i in range(n_gp)
                ]
                g_gp = StrategyGraph.cat(gp_list)
                peer_g, peer_occ_g = _sample_peer_batch(n_gp)
                e_g, h_g, z_g, p_g, s_g = _sample_starts(g_gp, m_override=pool_m_start)
                fr_g, fm_g, bl_g = build_imagined_trace_and_blame(wm, critic, g_gp, e_g, h_g, z_g, p_g, s_g, gamma=cfg.gamma, lam=args.td_lambda)
                gen_g, gen_b = generate_architect_candidates(
                    architect, wm, critic, g_gp, fr_g, fm_g, bl_g, e_g, h_g, z_g, p_g, s_g,
                    peer_G=peer_g, peer_occ=peer_occ_g, n_drafts=3, n_rounds=2, horizon=args.imag_horizon,
                    gamma=cfg.gamma, lam=args.td_lambda,
                )
                take_n = min(n_ref, gen_g.batch_size)
                for i in range(take_n):
                    pool_entries.append(ArchiveEntry(next_policy_id, gen_g.slice_single(i).to("cpu"), "arch", it, last_eval_iter=it))
                    pool_briefs.append(float(gen_b[i].item()))
                    next_policy_id += 1
            else:
                # Persistent live_actor (J_imag + L_cons) + fast multi-depth Adam pool (pure J_imag, T in {4, 12, 24})
                assert live_actor is not None
                live_m = live_actor.update(
                    wm, critic, target_critic, _sample_starts,
                    cons_sampler=_sample_cons if args.lambda_cons > 0.0 else None,
                    n_steps=args.n_opt, gamma=cfg.gamma, lam=args.td_lambda,
                    horizon=args.imag_horizon, beta_unc=0.25,
                    lambda_cons=args.lambda_cons, actor_grad=args.actor_grad, eta_ent=args.eta_ent,
                )
                pool_entries.append(ArchiveEntry(next_policy_id, live_actor.graph().to("cpu"), "live", it, last_eval_iter=it))
                pool_briefs.append(0.5)
                next_policy_id += 1

                n_adam = max(0, n_ref - 1)
                if n_adam > 0:
                    t_short = max(1, args.n_opt // 3)
                    t_mid = max(1, args.n_opt)
                    t_long = max(1, (3 * args.n_opt) // 2)
                    depths = [t_short, t_mid, t_long]
                    bucket_seeds: dict[int, list[StrategyGraph]] = {}
                    for ai in range(n_adam):
                        if archive.entries and (ai < int(0.8 * n_adam) or ai == 0):
                            par = archive.entries[ai % len(archive.entries)].graph.to(device)
                            if ai >= len(archive.entries):
                                par = mutate_graph_node_subset(par, sigma0=0.15)
                        else:
                            par = _new_random_graph()
                        bucket_seeds.setdefault(depths[ai % 3], []).append(par)

                    for d_steps, b_list in bucket_seeds.items():
                        b_batch = StrategyGraph.cat(b_list)
                        briefs_b = torch.linspace(-1.0, 1.0, steps=len(b_list), device=device)
                        e_s, h_s, z_s, p_s, s_s = _sample_starts(b_batch, m_override=pool_m_start)
                        opt_g, _ = optimize_graphs_adam(
                            wm, critic, b_batch, e_s, h_s, z_s, p_s, s_s, target_critic=target_critic,
                            n_steps=d_steps, lr=args.live_lr, gamma=cfg.gamma, lam=args.td_lambda,
                            horizon=args.imag_horizon, beta_unc=0.5 * briefs_b, lambda_cons=0.0,
                            actor_grad=args.actor_grad, eta_ent=args.eta_ent,
                        )
                        for i in range(opt_g.batch_size):
                            pool_entries.append(ArchiveEntry(next_policy_id, opt_g.slice_single(i).to("cpu"), "adam", it, last_eval_iter=it))
                            pool_briefs.append(float(briefs_b[i].item()))
                            next_policy_id += 1

            # 5. Score Unified Pool + Calibrated Thompson Allocation -> Parallel Rollouts
            all_g = StrategyGraph.cat([e.graph for e in pool_entries]).to(device)
            with torch.no_grad():
                e_p, h_p, z_p, p_p, s_p = _sample_starts(all_g, m_override=pool_m_start)
                _, _, imag_m = compute_imagination_objective(
                    wm, critic, all_g, e_p, h_p, z_p, p_p, s_p,
                    horizon=args.imag_horizon, gamma=cfg.gamma, lam=args.td_lambda, actor_grad="fog",
                )
                feats_all = extract_strategy_features(
                    all_g, imag_m, ret_scale=float(critic.ret_scale.item()),
                    brief_beta=torch.tensor(pool_briefs, device=device, dtype=torch.float32),
                )
                mu_0, var_0 = return_prior.predict_prior(feats_all)

            mu_buf, sigma_buf = buffer_return_stats(buf)
            n_real = np.asarray(
                [archive.effective_n(e, it) if e.returns else 0.0 for e in pool_entries],
                dtype=np.float64,
            )
            m_real_std = np.asarray(
                [(e.mean_return - mu_buf) / sigma_buf if e.returns else 0.0 for e in pool_entries],
                dtype=np.float64,
            )
            sig_env_sq = archive.within_policy_std(sigma_buf) ** 2

            picks = thompson_allocate_batch(
                mu_0.cpu().numpy(), var_0.cpu().numpy(), n_real, m_real_std,
                budget=args.episodes_per_iter, sigma_env_sq=sig_env_sq, rng=np_rng,
            )
            batch_res = rollout_pool.rollout_batch(
                wm, [pool_entries[i].graph for i in picks], [pool_entries[i].policy_id for i in picks],
                iteration=it, deterministic=False, return_occ=True,
            )

            # Ingest episodes, update TopKArchive & supervised StrategyReturnPrior
            new_steps_prev = 0
            ep_returns: list[float] = []
            obs_feats_l, obs_tilde_r_l = [], []
            for idx_p, (ep, eff_n, _, occ_ep) in zip(picks, batch_res):
                buf.add_episode(ep)
                total_env_steps += ep.ep_len
                new_steps_prev += ep.ep_len
                ep_returns.append(float(ep.ep_return))
                pool_entries[idx_p].record_episode(
                    ep, occ=occ_ep, iteration=it, window=archive.eval_window, max_episodes=archive.max_episodes,
                )
                archive.upsert(pool_entries[idx_p])
                obs_feats_l.append(feats_all[idx_p].detach().cpu())
                obs_tilde_r_l.append((float(ep.ep_return) - mu_buf) / sigma_buf)

            mu_buf_post, _ = buffer_return_stats(buf)
            archive.prune(cur_iter=it, mu_buf=mu_buf_post)
            new_best = archive.best(cur_iter=it, mu_buf=mu_buf_post)

            if obs_feats_l:
                f_new = torch.stack(obs_feats_l, dim=0).to(device)
                r_new = torch.tensor(obs_tilde_r_l, device=device, dtype=torch.float32)
                sig_cal = return_prior.update_calibration(f_new, r_new)
                prior_buf.add_batch(f_new, r_new)
                return_prior.train()
                for _ in range(args.prior_steps):
                    pf, pt = prior_buf.sample(args.prior_batch_size, device=device)
                    opt_prior.zero_grad()
                    lp = return_prior.compute_loss(pf, pt)
                    lp.backward()
                    torch.nn.utils.clip_grad_norm_(return_prior.trainable_parameters(), 5.0)
                    opt_prior.step()
                return_prior.eval()
            else:
                sig_cal = float(return_prior.sigma_cal_sq.item())

            # 6. Standardized 16-Seed External Milestone Eval
            hit_ms = None
            while next_milestone_idx < len(step_milestones) and total_env_steps >= step_milestones[next_milestone_idx]:
                hit_ms = step_milestones[next_milestone_idx]
                next_milestone_idx += 1
            reach_max = (args.max_env_steps > 0) and (total_env_steps >= args.max_env_steps)
            is_last = reach_max or (it == args.iterations)
            do_periodic = (args.eval_every > 0) and (it % args.eval_every == 0)
            id_iqm, ood_iqm = None, None
            if hit_ms is not None or do_periodic or (is_last and (args.eval_every > 0 or bool(step_milestones))):
                eval_g = new_best.graph if new_best is not None else _new_random_graph().to("cpu")
                ev = _run_external_eval(eval_g, it, milestone_steps=hit_ms)
                id_iqm = ev["id15"]["iqm"]
                ood_iqm = ev["ood20"]["iqm"] if ev["ood20"] else None
                if hit_ms is not None or is_last:
                    milestones.append(ev)
                    ood_s = (
                        f" ood20={ood_iqm:+7.1f} (mean={ev['ood20']['mean']:+6.1f}±{ev['ood20']['se']:.1f} "
                        f"land={ev['ood20']['n_land']}/{ev['ood20']['n_seeds']})"
                        if ev["ood20"]
                        else ""
                    )
                    print(
                        f"  [MILESTONE {hit_ms or total_env_steps}] it={it} steps={total_env_steps} "
                        f"id15={id_iqm:+7.1f} (mean={ev['id15']['mean']:+6.1f}±{ev['id15']['se']:.1f} "
                        f"land={ev['id15']['n_land']}/{ev['id15']['n_seeds']}){ood_s} "
                        f"nodes={ev['eff_nodes']:.1f} (act={ev['active_slots']:.0f}/{m_max}) "
                        f"mae={ev['wm_term_rew_mae']:.1f}(ex={ev['wm_term_exact_e_mae']:.1f}) "
                        f"cont={ev['wm_term_cont_recall']:.2f} "
                        f"r2={ev['e_to_obs_r2_mean']:.2f}(min={ev['e_to_obs_r2_min']:.2f}) rank={ev['e_eff_rank']:.1f}",
                        flush=True,
                    )

            t0_picks = sum(1 for i in picks if pool_entries[i].source.startswith("t0_"))
            best_el = new_best.mean_return if new_best is not None else -1e9
            best_n = len(new_best.returns) if new_best is not None else 0
            best_src = new_best.source if new_best is not None else "none"
            w_age = (it - new_best.iteration) if new_best is not None else 0
            w_stale = (it - new_best.last_eval_iter) if new_best is not None else 0
            bmax = max((e.ep_return for e in buf.all_episodes()), default=0.0)
            bmean = float(np.mean(ep_returns)) if ep_returns else -1e9
            row = {
                "iter": it, "env_steps": total_env_steps, "elapsed_s": round(time.time() - it_t0, 2),
                "batch_mean": round(bmean, 2),
                "elite_return": round(best_el, 2), "best_n": best_n, "winner_source": best_src,
                "winner_age": int(w_age), "winner_stale": int(w_stale),
                "uniq_tested": len(set(picks)), "t0_picks": t0_picks,
                "sigma_cal": round(math.sqrt(sig_cal), 3), "bmax": round(bmax, 1),
                "eval_id_w15": id_iqm, "eval_ood_w20": ood_iqm,
                "l_dyn": round(wm_m.get("l_dyn", 0.0), 4), "l_router": round(wm_m.get("l_router", 0.0), 3),
                "l_rew": round(wm_m.get("l_rew", 0.0), 3), "l_idm": round(wm_m.get("l_idm", 0.0), 3),
                "l_svreg": round(wm_m.get("l_svreg", 0.0), 3), "l_coord": round(wm_m.get("l_coord", 0.0), 4),
                "m_rms": round(wm_m.get("m_rms", 0.0), 3), "l_v": round(cr_m.get("l_v", 0.0), 3),
                "arch_j_imag": round(arch_m["arch_j_imag"], 2) if is_arch_only and "arch_j_imag" in arch_m else None,
                "r_improve": round(arch_m["r_improve"], 2) if is_arch_only and "r_improve" in arch_m else None,
            }
            history.append(row)
            arch_s = f" j={row['arch_j_imag']:+.1f} rimp={row['r_improve']:+.1f}" if row["arch_j_imag"] is not None else ""
            print(
                f"it={it:3d} steps={total_env_steps:6d} bmean={bmean:+6.1f} "
                f"best={best_el:+6.1f}(n={best_n:2d},age={w_age:2d}/st={w_stale:2d},{best_src[:5]}) "
                f"uniq={row['uniq_tested']:2d} t0={t0_picks:2d} scal={row['sigma_cal']:.2f} "
                f"dyn={row['l_dyn']:.3f} rtr={row['l_router']:.2f} idm={row['l_idm']:.2f} sv={row['l_svreg']:.2f} "
                f"rew={row['l_rew']:.2f} lv={row['l_v']:.2f} bmax={bmax:+6.1f}{arch_s} dt={row['elapsed_s']:.1f}s",
                flush=True,
            )

            if args.ckpt_every > 0 and (it % args.ckpt_every == 0):
                if args.save_ckpt:
                    _save_ckpt(it, args.save_ckpt)
                if args.summary_out:
                    _save_summary(args.summary_out)

            if reach_max:
                break

        summary = _build_summary()
        if args.summary_out:
            _save_summary(args.summary_out)
        if args.save_ckpt:
            final_it = history[-1]["iter"] if history else (start_iter - 1)
            _save_ckpt(final_it, args.save_ckpt)
        return summary
    finally:
        rollout_pool.close()
        env_train.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strategy Critic v4.0 Trainer")
    p.add_argument("--env", type=str, default="LunarLanderContinuous-v3")
    p.add_argument("--mode", type=str, default="adam_only", choices=["adam_only", "architect_only"])
    p.add_argument("--actor-grad", type=str, default="reinforce", choices=["reinforce", "fog"])
    p.add_argument("--eta-ent", type=float, default=1e-3)
    p.add_argument("--enable-gust", action="store_true")
    p.add_argument("--max-episode-steps", type=int, default=None)

    p.add_argument("--m-max", type=int, default=64)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--edge-rank", type=int, default=8)
    p.add_argument("--node-mlp-rank", type=int, default=8)
    p.add_argument("--d-s", type=int, default=16)

    p.add_argument("--d-e", type=int, default=64)
    p.add_argument("--d-m", type=int, default=16)
    p.add_argument("--d-h", type=int, default=128)
    p.add_argument("--n-modes", type=int, default=4)
    p.add_argument("--rew-bins", type=int, default=101)
    p.add_argument("--wm-train-horizon", type=int, default=4)
    p.add_argument("--l-coord-weight", type=float, default=0.5)
    p.add_argument("--lambda-idm", type=float, default=3.0)
    p.add_argument("--lambda-svreg", type=float, default=1.0)
    p.add_argument("--lambda-val-aux", type=float, default=0.1)
    p.add_argument("--wm-ema-tau", type=float, default=0.995)

    p.add_argument("--d-c", type=int, default=128)
    p.add_argument("--n-ens", type=int, default=5)
    p.add_argument("--val-bins", type=int, default=101)
    p.add_argument("--td-lambda", type=float, default=0.95)
    p.add_argument("--imag-horizon", type=int, default=8)
    p.add_argument("--lambda-cons", type=float, default=0.15)

    p.add_argument("--d-a", type=int, default=96)
    p.add_argument("--arch-k-ctx", type=int, default=16)
    p.add_argument("--arch-k-edit", type=int, default=4)
    p.add_argument("--arch-j-steps", type=int, default=12)
    p.add_argument("--arch-j-lr", type=float, default=3e-4)

    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--max-env-steps", type=int, default=155000)
    p.add_argument("--episodes-per-iter", type=int, default=32)
    p.add_argument("--pool-size", type=int, default=48)
    p.add_argument("--pool-m-start", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--cold-start-episodes", type=int, default=24)
    p.add_argument("--wm-warmup-steps", type=int, default=80)
    p.add_argument("--critic-warmup-steps", type=int, default=60)
    p.add_argument("--wm-steps", type=int, default=20)
    p.add_argument("--wm-batch-size", type=int, default=16)
    p.add_argument("--wm-seq-len", type=int, default=32)
    p.add_argument("--critic-steps", type=int, default=40)
    p.add_argument("--critic-batch-size", type=int, default=16)
    p.add_argument("--critic-seq-len", type=int, default=32)
    p.add_argument("--critic-tau", type=float, default=0.98)
    p.add_argument("--n-opt", type=int, default=12)
    p.add_argument("--m-start", type=int, default=32)
    p.add_argument("--max-elites", type=int, default=16)
    p.add_argument("--n-min-crown", type=int, default=4)
    p.add_argument("--eval-window", type=int, default=8)
    p.add_argument("--archive-age-decay", type=float, default=0.85)
    p.add_argument("--prior-lr", type=float, default=2e-3)
    p.add_argument("--prior-steps", type=int, default=20)
    p.add_argument("--prior-batch-size", type=int, default=64)
    p.add_argument("--prior-buffer-size", type=int, default=2048)
    p.add_argument("--buffer-episodes", type=int, default=2400)

    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--eval-step-milestones", type=str, default="25000,50000,75000,100000,150000")
    p.add_argument("--eval-seeds", type=int, default=16)
    p.add_argument("--wm-lr", type=float, default=1e-3)
    p.add_argument("--critic-lr", type=float, default=1e-3)
    p.add_argument("--live-lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--summary-out", type=str, default="")
    p.add_argument("--save-ckpt", type=str, default="")
    p.add_argument("--ckpt-every", type=int, default=0)
    p.add_argument("--resume-ckpt", type=str, default="")
    return p


if __name__ == "__main__":
    run_training(build_parser().parse_args())
