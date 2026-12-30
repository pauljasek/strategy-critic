#!/usr/bin/env python3
"""Strategy Critic v3.1 Trainer: Parallel Strategy Pool, Learned-Prior Thompson Allocation & Brief-Conditioned Architect.

Implements Strategy Critic v3.1:
  - High-capacity modular StrategyGraph (M=64, top_k=4, low-rank E, zero-init micro-expert r=8, registers d_s=16)
  - Decoder-free 32-d SimNorm EMA WorldModel (GRU warmup mask, EP-IDM, pre-SimNorm L_BT, terminal-weighted KL)
  - Behavioral Strategy Critic: 5-ensemble Symlog Two-Hot V_psi(z) + hybrid imagined/real TD(lambda) + Node/Edge Blame
  - Plain Top-K Elite Archive (K=16, n >= 4 solely to guard #1 / best_checkpoint)
  - Standalone StrategyReturnPrior + Calibrated Bayesian Thompson Allocation (zero trade-off weights)
  - Unified Parallel Strategy Pool (Tier 0 fresh + VP-SDE mutations; Tiers 1-3 batched multi-depth Adam or A_phi drafts)
  - 1-Axis Brief-Conditioned Surgical Sparse StrategyArchitect (K_ctx=16, K_edit=4, zero post-gen Adam in architect_only)
  - Parallel Seed-Free Rollout Workers + Step-Proportional UTD Scaling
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
import torch.nn.functional as F

from envs_stoch import (
    EpisodeRecord,
    StratifiedEpisodeBuffer,
    build_episode_record,
    get_benchmark_config,
    make_stoch_env,
    rollout_random_episode,
    scale_action_to_env,
)
from rollout_workers import (
    ParallelRolloutPool,
    RolloutTask,
    get_env_rng_state,
    seed_env_rng_once,
    set_env_rng_state,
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
from strategy_graph import StrategyGraph
from world_motor import WorldModel, compute_world_model_loss, evaluate_wm_diagnostics


# ---------------------------------------------------------------------------
# Archive & Legacy Compatibility Helpers
# ---------------------------------------------------------------------------

@dataclass
class ArchiveEntry:
    policy_id: int
    graph: StrategyGraph
    mean_return: float
    source: str
    iteration: int
    returns: list[float] = field(default_factory=list)
    episodes: list[EpisodeRecord] = field(default_factory=list)
    occ: torch.Tensor | None = None
    last_eval_iter: int = 0

    def __post_init__(self) -> None:
        if self.last_eval_iter == 0 and self.iteration > 0:
            self.last_eval_iter = int(self.iteration)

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
        self.mean_return = float(np.mean(self.returns))
        self.episodes = (self.episodes + [ep])[-max_episodes:]
        if iteration is not None:
            self.last_eval_iter = max(self.last_eval_iter, int(iteration))
        if occ is not None:
            occ_cpu = occ.detach().float().cpu()
            if self.occ is None:
                self.occ = occ_cpu
            else:
                n = len(self.returns)
                w = 1.0 / float(max(1, n))
                self.occ = (1.0 - w) * self.occ + w * occ_cpu

    def to_dict(self) -> dict:
        return {
            "policy_id": self.policy_id,
            "graph": self.graph.state_dict(),
            "mean_return": self.mean_return,
            "source": self.source,
            "iteration": self.iteration,
            "last_eval_iter": self.last_eval_iter,
            "returns": list(self.returns),
            "episodes": self.episodes,
            "occ": self.occ.detach().cpu() if self.occ is not None else None,
        }

    @staticmethod
    def from_dict(d: dict) -> "ArchiveEntry":
        rets = [float(x) for x in d.get("returns", [])] or [float(d["mean_return"])]
        occ_v = d.get("occ")
        born = int(d["iteration"])
        return ArchiveEntry(
            policy_id=int(d["policy_id"]),
            graph=StrategyGraph.from_state_dict(d["graph"], device="cpu"),
            mean_return=float(np.mean(rets)),
            source=str(d["source"]),
            iteration=born,
            last_eval_iter=int(d.get("last_eval_iter", born)),
            returns=rets,
            episodes=list(d["episodes"]),
            occ=occ_v.float().cpu() if occ_v is not None else None,
        )


# Backward-compatible alias for existing unit tests
EliteEntry = ArchiveEntry


class TopKArchive:
    """Top-K Diverse Elite Archive (v3.1.2, K=16 default) with smooth staleness decay.

    Tracks `last_eval_iter` and decays effective sample count `n_eff = n * age_decay^stale_iters`
    so stale policies automatically regain uncertainty in Thompson allocation (triggering re-eval
    under current `enc_ema`) and cannot camp indefinitely on `#1`. Ranks non-crowned entries by
    scale-free empirical-Bayes posterior mean `(mu_buf + n_eff * mean_return) / (1 + n_eff)`.
    """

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

    def record_episode(
        self,
        policy_id: int,
        ep: EpisodeRecord,
        *,
        graph: StrategyGraph | None = None,
        source: str = "",
        iteration: int = 0,
        occ: torch.Tensor | None = None,
    ) -> ArchiveEntry:
        existing = self.get(policy_id)
        if existing is not None:
            existing.record_episode(
                ep, occ=occ, iteration=iteration, window=self.eval_window, max_episodes=self.max_episodes
            )
            return existing
        assert graph is not None, "graph is required when inserting a new policy_id into TopKArchive"
        entry = ArchiveEntry(
            policy_id=int(policy_id),
            graph=graph.detach().to("cpu").clone(),
            mean_return=float(ep.ep_return),
            source=str(source),
            iteration=int(iteration),
            last_eval_iter=int(iteration),
            returns=[float(ep.ep_return)],
            episodes=[ep],
            occ=occ.detach().float().cpu() if occ is not None else None,
        )
        self.entries.append(entry)
        return entry

    def prune(self, cur_iter: int | None = None, mu_buf: float | None = None) -> None:
        if not self.entries:
            return
        crowned = self.best(cur_iter=cur_iter, mu_buf=mu_buf)
        others = [e for e in self.entries if e is not crowned]
        others.sort(key=lambda e: self.shrunk_mean(e, cur_iter, mu_buf), reverse=True)
        kept = ([crowned] if crowned is not None else []) + others[: max(0, self.max_size - 1)]
        self.entries = kept[: self.max_size]

    def within_policy_std_normalized(self, sigma_buf: float, fallback: float = 0.5) -> float:
        """Pooled within-policy std standardized by `sigma_buf` across entries with n >= 2."""
        sb = max(float(sigma_buf), 1e-3)
        sse = 0.0
        dof = 0
        for e in self.entries:
            n = len(e.returns)
            if n >= 2:
                arr = np.asarray(e.returns, dtype=np.float64)
                sse += float(((arr - arr.mean()) ** 2).sum())
                dof += n - 1
        if dof <= 0:
            return float(fallback)
        raw_std = math.sqrt(max(sse / float(dof), 1e-12))
        return float(np.clip(raw_std / sb, 0.2, 2.0))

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


def buffer_return_stats(buf: StratifiedEpisodeBuffer) -> tuple[float, float]:
    """Return `(mu_buf, sigma_buf)` across all episodes in `buf` (scale-free standardization)."""
    eps = buf.all_episodes()
    if not eps:
        return 0.0, 1.0
    rets = np.asarray([ep.ep_return for ep in eps], dtype=np.float64)
    mu = float(rets.mean())
    sigma = max(float(rets.std()), 1.0) if len(eps) >= 2 else 1.0
    return mu, sigma


def buffer_return_std(buf: StratifiedEpisodeBuffer) -> float:
    _, s = buffer_return_stats(buf)
    return s


# Legacy UCB/LCB standalone helpers retained only for backward unit-test imports (unused in v3.1 loop)
def policy_ucb_lcb(
    returns: list[float],
    sigma_buf: float,
    *,
    n0: float = 2.0,
    z: float = 1.0,
) -> tuple[float, float, float, float]:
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


# ---------------------------------------------------------------------------
# Strategy Mutation, Rollout, & Imagination Utilities
# ---------------------------------------------------------------------------

@torch.no_grad()
def mutate_graph_subset(
    parent: StrategyGraph,
    *,
    k_mut: int | None = None,
    sigma: float = 0.25,
) -> StrategyGraph:
    """Constant-energy node-subset VP-SDE mutation of a single StrategyGraph (leaves M - k_mut nodes exact)."""
    assert parent.batch_size == 1
    g = parent.clone()
    M = g.m_max
    k = max(1, min(M, random.randint(1, min(8, M)) if k_mut is None else int(k_mut)))
    idx = torch.tensor(random.sample(range(M), k), device=g.device, dtype=torch.long)
    sig = float(np.clip(sigma, 0.01, 0.99))
    alpha = math.sqrt(max(0.0, 1.0 - sig * sig))

    # Unit-norm tangent/spherical VP-SDE on K
    k_eps = F.normalize(torch.randn_like(g.K[:, idx]), dim=-1, eps=1e-6)
    g.K[:, idx] = F.normalize(alpha * g.K[:, idx] + sig * k_eps, dim=-1, eps=1e-6)

    def _vp_block(t: torch.Tensor, floor_std: float = 0.2) -> None:
        if t.numel() == 0:
            return
        rms = max(float(t.pow(2).mean().sqrt().item()), floor_std)
        t[:, idx] = alpha * t[:, idx] + sig * rms * torch.randn_like(t[:, idx])

    _vp_block(g.U, floor_std=0.35)
    _vp_block(g.E_out, floor_std=0.15)
    _vp_block(g.E_in, floor_std=0.15)
    if g.mlp_rank > 0:
        _vp_block(g.A, floor_std=0.15)
        _vp_block(g.B_w, floor_std=0.15)
    if g.d_s > 0:
        _vp_block(g.S_g, floor_std=0.25)
        _vp_block(g.S_u, floor_std=0.25)
    if g.log_std is not None:
        _vp_block(g.log_std, floor_std=0.15)
    return g.canonicalize()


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

    Fixed `seed` is used ONLY in external fixed-seed milestone evaluation hooks; training rollouts
    always call plain `env.reset()` with zero seed argument.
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

    z_warm = z_seq[:, :5].unsqueeze(0).expand(B, -1, -1, -1).reshape(B * m_start, 5, wm.d_z)
    f_warm = seq.is_first[:, :5].unsqueeze(0).expand(B, -1, -1).reshape(B * m_start, 5)
    g_rep = seed_graphs.repeat_interleave(m_start)
    _, p_warm, s_warm = g_rep.route_sequence(z_warm, is_first=f_warm, tau_r=tau_r)
    p_warm = p_warm.view(B, m_start, 5, seed_graphs.m_max)
    s_warm = s_warm.view(B, m_start, 5, seed_graphs.d_s)
    prev_t = (t_idx - 1).clamp(min=0)
    p_prev = p_warm[:, m_ar, prev_t]
    s_prev = s_warm[:, m_ar, prev_t]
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
        v_tgt = target_critic.v_mean(z_all)
        g_lam = compute_lambda_returns(rew, cont, v_tgt[:, 1:], gamma=gamma, lam=lam)
        v_cur = critic.v_mean(z_cur)
        adv = g_lam[0] - v_cur[0]

        p_ep = p_seq[0]
        p_prev = torch.cat([torch.zeros(1, M, device=device), p_ep[:-1]], dim=0)
        occ[i] = p_ep.mean(dim=0)
        node_blame[i] = (p_ep * adv.unsqueeze(-1)).sum(dim=0) / (p_ep.sum(dim=0) + 1e-6)
        em = torch.einsum("ti,tj->ij", p_prev, p_ep)
        edge_blame[i] = torch.einsum("ti,tj,t->ij", p_prev, p_ep, adv) / (em + 1e-6)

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
            start = L_full - take
            z_out[i, :take] = z_full[0, start:L_full]
            a_out[i, :take] = ep.act[start:L_full].to(device)
            f_out[i, :take] = ep.is_first[start:L_full].to(device)
            v_out[i, :take] = 1.0
    return z_out, a_out, f_out, v_out


def _parse_milestones(spec: str) -> list[int]:
    if not spec or not spec.strip():
        return []
    return sorted(int(x.strip()) for x in spec.split(",") if x.strip())


# ---------------------------------------------------------------------------
# Main v3.1 Training Loop
# ---------------------------------------------------------------------------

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
    stochastic_graph = str(args.actor_grad) == "reinforce"
    success_threshold = 200.0 if cfg.env_name.startswith("BipedalWalker") else 100.0
    step_milestones = _parse_milestones(getattr(args, "eval_step_milestones", ""))

    env_cfg_base = dict(
        env_name=cfg.env_name,
        enable_wind=cfg.enable_wind,
        wind_power=cfg.wind_power,
        turbulence_power=cfg.turbulence_power,
        enable_gust=args.enable_gust,
        max_episode_steps=args.max_episode_steps,
    )
    wm_cfg = dict(
        d_obs=cfg.d_obs,
        d_act=cfg.d_act,
        d_e=d_e,
        simnorm_v=simnorm_v,
        d_m=d_m,
        d_h=d_h,
        n_w=args.n_w,
        k_w=args.k_w,
        rew_bins=args.rew_bins,
    )

    def env_factory(wind_power_override: float | None = None):
        kw = dict(env_cfg_base)
        if wind_power_override is not None:
            kw["wind_power"] = float(wind_power_override)
        return make_stoch_env(**kw)

    wm = WorldModel(**wm_cfg).to(device)
    critic = ValueEnsembleCritic(
        wm.d_z, d_hid=args.d_c, n_ens=args.n_ens, num_bins=args.val_bins
    ).to(device)
    target_critic = critic.make_target_copy()

    return_prior = StrategyReturnPrior(hid=args.prior_hid, n_ens=args.prior_n_ens).to(device)
    opt_prior = torch.optim.Adam(return_prior.trainable_parameters(), lr=args.prior_lr)
    prior_buf = PriorReplayBuffer(max_size=args.prior_buffer_size)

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
            n_active=n_act, stochastic=stochastic_graph, device=device,
        )

    live_actor: LiveGraphActor | None = None
    if not is_arch_only:
        live_actor = LiveGraphActor(_new_random_graph(m_max), lr=args.live_lr)

    archive = TopKArchive(
        max_size=args.max_elites,
        n_min_crown=args.n_min_crown,
        eval_window=args.eval_window,
        age_decay=args.archive_age_decay,
    )
    awr_queue: list[AWRPair] = []
    winner_counts: dict[str, int] = {
        "archive": 0, "live": 0, "adam": 0, "tier0_rand": 0, "tier0_mut": 0,
        "arch_elite": 0, "arch_rand": 0,
    }
    next_policy_id = 1
    total_env_steps = 0
    last_new_steps = 0
    history: list[dict] = []
    milestones: list[dict] = []
    next_milestone_idx = 0
    start_iter = 1

    env_train = env_factory()
    seed_env_rng_once(env_train, args.seed * 10007 + 17)
    rollout_pool = ParallelRolloutPool(
        env_cfg_base,
        wm_cfg,
        num_workers=args.num_workers,
        base_seed=args.seed,
        local_env=env_train if args.num_workers <= 1 else None,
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
            if ckpt.get("return_prior") is not None:
                return_prior.load_state_dict(ckpt["return_prior"])
            if ckpt.get("opt_prior") is not None:
                opt_prior.load_state_dict(ckpt["opt_prior"])
            if ckpt.get("prior_buf") is not None:
                prior_buf.load_state_dict(ckpt["prior_buf"])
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

            if ckpt.get("archive") is not None:
                archive.load_state_dict(ckpt["archive"])
            elif ckpt.get("elites") is not None:
                archive.entries = [ArchiveEntry.from_dict(e) for e in ckpt["elites"]]
            awr_queue = [
                AWRPair(
                    parent_graph=StrategyGraph.from_state_dict(p["parent_graph"], device="cpu"),
                    parent_ep=p["parent_ep"],
                    winner_ep=p["winner_ep"],
                    advantage=float(p["advantage"]),
                )
                for p in ckpt.get("awr_queue", [])
            ]
            winner_counts = dict(ckpt["winner_counts"])
            next_policy_id = int(ckpt["next_policy_id"])
            total_env_steps = int(ckpt["total_env_steps"])
            last_new_steps = int(ckpt.get("last_new_steps", 0))
            history = list(ckpt["history"])
            milestones = list(ckpt.get("milestones", []))
            next_milestone_idx = int(ckpt.get("next_milestone_idx", 0))
            start_iter = int(ckpt["iter"]) + 1

            random.setstate(ckpt["py_rng_state"])
            np.random.set_state(ckpt["np_rng_state"])
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
            set_env_rng_state(env_train, ckpt.get("env_rng_state"))
            print(
                f"[v3.1 resume] ckpt={args.resume_ckpt} from_iter={start_iter - 1} steps={total_env_steps} "
                f"archive={len(archive)} prior_buf={len(prior_buf)} sigma_cal={math.sqrt(float(return_prior.sigma_cal_sq.item())):.2f}",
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
                f"[v3.1.2 init] env={cfg.env_name} mode={args.mode} actor_grad={args.actor_grad} "
                f"M={m_max} top_k={top_k} r_e={edge_rank} r_mlp={node_mlp_rank} d_s={d_s} graph_params={n_graph_params} "
                f"pool={args.pool_size} eps/it={args.episodes_per_iter} workers={args.num_workers} "
                f"K_arch={args.max_elites}(age_dec={args.archive_age_decay},win={args.eval_window}) "
                f"buf_cap={args.buffer_episodes} d_e={wm.d_e} d_m={wm.d_m} H_wm={args.wm_train_horizon} H_imag={args.imag_horizon} "
                f"c_imag={args.critic_imag_frac:.2f}(H={args.critic_imag_horizon}) m_drop={args.critic_m_dropout:.2f} "
                f"lam_idm={args.lambda_idm} lam_bt={args.lambda_bt} lam_vaux={args.lambda_val_aux} "
                f"lam_cons={args.lambda_cons}(P{int(round(100*args.cons_gate_quantile))},adv>{args.cons_adv_thresh}) "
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
            last_it = history[-1]["iter"] if history else None
            mu_b_sum, _ = buffer_return_stats(buf)
            best_e = archive.best(cur_iter=last_it, mu_buf=mu_b_sum)
            return {
                "version": "v3.1.2",
                "config": vars(args),
                "total_elapsed_s": round(time.time() - t_start, 2),
                "total_env_steps": total_env_steps,
                "best_elite_return": round(best_e.mean_return, 2) if best_e is not None else None,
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
                "version": "v3.1.2",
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
                "elites": [e.to_dict() for e in archive.entries],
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
                "last_new_steps": last_new_steps,
                "next_milestone_idx": next_milestone_idx,
                "milestones": list(milestones),
                "history": list(history),
                "py_rng_state": random.getstate(),
                "np_rng_state": np.random.get_state(),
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

        def _sample_starts(g_batch: StrategyGraph, m_override: int | None = None):
            return sample_imagination_starts(
                buf, wm, g_batch, m_start=(args.m_start if m_override is None else int(m_override)),
                tail_frac=0.15, device=device,
            )

        def _sample_cons():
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

            # Step-proportional UTD scaling (preserves exact v3.0 replay ratio across variable batch sizes)
            if last_new_steps > 0:
                wm_steps_it = int(np.clip(last_new_steps // 40, args.wm_steps, 240))
                critic_steps_it = int(np.clip(last_new_steps // 20, args.critic_steps, 480))
                arch_j_steps_it = int(np.clip(last_new_steps // 60, args.arch_j_steps, 64))
            else:
                wm_steps_it = int(args.wm_steps)
                critic_steps_it = int(args.critic_steps)
                arch_j_steps_it = int(args.arch_j_steps)

            # 1. Update Decoder-Free SimNorm Multi-Step WorldModel
            wm.train()
            wm_m: dict[str, float] = {}
            for _ in range(wm_steps_it):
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

            # 2. Update 5-Ensemble Symlog Two-Hot Value Critic V_psi(z): Hybrid Imagined + Real TD(lambda)
            wm.eval()
            critic.train()
            cr_m: dict[str, float] = {}
            mu_buf_c, _ = buffer_return_stats(buf)
            top_arch = archive.top_k(4, cur_iter=it, mu_buf=mu_buf_c)
            pi_eval_pool: list[StrategyGraph] = [e.graph.to(device) for e in top_arch]
            if live_actor is not None and not is_arch_only:
                pi_eval_pool.append(live_actor.graph())
            imag_frac = max(0.0, min(1.0, float(args.critic_imag_frac)))
            for c_step in range(critic_steps_it):
                use_imag = (
                    bool(pi_eval_pool)
                    and (imag_frac > 0.0)
                    and (int(math.floor((c_step + 1) * imag_frac + 1e-9)) > int(math.floor(c_step * imag_frac + 1e-9)))
                )
                if use_imag:
                    pi_step = random.choice(pi_eval_pool)
                    e_ci, h_ci, z_ci, p_ci, s_ci = sample_imagination_starts(
                        buf, wm, pi_step, m_start=args.critic_batch_size, tail_frac=0.15, device=device
                    )
                    lv, g_lam_v, cr_m = compute_imagined_value_critic_loss(
                        wm, critic, target_critic, pi_step, e_ci, h_ci, z_ci, p_ci, s_ci,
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

            # 3. Unified Candidate Pool Generation (Tier 0 ~25% + Tiers 1-3 ~75%)
            critic.eval()
            awr_loss_val = 0.0
            arch_j_m: dict[str, float] = {}
            gen_m: dict = {}
            live_m: dict[str, float] = {}

            pool_size = max(2, int(args.pool_size))
            n_tier0 = max(2, pool_size // 4) if pool_size >= 4 else 1
            n_fresh = max(1, n_tier0 // 2)
            n_mut = n_tier0 - n_fresh
            n_opt_cands = max(1, pool_size - n_tier0)

            cand_graphs: list[StrategyGraph] = []
            cand_sources: list[str] = []
            cand_briefs: list[float] = []

            # Tier 0: fresh random StrategyGraphs + constant-energy node-subset VP-SDE mutations of archive elites
            for _ in range(n_fresh):
                cand_graphs.append(_new_random_graph(m_max).to("cpu"))
                cand_sources.append("tier0_rand")
                cand_briefs.append(0.0)
            for _ in range(n_mut):
                if archive.entries:
                    par = random.choice(archive.entries).graph
                    cand_graphs.append(mutate_graph_subset(par, sigma=args.mut_sigma).to("cpu"))
                    cand_sources.append("tier0_mut")
                else:
                    cand_graphs.append(_new_random_graph(m_max).to("cpu"))
                    cand_sources.append("tier0_rand")
                cand_briefs.append(0.0)

            # Tiers 1-3: Architect (zero post-gen Adam) vs Batched Multi-Depth Adam + live_actor
            pool_m_start = min(args.m_start, args.pool_m_start)
            if is_arch_only and architect is not None and opt_arch is not None:
                # 3a. Train Brief-Conditioned Surgical Sparse A_phi (lean batch B_p * N_d = 6..8)
                architect.train()
                for _ in range(arch_j_steps_it):
                    b_p = args.arch_b_parent
                    p_graphs: list[StrategyGraph] = []
                    p_eps: list[EpisodeRecord | None] = []
                    for bi in range(b_p):
                        if bool(archive.entries) and (bi == 0 or random.random() < 0.75):
                            el = random.choice(archive.entries)
                            p_graphs.append(el.graph.to(device))
                            p_eps.append(random.choice(el.episodes) if el.episodes else None)
                        else:
                            p_graphs.append(_new_random_graph(m_max))
                            p_eps.append(None)

                    g_par_b = StrategyGraph.cat(p_graphs)
                    peer_b, peer_occ_b = _sample_peer_batch(b_p)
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
                        peer_G=peer_b, peer_occ=peer_occ_b, cons_batch=cons_b,
                        lambda_cons=args.lambda_cons, beta_cons=args.beta_cons,
                        cons_adv_thresh=args.cons_adv_thresh,
                        n_drafts=args.arch_n_draft, n_rounds=args.arch_rounds,
                        horizon=args.imag_horizon, h_trace=min(8, args.imag_horizon),
                        s_particles=args.s_particles, gamma=cfg.gamma, lam=args.td_lambda,
                        beta_unc=args.beta_unc, use_brief=True, lambda_load=args.lambda_load,
                        alpha_ent=args.alpha_ent, lambda_div=args.lambda_div, lambda_ov=args.lambda_ov,
                        actor_grad=args.actor_grad, eta_ent=args.eta_ent,
                    )
                    l_arch.backward()
                    torch.nn.utils.clip_grad_norm_(architect.parameters(), 1.0)
                    opt_arch.step()

                # 3b. Wide no_grad Forward-Only Brief-Conditioned Surgical Generation (Zero Post-Gen Adam!)
                n_draft_gen = max(1, int(args.arch_n_draft))
                n_gen_p = max(1, int(math.ceil(n_opt_cands / float(n_draft_gen))))
                gen_p_graphs, gen_p_sources, gen_p_eps = [], [], []
                for pi in range(n_gen_p):
                    if archive.entries and (pi < max(1, n_gen_p - 1)):
                        el = archive.entries[pi % len(archive.entries)]
                        gen_p_graphs.append(el.graph.to(device))
                        gen_p_sources.append("arch_elite")
                        gen_p_eps.append(random.choice(el.episodes) if el.episodes else None)
                    else:
                        gen_p_graphs.append(_new_random_graph(m_max))
                        gen_p_sources.append("arch_rand")
                        gen_p_eps.append(None)

                g_gen_b = StrategyGraph.cat(gen_p_graphs)
                peer_gen, peer_occ_gen = _sample_peer_batch(n_gen_p)
                e_g, h_g, z_g, p_g, s_g = _sample_starts(g_gen_b, m_override=pool_m_start)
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

                gen_out, _, gen_m = generate_architect_candidates(
                    architect, wm, critic, g_gen_b, fr_gen, fm_gen, bl_gen,
                    e_g, h_g, z_g, p_g, s_g,
                    peer_G=peer_gen, peer_occ=peer_occ_gen, use_brief=True,
                    n_drafts=n_draft_gen, n_rounds=args.arch_rounds,
                    horizon=args.imag_horizon, h_trace=min(8, args.imag_horizon),
                    s_particles=args.s_particles, gamma=cfg.gamma, lam=args.td_lambda,
                    beta_unc=args.beta_unc, lambda_load=args.lambda_load,
                )
                briefs_cpu = gen_m.get("briefs", torch.zeros(gen_out.batch_size))
                take_n = min(n_opt_cands, gen_out.batch_size)
                for i in range(take_n):
                    cand_graphs.append(gen_out.slice_single(i).to("cpu"))
                    cand_sources.append(gen_p_sources[i // n_draft_gen])
                    cand_briefs.append(float(0.5 * briefs_cpu[i].item()))
            else:
                # 3c. Persistent live_actor + Batched Multi-Depth Adam Pool (T in {4, 12, 24}, random beta_unc ~ U[-0.5, +0.5])
                assert live_actor is not None
                live_m = live_actor.update(
                    wm, critic, target_critic, _sample_starts,
                    cons_sampler=_sample_cons if args.lambda_cons > 0.0 else None,
                    n_steps=args.n_opt, gamma=cfg.gamma, lam=args.td_lambda,
                    horizon=args.imag_horizon, s_particles=args.s_particles,
                    beta_unc=args.beta_unc, lambda_load=args.lambda_load,
                    lambda_cons=args.lambda_cons, beta_cons=args.beta_cons,
                    cons_adv_thresh=args.cons_adv_thresh,
                    actor_grad=args.actor_grad, eta_ent=args.eta_ent,
                )
                cand_graphs.append(live_actor.graph().to("cpu"))
                cand_sources.append("live")
                cand_briefs.append(float(args.beta_unc))

                n_adam = max(0, n_opt_cands - 1)
                if n_adam > 0:
                    t_short = max(1, args.n_opt // 4)
                    t_mid = max(1, (3 * args.n_opt) // 4)
                    t_long = max(1, (3 * args.n_opt) // 2)
                    depths = [t_short, t_mid, t_long]
                    bucket_seeds: dict[int, list[StrategyGraph]] = {}
                    for ai in range(n_adam):
                        if archive.entries and (ai < int(0.8 * n_adam) or ai == 0):
                            par = archive.entries[ai % len(archive.entries)].graph.to(device)
                            if ai >= len(archive.entries):
                                par = mutate_graph_subset(par, sigma=0.15)
                        else:
                            par = _new_random_graph(m_max)
                        d_steps = depths[ai % 3]
                        bucket_seeds.setdefault(d_steps, []).append(par)

                    # Run each depth bucket for its exact step count (pure J_imag; L_cons stays on live_actor)
                    for d_steps, b_list in bucket_seeds.items():
                        b_batch = StrategyGraph.cat(b_list)
                        b_beta = torch.empty(len(b_list), device=device, dtype=torch.float32).uniform_(-0.5, 0.5)
                        e_ad, h_ad, z_ad, p_ad, s_ad = _sample_starts(b_batch, m_override=pool_m_start)
                        opt_out, _ = optimize_graphs_adam(
                            wm, critic, b_batch, e_ad, h_ad, z_ad, p_ad, s_ad,
                            target_critic=target_critic,
                            n_steps=d_steps, lr=args.live_lr,
                            gamma=cfg.gamma, lam=args.td_lambda,
                            horizon=args.imag_horizon, s_particles=args.s_particles,
                            beta_unc=b_beta, lambda_load=args.lambda_load,
                            lambda_cons=0.0,
                            actor_grad=args.actor_grad, eta_ent=args.eta_ent,
                        )
                        for i in range(len(b_list)):
                            cand_graphs.append(opt_out.slice_single(i).to("cpu"))
                            cand_sources.append("adam")
                            cand_briefs.append(float(b_beta[i].item()))

                # Optional AWR update in architect_polish mode
                if is_arch_polish and architect is not None and opt_arch is not None and awr_queue:
                    architect.train()
                    ret_s = max(float(critic.ret_scale.item()), 1.0)
                    for _ in range(args.arch_steps):
                        k_b = min(4, len(awr_queue))
                        pairs = random.sample(awr_queue, k_b)
                        g_par = StrategyGraph.cat([p.parent_graph for p in pairs]).to(device)
                        peer, peer_occ = _sample_peer_batch(k_b)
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
                            peer_G=peer, peer_occ=peer_occ, lambda_load=args.lambda_load,
                        )
                        l_awr.backward()
                        torch.nn.utils.clip_grad_norm_(architect.parameters(), 10.0)
                        opt_arch.step()
                        awr_loss_val = m_awr["l_awr"]

            # 4. Unified Pool Scoring (1 Batched no_grad Pass) + Calibrated Bayesian Thompson Allocation
            n_arch = len(archive.entries)
            pool_graphs: list[StrategyGraph] = [e.graph for e in archive.entries] + cand_graphs
            pool_sources: list[str] = ["archive"] * n_arch + cand_sources
            pool_briefs: list[float] = [0.0] * n_arch + cand_briefs
            n_pool = len(pool_graphs)

            g_pool_cat = StrategyGraph.cat(pool_graphs).to(device)
            with torch.no_grad():
                e_sc, h_sc, z_sc, p_sc, s_sc = _sample_starts(g_pool_cat, m_override=pool_m_start)
                _, _, pool_imag_m = compute_imagination_objective(
                    wm, critic, g_pool_cat, e_sc, h_sc, z_sc, p_sc, s_sc,
                    gamma=cfg.gamma, lam=args.td_lambda, horizon=args.imag_horizon,
                    s_particles=args.s_particles, beta_unc=0.0, lambda_load=args.lambda_load,
                )
                brief_tensor = torch.tensor(pool_briefs, device=device, dtype=torch.float32)
                pool_feats = extract_strategy_features(
                    g_pool_cat, pool_imag_m, float(critic.ret_scale.item()), brief_beta=brief_tensor
                )
                mu_0, var_0 = return_prior.predict_prior(pool_feats)

            mu_buf, sigma_buf = buffer_return_stats(buf)
            tilde_sigma_env = archive.within_policy_std_normalized(sigma_buf, fallback=0.5)
            n_obs = np.zeros(n_pool, dtype=np.float64)
            mean_obs_std = np.zeros(n_pool, dtype=np.float64)
            for idx_e, e in enumerate(archive.entries):
                n_obs[idx_e] = archive.effective_n(e, it)
                mean_obs_std[idx_e] = (float(e.mean_return) - mu_buf) / sigma_buf

            b_ep = max(1, int(args.episodes_per_iter))
            picks = thompson_allocate_batch(
                mu_0, var_0, n_obs, mean_obs_std, tilde_sigma_env ** 2, b_ep
            )

            # Assign consistent policy_id per unique candidate picked in this batch
            cand_assigned_pid: dict[int, int] = {}
            tasks: list[RolloutTask] = []
            for slot_idx, pool_idx in enumerate(picks):
                if pool_idx < n_arch:
                    pid = archive.entries[pool_idx].policy_id
                else:
                    if pool_idx not in cand_assigned_pid:
                        cand_assigned_pid[pool_idx] = next_policy_id
                        next_policy_id += 1
                    pid = cand_assigned_pid[pool_idx]
                tasks.append(
                    RolloutTask(
                        task_idx=slot_idx,
                        graph_state=pool_graphs[pool_idx].state_dict(),
                        policy_id=pid,
                        iteration=it,
                        action_noise_std=0.0,
                        tau_r=0.2,
                    )
                )

            # 5. Execute All B_ep Episodes in Parallel (Strictly Unseeded)
            prev_best = archive.best(cur_iter=it, mu_buf=mu_buf)
            rollout_results = rollout_pool.run_batch(wm, tasks, device=device)

            new_steps = 0
            ep_returns: list[float] = []
            eff_nodes_list: list[float] = []
            picked_feats_list: list[torch.Tensor] = []
            picked_mu0_list: list[float] = []
            picked_tilde_r_list: list[float] = []
            tier0_picks = 0

            for res in rollout_results:
                pool_idx = picks[res.task_idx]
                src = pool_sources[pool_idx]
                if src in ("tier0_rand", "tier0_mut"):
                    tier0_picks += 1
                ep = res.episode
                buf.add_episode(ep)
                new_steps += ep.ep_len
                total_env_steps += ep.ep_len
                ep_returns.append(float(ep.ep_return))
                eff_nodes_list.append(float(res.eff_nodes))

                pid = tasks[res.task_idx].policy_id
                archive.record_episode(
                    pid,
                    ep,
                    graph=pool_graphs[pool_idx],
                    source=src if src != "archive" else (archive.get(pid).source if archive.get(pid) else "archive"),
                    iteration=it,
                    occ=res.occ,
                )

                picked_feats_list.append(pool_feats[pool_idx].detach().cpu())
                picked_mu0_list.append(float(mu_0[pool_idx].item()))
                picked_tilde_r_list.append((float(ep.ep_return) - mu_buf) / sigma_buf)

            last_new_steps = new_steps
            mu_buf_post, _ = buffer_return_stats(buf)
            archive.prune(cur_iter=it, mu_buf=mu_buf_post)
            new_best = archive.best(cur_iter=it, mu_buf=mu_buf_post)

            if is_arch_polish and prev_best is not None and new_best is not None and new_best.policy_id != prev_best.policy_id:
                if prev_best.episodes and new_best.episodes:
                    adv = float(new_best.mean_return - prev_best.mean_return)
                    if adv > 0.0:
                        awr_queue.append(
                            AWRPair(
                                parent_graph=prev_best.graph.clone(),
                                parent_ep=prev_best.episodes[-1],
                                winner_ep=new_best.episodes[-1],
                                advantage=adv,
                            )
                        )
                        if len(awr_queue) > 64:
                            awr_queue.pop(0)

            # 6. Update StrategyReturnPrior Calibration (Out-of-Sample FIRST) & Supervised Huber Fit
            prior_loss_val = 0.0
            if picked_feats_list:
                f_new = torch.stack(picked_feats_list, dim=0)
                t_new = torch.tensor(picked_tilde_r_list, dtype=torch.float32)
                m0_new = torch.tensor(picked_mu0_list, dtype=torch.float32)
                return_prior.update_calibration(m0_new, t_new)
                prior_buf.add_batch(f_new, t_new)

                return_prior.train()
                for _ in range(args.prior_steps):
                    pf, pt = prior_buf.sample(args.prior_batch_size, device=device)
                    opt_prior.zero_grad()
                    lp = return_prior.compute_loss(pf, pt)
                    lp.backward()
                    torch.nn.utils.clip_grad_norm_(return_prior.trainable_parameters(), 5.0)
                    opt_prior.step()
                    prior_loss_val = float(lp.item())
                return_prior.eval()

            best_src = new_best.source if new_best is not None else "archive"
            winner_counts[best_src] = winner_counts.get(best_src, 0) + 1
            active_eval_graph = new_best.graph if new_best is not None else pool_graphs[0]

            # 7. Standardized Fixed-Seed 16-Seed ID/OOD External Evaluation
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
            eval_eff = float(np.mean(eff_nodes_list)) if eff_nodes_list else 0.0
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

            best_mu = float(new_best.mean_return) if new_best is not None else -1e9
            best_n = len(new_best.returns) if new_best is not None else 0
            winner_age = (it - new_best.iteration) if new_best is not None else 0
            winner_stale = (it - new_best.last_eval_iter) if new_best is not None else 0
            unique_tested = len(set(picks))
            sigma_cal = math.sqrt(float(return_prior.sigma_cal_sq.item()))
            screen_best_ret = float(max(ep_returns)) if ep_returns else -1e9
            batch_mean_ret = float(np.mean(ep_returns)) if ep_returns else -1e9

            row = {
                "iter": it,
                "env_steps": total_env_steps,
                "new_steps": new_steps,
                "elapsed_s": round(time.time() - it_t0, 2),
                "screen_best": round(screen_best_ret, 2),
                "batch_mean": round(batch_mean_ret, 2),
                "elite_return": round(best_mu, 2),
                "best_n": best_n,
                "winner_source": best_src,
                "winner_age": int(winner_age),
                "winner_stale": int(winner_stale),
                "archive_size": len(archive),
                "unique_tested": int(unique_tested),
                "tier0_picks": int(tier0_picks),
                "sigma_cal": round(sigma_cal, 3),
                "prior_loss": round(prior_loss_val, 4),
                "wm_steps_it": int(wm_steps_it),
                "critic_steps_it": int(critic_steps_it),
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
                f"it={it:3d} steps={total_env_steps:6d} bmax_it={row['screen_best']:+6.1f} bmean={row['batch_mean']:+6.1f} "
                f"best={row['elite_return']:+6.1f}(n={best_n:2d},age={winner_age:2d}/st={winner_stale:2d},{best_src[:5]}) "
                f"uniq={unique_tested:2d} t0={tier0_picks:2d} scal={sigma_cal:.2f} "
                f"id15={id_s} ood20={ood_s} nodes={row['eff_nodes']:.1f} "
                f"dyn={row['l_dyn']:.2f} idm={row['l_idm']:.2f} bt={row['l_bt']:.2f} rew={row['l_rew']:.2f} "
                f"lv={row['l_v']:.2f} bmax={row['buf_max_ret']:+6.1f}{arch_s} dt={row['elapsed_s']:.1f}s",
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
        rollout_pool.close()
        env_train.close()
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strategy Critic v3.1 Parallel Pool Trainer")
    p.add_argument("--env", type=str, default="LunarLanderContinuous-v3")
    p.add_argument("--mode", type=str, default="adam_only", choices=["adam_only", "architect_polish", "architect_only"])
    p.add_argument("--actor-grad", type=str, default="fog", choices=["fog", "reinforce"])
    p.add_argument("--eta-ent", type=float, default=3e-4)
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
    p.add_argument("--critic-imag-frac", type=float, default=0.75)
    p.add_argument("--critic-imag-horizon", type=int, default=10)
    p.add_argument("--critic-m-dropout", type=float, default=0.5)
    p.add_argument("--imag-horizon", type=int, default=5)
    p.add_argument("--s-particles", type=int, default=1)
    p.add_argument("--beta-unc", type=float, default=0.25)
    p.add_argument("--lambda-load", type=float, default=0.01)

    # Recalibrated Advantage-Weighted Real Consolidation (P_90 pool + P_85 gate)
    p.add_argument("--lambda-cons", type=float, default=0.15)
    p.add_argument("--beta-cons", type=float, default=0.5)
    p.add_argument("--cons-adv-thresh", type=float, default=0.25)
    p.add_argument("--cons-gate-quantile", type=float, default=0.85)
    p.add_argument("--cons-top-frac", type=float, default=0.10)
    p.add_argument("--cons-batch-size", type=int, default=16)
    p.add_argument("--cons-seq-len", type=int, default=32)
    p.add_argument("--cons-recent-prob", type=float, default=0.5)
    p.add_argument("--cons-top-q-prob", type=float, default=0.5)

    # Surgical Sparse Brief-Conditioned StrategyArchitect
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

    # Parallel Strategy Pool, Top-K Archive & StrategyReturnPrior (v3.1)
    p.add_argument("--pool-size", type=int, default=48)
    p.add_argument("--pool-m-start", type=int, default=16)
    p.add_argument("--episodes-per-iter", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--mut-sigma", type=float, default=0.25)
    p.add_argument("--max-elites", type=int, default=16)
    p.add_argument("--n-min-crown", type=int, default=4)
    p.add_argument("--eval-window", type=int, default=8)
    p.add_argument("--archive-age-decay", type=float, default=0.85)
    p.add_argument("--prior-hid", type=int, default=64)
    p.add_argument("--prior-n-ens", type=int, default=5)
    p.add_argument("--prior-lr", type=float, default=1e-3)
    p.add_argument("--prior-steps", type=int, default=20)
    p.add_argument("--prior-batch-size", type=int, default=64)
    p.add_argument("--prior-buffer-size", type=int, default=2048)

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
    p.add_argument("--n-opt", type=int, default=16)
    p.add_argument("--m-start", type=int, default=32)
    p.add_argument("--buffer-episodes", type=int, default=2400)

    # Legacy CLI flags kept as accepted no-ops for backward test/script compatibility
    p.add_argument("--live-noisy-eps", type=int, default=6)
    p.add_argument("--live-clean-eps", type=int, default=2)
    p.add_argument("--screen-eps", type=int, default=3)
    p.add_argument("--confirm-eps", type=int, default=2)
    p.add_argument("--explore-eps", type=int, default=2)
    p.add_argument("--explore-noise", type=float, default=0.0)
    p.add_argument("--explore-log-min", type=float, default=-1.2)
    p.add_argument("--explore-log-max", type=float, default=-0.2)
    p.add_argument("--max-contenders", type=int, default=6)
    p.add_argument("--race-n0", type=float, default=2.0)
    p.add_argument("--race-z", type=float, default=1.0)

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
