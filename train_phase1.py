"""Phase 1 Training Loop: MoP-JEPA + Skill Layer + Plain GT Strategy Critic + Strategy Architect.

Implements the complete Phase 1 Architecture Plan (`docs/PHASE1_ARCHITECTURE_PLAN.md`):
- Staged Warmup:
    Stage 0 (Seed & Motor Warmup): Random bounded MLP strategies train MoP-JEPA, Skill Layer
      (pi_theta, f_psi, f_0), and Feasibility Ensemble (d_hat_e). Optionally freezes MoP-JEPA
      after Stage 0 for pass-1 latent coordinate isolation.
    Stage 1 (Critic Warmup): Unfreezes raw-weight Graph Transformer Strategy Critic (Q) TD
      updates while keeping Architect (A_phi) frozen.
    Stage 2 (Full Loop): Unfreezes Strategy Architect (A_phi) on the fixed 5-profile rollout
      split (exploit, safe-feasible, strategy-explore, skill-frontier, novel-basin).
- Per-Cycle Update Cadence & Replay Windows:
    Skill Layer (pi_theta, f_psi, f_0): 2x-4x N_Q on full long replay buffer.
    Feasibility Ensemble (d_hat_e) & Strategy Critic (Q): N_Q on shorter recency window.
    Strategy Architect (A_phi): 1-5 steps per Critic refresh (<< N_Q).
- Per-Profile Attribution Telemetry (4 Phase 1 metrics):
    1. Elite Breakthrough Rate (+ 90th-percentile return)
    2. Skill Frontier Yield (post-update drop in mu_skill & sigma_skill on visited pairs)
    3. Critic Calibration Gap (predicted Q vs realized discounted return + TD MAE)
    4. Archive Behavioral Distance (mean Delta z(z) L2 divergence from current elites)
- Atomic Full-State Checkpointing & Exact Resume:
    Persists all models, optimizers, hyperparameters, replay buffer, elite archive,
    telemetry buffers, training counters, and all RNG states (PyTorch, NumPy, Python, Env).
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
import os
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from mop_jepa import (
    CommandedAttempt,
    EpisodeTrajectory,
    MacroTransition,
    MoPJEPAWorldModel,
    Phase1ReplayBuffer,
    action_to_vec,
    compute_mop_jepa_loss,
    compute_time_feature,
    inspect_env_spec,
    make_phase1_env,
    scale_action_to_env,
)
from phase1_strategy import (
    DIAL_NAME_TO_PROFILE,
    DIAL_PROFILES,
    Phase1StrategyCriticEnsemble,
    StrategyArchitect,
    batched_strategy_dist,
    build_strategy_spec,
    compute_architect_loss,
    label_continuous_dial,
    resolve_active_profiles,
    sample_continuous_dials,
    sample_random_strategy_params,
    sample_strategy_displacement,
)
from skill_layer import (
    ContrastiveActionLift,
    FeasibilityEnsemble,
    SkillController,
    compute_skill_imagined_backprop_loss,
    compute_skill_imagined_hindsight_loss,
    compute_skill_wgcsl_loss,
    rollout_imagined_skill_branches,
    sample_hindsight_batch,
)
from wm_acceleration import (
    JumpyMacroPredictor,
    compute_architect_rehearsal_loss,
    compute_architect_wm_rehearsal_loss,
    compute_critic_weight_coverage_loss,
    screen_strategy_candidates,
)


# ---------------------------------------------------------------------------
# Elite Archive & Per-Profile Telemetry
# ---------------------------------------------------------------------------


@dataclass
class EliteEntry:
    strategy_id: int
    flat_params: np.ndarray
    empirical_return: float
    dial_profile: str
    cycle: int


class EliteArchive:
    """Top-K empirical elite archive for breakthrough attribution, behavioral repulsion, & eval."""

    def __init__(self, max_size: int = 16):
        self.max_size = max(1, int(max_size))
        self.entries: list[EliteEntry] = []

    def try_insert(
        self,
        strategy_id: int,
        flat_params: np.ndarray,
        empirical_return: float,
        dial_profile: str,
        cycle: int,
    ) -> bool:
        """Insert strategy if it beats the current worst elite (or archive is not full). Returns True on breakthrough."""
        ret = float(empirical_return)
        if len(self.entries) < self.max_size:
            self.entries.append(
                EliteEntry(
                    strategy_id=int(strategy_id),
                    flat_params=np.asarray(flat_params, dtype=np.float32).copy(),
                    empirical_return=ret,
                    dial_profile=str(dial_profile),
                    cycle=int(cycle),
                )
            )
            self.entries.sort(key=lambda e: e.empirical_return, reverse=True)
            return True
        if ret > self.entries[-1].empirical_return:
            self.entries[-1] = EliteEntry(
                strategy_id=int(strategy_id),
                flat_params=np.asarray(flat_params, dtype=np.float32).copy(),
                empirical_return=ret,
                dial_profile=str(dial_profile),
                cycle=int(cycle),
            )
            self.entries.sort(key=lambda e: e.empirical_return, reverse=True)
            return True
        return False

    def params_tensor(self, device: torch.device | str = "cpu") -> torch.Tensor | None:
        if not self.entries:
            return None
        arr = np.stack([e.flat_params for e in self.entries], axis=0)
        return torch.from_numpy(arr).to(torch.device(device))

    @property
    def best(self) -> EliteEntry | None:
        return self.entries[0] if self.entries else None

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_size": self.max_size,
            "entries": [asdict(e) for e in self.entries],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.max_size = int(state["max_size"])
        self.entries = [EliteEntry(**d) for d in state["entries"]]


class ProfileTelemetryTracker:
    """Rolling per-profile attribution tracker for all 4 Phase 1 telemetry metrics."""

    def __init__(self, window: int = 50):
        self.window = max(5, int(window))
        self.records: dict[str, deque[dict[str, float]]] = {}

    def _bucket(self, profile: str) -> deque[dict[str, float]]:
        if profile not in self.records:
            self.records[profile] = deque(maxlen=self.window)
        return self.records[profile]

    def log_rollout(
        self,
        profile: str,
        *,
        ep_return: float,
        disc_return: float,
        breakthrough: bool,
        pred_q0: float,
        behavioral_dist: float,
        arrival_err: float,
        dir_cos: float = 0.0,
        ctrl_cos: float = 0.0,
        act_div: float = 0.0,
        frontier_mu_drop: float = 0.0,
        frontier_sigma_drop: float = 0.0,
    ) -> None:
        self._bucket(profile).append(
            {
                "ep_return": float(ep_return),
                "disc_return": float(disc_return),
                "breakthrough": 1.0 if breakthrough else 0.0,
                "pred_q0": float(pred_q0),
                "cal_gap": float(pred_q0 - disc_return),
                "behavioral_dist": float(behavioral_dist),
                "arrival_err": float(arrival_err),
                "dir_cos": float(dir_cos),
                "ctrl_cos": float(ctrl_cos),
                "act_div": float(act_div),
                "frontier_mu_drop": float(frontier_mu_drop),
                "frontier_sigma_drop": float(frontier_sigma_drop),
            }
        )

    def summarize(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for prof, dq in self.records.items():
            if not dq:
                continue
            rets = np.array([r["ep_return"] for r in dq], dtype=np.float64)
            bt = np.array([r["breakthrough"] for r in dq], dtype=np.float64)
            gap = np.array([r["cal_gap"] for r in dq], dtype=np.float64)
            bdist = np.array([r["behavioral_dist"] for r in dq], dtype=np.float64)
            aerr = np.array([r["arrival_err"] for r in dq], dtype=np.float64)
            dcos = np.array([r.get("dir_cos", 0.0) for r in dq], dtype=np.float64)
            ccos = np.array([r.get("ctrl_cos", 0.0) for r in dq], dtype=np.float64)
            adiv = np.array([r.get("act_div", 0.0) for r in dq], dtype=np.float64)
            f_mu = np.array([r["frontier_mu_drop"] for r in dq], dtype=np.float64)
            f_sig = np.array([r["frontier_sigma_drop"] for r in dq], dtype=np.float64)
            out[prof] = {
                "n": float(len(dq)),
                "return_mean": float(rets.mean()),
                "return_p90": float(np.percentile(rets, 90)),
                "elite_breakthrough_rate": float(bt.mean()),
                "critic_cal_gap": float(gap.mean()),
                "critic_cal_abs_gap": float(np.abs(gap).mean()),
                "archive_behav_dist": float(bdist.mean()),
                "arrival_err_mean": float(aerr.mean()),
                "dir_cos_mean": float(dcos.mean()),
                "ctrl_cos_mean": float(ccos.mean()),
                "act_div_mean": float(adiv.mean()),
                "skill_frontier_mu_drop": float(f_mu.mean()),
                "skill_frontier_sigma_drop": float(f_sig.mean()),
            }
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "records": {k: list(v) for k, v in self.records.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.window = int(state["window"])
        self.records = {
            k: deque(v, maxlen=self.window) for k, v in state.get("records", {}).items()
        }


# ---------------------------------------------------------------------------
# Seed-Free Env RNG Helpers (Preserved Across Checkpoints)
# ---------------------------------------------------------------------------


def seed_env_rng_once(env, seed: int) -> None:
    """Seed env RNG once at initialization so training calls plain `env.reset()` without seeds."""
    env.unwrapped._np_random = np.random.default_rng(int(seed))
    if hasattr(env, "_rng") and isinstance(env._rng, np.random.Generator):
        env._rng = np.random.default_rng(int(seed) + 100003)


def get_env_rng_state(env) -> dict[str, Any]:
    st: dict[str, Any] = {"np_random_bg": env.unwrapped.np_random.bit_generator.state}
    if hasattr(env, "_rng") and isinstance(env._rng, np.random.Generator):
        st["wrapper_rng_bg"] = env._rng.bit_generator.state
    return st


def set_env_rng_state(env, state: dict[str, Any]) -> None:
    if "np_random_bg" in state:
        env.unwrapped.np_random.bit_generator.state = state["np_random_bg"]
    if "wrapper_rng_bg" in state and hasattr(env, "_rng") and isinstance(env._rng, np.random.Generator):
        env._rng.bit_generator.state = state["wrapper_rng_bg"]


# ---------------------------------------------------------------------------
# Hierarchical Rollout Execution (Strategy S replans every k steps -> Skill pi_theta)
# ---------------------------------------------------------------------------


@torch.no_grad()
def rollout_strategy_episode(
    env,
    env_spec: dict[str, Any],
    wm: MoPJEPAWorldModel,
    skill: SkillController,
    strategy_params: torch.Tensor,
    strategy_spec,
    strategy_id: int,
    *,
    macro_k: int = 1,
    k_max: int = 1,
    r_k: float = 2.0,
    gamma: float = 1.0,
    dial_profile: str = "random",
    deterministic: bool = False,
    skill_deterministic: bool | None = None,
    eval_seed: int | None = None,
    use_random_actions: bool = False,
    rng: np.random.Generator | None = None,
) -> EpisodeTrajectory:
    """Execute one episode with Strategy S replanning every `macro_k` env steps and Skill pi_theta executing.

    During training (`eval_seed is None`), calls plain `env.reset()` with ZERO seed argument.
    Records:
    - Raw trajectory (obs, act_vec, act_raw, rew, done, anchored z)
    - Real commanded skill attempts (z_t, z'_cmd, closest-approach distance within k_max) for Feasibility Ensemble
    - k-step macro-transitions (z_tau, dz_tau, r_k, z_next, done, steps_taken, strategy_id) for Q Critic
    """
    device = next(wm.parameters()).device
    action_type = env_spec["action_type"]
    action_dim = env_spec["action_dim"]
    act_low = env_spec["act_low"]
    act_high = env_spec["act_high"]
    eff_skill_det = deterministic if skill_deterministic is None else bool(skill_deterministic)
    eval_torch_rng: torch.Generator | None = None

    if eval_seed is not None:
        obs, _ = env.reset(seed=int(eval_seed))
        if (not deterministic) or (not eff_skill_det):
            eval_torch_rng = torch.Generator(device=device).manual_seed(int(eval_seed) + 1000003)
    else:
        obs, _ = env.reset()
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)

    h_prev = wm.init_hidden(batch_size=1, device=device)
    a_prev_vec = torch.zeros(1, action_dim, device=device, dtype=torch.float32)
    z_t, h_t, _ = wm.step_belief(
        torch.from_numpy(obs).unsqueeze(0).to(device),
        a_prev_vec,
        h_prev,
        is_first=True,
        use_ema=True,
    )
    z_cur = z_t[0]

    obs_list = [obs.copy()]
    z_list = [z_cur.cpu().numpy().astype(np.float32)]
    act_vec_list: list[np.ndarray] = []
    act_raw_list: list[np.ndarray] = []
    rew_list: list[float] = []
    done_list: list[float] = []
    attempts: list[CommandedAttempt] = []
    attempt_starts: list[int] = []
    macro_transitions: list[MacroTransition] = []

    strat_fp = strategy_params.to(device)
    total_return = 0.0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        # Macro step start: Strategy S emits displacement Delta z_tau -> z'_cmd = z_tau + Delta z_tau
        t_macro_start = len(z_list) - 1
        z_tau = z_cur.clone()
        dz_tau = sample_strategy_displacement(
            strat_fp,
            strategy_spec,
            z_tau,
            r_k=r_k,
            deterministic=deterministic,
            generator=eval_torch_rng,
        )
        z_cmd = z_tau + dz_tau

        r_k_acc = 0.0
        gamma_pow = 1.0
        steps_taken = 0

        for _ in range(int(macro_k)):
            if use_random_actions:
                if action_type == "continuous":
                    if rng is not None:
                        a_norm = rng.uniform(-1.0, 1.0, size=(action_dim,)).astype(np.float32)
                    else:
                        a_norm = np.random.uniform(-1.0, 1.0, size=(action_dim,)).astype(np.float32)
                    env_act = scale_action_to_env(a_norm, act_low, act_high)
                    a_vec = a_norm
                    a_raw = a_norm
                else:
                    a_int = int(rng.integers(0, action_dim)) if rng is not None else int(np.random.randint(0, action_dim))
                    env_act = a_int
                    a_vec = action_to_vec(a_int, "discrete", action_dim)
                    a_raw = np.int64(a_int)
            else:
                a_out = skill.act(
                    z_cur.unsqueeze(0),
                    z_cmd.unsqueeze(0),
                    deterministic=eff_skill_det,
                    generator=eval_torch_rng,
                )[0]
                if action_type == "continuous":
                    a_norm = a_out.cpu().numpy().astype(np.float32)
                    env_act = scale_action_to_env(a_norm, act_low, act_high)
                    a_vec = a_norm
                    a_raw = a_norm
                else:
                    a_int = int(a_out.item())
                    env_act = a_int
                    a_vec = action_to_vec(a_int, "discrete", action_dim)
                    a_raw = np.int64(a_int)

            next_obs, rew, terminated, truncated, _ = env.step(env_act)
            next_obs = np.asarray(next_obs, dtype=np.float32).reshape(-1)
            rew_f = float(rew)
            total_return += rew_f
            r_k_acc += gamma_pow * rew_f
            gamma_pow *= float(gamma)
            steps_taken += 1

            a_vec_t = torch.from_numpy(a_vec).unsqueeze(0).to(device)
            z_next_t, h_t, _ = wm.step_belief(
                torch.from_numpy(next_obs).unsqueeze(0).to(device),
                a_vec_t,
                h_t,
                is_first=False,
                use_ema=True,
            )
            z_cur = z_next_t[0]

            obs_list.append(next_obs.copy())
            z_list.append(z_cur.cpu().numpy().astype(np.float32))
            act_vec_list.append(a_vec.astype(np.float32))
            act_raw_list.append(a_raw)
            rew_list.append(rew_f)
            done_list.append(1.0 if terminated else 0.0)

            if terminated or truncated:
                break

        # Record real commanded attempt (ONLY when executing Skill Layer, never random warmup actions)
        if not use_random_actions:
            arr_dist = float(torch.linalg.vector_norm(z_cur - z_cmd, ord=2).item())
            dz_real = z_cur - z_tau
            cn = float(torch.linalg.vector_norm(dz_tau, ord=2).item())
            rn = float(torch.linalg.vector_norm(dz_real, ord=2).item())
            dir_cos = (
                float(torch.dot(dz_tau, dz_real).item() / (cn * rn + 1e-8))
                if (cn > 1e-6 and rn > 1e-6)
                else 0.0
            )
            cmd_sat = 1.0 if cn > 4.0 * float(r_k) else 0.0
            attempts.append(
                CommandedAttempt(
                    z_start=z_tau.cpu().numpy().astype(np.float32),
                    z_cmd=z_cmd.cpu().numpy().astype(np.float32),
                    arrival_dist=arr_dist,
                    dial_profile=dial_profile,
                    dir_cos=dir_cos,
                    cmd_sat=cmd_sat,
                )
            )
            attempt_starts.append(t_macro_start)
        # Record k-step macro-transition for Strategy Critic Q
        max_ep_steps = env_spec.get("max_episode_steps", None)
        if strategy_id >= 0:
            mt_done = 1.0 if ((terminated or truncated) if float(gamma) >= 1.0 - 1e-9 else terminated) else 0.0
            tau_start = compute_time_feature(t_macro_start, max_ep_steps)
            tau_end = compute_time_feature(t_macro_start + int(steps_taken), max_ep_steps)
            macro_transitions.append(
                MacroTransition(
                    z_tau=z_tau.cpu().numpy().astype(np.float32),
                    dz_tau=dz_tau.cpu().numpy().astype(np.float32),
                    r_k=float(r_k_acc),
                    z_next=z_cur.cpu().numpy().astype(np.float32),
                    done=mt_done,
                    steps_taken=int(steps_taken),
                    strategy_id=int(strategy_id),
                    dial_profile=dial_profile,
                    tau=tau_start,
                    tau_next=tau_end,
                )
            )

    # Multi-step closest-approach Feasibility backfill (when k_max <= 0 uncapped or k_max > macro_k, purely real data)
    uncapped_k = int(k_max) <= 0
    k_win = 0 if uncapped_k else max(int(macro_k), int(k_max))
    if attempts and (uncapped_k or k_win > int(macro_k)) and len(z_list) > 1:
        z_arr_ep = np.stack(z_list, axis=0)
        n_z = z_arr_ep.shape[0]
        for att, t0 in zip(attempts, attempt_starts):
            t1 = n_z if uncapped_k else min(n_z, t0 + k_win + 1)
            if t1 > t0 + 1:
                win = z_arr_ep[t0 + 1 : t1]
                dists = np.linalg.norm(win - att.z_cmd[None, :], axis=-1)
                bi = int(np.argmin(dists))
                att.arrival_dist = float(dists[bi])
                dz_c = att.z_cmd - att.z_start
                dz_b = win[bi] - att.z_start
                cn_b = float(np.linalg.norm(dz_c))
                rn_b = float(np.linalg.norm(dz_b))
                att.dir_cos = float(np.dot(dz_c, dz_b) / (cn_b * rn_b + 1e-8)) if (cn_b > 1e-6 and rn_b > 1e-6) else 0.0

    # Back-fill exact empirical return-to-go G_tau on every macro-transition of this episode
    g_acc = 0.0
    for idx_mt in range(len(macro_transitions) - 1, -1, -1):
        mt = macro_transitions[idx_mt]
        disc_step = (float(gamma) ** int(mt.steps_taken)) if float(gamma) < 1.0 else 1.0
        g_acc = float(mt.r_k) + disc_step * g_acc
        mt.rtg = float(g_acc)
        mt.is_init = (idx_mt == 0)

    return EpisodeTrajectory(
        episode_id=-1,
        obs=np.stack(obs_list, axis=0).astype(np.float32),
        act_vec=np.stack(act_vec_list, axis=0).astype(np.float32),
        act_raw=np.stack(act_raw_list, axis=0),
        rew=np.asarray(rew_list, dtype=np.float32),
        done=np.asarray(done_list, dtype=np.float32),
        z=np.stack(z_list, axis=0).astype(np.float32),
        total_return=float(total_return),
        dial_profile=dial_profile,
        strategy_id=int(strategy_id),
        attempts=attempts,
        macro_transitions=macro_transitions,
        max_episode_steps=env_spec.get("max_episode_steps", None),
    )


# ---------------------------------------------------------------------------
# Atomic Full-State Checkpoint Save & Exact Resume
# ---------------------------------------------------------------------------


def save_checkpoint_atomic(path: str, payload: dict[str, Any]) -> None:
    """Atomically save a full training checkpoint so crashes never leave corrupt files."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def build_checkpoint_payload(
    *,
    config: dict[str, Any],
    cycle: int,
    total_env_steps: int,
    stage: int,
    wm_frozen: bool,
    best_eval_return: float,
    last_wm_dyn: float = float("inf"),
    last_wm_cos: float = 0.0,
    last_jumpy_r_rel: float = float("inf"),
    last_jumpy_z_rel: float = float("inf"),
    r_k_calibrated: bool = False,
    wm: MoPJEPAWorldModel,
    skill: SkillController,
    lift: ContrastiveActionLift,
    feas: FeasibilityEnsemble,
    critic: Phase1StrategyCriticEnsemble,
    architect: StrategyArchitect,
    jumpy: JumpyMacroPredictor | None = None,
    optimizers: dict[str, torch.optim.Optimizer],
    buffer: Phase1ReplayBuffer,
    elites: EliteArchive,
    telemetry: ProfileTelemetryTracker,
    np_rng: np.random.Generator,
    train_env,
) -> dict[str, Any]:
    models_sd: dict[str, Any] = {
        "wm": wm.state_dict(),
        "skill": skill.state_dict(),
        "lift": lift.state_dict(),
        "feas": feas.state_dict(),
        "critic": critic.state_dict(),
        "architect": architect.state_dict(),
    }
    if jumpy is not None:
        models_sd["jumpy"] = jumpy.state_dict()
    return {
        "format_version": 1,
        "config": dict(config),
        "cycle": int(cycle),
        "total_env_steps": int(total_env_steps),
        "stage": int(stage),
        "wm_frozen": bool(wm_frozen),
        "best_eval_return": float(best_eval_return),
        "last_wm_dyn": float(last_wm_dyn),
        "last_wm_cos": float(last_wm_cos),
        "last_jumpy_r_rel": float(last_jumpy_r_rel),
        "last_jumpy_z_rel": float(last_jumpy_z_rel),
        "r_k_calibrated": bool(r_k_calibrated),
        "models": models_sd,
        "optimizers": {k: opt.state_dict() for k, opt in optimizers.items()},
        "buffer": {
            "max_episodes": buffer.max_episodes,
            "critic_recency_episodes": buffer.critic_recency_episodes,
            "feas_recency_episodes": buffer.feas_recency_episodes,
            "episodes": buffer.episodes,
            "strategy_params": buffer.strategy_params,
            "_next_ep_id": buffer._next_ep_id,
            "_next_strat_id": buffer._next_strat_id,
        },
        "elites": elites.state_dict(),
        "telemetry": telemetry.state_dict(),
        "rng": {
            "torch_cpu": torch.get_rng_state(),
            "numpy_bg": np_rng.bit_generator.state,
            "python_random": random.getstate(),
            "env_rng": get_env_rng_state(train_env),
        },
    }


def restore_checkpoint_payload(
    ckpt: dict[str, Any],
    *,
    wm: MoPJEPAWorldModel,
    skill: SkillController,
    lift: ContrastiveActionLift,
    feas: FeasibilityEnsemble,
    critic: Phase1StrategyCriticEnsemble,
    architect: StrategyArchitect,
    jumpy: JumpyMacroPredictor | None = None,
    optimizers: dict[str, torch.optim.Optimizer],
    buffer: Phase1ReplayBuffer,
    elites: EliteArchive,
    telemetry: ProfileTelemetryTracker,
    np_rng: np.random.Generator,
    train_env,
) -> dict[str, Any]:
    wm.load_state_dict(ckpt["models"]["wm"])
    if ckpt.get("wm_frozen", False):
        wm.freeze()
    skill.load_state_dict(ckpt["models"]["skill"])
    lift.load_state_dict(ckpt["models"]["lift"])
    feas.load_state_dict(ckpt["models"]["feas"])
    critic.load_state_dict(ckpt["models"]["critic"])
    architect.load_state_dict(ckpt["models"]["architect"])
    if jumpy is not None and "jumpy" in ckpt["models"]:
        jumpy.load_state_dict(ckpt["models"]["jumpy"])

    for k, opt in optimizers.items():
        if k in ckpt["optimizers"]:
            opt.load_state_dict(ckpt["optimizers"][k])

    buf_st = ckpt["buffer"]
    buffer.max_episodes = int(buf_st["max_episodes"])
    buffer.critic_recency_episodes = int(buf_st["critic_recency_episodes"])
    buffer.feas_recency_episodes = int(buf_st["feas_recency_episodes"])
    buffer.episodes = buf_st["episodes"]
    buffer.strategy_params = buf_st["strategy_params"]
    buffer._next_ep_id = int(buf_st["_next_ep_id"])
    buffer._next_strat_id = int(buf_st["_next_strat_id"])

    elites.load_state_dict(ckpt["elites"])
    telemetry.load_state_dict(ckpt["telemetry"])

    rng_st = ckpt["rng"]
    torch.set_rng_state(rng_st["torch_cpu"])
    np_rng.bit_generator.state = rng_st["numpy_bg"]
    random.setstate(rng_st["python_random"])
    set_env_rng_state(train_env, rng_st["env_rng"])

    return {
        "cycle": int(ckpt["cycle"]),
        "total_env_steps": int(ckpt["total_env_steps"]),
        "stage": int(ckpt["stage"]),
        "wm_frozen": bool(ckpt.get("wm_frozen", False)),
        "best_eval_return": float(ckpt["best_eval_return"]),
        "last_wm_dyn": float(ckpt.get("last_wm_dyn", float("inf"))),
        "last_wm_cos": float(ckpt.get("last_wm_cos", 0.0)),
        "last_jumpy_r_rel": float(ckpt.get("last_jumpy_r_rel", float("inf"))),
        "last_jumpy_z_rel": float(ckpt.get("last_jumpy_z_rel", float("inf"))),
        "r_k_calibrated": bool(ckpt.get("r_k_calibrated", False)),
    }


# ---------------------------------------------------------------------------
# External Deterministic Evaluation (Fixed Seeds Strictly Outside Training)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_phase1(
    eval_env,
    env_spec: dict[str, Any],
    wm: MoPJEPAWorldModel,
    skill: SkillController,
    strategy_params: torch.Tensor,
    strategy_spec,
    *,
    num_episodes: int = 16,
    base_seed: int = 10000,
    macro_k: int = 1,
    r_k: float = 2.0,
    gamma: float = 1.0,
) -> dict[str, float]:
    returns = []
    arr_errs = []
    for i in range(int(num_episodes)):
        ep = rollout_strategy_episode(
            eval_env,
            env_spec,
            wm,
            skill,
            strategy_params,
            strategy_spec,
            strategy_id=-1,
            macro_k=macro_k,
            r_k=r_k,
            gamma=gamma,
            dial_profile="eval",
            deterministic=False,
            skill_deterministic=True,
            eval_seed=int(base_seed + i),
        )
        returns.append(ep.total_return)
        if ep.attempts:
            arr_errs.extend([a.arrival_dist for a in ep.attempts])
    rets = np.asarray(returns, dtype=np.float64)
    # Interquartile mean (IQM) for robust reporting
    s = np.sort(rets)
    q1 = len(s) // 4
    q3 = max(q1 + 1, len(s) - q1)
    iqm = float(s[q1:q3].mean())
    return {
        "eval_mean": float(rets.mean()),
        "eval_std": float(rets.std(ddof=0)),
        "eval_iqm": iqm,
        "eval_p10": float(np.percentile(rets, 10)),
        "eval_p90": float(np.percentile(rets, 90)),
        "eval_arrival_err": float(np.mean(arr_errs)) if arr_errs else float("nan"),
    }


@torch.no_grad()
def evaluate_phase1_fresh(
    eval_env,
    env_spec: dict[str, Any],
    wm: MoPJEPAWorldModel,
    skill: SkillController,
    critic: Phase1StrategyCriticEnsemble,
    feas: FeasibilityEnsemble,
    architect: StrategyArchitect,
    buffer: Phase1ReplayBuffer,
    strategy_spec,
    *,
    cycle: int = 0,
    num_episodes: int = 16,
    eval_candidates: int = 16,
    eval_skill_pen: float = 0.0,
    eval_gen_policies: int = 4,
    eval_gen_episodes: int = 4,
    eval_gen_dial: str = "exploit",
    recency_episodes: int = 600,
    arch_states: int = 32,
    base_seed: int = 10000,
    macro_k: int = 1,
    r_k: float = 2.0,
    gamma: float = 1.0,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Option A fresh Architect evaluation (zero EliteArchive dependency, isolated RNG).

    1. Primary deployment eval (`eval_mean`, used for `best.pt`):
       Synthesize `eval_candidates` fresh policies (50% `exploit`, 50% `safe-feasible`),
       pick top-1 via conservative Critic + Feasibility score on recent replay states,
       and evaluate that policy for `num_episodes` fixed-seed episodes (reproducible stochastic
       Strategy S(z, eps) and deterministic Skill matching training rollouts).
    2. Secondary generator consistency check (`eval_gen_*`):
       Evaluate `eval_gen_policies` fresh `eval_gen_dial` policies x `eval_gen_episodes`
       episodes each (default 4 x 4 = 16 eps) to track raw Architect quality & `pol_std`.
    """
    dev = torch.device(device)
    eval_seed = int(base_seed + (cycle + 1) * 997)
    gen_rng = torch.Generator(device=dev).manual_seed(eval_seed)
    np_eval_rng = np.random.default_rng(eval_seed)

    k_cand = max(2, int(eval_candidates))
    n_exp = k_cand // 2
    n_safe = k_cand - n_exp
    exp_id = DIAL_NAME_TO_PROFILE["exploit"].index
    safe_id = DIAL_NAME_TO_PROFILE["safe-feasible"].index
    cand_dials = [exp_id] * n_exp + [safe_id] * n_safe
    cands = architect.sample_strategies(cand_dials, device=dev, rng=gen_rng)  # [K, P]

    if buffer.num_episodes > 0 and k_cand > 1:
        n_eval_s = min(32, max(8, int(arch_states)))
        if bool(getattr(critic, "use_time", False)):
            z_eval = buffer.sample_recent_init_states(
                n_eval_s,
                np_eval_rng,
                recency_episodes=recency_episodes,
                device=dev,
            )
        else:
            z_eval = buffer.sample_recent_states(
                n_eval_s,
                np_eval_rng,
                recency_episodes=recency_episodes,
                device=dev,
            )
        M = z_eval.shape[0]
        z_rep = z_eval.unsqueeze(0).expand(k_cand, M, -1)
        mu_dz, sig_dz = batched_strategy_dist(
            cands, strategy_spec, z_rep, r_k=r_k, shared_eps=True, generator=gen_rng
        )
        if int(strategy_spec.layer_dims[0]) == int(z_eval.shape[-1]):
            eps_dz = torch.randn(1, M, z_eval.shape[-1], dtype=mu_dz.dtype, device=dev, generator=gen_rng).expand(k_cand, M, -1)
            dz_eval = mu_dz + sig_dz * eps_dz
        else:
            dz_eval = mu_dz
        q_mean, q_std = critic.forward_mean_std(cands, z_rep, dz_eval, use_target=False)
        q_m = q_mean.mean(dim=-1)
        q_s = q_std.mean(dim=-1)
        score = q_m - 0.25 * q_s
        if float(eval_skill_pen) != 0.0:
            z_flat = z_rep.reshape(k_cand * M, -1)
            dz_flat = dz_eval.reshape(k_cand * M, -1)
            mu_f, _ = feas.predict_mean_std(z_flat, z_flat + dz_flat)
            mu_skill = mu_f.view(k_cand, M).mean(dim=-1) / max(float(r_k), 1e-3)
            q_scale = torch.clamp(
                q_m.std(unbiased=False),
                min=max(0.1 * float(q_m.abs().mean().item()), 1.0),
            )
            score = score - float(eval_skill_pen) * q_scale * mu_skill
        best_idx = int(torch.argmax(score).item())
    else:
        best_idx = 0

    best_fp = cands[best_idx].detach().cpu()
    selected_dial = "exploit" if best_idx < n_exp else "safe-feasible"

    stats: dict[str, Any] = evaluate_phase1(
        eval_env,
        env_spec,
        wm,
        skill,
        best_fp,
        strategy_spec,
        num_episodes=num_episodes,
        base_seed=base_seed,
        macro_k=macro_k,
        r_k=r_k,
        gamma=gamma,
    )
    stats["eval_selected_dial"] = selected_dial

    n_gen_pol = int(eval_gen_policies)
    n_gen_ep = int(eval_gen_episodes)
    if n_gen_pol > 0 and n_gen_ep > 0:
        gen_did = DIAL_NAME_TO_PROFILE.get(eval_gen_dial, DIAL_NAME_TO_PROFILE["exploit"]).index
        gen_fps = architect.sample_strategies([gen_did] * n_gen_pol, device=dev, rng=gen_rng).detach().cpu()
        per_pol_means: list[float] = []
        all_gen_rets: list[float] = []
        ep_idx = 0
        for pi in range(n_gen_pol):
            p_rets: list[float] = []
            for _ in range(n_gen_ep):
                ep = rollout_strategy_episode(
                    eval_env,
                    env_spec,
                    wm,
                    skill,
                    gen_fps[pi],
                    strategy_spec,
                    strategy_id=-1,
                    macro_k=macro_k,
                    r_k=r_k,
                    gamma=gamma,
                    dial_profile="eval_gen",
                    deterministic=False,
                    skill_deterministic=True,
                    eval_seed=int(base_seed + ep_idx),
                )
                p_rets.append(ep.total_return)
                all_gen_rets.append(ep.total_return)
                ep_idx += 1
            per_pol_means.append(float(np.mean(p_rets)))
        g_rets = np.asarray(all_gen_rets, dtype=np.float64)
        gs = np.sort(g_rets)
        gq1 = len(gs) // 4
        gq3 = max(gq1 + 1, len(gs) - gq1)
        stats["eval_gen_mean"] = float(g_rets.mean())
        stats["eval_gen_iqm"] = float(gs[gq1:gq3].mean())
        stats["eval_gen_std"] = float(g_rets.std(ddof=0))
        stats["eval_gen_pol_std"] = float(np.std(per_pol_means))
        stats["eval_gen_pol_min"] = float(np.min(per_pol_means))
        stats["eval_gen_pol_max"] = float(np.max(per_pol_means))

    return stats


# ---------------------------------------------------------------------------
# CLI & Main Staged Training Loop
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strategy-Critic Phase 1: MoP-JEPA + Skill Layer + GT Critic + Architect")
    # Environment
    p.add_argument("--env", type=str, default="LunarLanderContinuous-v3")
    p.add_argument("--enable-wind", action="store_true", default=True)
    p.add_argument("--no-wind", action="store_false", dest="enable_wind")
    p.add_argument("--wind-power", type=float, default=15.0)
    p.add_argument("--turbulence-power", type=float, default=1.5)
    p.add_argument("--enable-gust", action="store_true", default=False)
    p.add_argument("--max-episode-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out-dir", type=str, default="checkpoints/phase1_run")

    # Latent World Model (MoP-JEPA)
    p.add_argument("--d-e", type=int, default=32)
    p.add_argument("--d-m", type=int, default=16)
    p.add_argument("--d-h", type=int, default=128)
    p.add_argument("--n-modes", type=int, default=4)
    p.add_argument("--wm-seq-len", type=int, default=24)
    p.add_argument("--wm-batch-size", type=int, default=32)
    p.add_argument("--wm-lr", type=float, default=3e-4)
    p.add_argument("--wm-ema-tau", type=float, default=0.995)
    p.add_argument("--wm-slow-ema-tau", type=float, default=-1.0, help="Post-Stage-0 MoP-JEPA EMA tau for ultra-stable latent coordinates (<0 reuses --wm-ema-tau)")
    p.add_argument("--freeze-jepa-after-stage0", action="store_true", default=False, help="Freeze MoP-JEPA after Stage 0 (default: OFF so WM adapts to newly discovered good states)")
    p.add_argument("--no-freeze-jepa-after-stage0", action="store_false", dest="freeze_jepa_after_stage0")
    p.add_argument("--jepa-slow-steps", type=int, default=8, help="Slow MoP-JEPA steps per cycle after Stage 0")
    p.add_argument("--wm-train-horizon", type=int, default=8, help="Open-loop multi-step training horizon for MoP-JEPA dynamics")
    p.add_argument("--wm-gamma", type=float, default=0.85, help="Per-step horizon discount gamma_wm for MoP-JEPA multi-step dynamics loss")
    p.add_argument("--wm-refresh-every", type=int, default=10, help="Refresh stored replay latents under live MoP-JEPA EMA every N cycles when unfrozen (0=off)")
    p.add_argument("--wm-recency-frac", type=float, default=0.5, help="Fraction of MoP-JEPA batch sampled from recent episodes (balances new good states vs old replay)")

    # Node 1: Skill Layer & Feasibility Ensemble
    p.add_argument("--macro-k", type=int, default=1, help="Macro planning horizon k (1 = Strategy acts every step)")
    p.add_argument("--k-max", type=int, default=0, help="Hindsight cap k_max (0 = uncapped soft geometric horizon via --skill-gamma)")
    p.add_argument("--r-k", type=float, default=4.0, help="Strategy max local displacement radius r_k")
    p.add_argument("--r-max", type=float, default=8.0, help="Skill Layer clamped radius r_max")
    p.add_argument("--auto-r-k", action="store_true", default=True, help="Auto-calibrate r_k to real Stage-0 p90(||z_{t+k}-z_t||_2)")
    p.add_argument("--no-auto-r-k", action="store_false", dest="auto_r_k")
    p.add_argument("--skill-hidden", type=int, default=128)
    p.add_argument("--skill-batch-size", type=int, default=128)
    p.add_argument("--skill-negatives", type=int, default=0, help="0 = fast O(B) in-batch cross-trajectory negatives; >0 = K explicit negatives")
    p.add_argument("--skill-jitter", type=float, default=0.05)
    p.add_argument("--lift-tau", type=float, default=1.0, help="Action Lift temperature tau")
    p.add_argument("--lift-w-max", type=float, default=10.0, help="Action Lift weight clip w_max")
    p.add_argument("--no-action-lift", action="store_true", default=False, help="Ablation: disable BCE Action Lift")
    p.add_argument("--skill-lr", type=float, default=5e-4)
    p.add_argument("--lift-lr", type=float, default=3e-4)
    p.add_argument(
        "--skill-imag-mode",
        type=str,
        default="none",
        choices=["none", "hindsight", "backprop", "both"],
        help="Optional MoP-JEPA Skill Layer acceleration (pi_theta ONLY; hard boundary from lift & feasibility)",
    )
    p.add_argument("--skill-imag-weight", type=float, default=0.2, help="Weight on imagined hindsight WGCSL loss")
    p.add_argument("--skill-imag-branches", type=int, default=64, help="Number of imagined branches rolled out per cycle")
    p.add_argument("--skill-imag-horizon", type=int, default=0, help="Imagined rollout horizon (0 = macro_k)")
    p.add_argument("--skill-imag-wm-thresh", type=float, default=0.5, help="Activate imagination once wm_dyn <= thresh (<=0 always on)")
    p.add_argument("--skill-imag-bp-steps", type=int, default=8, help="Direct backprop steps per cycle when mode is backprop/both")
    p.add_argument("--feas-members", type=int, default=5)
    p.add_argument("--feas-batch-size", type=int, default=128)
    p.add_argument("--feas-lr", type=float, default=3e-4)

    # Node 2: Strategy S & Node 3: Plain GT Strategy Critic V/Q (matched to main branch)
    p.add_argument("--strategy-hidden", type=int, default=32)
    p.add_argument("--strategy-noise-dim", type=int, default=1, help="Random noise input dimension d_eps for correlated stochastic Strategy S(z, eps) (1 = scalar eps, 0 = legacy diag Gaussian)")
    p.add_argument("--strategy-noise-scale", type=float, default=0.5, help="Per-dim std of Strategy noise input eps ~ N(0, sigma_eps^2 I) so eps matches state scale at init")
    p.add_argument("--strategy-max-row-norm", type=float, default=2.0)
    p.add_argument("--strategy-max-bias", type=float, default=1.0)
    p.add_argument("--critic-members", type=int, default=3)
    p.add_argument("--critic-d-model", type=int, default=32)
    p.add_argument("--critic-layers", type=int, default=2)
    p.add_argument("--critic-heads", type=int, default=4)
    p.add_argument("--critic-q-hidden", type=int, default=128)
    p.add_argument("--critic-strategies-per-batch", type=int, default=12)
    p.add_argument("--critic-trans-per-strategy", type=int, default=16)
    p.add_argument("--critic-lr", type=float, default=5e-4)
    p.add_argument("--critic-target-tau", type=float, default=0.05)
    p.add_argument("--critic-mc-weight", type=float, default=0.75)
    p.add_argument("--critic-td-weight", type=float, default=0.25)
    p.add_argument("--critic-init-weight", type=float, default=1.0)
    p.add_argument("--critic-rank-weight", type=float, default=1.0)
    p.add_argument("--critic-td-lcb-beta", type=float, default=0.0)
    p.add_argument("--critic-bootstrap-prob", type=float, default=0.85)
    p.add_argument("--critic-use-dz", action="store_true", default=False, help="Legacy Q(theta_S, z, dz) Critic head (default False = pure V(theta_S, z))")
    p.add_argument("--no-critic-use-dz", action="store_false", dest="critic_use_dz")
    p.add_argument("--critic-use-time", action="store_true", default=True, help="Pass normalized episode progress tau_t into Critic V(theta_S, z, tau) for exact undiscounted finite-horizon values")
    p.add_argument("--no-critic-use-time", action="store_false", dest="critic_use_time")
    p.add_argument("--gamma", type=float, default=1.0, help="Reward discount factor (1.0 = undiscounted full-episode return, matching main)")
    p.add_argument("--skill-gamma", type=float, default=0.95, help="Geometric step weighting gamma^Delta for Skill Layer WGCSL hindsight only")

    # Node 4: Strategy Architect A_phi
    p.add_argument(
        "--active-dials",
        type=str,
        default="exploit,safe-feasible,strategy-explore,novel-basin",
        help="Comma-separated active Architect dial profiles ('all' enables all 5; default uses 4 clean dials including novel-basin)",
    )
    p.add_argument("--arch-seed-dim", type=int, default=32)
    p.add_argument("--arch-hidden", type=int, default=256)
    p.add_argument("--arch-lr", type=float, default=3e-4)
    p.add_argument("--arch-states", type=int, default=32)
    p.add_argument("--arch-batch-per-profile", type=int, default=3)
    p.add_argument("--arch-sigma-q-clip", type=float, default=50.0)
    p.add_argument("--arch-skill-scale", type=float, default=0.5, help="Q-scale-normalized skill dial weight")
    p.add_argument("--arch-div-scale", type=float, default=0.6, help="Gradient-norm-balanced latent directional diversity weight")
    p.add_argument("--arch-div-mult-max", type=float, default=5.0, help="Max multiplier on q_scale for diversity grad balancing (caps div spikes)")
    p.add_argument("--continuous-dials", action="store_true", default=False, help="Sample continuous 3D dial vectors (beta_q, lam_feas, lam_div) across the Pareto continuum")
    p.add_argument("--no-continuous-dials", action="store_false", dest="continuous_dials")
    p.add_argument("--arch-realism-scale", type=float, default=1.2, help="Gradient-norm-balanced MoP-JEPA manifold-realism weight across all dials (<=0 disables)")
    p.add_argument("--arch-realism-samples", type=int, default=8, help="Number of sampled actions per state for continuous MoP-JEPA manifold realism")

    # General World-Model (MoP-JEPA / Jumpy Macro) Accelerations (all 1-flag ablatable, default OFF)
    p.add_argument("--wm-imag-arch-horizon", type=int, default=0, help="Differentiable closed-loop (S -> Skill -> MoP-JEPA -> Q) Architect rehearsal horizon H (0 = off)")
    p.add_argument("--wm-imag-arch-min-cos", type=float, default=0.50, help="Minimum MoP-JEPA wm_cos required before activating closed-loop S->Skill->WM Architect rehearsal")
    p.add_argument("--wm-imag-arch-temp", type=float, default=1.0, help="Straight-through softmax temperature for discrete Skill in closed-loop WM Architect rehearsal")
    p.add_argument("--wm-imag-arch-direct-weight", type=float, default=1.0, help="Scale on direct GraphCritic dV/dtheta_S gradient during closed-loop WM rehearsal (0.0 = pure GPI physics V(sg(theta_S), z_h))")
    p.add_argument("--wm-imag-arch-lambda", type=float, default=1.0, help="TD(lambda) mixing over imagined horizon H in closed-loop WM Architect rehearsal (1.0 = terminal bootstrap only)")
    p.add_argument("--wm-rehearsal-horizon", type=int, default=0, help="Jumpy macro rehearsal horizon H for Architect (0 = single-step Q)")
    p.add_argument("--wm-rehearsal-r-rel-thresh", type=float, default=0.35, help="Max dimensionless jumpy reward error r_mae/r_scale before exploiting jumpy (<=0 = no gate)")
    p.add_argument("--wm-rehearsal-z-rel-thresh", type=float, default=0.65, help="Max dimensionless jumpy state error z_l2/step_norm before exploiting jumpy (<=0 = no gate)")
    p.add_argument("--wm-rehearsal-min-stage2-cycles", type=int, default=5, help="Min real Stage-2 cycles before activating jumpy rehearsal/screening/coverage")
    p.add_argument("--screen-candidates-mult", type=int, default=1, help="Rehearsal candidate screening multiplier per profile (1 = off)")
    p.add_argument("--critic-coverage-weight", type=float, default=0.0, help="Auxiliary Critic Q weight-coverage imagined TD weight (0 = off)")
    p.add_argument("--critic-coverage-every", type=int, default=4, help="Run Critic weight-coverage auxiliary step every N critic steps")
    p.add_argument("--wm-curiosity-scale", type=float, default=0.0, help="World-Model Curiosity (sigma_WM) scale for exploratory profiles (0 = off)")
    p.add_argument("--traj-diversity", action="store_true", default=True, help="Use trajectory-level diversity over imagined z_{1:H} during rehearsal")
    p.add_argument("--no-traj-diversity", action="store_false", dest="traj_diversity")
    p.add_argument("--jumpy-members", type=int, default=3)
    p.add_argument("--jumpy-lr", type=float, default=5e-4)
    p.add_argument("--jumpy-batch-size", type=int, default=128)

    # Staged Warmup & Cadence Ratios
    p.add_argument("--total-cycles", type=int, default=100)
    p.add_argument("--target-env-steps", type=int, default=0, help="Optional real env-step budget (0 = use --total-cycles only)")
    p.add_argument("--stage0-cycles", type=int, default=10, help="Seed & motor warmup cycles")
    p.add_argument("--stage1-cycles", type=int, default=10, help="Critic warmup cycles (A_phi frozen)")
    p.add_argument("--seed-random-episodes", type=int, default=24, help="Initial random-action seed episodes before Stage 0")
    p.add_argument("--rollouts-per-profile", type=int, default=8, help="Distinct policies per active dial profile per cycle (x4 dials = 32 policies)")
    p.add_argument("--episodes-per-policy", type=int, default=1, help="Rollout episodes averaged per policy")
    p.add_argument("--n-q", type=int, default=32, help="Baseline Critic & Feasibility gradient steps per cycle (N_Q)")
    p.add_argument("--skill-ratio", type=float, default=3.0, help="Skill Layer steps = int(skill_ratio * N_Q) (2x-4x)")
    p.add_argument("--wm-stage0-steps", type=int, default=40, help="MoP-JEPA steps per Stage 0 cycle")
    p.add_argument("--arch-steps", type=int, default=4, help="Architect steps per Critic refresh (1-5, << N_Q)")

    # Replay Windows, Archive, Eval & Checkpointing
    p.add_argument("--max-episodes", type=int, default=4000)
    p.add_argument("--critic-recency-episodes", type=int, default=200)
    p.add_argument("--critic-fresh-frac", type=float, default=0.5, help="Fraction of Critic batch strategies drawn from latest ~2 cycles (fast adaptation)")
    p.add_argument("--critic-history-frac", type=float, default=0.25, help="Fraction of Critic batch strategies drawn from full historical buffer (prevents monoculture)")
    p.add_argument("--feas-recency-episodes", type=int, default=200)
    p.add_argument("--use-elite-archive", action="store_true", default=False, help="Maintain EliteArchive for repulsion/eval (default: OFF, pure fresh Architect)")
    p.add_argument("--no-elite-archive", action="store_false", dest="use_elite_archive")
    p.add_argument("--elite-archive-size", type=int, default=24)
    p.add_argument("--telemetry-window", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-episodes", type=int, default=16)
    p.add_argument("--eval-mode", type=str, default="fresh", choices=["fresh", "elite"], help="Eval policy source: fresh Architect (Option A) or legacy elites.best")
    p.add_argument("--eval-candidates", type=int, default=16, help="Fresh Architect candidates (50%% exploit / 50%% safe-feasible) Critic-screened for primary eval")
    p.add_argument("--eval-skill-pen", type=float, default=0.0, help="Feasibility penalty weight used when Critic-screening fresh eval candidates (0.0 = pure conservative V)")
    p.add_argument("--eval-gen-policies", type=int, default=4, help="Number of fresh Architect policies for secondary generator consistency eval (0 = off)")
    p.add_argument("--eval-gen-episodes", type=int, default=4, help="Deterministic episodes per policy in secondary generator eval")
    p.add_argument("--eval-gen-dial", type=str, default="exploit", help="Dial profile for secondary generator consistency eval")
    p.add_argument("--ckpt-every", type=int, default=5)
    p.add_argument("--resume-ckpt", type=str, default=None, help="Path to full-state checkpoint to resume exactly")
    return p


def _discounted_return(rew: np.ndarray, gamma: float) -> float:
    acc = 0.0
    g = 1.0
    for r in rew:
        acc += g * float(r)
        g *= float(gamma)
    return float(acc)


def train_phase1(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # If resuming, restore saved hyperparameters first so resume matches training configuration exactly
    loaded_ckpt: dict[str, Any] | None = None
    if args.resume_ckpt is not None:
        loaded_ckpt = torch.load(args.resume_ckpt, map_location=args.device, weights_only=False)
        saved_cfg = dict(loaded_ckpt["config"])
        # Allow extending total_cycles, target_env_steps, out_dir, ckpt_every, eval_every, device, threads on resume
        keep_overrides = {
            "total_cycles": args.total_cycles,
            "target_env_steps": args.target_env_steps,
            "out_dir": args.out_dir,
            "ckpt_every": args.ckpt_every,
            "eval_every": args.eval_every,
            "device": args.device,
            "threads": args.threads,
            "resume_ckpt": args.resume_ckpt,
        }
        saved_cfg.update(keep_overrides)
        args = argparse.Namespace(**saved_cfg)

    torch.set_num_threads(max(1, int(args.threads)))
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    # Seed everything cleanly once at startup (restored identically if resuming)
    random.seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    train_env = make_phase1_env(
        args.env,
        enable_wind=args.enable_wind,
        wind_power=args.wind_power,
        turbulence_power=args.turbulence_power,
        enable_gust=args.enable_gust,
        max_episode_steps=args.max_episode_steps,
    )
    seed_env_rng_once(train_env, args.seed + 7919)

    eval_env = make_phase1_env(
        args.env,
        enable_wind=args.enable_wind,
        wind_power=args.wind_power,
        turbulence_power=args.turbulence_power,
        enable_gust=args.enable_gust,
        max_episode_steps=args.max_episode_steps,
    )
    env_spec = inspect_env_spec(train_env)

    # Instantiate Base + Nodes 1-4
    wm = MoPJEPAWorldModel(
        d_obs=env_spec["obs_dim"],
        d_act=env_spec["action_dim"],
        d_e=args.d_e,
        d_m=args.d_m,
        d_h=args.d_h,
        n_modes=args.n_modes,
        action_type=env_spec["action_type"],
    ).to(device)

    d_z = wm.d_z
    skill = SkillController(
        d_z=d_z,
        action_dim=env_spec["action_dim"],
        action_type=env_spec["action_type"],
        hidden_dim=args.skill_hidden,
        r_max=float(getattr(args, "r_skill", args.r_max)),
    ).to(device)

    lift = ContrastiveActionLift(
        d_z=d_z,
        action_dim=env_spec["action_dim"],
        embed_dim=64,
        hidden_dim=args.skill_hidden,
    ).to(device)

    feas = FeasibilityEnsemble(
        d_z=d_z,
        num_members=args.feas_members,
        hidden_dim=args.skill_hidden,
        r_max=args.r_max,
    ).to(device)

    strategy_spec = build_strategy_spec(
        d_z=d_z,
        hidden_dim=args.strategy_hidden,
        activation="tanh",
        noise_dim=int(getattr(args, "strategy_noise_dim", 1)),
        noise_scale=float(getattr(args, "strategy_noise_scale", 0.5)),
    )

    critic = Phase1StrategyCriticEnsemble(
        graph_spec=strategy_spec,
        d_z=d_z,
        num_members=args.critic_members,
        d_model=args.critic_d_model,
        num_layers=args.critic_layers,
        num_heads=args.critic_heads,
        q_hidden_dim=args.critic_q_hidden,
        critic_arch="hier_gt",
        r_k=args.r_k,
        use_dz=bool(getattr(args, "critic_use_dz", False)),
        use_time=bool(getattr(args, "critic_use_time", True)),
    ).to(device)

    architect = StrategyArchitect(
        graph_spec=strategy_spec,
        seed_dim=args.arch_seed_dim,
        hidden_dim=args.arch_hidden,
        max_row_norm=args.strategy_max_row_norm,
        max_bias=args.strategy_max_bias,
    ).to(device)

    use_jumpy = (
        int(getattr(args, "wm_rehearsal_horizon", 0)) > 0
        or int(getattr(args, "screen_candidates_mult", 1)) > 1
        or float(getattr(args, "critic_coverage_weight", 0.0)) > 0.0
        or float(getattr(args, "wm_curiosity_scale", 0.0)) > 0.0
    )
    jumpy: JumpyMacroPredictor | None = (
        JumpyMacroPredictor(
            d_z=d_z,
            num_members=int(getattr(args, "jumpy_members", 3)),
            hidden_dim=args.skill_hidden,
            r_max=args.r_max,
        ).to(device)
        if use_jumpy
        else None
    )

    optimizers: dict[str, torch.optim.Optimizer] = {
        "wm": torch.optim.Adam(wm.trainable_parameters(), lr=args.wm_lr),
        "skill": torch.optim.Adam(skill.parameters(), lr=args.skill_lr),
        "lift": torch.optim.Adam(lift.parameters(), lr=args.lift_lr),
        "feas": torch.optim.Adam(feas.parameters(), lr=args.feas_lr),
        "critic": torch.optim.Adam(critic.members.parameters(), lr=args.critic_lr),
        "architect": torch.optim.Adam(architect.parameters(), lr=args.arch_lr),
    }
    if jumpy is not None:
        optimizers["jumpy"] = torch.optim.Adam(
            jumpy.parameters(), lr=float(getattr(args, "jumpy_lr", 5e-4))
        )

    buffer = Phase1ReplayBuffer(
        max_episodes=args.max_episodes,
        critic_recency_episodes=args.critic_recency_episodes,
        feas_recency_episodes=args.feas_recency_episodes,
    )
    elites = EliteArchive(max_size=args.elite_archive_size)
    telemetry = ProfileTelemetryTracker(window=args.telemetry_window)

    start_cycle = 0
    total_env_steps = 0
    wm_frozen = False
    best_eval_return = -float("inf")
    last_wm_dyn = float("inf")
    last_wm_cos = 0.0
    last_jumpy_r_rel = float("inf")
    last_jumpy_z_rel = float("inf")
    r_k_calibrated = False

    if loaded_ckpt is not None:
        restored = restore_checkpoint_payload(
            loaded_ckpt,
            wm=wm,
            skill=skill,
            lift=lift,
            feas=feas,
            critic=critic,
            architect=architect,
            jumpy=jumpy,
            optimizers=optimizers,
            buffer=buffer,
            elites=elites,
            telemetry=telemetry,
            np_rng=np_rng,
            train_env=train_env,
        )
        start_cycle = restored["cycle"] + 1
        total_env_steps = restored["total_env_steps"]
        wm_frozen = restored["wm_frozen"]
        best_eval_return = restored["best_eval_return"]
        last_wm_dyn = restored["last_wm_dyn"]
        last_wm_cos = restored["last_wm_cos"]
        last_jumpy_r_rel = restored["last_jumpy_r_rel"]
        last_jumpy_z_rel = restored["last_jumpy_z_rel"]
        r_k_calibrated = restored["r_k_calibrated"]
        print(
            f"[Phase1] Resumed from {args.resume_ckpt} at cycle={start_cycle}, "
            f"env_steps={total_env_steps}, episodes={buffer.num_episodes}, wm_frozen={wm_frozen}"
        )
    else:
        # Initial random-action seed collection so MoP-JEPA and Skill Layer start with real data
        dummy_strat = sample_random_strategy_params(
            strategy_spec,
            rng=np_rng,
            max_row_norm=args.strategy_max_row_norm,
            max_bias=args.strategy_max_bias,
        )
        for _ in range(int(args.seed_random_episodes)):
            ep = rollout_strategy_episode(
                train_env,
                env_spec,
                wm,
                skill,
                dummy_strat,
                strategy_spec,
                strategy_id=-1,
                macro_k=args.macro_k,
                r_k=args.r_k,
                gamma=args.gamma,
                dial_profile="seed_random",
                deterministic=False,
                use_random_actions=True,
                rng=np_rng,
            )
            buffer.add_episode(ep)
            total_env_steps += ep.length

        # Pre-fit MoP-JEPA on seed rollouts and hard-sync EMA so initial latent space is grounded
        wm_train_h = max(1, int(getattr(args, "wm_train_horizon", 8)))
        wm_gamma = float(getattr(args, "wm_gamma", 0.85))
        for _ in range(max(4, int(args.wm_stage0_steps))):
            seq_b = buffer.sample_wm_sequences(args.wm_batch_size, args.wm_seq_len, np_rng, device=device)
            optimizers["wm"].zero_grad(set_to_none=True)
            wm_loss, pre_wm_stats = compute_mop_jepa_loss(
                wm,
                seq_b["obs"],
                seq_b["act"],
                seq_b["rew"],
                seq_b["cont"],
                seq_b["is_first"],
                train_horizon=wm_train_h,
                gamma_wm=wm_gamma,
            )
            wm_loss.backward()
            nn.utils.clip_grad_norm_(wm.trainable_parameters(), 5.0)
            optimizers["wm"].step()
            wm.sync_ema(tau=args.wm_ema_tau)
            last_wm_dyn = float(pre_wm_stats.get("wm_dyn", last_wm_dyn))
            last_wm_cos = float(pre_wm_stats.get("wm_cos", last_wm_cos))
        wm.hard_sync_ema()
        buffer.refresh_latents(wm, device=device)

    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")
    latest_ckpt_path = os.path.join(args.out_dir, "latest.pt")
    best_ckpt_path = os.path.join(args.out_dir, "best.pt")
    config_dict = vars(args).copy()

    n_q = max(1, int(args.n_q))
    skill_steps = max(1, int(round(float(args.skill_ratio) * n_q)))
    arch_steps = max(1, int(args.arch_steps))
    stage0_end = int(args.stage0_cycles)
    stage1_end = stage0_end + int(args.stage1_cycles)

    last_summary: dict[str, Any] = {}
    t_start = time.time()

    try:
        eps_per_policy = max(1, int(getattr(args, "episodes_per_policy", 1)))
        for cycle in range(start_cycle, int(args.total_cycles)):
            c_t0 = time.perf_counter()
            steps_before_cycle = total_env_steps
            if cycle < stage0_end:
                stage = 0
            elif cycle < stage1_end:
                stage = 1
            else:
                stage = 2

            # Transition out of Stage 0: optionally freeze MoP-JEPA for pass-1 stability
            if stage >= 1 and args.freeze_jepa_after_stage0 and not wm_frozen:
                wm.freeze()
                buffer.refresh_latents(wm, device=device)
                wm_frozen = True

            # Scale-free auto-calibration of r_k to empirical p90(||z_{t+k} - z_t||_2) after Stage 0
            # Anchored to max(macro_k, 4) (capped by k_max when finite > 0) so increasing/uncapping
            # k_max does not inflate the Strategy's unit output scale r_k or Feasibility normalization.
            if stage >= 1 and getattr(args, "auto_r_k", True) and not r_k_calibrated:
                base_k = max(1, int(args.macro_k), 4)
                k_step = min(int(args.k_max), base_k) if int(args.k_max) > 0 else base_k
                dk_list = [
                    np.linalg.norm(ep.z[k_step:] - ep.z[:-k_step], axis=-1)
                    for ep in buffer.episodes
                    if ep.z.shape[0] > k_step
                ]
                if dk_list:
                    dk_all = np.concatenate(dk_list, axis=0)
                    r_k_auto = float(np.clip(np.percentile(dk_all, 90), 0.1, 10.0))
                    args.r_k = r_k_auto
                    args.r_max = r_k_auto
                    config_dict["r_k"] = args.r_k
                    config_dict["r_max"] = args.r_max
                    critic.r_k = args.r_k
                    skill.r_max = args.r_max
                    feas.r_max = args.r_max
                    if jumpy is not None:
                        jumpy.r_max = args.r_max
                    print(
                        f"[Phase1] Auto-calibrated r_k={args.r_k:.2f}, r_scale={args.r_max:.2f} "
                        f"(from real {k_step}-step latent p90 over {len(dk_all)} transitions)",
                        flush=True,
                    )
                r_k_calibrated = True

            # ---------------------------------------------------------------
            # 1. Collect Rollouts (Stage 0/1: random bounded MLPs; Stage 2: 5-profile Architect)
            # ---------------------------------------------------------------
            t_roll0 = time.perf_counter()
            # Each entry: (episodes_for_policy, flat_params_cpu, strategy_id, dial_profile)
            policy_groups: list[tuple[list[EpisodeTrajectory], torch.Tensor, int, str]] = []

            active_profiles = resolve_active_profiles(getattr(args, "active_dials", None))
            if stage < 2:
                num_policies = max(1, int(args.rollouts_per_profile)) * len(active_profiles)
                prof_name = "stage0_rand" if stage == 0 else "stage1_rand"
                for _ in range(num_policies):
                    fp = sample_random_strategy_params(
                        strategy_spec,
                        rng=np_rng,
                        max_row_norm=args.strategy_max_row_norm,
                        max_bias=args.strategy_max_bias,
                    )
                    sid = buffer.register_strategy(fp)
                    eps_p: list[EpisodeTrajectory] = []
                    for _ in range(eps_per_policy):
                        ep = rollout_strategy_episode(
                            train_env,
                            env_spec,
                            wm,
                            skill,
                            fp,
                            strategy_spec,
                            strategy_id=sid,
                            macro_k=args.macro_k,
                            k_max=args.k_max,
                            r_k=args.r_k,
                            gamma=args.gamma,
                            dial_profile=prof_name,
                            deterministic=False,
                            skill_deterministic=True,
                        )
                        buffer.add_episode(ep)
                        total_env_steps += ep.length
                        eps_p.append(ep)
                    policy_groups.append((eps_p, fp, sid, prof_name))
            else:
                # Stage 2: Fixed rollout split across active dial profiles
                use_elite_archive = bool(getattr(args, "use_elite_archive", False))
                stage2_age = max(0, cycle - (int(args.stage0_cycles) + int(args.stage1_cycles)))
                min_s2 = int(getattr(args, "wm_rehearsal_min_stage2_cycles", 5))
                r_rel_th = float(getattr(args, "wm_rehearsal_r_rel_thresh", 0.35))
                z_rel_th = float(getattr(args, "wm_rehearsal_z_rel_thresh", 0.65))
                jumpy_trusted_pre = (
                    jumpy is not None
                    and stage2_age >= min_s2
                    and (r_rel_th <= 0.0 or last_jumpy_r_rel <= r_rel_th)
                    and (z_rel_th <= 0.0 or last_jumpy_z_rel <= z_rel_th)
                )
                screen_mult = int(getattr(args, "screen_candidates_mult", 1))
                if jumpy_trusted_pre and screen_mult > 1:
                    z_scr = buffer.sample_recent_states(
                        min(24, max(8, args.arch_states)),
                        np_rng,
                        recency_episodes=args.critic_recency_episodes,
                        device=device,
                    )
                    synth_params, dial_ids_cycle = screen_strategy_candidates(
                        architect,
                        jumpy,
                        critic,
                        feas,
                        z_scr,
                        rollouts_per_profile=max(1, int(args.rollouts_per_profile)),
                        candidate_mult=screen_mult,
                        elite_params=elites.params_tensor(device=device) if use_elite_archive else None,
                        horizon=max(1, int(getattr(args, "wm_rehearsal_horizon", 2))),
                        macro_k=args.macro_k,
                        r_k=args.r_k,
                        gamma=args.gamma,
                        sigma_q_clip=args.arch_sigma_q_clip,
                        skill_weight_scale=args.arch_skill_scale,
                        div_weight_scale=args.arch_div_scale,
                        wm_curiosity_scale=float(getattr(args, "wm_curiosity_scale", 0.0)),
                        use_traj_diversity=bool(getattr(args, "traj_diversity", True)),
                        profiles=active_profiles,
                    )
                    prof_names_cycle = [DIAL_PROFILES[did].name for did in dial_ids_cycle]
                elif bool(getattr(args, "continuous_dials", False)):
                    n_pols = max(1, int(args.rollouts_per_profile)) * max(1, len(active_profiles))
                    dial_vecs_cycle = sample_continuous_dials(
                        n_pols,
                        exploit_frac=0.25,
                        device=device,
                    )
                    with torch.no_grad():
                        synth_params = architect.sample_strategies(dial_vecs_cycle, device=device)  # [B, P]
                    prof_names_cycle = [label_continuous_dial(dial_vecs_cycle[bi]) for bi in range(n_pols)]
                else:
                    dial_ids_cycle = []
                    for prof in active_profiles:
                        for _ in range(max(1, int(args.rollouts_per_profile))):
                            dial_ids_cycle.append(prof.index)
                    with torch.no_grad():
                        synth_params = architect.sample_strategies(dial_ids_cycle, device=device)  # [B, P]
                    prof_names_cycle = [DIAL_PROFILES[did].name for did in dial_ids_cycle]

                for bi, prof_name in enumerate(prof_names_cycle):
                    fp = synth_params[bi].detach().cpu()
                    sid = buffer.register_strategy(fp)
                    eps_p = []
                    for _ in range(eps_per_policy):
                        ep = rollout_strategy_episode(
                            train_env,
                            env_spec,
                            wm,
                            skill,
                            fp,
                            strategy_spec,
                            strategy_id=sid,
                            macro_k=args.macro_k,
                            k_max=args.k_max,
                            r_k=args.r_k,
                            gamma=args.gamma,
                            dial_profile=prof_name,
                            deterministic=False,
                            skill_deterministic=True,
                        )
                        buffer.add_episode(ep)
                        total_env_steps += ep.length
                        eps_p.append(ep)
                    policy_groups.append((eps_p, fp, sid, prof_name))

            # Vectorized pre-update telemetry pass across all policies in one batch
            use_elite_archive = bool(getattr(args, "use_elite_archive", False))
            shared_anc = buffer.sample_recent_wm_anchors(
                wm,
                min(32, max(8, args.arch_states)),
                np_rng,
                recency_episodes=args.critic_recency_episodes,
                macro_k=args.macro_k,
                device=device,
            )
            shared_z = shared_anc["z"]
            elite_params_t = elites.params_tensor(device=device) if use_elite_archive else None
            all_fps = torch.stack([g[1] for g in policy_groups], dim=0).to(device)  # [B_p, P]
            z0_list = []
            dz0_list = []
            for eps_p, _, _, _ in policy_groups:
                ep0 = eps_p[0]
                z0_list.append(torch.from_numpy(ep0.z[0]))
                if ep0.macro_transitions:
                    dz0_list.append(torch.from_numpy(ep0.macro_transitions[0].dz_tau))
                else:
                    dz0_list.append(torch.zeros_like(z0_list[-1]))
            z0_b = torch.stack(z0_list, dim=0).unsqueeze(1).to(device)    # [B_p, 1, d_z]
            dz0_b = torch.stack(dz0_list, dim=0).unsqueeze(1).to(device)  # [B_p, 1, d_z]

            with torch.no_grad():
                from phase1_strategy import compute_wm_zero_action_drift

                q0_b, _ = critic.forward_mean_std(all_fps, z0_b, dz0_b)  # [B_p, 1]
                pred_q0_list = q0_b.squeeze(-1).cpu().tolist()
                noise_dim_s = max(0, int(strategy_spec.layer_dims[0]) - int(shared_z.shape[-1]))
                # Evaluate between-policy diversity on the deterministic core strategy S(z, 0)
                # so policies cannot look diverse solely via orthogonal W_eps noise mappings.
                s_dz_all, _ = batched_strategy_dist(
                    all_fps, strategy_spec, shared_z, r_k=args.r_k, deterministic=True
                )  # [B_p, M_s, d_z]
                shared_drift = compute_wm_zero_action_drift(
                    shared_z, wm, shared_anc["e"], shared_anc["h"], macro_k=args.macro_k
                ).unsqueeze(0)  # [1, M_s, d_z]
                s_dz_eff = s_dz_all - shared_drift
                u_all = s_dz_eff / torch.sqrt(s_dz_eff.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                ref_params_t = elite_params_t
                ref_idx: list[int] | None = None
                if ref_params_t is None:
                    ref_idx = [i for i, g in enumerate(policy_groups) if g[3] in ("exploit", "safe-feasible")]
                    if ref_idx:
                        ref_params_t = all_fps[ref_idx]
                if ref_params_t is not None and ref_params_t.shape[0] > 0:
                    e_z = shared_z.unsqueeze(0).expand(ref_params_t.shape[0], -1, -1)
                    ref_dz_shared, _ = batched_strategy_dist(
                        ref_params_t, strategy_spec, e_z, r_k=args.r_k, deterministic=True
                    )
                    ref_dz_eff = ref_dz_shared - shared_drift
                    u_ref = ref_dz_eff / torch.sqrt(ref_dz_eff.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                    cos_ref = (u_all.unsqueeze(1) * u_ref.unsqueeze(0)).sum(dim=-1).clamp(-1.0, 1.0)
                    d_el = (0.5 * (1.0 - cos_ref)).mean(dim=-1)  # [B_p, R] in [0, 1]
                    if ref_idx is not None and len(ref_idx) > 1:
                        for j_ref, i_pol in enumerate(ref_idx):
                            d_el[i_pol, j_ref] = 1e9
                    bdist_list = d_el.min(dim=-1).values.cpu().tolist()
                else:
                    bdist_list = [0.0] * len(policy_groups)

                # Online real executed action diversity (`act_div` in [0, 1]) across peers on shared_z at eps=0
                B_p, M_s, _ = s_dz_all.shape
                z_rep_div = shared_z.unsqueeze(0).expand(B_p, M_s, -1).reshape(B_p * M_s, -1)
                zc_rep_div = (shared_z.unsqueeze(0) + s_dz_all).reshape(B_p * M_s, -1)
                acts_div = skill.act(z_rep_div, zc_rep_div, deterministic=True)
                if env_spec["action_type"] == "discrete":
                    a_bm = acts_div.view(B_p, M_s)
                    pair_act = (a_bm.unsqueeze(1) != a_bm.unsqueeze(0)).float().mean(dim=-1)  # [B_p, B_p] in [0, 1]
                else:
                    a_bm = acts_div.view(B_p, M_s, -1)
                    pair_act = 0.5 * (a_bm.unsqueeze(1) - a_bm.unsqueeze(0)).abs().mean(dim=(-1, -2))  # [B_p, B_p] in [0, 1]
                act_div_list: list[float] = []
                for i_pol, grp_i in enumerate(policy_groups):
                    peer_idxs = [j for j, grp_j in enumerate(policy_groups) if j != i_pol and grp_j[3] == grp_i[3]]
                    if peer_idxs:
                        act_div_list.append(float(pair_act[i_pol, peer_idxs].mean().item()))
                    else:
                        act_div_list.append(0.0)
                if B_p >= 2:
                    off_diag = ~torch.eye(B_p, device=device, dtype=torch.bool)
                    cycle_act_div = float(pair_act[off_diag].mean().item())
                else:
                    cycle_act_div = 0.0

                # Within-policy stochasticity (`pol_stoch` in [0, 1]): action spread of SAME policy across 2 independent scaled eps draws
                if noise_dim_s > 0:
                    s_dz_sto1, _ = batched_strategy_dist(
                        all_fps, strategy_spec, shared_z, r_k=args.r_k, shared_eps=True
                    )
                    s_dz_sto2, _ = batched_strategy_dist(
                        all_fps, strategy_spec, shared_z, r_k=args.r_k, shared_eps=True
                    )
                    acts_sto1 = skill.act(
                        z_rep_div,
                        (shared_z.unsqueeze(0) + s_dz_sto1).reshape(B_p * M_s, -1),
                        deterministic=True,
                    )
                    acts_sto2 = skill.act(
                        z_rep_div,
                        (shared_z.unsqueeze(0) + s_dz_sto2).reshape(B_p * M_s, -1),
                        deterministic=True,
                    )
                    if env_spec["action_type"] == "discrete":
                        cycle_pol_stoch = float((acts_sto1 != acts_sto2).float().mean().item())
                    else:
                        cycle_pol_stoch = float(0.5 * (acts_sto1 - acts_sto2).abs().mean().item())
                else:
                    cycle_pol_stoch = 0.0

                # Snapshot pre-update Feasibility predictions on visited control-residual pairs (for Skill Frontier Yield)
                pre_feas_preds: list[tuple[float, float]] = []
                for eps_p, _, _, _ in policy_groups:
                    atts = [a for ep in eps_p for a in ep.attempts]
                    if atts:
                        zs = torch.from_numpy(np.stack([a.z_start for a in atts])).to(device)
                        zc = torch.from_numpy(
                            np.stack([a.z_start + a.dz_ctrl if getattr(a, "dz_ctrl", None) is not None else a.z_cmd for a in atts])
                        ).to(device)
                        mu_pre, sig_pre = feas.predict_mean_std(zs, zc)
                        pre_feas_preds.append((float(mu_pre.mean().item()), float(sig_pre.mean().item())))
                    else:
                        pre_feas_preds.append((0.0, 0.0))
            t_rollout = time.perf_counter() - t_roll0

            # ---------------------------------------------------------------
            # 2. MoP-JEPA Updates (Stage 0 full; Stage 1+ slow recency-mixed updates by default)
            # ---------------------------------------------------------------
            t_wm0 = time.perf_counter()
            wm_stats: dict[str, float] = {}
            wm_steps = int(args.wm_stage0_steps) if stage == 0 else (0 if wm_frozen else int(args.jepa_slow_steps))
            wm_rec_frac = float(getattr(args, "wm_recency_frac", 0.5))
            wm_train_h = max(1, int(getattr(args, "wm_train_horizon", 8)))
            wm_gamma = float(getattr(args, "wm_gamma", 0.85))
            if wm_steps > 0 and not wm.is_frozen:
                for _ in range(wm_steps):
                    seq_b = buffer.sample_wm_sequences(
                        args.wm_batch_size,
                        args.wm_seq_len,
                        np_rng,
                        device=device,
                        recency_episodes=args.critic_recency_episodes,
                        recency_frac=wm_rec_frac,
                    )
                    optimizers["wm"].zero_grad(set_to_none=True)
                    wm_loss, wm_stats = compute_mop_jepa_loss(
                        wm,
                        seq_b["obs"],
                        seq_b["act"],
                        seq_b["rew"],
                        seq_b["cont"],
                        seq_b["is_first"],
                        train_horizon=wm_train_h,
                        gamma_wm=wm_gamma,
                    )
                    wm_loss.backward()
                    nn.utils.clip_grad_norm_(wm.trainable_parameters(), 5.0)
                    optimizers["wm"].step()
                    slow_tau = float(getattr(args, "wm_slow_ema_tau", -1.0))
                    wm.sync_ema(tau=slow_tau if (stage >= 1 and slow_tau >= 0.0) else args.wm_ema_tau)
                    last_wm_dyn = float(wm_stats.get("wm_dyn", last_wm_dyn))
                    last_wm_cos = float(wm_stats.get("wm_cos", last_wm_cos))
                wm_ref_every = int(getattr(args, "wm_refresh_every", 10))
                if stage >= 1 and wm_ref_every > 0 and ((cycle + 1) % wm_ref_every == 0):
                    buffer.refresh_latents(wm, device=device)
            t_wm = time.perf_counter() - t_wm0

            # ---------------------------------------------------------------
            # 3. Skill Layer (pi_theta, f_psi, f_0): Fastest (2x-4x N_Q) on full long buffer
            #    Optional MoP-JEPA Skill Imagination trains pi_theta ONLY (hard boundary!)
            # ---------------------------------------------------------------
            t_skill0 = time.perf_counter()
            lift_stats: dict[str, float] = {}
            skill_stats: dict[str, float] = {}
            imag_stats: dict[str, float] = {}
            use_inbatch_lift = int(args.skill_negatives) <= 0

            imag_mode = str(getattr(args, "skill_imag_mode", "none"))
            imag_thresh = float(getattr(args, "skill_imag_wm_thresh", 0.5))
            imag_active = (imag_mode != "none") and (imag_thresh <= 0.0 or last_wm_dyn <= imag_thresh)
            imag_h = int(getattr(args, "skill_imag_horizon", 0))
            if imag_h <= 0:
                max_imag_h = 2 * max(4, wm_train_h)
                if int(args.k_max) <= 0:
                    imag_h = max_imag_h
                else:
                    imag_h = min(max(int(args.macro_k), int(args.k_max)), max_imag_h)
            imag_branches = None

            if imag_active and imag_mode in ("hindsight", "both"):
                # Roll out short 1..k imagined branches ONCE per cycle inside frozen MoP-JEPA
                n_br = max(8, int(getattr(args, "skill_imag_branches", 64)))
                prefix_len = min(8, max(2, int(args.wm_seq_len)))
                with torch.no_grad():
                    br_seq = buffer.sample_wm_sequences(n_br, prefix_len, np_rng, device=device)
                    z_pre, h_pre, e_pre, _ = wm.encode_sequence(
                        br_seq["obs"], br_seq["act"], br_seq["is_first"], use_ema=True
                    )
                    imag_branches = rollout_imagined_skill_branches(
                        wm,
                        skill,
                        e_pre[:, -1],
                        h_pre[:, -1],
                        z_pre[:, -1],
                        horizon=imag_h,
                        r_k=args.r_k,
                    )

            imag_weight = float(getattr(args, "skill_imag_weight", 0.5))
            skill_gamma = float(getattr(args, "skill_gamma", 0.99))
            for _ in range(skill_steps):
                hb = sample_hindsight_batch(
                    buffer.episodes,
                    args.skill_batch_size,
                    k_max=args.k_max,
                    gamma=skill_gamma,
                    num_negatives=0 if use_inbatch_lift else int(args.skill_negatives),
                    jitter_scale=args.skill_jitter,
                    rng=np_rng,
                    device=device,
                )
                # HARD BOUNDARY: ContrastiveActionLift trains STRICTLY on real transitions `hb`
                if not args.no_action_lift:
                    optimizers["lift"].zero_grad(set_to_none=True)
                    if use_inbatch_lift:
                        l_loss, lift_stats = lift.bce_loss_inbatch(
                            hb["z_t"], hb["act_vec"], hb["z_pos"], hb["ep_ids"]
                        )
                    else:
                        l_loss, lift_stats = lift.bce_loss(
                            hb["z_t"], hb["act_vec"], hb["z_pos"], hb["z_negs"]
                        )
                    l_loss.backward()
                    nn.utils.clip_grad_norm_(lift.parameters(), 5.0)
                    optimizers["lift"].step()

                optimizers["skill"].zero_grad(set_to_none=True)
                s_loss, skill_stats = compute_skill_wgcsl_loss(
                    skill,
                    lift,
                    hb,
                    tau=args.lift_tau,
                    w_max=args.lift_w_max,
                    use_action_lift=(not args.no_action_lift),
                )
                if imag_branches is not None and imag_weight > 0.0:
                    ih_loss, ih_stats = compute_skill_imagined_hindsight_loss(
                        skill,
                        imag_branches,
                        batch_size=args.skill_batch_size,
                        gamma=skill_gamma,
                        jitter_scale=args.skill_jitter,
                    )
                    s_loss = s_loss + imag_weight * ih_loss
                    imag_stats.update(ih_stats)
                s_loss.backward()
                nn.utils.clip_grad_norm_(skill.parameters(), 5.0)
                optimizers["skill"].step()

            # Optional direct continuous-action backprop of k-step arrival error through frozen MoP-JEPA into pi_theta
            if imag_active and imag_mode in ("backprop", "both") and skill.action_type == "continuous":
                bp_steps = max(1, int(getattr(args, "skill_imag_bp_steps", 8)))
                prefix_len = 6
                seq_needed = prefix_len + imag_h + 1
                for _ in range(bp_steps):
                    with torch.no_grad():
                        bp_seq = buffer.sample_wm_sequences(
                            min(64, args.skill_batch_size), seq_needed, np_rng, device=device
                        )
                        z_all, h_all, e_all, _ = wm.encode_sequence(
                            bp_seq["obs"], bp_seq["act"], bp_seq["is_first"], use_ema=True
                        )
                        # Only keep transitions without an episode reset inside [prefix_len, prefix_len + imag_h]
                        no_reset = (bp_seq["is_first"][:, prefix_len : prefix_len + imag_h + 1] < 0.5).all(dim=1)
                        if not bool(no_reset.any().item()):
                            continue
                        e0_bp = e_all[no_reset, prefix_len - 1]
                        h0_bp = h_all[no_reset, prefix_len - 1]
                        z0_bp = z_all[no_reset, prefix_len - 1]
                        z_goal_bp = z_all[no_reset, prefix_len - 1 + imag_h]
                    optimizers["skill"].zero_grad(set_to_none=True)
                    bp_loss, bp_stats = compute_skill_imagined_backprop_loss(
                        skill, wm, e0_bp, h0_bp, z0_bp, z_goal_bp, horizon=imag_h
                    )
                    (imag_weight * bp_loss).backward()
                    nn.utils.clip_grad_norm_(skill.parameters(), 5.0)
                    optimizers["skill"].step()
                    imag_stats.update(bp_stats)

            imag_stats["imag_active"] = 1.0 if imag_active else 0.0
            imag_stats["last_wm_dyn"] = float(last_wm_dyn) if np.isfinite(last_wm_dyn) else -1.0
            t_skill = time.perf_counter() - t_skill0

            # ---------------------------------------------------------------
            # 4. Feasibility Ensemble (d_hat_e): Baseline (N_Q) STRICTLY on real commanded attempts
            # ---------------------------------------------------------------
            t_feas0 = time.perf_counter()
            feas_stats: dict[str, float] = {}
            if len(buffer.get_recent_attempts()) >= 4:
                for _ in range(n_q):
                    fb = buffer.sample_commanded_attempts(
                        args.feas_batch_size,
                        np_rng,
                        recency_episodes=args.feas_recency_episodes,
                        device=device,
                    )
                    optimizers["feas"].zero_grad(set_to_none=True)
                    f_loss, feas_stats = feas.loss(fb["z_start"], fb["z_ctrl_cmd"], fb["arrival_dist"])
                    f_loss.backward()
                    nn.utils.clip_grad_norm_(feas.parameters(), 5.0)
                    optimizers["feas"].step()

            # Compute post-update Skill Frontier Yield & log per-profile telemetry
            with torch.no_grad():
                for idx_r, (eps_p, fp, sid, prof_name) in enumerate(policy_groups):
                    mean_ret = float(np.mean([ep.total_return for ep in eps_p]))
                    mean_disc = float(np.mean([_discounted_return(ep.rew, args.gamma) for ep in eps_p]))
                    if use_elite_archive:
                        bt = elites.try_insert(
                            sid,
                            fp.detach().cpu().numpy(),
                            mean_ret,
                            prof_name,
                            cycle,
                        )
                    else:
                        bt = False
                    mu_pre, sig_pre = pre_feas_preds[idx_r]
                    atts = [a for ep in eps_p for a in ep.attempts]
                    if atts:
                        zs = torch.from_numpy(np.stack([a.z_start for a in atts])).to(device)
                        zc = torch.from_numpy(
                            np.stack([a.z_start + a.dz_ctrl if getattr(a, "dz_ctrl", None) is not None else a.z_cmd for a in atts])
                        ).to(device)
                        mu_post, sig_post = feas.predict_mean_std(zs, zc)
                        mu_drop = mu_pre - float(mu_post.mean().item())
                        sig_drop = sig_pre - float(sig_post.mean().item())
                        arr_err = float(np.mean([a.arrival_dist for a in atts]))
                        dir_cos_val = float(np.mean([getattr(a, "dir_cos", 0.0) for a in atts]))
                        ctrl_cos_val = float(np.mean([getattr(a, "ctrl_cos", 0.0) for a in atts]))
                    else:
                        mu_drop, sig_drop, arr_err, dir_cos_val, ctrl_cos_val = 0.0, 0.0, 0.0, 0.0, 0.0
                    telemetry.log_rollout(
                        prof_name,
                        ep_return=mean_ret,
                        disc_return=mean_disc,
                        breakthrough=bt,
                        pred_q0=float(pred_q0_list[idx_r]),
                        behavioral_dist=float(bdist_list[idx_r]),
                        arrival_err=arr_err,
                        dir_cos=dir_cos_val,
                        ctrl_cos=ctrl_cos_val,
                        act_div=float(act_div_list[idx_r]),
                        frontier_mu_drop=mu_drop,
                        frontier_sigma_drop=sig_drop,
                    )
            t_feas = time.perf_counter() - t_feas0

            # ---------------------------------------------------------------
            # 4b. Optional Jumpy Macro Predictor: trained STRICTLY on real MacroTransitions
            # ---------------------------------------------------------------
            jumpy_stats: dict[str, float] = {}
            if jumpy is not None and len(buffer.get_recent_macro_transitions()) >= 8:
                j_bs = int(getattr(args, "jumpy_batch_size", 128))
                for _ in range(n_q):
                    jb = buffer.sample_flat_macro_transitions(
                        j_bs,
                        np_rng,
                        recency_episodes=args.critic_recency_episodes,
                        device=device,
                    )
                    optimizers["jumpy"].zero_grad(set_to_none=True)
                    j_loss, jumpy_stats = jumpy.loss(
                        jb["z_tau"], jb["dz_tau"], jb["z_next"], jb["r_k"], jb["done"]
                    )
                    j_loss.backward()
                    nn.utils.clip_grad_norm_(jumpy.parameters(), 5.0)
                    optimizers["jumpy"].step()
                if "jumpy_r_rel_err" in jumpy_stats:
                    last_jumpy_r_rel = float(jumpy_stats["jumpy_r_rel_err"])
                if "jumpy_z_rel_err" in jumpy_stats:
                    last_jumpy_z_rel = float(jumpy_stats["jumpy_z_rel_err"])

            stage2_age = max(0, cycle - (int(args.stage0_cycles) + int(args.stage1_cycles)))
            min_s2 = int(getattr(args, "wm_rehearsal_min_stage2_cycles", 5))
            r_rel_th = float(getattr(args, "wm_rehearsal_r_rel_thresh", 0.35))
            z_rel_th = float(getattr(args, "wm_rehearsal_z_rel_thresh", 0.65))
            jumpy_trusted = (
                jumpy is not None
                and stage >= 2
                and stage2_age >= min_s2
                and (r_rel_th <= 0.0 or last_jumpy_r_rel <= r_rel_th)
                and (z_rel_th <= 0.0 or last_jumpy_z_rel <= z_rel_th)
            )
            if jumpy_stats:
                jumpy_stats["jumpy_trusted"] = 1.0 if jumpy_trusted else 0.0

            # ---------------------------------------------------------------
            # 5. Strategy Critic (Q): Unfrozen in Stage 1+ (Baseline N_Q, recency window)
            #    Optional Critic Weight Coverage mixes varied imagined MLPs WITH real replay
            # ---------------------------------------------------------------
            t_critic0 = time.perf_counter()
            critic_stats: dict[str, float] = {}
            cov_w = float(getattr(args, "critic_coverage_weight", 0.0))
            cov_every = max(1, int(getattr(args, "critic_coverage_every", 4)))
            if stage >= 1 and len(buffer.get_recent_macro_transitions()) >= 4:
                rtg_stats = buffer.sample_recent_rtgs(
                    2048, np_rng, recency_episodes=args.critic_recency_episodes, device=device
                )
                if rtg_stats.numel() >= 4:
                    critic.set_return_stats_from_raw(rtg_stats)
                elite_params_cov = (
                    elites.params_tensor(device=device)
                    if (use_elite_archive and jumpy_trusted and cov_w > 0.0)
                    else None
                )
                mc_w = float(getattr(args, "critic_mc_weight", 0.75))
                td_w = float(getattr(args, "critic_td_weight", 0.25))
                init_w = float(getattr(args, "critic_init_weight", 1.0))
                rank_w = float(getattr(args, "critic_rank_weight", 1.0))
                td_lcb_b = float(getattr(args, "critic_td_lcb_beta", 0.0))
                boot_p = float(getattr(args, "critic_bootstrap_prob", 0.85))
                fresh_frac = float(getattr(args, "critic_fresh_frac", 0.5))
                hist_frac = float(getattr(args, "critic_history_frac", 0.25))
                fresh_eps = max(32, 2 * len(active_profiles) * int(args.rollouts_per_profile) * int(args.episodes_per_policy))
                for q_step in range(n_q):
                    cb = buffer.sample_macro_batch(
                        args.critic_strategies_per_batch,
                        args.critic_trans_per_strategy,
                        np_rng,
                        recency_episodes=args.critic_recency_episodes,
                        fresh_frac=fresh_frac,
                        fresh_episodes=fresh_eps,
                        history_frac=hist_frac,
                        device=device,
                    )
                    optimizers["critic"].zero_grad(set_to_none=True)
                    q_loss, critic_stats = critic.td_loss(
                        cb["flat_params"],
                        cb["z_tau"],
                        cb["dz_tau"],
                        cb["r_k"],
                        cb["z_next"],
                        cb["done"],
                        cb["steps_taken"],
                        rtg=cb["rtg"],
                        init_z=cb["init_z"],
                        init_dz=cb["init_dz"],
                        init_rtg=cb["init_rtg"],
                        tau=cb["tau"],
                        tau_next=cb["tau_next"],
                        init_tau=cb["init_tau"],
                        gamma=args.gamma,
                        mc_weight=mc_w,
                        td_weight=td_w,
                        init_weight=init_w,
                        rank_loss_weight=rank_w,
                        td_lcb_beta=td_lcb_b,
                        bootstrap_prob=boot_p,
                    )
                    if jumpy_trusted and cov_w > 0.0 and (q_step % cov_every == 0):
                        z_cov = buffer.sample_recent_states(
                            max(4, args.critic_trans_per_strategy // 2),
                            np_rng,
                            recency_episodes=args.critic_recency_episodes,
                            device=device,
                        )
                        cov_loss, cov_st = compute_critic_weight_coverage_loss(
                            critic,
                            jumpy,
                            architect,
                            z_cov,
                            num_strategies=args.critic_strategies_per_batch,
                            horizon=max(1, int(getattr(args, "wm_rehearsal_horizon", 2))),
                            macro_k=args.macro_k,
                            r_k=args.r_k,
                            gamma=args.gamma,
                            elite_params=elite_params_cov,
                            max_row_norm=args.strategy_max_row_norm,
                            max_bias=args.strategy_max_bias,
                            rng=np_rng,
                        )
                        q_loss = q_loss + cov_w * cov_loss
                        critic_stats.update(cov_st)
                    q_loss.backward()
                    nn.utils.clip_grad_norm_(critic.members.parameters(), 2.0)
                    optimizers["critic"].step()
                    critic.soft_update_target(tau=args.critic_target_tau)
            t_critic = time.perf_counter() - t_critic0

            # ---------------------------------------------------------------
            # 6. Strategy Architect (A_phi): Unfrozen in Stage 2 (Slowest: 1-5 steps << N_Q)
            # ---------------------------------------------------------------
            t_arch0 = time.perf_counter()
            arch_stats: dict[str, float] = {}
            wm_imag_arch_h = int(getattr(args, "wm_imag_arch_horizon", 0))
            wm_imag_arch_min_cos = float(getattr(args, "wm_imag_arch_min_cos", 0.50))
            wm_imag_arch_temp = float(getattr(args, "wm_imag_arch_temp", 1.0))
            wm_imag_arch_direct_w = float(getattr(args, "wm_imag_arch_direct_weight", 1.0))
            wm_imag_arch_lam = float(getattr(args, "wm_imag_arch_lambda", 1.0))
            max_ep_steps_env = env_spec.get("max_episode_steps", None)
            dt_norm_env = (
                1.0 / float(int(max_ep_steps_env))
                if (max_ep_steps_env is not None and int(max_ep_steps_env) > 0)
                else 0.0
            )
            use_wm_imag_arch = (wm_imag_arch_h > 0) and (
                wm_imag_arch_min_cos <= -1.0 or last_wm_cos >= wm_imag_arch_min_cos
            )
            reh_h = int(getattr(args, "wm_rehearsal_horizon", 0))
            wm_cur_scale = float(getattr(args, "wm_curiosity_scale", 0.0))
            arch_real_scale = float(getattr(args, "arch_realism_scale", 0.0))
            arch_real_samples = int(getattr(args, "arch_realism_samples", 8))
            if stage >= 2:
                elite_params_arch = elites.params_tensor(device=device) if use_elite_archive else None
                for _ in range(arch_steps):
                    if use_wm_imag_arch or arch_real_scale > 0.0:
                        anc = buffer.sample_recent_wm_anchors(
                            wm,
                            args.arch_states,
                            np_rng,
                            recency_episodes=args.critic_recency_episodes,
                            macro_k=args.macro_k,
                            device=device,
                        )
                        z_arch = anc["z"]
                        anc_e, anc_h, anc_dz_real, anc_tau = anc["e"], anc["h"], anc["dz_real"], anc["tau"]
                    else:
                        z_arch = buffer.sample_recent_states(
                            args.arch_states,
                            np_rng,
                            recency_episodes=args.critic_recency_episodes,
                            device=device,
                        )
                        anc_e, anc_h, anc_dz_real, anc_tau = None, None, None, None
                    optimizers["architect"].zero_grad(set_to_none=True)
                    if use_wm_imag_arch:
                        a_loss, arch_stats = compute_architect_wm_rehearsal_loss(
                            architect,
                            wm,
                            skill,
                            critic,
                            feas,
                            anc_e,
                            anc_h,
                            z_arch,
                            elite_params=elite_params_arch,
                            batch_per_profile=args.arch_batch_per_profile,
                            horizon=wm_imag_arch_h,
                            macro_k=args.macro_k,
                            r_k=args.r_k,
                            gamma=args.gamma,
                            sigma_q_clip=args.arch_sigma_q_clip,
                            skill_weight_scale=args.arch_skill_scale,
                            div_weight_scale=args.arch_div_scale,
                            wm_curiosity_scale=wm_cur_scale,
                            discrete_temp=wm_imag_arch_temp,
                            direct_critic_weight=wm_imag_arch_direct_w,
                            imag_lambda=wm_imag_arch_lam,
                            continuous_dials=bool(getattr(args, "continuous_dials", False)),
                            div_mult_max=float(getattr(args, "arch_div_mult_max", 5.0)),
                            tau0=anc_tau,
                            dt_norm=dt_norm_env,
                            profiles=active_profiles,
                        )
                        arch_stats["wm_imag_arch_active"] = 1.0
                    elif jumpy_trusted and (reh_h > 0 or wm_cur_scale > 0.0):
                        a_loss, arch_stats = compute_architect_rehearsal_loss(
                            architect,
                            jumpy,
                            critic,
                            feas,
                            z_arch,
                            elite_params=elite_params_arch,
                            batch_per_profile=args.arch_batch_per_profile,
                            horizon=max(1, reh_h),
                            macro_k=args.macro_k,
                            r_k=args.r_k,
                            gamma=args.gamma,
                            sigma_q_clip=args.arch_sigma_q_clip,
                            skill_weight_scale=args.arch_skill_scale,
                            div_weight_scale=args.arch_div_scale,
                            wm_curiosity_scale=wm_cur_scale,
                            use_traj_diversity=bool(getattr(args, "traj_diversity", True)),
                            profiles=active_profiles,
                            wm=wm if arch_real_scale > 0.0 else None,
                            skill=skill if arch_real_scale > 0.0 else None,
                            anchor_e=anc_e,
                            anchor_h=anc_h,
                            anchor_dz_real=anc_dz_real,
                            realism_weight_scale=arch_real_scale,
                            realism_action_samples=arch_real_samples,
                        )
                    else:
                        a_loss, arch_stats = compute_architect_loss(
                            architect,
                            critic,
                            feas,
                            z_arch,
                            elite_params=elite_params_arch,
                            batch_per_profile=args.arch_batch_per_profile,
                            r_k=args.r_k,
                            sigma_q_clip=args.arch_sigma_q_clip,
                            skill_weight_scale=args.arch_skill_scale,
                            div_weight_scale=args.arch_div_scale,
                            profiles=active_profiles,
                            wm=wm if arch_real_scale > 0.0 else None,
                            skill=skill if arch_real_scale > 0.0 else None,
                            anchor_e=anc_e,
                            anchor_h=anc_h,
                            anchor_dz_real=anc_dz_real,
                            realism_weight_scale=arch_real_scale,
                            realism_action_samples=arch_real_samples,
                            macro_k=args.macro_k,
                        )
                    a_loss.backward()
                    nn.utils.clip_grad_norm_(architect.parameters(), 5.0)
                    optimizers["architect"].step()
            t_arch = time.perf_counter() - t_arch0

            # ---------------------------------------------------------------
            # 7. External Deterministic Evaluation & Atomic Full-State Checkpointing
            # ---------------------------------------------------------------
            t_eval0 = time.perf_counter()
            eval_stats: dict[str, Any] = {}
            target_env_steps = int(getattr(args, "target_env_steps", 0))
            is_last_cycle = (cycle == int(args.total_cycles) - 1) or (
                target_env_steps > 0 and total_env_steps >= target_env_steps
            )
            eval_mode = str(getattr(args, "eval_mode", "fresh"))
            if (args.eval_every > 0 and ((cycle + 1) % int(args.eval_every) == 0 or is_last_cycle)):
                if eval_mode == "elite" and elites.best is not None:
                    eval_fp = torch.from_numpy(elites.best.flat_params)
                    eval_stats = evaluate_phase1(
                        eval_env,
                        env_spec,
                        wm,
                        skill,
                        eval_fp,
                        strategy_spec,
                        num_episodes=args.eval_episodes,
                        macro_k=args.macro_k,
                        r_k=args.r_k,
                        gamma=args.gamma,
                    )
                else:
                    eval_stats = evaluate_phase1_fresh(
                        eval_env,
                        env_spec,
                        wm,
                        skill,
                        critic,
                        feas,
                        architect,
                        buffer,
                        strategy_spec,
                        cycle=cycle,
                        num_episodes=args.eval_episodes,
                        eval_candidates=int(getattr(args, "eval_candidates", 16)),
                        eval_skill_pen=float(getattr(args, "eval_skill_pen", 0.0)),
                        eval_gen_policies=int(getattr(args, "eval_gen_policies", 4)),
                        eval_gen_episodes=int(getattr(args, "eval_gen_episodes", 4)),
                        eval_gen_dial=str(getattr(args, "eval_gen_dial", "exploit")),
                        recency_episodes=args.critic_recency_episodes,
                        arch_states=args.arch_states,
                        macro_k=args.macro_k,
                        r_k=args.r_k,
                        gamma=args.gamma,
                        device=device,
                    )
                if eval_stats["eval_mean"] > best_eval_return:
                    best_eval_return = eval_stats["eval_mean"]
                    save_checkpoint_atomic(
                        best_ckpt_path,
                        build_checkpoint_payload(
                            config=config_dict,
                            cycle=cycle,
                            total_env_steps=total_env_steps,
                            stage=stage,
                            wm_frozen=wm_frozen,
                            best_eval_return=best_eval_return,
                            last_wm_dyn=last_wm_dyn,
                            last_wm_cos=last_wm_cos,
                            last_jumpy_r_rel=last_jumpy_r_rel,
                            last_jumpy_z_rel=last_jumpy_z_rel,
                            r_k_calibrated=r_k_calibrated,
                            wm=wm,
                            skill=skill,
                            lift=lift,
                            feas=feas,
                            critic=critic,
                            architect=architect,
                            jumpy=jumpy,
                            optimizers=optimizers,
                            buffer=buffer,
                            elites=elites,
                            telemetry=telemetry,
                            np_rng=np_rng,
                            train_env=train_env,
                        ),
                    )
            t_eval = time.perf_counter() - t_eval0

            t_ckpt0 = time.perf_counter()
            if (args.ckpt_every > 0 and ((cycle + 1) % int(args.ckpt_every) == 0 or is_last_cycle)):
                save_checkpoint_atomic(
                    latest_ckpt_path,
                    build_checkpoint_payload(
                        config=config_dict,
                        cycle=cycle,
                        total_env_steps=total_env_steps,
                        stage=stage,
                        wm_frozen=wm_frozen,
                        best_eval_return=best_eval_return,
                        last_wm_dyn=last_wm_dyn,
                        last_wm_cos=last_wm_cos,
                        last_jumpy_r_rel=last_jumpy_r_rel,
                        last_jumpy_z_rel=last_jumpy_z_rel,
                        r_k_calibrated=r_k_calibrated,
                        wm=wm,
                        skill=skill,
                        lift=lift,
                        feas=feas,
                        critic=critic,
                        architect=architect,
                        jumpy=jumpy,
                        optimizers=optimizers,
                        buffer=buffer,
                        elites=elites,
                        telemetry=telemetry,
                        np_rng=np_rng,
                        train_env=train_env,
                    ),
                )
            t_ckpt = time.perf_counter() - t_ckpt0

            cycle_dt = time.perf_counter() - c_t0
            cycle_env_steps = total_env_steps - steps_before_cycle
            timing = {
                "rollout": round(t_rollout, 3),
                "wm": round(t_wm, 3),
                "skill": round(t_skill, 3),
                "feas": round(t_feas, 3),
                "critic": round(t_critic, 3),
                "arch": round(t_arch, 3),
                "eval": round(t_eval, 3),
                "ckpt": round(t_ckpt, 3),
                "cycle_env_steps": int(cycle_env_steps),
                "steps_per_sec": round(cycle_env_steps / max(cycle_dt, 1e-6), 1),
            }
            prof_summary = telemetry.summarize()
            cycle_rets = [float(np.mean([ep.total_return for ep in g[0]])) for g in policy_groups]
            if len(cycle_rets) >= 4 and len(pred_q0_list) == len(cycle_rets):
                q_arr = np.asarray(pred_q0_list, dtype=np.float64)
                r_arr = np.asarray(cycle_rets, dtype=np.float64)
                if q_arr.std() > 1e-6 and r_arr.std() > 1e-6:
                    critic_stats["q_corr"] = float(np.corrcoef(q_arr, r_arr)[0, 1])
                else:
                    critic_stats["q_corr"] = 0.0
            cycle_atts = [a for g in policy_groups for ep in g[0] for a in ep.attempts]
            dkm_list: list[np.ndarray] = []
            if int(args.k_max) <= 0:
                # Uncapped soft horizon: measure empirical p90 episode-span reach max_{t'>t} ||z_{t'}-z_t||_2
                for ep in buffer.episodes[-64:]:
                    n_z_ep = ep.z.shape[0]
                    if n_z_ep > 1:
                        t_starts = np.linspace(0, n_z_ep - 2, min(16, n_z_ep - 1), dtype=np.int64)
                        spans = [
                            float(np.linalg.norm(ep.z[t0 + 1 :] - ep.z[t0 : t0 + 1], axis=-1).max())
                            for t0 in t_starts
                        ]
                        dkm_list.append(np.asarray(spans, dtype=np.float32))
            else:
                k_win_m = max(1, int(args.macro_k), int(args.k_max))
                for ep in buffer.episodes[-64:]:
                    if ep.z.shape[0] > 1:
                        k_ep = min(k_win_m, ep.z.shape[0] - 1)
                        dkm_list.append(np.linalg.norm(ep.z[k_ep:] - ep.z[:-k_ep], axis=-1))
            r_kmax = (
                max(float(np.percentile(np.concatenate(dkm_list, axis=0), 90)), 1e-3)
                if dkm_list
                else max(float(args.r_k), 1e-3)
            )
            cmd_norms_c = [
                float(np.linalg.norm(a.dz_ctrl if getattr(a, "dz_ctrl", None) is not None else (a.z_cmd - a.z_start)))
                for a in cycle_atts
            ]
            cycle_cmd_sat = (
                float(np.mean([1.0 if cn > 3.0 * r_kmax else 0.0 for cn in cmd_norms_c]))
                if cmd_norms_c
                else float("nan")
            )
            cycle_cmd_norm_ratio = (
                float(np.mean(cmd_norms_c)) / max(float(args.r_k), 1e-3)
                if cmd_norms_c
                else float("nan")
            )
            cycle_cmd_kmax_ratio = (
                float(np.mean(cmd_norms_c)) / r_kmax
                if cmd_norms_c
                else float("nan")
            )
            cycle_dir_cos = float(np.mean([getattr(a, "dir_cos", 0.0) for a in cycle_atts])) if cycle_atts else float("nan")
            has_ctrl_res = bool(cycle_atts and getattr(cycle_atts[0], "dz_ctrl", None) is not None)
            rec = {
                "cycle": int(cycle),
                "stage": int(stage),
                "total_env_steps": int(total_env_steps),
                "episodes": int(buffer.num_episodes),
                "policies_per_cycle": len(policy_groups),
                "wm_frozen": bool(wm_frozen),
                "cycle_sec": round(cycle_dt, 3),
                "timing": timing,
                "cycle_ret_mean": float(np.mean(cycle_rets)) if cycle_rets else float("nan"),
                "cycle_ret_max": float(np.max(cycle_rets)) if cycle_rets else float("nan"),
                "cycle_act_div": float(cycle_act_div),
                "cycle_pol_stoch": float(cycle_pol_stoch),
                "cycle_dir_cos": float(cycle_dir_cos),
                **(
                    {"cycle_ctrl_cos": float(np.mean([getattr(a, "ctrl_cos", 0.0) for a in cycle_atts]))}
                    if has_ctrl_res
                    else {}
                ),
                "cycle_cmd_sat": float(cycle_cmd_sat),
                "cycle_cmd_norm_ratio": float(cycle_cmd_norm_ratio),
                "cycle_cmd_kmax_ratio": float(cycle_cmd_kmax_ratio),
                "r_k": float(args.r_k),
                "r_kmax": float(r_kmax),
                "best_elite_ret": float(elites.best.empirical_return) if elites.best else float("nan"),
                "best_eval_return": float(best_eval_return) if best_eval_return > -1e18 else float("nan"),
                "wm": wm_stats,
                "jumpy": jumpy_stats,
                "lift": lift_stats,
                "skill": skill_stats,
                "imag": imag_stats,
                "feas": feas_stats,
                "critic": critic_stats,
                "architect": arch_stats,
                "eval": eval_stats,
                "profiles": prof_summary,
            }
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            last_summary = rec

            # Compact single-line progress + timing profile summary
            if eval_stats:
                gen_str = (
                    f" gen={eval_stats['eval_gen_mean']:.1f}±{eval_stats['eval_gen_pol_std']:.1f}"
                    if "eval_gen_mean" in eval_stats
                    else ""
                )
                eval_str = f" | EVAL mean={eval_stats['eval_mean']:.1f} iqm={eval_stats['eval_iqm']:.1f}{gen_str}"
            else:
                eval_str = ""
            top_str = (
                f"elite={rec['best_elite_ret']:7.1f}"
                if use_elite_archive
                else f"max={rec['cycle_ret_max']:7.1f}"
            )
            q_r_str = f" q_r={critic_stats['q_corr']:+.2f}" if "q_corr" in critic_stats else ""
            print(
                f"[c={cycle:03d} S{stage} steps={total_env_steps:7d} {cycle_dt:5.1f}s "
                f"(r={t_rollout:.1f} w={t_wm:.1f} s={t_skill:.1f} q={t_critic:.1f} a={t_arch:.1f})] "
                f"ret={rec['cycle_ret_mean']:7.1f} {top_str} | "
                f"sk_l={skill_stats.get('skill_loss', 0.0):.3f} lift={lift_stats.get('lift_mean', 0.0):+.2f} "
                f"arr={feas_stats.get('feas_true_mean', 0.0):.3f} "
                f"q_td={critic_stats.get('q_td_mae', 0.0):.2f}{q_r_str} "
                f"J={arch_stats.get('arch_J', 0.0):.2f}{eval_str}",
                flush=True,
            )
            if is_last_cycle:
                break

        summary_path = os.path.join(args.out_dir, "summary.json")
        summary_out = {
            "env": args.env,
            "seed": args.seed,
            "total_cycles": int(args.total_cycles),
            "total_env_steps": int(total_env_steps),
            "elapsed_sec": round(time.time() - t_start, 2),
            "best_eval_return": float(best_eval_return) if best_eval_return > -1e18 else None,
            "best_elite_return": float(elites.best.empirical_return) if elites.best else None,
            "last_cycle": last_summary,
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_out, f, indent=2)
        return summary_out
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    train_phase1()
