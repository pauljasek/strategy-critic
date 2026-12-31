"""Compare eval policy selection strategies on saved Phase 1 checkpoints.

Evaluates on the same fixed deterministic eval seeds (base_seed=10000, 16 episodes):
  1. elites.best (legacy)
  2. exploit (xi=0) — single fresh deterministic policy
  3. safe-feasible (xi=0) — single fresh deterministic policy
  4. exploit (critic top-1 of K=16) — best-of-16 fresh exploit policies scored by Q - 0.25*sigma_Q
  5. safe-feasible (critic top-1 of K=16) — best-of-16 fresh safe-feasible scored by Q - 0.5*mu_skill/r_k
  6. exploit (4 policies x 4 eps) — multi-policy eval (16 total eps)
  7. safe-feasible (4 policies x 4 eps) — multi-policy eval (16 total eps)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mop_jepa import MoPJEPAWorldModel, Phase1ReplayBuffer, inspect_env_spec, make_phase1_env
from phase1_strategy import (
    DIAL_NAME_TO_PROFILE,
    Phase1StrategyCriticEnsemble,
    StrategyArchitect,
    batched_strategy_dist,
    build_strategy_spec,
)
from skill_layer import FeasibilityEnsemble, SkillController
from train_phase1 import EliteArchive, evaluate_phase1, rollout_strategy_episode


@torch.no_grad()
def score_candidates(
    params: torch.Tensor,
    critic: Phase1StrategyCriticEnsemble,
    feas: FeasibilityEnsemble,
    z_states: torch.Tensor,
    *,
    r_k: float,
    beta_q: float = -0.25,
    skill_pen: float = 0.0,
) -> torch.Tensor:
    """Score [K, P] candidate strategy policies on [M, d_z] recent replay states."""
    K = params.shape[0]
    M = z_states.shape[0]
    z_rep = z_states.unsqueeze(0).expand(K, M, -1)
    mu_dz, _ = batched_strategy_dist(params, critic.graph_spec, z_rep, r_k=r_k)
    q_mean, q_std = critic.forward_mean_std(params, z_rep, mu_dz, use_target=False)
    q_m = q_mean.mean(dim=-1)
    q_s = q_std.mean(dim=-1)
    score = q_m + float(beta_q) * q_s
    if skill_pen != 0.0:
        z_flat = z_rep.reshape(K * M, -1)
        dz_flat = mu_dz.reshape(K * M, -1)
        mu_f, _ = feas.predict_mean_std(z_flat, z_flat + dz_flat)
        mu_skill = mu_f.view(K, M).mean(dim=-1) / max(float(r_k), 1e-3)
        q_scale = torch.clamp(q_m.std(unbiased=False), min=max(0.1 * float(q_m.abs().mean().item()), 1.0))
        score = score - float(skill_pen) * q_scale * mu_skill
    return score


@torch.no_grad()
def eval_multi_policy(
    eval_env,
    env_spec: dict[str, Any],
    wm: MoPJEPAWorldModel,
    skill: SkillController,
    params_batch: torch.Tensor,
    strategy_spec,
    *,
    episodes_per_policy: int = 4,
    base_seed: int = 10000,
    macro_k: int = 8,
    r_k: float = 2.0,
    gamma: float = 0.99,
) -> dict[str, float]:
    per_pol_means = []
    all_rets = []
    idx = 0
    for pi in range(params_batch.shape[0]):
        fp = params_batch[pi].cpu()
        p_rets = []
        for _ in range(episodes_per_policy):
            ep = rollout_strategy_episode(
                eval_env,
                env_spec,
                wm,
                skill,
                fp,
                strategy_spec,
                strategy_id=-1,
                macro_k=macro_k,
                r_k=r_k,
                gamma=gamma,
                dial_profile="eval",
                deterministic=True,
                eval_seed=int(base_seed + idx),
            )
            p_rets.append(ep.total_return)
            all_rets.append(ep.total_return)
            idx += 1
        per_pol_means.append(float(np.mean(p_rets)))
    rets = np.asarray(all_rets, dtype=np.float64)
    s = np.sort(rets)
    q1 = len(s) // 4
    q3 = max(q1 + 1, len(s) - q1)
    return {
        "eval_mean": float(rets.mean()),
        "eval_iqm": float(s[q1:q3].mean()),
        "eval_std": float(rets.std(ddof=0)),
        "pol_std": float(np.std(per_pol_means)),
        "pol_best": float(np.max(per_pol_means)),
        "pol_worst": float(np.min(per_pol_means)),
    }


def evaluate_checkpoint(ckpt_path: str, num_episodes: int = 16, k_candidates: int = 16) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    eval_env = make_phase1_env(
        cfg["env"],
        enable_wind=cfg.get("enable_wind", True),
        wind_power=cfg.get("wind_power", 15.0),
        turbulence_power=cfg.get("turbulence_power", 1.5),
        enable_gust=cfg.get("enable_gust", False),
        max_episode_steps=cfg.get("max_episode_steps"),
    )
    env_spec = inspect_env_spec(eval_env)

    wm = MoPJEPAWorldModel(
        d_obs=env_spec["obs_dim"],
        d_act=env_spec["action_dim"],
        d_e=cfg["d_e"],
        d_m=cfg["d_m"],
        d_h=cfg["d_h"],
        n_modes=cfg["n_modes"],
        action_type=env_spec["action_type"],
    )
    d_z = wm.d_z
    skill = SkillController(
        d_z=d_z,
        action_dim=env_spec["action_dim"],
        action_type=env_spec["action_type"],
        hidden_dim=cfg["skill_hidden"],
        r_max=cfg["r_max"],
    )
    feas = FeasibilityEnsemble(
        d_z=d_z,
        num_members=cfg["feas_members"],
        hidden_dim=cfg["skill_hidden"],
        r_max=cfg["r_max"],
    )
    strategy_spec = build_strategy_spec(d_z=d_z, hidden_dim=cfg["strategy_hidden"], activation="tanh")
    critic = Phase1StrategyCriticEnsemble(
        graph_spec=strategy_spec,
        d_z=d_z,
        num_members=cfg["critic_members"],
        d_model=cfg["critic_d_model"],
        num_layers=cfg["critic_layers"],
        num_heads=cfg["critic_heads"],
        q_hidden_dim=cfg["critic_q_hidden"],
        critic_arch="hier_gt",
        r_k=cfg["r_k"],
    )
    architect = StrategyArchitect(
        graph_spec=strategy_spec,
        seed_dim=cfg["arch_seed_dim"],
        hidden_dim=cfg["arch_hidden"],
        max_row_norm=cfg["strategy_max_row_norm"],
        max_bias=cfg["strategy_max_bias"],
    )

    wm.load_state_dict(ckpt["models"]["wm"])
    skill.load_state_dict(ckpt["models"]["skill"])
    feas.load_state_dict(ckpt["models"]["feas"])
    critic.load_state_dict(ckpt["models"]["critic"])
    architect.load_state_dict(ckpt["models"]["architect"])
    wm.eval(); skill.eval(); feas.eval(); critic.eval(); architect.eval()

    elites = EliteArchive(max_size=cfg["elite_archive_size"])
    elites.load_state_dict(ckpt["elites"])

    buf_st = ckpt["buffer"]
    buf = Phase1ReplayBuffer(max_episodes=int(buf_st["max_episodes"]))
    buf.critic_recency_episodes = int(buf_st["critic_recency_episodes"])
    buf.feas_recency_episodes = int(buf_st["feas_recency_episodes"])
    buf.episodes = buf_st["episodes"]
    buf.strategy_params = buf_st["strategy_params"]

    rng_np = np.random.default_rng(12345)
    z_states = buf.sample_recent_states(32, rng_np, recency_episodes=cfg.get("critic_recency_episodes", 400), device="cpu")
    r_k = float(cfg["r_k"])
    macro_k = int(cfg["macro_k"])
    gamma = float(cfg["gamma"])

    print(f"\n=== {ckpt_path} | env={cfg['env']} | cycle={ckpt['cycle']} | steps={ckpt['total_env_steps']:,} | r_k={r_k:.2f} ===")
    t0 = time.perf_counter()

    def run_single(label: str, fp: torch.Tensor) -> None:
        st = evaluate_phase1(
            eval_env, env_spec, wm, skill, fp.cpu(), strategy_spec,
            num_episodes=num_episodes, base_seed=10000, macro_k=macro_k, r_k=r_k, gamma=gamma,
        )
        print(f"  {label:<32s} mean={st['eval_mean']:7.1f}  iqm={st['eval_iqm']:7.1f}  std={st['eval_std']:6.1f}  p10={st['eval_p10']:7.1f}  p90={st['eval_p90']:7.1f}")

    if elites.best is not None:
        run_single(f"elites.best (1-ep={elites.best.empirical_return:.1f})", torch.from_numpy(elites.best.flat_params))

    with torch.no_grad():
        xi0 = torch.zeros((1, architect.seed_dim), dtype=torch.float32)
        for name in ("exploit", "safe-feasible"):
            did = torch.tensor([DIAL_NAME_TO_PROFILE[name].index], dtype=torch.long)
            fp0 = architect(xi0, did)[0]
            run_single(f"{name} (xi=0, 1x{num_episodes})", fp0)

        g = torch.Generator(device="cpu").manual_seed(999)
        for name, bq, sp in (("exploit", -0.25, 0.0), ("safe-feasible", -0.25, 0.5)):
            did = DIAL_NAME_TO_PROFILE[name].index
            cands = architect.sample_strategies([did] * k_candidates, device="cpu", rng=g)
            scores = score_candidates(cands, critic, feas, z_states, r_k=r_k, beta_q=bq, skill_pen=sp)
            best_idx = int(torch.argmax(scores).item())
            run_single(f"{name} (critic top1/{k_candidates}, 1x{num_episodes})", cands[best_idx])

            # Multi-policy eval: 4 fresh policies x 4 eps (same 16-ep budget)
            n_pol = 4
            epp = max(1, num_episodes // n_pol)
            m_st = eval_multi_policy(
                eval_env, env_spec, wm, skill, cands[:n_pol], strategy_spec,
                episodes_per_policy=epp, base_seed=10000, macro_k=macro_k, r_k=r_k, gamma=gamma,
            )
            print(
                f"  {f'{name} ({n_pol}pol x {epp}ep)':<32s} mean={m_st['eval_mean']:7.1f}  iqm={m_st['eval_iqm']:7.1f}  "
                f"std={m_st['eval_std']:6.1f}  pol_std={m_st['pol_std']:5.1f}  [min={m_st['pol_worst']:6.1f}, max={m_st['pol_best']:6.1f}]"
            )

    eval_env.close()
    print(f"  [elapsed {time.perf_counter() - t0:.1f}s]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--k-candidates", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(1)
    for p in args.ckpts:
        evaluate_checkpoint(p, num_episodes=args.episodes, k_candidates=args.k_candidates)


if __name__ == "__main__":
    main()
