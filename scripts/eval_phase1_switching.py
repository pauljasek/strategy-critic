"""Offline benchmark of Mid-Episode Macro-Step Policy Switching on saved Phase 1 checkpoints.

Pre-encodes a pool of K fresh Architect strategies ONCE through each Graph Transformer
Critic member (`encode_strategy`), then switches among them at k-step macro boundaries
via fast cached Q-head + Feasibility scoring:
    score_i(z_tau) = Q_mean(z_tau, S_i(z_tau), S_i) - 0.25 * sigma_Q - skill_pen * q_scale * mu_skill / r_k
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

from mop_jepa import (
    MoPJEPAWorldModel,
    Phase1ReplayBuffer,
    action_to_vec,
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
)
from skill_layer import FeasibilityEnsemble, SkillController
from train_phase1 import evaluate_phase1


@torch.no_grad()
def evaluate_switching_pool(
    eval_env,
    env_spec: dict[str, Any],
    wm: MoPJEPAWorldModel,
    skill: SkillController,
    critic: Phase1StrategyCriticEnsemble,
    feas: FeasibilityEnsemble,
    pool_params: torch.Tensor,
    strategy_spec,
    *,
    num_episodes: int = 16,
    base_seed: int = 10000,
    macro_k: int = 8,
    r_k: float = 2.0,
    skill_pen: float = 0.5,
    hysteresis_frac: float = 0.0,
    switch_every_macro: int = 1,
) -> dict[str, float]:
    """Run deterministic eval episodes with k-step macro-boundary Critic-guided policy switching."""
    K = pool_params.shape[0]
    # Pre-encode all K strategy graphs ONCE per pool (amortizes GT cost to ~0 per step!)
    readouts = [m.encode_strategy(pool_params) for m in critic.members]  # list of [K, D]
    action_type = env_spec["action_type"]
    action_dim = env_spec["action_dim"]
    act_low = env_spec["act_low"]
    act_high = env_spec["act_high"]
    r_scale = max(float(r_k), 1e-3)

    returns: list[float] = []
    switches_per_ep: list[float] = []
    unique_used: list[int] = []

    for ei in range(int(num_episodes)):
        obs, _ = eval_env.reset(seed=int(base_seed + ei))
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        zero_act = torch.zeros(1, action_dim, dtype=torch.float32)
        h_t = wm.init_hidden(1, device="cpu")
        z_t, h_t, _ = wm.step_belief(
            torch.from_numpy(obs).unsqueeze(0),
            zero_act,
            h_t,
            is_first=True,
            use_ema=True,
        )
        z_cur = z_t[0]
        total_return = 0.0
        terminated = False
        truncated = False
        cur_idx = -1
        ep_switches = 0
        used_set: set[int] = set()
        macro_idx = 0

        while not (terminated or truncated):
            z_tau = z_cur
            if cur_idx < 0 or (macro_idx % max(1, int(switch_every_macro)) == 0):
                z_k = z_tau.view(1, 1, -1).expand(K, 1, -1)  # [K, 1, d_z]
                mu_dz, _ = batched_strategy_dist(pool_params, strategy_spec, z_k, r_k=r_k)  # [K, 1, d_z]
                qs = torch.stack(
                    [m.q_head(ro, z_k, mu_dz).squeeze(-1) for m, ro in zip(critic.members, readouts)],
                    dim=-1,
                )  # [K, E]
                q_m = qs.mean(dim=-1)
                q_s = torch.sqrt(qs.var(dim=-1, unbiased=False) + 1e-6)
                q_scale = torch.clamp(q_m.std(unbiased=False), min=max(0.1 * float(q_m.abs().mean().item()), 1.0))
                score = q_m - 0.25 * q_s
                if float(skill_pen) != 0.0:
                    z_f = z_k.squeeze(1)
                    dz_f = mu_dz.squeeze(1)
                    mu_f, _ = feas.predict_mean_std(z_f, z_f + dz_f)
                    score = score - float(skill_pen) * q_scale * (mu_f / r_scale)

                best_idx = int(torch.argmax(score).item())
                if cur_idx < 0:
                    cur_idx = best_idx
                elif best_idx != cur_idx:
                    margin = float(hysteresis_frac) * float(q_scale.item())
                    if float(score[best_idx].item()) > float(score[cur_idx].item()) + margin:
                        cur_idx = best_idx
                        ep_switches += 1
                dz_tau = mu_dz[cur_idx, 0]
            else:
                z_1 = z_tau.view(1, 1, -1)
                mu_1, _ = batched_strategy_dist(pool_params[cur_idx : cur_idx + 1], strategy_spec, z_1, r_k=r_k)
                dz_tau = mu_1[0, 0]

            used_set.add(cur_idx)
            z_cmd = z_tau + dz_tau
            macro_idx += 1

            for _ in range(int(macro_k)):
                a_out = skill.act(z_cur.unsqueeze(0), z_cmd.unsqueeze(0), deterministic=True)
                if action_type == "continuous":
                    a_norm = np.clip(a_out[0].cpu().numpy().astype(np.float32), -1.0, 1.0)
                    a_env = scale_action_to_env(a_norm, act_low, act_high)
                    a_vec = a_norm
                else:
                    a_int = int(a_out[0].item())
                    a_env = a_int
                    a_vec = action_to_vec(a_int, "discrete", action_dim)

                next_obs, rew, terminated, truncated, _ = eval_env.step(a_env)
                next_obs = np.asarray(next_obs, dtype=np.float32).reshape(-1)
                total_return += float(rew)
                z_next, h_t, _ = wm.step_belief(
                    torch.from_numpy(next_obs).unsqueeze(0),
                    torch.from_numpy(a_vec).unsqueeze(0),
                    h_t,
                    is_first=False,
                    use_ema=True,
                )
                z_cur = z_next[0]
                if terminated or truncated:
                    break

        returns.append(total_return)
        switches_per_ep.append(float(ep_switches))
        unique_used.append(len(used_set))

    rets = np.asarray(returns, dtype=np.float64)
    s = np.sort(rets)
    q1 = len(s) // 4
    q3 = max(q1 + 1, len(s) - q1)
    return {
        "mean": float(rets.mean()),
        "iqm": float(s[q1:q3].mean()),
        "std": float(rets.std(ddof=0)),
        "p10": float(np.percentile(rets, 10)),
        "p90": float(np.percentile(rets, 90)),
        "switches": float(np.mean(switches_per_ep)),
        "uniq_pol": float(np.mean(unique_used)),
    }


def run_checkpoint(ckpt_path: str, num_episodes: int = 16) -> None:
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
        d_z=d_z, action_dim=env_spec["action_dim"], action_type=env_spec["action_type"],
        hidden_dim=cfg["skill_hidden"], r_max=cfg["r_max"],
    )
    feas = FeasibilityEnsemble(
        d_z=d_z, num_members=cfg["feas_members"], hidden_dim=cfg["skill_hidden"], r_max=cfg["r_max"],
    )
    strategy_spec = build_strategy_spec(d_z=d_z, hidden_dim=cfg["strategy_hidden"], activation="tanh")
    critic = Phase1StrategyCriticEnsemble(
        graph_spec=strategy_spec, d_z=d_z, num_members=cfg["critic_members"],
        d_model=cfg["critic_d_model"], num_layers=cfg["critic_layers"], num_heads=cfg["critic_heads"],
        q_hidden_dim=cfg["critic_q_hidden"], critic_arch="hier_gt", r_k=cfg["r_k"],
    )
    architect = StrategyArchitect(
        graph_spec=strategy_spec, seed_dim=cfg["arch_seed_dim"], hidden_dim=cfg["arch_hidden"],
        max_row_norm=cfg["strategy_max_row_norm"], max_bias=cfg["strategy_max_bias"],
    )
    wm.load_state_dict(ckpt["models"]["wm"])
    skill.load_state_dict(ckpt["models"]["skill"])
    feas.load_state_dict(ckpt["models"]["feas"])
    critic.load_state_dict(ckpt["models"]["critic"])
    architect.load_state_dict(ckpt["models"]["architect"])
    wm.eval(); skill.eval(); feas.eval(); critic.eval(); architect.eval()

    buf_st = ckpt["buffer"]
    buf = Phase1ReplayBuffer(max_episodes=int(buf_st["max_episodes"]))
    buf.episodes = buf_st["episodes"]
    rng_np = np.random.default_rng(12345)
    z_states = buf.sample_recent_states(32, rng_np, recency_episodes=cfg.get("critic_recency_episodes", 400), device="cpu")

    r_k = float(cfg["r_k"])
    macro_k = int(cfg["macro_k"])
    gamma = float(cfg["gamma"])

    print(f"\n=== Switching Eval: {ckpt_path} | env={cfg['env']} | c={ckpt['cycle']} | steps={ckpt['total_env_steps']:,} ===")
    t0 = time.perf_counter()

    with torch.no_grad():
        g = torch.Generator(device="cpu").manual_seed(2026)
        exp_id = DIAL_NAME_TO_PROFILE["exploit"].index
        safe_id = DIAL_NAME_TO_PROFILE["safe-feasible"].index
        pool_es = architect.sample_strategies([exp_id] * 8 + [safe_id] * 8, device="cpu", rng=g)  # [16, P]
        pool_all = architect.sample_strategies([p.index for p in DIAL_PROFILES for _ in range(4)], device="cpu", rng=g)  # [20, P]

        # Option A static top-1 from pool_es
        K, M = pool_es.shape[0], z_states.shape[0]
        z_rep = z_states.unsqueeze(0).expand(K, M, -1)
        mu_dz, _ = batched_strategy_dist(pool_es, strategy_spec, z_rep, r_k=r_k)
        q_m, q_s = critic.forward_mean_std(pool_es, z_rep, mu_dz, use_target=False)
        qm_b, qs_b = q_m.mean(dim=-1), q_s.mean(dim=-1)
        mu_f, _ = feas.predict_mean_std(z_rep.reshape(K * M, -1), (z_rep + mu_dz).reshape(K * M, -1))
        mu_sk = mu_f.view(K, M).mean(dim=-1) / max(r_k, 1e-3)
        q_sc = torch.clamp(qm_b.std(unbiased=False), min=max(0.1 * float(qm_b.abs().mean().item()), 1.0))
        top1_idx = int(torch.argmax(qm_b - 0.25 * qs_b - 0.5 * q_sc * mu_sk).item())
        st_static = evaluate_phase1(
            eval_env, env_spec, wm, skill, pool_es[top1_idx].cpu(), strategy_spec,
            num_episodes=num_episodes, base_seed=10000, macro_k=macro_k, r_k=r_k, gamma=gamma,
        )
        print(
            f"  {'Static top1/16 (Option A)':<34s} mean={st_static['eval_mean']:7.1f}  iqm={st_static['eval_iqm']:7.1f}  "
            f"std={st_static['eval_std']:6.1f}  p10={st_static['eval_p10']:7.1f}  p90={st_static['eval_p90']:7.1f}"
        )

        configs = [
            ("Switch exp+safe K=16 (hyst=0.0)", pool_es, 0.5, 0.0, 1),
            ("Switch exp+safe K=16 (hyst=0.15)", pool_es, 0.5, 0.15, 1),
            ("Switch exp+safe K=16 (no feas)", pool_es, 0.0, 0.0, 1),
            ("Switch all-5-dials K=20 (hyst=0.0)", pool_all, 0.5, 0.0, 1),
            ("Switch all-5-dials K=20 (hyst=0.15)", pool_all, 0.5, 0.15, 1),
        ]
        for label, pool, sp, hyst, sw_ev in configs:
            st = evaluate_switching_pool(
                eval_env, env_spec, wm, skill, critic, feas, pool, strategy_spec,
                num_episodes=num_episodes, base_seed=10000, macro_k=macro_k, r_k=r_k,
                skill_pen=sp, hysteresis_frac=hyst, switch_every_macro=sw_ev,
            )
            print(
                f"  {label:<34s} mean={st['mean']:7.1f}  iqm={st['iqm']:7.1f}  std={st['std']:6.1f}  "
                f"p10={st['p10']:7.1f}  p90={st['p90']:7.1f}  sw={st['switches']:4.1f}  uniq={st['uniq_pol']:3.1f}"
            )

    eval_env.close()
    print(f"  [elapsed {time.perf_counter() - t0:.1f}s]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--episodes", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(1)
    for p in args.ckpts:
        run_checkpoint(p, num_episodes=args.episodes)


if __name__ == "__main__":
    main()
