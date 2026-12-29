#!/usr/bin/env python3
"""Phase 1 Offline Verification Script for WorldMotorSubstrate (W_theta).

Verifies:
  - Exact zero l_coord at identical weights
  - Healthy e_t std & off-diagonal covariance (VICReg)
  - Bounded non-zero KL
  - EP-IDM beating mean-action baseline
  - Pi_theta(z, u_inv) beating Pi_theta(z, 0) (intent controllability, no z_t-bypass)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from envs_stoch import (
    StratifiedEpisodeBuffer,
    get_benchmark_config,
    make_stoch_env,
    rollout_random_episode,
)
from world_motor import WorldMotorSubstrate, compute_world_motor_loss, soft_update_ema


def main():
    parser = argparse.ArgumentParser(description="Offline verification of Phase 1 WorldMotorSubstrate")
    parser.add_argument("--env", type=str, default="LunarLanderContinuous-v3")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--summary-out", type=str, default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg = get_benchmark_config(args.env)
    device = torch.device(args.device)

    t0 = time.time()
    buf = StratifiedEpisodeBuffer(max_episodes=max(64, args.episodes * 2), seed=args.seed)
    env = make_stoch_env(
        cfg.env_name,
        enable_wind=cfg.enable_wind,
        wind_power=cfg.wind_power,
        turbulence_power=cfg.turbulence_power,
    )
    try:
        for i in range(args.episodes):
            smooth = 0.0 if (i % 3 == 0) else 0.7
            buf.add_episode(rollout_random_episode(env, seed=args.seed * 1000 + i, smooth_corr=smooth))
    finally:
        env.close()

    wm = WorldMotorSubstrate(
        d_obs=cfg.d_obs,
        d_act=cfg.d_act,
        d_e=cfg.d_e,
        d_h=cfg.d_h,
        n_w=cfg.n_w,
        k_w=cfg.k_w,
        d_z=cfg.d_z,
        d_u=cfg.d_u,
    ).to(device)
    wm_ema = wm.make_ema_copy()

    rews, _ = buf.collect_targets_for_popart(gamma=cfg.gamma)
    s_rew_init = wm.rew_popart.init_from_targets(rews, sync_peers=[wm_ema.rew_popart])

    # Check exact zero l_coord at identical weights
    probe_batch = buf.sample_sequences(args.batch_size, args.seq_len, device=device)
    _, init_m = compute_world_motor_loss(wm, wm_ema, probe_batch, update_popart=False)
    l_coord_identical = init_m["l_coord"]

    opt = torch.optim.Adam(wm.parameters(), lr=args.lr)
    last_m = init_m
    for step in range(1, args.steps + 1):
        batch = buf.sample_sequences(args.batch_size, args.seq_len, device=device)
        opt.zero_grad()
        loss, last_m = compute_world_motor_loss(
            wm, wm_ema, batch, coord_anchor_w=0.0, anchor_w=0.0, val_aux_w=0.0
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
        opt.step()
        soft_update_ema(wm, wm_ema, tau=0.99)
        if step in (1, args.steps // 2, args.steps):
            print(
                f"step={step:4d} loss={last_m['loss']:.3f} e_std={last_m['e_std_mean']:.3f} "
                f"cov={last_m['e_cov_offdiag']:.3f} kl={last_m['raw_kl_wm']:.2f} "
                f"epidm={last_m['l_epidm']:.3f}/{last_m['epidm_baseline']:.3f} "
                f"nll_gain={last_m['intent_nll_gain']:.3f} sens={last_m['intent_action_sens']:.3f} "
                f"l_coord={last_m['l_coord']:.4f}"
            )
    wm_ema.load_state_dict(wm.state_dict())

    wm.eval()
    with torch.no_grad():
        eval_batch = buf.sample_sequences(max(32, args.batch_size), args.seq_len, device=device)
        _, eval_m = compute_world_motor_loss(wm, wm_ema, eval_batch, update_popart=False)

    checks = {
        "exact_zero_l_coord": l_coord_identical < 1e-10,
        "healthy_e_std": eval_m["e_std_mean"] > 0.5,
        "bounded_nonzero_kl": 0.1 < eval_m["raw_kl_wm"] < 500.0,
        "epidm_beats_mean": eval_m["l_epidm"] < eval_m["epidm_baseline"],
        "intent_beats_zero": eval_m["intent_nll_gain"] > 0.1,
        "intent_action_sensitive": eval_m["intent_action_sens"] > 0.05,
    }
    summary = {
        "env": args.env,
        "episodes": args.episodes,
        "transitions": buf.total_transitions(),
        "steps": args.steps,
        "elapsed_s": round(time.time() - t0, 2),
        "s_rew_init": round(s_rew_init, 4),
        "l_coord_identical": l_coord_identical,
        "final_metrics": eval_m,
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    print("SUMMARY:", json.dumps({"all_passed": summary["all_passed"], "checks": checks, "elapsed_s": summary["elapsed_s"]}))
    if args.summary_out:
        with open(args.summary_out, "w") as f:
            json.dump(summary, f, indent=2)
    sys.exit(0 if summary["all_passed"] else 1)


if __name__ == "__main__":
    main()
