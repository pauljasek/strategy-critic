"""Controlled online leave-one-out ablation study for Strategy Critic (Round 8/9 pipeline).

Tests whether each active mechanism actually improves end-to-end training performance and/or
Graph Transformer critic quality, so any complexity that does not pull its weight can be pruned.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
from run_benchmark_suite import parse_train_log  # noqa: E402


ABLATION_VARIANTS: dict[str, list[str]] = {
    "full": [],
    "no_gt_critic": ["--gt-gate-r", "2.0", "--critic-updates-per-iter", "0", "--num-policy-update-iters", "0"],
    "no_epistemic_heads": ["--critic-value-heads", "1"],
    "no_map_elites": ["--no-map-elites"],
    "no_rank_loss": ["--rank-loss-weight", "0.0"],
    "shaping_raw": ["--ars-shaping", "raw"],
    "shaping_rank": ["--ars-shaping", "rank"],
    "no_diverse_warmup": ["--no-diverse-warmup"],
    "no_hypersphere_div": ["--diversity-weight", "0.0"],
    "no_obs_norm": ["--no-obs-norm"],
    "with_qd_explorer": ["--qd-explorer"],
}


ENV_PROFILES: dict[str, dict] = {
    "CartPole-v1": dict(iters=30, warmup=4, episodes=3, eval_every=10, eval_eps=30, det=False),
    "MountainCarContinuous-v0": dict(iters=40, warmup=4, episodes=3, eval_every=10, eval_eps=30, det=True),
    "LunarLander-v3": dict(iters=80, warmup=4, episodes=2, eval_every=20, eval_eps=20, det=True),
    "InvertedDoublePendulum-v5": dict(iters=90, warmup=4, episodes=2, eval_every=20, eval_eps=20, det=True),
    "BipedalWalkerHardcore-v3": dict(iters=100, warmup=4, episodes=1, eval_every=25, eval_eps=15, det=True),
}


def main():
    parser = argparse.ArgumentParser(description="Run online leave-one-out ablation study")
    parser.add_argument("--env-id", type=str, default="LunarLander-v3", choices=list(ENV_PROFILES.keys()))
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-rollout-workers", type=int, default=4)
    parser.add_argument("--log-dir", type=str, default="checkpoints/online_ablation")
    args = parser.parse_args()

    prof = ENV_PROFILES[args.env_id]
    selected = args.variants if args.variants else list(ABLATION_VARIANTS.keys())
    out_dir = os.path.join(args.log_dir, args.env_id)
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "summary.json")

    rows: list[dict] = []
    if os.path.exists(summary_path):
        try:
            with open(summary_path) as f:
                existing = {r["variant"]: r for r in json.load(f)}
        except Exception:
            existing = {}
    else:
        existing = {}

    print(f"=== Online Ablation on {args.env_id} (iters={prof['iters']}, seed={args.seed}) ===", flush=True)
    for name in selected:
        extra = ABLATION_VARIANTS[name]
        cmd = [
            sys.executable,
            "-u",
            os.path.join(REPO_ROOT, "train.py"),
            "--env-id",
            args.env_id,
            "--warmup-iters",
            str(prof["warmup"]),
            "--iters",
            str(prof["iters"]),
            "--episodes-per-policy",
            str(prof["episodes"]),
            "--eval-every",
            str(prof["eval_every"]),
            "--eval-episodes",
            str(prof["eval_eps"]),
            "--num-rollout-workers",
            str(args.num_rollout_workers),
            "--seed",
            str(args.seed),
            "--deterministic-rollouts" if prof["det"] else "--stochastic-rollouts",
            *extra,
        ]
        t0 = time.perf_counter()
        log_path = os.path.join(out_dir, f"{name}.log")
        lines = []
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(
                cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                lines.append(line)
            proc.wait()
        elapsed = time.perf_counter() - t0
        parsed = parse_train_log("".join(lines))
        row = {
            "env_id": args.env_id,
            "variant": name,
            "elapsed_s": round(elapsed, 1),
            "exit_code": proc.returncode,
            **parsed,
        }
        existing[name] = row
        print(
            f"  {name:17s} | eval={row['best_eval']:8.1f} | best_opt={row['best_opt']:7.1f} "
            f"| oos_r={row['mean_oos_r']:+.3f} | gt_wins={row['gt_wins']:2d} | {elapsed:5.1f}s",
            flush=True,
        )
        ordered = [existing[k] for k in ABLATION_VARIANTS if k in existing]
        with open(summary_path, "w") as f:
            json.dump(ordered, f, indent=2)

    rows = [existing[k] for k in ABLATION_VARIANTS if k in existing]
    print(f"\n================ ONLINE ABLATION SUMMARY ({args.env_id}) ================")
    print(f"{'Variant':17s} | {'Eval':>8s} | {'BestOpt':>8s} | {'OOS_r':>7s} | {'GTwin':>5s} | {'Time':>6s}")
    print("-" * 66)
    for r in rows:
        print(
            f"{r['variant']:17s} | {r['best_eval']:8.1f} | {r['best_opt']:8.1f} | "
            f"{r['mean_oos_r']:+7.3f} | {r['gt_wins']:5d} | {r['elapsed_s']:5.1f}s"
        )


if __name__ == "__main__":
    main()
