"""Reusable benchmark suite runner & summary aggregator for R20 (PeVFA-SAC/TD3/PPO) & R21 (Mid-Episode Switching)."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_SPECS = [
    ("Humanoid-v5", 120),
    ("BipedalWalkerHardcore-v3", 120),
    ("Hopper-v5", 80),
    ("LunarLander-v3", 80),
]

EVAL_RE = re.compile(r"EVAL theta.*?mean=([+-]?\d+\.\d+)\s+std=(\d+\.\d+)")
ITER_RE = re.compile(
    r"\[iter (\d+)\].*?best_opt=\s*([+-]?\d+\.\d+).*?ema_r=([+-]?\d+\.\d+|nan).*?"
    r"gt_wins=\s*(\d+).*?tj_r=([+-]?\d+\.\d+|nan).*?tj_wins=\s*(\d+)"
)
RL_RE = re.compile(r"rl_w=\s*(\d+)")
SW_RE = re.compile(r"sw_eval=\s*([+-]?\d+\.\d+|nan)\s+dist_w=\s*(\d+)")
SOLVED_RE = re.compile(r"Solved:\s*(\w+)")


def parse_log(log_path: Path) -> dict:
    best_eval = None
    last_eval = None
    last_std = None
    best_opt = None
    last_ema_r = None
    last_gt_wins = 0
    last_tj_r = None
    last_tj_wins = 0
    last_rl_wins = 0
    last_sw_eval = None
    last_dist_wins = 0
    solved = False
    if not log_path.exists():
        return {}
    for line in log_path.read_text(errors="replace").splitlines():
        m = EVAL_RE.search(line)
        if m:
            ev = float(m.group(1))
            last_eval = ev
            last_std = float(m.group(2))
            if best_eval is None or ev > best_eval:
                best_eval = ev
        m2 = ITER_RE.search(line)
        if m2:
            best_opt = float(m2.group(2))
            if m2.group(3) != "nan":
                last_ema_r = float(m2.group(3))
            last_gt_wins = int(m2.group(4))
            if m2.group(5) != "nan":
                last_tj_r = float(m2.group(5))
            last_tj_wins = int(m2.group(6))
        mr = RL_RE.search(line)
        if mr:
            last_rl_wins = int(mr.group(1))
        ms = SW_RE.search(line)
        if ms:
            if ms.group(1) != "nan":
                last_sw_eval = float(ms.group(1))
            last_dist_wins = int(ms.group(2))
        msol = SOLVED_RE.search(line)
        if msol and msol.group(1) == "True":
            solved = True
    return {
        "best_eval": best_eval,
        "last_eval": last_eval,
        "last_std": last_std,
        "best_opt": best_opt,
        "ema_r": last_ema_r,
        "tj_r": last_tj_r,
        "gt_wins": last_gt_wins,
        "tj_wins": last_tj_wins,
        "rl_wins": last_rl_wins,
        "sw_eval": last_sw_eval,
        "dist_wins": last_dist_wins,
        "solved": solved,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--envs", nargs="*", default=None, help="Optional env:iters pairs")
    parser.add_argument("extra_args", nargs=argparse.REMAINDER, help="Extra train.py flags after '--'")
    args = parser.parse_args()

    extra = list(args.extra_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    specs = []
    if args.envs:
        for item in args.envs:
            env_id, iters_s = item.split(":")
            specs.append((env_id, int(iters_s)))
    else:
        specs = list(DEFAULT_SPECS)

    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    summary_path = root / "summary.json"
    summary: dict[str, dict] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text())
        except Exception:
            summary = {}

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    for env_id, iters in specs:
        run_dir = root / env_id
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "train.log"
        cmd = [
            sys.executable,
            "-u",
            "train.py",
            "--env-id", env_id,
            "--iters", str(iters),
            "--num-pairs", "40",
            "--critic-arch", "hier_gt",
            "--critic-d-model", "32",
            "--critic-num-layers", "3",
            "--critic-value-heads", "8",
            "--num-emitters", "3",
            "--probe-pool-size", "12",
            "--global-fresh-frac", "0.50",
            "--diverse-dual-pool",
            "--num-rollout-workers", str(args.workers),
            "--seed", str(args.seed),
            "--save-dir", str(run_dir),
        ] + extra
        t0 = time.time()
        print(f"=== [{args.tag}] Starting {env_id} ({iters} iters) ===", flush=True)
        with open(log_path, "w") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        elapsed = round(time.time() - t0, 1)
        metrics = parse_log(log_path)
        metrics["exit_code"] = proc.returncode
        metrics["elapsed_s"] = elapsed
        metrics["iters"] = iters
        metrics["tag"] = args.tag
        summary[env_id] = metrics
        summary_path.write_text(json.dumps(summary, indent=2))
        print(
            f"| {args.tag:14s} | {env_id:24s} | best_eval={metrics.get('best_eval')} "
            f"| last={metrics.get('last_eval')} | opt={metrics.get('best_opt')} "
            f"| tj_r={metrics.get('tj_r')} | rl_w={metrics.get('rl_wins')} "
            f"| sw_eval={metrics.get('sw_eval')} dist_w={metrics.get('dist_wins')} "
            f"| {elapsed}s | rc={proc.returncode} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
