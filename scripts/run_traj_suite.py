"""Reusable benchmark runner for trajectory-informed Strategy Critic modes (pavf / rssm)."""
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
    ("Hopper-v5", 80),
    ("Humanoid-v5", 120),
    ("LunarLander-v3", 80),
    ("BipedalWalkerHardcore-v3", 120),
]

EVAL_RE = re.compile(r"\[eval iter (\d+)\].*?eval=([+-]?\d+\.\d+)\s*\+-\s*(\d+\.\d+).*?best_eval=([+-]?\d+\.\d+)")
ITER_RE = re.compile(r"best_opt=\s*([+-]?\d+\.\d+).*?ema_r=([+-]?\d+\.\d+|nan).*?gt_wins=\s*(\d+).*?tj_r=([+-]?\d+\.\d+|nan).*?tj_wins=\s*(\d+)")


def parse_log(log_path: Path) -> dict:
    best_eval = None
    last_eval = None
    last_std = None
    best_opt = None
    last_ema_r = None
    last_gt_wins = 0
    last_tj_r = None
    last_tj_wins = 0
    if not log_path.exists():
        return {}
    for line in log_path.read_text(errors="replace").splitlines():
        m = EVAL_RE.search(line)
        if m:
            last_eval = float(m.group(2))
            last_std = float(m.group(3))
            best_eval = float(m.group(4))
        m2 = ITER_RE.search(line)
        if m2:
            best_opt = float(m2.group(1))
            if m2.group(2) != "nan":
                last_ema_r = float(m2.group(2))
            last_gt_wins = int(m2.group(3))
            if m2.group(4) != "nan":
                last_tj_r = float(m2.group(4))
            last_tj_wins = int(m2.group(5))
    return {
        "best_eval": best_eval,
        "last_eval": last_eval,
        "last_std": last_std,
        "best_opt": best_opt,
        "ema_r": last_ema_r,
        "gt_wins": last_gt_wins,
        "tj_r": last_tj_r,
        "tj_wins": last_tj_wins,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pavf", "rssm", "none"], required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--envs", nargs="*", default=None, help="Optional env:iters pairs")
    args = parser.parse_args()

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
            "--traj-critic-mode", args.mode,
            "--num-rollout-workers", str(args.workers),
            "--seed", str(args.seed),
            "--save-dir", str(run_dir),
        ]
        t0 = time.time()
        print(f"=== [{args.mode}] Starting {env_id} ({iters} iters) ===", flush=True)
        with open(log_path, "w") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        elapsed = round(time.time() - t0, 1)
        metrics = parse_log(log_path)
        metrics["exit_code"] = proc.returncode
        metrics["elapsed_s"] = elapsed
        metrics["iters"] = iters
        metrics["mode"] = args.mode
        summary[env_id] = metrics
        summary_path.write_text(json.dumps(summary, indent=2))
        print(
            f"| {args.mode:4s} | {env_id:24s} | best_eval={metrics.get('best_eval')} "
            f"| last={metrics.get('last_eval')} | opt={metrics.get('best_opt')} "
            f"| ema_r={metrics.get('ema_r')} | tj_r={metrics.get('tj_r')} "
            f"| gt_w={metrics.get('gt_wins')} tj_w={metrics.get('tj_wins')} "
            f"| {elapsed}s | rc={proc.returncode} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
