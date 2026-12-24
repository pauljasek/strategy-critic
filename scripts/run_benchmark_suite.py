"""8-Environment Benchmark Suite for Strategy Critic (Graph Transformer Ensemble).

Spans Classic Control, Box2D, and MuJoCo across Discrete and continuous Box action spaces
with typical per-task policy architectures (64x64 for classic/small locomotion, 128x128 for
high-dimensional locomotion).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class TaskSpec:
    env_id: str
    hidden_dims: list[int]
    solve_return: float
    near_optimal_return: float
    deterministic: bool
    episodes_per_policy: int = 3
    warmup_iters: int = 6
    iters: int = 25
    eval_episodes: int = 30
    extra_args: list[str] = field(default_factory=list)


BENCHMARK_SUITE: list[TaskSpec] = [
    TaskSpec(
        env_id="CartPole-v1",
        hidden_dims=[64, 64],
        solve_return=475.0,
        near_optimal_return=475.0,
        deterministic=False,
        episodes_per_policy=3,
        warmup_iters=4,
        iters=40,
        eval_episodes=30,
    ),
    TaskSpec(
        env_id="Acrobot-v1",
        hidden_dims=[64, 64],
        solve_return=-100.0,
        near_optimal_return=-100.0,
        deterministic=False,
        episodes_per_policy=3,
        warmup_iters=4,
        iters=40,
        eval_episodes=30,
    ),
    TaskSpec(
        env_id="LunarLander-v3",
        hidden_dims=[64, 64],
        solve_return=200.0,
        near_optimal_return=200.0,
        deterministic=True,
        episodes_per_policy=3,
        warmup_iters=4,
        iters=140,
        eval_episodes=30,
    ),
    TaskSpec(
        env_id="InvertedDoublePendulum-v5",
        hidden_dims=[64, 64],
        solve_return=9000.0,
        near_optimal_return=8000.0,
        deterministic=True,
        episodes_per_policy=3,
        warmup_iters=4,
        iters=140,
        eval_episodes=30,
    ),
    TaskSpec(
        env_id="Reacher-v5",
        hidden_dims=[64, 64],
        solve_return=-6.0,
        near_optimal_return=-6.5,
        deterministic=True,
        episodes_per_policy=4,
        warmup_iters=4,
        iters=140,
        eval_episodes=40,
    ),
    TaskSpec(
        env_id="Hopper-v5",
        hidden_dims=[64, 64],
        solve_return=2500.0,
        near_optimal_return=2000.0,
        deterministic=True,
        episodes_per_policy=2,
        warmup_iters=4,
        iters=160,
        eval_episodes=20,
    ),
    TaskSpec(
        env_id="HalfCheetah-v5",
        hidden_dims=[128, 128],
        solve_return=3000.0,
        near_optimal_return=2500.0,
        deterministic=True,
        episodes_per_policy=2,
        warmup_iters=4,
        iters=160,
        eval_episodes=15,
        extra_args=["--critic-batch-size", "16", "--critic-updates-per-iter", "3", "--critic-update-every", "3"],
    ),
    TaskSpec(
        env_id="BipedalWalker-v3",
        hidden_dims=[128, 128],
        solve_return=300.0,
        near_optimal_return=250.0,
        deterministic=True,
        episodes_per_policy=2,
        warmup_iters=4,
        iters=180,
        eval_episodes=15,
        extra_args=["--critic-batch-size", "16", "--critic-updates-per-iter", "3", "--critic-update-every", "3"],
    ),
    TaskSpec(
        env_id="CarRacing-v3",
        hidden_dims=[64],
        solve_return=800.0,
        near_optimal_return=700.0,
        deterministic=True,
        episodes_per_policy=2,
        warmup_iters=3,
        iters=60,
        eval_episodes=10,
        extra_args=[
            "--num-pairs", "12",
            "--critic-batch-size", "12",
            "--critic-updates-per-iter", "3",
            "--critic-update-every", "2",
        ],
    ),
    TaskSpec(
        env_id="MountainCarContinuous-v0",
        hidden_dims=[64, 64],
        solve_return=90.0,
        near_optimal_return=90.0,
        deterministic=True,
        episodes_per_policy=3,
        warmup_iters=4,
        iters=60,
        eval_episodes=30,
    ),
    TaskSpec(
        env_id="BipedalWalkerHardcore-v3",
        hidden_dims=[128, 128],
        solve_return=300.0,
        near_optimal_return=150.0,
        deterministic=True,
        episodes_per_policy=1,
        warmup_iters=4,
        iters=180,
        eval_episodes=15,
        extra_args=["--num-pairs", "16", "--critic-batch-size", "16", "--critic-updates-per-iter", "3", "--critic-update-every", "3"],
    ),
    TaskSpec(
        env_id="Humanoid-v5",
        hidden_dims=[128, 128],
        solve_return=5000.0,
        near_optimal_return=3500.0,
        deterministic=True,
        episodes_per_policy=1,
        warmup_iters=4,
        iters=140,
        eval_episodes=15,
        extra_args=["--num-pairs", "16", "--critic-batch-size", "8", "--critic-updates-per-iter", "2", "--critic-update-every", "4"],
    ),
]


def parse_train_log(stdout: str) -> dict:
    iter_re = re.compile(
        r"\[iter (\d+)\]\s+mean=\s*([-0-9.nan]+)\s+elite=\s*([-0-9.nan]+)\s+"
        r"(?:local=\s*([-0-9.nan]+)\s+)?fresh=\s*([-0-9.nan]+)\s+"
        r"rand=\s*([-0-9.nan]+)\s+best_opt=\s*([-0-9.nan]+).*?"
        r"oos_r=([+-]?[0-9.nan]+)(?:\s+ema_r=([+-]?[0-9.nan]+))?(?:\s+gt_wins=\s*(\d+))?"
    )
    warmup_rands = []
    post_elites = []
    post_freshes = []
    post_locals = []
    post_oos = []
    last_ema_r = float("nan")
    gt_wins = 0
    for m in iter_re.finditer(stdout):
        elite = float(m.group(3)) if "nan" not in m.group(3) else float("nan")
        local = float(m.group(4)) if (m.group(4) and "nan" not in m.group(4)) else float("nan")
        fresh = float(m.group(5)) if "nan" not in m.group(5) else float("nan")
        rand = float(m.group(6)) if "nan" not in m.group(6) else float("nan")
        oos = float(m.group(8)) if "nan" not in m.group(8) else float("nan")
        if m.group(9) and "nan" not in m.group(9):
            last_ema_r = float(m.group(9))
        if m.group(10):
            gt_wins = max(gt_wins, int(m.group(10)))
        if rand == rand:
            warmup_rands.append(rand)
        else:
            if elite == elite:
                post_elites.append(elite)
            if fresh == fresh:
                post_freshes.append(fresh)
            if local == local:
                post_locals.append(local)
            if oos == oos:
                post_oos.append(oos)

    fin_re = re.search(
        r"Best overall:\s*([-0-9.infnan]+)\s*\|\s*Best critic-opt:\s*([-0-9.infnan]+)\s*\|\s*"
        r"Best eval mean:\s*([-0-9.infnan]+)\s*\|\s*(?:GT wins:\s*(\d+)\s*\|\s*)?Solved:\s*(True|False)",
        stdout,
    )
    best_opt = float(fin_re.group(2)) if fin_re else float("nan")
    best_eval = float(fin_re.group(3)) if fin_re else float("nan")
    if fin_re and fin_re.group(4):
        gt_wins = int(fin_re.group(4))
    solved = (fin_re.group(5) == "True") if fin_re else False
    return {
        "rand_mean": round(sum(warmup_rands) / max(1, len(warmup_rands)), 2) if warmup_rands else float("nan"),
        "max_fresh": round(max(post_freshes), 2) if post_freshes else float("nan"),
        "max_elite": round(max(post_elites), 2) if post_elites else float("nan"),
        "max_local": round(max(post_locals), 2) if post_locals else float("nan"),
        "best_opt": round(best_opt, 2),
        "best_eval": round(best_eval, 2),
        "mean_oos_r": round(sum(post_oos) / max(1, len(post_oos)), 3) if post_oos else float("nan"),
        "last_ema_r": round(last_ema_r, 3) if last_ema_r == last_ema_r else float("nan"),
        "gt_wins": gt_wins,
        "post_iters_logged": len(post_locals),
        "solved": solved,
    }


def main():
    parser = argparse.ArgumentParser(description="Run 9-environment Strategy Critic benchmark suite")
    parser.add_argument("--envs", nargs="*", default=None, help="Subset of env_ids to run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-rollout-workers", type=int, default=4)
    parser.add_argument("--num-critics", type=int, default=1)
    parser.add_argument("--iters-override", type=int, default=None)
    parser.add_argument("--warmup-override", type=int, default=None)
    parser.add_argument("--min-post-warmup-iters", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--stop-when-solved", action="store_true")
    parser.add_argument("--log-dir", type=str, default="checkpoints/benchmark_suite")
    parser.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    selected = set(args.envs) if args.envs else None
    summary_path = os.path.join(args.log_dir, "summary.json")
    results_by_env: dict[str, dict] = {}
    if os.path.exists(summary_path):
        try:
            with open(summary_path) as f:
                for item in json.load(f):
                    results_by_env[item["env_id"]] = item
        except Exception:
            pass

    for task in BENCHMARK_SUITE:
        if selected is not None and task.env_id not in selected:
            continue

        iters = args.iters_override if args.iters_override is not None else task.iters
        warmup = args.warmup_override if args.warmup_override is not None else task.warmup_iters
        save_dir = os.path.join(args.log_dir, task.env_id)
        os.makedirs(save_dir, exist_ok=True)

        cmd = [
            sys.executable,
            "-u",
            os.path.join(REPO_ROOT, "train.py"),
            "--env-id",
            task.env_id,
            "--hidden-dims",
            *[str(h) for h in task.hidden_dims],
            "--solve-return",
            str(task.solve_return),
            "--episodes-per-policy",
            str(task.episodes_per_policy),
            "--warmup-iters",
            str(warmup),
            "--iters",
            str(iters),
            "--min-post-warmup-iters",
            str(min(args.min_post_warmup_iters, iters)),
            "--eval-every",
            str(args.eval_every),
            "--eval-episodes",
            str(task.eval_episodes),
            "--num-rollout-workers",
            str(args.num_rollout_workers),
            "--num-critics",
            str(args.num_critics),
            "--seed",
            str(args.seed),
            "--save-dir",
            save_dir,
            "--deterministic-rollouts" if task.deterministic else "--stochastic-rollouts",
            *(["--stop-when-solved"] if args.stop_when_solved else []),
            *task.extra_args,
            *args.extra_args,
        ]
        print(f"\n=== [{task.env_id}] policy={task.hidden_dims} target>={task.solve_return} iters={iters} ===", flush=True)
        t0 = time.perf_counter()
        log_path = os.path.join(save_dir, "train.log")
        lines = []
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=REPO_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                lines.append(line)
            proc.wait()
        elapsed = time.perf_counter() - t0
        full_out = "".join(lines)

        parsed = parse_train_log(full_out)
        row = {
            "env_id": task.env_id,
            "hidden_dims": task.hidden_dims,
            "target": task.solve_return,
            "near_opt": task.near_optimal_return,
            "exit_code": proc.returncode,
            "elapsed_s": round(elapsed, 1),
            **parsed,
        }
        results_by_env[task.env_id] = row
        print(
            f"  DONE {task.env_id:25s} | rand={row['rand_mean']:7.1f} -> eval={row['best_eval']:7.1f} "
            f"(target={task.solve_return:6.1f}) | oos_r={row['mean_oos_r']:+.3f} gt_wins={row['gt_wins']:2d} "
            f"| solved={row['solved']} ({elapsed:.1f}s)",
            flush=True,
        )
        if proc.returncode != 0:
            print("  ERROR tail:", full_out[-500:], flush=True)

        ordered = [results_by_env[t.env_id] for t in BENCHMARK_SUITE if t.env_id in results_by_env]
        with open(summary_path, "w") as f:
            json.dump(ordered, f, indent=2)

    results = [results_by_env[t.env_id] for t in BENCHMARK_SUITE if t.env_id in results_by_env]

    print("\n================ BENCHMARK SUMMARY ================")
    print(
        f"{'Env':25s} | {'Arch':9s} | {'Rand':>7s} | {'Eval':>8s} | "
        f"{'Target':>7s} | {'OOS_r':>6s} | {'GTwin':>5s} | {'Solved':>6s} | {'Time':>6s}"
    )
    print("-" * 104)
    for r in results:
        arch = "x".join(str(x) for x in r["hidden_dims"])
        print(
            f"{r['env_id']:25s} | {arch:9s} | {r['rand_mean']:7.1f} | "
            f"{r['best_eval']:8.1f} | {r['target']:7.1f} | {r['mean_oos_r']:+6.3f} | "
            f"{r.get('gt_wins', 0):5d} | {str(r['solved']):>6s} | {r['elapsed_s']:5.1f}s"
        )


if __name__ == "__main__":
    main()
