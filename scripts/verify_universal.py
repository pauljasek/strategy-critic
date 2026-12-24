"""Universal-hyperparameter verification suite across 5 diverse RL regimes.

Runs `train.py` with 100% identical universal algorithm defaults (zero per-env sigma/lr/qd/det overrides),
saves checkpoints under `checkpoints/universal_v1/<env_id>`, and writes a concise `summary.json` + Markdown table.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = str(ROOT / ".venv" / "bin" / "python")

DEFAULT_SUITE: dict[str, dict] = {
    "CartPole-v1": {"iters": 40, "eval_every": 10, "min_post_warmup": 20},
    "MountainCarContinuous-v0": {"iters": 60, "eval_every": 15, "min_post_warmup": 20},
    "LunarLander-v3": {"iters": 80, "eval_every": 20, "min_post_warmup": 40},
    "Hopper-v5": {"iters": 160, "eval_every": 20, "min_post_warmup": 40},
    "Humanoid-v5": {"iters": 40, "eval_every": 20, "min_post_warmup": 40},
}


def parse_train_output(stdout: str) -> dict:
    evals = [
        (float(m.group(1)), float(m.group(2)))
        for m in re.finditer(r"-> EVAL theta \(\d+ eps, [^)]+\): mean=([-\d.]+) std=([-\d.]+)", stdout)
    ]
    iters = list(
        re.finditer(
            r"\[iter (\d+)\].*?best_opt=\s*([-\d.]+).*?ema_r=([+-]?[\d.]+)\s+gt_wins=\s*(\d+)"
            r".*?(?:qd_p=(\d+).*?)?map=(\d+)",
            stdout,
        )
    )
    fin = re.search(
        r"Finished .+?Best overall:\s*([-\d.]+).*?Best eval mean:\s*([-\d.]+).*?GT wins:\s*(\d+).*?Solved:\s*(True|False)",
        stdout,
    )
    best_eval = float(fin.group(2)) if fin else (max((e[0] for e in evals), default=float("nan")))
    best_eval_std = float("nan")
    for m_val, s_val in evals:
        if abs(m_val - best_eval) < 1e-2:
            best_eval_std = s_val
    last_eval = evals[-1][0] if evals else float("nan")
    last_eval_std = evals[-1][1] if evals else float("nan")
    last_it = iters[-1] if iters else None
    return {
        "best_eval": best_eval,
        "best_eval_std": best_eval_std,
        "last_eval": last_eval,
        "last_eval_std": last_eval_std,
        "best_opt": float(fin.group(1)) if fin else (float(last_it.group(2)) if last_it else float("nan")),
        "ema_r": float(last_it.group(3)) if last_it else float("nan"),
        "gt_wins": int(fin.group(3)) if fin else (int(last_it.group(4)) if last_it else 0),
        "qd_p": int(last_it.group(5)) if (last_it and last_it.group(5) is not None) else 0,
        "map_elites": int(last_it.group(6)) if last_it else 0,
        "solved": (fin.group(4) == "True") if fin else False,
        "eval_curve": [round(e[0], 2) for e in evals],
    }


def run_env(env_id: str, cfg: dict, out_root: Path, seed: int, workers: int, extra_args: list[str], timeout_s: int = 540) -> dict:
    import signal

    save_dir = out_root / env_id
    save_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        PYTHON,
        str(ROOT / "train.py"),
        "--env-id", env_id,
        "--iters", str(cfg["iters"]),
        "--eval-every", str(cfg["eval_every"]),
        "--eval-episodes", "20",
        "--min-post-warmup-iters", str(cfg["min_post_warmup"]),
        "--num-rollout-workers", str(workers),
        "--seed", str(seed),
        "--stop-when-solved",
        "--save-dir", str(save_dir),
        *extra_args,
    ]
    log_path = save_dir / "train.log"
    t0 = time.time()
    timed_out = False
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            rc = -1
    elapsed = time.time() - t0
    out_text = log_path.read_text(errors="replace")
    if rc != 0 and not timed_out:
        return {
            "env_id": env_id,
            "returncode": rc,
            "elapsed_s": round(elapsed, 1),
            "error": out_text[-500:],
        }
    parsed = parse_train_output(out_text)
    parsed["env_id"] = env_id
    parsed["returncode"] = rc
    parsed["timed_out"] = timed_out
    parsed["elapsed_s"] = round(elapsed, 1)
    parsed["iters"] = cfg["iters"]
    return parsed


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Verify clean universal hyperparameters across diverse RL envs.")
    parser.add_argument("--envs", nargs="+", default=list(DEFAULT_SUITE.keys()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "checkpoints" / "universal_v1"))
    parser.add_argument("--iters-override", type=int, default=None)
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="Extra universal CLI flags applied identically to every env")
    args = parser.parse_args(argv)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "summary.json"
    existing: dict[str, dict] = {}
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text())
        except Exception:
            existing = {}

    for env_id in args.envs:
        cfg = dict(DEFAULT_SUITE.get(env_id, {"iters": 80, "eval_every": 20, "min_post_warmup": 40}))
        if args.iters_override is not None:
            cfg["iters"] = int(args.iters_override)
        print(f"=== Running {env_id} (universal defaults, iters={cfg['iters']}, seed={args.seed}) ===", flush=True)
        res = run_env(env_id, cfg, out_root, args.seed, args.workers, args.extra)
        existing[env_id] = res
        summary_path.write_text(json.dumps(existing, indent=2))
        if res.get("returncode", 0) != 0:
            print(f"  FAILED ({env_id}): {res.get('error', '')}", flush=True)
        else:
            print(
                f"  DONE {env_id:24s} | best_eval={res['best_eval']:8.2f} ± {res['best_eval_std']:6.2f} "
                f"| best_opt={res['best_opt']:8.1f} | ema_r={res['ema_r']:+.2f} | gt={res['gt_wins']:2d} "
                f"| qd_p={res['qd_p']:2d} | map={res['map_elites']:2d} | solved={res['solved']} | {res['elapsed_s']}s",
                flush=True,
            )

    print("\n| Env | Best Eval | Best Opt | EMA OOS r | GT Wins | QD Prom | MAP Elites | Solved | Time |", flush=True)
    print("|---|---:|---:|---:|---:|---:|---:|---|---:|", flush=True)
    for env_id, r in existing.items():
        if r.get("returncode", 0) != 0:
            print(f"| `{env_id}` | ERROR | — | — | — | — | — | False | {r.get('elapsed_s', 0)}s |", flush=True)
        else:
            print(
                f"| `{env_id}` | `{r['best_eval']:.2f} ± {r['best_eval_std']:.2f}` | `{r['best_opt']:.1f}` | "
                f"`{r['ema_r']:+.2f}` | `{r['gt_wins']}` | `{r['qd_p']}` | `{r['map_elites']}` | "
                f"`{r['solved']}` | `{r['elapsed_s']}s` |",
                flush=True,
            )


if __name__ == "__main__":
    main()
