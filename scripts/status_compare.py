"""Reusable local status & baseline-comparison aggregator for R20/R21/R21_v3 benchmark suites.

Offloads log parsing, progress tracking, and baseline/PPO comparison to local CPU so agent
status checks emit a single concise Markdown table + machine-readable JSON summary.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

# Established baselines (seed 42 / best universal pure-raw-R dual80) & standard PPO ranges
BASELINES: dict[str, dict[str, str | float]] = {
    "Hopper-v5": {"dual80": 1448.3, "dual80_best": 2358.8, "ppo": "2,400–3,400"},
    "InvertedDoublePendulum-v5": {"dual80": 9350.0, "dual80_best": 9350.0, "ppo": "7,500–9,350"},
    "LunarLander-v3": {"dual80": 199.6, "dual80_best": 199.6, "ppo": "220–270"},
    "Reacher-v5": {"dual80": -6.49, "dual80_best": -6.49, "ppo": "-5.5..-7.0"},
    "Humanoid-v5": {"dual80": 579.6, "dual80_best": 629.8, "ppo": "600–2k (1M)"},
    "BipedalWalker-v3": {"dual80": 268.1, "dual80_best": 302.6, "ppo": "250–310"},
    "BipedalWalkerHardcore-v3": {"dual80": 2.33, "dual80_best": 2.33, "ppo": "50–200"},
}

ENV_ORDER = [
    "Hopper-v5",
    "InvertedDoublePendulum-v5",
    "LunarLander-v3",
    "Reacher-v5",
    "Humanoid-v5",
    "BipedalWalker-v3",
    "BipedalWalkerHardcore-v3",
]

EVAL_RE = re.compile(r"EVAL theta.*?mean=([+-]?\d+\.\d+)\s+std=(\d+\.\d+)")
ITER_RE = re.compile(
    r"\[iter (\d+)\].*?best_opt=\s*([+-]?\d+\.\d+).*?ema_r=([+-]?\d+\.\d+|nan).*?"
    r"gt_wins=\s*(\d+)"
)
RL_RE = re.compile(r"rl_w=\s*(\d+)")
SW_RE = re.compile(r"sw_eval=\s*([+-]?\d+\.\d+|nan)\s+dist_w=\s*(\d+)")
FINISHED_RE = re.compile(r"Finished .*?Best eval mean:\s*([+-]?\d+\.\d+|nan)")
TQDM_RE = re.compile(r":\s+\d+%\|.*?\|\s*(\d+)/(\d+)\s+\[")


def parse_env_log(log_path: Path) -> dict:
    text = log_path.read_text(errors="replace")
    best_eval = None
    last_eval = None
    best_opt = None
    ema_r = None
    gt_w = 0
    rl_w = 0
    dist_w = 0
    sw_eval = None
    cur_it = 0
    tot_it = 0
    finished = False

    for line in text.splitlines():
        mt = TQDM_RE.findall(line)
        if mt:
            cur_it, tot_it = int(mt[-1][0]), int(mt[-1][1])
        m_ev = EVAL_RE.search(line)
        if m_ev:
            ev = float(m_ev.group(1))
            last_eval = ev
            if best_eval is None or ev > best_eval:
                best_eval = ev
        m_it = ITER_RE.search(line)
        if m_it:
            cur_it = max(cur_it, int(m_it.group(1)))
            best_opt = float(m_it.group(2))
            if m_it.group(3) != "nan":
                ema_r = float(m_it.group(3))
            gt_w = int(m_it.group(4))
        m_rl = RL_RE.search(line)
        if m_rl:
            rl_w = int(m_rl.group(1))
        m_sw = SW_RE.search(line)
        if m_sw:
            if m_sw.group(1) != "nan":
                sw_eval = float(m_sw.group(1))
            dist_w = int(m_sw.group(2))
        if FINISHED_RE.search(line):
            finished = True

    return {
        "finished": finished,
        "cur_it": cur_it,
        "tot_it": tot_it,
        "best_eval": best_eval,
        "last_eval": last_eval,
        "best_opt": best_opt,
        "ema_r": ema_r,
        "gt_w": gt_w,
        "rl_w": rl_w,
        "dist_w": dist_w,
        "sw_eval": sw_eval,
    }


def get_active_runs() -> tuple[list[str], int]:
    out = subprocess.check_output(["ps", "-ef"], text=True, errors="replace")
    active = []
    queued = 0
    for line in out.splitlines():
        if "grep" in line:
            continue
        if "train.py --env-id" in line:
            m_env = re.search(r"--env-id\s+(\S+)", line)
            m_dir = re.search(r"--save-dir\s+(\S+)", line)
            if m_env and m_dir:
                active.append(f"{m_dir.group(1).replace('checkpoints/', '')}")
        elif "run_pevf_suite.py" in line and ("while kill -0" in line or ";" in line):
            queued += max(0, line.count("run_pevf_suite.py") - (1 if "bash -c --" in line else 0))
    return sorted(set(active)), queued


def fmt_val(v: float | None, env: str) -> str:
    if v is None:
        return "—"
    if env == "Reacher-v5":
        return f"{v:.2f}"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.1f}"


def fmt_delta(v: float | None, base: float | None, env: str) -> str:
    if v is None or base is None:
        return ""
    d = v - base
    sign = "+" if d >= 0 else ""
    if env == "Reacher-v5":
        return f" ({sign}{d:.2f})"
    if abs(d) >= 1000:
        return f" ({sign}{d:,.0f})"
    return f" ({sign}{d:.0f})"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefixes", nargs="*", default=["r20_", "r21_v2_", "r21_v3_", "r21_v4_", "r21_v5_", "r22_", "r23_", "r24_", "r25_"])
    parser.add_argument("--out-json", type=str, default="checkpoints/r21_comparison_summary.json")
    args = parser.parse_args()

    ckpt_root = Path("checkpoints")
    suites = sorted(
        [
            d
            for d in ckpt_root.iterdir()
            if d.is_dir() and any(d.name.startswith(p) for p in args.prefixes)
        ],
        key=lambda p: p.name,
    )

    active_runs, queued_suites = get_active_runs()
    data: dict[str, dict[str, dict]] = {}
    envs_present: set[str] = set()

    for sdir in suites:
        sdata: dict[str, dict] = {}
        sum_path = sdir / "summary.json"
        sum_json = {}
        if sum_path.exists():
            try:
                sum_json = json.loads(sum_path.read_text())
            except Exception:
                sum_json = {}
        for ed in sorted(sdir.iterdir()):
            if not ed.is_dir():
                continue
            env = ed.name
            log_p = ed / "train.log"
            if not log_p.exists() and env not in sum_json:
                continue
            info = parse_env_log(log_p) if log_p.exists() else {}
            sj = sum_json.get(env, {})
            if sj.get("best_eval") is not None:
                info["best_eval"] = sj["best_eval"]
                info["finished"] = True
            if sj.get("best_opt") is not None:
                info["best_opt"] = sj["best_opt"]
            if sj.get("rl_wins") is not None:
                info["rl_w"] = sj["rl_wins"]
            if sj.get("dist_wins") is not None:
                info["dist_w"] = sj["dist_wins"]
            if sj.get("elapsed_s") is not None:
                info["elapsed_s"] = sj["elapsed_s"]
            if sj.get("exit_code") not in (None, 0):
                info["error"] = True
            # Skip completely empty/failed-at-startup dirs unless nothing else exists
            if info.get("best_eval") is None and info.get("best_opt") is None and info.get("cur_it", 0) == 0:
                continue
            sdata[env] = info
            envs_present.add(env)
        if sdata:
            data[sdir.name] = sdata

    ordered_envs = [e for e in ENV_ORDER if e in envs_present] + sorted(envs_present - set(ENV_ORDER))

    # Write machine-readable JSON summary
    Path(args.out_json).write_text(
        json.dumps({"active_runs": active_runs, "queued_suites": queued_suites, "suites": data}, indent=2)
    )

    # Print concise Markdown comparison report
    print(f"Active ({len(active_runs)}): " + (", ".join(active_runs) if active_runs else "NONE"))
    print(f"Queued suites waiting in lane chains: {queued_suites}")
    print()

    short_names = {
        "Hopper-v5": "Hopper (80it)",
        "InvertedDoublePendulum-v5": "IDP (60it)",
        "LunarLander-v3": "Lander (80it)",
        "Reacher-v5": "Reacher (80it)",
        "Humanoid-v5": "Humanoid (120it)",
        "BipedalWalker-v3": "BW (120it)",
        "BipedalWalkerHardcore-v3": "BW-Hard (120it)",
    }

    header = "| Suite | " + " | ".join(short_names.get(e, e) for e in ordered_envs) + " |"
    sep = "|---|" + "|".join("---:" for _ in ordered_envs) + "|"
    print(header)
    print(sep)

    # Baseline reference rows
    b_row = "| **`dual80` baseline (80it)** | " + " | ".join(
        fmt_val(float(BASELINES[e]["dual80"]), e) if e in BASELINES else "—" for e in ordered_envs
    ) + " |"
    p_row = "| **PPO reference** | " + " | ".join(
        str(BASELINES[e]["ppo"]) if e in BASELINES else "—" for e in ordered_envs
    ) + " |"
    print(b_row)
    print(p_row)

    for sname, sdata in data.items():
        cells = []
        for env in ordered_envs:
            info = sdata.get(env)
            if not info:
                cells.append("—")
                continue
            base = float(BASELINES[env]["dual80"]) if env in BASELINES else None
            ev = info.get("best_eval")
            opt = info.get("best_opt")
            if info.get("finished"):
                val_s = f"**{fmt_val(ev, env)}**" if (ev is not None and base is not None and ev >= base) else fmt_val(ev, env)
                d_s = fmt_delta(ev, base, env)
                w_s = f" `r{info.get('rl_w',0)}/d{info.get('dist_w',0)}`" if (info.get("rl_w", 0) or info.get("dist_w", 0)) else ""
                cells.append(f"{val_s}{d_s}{w_s}")
            else:
                it_s = f"{info.get('cur_it',0)}/{info.get('tot_it',0)}" if info.get("tot_it") else f"it{info.get('cur_it',0)}"
                val_s = fmt_val(ev if ev is not None else opt, env)
                opt_s = f" opt={fmt_val(opt, env)}" if (ev is not None and opt is not None) else ""
                cells.append(f"RUN {it_s}: {val_s}{opt_s}")
        print(f"| `{sname}` | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
