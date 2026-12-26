"""Diagnostic comparison of R26 (fast_gt and NAS) vs R25 (hier_gt) logs."""
import re
from pathlib import Path
import numpy as np

ITER_RE = re.compile(
    r"\[iter\s+(\d+)\]\s+mean=\s*([\d.+-]+|nan).*?best_opt=\s*([\d.+-]+|nan)\s*\|\s*"
    r"c_loss=([\d.+-]+|nan)\s+oos_r=([\d.+-]+|nan)\s+ema_r=([\d.+-]+|nan)\s+"
    r"gt_wins=\s*(\d+)\s+tj_r=([\d.+-]+|nan)\s+tj_wins=\s*(\d+)\s+"
    r"sw_eval=\s*([\d.+-]+|nan)\s+dist_w=\s*(\d+)"
)
NAS_RE = re.compile(r"nas=(\S+)\((\d+)a\)")
EVAL_RE = re.compile(r"EVAL theta.*?mean=([+-]?\d+\.\d+)\s+std=(\d+\.\d+)")
SPEED_RE = re.compile(r"(\d+)/(\d+)\s+\[([^<\]]+)<[^,]+,\s*([\d.]+)s/it\]")
PROMO_RE = re.compile(r"PROMOT|CRN|incumbent|arch", re.I)

def parse_log(path: Path):
    txt = path.read_text(errors="ignore").replace("\r", "\n")
    rows = []
    evals = []
    speeds = []
    nas_arch_hist = []
    promos = []
    cur_it = -1
    for line in txt.splitlines():
        ms = SPEED_RE.search(line)
        if ms:
            speeds.append((int(ms.group(1)), ms.group(3), float(ms.group(4))))
        m = ITER_RE.search(line)
        if m:
            cur_it = int(m.group(1))
            d = {
                "it": cur_it,
                "mean": float(m.group(2)),
                "best_opt": float(m.group(3)),
                "c_loss": float(m.group(4)),
                "oos_r": float(m.group(5)),
                "ema_r": float(m.group(6)),
                "gt_wins": int(m.group(7)),
                "tj_r": float(m.group(8)),
                "tj_wins": int(m.group(9)),
                "sw_eval": float(m.group(10)),
                "dist_w": int(m.group(11)),
            }
            mn = NAS_RE.search(line)
            if mn:
                d["nas_arch"] = mn.group(1)
                d["nas_n"] = int(mn.group(2))
                nas_arch_hist.append((cur_it, mn.group(1), int(mn.group(2))))
            rows.append(d)
        me = EVAL_RE.search(line)
        if me:
            evals.append((cur_it, float(me.group(1)), float(me.group(2))))
        if "PROMOT" in line or "CRN" in line or "distill" in line.lower() or "switch" in line.lower() or "WARN" in line or "Error" in line or "Traceback" in line:
            if not ITER_RE.search(line):
                promos.append((cur_it, line.strip()[:160]))
    return rows, evals, speeds, nas_arch_hist, promos

def summarize(tag, env, max_it=None):
    p = Path(f"checkpoints/{tag}/{env}/train.log")
    if not p.exists():
        print(f"{tag}/{env}: MISSING")
        return
    rows, evals, speeds, nas_hist, promos = parse_log(p)
    if not rows:
        print(f"{tag}/{env}: NO ITERS YET")
        return
    cur_it = rows[-1]["it"]
    cap = cur_it if max_it is None else min(cur_it, max_it)
    sub = [r for r in rows if r["it"] <= cap]
    sub_post = [r for r in sub if r["it"] >= 5]
    oos = [r["oos_r"] for r in sub_post if not np.isnan(r["oos_r"])]
    tjr = [r["tj_r"] for r in sub_post if not np.isnan(r["tj_r"])]
    closs = [r["c_loss"] for r in sub_post if not np.isnan(r["c_loss"])]
    sw = [r["sw_eval"] for r in sub_post if not np.isnan(r["sw_eval"])]
    last = sub[-1]
    ev_sub = [e for e in evals if e[0] <= cap]
    best_ev = max((e[1] for e in ev_sub), default=float("nan"))
    last_ev = ev_sub[-1][1] if ev_sub else float("nan")
    # Elapsed time at cap
    sp_sub = [s for s in speeds if s[0] <= cap + 1]
    elapsed = sp_sub[-1][1] if sp_sub else "?"
    med_sp = np.median([s[2] for s in sp_sub if s[0] >= 5]) if len(sp_sub) > 5 else float("nan")
    print(
        f"{tag:14s} {env:14s} it={cap:2d}/{cur_it:2d} elapsed={elapsed:>8s} med={med_sp:5.1f}s/it | "
        f"bestEv={best_ev:7.1f} lastEv={last_ev:7.1f} opt={last['best_opt']:7.1f} | "
        f"oos_r={np.mean(oos):+.3f} c_loss={np.mean(closs):.3f} gt_w={last['gt_wins']:2d} | "
        f"tj_r={np.mean(tjr):+.3f} tj_w={last['tj_wins']:2d} sw={np.mean(sw) if sw else float('nan'):6.1f} dist_w={last['dist_w']:2d}"
    )
    if nas_hist:
        arches = []
        for it, a, n in nas_hist:
            if not arches or arches[-1][1] != a:
                arches.append((it, a, n))
        n_vals = [n for it, _, n in nas_hist if it >= 5]
        print(f"   NAS transitions: {arches[:10]} | distinct_arches min/med/max={min(n_vals)}/{np.median(n_vals):.1f}/{max(n_vals)}")
    # Check for errors/warnings or notable promo lines
    errs = [x for x in promos if any(k in x[1] for k in ("Error", "Traceback", "WARN", "nan"))]
    if errs:
        print(f"   ERRORS/WARNS ({len(errs)}): {errs[:3]}")

print("=== CURRENT STATUS ===")
for tag, env in [
    ("r26_fast_s42", "Hopper-v5"),
    ("r26_fast_s42", "LunarLander-v3"),
    ("r26_nas_s42", "Hopper-v5"),
    ("r26_nas_s42", "LunarLander-v3"),
    ("r26_nas_s43", "LunarLander-v3"),
    ("r26_nas_s43", "Hopper-v5"),
]:
    summarize(tag, env)

# Find matched iteration for Hopper and Lander
def get_cur(tag, env):
    p = Path(f"checkpoints/{tag}/{env}/train.log")
    if not p.exists(): return 0
    rows, *_ = parse_log(p)
    return rows[-1]["it"] if rows else 0

h_it = min(get_cur("r26_fast_s42", "Hopper-v5"), get_cur("r26_nas_s42", "Hopper-v5"))
l_it = get_cur("r26_nas_s43", "LunarLander-v3")

print(f"\n=== MATCHED ITER COMPARISON: Hopper-v5 @ it={h_it} ===")
for tag in ["r25_s42", "r25_s43", "r25_s44", "r26_fast_s42", "r26_nas_s42"]:
    summarize(tag, "Hopper-v5", max_it=h_it)

print(f"\n=== MATCHED ITER COMPARISON: LunarLander-v3 @ it={l_it} ===")
for tag in ["r25_s42", "r25_s43", "r25_s44", "r26_nas_s43"]:
    summarize(tag, "LunarLander-v3", max_it=l_it)
