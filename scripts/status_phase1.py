"""Concise status & per-profile attribution summary script for Phase 1 runs.

Usage:
    .venv/bin/python scripts/status_phase1.py checkpoints/phase1_*
"""

from __future__ import annotations

import glob
import json
import os
import sys


def summarize_run(run_dir: str) -> None:
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(metrics_path):
        print(f"{run_dir}: no metrics.jsonl yet")
        return

    rows = []
    with open(metrics_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        print(f"{run_dir}: empty metrics.jsonl")
        return

    last = rows[-1]
    evals = [r["eval"] for r in rows if r.get("eval")]
    last_eval = evals[-1] if evals else {}
    best_eval = last.get("best_eval_return", float("nan"))
    sec_med = sorted(r.get("cycle_sec", 0.0) for r in rows)[len(rows) // 2]

    gen_str = ""
    if "eval_gen_mean" in last_eval:
        gen_str = (
            f" gen={last_eval['eval_gen_mean']:.1f}±{last_eval.get('eval_gen_pol_std', float('nan')):.1f}"
        )
    dial_str = f"({last_eval['eval_selected_dial']})" if "eval_selected_dial" in last_eval else ""
    elite_v = last.get("best_elite_ret", float("nan"))
    tail_str = (
        f"elite={elite_v:.1f}"
        if (isinstance(elite_v, (int, float)) and elite_v == elite_v)
        else f"maxRet={last.get('cycle_ret_max', float('nan')):.1f}"
    )

    print(
        f"=== {run_dir} | c={last['cycle']} S{last['stage']} steps={last['total_env_steps']} "
        f"pol/c={last.get('policies_per_cycle', '?')} med={sec_med:.1f}s/c | bestEval={best_eval:.1f} "
        f"lastEval={last_eval.get('eval_mean', float('nan')):.1f}{dial_str} "
        f"iqm={last_eval.get('eval_iqm', float('nan')):.1f}{gen_str} "
        f"{tail_str} ==="
    )
    timed = [r["timing"] for r in rows if r.get("timing")]
    if timed:
        def _med(k: str) -> float:
            vals = sorted(t.get(k, 0.0) for t in timed)
            return vals[len(vals) // 2]
        print(
            f"  timing(med s): roll={_med('rollout'):.2f} wm={_med('wm'):.2f} skill={_med('skill'):.2f} "
            f"feas={_med('feas'):.2f} critic={_med('critic'):.2f} arch={_med('arch'):.2f} "
            f"eval={_med('eval'):.2f} ckpt={_med('ckpt'):.2f} | steps/s={_med('steps_per_sec'):.0f}"
        )
    imag = last.get("imag", {})
    imag_str = ""
    if imag and imag.get("imag_active", 0.0) > 0.5:
        imag_str = (
            f" | imag=ON(wm_dyn={imag.get('last_wm_dyn', float('nan')):.3f}"
            + (f" hs={imag['imag_hs_loss']:.3f}" if "imag_hs_loss" in imag else "")
            + (f" bp={imag['imag_bp_loss']:.3f}" if "imag_bp_loss" in imag else "")
            + ")"
        )
    jumpy = last.get("jumpy", {})
    if jumpy:
        tr_s = ""
        if "jumpy_trusted" in jumpy:
            tr_s = " trust=ON" if jumpy["jumpy_trusted"] > 0.5 else " trust=OFF"
        rrel_s = f" r_rel={jumpy['jumpy_r_rel_err']:.2f}" if "jumpy_r_rel_err" in jumpy else ""
        imag_str += (
            f" | jumpy(z_l2={jumpy.get('jumpy_z_l2', float('nan')):.2f} "
            f"r_mae={jumpy.get('jumpy_r_mae', float('nan')):.2f}{rrel_s} "
            f"sig={jumpy.get('jumpy_sigma_wm', float('nan')):.2f}{tr_s})"
        )
    q_corr = last.get("critic", {}).get("q_corr", None)
    q_corr_s = f" q_r={q_corr:+.2f}" if isinstance(q_corr, (int, float)) else ""
    print(
        f"  skill_loss={last.get('skill', {}).get('skill_loss', float('nan')):.3f} "
        f"lift_mean={last.get('lift', {}).get('lift_mean', float('nan')):+.3f} "
        f"lift_p90={last.get('lift', {}).get('lift_p90', float('nan')):+.3f} "
        f"arr_true={last.get('feas', {}).get('feas_true_mean', float('nan')):.3f} "
        f"feas_mae={last.get('feas', {}).get('feas_mae', float('nan')):.3f} "
        f"q_td={last.get('critic', {}).get('q_td_mae', float('nan')):.2f}{q_corr_s} "
        f"arch_J={last.get('architect', {}).get('arch_J', float('nan')):.2f}{imag_str}"
    )

    profs = last.get("profiles", {})
    if profs:
        print(
            "  profile           |   n |  ret_mu |  ret_p90 |  bt_rate | cal_gap | behav_d | arr_err | dir_cos | fr_mu_dp | fr_sig_dp"
        )
        for name in sorted(profs.keys()):
            m = profs[name]
            dcos = m.get("dir_cos_mean", float("nan"))
            dcos_s = f"{dcos:+7.3f}" if (isinstance(dcos, (int, float)) and dcos == dcos) else "    nan"
            print(
                f"  {name:17s} | {int(m['n']):3d} | {m['return_mean']:7.1f} | {m['return_p90']:8.1f} | "
                f"{m['elite_breakthrough_rate']:8.3f} | {m['critic_cal_gap']:+7.1f} | "
                f"{m['archive_behav_dist']:7.3f} | {m['arrival_err_mean']:7.3f} | {dcos_s} | "
                f"{m['skill_frontier_mu_drop']:+8.4f} | {m['skill_frontier_sigma_drop']:+9.4f}"
            )


def main(argv: list[str]) -> None:
    targets = argv if argv else sorted(glob.glob("checkpoints/phase1_*"))
    if not targets:
        print("No Phase 1 run directories found.")
        return
    for t in targets:
        if os.path.isdir(t):
            summarize_run(t)


if __name__ == "__main__":
    main(sys.argv[1:])
