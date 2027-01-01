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
    real_e = last.get("architect", {}).get("arch_realism_err", None)
    real_e_s = f" real_e={real_e:.3f}" if isinstance(real_e, (int, float)) and real_e == real_e else ""
    pool_adiv = last.get("cycle_act_div", None)
    pool_adiv_s = f" act_div={pool_adiv:.3f}" if isinstance(pool_adiv, (int, float)) and pool_adiv == pool_adiv else ""
    pol_stoch = last.get("cycle_pol_stoch", None)
    pol_stoch_s = f" stoch={pol_stoch:.3f}" if isinstance(pol_stoch, (int, float)) and pol_stoch == pol_stoch else ""
    cmd_sat = last.get("cycle_cmd_sat", None)
    cmd_km = last.get("cycle_cmd_kmax_ratio", None)
    cmd_nr = last.get("cycle_cmd_norm_ratio", None)
    if isinstance(cmd_km, (int, float)) and cmd_km == cmd_km:
        cmd_nr_s = f" cmd/rkm={cmd_km:.2f}"
        cmd_sat_s = f" ov3rm={cmd_sat*100:.0f}%" if isinstance(cmd_sat, (int, float)) and cmd_sat == cmd_sat else ""
    else:
        cmd_nr_s = f" cmd/rk={cmd_nr:.2f}" if isinstance(cmd_nr, (int, float)) and cmd_nr == cmd_nr else ""
        cmd_sat_s = f" ov4r={cmd_sat*100:.0f}%" if isinstance(cmd_sat, (int, float)) and cmd_sat == cmd_sat else ""
    wm_dyn = last.get("wm", {}).get("wm_dyn", float("nan"))
    wm_cos = last.get("wm", {}).get("wm_cos", None)
    wm_cos_s = f" wm_cos={wm_cos:+.2f}" if isinstance(wm_cos, (int, float)) and wm_cos == wm_cos else ""
    wm_coord = last.get("wm", {}).get("wm_coord", float("nan"))
    wm_svreg = last.get("wm", {}).get("wm_svreg", float("nan"))
    arch_d = last.get("architect", {})
    wm_reh_s = ""
    if arch_d.get("wm_imag_arch_active", 0.0) > 0.5:
        r_im = arch_d.get("arch_r_imag", float("nan"))
        wm_reh_s = f" | wm_reh=ON(r_im={r_im:.1f})"
    print(
        f"  wm_dyn={wm_dyn:.3f}{wm_cos_s} skill_loss={last.get('skill', {}).get('skill_loss', float('nan')):.3f} "
        f"arr={last.get('feas', {}).get('feas_true_mean', float('nan')):.3f} "
        f"f_mae={last.get('feas', {}).get('feas_mae', float('nan')):.3f} "
        f"q_td={last.get('critic', {}).get('q_td_mae', float('nan')):.2f}{q_corr_s} "
        f"arch_J={arch_d.get('arch_J', float('nan')):.1f}{real_e_s}{pool_adiv_s}{pol_stoch_s}{cmd_nr_s}{cmd_sat_s}{imag_str}{wm_reh_s}"
    )

    # Compact automatic collapse / pathology monitor (only flags real issues in Stage 1/2+)
    profs = last.get("profiles", {})
    alerts: list[str] = []
    stage = int(last.get("stage", 0))
    if isinstance(wm_dyn, (int, float)) and wm_dyn == wm_dyn and wm_dyn > 0.25:
        alerts.append(f"WM_DYN({wm_dyn:.2f})")
    if stage >= 1 and isinstance(wm_cos, (int, float)) and wm_cos == wm_cos and wm_cos < 0.50:
        alerts.append(f"WM_LAZY(cos={wm_cos:+.2f})")
    if isinstance(wm_coord, (int, float)) and wm_coord == wm_coord and wm_coord > 0.15:
        alerts.append(f"WM_DRIFT({wm_coord:.2f})")
    if isinstance(wm_svreg, (int, float)) and wm_svreg == wm_svreg and wm_svreg > 0.50:
        alerts.append(f"WM_COLLAPSE({wm_svreg:.2f})")
    if stage >= 2:
        if isinstance(pool_adiv, (int, float)) and pool_adiv == pool_adiv and pool_adiv < 0.05:
            alerts.append(f"ACT_COLLAPSE({pool_adiv:.3f})")
        c_ccos = last.get("cycle_ctrl_cos", None)
        c_dcos = last.get("cycle_dir_cos", None)
        if isinstance(c_ccos, (int, float)) and c_ccos == c_ccos:
            if c_ccos < 0.10:
                alerts.append(f"OFF_MANIFOLD(ctrl_cos={c_ccos:+.2f})")
        elif isinstance(c_dcos, (int, float)) and c_dcos == c_dcos and c_dcos < 0.10:
            alerts.append(f"OFF_MANIFOLD(cos={c_dcos:+.2f})")
        if isinstance(cmd_sat, (int, float)) and cmd_sat == cmd_sat and cmd_sat > 0.50:
            alerts.append(f"CMD_BLOWUP({cmd_sat*100:.0f}%)")
        if isinstance(q_corr, (int, float)) and q_corr == q_corr and q_corr < 0.10:
            alerts.append(f"CRITIC_FLAT(q_r={q_corr:+.2f})")
        exp_m = profs.get("exploit")
        if exp_m:
            cg = abs(float(exp_m.get("critic_cal_gap", 0.0)))
            rm = max(abs(float(exp_m.get("return_mean", 0.0))), 25.0)
            if cg > 0.40 * rm:
                alerts.append(f"CRITIC_GAP({exp_m['critic_cal_gap']:+.1f})")
    print(f"  health: {'OK' if not alerts else 'WARN [' + ', '.join(alerts) + ']'}")

    if profs:
        has_ctrl_cos = any("ctrl_cos_mean" in m and abs(float(m["ctrl_cos_mean"])) > 1e-9 for m in profs.values())
        if has_ctrl_cos:
            print(
                "  profile           |   n |  ret_mu |  ret_p90 | cal_gap | dir_div | act_div | arr_err | dir_cos | ctrl_cos | fr_mu_dp"
            )
        else:
            print(
                "  profile           |   n |  ret_mu |  ret_p90 | cal_gap | dir_div | act_div | arr_err | dir_cos | fr_mu_dp"
            )
        for name in sorted(profs.keys()):
            m = profs[name]
            dcos = m.get("dir_cos_mean", float("nan"))
            dcos_s = f"{dcos:+7.3f}" if (isinstance(dcos, (int, float)) and dcos == dcos) else "    nan"
            adiv = m.get("act_div_mean", float("nan"))
            adiv_s = f"{adiv:7.3f}" if (isinstance(adiv, (int, float)) and adiv == adiv) else "    nan"
            if has_ctrl_cos:
                ccos = m.get("ctrl_cos_mean", float("nan"))
                ccos_s = f"{ccos:+8.3f}" if (isinstance(ccos, (int, float)) and ccos == ccos) else "     nan"
                print(
                    f"  {name:17s} | {int(m['n']):3d} | {m['return_mean']:7.1f} | {m['return_p90']:8.1f} | "
                    f"{m['critic_cal_gap']:+7.1f} | {m['archive_behav_dist']:7.3f} | {adiv_s} | "
                    f"{m['arrival_err_mean']:7.3f} | {dcos_s} | {ccos_s} | "
                    f"{m['skill_frontier_mu_drop']:+8.4f}"
                )
            else:
                print(
                    f"  {name:17s} | {int(m['n']):3d} | {m['return_mean']:7.1f} | {m['return_p90']:8.1f} | "
                    f"{m['critic_cal_gap']:+7.1f} | {m['archive_behav_dist']:7.3f} | {adiv_s} | "
                    f"{m['arrival_err_mean']:7.3f} | {dcos_s} | "
                    f"{m['skill_frontier_mu_drop']:+8.4f}"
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
