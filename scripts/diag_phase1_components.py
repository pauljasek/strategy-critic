#!/usr/bin/env python3
"""Compact component-level diagnostics for Phase 1 runs (WM, Skill/Feas, Critic, Architect).

Usage:
    .venv/bin/python scripts/diag_phase1_components.py checkpoints/phase1_v9_*
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch


def _fmt(v, fmt=".3f"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "nan"
    return format(v, fmt)


def analyze_run(run_dir: Path) -> None:
    mpath = run_dir / "metrics.jsonl"
    if not mpath.exists():
        print(f"=== {run_dir.name}: no metrics.jsonl ===")
        return
    rows = [json.loads(line) for line in mpath.read_text().splitlines() if line.strip()]
    if not rows:
        return

    s0 = [r for r in rows if r.get("stage") == 0]
    s1 = [r for r in rows if r.get("stage") == 1]
    s2 = [r for r in rows if r.get("stage") == 2]
    snaps: list[tuple[str, dict]] = []
    if s0:
        snaps.append(("S0_end", s0[-1]))
    if s1:
        snaps.append(("S1_end", s1[-1]))
    if len(s2) >= 10:
        snaps.append(("S2_early", s2[min(4, len(s2) - 1)]))
        snaps.append(("S2_mid", s2[len(s2) // 2]))
    if s2:
        snaps.append(("S2_now", s2[-1]))

    last = rows[-1]
    print(f"\n==================== {run_dir.name} (c={last['cycle']} steps={last['total_env_steps']}) ====================")

    # 1. World Model (MoP-JEPA)
    print("  [World Model: MoP-JEPA]")
    print("    phase    |   c |  wm_loss |  wm_dyn |  wm_idm | wm_svreg | wm_coord |  wm_rew | wm_cont | wm_rtr")
    for label, r in snaps:
        wm = r.get("wm") or {}
        print(
            f"    {label:<8} | {r['cycle']:3d} | {_fmt(wm.get('wm_loss')):8} | {_fmt(wm.get('wm_dyn')):7} |"
            f" {_fmt(wm.get('wm_idm')):7} | {_fmt(wm.get('wm_svreg')):8} | {_fmt(wm.get('wm_coord')):8} |"
            f" {_fmt(wm.get('wm_rew')):7} | {_fmt(wm.get('wm_cont')):7} | {_fmt(wm.get('wm_router')):6}"
        )

    # 2. Skill Layer & Feasibility
    print("  [Skill Layer & Feasibility]")
    print("    phase    |   c | sk_loss | lift_mu | lift_p90 | arr_true | feas_mae | feas_sig")
    for label, r in snaps:
        sk = r.get("skill") or {}
        lf = r.get("lift") or {}
        fe = r.get("feas") or {}
        print(
            f"    {label:<8} | {r['cycle']:3d} | {_fmt(sk.get('skill_loss')):7} | {_fmt(lf.get('lift_mean'), '+.3f'):7} |"
            f" {_fmt(lf.get('lift_p90'), '+.3f'):8} | {_fmt(fe.get('feas_true_mean')):8} |"
            f" {_fmt(fe.get('feas_mae')):8} | {_fmt(fe.get('feas_sigma_mean')):8}"
        )

    # 3. Critic & Architect
    print("  [Critic Q & Architect A_phi]")
    print("    phase    |   c |  q_mc  |  q_td  | q_init | q_rank |  q_r  |  arch_J  | arch_Q  | sig_Q  | a_div | p_div | real_e")
    for label, r in snaps:
        q = r.get("critic") or {}
        a = r.get("architect") or {}
        print(
            f"    {label:<8} | {r['cycle']:3d} | {_fmt(q.get('q_mc_loss'), '.2f'):6} | {_fmt(q.get('q_td_loss'), '.2f'):6} |"
            f" {_fmt(q.get('q_init_loss'), '.2f'):6} | {_fmt(q.get('q_rank_loss'), '.2f'):6} |"
            f" {_fmt(q.get('q_corr'), '+.2f'):5} | {_fmt(a.get('arch_J'), '.1f'):8} | {_fmt(a.get('arch_q_mean'), '.1f'):7} |"
            f" {_fmt(a.get('arch_sigma_q'), '.2f'):6} | {_fmt(a.get('arch_div'), '.2f'):5} | {_fmt(a.get('arch_peer_div'), '.2f'):5} |"
            f" {_fmt(a.get('arch_realism_err'), '.3f'):6}"
        )

    # 4. Real Skill Execution Geometry from latest checkpoint buffer (last 80 episodes)
    ckpt_p = run_dir / "latest.pt"
    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        r_k = float(cfg.get("r_k", 1.0))
        eps = ck["buffer"]["episodes"][-80:]
        cmd_norms, act_norms, arr_dists, cos_list, prog_list = [], [], [], [], []
        for ep in eps:
            if not ep.attempts or ep.z.shape[0] < 2:
                continue
            k = max(1, int(cfg.get("macro_k", 1)))
            for idx, a in enumerate(ep.attempts):
                t0 = idx * k
                t1 = min(t0 + k, ep.z.shape[0] - 1)
                if t0 >= ep.z.shape[0] - 1:
                    break
                dz_cmd = a.z_cmd - a.z_start
                dz_real = ep.z[t1] - ep.z[t0]
                cn = float(np.linalg.norm(dz_cmd))
                rn = float(np.linalg.norm(dz_real))
                ad = float(a.arrival_dist)
                cmd_norms.append(cn)
                act_norms.append(rn)
                arr_dists.append(ad)
                if cn > 1e-5 and rn > 1e-5:
                    cos_list.append(float(np.dot(dz_cmd, dz_real) / (cn * rn)))
                if cn > 1e-5:
                    prog_list.append(1.0 - ad / cn)
        if cmd_norms:
            cn_a = np.asarray(cmd_norms)
            rn_a = np.asarray(act_norms)
            ad_a = np.asarray(arr_dists)
            co_a = np.asarray(cos_list) if cos_list else np.array([np.nan])
            pr_a = np.asarray(prog_list) if prog_list else np.array([np.nan])
            sat = float(np.mean(cn_a > 0.95 * r_k))
            # Also check actual Strategy parameter diversity across last 32 episodes (distinct policies)
            sids = list(dict.fromkeys([e.strategy_id for e in eps[-32:] if e.strategy_id in ck["buffer"]["strategy_params"]]))
            p_std = float("nan")
            if len(sids) >= 2:
                pmat = np.stack([ck["buffer"]["strategy_params"][s] for s in sids], axis=0)
                p_std = float(np.linalg.norm(pmat - pmat.mean(axis=0, keepdims=True), axis=-1).mean())
            print(
                f"  [Execution Geometry (last 80 eps) | r_k={r_k:.2f}] "
                f"cmd_||dz||={np.median(cn_a):.2f} (sat@95%={sat*100:.0f}%) | "
                f"real_||dz||={np.median(rn_a):.2f} | arr={np.median(ad_a):.2f} | "
                f"cos(cmd,real)={np.mean(co_a):+.3f} (p90={np.percentile(co_a,90):+.3f}) | "
                f"progress(1-arr/cmd)={np.median(pr_a):+.3f} | pol_param_L2={p_std:.3f}"
            )


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        paths = sorted(Path("checkpoints").glob("phase1_v9_*"))
    for p in paths:
        if p.is_dir():
            analyze_run(p)


if __name__ == "__main__":
    main()
