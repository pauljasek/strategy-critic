#!/usr/bin/env python3
"""Summarize Strategy Critic v3 runs into concise milestone tables + JSON."""

from __future__ import annotations

import glob
import json
import os
import sys


def summarize_file(path: str) -> dict:
    with open(path) as f:
        d = json.load(f)
    name = os.path.basename(path).replace(".json", "")
    cfg = d.get("config", {})
    ms = d.get("milestones", [])
    rows = []
    for m in ms:
        id_s = m.get("id15") or {}
        ood_s = m.get("ood20") or {}
        rows.append({
            "steps": m.get("env_steps"),
            "ms": m.get("milestone_steps"),
            "id_iqm": id_s.get("iqm"),
            "id_mean": id_s.get("mean"),
            "id_se": id_s.get("se"),
            "id_land": f"{id_s.get('n_land', 0)}/{id_s.get('n_seeds', 0)}",
            "ood_iqm": ood_s.get("iqm") if ood_s else None,
            "ood_land": f"{ood_s.get('n_land', 0)}/{ood_s.get('n_seeds', 0)}" if ood_s else "-",
            "nodes": f"{m.get('eff_nodes', 0):.1f} ({m.get('active_slots', 0):.0f}/{m.get('m_max', 0)})",
            "wm_mae": m.get("wm_term_rew_mae"),
            "cont_rec": m.get("wm_term_cont_recall"),
            "ol_mse": m.get("wm_ol_e_mse"),
        })
    return {
        "name": name,
        "mode": cfg.get("mode"),
        "env": cfg.get("env"),
        "seed": cfg.get("seed"),
        "steps": d.get("total_env_steps"),
        "elapsed_s": d.get("total_elapsed_s"),
        "last3_id_iqm": d.get("last3_id15_iqm"),
        "last3_id_land": d.get("last3_id15_land_rate"),
        "last3_ood_iqm": d.get("last3_ood20_iqm"),
        "milestones": rows,
    }


def main(paths: list[str]) -> None:
    files: list[str] = []
    for p in paths:
        files.extend(sorted(glob.glob(p)))
    if not files:
        print("No summary files matched.")
        return
    for fp in files:
        s = summarize_file(fp)
        print(
            f"=== {s['name']} | mode={s['mode']} env={s['env']} seed={s['seed']} "
            f"steps={s['steps']} dt={s['elapsed_s']}s | "
            f"last3: id_iqm={s['last3_id_iqm']} land={s['last3_id_land']} ood_iqm={s['last3_ood_iqm']} ==="
        )
        print(f"{'MS':>7} {'Steps':>7} {'ID_IQM':>8} {'ID_Mean±SE':>14} {'ID_Land':>8} {'OOD_IQM':>8} {'OOD_Land':>8} {'Nodes':>14} {'WM_MAE':>7} {'ContR':>6} {'OL_MSE':>8}")
        for r in s["milestones"]:
            ms_s = str(r["ms"] or r["steps"])
            id_ms = f"{r['id_mean']:+6.1f}±{r['id_se']:.1f}" if r["id_mean"] is not None else "-"
            ood_s = f"{r['ood_iqm']:+8.1f}" if r["ood_iqm"] is not None else "       -"
            print(
                f"{ms_s:>7} {r['steps']:>7} {r['id_iqm']:+8.1f} {id_ms:>14} {r['id_land']:>8} "
                f"{ood_s} {r['ood_land']:>8} {r['nodes']:>14} {r['wm_mae']:>7.1f} {r['cont_rec']:>6.2f} {r['ol_mse']:>8.4f}"
            )


if __name__ == "__main__":
    main(sys.argv[1:])
