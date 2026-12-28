#!/usr/bin/env python3
"""Reusable Ablation Suite Runner for Unified Architecture (A1 - A5).

Runs matched-seed experiments across:
  - A1 (Honesty Test): adam_only vs architect_only vs architect_polish
  - A2 (Blame Decomposition): decomposed (d_pol, d_env, kappa) vs raw_td
  - A3 (Distributional Check): PopArt-TQC (5x16) vs Scalar PopArt MSE (5x1)
  - A4 (Compilation Ratchet): log-uniform L in {1..64} vs fixed L = 4
  - A5 (Real-Data Supervision): J_imag + L_beh vs J_imag alone

Emits concise one-line table rows + machine-readable JSON summary.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from train_graph import build_parser, run_training


ABLATION_SPECS: dict[str, list[tuple[str, list[str]]]] = {
    "A1": [
        ("A1a_adam_only", ["--mode", "adam_only"]),
        ("A1b_arch_only", ["--mode", "architect_only"]),
        ("A1c_arch_polish", ["--mode", "architect_polish"]),
    ],
    "A2": [
        ("A2a_decomposed", ["--mode", "architect_polish", "--blame-mode", "decomposed"]),
        ("A2b_raw_td", ["--mode", "architect_polish", "--blame-mode", "raw_td"]),
    ],
    "A3": [
        ("A3a_tqc_5x16", ["--mode", "architect_polish", "--n-quant", "16"]),
        ("A3b_scalar_5x1", ["--mode", "architect_polish", "--n-quant", "1"]),
    ],
    "A4": [
        ("A4a_var_L1_64", ["--mode", "architect_polish", "--wm-seg-lengths", "1,2,4,8,16,32,64"]),
        ("A4b_fixed_L4", ["--mode", "architect_polish", "--wm-seg-lengths", "4"]),
    ],
    "A5": [
        ("A5a_imag_plus_beh", ["--mode", "architect_polish", "--use-beh-supervision"]),
        ("A5b_imag_only", ["--mode", "architect_polish", "--no-beh-supervision"]),
    ],
}


def main():
    p = argparse.ArgumentParser(description="Run A1-A5 ablations with matched seeds and budgets")
    p.add_argument("--ablation", type=str, default="A1", choices=["A1", "A2", "A3", "A4", "A5", "ALL"])
    p.add_argument("--env", type=str, default="LunarLanderContinuous-v3")
    p.add_argument("--seeds", type=str, default="0")
    p.add_argument("--iterations", type=int, default=15)
    p.add_argument("--n-opt", type=int, default=12)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=str, default="ablation_summary.json")
    p.add_argument("--extra-args", nargs="*", default=[])
    args = p.parse_args()

    keys = ["A1", "A2", "A3", "A4", "A5"] if args.ablation == "ALL" else [args.ablation]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    t0 = time.time()
    all_runs: list[dict] = []
    train_parser = build_parser()

    print(f"{'Run':<20} {'Seed':>4} {'BestCRN':>8} {'CVaR02':>8} {'OOD20':>7} {'Nodes':>6} {'CtxS':>6} {'Time':>6}")
    print("-" * 74)

    for ab_key in keys:
        for variant_name, variant_flags in ABLATION_SPECS[ab_key]:
            for sd in seeds:
                cli = [
                    "--env", args.env,
                    "--iterations", str(args.iterations),
                    "--n-opt", str(args.n_opt),
                    "--seed", str(sd),
                    "--device", args.device,
                ] + variant_flags + list(args.extra_args)
                t_args = train_parser.parse_args(cli)
                summary = run_training(t_args)
                fin = summary.get("final_row") or {}
                rec = {
                    "ablation": ab_key,
                    "variant": variant_name,
                    "seed": sd,
                    "best_elite_crn": summary["best_elite_crn"],
                    "best_elite_cvar02": summary["best_elite_cvar02"],
                    "ood_wind20": fin.get("ood_wind20"),
                    "eff_nodes": fin.get("eff_nodes"),
                    "steps_per_sw": fin.get("steps_per_sw"),
                    "logstd_wide": fin.get("logstd_wide"),
                    "ctx_sens": fin.get("ctx_sens"),
                    "elapsed_s": summary["total_elapsed_s"],
                }
                all_runs.append(rec)
                ood_str = f"{rec['ood_wind20']:7.1f}" if rec["ood_wind20"] is not None else "    n/a"
                print(
                    f"{variant_name:<20} {sd:4d} {rec['best_elite_crn']:8.1f} {rec['best_elite_cvar02']:8.1f} "
                    f"{ood_str} {rec['eff_nodes']:6.2f} {rec['ctx_sens']:6.3f} {rec['elapsed_s']:5.1f}s"
                )

    out_payload = {
        "env": args.env,
        "ablation": args.ablation,
        "seeds": seeds,
        "total_elapsed_s": round(time.time() - t0, 2),
        "runs": all_runs,
    }
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"Saved summary to {args.out}")


if __name__ == "__main__":
    main()
