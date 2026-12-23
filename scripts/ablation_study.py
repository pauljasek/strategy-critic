"""Controlled ablation study for Strategy Critic upgrades.

Runs two complementary evaluations:
  1. Offline critic ablation (mode=offline): fixed dataset of policies evaluated on
     held-out Pearson r, Spearman rho, and zero-shot fresh-init gradient ascent gain.
  2. Online closed-loop RL ablation (mode=online): leave-one-out runs of train.py on
     identical seeds measuring solve rate, iterations/policies to solve, fresh-opt
     return, elite-opt return, out-of-sample r, and wall-clock time.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from policy_graph import PolicyGraphSpec
from policy_model import PolicyModel
from rollout_manager import RolloutManager
from strategy_critic_model import StrategyCriticEnsemble
from train import make_random_policy_params, optimize_policies_via_critic, pearson_corr, set_seed


def spearman_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    xr = torch.argsort(torch.argsort(x.detach().float())).float()
    yr = torch.argsort(torch.argsort(y.detach().float())).float()
    return pearson_corr(xr, yr)


OFFLINE_CONFIGS = {
    "full": dict(
        num_critics=3,
        lcb_beta=0.5,
        num_probes=32,
        sign_equivariant=True,
        num_bins=32,
        rank_loss_weight=0.5,
        use_signed_mp=True,
        update_edges=True,
    ),
    "-probes": dict(
        num_critics=3,
        lcb_beta=0.5,
        num_probes=0,
        sign_equivariant=True,
        num_bins=32,
        rank_loss_weight=0.5,
        use_signed_mp=True,
        update_edges=True,
    ),
    "-sign_eq": dict(
        num_critics=3,
        lcb_beta=0.5,
        num_probes=32,
        sign_equivariant=False,
        num_bins=32,
        rank_loss_weight=0.5,
        use_signed_mp=True,
        update_edges=True,
    ),
    "-hl_gauss": dict(
        num_critics=3,
        lcb_beta=0.5,
        num_probes=32,
        sign_equivariant=True,
        num_bins=1,
        rank_loss_weight=0.5,
        use_signed_mp=True,
        update_edges=True,
    ),
    "-rank_loss": dict(
        num_critics=3,
        lcb_beta=0.5,
        num_probes=32,
        sign_equivariant=True,
        num_bins=32,
        rank_loss_weight=0.0,
        use_signed_mp=True,
        update_edges=True,
    ),
    "-ensemble_lcb": dict(
        num_critics=1,
        lcb_beta=0.0,
        num_probes=32,
        sign_equivariant=True,
        num_bins=32,
        rank_loss_weight=0.5,
        use_signed_mp=True,
        update_edges=True,
    ),
    "-lcb_only": dict(
        num_critics=3,
        lcb_beta=0.0,
        num_probes=32,
        sign_equivariant=True,
        num_bins=32,
        rank_loss_weight=0.5,
        use_signed_mp=True,
        update_edges=True,
    ),
    "-signed_mp": dict(
        num_critics=3,
        lcb_beta=0.5,
        num_probes=32,
        sign_equivariant=True,
        num_bins=32,
        rank_loss_weight=0.5,
        use_signed_mp=False,
        update_edges=True,
    ),
    "-update_edges": dict(
        num_critics=3,
        lcb_beta=0.5,
        num_probes=32,
        sign_equivariant=True,
        num_bins=32,
        rank_loss_weight=0.5,
        use_signed_mp=True,
        update_edges=False,
    ),
}


ONLINE_ABLATIONS: list[tuple[str, list[str]]] = [
    ("full", []),
    ("-probes", ["--num-probes", "0"]),
    ("-sign_eq", ["--no-sign-equivariant"]),
    ("-hl_gauss", ["--num-bins", "1"]),
    ("-rank_loss", ["--rank-loss-weight", "0.0"]),
    ("-ensemble_lcb", ["--num-critics", "1", "--lcb-beta", "0.0"]),
    ("-lcb_only", ["--lcb-beta", "0.0"]),
    ("-crn_seeds", ["--no-shared-eval-seeds"]),
    ("-signed_mp", ["--no-signed-mp"]),
    ("-update_edges", ["--no-update-edges"]),
]


def run_offline_ablation(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_kwargs = {"input_dim": 4, "hidden_dims": (64, 64), "action_dim": 2, "activation": "tanh"}
    spec = PolicyGraphSpec.from_policy_model(PolicyModel(**policy_kwargs))

    n_total = args.offline_total
    n_train = int(n_total * 0.75)
    print(f"[Offline] Generating {n_total} random policies ({args.episodes_per_policy} eps each)...", flush=True)
    all_params = make_random_policy_params(n_total, policy_kwargs)
    fresh_test_inits = make_random_policy_params(32, policy_kwargs)

    with RolloutManager(num_rollout_workers=args.num_rollout_workers, env_id="CartPole-v1") as rm:
        trajs, mean_rets, _ = rm.rollout_flat(
            flat_params_cpu=all_params,
            layer_dims=spec.layer_dims,
            activation=spec.activation,
            deterministic=False,
            episodes_per_policy=args.episodes_per_policy,
            base_seed=args.seed * 1000,
            collect_trajectories=True,
            shared_env_seeds=True,
        )
        _, base_fresh_rets, _ = rm.rollout_flat(
            flat_params_cpu=fresh_test_inits,
            layer_dims=spec.layer_dims,
            activation=spec.activation,
            deterministic=False,
            episodes_per_policy=5,
            base_seed=args.seed * 9000,
            collect_trajectories=False,
            shared_env_seeds=True,
        )
    all_obs = torch.cat([t["obs"] for t in trajs[:64]], dim=0)
    all_returns = torch.tensor(mean_rets, dtype=torch.float32)
    base_fresh_mean = float(np.mean(base_fresh_rets))
    print(
        f"[Offline] Dataset ready: train={n_train} val={n_total - n_train} | "
        f"return mean={all_returns.mean():.1f} std={all_returns.std():.1f} max={all_returns.max():.1f} | "
        f"fresh baseline={base_fresh_mean:.1f}",
        flush=True,
    )

    tr_p, va_p = all_params[:n_train], all_params[n_train:]
    tr_r, va_r = all_returns[:n_train], all_returns[n_train:]

    selected = args.configs if args.configs else list(OFFLINE_CONFIGS.keys())
    results = []
    with RolloutManager(num_rollout_workers=args.num_rollout_workers, env_id="CartPole-v1") as rm:
        for name in selected:
            cfg = OFFLINE_CONFIGS[name]
            set_seed(args.seed + 100)
            t0 = time.perf_counter()
            critic = StrategyCriticEnsemble(
                graph_spec=spec,
                num_critics=cfg["num_critics"],
                d_model=24,
                d_edge=8,
                num_layers=3,
                num_heads=4,
                head_dropout=0.1,
                update_edges=cfg["update_edges"],
                use_signed_mp=cfg["use_signed_mp"],
                num_probes=cfg["num_probes"],
                sign_equivariant=cfg["sign_equivariant"],
                num_bins=cfg["num_bins"],
                max_return=550.0,
                return_transform="log1p",
            ).to(device)
            if cfg["num_probes"] > 0:
                critic.init_probing_states_from_obs(all_obs, noise_std=0.02)
            critic.set_return_stats_from_raw(tr_r)

            opts = [torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3) for m in critic.critics]
            for epoch in range(args.offline_epochs):
                critic.train()
                for m, opt in zip(critic.critics, opts):
                    perm = torch.randperm(n_train)
                    for s in range(0, n_train, 32):
                        idx = perm[s : s + 32]
                        loss, _ = m.compute_loss(
                            tr_p[idx].to(device),
                            tr_r[idx].to(device),
                            rank_loss_weight=cfg["rank_loss_weight"],
                        )
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()

            train_sec = time.perf_counter() - t0
            critic.eval()
            with torch.no_grad():
                pm, ps = critic.forward_mean_std(va_p.to(device))
                pm = pm.cpu()
                va_t = critic.transform_return(va_r)
                val_r = pearson_corr(pm, va_t)
                val_rho = spearman_corr(pm, va_r)

            t_opt = time.perf_counter()
            opt_params, _, _, _ = optimize_policies_via_critic(
                critic=critic,
                init_params=fresh_test_inits,
                num_steps=30,
                lr=0.015,
                lcb_beta=cfg["lcb_beta"],
                weight_reg=0.0,
                trust_reg=0.005,
                grad_clip=1.0,
                device=device,
                microbatch_size=32,
            )
            opt_sec = time.perf_counter() - t_opt
            _, opt_rets, _ = rm.rollout_flat(
                flat_params_cpu=opt_params,
                layer_dims=spec.layer_dims,
                activation=spec.activation,
                deterministic=False,
                episodes_per_policy=5,
                base_seed=args.seed * 9000,
                collect_trajectories=False,
                shared_env_seeds=True,
            )
            opt_mean = float(np.mean(opt_rets))
            opt_max = float(np.max(opt_rets))
            row = {
                "name": name,
                "val_r": round(val_r, 4),
                "val_rho": round(val_rho, 4),
                "fresh_before": round(base_fresh_mean, 1),
                "fresh_after": round(opt_mean, 1),
                "fresh_max": round(opt_max, 1),
                "train_s": round(train_sec, 1),
                "opt_s": round(opt_sec, 1),
            }
            results.append(row)
            print(
                f"  {name:14s} | val_r={val_r:+.3f} rho={val_rho:+.3f} | "
                f"zero-shot: {base_fresh_mean:.1f} -> {opt_mean:5.1f} (max={opt_max:5.1f}) | "
                f"train={train_sec:4.1f}s opt={opt_sec:3.1f}s",
                flush=True,
            )

    print("\n=== OFFLINE ABLATION SUMMARY ===")
    print(f"{'Config':14s} | {'val_r':>7s} | {'rho':>7s} | {'0-shot':>7s} | {'max':>6s} | {'train_s':>7s}")
    print("-" * 64)
    for r in results:
        print(
            f"{r['name']:14s} | {r['val_r']:+7.3f} | {r['val_rho']:+7.3f} | "
            f"{r['fresh_after']:7.1f} | {r['fresh_max']:6.1f} | {r['train_s']:7.1f}"
        )
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)


def parse_online_output(text: str) -> dict:
    iter_rows = []
    iter_re = re.compile(
        r"\[iter (\d+)\].*elite=\s*([0-9.nan]+)\s+fresh=\s*([0-9.nan]+)\s+rand=\s*([0-9.nan]+)\s+"
        r"best_opt=\s*([0-9.]+)\s+\|\s+c_loss=([0-9.]+).*oos_r=([+-]?[0-9.nan]+)"
    )
    for m in iter_re.finditer(text):
        it = int(m.group(1))
        elite = float(m.group(2)) if m.group(2) != "nan" else float("nan")
        fresh = float(m.group(3)) if m.group(3) != "nan" else float("nan")
        best_opt = float(m.group(5))
        c_loss = float(m.group(6))
        oos_r = float(m.group(7)) if "nan" not in m.group(7) else float("nan")
        iter_rows.append(dict(iter=it, elite=elite, fresh=fresh, best_opt=best_opt, c_loss=c_loss, oos_r=oos_r))

    post = [r for r in iter_rows if not np.isnan(r["fresh"])]
    fin_re = re.search(r"Best critic-opt:\s*([0-9.]+)\s*\|\s*Best eval mean:\s*([0-9.\-inf]+)\s*\|\s*Solved:\s*(True|False)", text)
    solved = (fin_re.group(3) == "True") if fin_re else False
    best_eval = float(fin_re.group(2)) if (fin_re and fin_re.group(2) != "-inf") else 0.0
    solve_iter = (post[-1]["iter"] + 1) if (solved and post) else None

    return {
        "solved": solved,
        "solve_iter": solve_iter,
        "best_eval": round(best_eval, 2),
        "max_fresh": round(max((r["fresh"] for r in post), default=0.0), 1),
        "mean_fresh": round(float(np.mean([r["fresh"] for r in post])) if post else 0.0, 1),
        "max_elite": round(max((r["elite"] for r in post), default=0.0), 1),
        "mean_oos_r": round(float(np.nanmean([r["oos_r"] for r in post])) if post else 0.0, 3),
        "post_iters": len(post),
    }


def run_online_ablation(args):
    python_bin = sys.executable
    selected = set(args.configs) if args.configs else None
    results = []

    for name, extra_flags in ONLINE_ABLATIONS:
        if selected is not None and name not in selected:
            continue
        for seed in args.seeds:
            cmd = [
                python_bin,
                os.path.join(REPO_ROOT, "train.py"),
                "--seed",
                str(seed),
                "--warmup-iters",
                str(args.warmup_iters),
                "--iters",
                str(args.online_iters),
                "--episodes-per-policy",
                str(args.episodes_per_policy),
                "--num-rollout-workers",
                str(args.num_rollout_workers),
                "--eval-every",
                str(args.eval_every),
                "--eval-episodes",
                "100",
                "--stop-when-solved",
                *extra_flags,
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
            elapsed = time.perf_counter() - t0
            parsed = parse_online_output(proc.stdout)
            row = {
                "name": name,
                "seed": seed,
                "exit_code": proc.returncode,
                "elapsed_s": round(elapsed, 1),
                **parsed,
            }
            results.append(row)
            print(
                f"  {name:14s} (seed={seed:3d}) | solved={str(row['solved']):5s} "
                f"iter={str(row['solve_iter']):4s} eval={row['best_eval']:6.2f} | "
                f"fresh_max={row['max_fresh']:5.1f} elite_max={row['max_elite']:5.1f} "
                f"oos_r={row['mean_oos_r']:+.3f} | {elapsed:5.1f}s",
                flush=True,
            )
            if proc.returncode != 0:
                print("    STDERR:", proc.stderr[-400:], flush=True)

    print("\n=== ONLINE CLOSED-LOOP ABLATION SUMMARY ===")
    print(
        f"{'Config':14s} | {'Seed':>4s} | {'Solved':>6s} | {'Iter':>4s} | {'Eval100':>7s} | "
        f"{'MaxFresh':>8s} | {'MaxElite':>8s} | {'OOS_r':>6s} | {'Time(s)':>7s}"
    )
    print("-" * 86)
    for r in results:
        print(
            f"{r['name']:14s} | {r['seed']:4d} | {str(r['solved']):>6s} | {str(r['solve_iter']):>4s} | "
            f"{r['best_eval']:7.2f} | {r['max_fresh']:8.1f} | {r['max_elite']:8.1f} | "
            f"{r['mean_oos_r']:+6.3f} | {r['elapsed_s']:7.1f}"
        )

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Ablation study for Strategy Critic upgrades")
    parser.add_argument("--mode", choices=["offline", "online"], default="offline")
    parser.add_argument("--configs", nargs="*", default=None, help="Subset of config names to run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--offline-total", type=int, default=384)
    parser.add_argument("--offline-epochs", type=int, default=15)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--online-iters", type=int, default=8)
    parser.add_argument("--episodes-per-policy", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--num-rollout-workers", type=int, default=4)
    parser.add_argument("--output-json", type=str, default="")
    args = parser.parse_args()

    if args.mode == "offline":
        run_offline_ablation(args)
    else:
        run_online_ablation(args)


if __name__ == "__main__":
    main()
