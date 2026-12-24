"""Controlled ablation study for Strategy Critic (simplified Graph Transformer Ensemble)."""

import argparse
import json
import os
import sys
import time
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from policy_graph import PolicyGraphSpec
from policy_model import PolicyModel
from rollout_manager import RolloutManager, inspect_env
from strategy_critic_model import StrategyCriticEnsemble
from train import make_random_policy_params, optimize_policies_via_critic, pearson_corr, set_seed


def spearman_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    xr = torch.argsort(torch.argsort(x.detach().float())).float()
    yr = torch.argsort(torch.argsort(y.detach().float())).float()
    return pearson_corr(xr, yr)


OFFLINE_CONFIGS = {
    "default": dict(num_critics=3, lcb_beta=0.5, rank_loss_weight=0.5, use_signed_mp=True, update_edges=True, return_transform="symlog"),
    "-rank_loss": dict(num_critics=3, lcb_beta=0.5, rank_loss_weight=0.0, use_signed_mp=True, update_edges=True, return_transform="symlog"),
    "-ensemble_lcb": dict(num_critics=1, lcb_beta=0.0, rank_loss_weight=0.5, use_signed_mp=True, update_edges=True, return_transform="symlog"),
    "-lcb_only": dict(num_critics=3, lcb_beta=0.0, rank_loss_weight=0.5, use_signed_mp=True, update_edges=True, return_transform="symlog"),
    "-signed_mp": dict(num_critics=3, lcb_beta=0.5, rank_loss_weight=0.5, use_signed_mp=False, update_edges=True, return_transform="symlog"),
    "-update_edges": dict(num_critics=3, lcb_beta=0.5, rank_loss_weight=0.5, use_signed_mp=True, update_edges=False, return_transform="symlog"),
    "-symlog": dict(num_critics=3, lcb_beta=0.5, rank_loss_weight=0.5, use_signed_mp=True, update_edges=True, return_transform="raw"),
}


def main():
    parser = argparse.ArgumentParser(description="Offline leave-one-out ablation study")
    parser.add_argument("--env-id", type=str, default="CartPole-v1")
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[64, 64])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline-total", type=int, default=384)
    parser.add_argument("--offline-epochs", type=int, default=12)
    parser.add_argument("--episodes-per-policy", type=int, default=5)
    parser.add_argument("--num-rollout-workers", type=int, default=4)
    parser.add_argument("--output-json", type=str, default="")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_info = inspect_env(args.env_id)
    det = env_info["action_type"] == "continuous"
    policy_kwargs = {
        "input_dim": env_info["obs_dim"],
        "hidden_dims": tuple(args.hidden_dims),
        "action_dim": env_info["action_dim"],
        "activation": "tanh",
    }
    spec = PolicyGraphSpec.from_policy_model(PolicyModel(**policy_kwargs))
    n_train = int(args.offline_total * 0.75)

    all_params = make_random_policy_params(args.offline_total, policy_kwargs)
    fresh_inits = make_random_policy_params(32, policy_kwargs)

    with RolloutManager(num_rollout_workers=args.num_rollout_workers, env_id=args.env_id) as rm:
        _, mean_rets, _ = rm.rollout_flat(
            all_params,
            spec.layer_dims,
            spec.activation,
            det,
            args.episodes_per_policy,
            args.seed * 1000,
            False,
            shared_env_seeds=True,
            action_type=env_info["action_type"],
            action_low=env_info["action_low"],
            action_high=env_info["action_high"],
        )
        _, base_fresh_rets, _ = rm.rollout_flat(
            fresh_inits,
            spec.layer_dims,
            spec.activation,
            det,
            args.episodes_per_policy,
            args.seed * 9000,
            False,
            shared_env_seeds=True,
            action_type=env_info["action_type"],
            action_low=env_info["action_low"],
            action_high=env_info["action_high"],
        )

    all_returns = torch.tensor(mean_rets, dtype=torch.float32)
    base_mean = float(np.mean(base_fresh_rets))
    tr_p, va_p = all_params[:n_train], all_params[n_train:]
    tr_r, va_r = all_returns[:n_train], all_returns[n_train:]

    results = []
    with RolloutManager(num_rollout_workers=args.num_rollout_workers, env_id=args.env_id) as rm:
        for name, cfg in OFFLINE_CONFIGS.items():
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
                return_transform=cfg["return_transform"],
            ).to(device)
            critic.set_return_stats_from_raw(tr_r)
            opts = [torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3) for m in critic.critics]
            for _ in range(args.offline_epochs):
                critic.train()
                for m, opt in zip(critic.critics, opts):
                    perm = torch.randperm(n_train)
                    for s in range(0, n_train, 32):
                        idx = perm[s : s + 32]
                        loss, _ = m.compute_loss(
                            tr_p[idx].to(device), tr_r[idx].to(device), rank_loss_weight=cfg["rank_loss_weight"]
                        )
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
            train_s = time.perf_counter() - t0
            critic.eval()
            with torch.no_grad():
                pm, _ = critic.forward_mean_std(va_p.to(device))
                pm = pm.cpu()
                val_r = pearson_corr(pm, critic.transform_return(va_r))
                val_rho = spearman_corr(pm, va_r)

            opt_p, _, _, _ = optimize_policies_via_critic(
                critic, fresh_inits, 30, 0.015, cfg["lcb_beta"], 0.0, 0.005, 1.0, device, 32
            )
            _, opt_rets, _ = rm.rollout_flat(
                opt_p,
                spec.layer_dims,
                spec.activation,
                det,
                args.episodes_per_policy,
                args.seed * 9000,
                False,
                shared_env_seeds=True,
                action_type=env_info["action_type"],
                action_low=env_info["action_low"],
                action_high=env_info["action_high"],
            )
            row = {
                "name": name,
                "val_r": round(val_r, 4),
                "val_rho": round(val_rho, 4),
                "fresh_before": round(base_mean, 1),
                "fresh_after": round(float(np.mean(opt_rets)), 1),
                "fresh_max": round(float(np.max(opt_rets)), 1),
                "train_s": round(train_s, 1),
            }
            results.append(row)
            print(
                f"  {name:14s} | val_r={val_r:+.3f} rho={val_rho:+.3f} | "
                f"0-shot: {base_mean:.1f} -> {row['fresh_after']:6.1f} (max={row['fresh_max']:6.1f}) | {train_s:4.1f}s",
                flush=True,
            )

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
