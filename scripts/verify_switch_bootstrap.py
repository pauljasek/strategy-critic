"""Offline ground-truth bias/variance verifier for R21 mid-episode policy switching return bootstrap methods.

Directly compares:
  1. Naive unmasked RTG (expected biased)
  2. Method A: trunc (truncated n-step bootstrap)
  3. Method B: telescope (exact multi-switch value-difference correction)
  4. Method C: blend (epistemic-uncertainty-gated interpolation between B and A)
across:
  - Regime 1: Synthetic multi-switch MDP with shared state-level critic bias b(s) (proves B/C cancel b(s)!)
  - Regime 2: Unfamiliar exploratory theta_2 with high epistemic uncertainty (proves C falls back safely to A!)
  - Regime 3: Real CartPole-v1 switched vs un-switched paired rollouts with a trained unified StrategyCriticEnsemble
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pevf_rl import compute_switched_return_targets
from policy_graph import PolicyGraphSpec
from policy_model import PolicyModel
from rollout_manager import RolloutManager
from rssm_world_model import SequenceTrajectoryBuffer, train_unified_state_critic_steps
from strategy_critic_model import StrategyCriticEnsemble


def verify_synthetic_regimes(gamma: float = 0.99, n_trials: int = 400) -> dict:
    """Exact bias/RMSE comparison under (1) shared state bias b(s) and (2) unfamiliar high-sigma theta_2."""
    rng = np.random.default_rng(42)
    # 3 policies with known true constant per-step expected rewards (horizon T=30, switches at t=10, t=20)
    true_mu = [1.0, 4.0, 2.0]  # policy 0, 1, 2
    t_len = 30
    sw1, sw2 = 10, 20

    def true_v(pid: int, rem_steps: int) -> float:
        return true_mu[pid] * (1.0 - gamma ** rem_steps) / (1.0 - gamma)

    # Ground-truth Q^{theta_0}(s_0)
    gt_v0 = true_v(0, t_len)
    pool_dummy = torch.zeros((3, 4), dtype=torch.float32)

    results = {}
    for regime, state_bias, after_err_std, sigma_after in [
        ("shared_state_bias", -15.0, 0.2, 0.05),
        ("unfamiliar_explorer", 0.0, 12.0, 2.5),
    ]:
        preds = {"naive": [], "trunc": [], "telescope": [], "blend": []}
        for _ in range(n_trials):
            pids = torch.tensor([0] * sw1 + [1] * (sw2 - sw1) + [2] * (t_len - sw2), dtype=torch.long)
            rews = torch.tensor(
                [rng.normal(true_mu[int(p)], 0.5) for p in pids.tolist()],
                dtype=torch.float32,
            )
            obs = torch.arange(t_len, dtype=torch.float32).unsqueeze(-1)  # obs[:, 0] = step t
            term = torch.zeros(t_len, dtype=torch.float32)
            # Naive full switched RTG at t=0
            acc = 0.0
            for k in range(t_len - 1, -1, -1):
                acc = float(rews[k]) + gamma * acc
            preds["naive"].append(acc)

            # Sample noisy policy-specific errors per switch
            eps_after = rng.normal(0.0, after_err_std, size=2)

            def oracle_v(obs_raw: torch.Tensor, p_ids: torch.Tensor):
                vals, sigs = [], []
                for idx_k in range(obs_raw.shape[0]):
                    t_step = int(obs_raw[idx_k, 0].item())
                    pid = int(p_ids[idx_k].item())
                    rem = t_len - t_step
                    # Shared state bias applies equally to all policies at state s_t!
                    v_hat = true_v(pid, rem) + state_bias
                    if pid > 0:
                        v_hat += float(eps_after[min(idx_k, 1)])
                    vals.append(v_hat)
                    sigs.append(sigma_after if pid > 0 else 0.05)
                return torch.tensor(vals, dtype=torch.float32), torch.tensor(sigs, dtype=torch.float32)

            for m in ("trunc", "telescope", "blend"):
                targ, _, _ = compute_switched_return_targets(
                    obs=obs,
                    reward=rews,
                    terminated=term,
                    step_policy_idx=pids,
                    pool_params=pool_dummy,
                    critic=None,
                    obs_mean=None,
                    obs_std=None,
                    device=torch.device("cpu"),
                    mode=m,
                    gamma=gamma,
                    oracle_v_fn=oracle_v,
                )
                preds[m].append(float(targ[0].item()))

        reg_out = {}
        for m, vals in preds.items():
            arr = np.asarray(vals, dtype=np.float64)
            bias = float(arr.mean() - gt_v0)
            rmse = float(np.sqrt(np.mean((arr - gt_v0) ** 2)))
            reg_out[m] = {"bias": round(bias, 3), "rmse": round(rmse, 3)}
        results[regime] = reg_out
    return results


def verify_real_cartpole(gamma: float = 0.99) -> dict:
    """Train unified StrategyCriticEnsemble on CartPole-v1 and measure switched target RMSE vs paired un-switched MC."""
    torch.manual_seed(13)
    np.random.seed(13)
    p_kwargs = {"input_dim": 4, "hidden_dims": (16, 16), "action_dim": 2, "activation": "tanh"}
    model = PolicyModel(**p_kwargs)
    spec = PolicyGraphSpec.from_policy_model(model)
    critic = StrategyCriticEnsemble(
        spec,
        num_critics=1,
        critic_arch="hier_gt",
        d_model=16,
        num_layers=2,
        num_heads=4,
        num_value_heads=4,
        prior_scale=0.3,
        use_node_probes=True,
        enable_state_critic=True,
        state_obs_dim=4,
        state_action_dim=2,
        state_action_type="discrete",
        state_hidden_dim=32,
    )
    buf = SequenceTrajectoryBuffer(obs_dim=4, action_dim=2, action_type="discrete", param_dim=spec.total_params, max_episodes=128)
    pool = torch.stack([PolicyModel(**p_kwargs).flatten_parameters().detach() for _ in range(24)], dim=0)

    with RolloutManager(num_rollout_workers=1, env_id="CartPole-v1") as rm:
        trajs, rets, _ = rm.rollout_flat(
            flat_params_cpu=pool,
            layer_dims=spec.layer_dims,
            activation=spec.activation,
            deterministic=True,
            episodes_per_policy=2,
            base_seed=100,
            collect_trajectories=True,
            shared_env_seeds=False,
            action_type="discrete",
        )
        buf.add_trajectories(trajs, pool)
        critic.set_return_stats_from_raw(torch.tensor(rets, dtype=torch.float32))
        critic.set_probe_obs(buf.sample_states(16, device=torch.device("cpu")))
        c_opts = [torch.optim.AdamW([p for p in c.parameters() if p.requires_grad], lr=2e-3) for c in critic.critics]
        sh_opts = [torch.optim.AdamW([p for p in c.state_q_head.parameters() if p.requires_grad], lr=2e-3) for c in critic.critics]
        train_unified_state_critic_steps(
            critic=critic,
            critic_optimizers=c_opts,
            state_head_optimizers=sh_opts,
            buffer=buf,
            obs_mean=None,
            obs_std=None,
            action_low=None,
            action_high=None,
            device=torch.device("cpu"),
            joint_updates=6,
            head_updates=48,
        )

        # Pick 8 diverse policies & run paired switched vs un-switched rollouts from identical seeds!
        order = np.argsort(rets)
        sub_pool = pool[[order[0], order[len(order) // 2], order[-1], order[-2]]]
        sw_trajs, _ = rm.rollout_switched(
            pool_params_cpu=sub_pool,
            layer_dims=spec.layer_dims,
            activation=spec.activation,
            num_episodes=16,
            switch_mode="explore",
            switch_interval=12,
            init_policy_indices=[0, 1, 2, 3],
            base_seed=900,
            deterministic=True,
            action_type="discrete",
            traj_gamma=gamma,
        )
        # Collect ground-truth un-switched RTG at t=0 for the exact same initial policy and seed!
        errs = {"naive": [], "trunc": [], "telescope": [], "blend": []}
        for ep_i, tr in enumerate(sw_trajs):
            if int(tr["switch_steps"].numel()) == 0:
                continue
            init_pid = int(tr["step_policy_idx"][0].item())
            ep_seed = 900 + ep_i * 13 + 5
            gt_trajs, _, _ = rm.rollout_flat(
                flat_params_cpu=sub_pool[init_pid : init_pid + 1],
                layer_dims=spec.layer_dims,
                activation=spec.activation,
                deterministic=True,
                episodes_per_policy=1,
                base_seed=ep_seed,
                collect_trajectories=True,
                shared_env_seeds=True,
                action_type="discrete",
            )
            gt_g0 = float(gt_trajs[0]["rtg"][0].item())
            errs["naive"].append(float(tr["rtg"][0].item()) - gt_g0)
            for m in ("trunc", "telescope", "blend"):
                targ, _, _ = compute_switched_return_targets(
                    obs=tr["obs"],
                    reward=tr["reward"],
                    terminated=tr["terminated"],
                    step_policy_idx=tr["step_policy_idx"],
                    pool_params=sub_pool,
                    critic=critic,
                    obs_mean=None,
                    obs_std=None,
                    device=torch.device("cpu"),
                    mode=m,
                    gamma=gamma,
                )
                errs[m].append(float(targ[0].item()) - gt_g0)

    out = {}
    for m, es in errs.items():
        arr = np.asarray(es, dtype=np.float64)
        out[m] = {
            "n": int(arr.size),
            "bias": round(float(arr.mean()), 3) if arr.size else float("nan"),
            "rmse": round(float(np.sqrt(np.mean(arr ** 2))), 3) if arr.size else float("nan"),
        }
    return out


def main() -> None:
    syn = verify_synthetic_regimes()
    real = verify_real_cartpole()
    summary = {"synthetic": syn, "cartpole_real": real}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
