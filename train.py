import argparse
import math
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from batch_utils import create_batch, shuffle_batch, create_minibatches
from policy import Policy
from policy_diversity import (
    DiverseElitePopulation,
    GuidedESSubspace,
    MAPElitesArchive,
    MultiNicheEmitterPool,
    PolicyDiversityArchive,
    compute_action_signatures,
    compute_action_signatures_hetero,
    generate_constant_energy_subset_mutations,
    hypersphere_repulsion_loss,
    select_diverse_policies_functional,
)
from policy_graph import PolicyGraphSpec
from policy_model import CNNPolicyModel, PolicyModel, compute_layerwise_param_scales
from policy_nas import (
    NASConfig,
    arch_dict_from_spec,
    format_arch_short,
    get_cached_param_scales,
    make_random_policy_params_for_spec,
    mutate_architecture,
    policy_kwargs_from_spec,
    sample_seed_nas_specs,
    spec_from_arch_dict,
)
from replay_buffer import PolicyReplayBuffer
from rollout_manager import RolloutManager, inspect_env
from strategy_critic_model import StrategyCriticEnsemble
from world_model import WorldModel
from rssm_world_model import (
    DreamerRSSM,
    SequenceTrajectoryBuffer,
    normalize_obs_tensor,
    optimize_policies_via_rssm,
    optimize_policies_via_rssm_hetero,
    optimize_policies_via_state_critic,
    optimize_policies_via_state_critic_hetero,
    score_policies_unified,
    train_unified_state_critic_steps,
)
from pevf_rl import (
    PeVFActorPopulation,
    distill_population_gpi,
    distill_switched_trajectories,
    ingest_switched_trajectories,
)


# Standard RL benchmark policy architectures & solve thresholds (universal algorithm hyperparameters everywhere)
ENV_PRESETS: dict[str, dict] = {
    "CartPole-v1": {"hidden_dims": [64, 64], "solve_return": 475.0},
    "Acrobot-v1": {"hidden_dims": [64, 64], "solve_return": -100.0},
    "Pendulum-v1": {"hidden_dims": [64, 64], "solve_return": -200.0},
    "MountainCarContinuous-v0": {"hidden_dims": [64, 64], "solve_return": 90.0},
    "LunarLander-v3": {"hidden_dims": [64, 64], "solve_return": 200.0},
    "LunarLanderContinuous-v3": {"hidden_dims": [64, 64], "solve_return": 200.0},
    "InvertedPendulum-v5": {"hidden_dims": [64, 64], "solve_return": 950.0},
    "InvertedDoublePendulum-v5": {"hidden_dims": [64, 64], "solve_return": 9000.0},
    "Reacher-v5": {"hidden_dims": [64, 64], "solve_return": -6.0},
    "Swimmer-v5": {"hidden_dims": [64, 64], "solve_return": 120.0},
    "Hopper-v5": {"hidden_dims": [64, 64], "solve_return": 2500.0},
    "Walker2d-v5": {"hidden_dims": [64, 64], "solve_return": 2500.0},
    "HalfCheetah-v5": {"hidden_dims": [128, 128], "solve_return": 3000.0},
    "BipedalWalker-v3": {"hidden_dims": [128, 128], "solve_return": 300.0},
    "BipedalWalkerHardcore-v3": {"hidden_dims": [128, 128], "solve_return": 300.0},
    "Humanoid-v5": {"hidden_dims": [128, 128], "solve_return": 5000.0},
    "CarRacing-v3": {
        "policy_type": "cnn",
        "conv_specs": [(16, 5, 2, 2), (32, 3, 2, 1), (32, 3, 2, 1)],
        "pool_grid": (2, 2),
        "hidden_dims": [64],
        "solve_return": 800.0,
    },
    "CarRacing-v3-Discrete": {
        "policy_type": "cnn",
        "conv_specs": [(16, 5, 2, 2), (32, 3, 2, 1), (32, 3, 2, 1)],
        "pool_grid": (2, 2),
        "hidden_dims": [64],
        "solve_return": 800.0,
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x_c = x.detach().float() - x.detach().float().mean()
    y_c = y.detach().float() - y.detach().float().mean()
    denom = torch.sqrt(torch.sum(x_c * x_c) * torch.sum(y_c * y_c))
    if float(denom.item()) < 1e-8:
        return 0.0
    return float((torch.sum(x_c * y_c) / denom).item())


def make_random_policy_params(
    count: int,
    template_kwargs: dict,
    gains: tuple[float, ...] = (0.8, 1.0, math.sqrt(2.0)),
    output_gains: tuple[float, ...] = (0.05, 0.1, 0.25),
    output_bias_stds: tuple[float, ...] = (0.0, 0.05, 0.25, 0.5),
    policy_cls=PolicyModel,
) -> torch.Tensor:
    rows = []
    for _ in range(count):
        h_gain = random.choice(gains)
        o_gain = random.choice(output_gains)
        b_out_std = random.choice(output_bias_stds)
        model = policy_cls(
            **template_kwargs,
            hidden_init_gain=h_gain,
            output_init_gain=o_gain,
        )
        with torch.no_grad():
            for idx, layer in enumerate(model.layers):
                b_std = b_out_std if idx == len(model.layers) - 1 else 0.02
                if b_std > 0.0:
                    layer.bias.normal_(mean=0.0, std=b_std)
                else:
                    layer.bias.zero_()
        rows.append(model.flatten_parameters().detach())
    return torch.stack(rows, dim=0)


def build_policies_from_flat(
    flat_params_cpu: torch.Tensor,
    template_kwargs: dict,
    env_info: dict,
    encoder_model=None,
    deterministic: bool = False,
    action_noise_std: float = 0.0,
    policy_cls=PolicyModel,
) -> list[Policy]:
    policies = []
    for idx in range(flat_params_cpu.shape[0]):
        model = policy_cls(**template_kwargs, orthogonal_init=False)
        model.load_flat_parameters(flat_params_cpu[idx])
        model.eval()
        policies.append(
            Policy(
                policy_model=model,
                encoder_model=encoder_model,
                deterministic=deterministic,
                action_type=env_info["action_type"],
                action_low=env_info["action_low"],
                action_high=env_info["action_high"],
                action_noise_std=action_noise_std,
                obs_type=env_info.get("obs_type", "vector"),
            )
        )
    return policies


def sample_orthogonal_perturbations(num_pairs: int, param_dim: int) -> torch.Tensor:
    """Sample mutually orthogonal Gaussian perturbations with exact chi_D row norms (Orthogonal ES)."""
    g = torch.randn(num_pairs, param_dim, dtype=torch.float32)
    if num_pairs <= 1 or num_pairs > param_dim:
        return g
    norms = g.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    gram = g @ g.transpose(0, 1)  # [P, P]
    eye = torch.eye(num_pairs, dtype=torch.float32)
    jitter = float(gram.diag().mean().item()) * 1e-6 + 1e-6
    try:
        chol = torch.linalg.cholesky(gram + jitter * eye)
        q = torch.linalg.solve_triangular(chol, g, upper=False)
    except RuntimeError:
        q, _ = torch.linalg.qr(g.transpose(0, 1), mode="reduced")
        q = q.transpose(0, 1)
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return q * norms


def _build_epistemic_spectrum(
    num_candidates: int,
    total_heads: int,
    lcb_beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign alternating Thompson-sampled single heads and optimistic-to-conservative beta spectrum [-2b, -b, 0, +b]."""
    ts_ids = torch.full((num_candidates,), -1, dtype=torch.long)
    betas = torch.full((num_candidates,), float(lcb_beta), dtype=torch.float32)
    if total_heads <= 1 or num_candidates <= 0:
        return ts_ids, betas
    b = max(float(lcb_beta), 0.25)
    beta_cycle = (-2.0 * b, -b, 0.0, b)
    for i in range(num_candidates):
        if i % 2 == 0:
            ts_ids[i] = (i // 2) % total_heads
            betas[i] = 0.0
        else:
            ts_ids[i] = -1
            betas[i] = beta_cycle[(i // 2) % len(beta_cycle)]
    return ts_ids, betas


def optimize_policies_via_critic(
    critic: StrategyCriticEnsemble,
    init_params: torch.Tensor,
    num_steps: int,
    lr: float,
    lcb_beta: float,
    weight_reg: float,
    trust_reg: float,
    grad_clip: float,
    device: torch.device,
    microbatch_size: int = 32,
    max_step_radii: torch.Tensor | None = None,
    diversity_weight: float = 0.0,
    diversity_temp: float = 0.25,
    archive_embeddings: torch.Tensor | None = None,
    ucb_mask: torch.Tensor | None = None,
    div_mask: torch.Tensor | None = None,
    per_policy_steps: torch.Tensor | None = None,
    per_policy_betas: torch.Tensor | None = None,
    thompson_head_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, float, float]:
    """Trust-region gradient ascent through the Graph Transformer with optional masked hypersphere repulsion, per-policy depths, and epistemic Thompson/beta spectrum."""
    if init_params.shape[0] == 0 or num_steps <= 0:
        return init_params.detach().cpu(), 0.0, 0.0, 0.0

    was_training = critic.training
    prev_req_grad = [p.requires_grad for p in critic.parameters()]
    critic.eval()
    for p in critic.parameters():
        p.requires_grad_(False)

    try:
        anchor = init_params.detach().to(device)
        params_var = anchor.clone().requires_grad_(True)
        radii_dev = None if max_step_radii is None else max_step_radii.detach().to(device=device, dtype=torch.float32)
        ucb_dev = None if ucb_mask is None else ucb_mask.detach().to(device=device, dtype=torch.bool)
        div_dev = None if div_mask is None else div_mask.detach().to(device=device, dtype=torch.bool)
        steps_dev = (
            None
            if per_policy_steps is None
            else per_policy_steps.detach().to(device=device, dtype=torch.long).reshape(-1)
        )
        betas_dev = (
            None
            if per_policy_betas is None
            else per_policy_betas.detach().to(device=device, dtype=torch.float32).reshape(-1)
        )
        ts_dev = (
            None
            if thompson_head_ids is None
            else thompson_head_ids.detach().to(device=device, dtype=torch.long).reshape(-1)
        )
        arch_dev = (
            None
            if (archive_embeddings is None or archive_embeddings.numel() == 0)
            else archive_embeddings.detach().to(device=device, dtype=torch.float32)
        )
        optimizer = torch.optim.Adam([params_var], lr=lr)

        last_ret_loss = 0.0
        last_reg_loss = 0.0
        last_unc = 0.0
        n = params_var.shape[0]
        step_bs = max(1, min(microbatch_size, n))
        max_steps = int(steps_dev.max().item()) if steps_dev is not None else int(num_steps)

        for step_idx in range(max_steps):
            optimizer.zero_grad()
            total_ret_val = 0.0
            total_reg_val = 0.0
            total_unc_val = 0.0

            for start in range(0, n, step_bs):
                end = min(start + step_bs, n)
                p_slice = params_var[start:end]
                a_slice = anchor[start:end]
                slice_div_mask = None if div_dev is None else div_dev[start:end]
                need_div = (diversity_weight > 0.0) and (
                    slice_div_mask is None or bool(slice_div_mask.any().item())
                )
                use_all_heads = (ts_dev is not None) and (critic.total_heads > 1)
                if use_all_heads:
                    if need_div:
                        all_preds, z_hat = critic.forward_all_and_embed(p_slice)
                    else:
                        all_preds = critic.forward_all(p_slice)
                        z_hat = None
                    pred_mean = all_preds.mean(dim=0)
                    pred_std = torch.sqrt(all_preds.var(dim=0, unbiased=False) + 1e-6)
                elif need_div:
                    pred_mean, pred_std, z_hat = critic.forward_mean_std_embed(p_slice)
                    all_preds = None
                else:
                    pred_mean, pred_std = critic.forward_mean_std(p_slice)
                    all_preds = None
                    z_hat = None

                base_score = pred_mean
                if use_all_heads and all_preds is not None:
                    ts_slice = ts_dev[start:end]
                    ts_valid = (ts_slice >= 0) & (ts_slice < all_preds.shape[0])
                    if bool(ts_valid.any().item()):
                        safe_ids = ts_slice.clamp(0, all_preds.shape[0] - 1)
                        picked = all_preds[safe_ids, torch.arange(end - start, device=device)]
                        base_score = torch.where(ts_valid, picked, pred_mean)

                if critic.total_heads > 1 and betas_dev is not None:
                    score = base_score + betas_dev[start:end] * pred_std
                elif lcb_beta > 0.0 and critic.total_heads > 1:
                    if ucb_dev is not None:
                        sign = torch.where(ucb_dev[start:end], 1.0, -1.0)
                        score = base_score + sign * lcb_beta * pred_std
                    else:
                        score = base_score - lcb_beta * pred_std
                else:
                    score = base_score

                return_loss = -score.sum()
                reg_loss = params_var.new_tensor(0.0)
                if need_div and z_hat is not None:
                    z_div = z_hat if slice_div_mask is None else z_hat[slice_div_mask]
                    if z_div.shape[0] > 0:
                        div_loss = hypersphere_repulsion_loss(
                            z_div, archive_z=arch_dev, temperature=diversity_temp
                        )
                        reg_loss = reg_loss + diversity_weight * float(z_div.shape[0]) * div_loss
                if weight_reg > 0.0:
                    reg_loss = reg_loss + weight_reg * torch.sum(p_slice * p_slice)
                if trust_reg > 0.0:
                    diff = p_slice - a_slice
                    reg_loss = reg_loss + trust_reg * torch.sum(diff * diff)
                loss = return_loss + reg_loss
                loss.backward()

                total_ret_val += float(return_loss.detach().item())
                total_reg_val += float(reg_loss.detach().item())
                total_unc_val += float(pred_std.detach().sum().item())

            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_([params_var], grad_clip)
            if steps_dev is not None:
                active = (steps_dev > step_idx).unsqueeze(-1)
                with torch.no_grad():
                    prev_snap = params_var.detach().clone()
                    if params_var.grad is not None:
                        params_var.grad.mul_(active.to(params_var.grad.dtype))
                optimizer.step()
                with torch.no_grad():
                    params_var.copy_(torch.where(active, params_var, prev_snap))
            else:
                optimizer.step()

            if radii_dev is not None:
                with torch.no_grad():
                    delta = params_var - anchor
                    norms = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    max_r = radii_dev.unsqueeze(-1)
                    scale = torch.clamp(max_r / norms, max=1.0)
                    params_var.copy_(anchor + delta * scale)

            last_ret_loss = total_ret_val / n
            last_reg_loss = total_reg_val / n
            last_unc = total_unc_val / n

        return params_var.detach().cpu(), last_ret_loss, last_reg_loss, last_unc
    finally:
        for p, req in zip(critic.parameters(), prev_req_grad):
            p.requires_grad_(req)
        if was_training:
            critic.train()


def evaluate_policy(
    rollout_manager: RolloutManager,
    flat_params: torch.Tensor,
    template_kwargs: dict,
    env_info: dict,
    episodes: int,
    encoder_model=None,
    deterministic: bool = False,
    base_seed: int = 100000,
    action_temperature: float = 1.0,
    action_noise_std: float = 0.0,
    cnn_kwargs: dict | None = None,
    obs_mean: np.ndarray | None = None,
    obs_std: np.ndarray | None = None,
) -> tuple[float, float, list[float]]:
    if encoder_model is None:
        layer_dims = (
            None
            if cnn_kwargs is not None
            else (
                template_kwargs["input_dim"],
                *template_kwargs["hidden_dims"],
                template_kwargs["action_dim"],
            )
        )
        batch_params = flat_params.unsqueeze(0).expand(episodes, -1)
        _, mean_rets, _ = rollout_manager.rollout_flat(
            flat_params_cpu=batch_params,
            layer_dims=layer_dims,
            activation=template_kwargs["activation"],
            deterministic=deterministic,
            episodes_per_policy=1,
            base_seed=base_seed,
            collect_trajectories=False,
            shared_env_seeds=False,
            action_type=env_info["action_type"],
            action_low=env_info["action_low"],
            action_high=env_info["action_high"],
            action_temperature=action_temperature,
            action_noise_std=action_noise_std,
            cnn_kwargs=cnn_kwargs,
            obs_mean=obs_mean,
            obs_std=obs_std,
            skip_connections=tuple(template_kwargs.get("skip_connections", ())),
        )
    else:
        policies = [
            build_policies_from_flat(
                flat_params.unsqueeze(0),
                template_kwargs,
                env_info=env_info,
                encoder_model=encoder_model,
                deterministic=deterministic,
                action_noise_std=action_noise_std,
            )[0]
            for _ in range(episodes)
        ]
        _, mean_rets, _ = rollout_manager.rollout(
            policies=policies,
            episodes_per_policy=1,
            base_seed=base_seed,
            collect_trajectories=False,
            shared_env_seeds=False,
        )
    arr = np.array(mean_rets, dtype=np.float32)
    return float(arr.mean()), float(arr.std()), mean_rets


def _subsample_obs_tensor(chunks: list[np.ndarray], num_ref: int = 16, skip_head: int = 0) -> torch.Tensor:
    picked = []
    for arr in chunks:
        if arr.shape[0] > skip_head:
            picked.append(arr[skip_head:])
        elif arr.shape[0] > 0:
            picked.append(arr)
    if not picked:
        return torch.zeros(0, dtype=torch.float32)
    all_obs = np.concatenate(picked, axis=0).astype(np.float32)
    n = all_obs.shape[0]
    idx = np.linspace(0, n - 1, num=min(num_ref, n), dtype=np.int64)
    return torch.from_numpy(all_obs[idx].copy())


def fit_frozen_obs_stats(
    rollout_manager: RolloutManager,
    policy_kwargs: dict,
    graph_spec: PolicyGraphSpec,
    env_info: dict,
    seed: int,
    num_probe_policies: int = 16,
    max_steps_per_ep: int = 200,
    num_ref_states: int = 16,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Estimate static (obs_mean, obs_std) and sample reference states S_ref from probe rollouts."""
    probe_params = make_random_policy_params(
        num_probe_policies,
        policy_kwargs,
        gains=(0.8, 1.0),
        output_gains=(0.05, 0.1),
        output_bias_stds=(0.0, 0.05),
        policy_cls=PolicyModel,
    )
    trajs, _, _ = rollout_manager.rollout_flat(
        flat_params_cpu=probe_params,
        layer_dims=graph_spec.layer_dims,
        activation=graph_spec.activation,
        deterministic=False,
        episodes_per_policy=1,
        base_seed=seed * 777 + 13,
        collect_trajectories=True,
        shared_env_seeds=False,
        action_type=env_info["action_type"],
        action_low=env_info["action_low"],
        action_high=env_info["action_high"],
        skip_connections=graph_spec.skip_connections,
    )
    chunks = [t["obs"][:max_steps_per_ep].numpy() for t in trajs if t["obs"].shape[0] > 0]
    all_obs = np.concatenate(chunks, axis=0).astype(np.float32)
    # Trim extreme 1% tails so a single runaway trajectory cannot poison frozen obs stats.
    lo = np.percentile(all_obs, 1.0, axis=0)
    hi = np.percentile(all_obs, 99.0, axis=0)
    clipped = np.clip(all_obs, lo, hi)
    mean = clipped.mean(axis=0).astype(np.float32)
    std = np.maximum(clipped.std(axis=0).astype(np.float32), 0.1)
    ref_obs = _subsample_obs_tensor(chunks, num_ref=num_ref_states)
    return mean, std, ref_obs


def collect_image_reference_states(
    rollout_manager: RolloutManager,
    policy_kwargs: dict,
    env_info: dict,
    seed: int,
    num_ref_states: int = 12,
) -> torch.Tensor:
    """Collect a small reference batch of image frames S_ref for functional action-space diversity."""
    probe = make_random_policy_params(
        2,
        policy_kwargs,
        gains=(1.0,),
        output_gains=(0.25,),
        output_bias_stds=(0.5,),
        policy_cls=CNNPolicyModel,
    )
    trajs, _, _ = rollout_manager.rollout_flat(
        flat_params_cpu=probe,
        deterministic=True,
        episodes_per_policy=1,
        base_seed=seed * 777 + 29,
        collect_trajectories=True,
        shared_env_seeds=False,
        action_type=env_info["action_type"],
        action_low=env_info["action_low"],
        action_high=env_info["action_high"],
        cnn_kwargs=policy_kwargs,
    )
    chunks = [t["obs"][:120].numpy() for t in trajs if t["obs"].shape[0] > 0]
    return _subsample_obs_tensor(chunks, num_ref=num_ref_states, skip_head=12)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Strategy Critic (Confidence-Gated Graph Transformer + Diversity-Aware ARS) training script"
    )
    parser.add_argument("--env-id", type=str, default="CartPole-v1")
    parser.add_argument("--iters", type=int, default=160, help="Post-warmup training iterations")
    parser.add_argument("--warmup-iters", type=int, default=None, help="Global random-policy warmup iterations (default 4, or 0 when resuming)")
    parser.add_argument("--num-pairs", type=int, default=20, help="Antithetic perturbation pairs per iteration")
    parser.add_argument("--episodes-per-policy", type=int, default=2, help="Rollout episodes averaged per policy")
    parser.add_argument("--num-rollout-workers", type=int, default=4, help="Parallel rollout worker processes")
    parser.add_argument("--no-shared-eval-seeds", action="store_true", help="Disable Common Random Numbers per iter")
    parser.add_argument("--no-obs-norm", action="store_true", help="Disable vector observation normalization")
    parser.add_argument("--frozen-obs-norm", action="store_true", help="Freeze vector obs_mean/obs_std after warmup probe instead of online updates")
    parser.add_argument("--online-obs-norm", action="store_true", help="Enable online vector obs_mean/obs_std updates (default: on)")
    parser.add_argument("--action-temperature", type=float, default=1.0, help="Softmax temperature for discrete rollouts")
    parser.add_argument("--action-noise-std", type=float, default=0.0, help="Gaussian noise std for continuous rollouts")
    parser.add_argument("--seed", type=int, default=42)

    # Policy network (auto-sized from ENV_PRESETS when --hidden-dims is omitted)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=None)
    parser.add_argument("--activation", type=str, default="tanh", choices=["tanh", "relu", "gelu", "silu"])
    parser.add_argument(
        "--skip-connections",
        type=str,
        default="",
        help="Residual identity skips between equal-width hidden layers: '' (none), 'auto' (consecutive equal-width hidden layers), or '1-2,2-3'",
    )
    parser.add_argument("--deterministic-rollouts", action="store_true", default=None)
    parser.add_argument("--stochastic-rollouts", action="store_true")

    # Optional WorldModel encoder (disabled by default to keep critic target stationary)
    parser.add_argument("--use-world-model-encoder", action="store_true")
    parser.add_argument("--freeze-encoder-after-warmup", action="store_true")
    parser.add_argument("--world-model-hidden-dim", type=int, default=64)
    parser.add_argument("--world-model-compressed-dim", type=int, default=8)
    parser.add_argument("--world-model-minibatch-size", type=int, default=64)
    parser.add_argument("--world-model-sgd-iters", type=int, default=5)
    parser.add_argument("--world-model-lr", type=float, default=1e-3)

    # Compute-balanced Graph Transformer critic + scale-invariant RankNet loss
    parser.add_argument(
        "--critic-arch",
        type=str,
        default="flat_gt",
        choices=["flat_gt", "seq_gt", "hier_gt", "bipartite_gt", "fast_gt"],
        help="Graph Transformer critic backbone architecture",
    )
    parser.add_argument("--num-critics", type=int, default=1, help="Number of Graph Transformer ensemble members")
    parser.add_argument("--critic-d-model", type=int, default=24)
    parser.add_argument("--critic-d-edge", type=int, default=8)
    parser.add_argument("--critic-num-layers", type=int, default=3)
    parser.add_argument("--critic-num-heads", type=int, default=4)
    parser.add_argument("--critic-value-heads", type=int, default=1, help="Multi-head epistemic disagreement heads per critic (set >1 to enable randomized-prior UCB/LCB)")
    parser.add_argument("--critic-prior-scale", type=float, default=0.25, help="Frozen randomized prior scale for OOD epistemic disagreement")
    parser.add_argument("--critic-bootstrap-prob", type=float, default=0.75, help="Per-head bootstrap mask probability")
    parser.add_argument("--critic-dropout", type=float, default=0.0)
    parser.add_argument("--critic-head-dropout", type=float, default=0.1)
    parser.add_argument("--rank-loss-weight", type=float, default=0.5, help="Pairwise RankNet loss weight")
    parser.add_argument("--no-signed-mp", action="store_true")
    parser.add_argument("--update-edges", action="store_true", help="Enable residual edge MLP updates (slower on CPU)")
    parser.add_argument("--return-transform", type=str, default="symlog", choices=["symlog", "raw", "log1p"])
    parser.add_argument("--critic-lr", "-lr", type=float, default=2e-3)
    parser.add_argument("--critic-weight-decay", type=float, default=1e-3)
    parser.add_argument("--critic-batch-size", type=int, default=24)
    parser.add_argument("--critic-updates-per-iter", type=int, default=4)
    parser.add_argument("--critic-update-every", type=int, default=2, help="Run critic SGD every K post-warmup iters")
    parser.add_argument("--critic-grad-clip", type=float, default=1.0)
    parser.add_argument("--buffer-size", type=int, default=8000)

    # Confidence-gated direct GT critic leaps + principled policy diversity + scale-free ARS
    parser.add_argument("--gt-leap-every", type=int, default=4, help="Propose multi-scale direct GT leaps every K iters")
    parser.add_argument("--gt-gate-r", type=float, default=0.15, help="Min rolling OOS r required to trigger GT leaps")
    parser.add_argument("--num-policy-update-iters", type=int, default=15)
    parser.add_argument("--policy-lr", type=float, default=0.004)
    parser.add_argument("--lcb-beta", type=float, default=0.5)
    parser.add_argument("--policy-trust-reg", type=float, default=0.002)
    parser.add_argument("--policy-grad-clip", type=float, default=1.0)
    parser.add_argument("--no-diverse-warmup", action="store_true", help="Disable functional action-space k-center warmup")
    parser.add_argument("--diversity-weight", type=float, default=0.35, help="Hypersphere embedding repulsion weight on exploration probes")
    parser.add_argument("--probe-pool-size", type=int, default=2, help="In-silico global random/stepping-stone probe batch size optimized via critic before rolling out top-2 diverse winners")
    parser.add_argument("--global-fresh-frac", type=float, default=0.0, help="Fraction of per-iter rollout budget dedicated to fresh diverse random policies across a multi-depth critic ascent ladder [0, 4, 10, 20]")
    parser.add_argument("--diverse-dual-pool", action="store_true", help="Enable dual-side diversity: orthogonalized multi-scale local ARS/QD pairs + per-policy epistemic Thompson sampling and acquisition-beta spectrum on global critic ascent")
    parser.add_argument("--qd-explorer", action="store_true", help="Enable secondary Quality-Diversity explorer anchor (default: on)")
    parser.add_argument("--no-qd-explorer", action="store_true", help="Disable secondary Quality-Diversity explorer anchor")
    parser.add_argument("--no-map-elites", action="store_true", help="Disable Voronoi MAP-Elites stepping-stone archive and PGA-ME emitters")
    parser.add_argument("--num-emitters", type=int, default=3, help="Number of bandit-allocated multi-niche pure-return explorer lineages")
    parser.add_argument("--qd-novelty-weight", type=float, default=None, help="Override adaptive novelty rank weight for QD explorer anchor (default: auto)")
    parser.add_argument("--ars-sigma", type=float, default=0.035, help="Universal base exploration std (auto-scaled per layer by fan-in)")
    parser.add_argument("--ars-lr", type=float, default=0.030, help="Universal base momentum-SGD step size (auto-scaled per layer by fan-in)")
    parser.add_argument("--no-layerwise-scale", action="store_true", help="Disable layer-wise fan-in scaling of ARS sigma/lr")
    parser.add_argument("--ars-momentum", type=float, default=0.5)
    parser.add_argument("--ars-weight-decay", type=float, default=1e-4)
    parser.add_argument("--ars-top-frac", type=float, default=0.5)
    parser.add_argument("--ars-shaping", type=str, default="rank", choices=["rank", "hybrid", "raw"])
    parser.add_argument("--guided-es", action="store_true", help="Sample ARS perturbations using Critic-Guided ES subspace (∇_θ J_critic)")
    parser.add_argument("--guided-es-frac", type=float, default=0.25, help="Max perturbation variance fraction placed in GT critic gradient subspace")
    parser.add_argument("--guided-es-k", type=int, default=8, help="Number of recent GT critic gradients spanning Guided ES subspace")
    parser.add_argument("--ars-line-search", action="store_true", help="4-way parallel CRN backtracking line search + elite check on ARS updates to prevent cliff crashes")
    parser.add_argument("--ars-line-search-eps", type=int, default=5, help="CRN verification episodes per candidate for --ars-line-search")

    # Unified parameter-and-state-conditioned Strategy Critic (Path A: pavf) + Dreamer-v3 RSSM World Model (Path B: rssm)
    parser.add_argument("--traj-critic-mode", type=str, default="none", choices=["none", "pavf", "rssm"], help="Unified trajectory mode: none, pavf (single state-conditioned Q_psi(s,a,theta) + node probes), or rssm (unified Q_psi + Dreamer-v3 RSSM live-bootstrapped imagination)")
    parser.add_argument("--gamma", type=float, default=0.99, help="Consistent discount factor used across unified state-conditioned critic, RTGs, GAE, RSSM, and switch bootstrapping")
    parser.add_argument("--use-node-probes", action="store_true", help="Attach differentiable trajectory probe activation moments to hidden graph nodes (auto-enabled for pavf/rssm)")
    parser.add_argument("--traj-max-episodes", type=int, default=400, help="Off-policy trajectory buffer capacity in contiguous episodes/segments")
    parser.add_argument("--traj-buffer-mode", type=str, default="stratified", choices=["fifo", "stratified"], help="Trajectory buffer retention: stratified (recent FIFO + 4-quartile off-policy archive) or fifo")
    parser.add_argument("--traj-hidden-dim", type=int, default=128, help="Hidden width of unified state-action head and RSSM")
    parser.add_argument("--traj-joint-updates", type=int, default=6, help="Joint GT+state-Q gradient updates per iteration")
    parser.add_argument("--traj-head-updates", type=int, default=96, help="High-UTD cached-readout state-Q head updates per iteration")
    parser.add_argument("--traj-wm-updates", type=int, default=64, help="Dreamer-v3 RSSM contiguous sequence updates per iteration")
    parser.add_argument("--traj-wm-horizon", type=int, default=6, help="Differentiable RSSM imagination horizon H")
    parser.add_argument("--traj-actor-lr", type=float, default=1e-3, help="Actor gradient ascent lr for unified PAVF/RSSM optimization")
    parser.add_argument("--traj-max-steps-per-ep", type=int, default=256, help="Max contiguous steps kept per episode (after full-episode RTG calculation)")
    parser.add_argument("--torch-threads", type=int, default=0, help="Main-process CPU PyTorch threads (0=auto: use up to 4 cores when num_rollout_workers>=2)")

    # R20: Diverse-population PeVFA-MPO / SAC / TD3 / PPO powered directly by unified Graph-Transformer Q_psi(s,a,theta) (model-free, no RSSM required)
    parser.add_argument("--rl-algo", type=str, default="none", choices=["none", "sac", "td3", "ppo", "mpo"], help="Primary/hybrid RL actor-critic algorithm driven by unified state+parameter critic")
    parser.add_argument("--rl-pop-size", type=int, default=4, help="Number of diverse persistent RL actors maintained in PeVFActorPopulation")
    parser.add_argument("--rl-actor-lr", type=float, default=5e-4, help="Adam learning rate for PeVFActorPopulation actors")
    parser.add_argument("--rl-updates-per-iter", type=int, default=16, help="Off-policy MPO/SAC/TD3 actor update steps per iteration")
    parser.add_argument("--rl-no-param-grad", action="store_true", help="Ablation R20c: stop gradient through GT(theta) during actor updates (1-term vs exact 2-term PBVF gradient)")
    parser.add_argument("--rl-pure", action="store_true", help="Pure PeVFA-RL mode (R20a): disable ARS local pairs and rely on diverse RL actors + MAP-Elites + fresh policies")
    parser.add_argument("--simple-pevf", action="store_true", help="Stripped-down clean off-policy PeVFA mode: removes legacy ES/ARS, QD/MAP-Elites, 12-probe ascent, hypersphere repulsion, and ascent ladders — keeping only single-head GT state critic + large stratified buffer + diverse PeVFA-RL actors + plain fresh/multi-switch probing")
    parser.add_argument("--subset-mutation-sigma", type=float, default=0.15, help="Single constant-energy VP-SDE mutation parameter sigma0 governing random subset mutations across all subset sizes p in [p_min, 1.0]")
    parser.add_argument("--use-subset-mutations", action="store_true", help="Enable single-parameter constant-energy VP-SDE subset mutations in standard dual80/non-simple runs (isolates mutation rule on baseline)")
    parser.add_argument("--no-subset-mutations", action="store_true", help="Disable sparse subset masking (fixes p=1.0 dense VP-SDE at identical sigma0) to isolate subset vs. dense mutations")
    parser.add_argument("--subset-sigma-min", type=float, default=None, help="Lower bound of stratified log-uniform energy continuum [sigma_min, sigma_max] (e.g. 0.02)")
    parser.add_argument("--subset-sigma-max", type=float, default=None, help="Upper bound of stratified log-uniform energy continuum [sigma_min, sigma_max] (e.g. 0.95)")
    parser.add_argument("--simple-random-frac", type=float, default=0.50, help="Fraction of pure random (sigma=1.0) policies in --simple-pevf fresh batch and multi_probe pool (lower e.g. 0.10 when using energy continuum)")
    parser.add_argument("--ppo-pbvf-weight", type=float, default=0.05, help="Auxiliary exact 2-term PBVF gradient weight inside PeVFA-PPO updates")
    parser.add_argument("--mpo-num-samples", type=int, default=16, help="Number of antithetic action samples per state in continuous PeVFA-MPO E-step")
    parser.add_argument("--mpo-temp", type=float, default=1.0, help="Scale-free advantage temperature eta in PeVFA-MPO E-step")
    parser.add_argument("--mpo-kl-mean", type=float, default=0.5, help="Action-space KL trust-region weight on discrete/mean policy in PeVFA-MPO M-step")
    parser.add_argument("--mpo-kl-std", type=float, default=2.0, help="Decoupled KL trust-region weight on continuous action std in PeVFA-MPO M-step")
    parser.add_argument("--mpo-pbvf-weight", type=float, default=0.10, help="Direct Graph-Transformer Dueling V_psi(s, theta) structural gradient weight inside PeVFA-MPO")
    parser.add_argument("--rl-trust-reg", type=float, default=0.005, help="Per-iteration quadratic trust-region anchor weight for PeVFA-MPO/SAC/TD3 actor updates")
    parser.add_argument("--rl-max-delta-rms", type=float, default=0.25, help="Max per-iteration scale-normalized RMS parameter step for PeVFA-RL actors (0 disables)")
    parser.add_argument("--crn-verify-episodes", type=int, default=8, help="Paired CRN verification episodes before promoting a candidate policy to incumbent")
    parser.add_argument("--crn-lcb-z", type=float, default=1.0, help="Paired-difference LCB z-threshold (mean_d - z*SE_d > 0) for variance-safe CRN promotion (0 disables LCB check)")
    parser.add_argument("--crn-verify-topk", type=int, default=0, help="Number of top candidates verified in CRN against incumbent (0=auto: 2 in --unified-pool, 1 otherwise)")
    parser.add_argument("--dueling-state-head", action="store_true", help="Opt-in Dueling Q=V+A decomposition inside StateActionQHead (default: False, clean single-stream head)")
    parser.add_argument("--unified-pool", action="store_true", help="R23 Unified 5-step Policy-Pool mode: Top-K Diverse Elites + single (parent, sigma0, T, head) generator + Off-Policy Population GPI + multi_probe + Paired-LCB CRN (zero ARS / RL actors / legacy clutter)")
    parser.add_argument("--unified-pool-size", type=int, default=40, help="Number of unified (parent, sigma0, T, head) candidates generated per iteration in --unified-pool mode")
    parser.add_argument("--elite-pop-size", type=int, default=24, help="Size of Top-K functionally diverse elite population in --unified-pool mode")
    parser.add_argument("--pop-gpi-stitch", action="store_true", help="Add pure off-policy Population GPI stitched candidate every iteration (auto-enabled by --unified-pool)")

    # R26: Constrained Function-Preserving Neural Architecture Search (Residual-MLP + fast_gt)
    parser.add_argument("--nas", action="store_true", help="Enable constrained function-preserving Residual-MLP NAS (auto-enables --unified-pool and --critic-arch fast_gt)")
    parser.add_argument("--nas-min-width", type=int, default=32, help="Min hidden layer width in NAS space")
    parser.add_argument("--nas-max-width", type=int, default=128, help="Max hidden layer width in NAS space")
    parser.add_argument("--nas-width-step", type=int, default=16, help="Width increment/decrement step for Net2WiderNet & narrowing")
    parser.add_argument("--nas-min-depth", type=int, default=1, help="Min hidden layer count in NAS space")
    parser.add_argument("--nas-max-depth", type=int, default=4, help="Max hidden layer count in NAS space")
    parser.add_argument("--nas-mut-frac", type=float, default=0.25, help="Fraction of unified-pool mutations applying structural NAS ops (widen/deepen/skip/narrow)")
    parser.add_argument("--nas-no-skips", action="store_true", help="Disable residual skip connections in NAS space")

    # R21: Mid-episode policy switching + telescoping return bootstrap + single-policy GPI distillation
    parser.add_argument("--switch-mode", type=str, default="none", choices=["none", "explore", "gpi", "multi_probe"], help="Mid-episode policy switching mode: none, explore, gpi, or multi_probe (high-frequency random-timestep off-policy probing across a large policy pool)")
    parser.add_argument("--switch-episodes", type=int, default=6, help="Number of switched rollouts collected per post-warmup iteration (kept separate from un-switched eval)")
    parser.add_argument("--switch-interval", type=int, default=48, help="Macro-step interval K between policy switches (used in gpi/explore)")
    parser.add_argument("--switch-min-len", type=int, default=None, help="Min random segment length between policy switches (default 8 in multi_probe)")
    parser.add_argument("--switch-max-len", type=int, default=None, help="Max random segment length between policy switches (default 32 in multi_probe)")
    parser.add_argument("--switch-max-count", type=int, default=40, help="Max policy switches allowed per episode in multi_probe/random switching")
    parser.add_argument("--switch-pool-size", type=int, default=48, help="Total policy pool size (carriers + off-policy probes) sampled during multi_probe switching")
    parser.add_argument("--switch-probe-prob", type=float, default=0.65, help="Probability of switching to a fresh off-policy probe vs. a known carrier in multi_probe mode")
    parser.add_argument("--switch-lambda", type=float, default=1.0, help="TD(lambda)-style damping across multi-switch boundaries (e.g. 0.85 for 20-40 switches/ep)")
    parser.add_argument("--switch-bootstrap", type=str, default="blend", choices=["none", "trunc", "telescope", "blend"], help="Switched trajectory return target method: none (suffix-only), trunc (Method A), telescope (Method B), or blend (Method C epistemic-gated)")
    parser.add_argument("--switch-distill", action="store_true", help="R21c: distill winning switched GPI trajectories into a single deployable candidate policy")

    # Evaluation & checkpointing
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--solve-return", type=float, default=None)
    parser.add_argument("--min-post-warmup-iters", type=int, default=40, help="Minimum post-warmup iters before stopping")
    parser.add_argument("--save-dir", type=str, default="")
    parser.add_argument("--resume-from", type=str, default="", help="Path to a saved checkpoint (.pt) for true full-state resume")
    parser.add_argument("--schedule-iters", type=int, default=None, help="Total post-warmup horizon for cosine lr/sigma decay (enables exact multi-stage resume)")
    parser.add_argument("--stop-when-solved", action="store_true")
    return parser.parse_args(argv)


def _rank_scores(vals: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(vals)
    ranks = torch.empty_like(vals, dtype=torch.float32)
    ranks[order] = torch.linspace(-0.5, 0.5, steps=vals.numel(), dtype=torch.float32)
    return ranks


def _ars_step(
    theta: torch.Tensor,
    v_mom: torch.Tensor,
    eps: torch.Tensor,
    rp: torch.Tensor,
    rn: torch.Tensor,
    cur_lr: float,
    momentum: float,
    weight_decay: float,
    top_frac: float,
    shaping: str = "rank",
    extra_scores_p: torch.Tensor | None = None,
    extra_scores_n: torch.Tensor | None = None,
    extra_weight: float = 0.0,
    param_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_p = eps.shape[0]
    b = max(2, int(round(n_p * top_frac)))
    has_extra = extra_scores_p is not None and extra_scores_n is not None and extra_weight > 0.0
    if shaping in ("rank", "hybrid"):
        r_all = torch.cat([rp, rn], dim=0)
        has_ret_var = float(r_all.std(unbiased=False).item()) > 1e-6
        if not has_ret_var and not has_extra:
            return theta, v_mom
        if has_ret_var:
            u_rank = _rank_scores(r_all)
            u_rank = u_rank / max(float(u_rank.std(unbiased=False).item()), 1e-6)
            if shaping == "hybrid":
                med = r_all.median()
                mad = (r_all - med).abs().median()
                iqr = torch.quantile(r_all, 0.75) - torch.quantile(r_all, 0.25)
                rob_scale = max(float(1.4826 * mad.item()), float(0.7413 * iqr.item()), 1e-4)
                u_rob = torch.tanh((r_all - med) / rob_scale)
                u_rob_std = float(u_rob.std(unbiased=False).item())
                if u_rob_std > 1e-6:
                    u_rob = u_rob / u_rob_std
                u_all = 0.5 * u_rank + 0.5 * u_rob
            else:
                u_all = u_rank
        else:
            u_all = torch.zeros_like(r_all)
        if has_extra:
            nov_all = torch.cat([extra_scores_p, extra_scores_n], dim=0)
            if float(nov_all.std(unbiased=False).item()) > 1e-6:
                u_nov = _rank_scores(nov_all)
                u_nov = u_nov / max(float(u_nov.std(unbiased=False).item()), 1e-6)
                u_all = ((1.0 - extra_weight) * u_all + extra_weight * u_nov) if has_ret_var else u_nov
            elif not has_ret_var:
                return theta, v_mom
        up, un = u_all[:n_p], u_all[n_p:]
        # When combining novelty + return, rank elite pairs by the combined objective so deceptive penalties don't filter out novel pairs.
        pair_max = torch.maximum(up, un) if has_extra else torch.maximum(rp, rn)
        _, idx = torch.topk(pair_max, k=min(b, n_p))
        u_std = float(torch.cat([up[idx], un[idx]], dim=0).std(unbiased=False).item())
        if u_std <= 1e-6:
            return theta, v_mom
        w = (up[idx] - un[idx]) / (u_std * idx.numel())
    else:
        pair_max = torch.maximum(rp, rn)
        _, idx = torch.topk(pair_max, k=min(b, n_p))
        r_std = float(torch.cat([rp[idx], rn[idx]], dim=0).std(unbiased=False).item())
        if r_std <= 1e-6:
            return theta, v_mom
        w = (rp[idx] - rn[idx]) / (r_std * idx.numel())
    g = (w.unsqueeze(-1) * eps[idx]).sum(dim=0)
    v_new = momentum * v_mom + g
    step_vec = v_new if param_scale is None else (v_new * param_scale)
    theta_new = theta * (1.0 - weight_decay) + cur_lr * step_vec
    return theta_new, v_new


def train(argv=None):
    args = parse_args(argv)
    if args.simple_pevf:
        # Stripped-down clean off-policy PeVFA preset: removes legacy ES/ARS, QD/MAP-Elites,
        # 12-probe critic ascent, hypersphere repulsion, and multi-depth ascent ladders.
        args.rl_pure = True
        args.no_map_elites = True
        args.no_qd_explorer = True
        args.diverse_dual_pool = False
        args.diversity_weight = 0.0
        args.guided_es = False
        args.ars_line_search = False
        if args.rl_algo == "none":
            args.rl_algo = "td3"
        if args.traj_max_episodes == 400:
            args.traj_max_episodes = 2400
    if args.nas:
        args.unified_pool = True
        args.critic_arch = "fast_gt"
    if args.unified_pool:
        # R23 Unified 5-Step Policy-Pool preset: pure off-policy population search powered by
        # single-stream state+parameter critic (+ optional H=6 Dreamer RSSM), zero ARS/RL/legacy clutter.
        args.rl_algo = "none"
        args.rl_pure = False
        args.no_map_elites = True
        args.no_qd_explorer = True
        args.diverse_dual_pool = False
        args.diversity_weight = 0.0
        args.guided_es = False
        args.ars_line_search = False
        args.pop_gpi_stitch = True
        if args.traj_critic_mode == "none":
            args.traj_critic_mode = "rssm"
        if args.traj_max_episodes == 400:
            args.traj_max_episodes = 2400
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_info = inspect_env(args.env_id)
    preset = ENV_PRESETS.get(args.env_id, {})

    hidden_dims = tuple(args.hidden_dims if args.hidden_dims is not None else preset.get("hidden_dims", [64, 64]))
    solve_return = float(args.solve_return if args.solve_return is not None else preset.get("solve_return", 1e9))
    ars_sigma = float(args.ars_sigma)
    ars_lr = float(args.ars_lr)
    use_qd_explorer = not bool(args.no_qd_explorer)
    if args.deterministic_rollouts:
        deterministic = True
    elif args.stochastic_rollouts:
        deterministic = False
    else:
        # Discrete policies optimize E_{a ~ softmax}[Q(s, a, theta)]; categorical rollouts match the critic exactly.
        deterministic = env_info["action_type"] != "discrete"

    obs_dim = env_info["obs_dim"]
    action_dim = env_info["action_dim"]
    is_cnn = (env_info.get("obs_type") == "image") or (preset.get("policy_type") == "cnn")
    nov_str = "auto" if args.qd_novelty_weight is None else f"{args.qd_novelty_weight:.2f}"

    world_model = None
    world_model_optimizer = None
    encoder_frozen = False

    if args.use_world_model_encoder and not is_cnn:
        wm_act_dim = 1 if env_info["action_type"] == "discrete" else action_dim
        world_model = WorldModel(
            obs_dim=obs_dim,
            hidden_dim=args.world_model_hidden_dim,
            compressed_dim=args.world_model_compressed_dim,
            action_dim=wm_act_dim,
        ).to(device)
        world_model_optimizer = torch.optim.Adam(world_model.parameters(), lr=args.world_model_lr)
        policy_input_dim = args.world_model_compressed_dim
    else:
        policy_input_dim = obs_dim

    if is_cnn:
        policy_cls = CNNPolicyModel
        conv_specs = tuple(preset.get("conv_specs", [(16, 5, 2, 2), (32, 3, 2, 1), (32, 3, 2, 1)]))
        pool_grid = tuple(preset.get("pool_grid", (2, 2)))
        policy_kwargs = {
            "in_channels": int(env_info["in_channels"] or obs_dim),
            "conv_specs": conv_specs,
            "pool_grid": pool_grid,
            "mlp_hidden_dims": hidden_dims,
            "action_dim": action_dim,
            "activation": args.activation,
        }
        cnn_kwargs = policy_kwargs
    else:
        policy_cls = PolicyModel
        skip_spec = str(args.skip_connections or "").strip().lower()
        parsed_skips: list[tuple[int, int]] = []
        if skip_spec in ("auto", "res", "auto_res"):
            full_dims = (policy_input_dim, *hidden_dims, action_dim)
            for l_idx in range(1, len(hidden_dims)):
                if full_dims[l_idx] == full_dims[l_idx + 1]:
                    parsed_skips.append((l_idx, l_idx + 1))
        elif skip_spec:
            for tok in skip_spec.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                parts = tok.replace(":", "-").split("-")
                if len(parts) != 2:
                    raise ValueError(f"Invalid --skip-connections token '{tok}'; expected 'src-dst'.")
                parsed_skips.append((int(parts[0]), int(parts[1])))
        policy_kwargs = {
            "input_dim": policy_input_dim,
            "hidden_dims": hidden_dims,
            "action_dim": action_dim,
            "activation": args.activation,
            "skip_connections": tuple(sorted(set(parsed_skips))),
        }
        cnn_kwargs = None

    template_policy = policy_cls(**policy_kwargs, hidden_init_gain=1.0, output_init_gain=0.1)
    graph_spec = PolicyGraphSpec.from_policy_model(template_policy)
    if device.type == "cpu":
        torch.set_num_threads(int(args.torch_threads) if int(args.torch_threads) > 0 else 1)

    print(
        f"Device: {device} (threads={torch.get_num_threads()}) | Env: {args.env_id} (obs={env_info['obs_type']}:{obs_dim}, "
        f"{env_info['action_type']}({action_dim})) | det={deterministic} | solve>={solve_return:.1f} "
        f"| sigma={ars_sigma} lr={ars_lr} lw_scale={not args.no_layerwise_scale} shaping={args.ars_shaping} "
        f"div_w={args.diversity_weight} qd={use_qd_explorer}({nov_str}) simple_pevf={args.simple_pevf} "
        f"unified_pool={args.unified_pool}({args.traj_critic_mode}) dueling={args.dueling_state_head} | Workers: {args.num_rollout_workers}",
        flush=True,
    )
    print(
        f"{policy_cls.__name__} layers={graph_spec.layer_dims} skips={graph_spec.skip_connections} "
        f"edges={graph_spec.edge_specs} act={graph_spec.activation} params={graph_spec.total_params} "
        f"nodes={graph_spec.num_nodes} dir_edges={graph_spec.num_dir_edges}",
        flush=True,
    )

    use_rl_algo = (args.rl_algo != "none") and (not is_cnn) and (world_model is None)
    use_switch = (args.switch_mode != "none") and (not is_cnn) and (world_model is None)
    use_traj_state = ((args.traj_critic_mode != "none") or use_rl_algo or use_switch) and (not is_cnn) and (world_model is None)
    use_node_probes = (bool(args.use_node_probes) or use_traj_state) and (not is_cnn) and (world_model is None)
    nas_enabled_init = bool(args.nas) and (not is_cnn) and (world_model is None)

    critic_kwargs = dict(
        critic_arch=args.critic_arch,
        arch_agnostic=nas_enabled_init,
        d_model=args.critic_d_model,
        d_edge=args.critic_d_edge,
        num_layers=args.critic_num_layers,
        num_heads=args.critic_num_heads,
        num_value_heads=args.critic_value_heads,
        prior_scale=args.critic_prior_scale,
        bootstrap_prob=args.critic_bootstrap_prob,
        dropout=args.critic_dropout,
        head_dropout=args.critic_head_dropout,
        update_edges=args.update_edges,
        use_signed_mp=not args.no_signed_mp,
        return_transform=args.return_transform,
        use_node_probes=use_node_probes,
        enable_state_critic=use_traj_state,
        state_obs_dim=obs_dim if use_traj_state else 0,
        state_action_dim=action_dim if use_traj_state else 0,
        state_action_type=env_info["action_type"],
        state_hidden_dim=args.traj_hidden_dim,
        dueling_state_head=args.dueling_state_head,
    )
    critic = StrategyCriticEnsemble(
        graph_spec=graph_spec,
        num_critics=args.num_critics,
        **critic_kwargs,
    ).to(device)
    critic_params_count = sum(p.numel() for p in critic.parameters() if p.requires_grad)
    print(
        f"GraphTransformerEnsemble arch={args.critic_arch} M={args.num_critics} K_val={args.critic_value_heads} "
        f"d_model={args.critic_d_model} d_edge={args.critic_d_edge} L={args.critic_num_layers} H={args.critic_num_heads} "
        f"update_edges={args.update_edges} transform={args.return_transform} "
        f"probes={use_node_probes} state_critic={args.traj_critic_mode} rl={args.rl_algo} "
        f"switch={args.switch_mode}({args.switch_bootstrap},lam={args.switch_lambda}) "
        f"traj_buf={args.traj_buffer_mode}({args.traj_max_episodes}) trainable_params={critic_params_count}",
        flush=True,
    )

    critic_optimizers = [
        torch.optim.AdamW(
            [p for p in member.parameters() if p.requires_grad],
            lr=args.critic_lr,
            weight_decay=args.critic_weight_decay,
        )
        for member in critic.critics
    ]
    state_head_optimizers = [
        torch.optim.AdamW(
            [p for p in member.state_q_head.parameters() if p.requires_grad],
            lr=args.critic_lr,
            weight_decay=args.critic_weight_decay,
        )
        for member in critic.critics
        if member.state_q_head is not None
    ]
    replay_buffer = PolicyReplayBuffer(capacity=args.buffer_size, param_dim=graph_spec.total_params)
    diversity_archive = PolicyDiversityArchive(max_size=128, min_action_dist=0.03)
    map_archive = MAPElitesArchive()
    guided_subspace = GuidedESSubspace(max_k=args.guided_es_k)
    emitter_pool = MultiNicheEmitterPool(num_emitters=args.num_emitters, stall_limit=12)
    elite_pop = DiverseElitePopulation(max_size=args.elite_pop_size)

    traj_buffer: SequenceTrajectoryBuffer | None = None
    rssm_wm: DreamerRSSM | None = None
    if use_traj_state:
        traj_buffer = SequenceTrajectoryBuffer(
            obs_dim=obs_dim,
            action_dim=action_dim,
            action_type=env_info["action_type"],
            param_dim=graph_spec.total_params,
            max_episodes=args.traj_max_episodes,
            buffer_mode=args.traj_buffer_mode,
        )
        if args.traj_critic_mode == "rssm":
            rssm_wm = DreamerRSSM(
                obs_dim=obs_dim,
                action_dim=action_dim,
                action_type=env_info["action_type"],
                deter_dim=max(64, args.traj_hidden_dim),
                hidden_dim=max(128, args.traj_hidden_dim),
            ).to(device)

    rl_pop: PeVFActorPopulation | None = None
    if use_rl_algo:
        rl_pop = PeVFActorPopulation(
            algo=args.rl_algo,
            pop_size=args.rl_pop_size,
            param_dim=graph_spec.total_params,
            action_dim=action_dim,
            action_type=env_info["action_type"],
            actor_lr=args.rl_actor_lr,
            ppo_pbvf_weight=args.ppo_pbvf_weight,
            mpo_num_samples=args.mpo_num_samples,
            mpo_temp=args.mpo_temp,
            mpo_kl_mean=args.mpo_kl_mean,
            mpo_kl_std=args.mpo_kl_std,
            mpo_pbvf_weight=args.mpo_pbvf_weight,
            actor_trust_reg=args.rl_trust_reg,
            max_iter_delta_rms=args.rl_max_delta_rms,
            use_param_grad=not args.rl_no_param_grad,
            device=device,
        )

    # Persistent policy vector theta (exploiter) + bandit-allocated multi-niche pure-return explorers.
    theta = template_policy.flatten_parameters().detach().clone()
    param_scale = (
        torch.ones_like(theta)
        if args.no_layerwise_scale
        else compute_layerwise_param_scales(template_policy)
    )
    v_mom = torch.zeros_like(theta)
    theta_exp = theta.clone()
    v_mom_exp = torch.zeros_like(theta)
    emitter_pool.init_slots([theta])
    qd_promotions = 0
    exp_best_ret = -float("inf")
    exp_stall_iters = 0
    exp_age_iters = 0
    exp_parent_idx = -1
    exp_improved_archive = False
    best_return = -float("inf")
    best_eval_return = -float("inf")
    best_eval_params: torch.Tensor | None = None
    best_eval_spec: PolicyGraphSpec = graph_spec
    incumbent_spec: PolicyGraphSpec = graph_spec
    nas_enabled = bool(args.nas) and (not is_cnn) and (world_model is None)
    nas_cfg = (
        NASConfig(
            input_dim=policy_input_dim,
            action_dim=action_dim,
            activation=args.activation,
            min_width=min(int(args.nas_min_width), int(min(hidden_dims))),
            max_width=max(int(args.nas_max_width), int(max(hidden_dims))),
            width_step=max(4, int(args.nas_width_step)),
            min_depth=min(int(args.nas_min_depth), len(hidden_dims)),
            max_depth=max(int(args.nas_max_depth), len(hidden_dims)),
            allow_skips=not bool(args.nas_no_skips),
        )
        if nas_enabled
        else None
    )
    nas_seed_specs = sample_seed_nas_specs(graph_spec, nas_cfg) if nas_cfg is not None else [graph_spec]
    nas_rng = np.random.default_rng(int(args.seed) + 9173)
    resumed_nas_rng_state = None
    ema_oos_r = 0.0
    gt_wins = 0
    traj_wins = 0
    rl_wins = 0
    distill_wins = 0
    last_switch_eval = float("nan")
    pending_distill_theta: torch.Tensor | None = None
    pending_distill_spec: PolicyGraphSpec = graph_spec
    solved = False
    resumed_obs_mean = None
    resumed_obs_std = None
    resumed_obs_stat_count = 0
    resumed_obs_stat_sum = None
    resumed_obs_stat_sq = None
    resumed_ref_obs = None
    resumed_rng_states = None
    resumed_archive = False
    orig_warmup_iters = int(args.warmup_iters) if args.warmup_iters is not None else (0 if args.resume_from else 4)
    start_iter = 0
    ckpt_schedule_iters = 0

    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location=device, weights_only=False)
        if ckpt.get("incumbent_arch_dict") is not None:
            incumbent_spec = spec_from_arch_dict(ckpt["incumbent_arch_dict"])
        if ckpt.get("best_eval_arch_dict") is not None:
            best_eval_spec = spec_from_arch_dict(ckpt["best_eval_arch_dict"])
        else:
            best_eval_spec = incumbent_spec
        if ckpt.get("pending_distill_arch_dict") is not None:
            pending_distill_spec = spec_from_arch_dict(ckpt["pending_distill_arch_dict"])
        else:
            pending_distill_spec = incumbent_spec
        if ckpt.get("nas_rng_state") is not None:
            resumed_nas_rng_state = ckpt["nas_rng_state"]
        if ckpt.get("theta") is not None:
            theta = ckpt["theta"].detach().cpu().float().clone()
        elif ckpt.get("best_policy_params") is not None:
            theta = ckpt["best_policy_params"].detach().cpu().float().clone()
        if ckpt.get("best_policy_params") is not None:
            best_eval_params = ckpt["best_policy_params"].detach().cpu().float().clone()
        else:
            best_eval_params = theta.clone()
        if ckpt.get("v_mom") is not None:
            v_mom = ckpt["v_mom"].detach().cpu().float().clone()
        if ckpt.get("theta_exp") is not None:
            theta_exp = ckpt["theta_exp"].detach().cpu().float().clone()
        else:
            theta_exp = theta.clone()
        if ckpt.get("v_mom_exp") is not None:
            v_mom_exp = ckpt["v_mom_exp"].detach().cpu().float().clone()
        qd_promotions = int(ckpt.get("qd_promotions", 0))
        if ckpt.get("exp_best_ret") is not None:
            exp_best_ret = float(ckpt["exp_best_ret"])
        exp_stall_iters = int(ckpt.get("exp_stall_iters", 0))
        exp_age_iters = int(ckpt.get("exp_age_iters", 0))
        exp_parent_idx = int(ckpt.get("exp_parent_idx", -1))
        exp_improved_archive = bool(ckpt.get("exp_improved_archive", False))
        if ckpt.get("best_return") is not None:
            best_return = float(ckpt["best_return"])
        if ckpt.get("best_eval_return") is not None:
            best_eval_return = float(ckpt["best_eval_return"])
        ema_oos_r = float(ckpt.get("ema_oos_r", 0.0))
        gt_wins = int(ckpt.get("gt_wins", 0))
        traj_wins = int(ckpt.get("traj_wins", 0))
        rl_wins = int(ckpt.get("rl_wins", 0))
        distill_wins = int(ckpt.get("distill_wins", 0))
        last_switch_eval = float(ckpt.get("last_switch_eval", float("nan")))
        if ckpt.get("pending_distill_theta") is not None:
            pending_distill_theta = ckpt["pending_distill_theta"].detach().cpu().float().clone()
        solved = bool(ckpt.get("solved", False))

        if ckpt.get("critic_state_dict") is not None:
            raw_csd = ckpt["critic_state_dict"]
            remapped_csd = {
                (k.replace(".readout_head.", ".readout_heads.0.") if ".readout_head." in k else k): v
                for k, v in raw_csd.items()
            }
            critic.load_state_dict(remapped_csd)
        opt_states = ckpt.get("critic_optimizer_states")
        if opt_states is not None and len(opt_states) == len(critic_optimizers):
            for opt, st in zip(critic_optimizers, opt_states):
                opt.load_state_dict(st)
        sh_opt_states = ckpt.get("state_head_optimizer_states")
        if sh_opt_states is not None and len(sh_opt_states) == len(state_head_optimizers):
            for opt, st in zip(state_head_optimizers, sh_opt_states):
                opt.load_state_dict(st)
        if world_model is not None and ckpt.get("world_model_state_dict") is not None:
            world_model.load_state_dict(ckpt["world_model_state_dict"])
            if world_model_optimizer is not None and ckpt.get("world_model_optimizer_state") is not None:
                world_model_optimizer.load_state_dict(ckpt["world_model_optimizer_state"])
            encoder_frozen = bool(ckpt.get("encoder_frozen", encoder_frozen))
        if ckpt.get("replay_buffer_state") is not None:
            replay_buffer.load_state_dict(ckpt["replay_buffer_state"])
        if ckpt.get("diversity_archive_state") is not None:
            diversity_archive.load_state_dict(ckpt["diversity_archive_state"])
            resumed_archive = True
        if ckpt.get("map_archive_state") is not None:
            map_archive.load_state_dict(ckpt["map_archive_state"])
        if ckpt.get("guided_subspace_state") is not None:
            guided_subspace.load_state_dict(ckpt["guided_subspace_state"])
        if traj_buffer is not None and ckpt.get("traj_buffer_state") is not None:
            traj_buffer.load_state_dict(ckpt["traj_buffer_state"])
        if rssm_wm is not None and ckpt.get("rssm_state") is not None:
            rssm_wm.load_extra_state_dict(ckpt["rssm_state"])
        if rl_pop is not None and ckpt.get("rl_pop_state") is not None:
            rl_pop.load_state_dict(ckpt["rl_pop_state"])
        if ckpt.get("elite_pop_state") is not None:
            elite_pop.load_state_dict(ckpt["elite_pop_state"])
        if ckpt.get("emitter_pool_state") is not None:
            emitter_pool.load_state_dict(ckpt["emitter_pool_state"])
        else:
            emitter_pool.init_slots([theta_exp])
            emitter_pool.slots[0]["v_mom"] = v_mom_exp.clone()
            emitter_pool.slots[0]["best_ret"] = float(exp_best_ret)
            emitter_pool.slots[0]["stall_iters"] = int(exp_stall_iters)
            emitter_pool.slots[0]["parent_idx"] = int(exp_parent_idx)
            emitter_pool.slots[0]["improved_archive"] = bool(exp_improved_archive)

        resumed_obs_mean = ckpt.get("obs_mean")
        resumed_obs_std = ckpt.get("obs_std")
        resumed_obs_stat_count = int(ckpt.get("obs_stat_count", 0))
        resumed_obs_stat_sum = ckpt.get("obs_stat_sum")
        resumed_obs_stat_sq = ckpt.get("obs_stat_sq")
        if ckpt.get("ref_obs") is not None:
            resumed_ref_obs = ckpt["ref_obs"].detach().cpu().float().clone()
        resumed_rng_states = ckpt.get("rng_states")

        if "next_iter_num" in ckpt:
            start_iter = int(ckpt["next_iter_num"])
            orig_warmup_iters = int(ckpt.get("orig_warmup_iters", 0))
        elif args.warmup_iters is not None:
            orig_warmup_iters = int(args.warmup_iters)
        ckpt_schedule_iters = int(ckpt.get("schedule_iters", 0))

        print(
            f"Resumed from {args.resume_from} | start_iter={start_iter} best_eval={best_eval_return:.2f} | "
            f"buf={len(replay_buffer)} arch={len(diversity_archive)} opt_restored={opt_states is not None} "
            f"rng_restored={resumed_rng_states is not None} has_obs_norm={resumed_obs_mean is not None}",
            flush=True,
        )

    warmup_iters = orig_warmup_iters
    end_iter = (start_iter + args.iters) if (args.resume_from and start_iter >= warmup_iters) else (warmup_iters + args.iters)
    total_post_horizon = max(1, end_iter - warmup_iters)
    if args.schedule_iters is not None:
        schedule_iters = int(args.schedule_iters)
    elif args.resume_from and ckpt_schedule_iters > 0:
        schedule_iters = max(ckpt_schedule_iters, total_post_horizon)
    else:
        schedule_iters = total_post_horizon

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    def _capture_rng_states() -> dict:
        states = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            states["cuda"] = torch.cuda.get_rng_state_all()
        return states

    def _restore_rng_states(states: dict) -> None:
        if "python" in states:
            random.setstate(states["python"])
        if "numpy" in states:
            np.random.set_state(states["numpy"])
        if "torch" in states:
            torch.set_rng_state(states["torch"].cpu())
        if torch.cuda.is_available() and "cuda" in states:
            torch.cuda.set_rng_state_all(states["cuda"])

    use_online_obs_norm = (not args.frozen_obs_norm) and (not args.no_obs_norm) and (not is_cnn) and (world_model is None)

    with RolloutManager(num_rollout_workers=args.num_rollout_workers, env_id=args.env_id) as rollout_manager:
        obs_mean = resumed_obs_mean
        obs_std = resumed_obs_std
        obs_stat_count = int(resumed_obs_stat_count)
        obs_stat_sum = None if resumed_obs_stat_sum is None else np.asarray(resumed_obs_stat_sum, dtype=np.float64).copy()
        obs_stat_sq = None if resumed_obs_stat_sq is None else np.asarray(resumed_obs_stat_sq, dtype=np.float64).copy()
        ref_obs = resumed_ref_obs if resumed_ref_obs is not None else torch.zeros(0, dtype=torch.float32)
        if resumed_ref_obs is None:
            if (not is_cnn) and (world_model is None):
                om, os_, ref_obs = fit_frozen_obs_stats(
                    rollout_manager, policy_kwargs, graph_spec, env_info, seed=args.seed
                )
                if obs_mean is None and (not args.no_obs_norm):
                    obs_mean, obs_std = om, os_
                    print(
                        f"{'Online' if use_online_obs_norm else 'Frozen'} obs norm fitted: "
                        f"mean_range=[{obs_mean.min():.2f}, {obs_mean.max():.2f}] "
                        f"std_range=[{obs_std.min():.2f}, {obs_std.max():.2f}] | ref_states={ref_obs.shape[0]}",
                        flush=True,
                    )
            elif is_cnn and (not args.no_diverse_warmup or use_qd_explorer):
                ref_obs = collect_image_reference_states(rollout_manager, policy_kwargs, env_info, seed=args.seed)
                print(f"Collected {ref_obs.shape[0]} reference image frames for functional action-space diversity.", flush=True)

        if use_online_obs_norm and obs_mean is not None and obs_std is not None and obs_stat_count <= 0:
            prior_n = 1000
            m64 = np.asarray(obs_mean, dtype=np.float64)
            s64 = np.asarray(obs_std, dtype=np.float64)
            obs_stat_count = prior_n
            obs_stat_sum = m64 * prior_n
            obs_stat_sq = (s64 * s64 + m64 * m64) * prior_n

        if use_node_probes and (not args.resume_from) and ref_obs.shape[0] > 0:
            probe_n = min(16, int(ref_obs.shape[0]))
            norm_ref = normalize_obs_tensor(ref_obs[:probe_n].to(device), obs_mean, obs_std)
            critic.set_probe_obs(norm_ref)
            if use_traj_state:
                critic.set_init_obs(norm_ref)

        # Seed archive immediately only when resuming from a legacy checkpoint without an archive snapshot.
        if (not nas_enabled) and args.resume_from and (not resumed_archive) and start_iter >= warmup_iters and ref_obs.shape[0] > 0 and world_model is None:
            theta_sig = compute_action_signatures(
                theta, ref_obs, policy_cls, policy_kwargs, env_info["action_type"], obs_mean, obs_std
            )[0]
            critic.eval()
            with torch.no_grad():
                _, _, theta_z = critic.forward_mean_std_embed(theta.unsqueeze(0).to(device))
            critic.train()
            diversity_archive.add(theta_sig, embedding=theta_z[0], ret=best_eval_return, force=True)

        # Restore exact RNG state right before entering the iteration loop for bit-for-bit resume fidelity.
        if resumed_rng_states is not None:
            _restore_rng_states(resumed_rng_states)
        if resumed_nas_rng_state is not None:
            nas_rng.bit_generator.state = resumed_nas_rng_state

        def _build_checkpoint(next_iter_num: int) -> dict:
            return {
                "env_id": args.env_id,
                "env_info": env_info,
                "policy_cls": policy_cls.__name__,
                "policy_kwargs": policy_kwargs_from_spec(incumbent_spec) if nas_enabled else policy_kwargs,
                "incumbent_arch_dict": arch_dict_from_spec(incumbent_spec) if nas_enabled else None,
                "best_eval_arch_dict": arch_dict_from_spec(best_eval_spec) if nas_enabled else None,
                "pending_distill_arch_dict": arch_dict_from_spec(pending_distill_spec) if (nas_enabled and pending_distill_theta is not None) else None,
                "nas_rng_state": nas_rng.bit_generator.state if nas_enabled else None,
                "critic_kwargs": critic_kwargs,
                "num_critics": args.num_critics,
                "obs_mean": obs_mean,
                "obs_std": obs_std,
                "obs_stat_count": int(obs_stat_count),
                "obs_stat_sum": None if obs_stat_sum is None else obs_stat_sum.copy(),
                "obs_stat_sq": None if obs_stat_sq is None else obs_stat_sq.copy(),
                "ref_obs": ref_obs.detach().cpu().clone(),
                "theta": theta.detach().cpu().clone(),
                "v_mom": v_mom.detach().cpu().clone(),
                "theta_exp": theta_exp.detach().cpu().clone(),
                "v_mom_exp": v_mom_exp.detach().cpu().clone(),
                "qd_promotions": qd_promotions,
                "exp_best_ret": float(exp_best_ret),
                "exp_stall_iters": int(exp_stall_iters),
                "exp_age_iters": int(exp_age_iters),
                "exp_parent_idx": int(exp_parent_idx),
                "exp_improved_archive": bool(exp_improved_archive),
                "best_policy_params": (best_eval_params if best_eval_params is not None else theta).detach().cpu().clone(),
                "best_eval_return": best_eval_return,
                "best_return": best_return,
                "ema_oos_r": ema_oos_r,
                "gt_wins": gt_wins,
                "traj_wins": traj_wins,
                "rl_wins": rl_wins,
                "distill_wins": distill_wins,
                "last_switch_eval": float(last_switch_eval),
                "pending_distill_theta": None if pending_distill_theta is None else pending_distill_theta.detach().cpu().clone(),
                "solved": solved,
                "critic_state_dict": critic.state_dict(),
                "critic_optimizer_states": [opt.state_dict() for opt in critic_optimizers],
                "state_head_optimizer_states": [opt.state_dict() for opt in state_head_optimizers],
                "world_model_state_dict": None if world_model is None else world_model.state_dict(),
                "world_model_optimizer_state": None if world_model_optimizer is None else world_model_optimizer.state_dict(),
                "encoder_frozen": encoder_frozen,
                "replay_buffer_state": replay_buffer.state_dict(),
                "diversity_archive_state": diversity_archive.state_dict(),
                "map_archive_state": map_archive.state_dict(),
                "guided_subspace_state": guided_subspace.state_dict(),
                "emitter_pool_state": emitter_pool.state_dict(),
                "elite_pop_state": elite_pop.state_dict(),
                "traj_buffer_state": None if traj_buffer is None else traj_buffer.state_dict(),
                "rssm_state": None if rssm_wm is None else rssm_wm.extra_state_dict(),
                "rl_pop_state": None if rl_pop is None else rl_pop.state_dict(),
                "next_iter_num": int(next_iter_num),
                "orig_warmup_iters": int(warmup_iters),
                "schedule_iters": int(schedule_iters),
                "rng_states": _capture_rng_states(),
                "args": vars(args),
            }

        # Warmup: seed the global Graph Transformer critic & pick best initial policy theta (gated against template).
        warmup_best_ret = -float("inf")
        template_ret = -float("inf")
        warmup_all_rets: list[float] = []
        warmup_rands = []
        n_warmup_batch = max(16, 2 * args.num_pairs)

        last_completed_iter = start_iter - 1
        for iter_num in tqdm(range(start_iter, end_iter), desc=args.env_id):
            is_warmup = iter_num < warmup_iters
            post_iter = iter_num - warmup_iters + 1
            if args.use_world_model_encoder and args.freeze_encoder_after_warmup and iter_num == warmup_iters:
                encoder_frozen = True

            # 1. Build candidate batch
            total_budget = 2 * args.num_pairs
            if (not is_warmup) and args.rl_pure and rl_pop is not None:
                n_global_fresh = max(4, int(round(total_budget * min(0.50, max(0.25, float(args.global_fresh_frac))))))
                n_pairs = 0
                n_exp_pairs = 0
                n_main_pairs = 0
            else:
                if (not is_warmup) and args.global_fresh_frac > 0.0:
                    n_global_fresh = max(4, int(round(total_budget * min(0.75, float(args.global_fresh_frac)))))
                    n_pairs = max(4, (total_budget - n_global_fresh) // 2)
                else:
                    n_global_fresh = 0
                    n_pairs = args.num_pairs
                if use_qd_explorer and (not is_warmup) and ref_obs.shape[0] > 0 and n_pairs >= 4:
                    n_exp_pairs = max(4, n_pairs // 4) if n_pairs >= 12 else max(2, n_pairs // 3)
                else:
                    n_exp_pairs = 0
                n_main_pairs = n_pairs - n_exp_pairs
            eps_main = None
            eps_exp = None
            exp_slice = (0, 0)
            gt_slice = (0, 0)
            fresh_slice = (0, 0)
            traj_slice = (0, 0)
            rl_det_slice = (0, 0)
            rl_stoch_slice = (0, 0)
            distill_slice = (0, 0)
            idx_anchor = -1
            candidate_specs: list[PolicyGraphSpec] | None = None

            if is_warmup:
                if nas_enabled:
                    cand_p_l: list[torch.Tensor] = []
                    cand_s_l: list[PolicyGraphSpec] = []
                    for wi in range(n_warmup_batch):
                        if iter_num == 0 and wi == 0:
                            cand_p_l.append(theta.clone())
                            cand_s_l.append(incumbent_spec)
                        else:
                            sp_w = nas_seed_specs[wi % len(nas_seed_specs)]
                            rp_w = make_random_policy_params_for_spec(
                                sp_w,
                                count=1,
                                gains=(0.8, 1.0, math.sqrt(2.0)),
                                output_gains=(0.05, 0.1, 0.25),
                                output_bias_stds=(0.0, 0.05, 0.25, 0.5),
                                rng=nas_rng,
                            )[0]
                            cand_p_l.append(rp_w)
                            cand_s_l.append(sp_w)
                    candidate_params = cand_p_l
                    candidate_specs = cand_s_l
                else:
                    use_div = (not args.no_diverse_warmup) and (ref_obs.shape[0] > 0) and (world_model is None)
                    pool_n = (n_warmup_batch * 4) if use_div else n_warmup_batch
                    pool = make_random_policy_params(
                        pool_n,
                        policy_kwargs,
                        gains=(0.8, 1.0, math.sqrt(2.0)),
                        output_gains=(0.05, 0.1, 0.25),
                        output_bias_stds=(0.0, 0.05, 0.25, 0.5),
                        policy_cls=policy_cls,
                    )
                    if iter_num == 0:
                        pool[0] = theta.clone()
                    if use_div:
                        candidate_params, _ = select_diverse_policies_functional(
                            pool_params=pool,
                            num_select=n_warmup_batch,
                            ref_obs=ref_obs,
                            policy_cls=policy_cls,
                            policy_kwargs=policy_kwargs,
                            action_type=env_info["action_type"],
                            obs_mean=obs_mean,
                            obs_std=obs_std,
                            seed_indices=[0] if iter_num == 0 else None,
                        )
                    else:
                        candidate_params = pool
            elif args.unified_pool and nas_enabled:
                # R26 Constrained Function-Preserving NAS Unified Policy-Pool:
                #   Heterogeneous elites across Residual-MLP topologies + continuum weight mutations +
                #   function-preserving structural mutations (Net2WiderNet, zero-init ResBlock, skip toggle, narrow) +
                #   bucket-batched Dreamer RSSM / PAVF ascent + cross-architecture Off-Policy Population GPI!
                n_pairs = 0
                n_exp_pairs = 0
                n_main_pairs = 0
                n_global_fresh = 0
                cursor = 0

                pop_p_list, pop_ad_list = elite_pop.get_members_hetero(
                    incumbent_theta=theta,
                    incumbent_arch_dict=arch_dict_from_spec(incumbent_spec),
                )
                pop_s_list = [incumbent_spec if ad is None else spec_from_arch_dict(ad) for ad in pop_ad_list]
                k_pop = len(pop_p_list)
                n_u = max(8, int(args.unified_pool_size))
                s_lo = 0.02 if args.subset_sigma_min is None else float(args.subset_sigma_min)
                s_hi = 0.95 if args.subset_sigma_max is None else float(args.subset_sigma_max)
                nas_mut_p = float(np.clip(args.nas_mut_frac, 0.0, 0.8))

                def _rand_nas_one() -> tuple[torch.Tensor, PolicyGraphSpec]:
                    sp_r = nas_seed_specs[int(nas_rng.integers(0, len(nas_seed_specs)))]
                    return (
                        make_random_policy_params_for_spec(
                            sp_r,
                            count=1,
                            gains=(0.8, 1.0, math.sqrt(2.0)),
                            output_gains=(0.05, 0.1, 0.25),
                            output_bias_stds=(0.0, 0.05, 0.25, 0.5),
                            rng=nas_rng,
                        )[0],
                        sp_r,
                    )

                def _mut_nas_one(lo: float, hi: float) -> tuple[torch.Tensor, PolicyGraphSpec]:
                    p_i = int(nas_rng.integers(0, k_pop))
                    src_p = pop_p_list[p_i]
                    src_s = pop_s_list[p_i]
                    if nas_cfg is not None and float(nas_rng.random()) < nas_mut_p:
                        new_s, new_p, _ = mutate_architecture(src_s, src_p, nas_cfg, rng=nas_rng)
                        return new_p, new_s
                    p_sc = None if args.no_layerwise_scale else get_cached_param_scales(src_s)
                    mut_p = generate_constant_energy_subset_mutations(
                        parents=src_p.unsqueeze(0),
                        num_mutations=1,
                        graph_spec=src_s,
                        sigma0=args.subset_mutation_sigma,
                        param_scale=p_sc,
                        p_min=1.0 if args.no_subset_mutations else None,
                        sigma_min=lo,
                        sigma_max=hi,
                    )[0]
                    return mut_p, src_s

                tier_depths = (0, 4, 12, 24)
                tier_counts = [n_u // 4 + (1 if ti < (n_u % 4) else 0) for ti in range(4)]
                u_inits_l: list[torch.Tensor] = []
                u_specs_l: list[PolicyGraphSpec] = []
                u_steps_l: list[int] = []
                u_radii_l: list[float] = []

                for t_depth, n_t in zip(tier_depths, tier_counts):
                    if n_t <= 0:
                        continue
                    if t_depth == 0:
                        n_r = max(1, int(round(n_t * 0.30)))
                        n_m = max(0, n_t - n_r)
                        for _ in range(n_r):
                            rp, rs = _rand_nas_one()
                            u_inits_l.append(rp)
                            u_specs_l.append(rs)
                            u_steps_l.append(0)
                            u_radii_l.append(0.0)
                        for _ in range(n_m):
                            mp, ms = _mut_nas_one(s_lo, s_hi)
                            u_inits_l.append(mp)
                            u_specs_l.append(ms)
                            u_steps_l.append(0)
                            u_radii_l.append(0.0)
                    else:
                        n_r = 1 if (t_depth >= 24 and n_t >= 4) else 0
                        n_exact = max(1, (n_t - n_r) // 2)
                        n_mut = max(0, n_t - n_r - n_exact)
                        r_inc = 0.06 if t_depth == 4 else (0.16 if t_depth == 12 else 0.28)
                        r_el = 0.12 if t_depth == 4 else (0.25 if t_depth == 12 else 0.38)
                        m_lo, m_hi = (
                            (s_lo, min(0.45, s_hi))
                            if t_depth == 4
                            else ((max(0.05, s_lo), min(0.70, s_hi)) if t_depth == 12 else (max(0.20, s_lo), s_hi))
                        )
                        for j in range(n_exact):
                            src_p = pop_p_list[j % k_pop].clone()
                            src_s = pop_s_list[j % k_pop]
                            u_inits_l.append(src_p)
                            u_specs_l.append(src_s)
                            u_steps_l.append(t_depth)
                            u_radii_l.append((r_inc if j == 0 else r_el) * max(float(src_p.norm().item()), 1.0))
                        for _ in range(n_mut):
                            mp, ms = _mut_nas_one(m_lo, m_hi)
                            u_inits_l.append(mp)
                            u_specs_l.append(ms)
                            u_steps_l.append(t_depth)
                            u_radii_l.append(r_el * max(float(mp.norm().item()), 1.0))
                        for _ in range(n_r):
                            rp, rs = _rand_nas_one()
                            u_inits_l.append(rp)
                            u_specs_l.append(rs)
                            u_steps_l.append(t_depth)
                            u_radii_l.append(0.45 * max(float(rp.norm().item()), 1.0))

                u_steps = torch.tensor(u_steps_l, dtype=torch.long)
                u_radii = torch.tensor(u_radii_l, dtype=torch.float32)
                u_ts_ids, u_betas = (
                    _build_epistemic_spectrum(len(u_inits_l), critic.total_heads, args.lcb_beta)
                    if critic.total_heads > 1
                    else (None, None)
                )

                if use_traj_state and traj_buffer is not None and len(traj_buffer) >= 4:
                    if rssm_wm is not None:
                        pool_pols_list = optimize_policies_via_rssm_hetero(
                            rssm=rssm_wm,
                            critic=critic,
                            init_specs=u_specs_l,
                            init_params_list=u_inits_l,
                            buffer=traj_buffer,
                            obs_mean=obs_mean,
                            obs_std=obs_std,
                            action_low=env_info["action_low"],
                            action_high=env_info["action_high"],
                            device=device,
                            use_layerwise_scale=not args.no_layerwise_scale,
                            num_steps=int(u_steps.max().item()),
                            lr=args.traj_actor_lr,
                            horizon=args.traj_wm_horizon,
                            gamma=args.gamma,
                            lcb_beta=args.lcb_beta,
                            max_step_radii=u_radii,
                            per_policy_steps=u_steps,
                            per_policy_betas=u_betas,
                            thompson_head_ids=u_ts_ids,
                            discrete_stochastic=not deterministic,
                        )
                    else:
                        pool_pols_list = optimize_policies_via_state_critic_hetero(
                            critic=critic,
                            init_specs=u_specs_l,
                            init_params_list=u_inits_l,
                            buffer=traj_buffer,
                            obs_mean=obs_mean,
                            obs_std=obs_std,
                            device=device,
                            use_layerwise_scale=not args.no_layerwise_scale,
                            num_steps=int(u_steps.max().item()),
                            lr=args.traj_actor_lr,
                            lcb_beta=args.lcb_beta,
                            max_step_radii=u_radii,
                            per_policy_steps=u_steps,
                            per_policy_betas=u_betas,
                            thompson_head_ids=u_ts_ids,
                        )
                else:
                    pool_pols_list = u_inits_l

                n_t0 = int(tier_counts[0])
                fresh_slice = (cursor, cursor + n_t0)
                traj_slice = (cursor + n_t0, cursor + len(pool_pols_list))
                cand_p_l = list(pool_pols_list)
                cand_s_l = list(u_specs_l)
                cursor += len(pool_pols_list)

                # Cross-architecture Off-Policy Population GPI Stitch into incumbent_spec
                d_start = cursor
                if args.pop_gpi_stitch and k_pop >= 2 and traj_buffer is not None and len(traj_buffer) >= 4:
                    inc_pscale = None if args.no_layerwise_scale else get_cached_param_scales(incumbent_spec)
                    gpi_pol = distill_population_gpi(
                        init_theta=theta,
                        pop_params=pop_p_list,
                        critic=critic,
                        buffer=traj_buffer,
                        obs_mean=obs_mean,
                        obs_std=obs_std,
                        action_type=env_info["action_type"],
                        device=device,
                        lcb_beta=args.lcb_beta,
                        param_scale=inc_pscale,
                        pop_specs=pop_s_list,
                        target_spec=incumbent_spec,
                    )
                    cand_p_l.append(gpi_pol)
                    cand_s_l.append(incumbent_spec)
                    cursor += 1
                if pending_distill_theta is not None:
                    cand_p_l.append(pending_distill_theta)
                    cand_s_l.append(pending_distill_spec)
                    cursor += 1
                    pending_distill_theta = None
                if cursor > d_start:
                    distill_slice = (d_start, cursor)

                idx_anchor = cursor
                cand_p_l.append(theta.clone())
                cand_s_l.append(incumbent_spec)
                cursor += 1
                candidate_params = cand_p_l
                candidate_specs = cand_s_l
            elif args.unified_pool:
                # R23 Unified 5-Step Policy-Pool:
                #   1. ONE single-parent generator (parent in P, sigma0 in [0, 1], T in {0, 4, 12, 24}, head)
                #   2. ONE multi-parent recombination operator (Off-Policy Population GPI Stitch over P)
                n_pairs = 0
                n_exp_pairs = 0
                n_main_pairs = 0
                n_global_fresh = 0
                parts = []
                cursor = 0

                pop_mat = elite_pop.get_params_tensor(incumbent_theta=theta)  # [K, P], incumbent at 0
                k_pop = int(pop_mat.shape[0])
                n_u = max(8, int(args.unified_pool_size))
                s_lo = 0.02 if args.subset_sigma_min is None else float(args.subset_sigma_min)
                s_hi = 0.95 if args.subset_sigma_max is None else float(args.subset_sigma_max)

                def _rand_pols(cnt: int) -> torch.Tensor:
                    return make_random_policy_params(
                        cnt,
                        policy_kwargs,
                        gains=(0.8, 1.0, math.sqrt(2.0)),
                        output_gains=(0.05, 0.1, 0.25),
                        output_bias_stds=(0.0, 0.05, 0.25, 0.5),
                        policy_cls=policy_cls,
                    )

                def _mut_pols(cnt: int, lo: float, hi: float) -> torch.Tensor:
                    return generate_constant_energy_subset_mutations(
                        parents=pop_mat,
                        num_mutations=cnt,
                        graph_spec=graph_spec,
                        sigma0=args.subset_mutation_sigma,
                        param_scale=param_scale,
                        p_min=1.0 if args.no_subset_mutations else None,
                        sigma_min=lo,
                        sigma_max=hi,
                    )

                tier_depths = (0, 4, 12, 24)
                tier_counts = [n_u // 4 + (1 if ti < (n_u % 4) else 0) for ti in range(4)]
                u_inits_l: list[torch.Tensor] = []
                u_steps_l: list[int] = []
                u_radii_l: list[float] = []

                for t_idx, (t_depth, n_t) in enumerate(zip(tier_depths, tier_counts)):
                    if n_t <= 0:
                        continue
                    if t_depth == 0:
                        # Unbiased T=0 exploration: pure random (sigma0=1) + full continuum subset mutations
                        n_r = max(1, int(round(n_t * 0.30)))
                        n_m = max(0, n_t - n_r)
                        if n_r > 0:
                            rp = _rand_pols(n_r)
                            for j in range(n_r):
                                u_inits_l.append(rp[j])
                                u_steps_l.append(0)
                                u_radii_l.append(0.0)
                        if n_m > 0:
                            mp = _mut_pols(n_m, s_lo, s_hi)
                            for j in range(n_m):
                                u_inits_l.append(mp[j])
                                u_steps_l.append(0)
                                u_radii_l.append(0.0)
                    else:
                        # Refined tiers T in {4, 12, 24}: exact elites (sigma0=0) + continuum seeds (+ 1 pure random in deep tier)
                        n_r = 1 if (t_depth >= 24 and n_t >= 4) else 0
                        n_exact = max(1, (n_t - n_r) // 2)
                        n_mut = max(0, n_t - n_r - n_exact)
                        r_inc = 0.06 if t_depth == 4 else (0.16 if t_depth == 12 else 0.28)
                        r_el = 0.12 if t_depth == 4 else (0.25 if t_depth == 12 else 0.38)
                        m_lo, m_hi = (
                            (s_lo, min(0.45, s_hi))
                            if t_depth == 4
                            else ((max(0.05, s_lo), min(0.70, s_hi)) if t_depth == 12 else (max(0.20, s_lo), s_hi))
                        )
                        for j in range(n_exact):
                            src = pop_mat[j % k_pop].clone()
                            u_inits_l.append(src)
                            u_steps_l.append(t_depth)
                            u_radii_l.append((r_inc if j == 0 else r_el) * max(float(src.norm().item()), 1.0))
                        if n_mut > 0:
                            mp = _mut_pols(n_mut, m_lo, m_hi)
                            for j in range(n_mut):
                                u_inits_l.append(mp[j])
                                u_steps_l.append(t_depth)
                                u_radii_l.append(r_el * max(float(mp[j].norm().item()), 1.0))
                        if n_r > 0:
                            rp = _rand_pols(n_r)
                            for j in range(n_r):
                                u_inits_l.append(rp[j])
                                u_steps_l.append(t_depth)
                                u_radii_l.append(0.45 * max(float(rp[j].norm().item()), 1.0))

                u_inits = torch.stack(u_inits_l, dim=0)
                u_steps = torch.tensor(u_steps_l, dtype=torch.long)
                u_radii = torch.tensor(u_radii_l, dtype=torch.float32)
                u_ts_ids, u_betas = (
                    _build_epistemic_spectrum(u_inits.shape[0], critic.total_heads, args.lcb_beta)
                    if critic.total_heads > 1
                    else (None, None)
                )

                if use_traj_state and traj_buffer is not None and len(traj_buffer) >= 4:
                    if rssm_wm is not None:
                        pool_pols = optimize_policies_via_rssm(
                            rssm=rssm_wm,
                            critic=critic,
                            init_params=u_inits,
                            buffer=traj_buffer,
                            obs_mean=obs_mean,
                            obs_std=obs_std,
                            action_low=env_info["action_low"],
                            action_high=env_info["action_high"],
                            device=device,
                            num_steps=int(u_steps.max().item()),
                            lr=args.traj_actor_lr,
                            horizon=args.traj_wm_horizon,
                            gamma=args.gamma,
                            lcb_beta=args.lcb_beta,
                            max_step_radii=u_radii,
                            param_scale=param_scale,
                            per_policy_steps=u_steps,
                            per_policy_betas=u_betas,
                            thompson_head_ids=u_ts_ids,
                            discrete_stochastic=not deterministic,
                        )
                    else:
                        pool_pols = optimize_policies_via_state_critic(
                            critic=critic,
                            init_params=u_inits,
                            buffer=traj_buffer,
                            obs_mean=obs_mean,
                            obs_std=obs_std,
                            device=device,
                            num_steps=int(u_steps.max().item()),
                            lr=args.traj_actor_lr,
                            lcb_beta=args.lcb_beta,
                            max_step_radii=u_radii,
                            param_scale=param_scale,
                            per_policy_steps=u_steps,
                            per_policy_betas=u_betas,
                            thompson_head_ids=u_ts_ids,
                        )
                else:
                    pool_pols = u_inits

                n_t0 = int(tier_counts[0])
                fresh_slice = (cursor, cursor + n_t0)
                traj_slice = (cursor + n_t0, cursor + pool_pols.shape[0])
                parts.append(pool_pols)
                cursor += int(pool_pols.shape[0])

                # Multi-parent recombination: Off-Policy Population GPI Stitch (+ optional winning switch distill)
                distill_cands: list[torch.Tensor] = []
                if args.pop_gpi_stitch and k_pop >= 2 and traj_buffer is not None and len(traj_buffer) >= 4:
                    gpi_pol = distill_population_gpi(
                        init_theta=theta,
                        pop_params=pop_mat,
                        critic=critic,
                        buffer=traj_buffer,
                        obs_mean=obs_mean,
                        obs_std=obs_std,
                        action_type=env_info["action_type"],
                        device=device,
                        lcb_beta=args.lcb_beta,
                        param_scale=param_scale,
                    )
                    distill_cands.append(gpi_pol)
                if pending_distill_theta is not None:
                    distill_cands.append(pending_distill_theta)
                if distill_cands:
                    d_mat = torch.stack(distill_cands, dim=0)
                    distill_slice = (cursor, cursor + d_mat.shape[0])
                    parts.append(d_mat)
                    cursor += int(d_mat.shape[0])

                idx_anchor = cursor
                parts.append(theta.unsqueeze(0))
                cursor += 1
                candidate_params = torch.cat(parts, dim=0)
            else:
                parts = []
                # Cosine decay (1.0 -> 0.45 on sigma, 1.0 -> 0.25 on lr): bold early exploration, rock-solid late stability.
                prog = min(1.0, float(post_iter - 1) / float(max(1, schedule_iters - 1)))
                cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
                cur_sigma = ars_sigma * (0.45 + 0.55 * cos_f)
                cur_lr = ars_lr * (0.25 + 0.75 * cos_f)

                # (a) Main exploiter antithetic pairs around theta (optionally annealed Critic-Guided ES or Orthogonal Multi-Scale)
                cursor = 0
                if n_main_pairs > 0:
                    if args.guided_es:
                        cur_ges_frac = args.guided_es_frac * (0.35 + 0.65 * cos_f)
                        eps_main, _ = guided_subspace.sample_perturbations(
                            num_pairs=n_main_pairs,
                            param_dim=graph_spec.total_params,
                            ema_oos_r=ema_oos_r,
                            gate_r=args.gt_gate_r,
                            max_subspace_frac=cur_ges_frac,
                        )
                    elif args.diverse_dual_pool:
                        eps_main = sample_orthogonal_perturbations(n_main_pairs, graph_spec.total_params)
                    else:
                        eps_main = torch.randn(n_main_pairs, graph_spec.total_params)
                    if args.diverse_dual_pool and n_main_pairs >= 8:
                        main_sigmas = torch.full((n_main_pairs, 1), cur_sigma, dtype=torch.float32)
                        n_wide = max(2, n_main_pairs // 4)
                        main_sigmas[-n_wide:] = cur_sigma * 2.0
                    else:
                        main_sigmas = cur_sigma
                    pos = theta.unsqueeze(0) + main_sigmas * (eps_main * param_scale.unsqueeze(0))
                    neg = theta.unsqueeze(0) - main_sigmas * (eps_main * param_scale.unsqueeze(0))
                    parts.append(pos)
                    parts.append(neg)
                    cursor = 2 * n_main_pairs

                # (a2) Bandit-allocated multi-niche Quality-Diversity explorer pairs around active emitter slot
                active_emitter_idx = 0
                if n_exp_pairs > 0:
                    active_emitter_idx = emitter_pool.select_slot()
                    cur_slot = emitter_pool.slots[active_emitter_idx]
                    theta_exp = cur_slot["theta"]
                    v_mom_exp = cur_slot["v_mom"]
                    if args.diverse_dual_pool:
                        eps_exp = sample_orthogonal_perturbations(n_exp_pairs, graph_spec.total_params)
                        exp_sigmas = (
                            cur_sigma
                            * torch.exp(torch.linspace(math.log(0.75), math.log(3.0), steps=n_exp_pairs))
                        ).unsqueeze(-1)
                    else:
                        eps_exp = torch.randn(n_exp_pairs, graph_spec.total_params)
                        exp_sigmas = cur_sigma * 1.25
                    exp_pos = theta_exp.unsqueeze(0) + exp_sigmas * (eps_exp * param_scale.unsqueeze(0))
                    exp_neg = theta_exp.unsqueeze(0) - exp_sigmas * (eps_exp * param_scale.unsqueeze(0))
                    exp_slice = (cursor, cursor + 2 * n_exp_pairs)
                    parts.append(exp_pos)
                    parts.append(exp_neg)
                    cursor += 2 * n_exp_pairs

                # (b) Confidence-gated direct Graph Transformer leaps + probe-only hypersphere-repelled probes
                do_gt = (not args.simple_pevf) and (
                    (post_iter == 1)
                    or ((post_iter % args.gt_leap_every == 0) and (ema_oos_r >= args.gt_gate_r))
                )
                if do_gt:
                    base_r = max(float(theta.norm().item()), 1.0)
                    radii_elite = torch.tensor([0.01, 0.03, 0.08, 0.15], dtype=torch.float32) * base_r
                    e_inits = theta.unsqueeze(0).expand(4, -1).clone()
                    n_probe_pool = max(2, int(args.probe_pool_size))
                    f_inits = make_random_policy_params(
                        n_probe_pool,
                        policy_kwargs,
                        gains=(0.8, 1.0, math.sqrt(2.0)),
                        output_gains=(0.05, 0.1, 0.25),
                        output_bias_stds=(0.0, 0.05, 0.25, 0.5),
                        policy_cls=policy_cls,
                    )
                    f_radii = 0.40 * f_inits.norm(dim=-1).clamp(min=1.0)
                    # PGA-ME: seed up to half the probe pool (min 1, max 4) from Voronoi stepping-stone niches,
                    # keeping the remainder as brand-new random-weight global probes.
                    if (not args.no_map_elites) and len(map_archive) >= 2:
                        n_ss = min(max(1, n_probe_pool // 2), 4, len(map_archive))
                        for ss_i in range(n_ss):
                            ss_pick = map_archive.sample_stepping_stone()
                            if ss_pick is not None:
                                f_inits[ss_i] = ss_pick[1]
                                f_radii[ss_i] = 0.25 * f_inits[ss_i].norm().clamp(min=1.0)

                    opt_inits = torch.cat([e_inits, f_inits], dim=0)
                    opt_radii = torch.cat([radii_elite, f_radii], dim=0)
                    # Elite leaps stay 100% return-focused (LCB, no repulsion); fresh probes use UCB + hypersphere repulsion.
                    probe_mask = torch.tensor([False] * 4 + [True] * n_probe_pool, dtype=torch.bool)
                    gt_ts_ids = None
                    gt_betas = None
                    if args.diverse_dual_pool and critic.total_heads > 1:
                        p_ts, p_betas = _build_epistemic_spectrum(n_probe_pool, critic.total_heads, args.lcb_beta)
                        gt_ts_ids = torch.cat([torch.full((4,), -1, dtype=torch.long), p_ts], dim=0)
                        gt_betas = torch.cat([torch.full((4,), -float(args.lcb_beta), dtype=torch.float32), p_betas], dim=0)
                    arch_z = diversity_archive.get_embeddings_tensor(device=device)
                    gt_pols, _, _, _ = optimize_policies_via_critic(
                        critic=critic,
                        init_params=opt_inits,
                        num_steps=args.num_policy_update_iters,
                        lr=args.policy_lr,
                        lcb_beta=args.lcb_beta,
                        weight_reg=0.0,
                        trust_reg=args.policy_trust_reg,
                        grad_clip=args.policy_grad_clip,
                        device=device,
                        microbatch_size=args.critic_batch_size,
                        max_step_radii=opt_radii,
                        diversity_weight=args.diversity_weight,
                        archive_embeddings=arch_z,
                        ucb_mask=probe_mask,
                        div_mask=probe_mask,
                        per_policy_betas=gt_betas,
                        thompson_head_ids=gt_ts_ids,
                    )
                    elite_pols = gt_pols[:4]
                    probe_pols = gt_pols[4:]
                    if n_probe_pool > 2:
                        critic.eval()
                        with torch.no_grad():
                            p_mean, p_std, p_z = critic.forward_mean_std_embed(probe_pols.to(device))
                            p_ucb = (p_mean + args.lcb_beta * p_std).cpu()
                            p_z_cpu = p_z.cpu()
                        critic.train()
                        best1 = int(torch.argmax(p_ucb).item())
                        p_norm = (p_ucb - p_ucb.mean()) / p_ucb.std(unbiased=False).clamp(min=1e-4)
                        cos_sim = (p_z_cpu @ p_z_cpu[best1]).clamp(-1.0, 1.0)
                        score2 = p_norm + 0.5 * (1.0 - cos_sim)
                        score2[best1] = -float("inf")
                        best2 = int(torch.argmax(score2).item())
                        probe_pols = probe_pols[[best1, best2]]
                    selected_gt = torch.cat([elite_pols, probe_pols], dim=0)
                    gt_slice = (cursor, cursor + 4)
                    fresh_slice = (cursor + 4, cursor + 6)
                    parts.append(selected_gt)
                    cursor += 6

                # (c) Per-iteration diverse fresh policy batch (plain random + carrier perturbations in --simple-pevf; multi-depth ascent ladder otherwise)
                if n_global_fresh > 0:
                    if args.simple_pevf:
                        r_frac = float(np.clip(args.simple_random_frac, 0.0, 1.0))
                        n_rand_s = int(round(n_global_fresh * r_frac))
                        if r_frac > 0.0:
                            n_rand_s = max(1, min(n_global_fresh, n_rand_s))
                        n_pert_s = max(0, n_global_fresh - n_rand_s)
                        s_parts = []
                        if n_rand_s > 0:
                            s_parts.append(
                                make_random_policy_params(
                                    n_rand_s,
                                    policy_kwargs,
                                    gains=(0.8, 1.0, math.sqrt(2.0)),
                                    output_gains=(0.05, 0.1, 0.25),
                                    output_bias_stds=(0.0, 0.05, 0.25, 0.5),
                                    policy_cls=policy_cls,
                                )
                            )
                        if n_pert_s > 0:
                            anchors_p = [theta]
                            if rl_pop is not None and rl_pop.initialized:
                                rl_m = rl_pop.get_params_cpu()
                                anchors_p.extend([rl_m[j] for j in range(rl_m.shape[0])])
                            mut_pols = generate_constant_energy_subset_mutations(
                                parents=torch.stack(anchors_p, dim=0),
                                num_mutations=n_pert_s,
                                graph_spec=graph_spec,
                                sigma0=args.subset_mutation_sigma,
                                param_scale=param_scale,
                                p_min=1.0 if args.no_subset_mutations else None,
                                sigma_min=args.subset_sigma_min,
                                sigma_max=args.subset_sigma_max,
                            )
                            s_parts.append(mut_pols)
                        gf_pols = torch.cat(s_parts, dim=0)
                    else:
                        use_div_gf = (ref_obs.shape[0] > 0) and (world_model is None)
                        gf_pool = make_random_policy_params(
                            n_global_fresh * 3 if use_div_gf else n_global_fresh,
                            policy_kwargs,
                            gains=(0.8, 1.0, math.sqrt(2.0)),
                            output_gains=(0.05, 0.1, 0.25),
                            output_bias_stds=(0.0, 0.05, 0.25, 0.5),
                            policy_cls=policy_cls,
                        )
                        if use_div_gf:
                            gf_inits, _ = select_diverse_policies_functional(
                                pool_params=gf_pool,
                                num_select=n_global_fresh,
                                ref_obs=ref_obs,
                                policy_cls=policy_cls,
                                policy_kwargs=policy_kwargs,
                                action_type=env_info["action_type"],
                                obs_mean=obs_mean,
                                obs_std=obs_std,
                            )
                        else:
                            gf_inits = gf_pool
                        # Multi-depth ascent ladder prevents critic mode collapse:
                        # 25% pure diverse random (0 steps), 25% light (4), 25% medium (10), 25% deep (20).
                        depth_tiers = (0, 4, 10, 20)
                        gf_steps = torch.tensor(
                            [depth_tiers[(i * 4) // n_global_fresh] for i in range(n_global_fresh)],
                            dtype=torch.long,
                        )
                        gf_radii = 0.45 * gf_inits.norm(dim=-1).clamp(min=1.0)
                        # Optional isolated constant-energy VP-SDE subset mutations on standard dual80 baseline
                        if args.use_subset_mutations and (not args.no_subset_mutations):
                            sub_parents = [theta]
                            if (not args.no_map_elites) and len(map_archive) >= 1:
                                for _ in range(min(3, len(map_archive))):
                                    sp_m = map_archive.sample_stepping_stone()
                                    if sp_m is not None:
                                        sub_parents.append(sp_m[1])
                            sub_idx = [i for i in range(n_global_fresh) if int(gf_steps[i].item()) in (0, 4)]
                            if sub_idx:
                                sub_muts = generate_constant_energy_subset_mutations(
                                    parents=torch.stack(sub_parents, dim=0),
                                    num_mutations=len(sub_idx),
                                    graph_spec=graph_spec,
                                    sigma0=args.subset_mutation_sigma,
                                    param_scale=param_scale,
                                    sigma_min=args.subset_sigma_min,
                                    sigma_max=args.subset_sigma_max,
                                )
                                for k_sm, gi in enumerate(sub_idx):
                                    gf_inits[gi] = sub_muts[k_sm]
                                    gf_steps[gi] = 0
                        # Seed up to half of the deepest tier from distinct Voronoi stepping stones (rest stay pure random).
                        if (not args.no_map_elites) and len(map_archive) >= 2:
                            deep_indices = [i for i in range(n_global_fresh) if int(gf_steps[i].item()) == 20]
                            for ss_idx in deep_indices[: max(1, len(deep_indices) // 2)]:
                                ss_pick = map_archive.sample_stepping_stone()
                                if ss_pick is not None:
                                    gf_inits[ss_idx] = ss_pick[1]
                                    gf_radii[ss_idx] = 0.30 * gf_inits[ss_idx].norm().clamp(min=1.0)
                        gf_mask = torch.ones(n_global_fresh, dtype=torch.bool)
                        gf_ts_ids = None
                        gf_betas = None
                        if args.diverse_dual_pool and critic.total_heads > 1:
                            gf_ts_ids, gf_betas = _build_epistemic_spectrum(n_global_fresh, critic.total_heads, args.lcb_beta)
                        arch_z = diversity_archive.get_embeddings_tensor(device=device)
                        gf_pols, _, _, _ = optimize_policies_via_critic(
                            critic=critic,
                            init_params=gf_inits,
                            num_steps=20,
                            lr=args.policy_lr,
                            lcb_beta=args.lcb_beta,
                            weight_reg=0.0,
                            trust_reg=args.policy_trust_reg,
                            grad_clip=args.policy_grad_clip,
                            device=device,
                            microbatch_size=args.critic_batch_size,
                            max_step_radii=gf_radii,
                            diversity_weight=args.diversity_weight,
                            archive_embeddings=arch_z,
                            ucb_mask=gf_mask,
                            div_mask=gf_mask,
                            per_policy_steps=gf_steps,
                            per_policy_betas=gf_betas,
                            thompson_head_ids=gf_ts_ids,
                        )
                    fresh_slice = (cursor, cursor + n_global_fresh)
                    parts.append(gf_pols)
                    cursor += n_global_fresh

                # (d) Trajectory-informed candidate generation (unified PAVF state-critic or Dreamer-v3 RSSM + live V_psi)
                if args.traj_critic_mode != "none" and use_traj_state and traj_buffer is not None and len(traj_buffer) >= 4:
                    base_r = max(float(theta.norm().item()), 1.0)
                    tj_inits_list = [theta.clone(), theta.clone(), theta.clone(), theta.clone()]
                    tj_radii_list = [0.03 * base_r, 0.08 * base_r, 0.18 * base_r, 0.35 * base_r]
                    for _ in range(2):
                        ss_init = None
                        if (not args.no_map_elites) and len(map_archive) >= 2:
                            ss_pick = map_archive.sample_stepping_stone()
                            if ss_pick is not None:
                                ss_init = ss_pick[1]
                        if ss_init is None:
                            ss_init = make_random_policy_params(1, policy_kwargs, policy_cls=policy_cls)[0]
                        tj_inits_list.append(ss_init.clone())
                        tj_radii_list.append(0.25 * max(float(ss_init.norm().item()), 1.0))
                    tj_inits = torch.stack(tj_inits_list, dim=0)
                    tj_radii = torch.tensor(tj_radii_list, dtype=torch.float32)

                    if rssm_wm is not None:
                        traj_pols = optimize_policies_via_rssm(
                            rssm=rssm_wm,
                            critic=critic,
                            init_params=tj_inits,
                            buffer=traj_buffer,
                            obs_mean=obs_mean,
                            obs_std=obs_std,
                            action_low=env_info["action_low"],
                            action_high=env_info["action_high"],
                            device=device,
                            num_steps=20,
                            lr=args.traj_actor_lr,
                            horizon=args.traj_wm_horizon,
                            gamma=args.gamma,
                            lcb_beta=args.lcb_beta,
                            max_step_radii=tj_radii,
                            param_scale=param_scale,
                            discrete_stochastic=not deterministic,
                        )
                    else:
                        traj_pols = optimize_policies_via_state_critic(
                            critic=critic,
                            init_params=tj_inits,
                            buffer=traj_buffer,
                            obs_mean=obs_mean,
                            obs_std=obs_std,
                            device=device,
                            num_steps=24,
                            lr=args.traj_actor_lr,
                            lcb_beta=args.lcb_beta,
                            max_step_radii=tj_radii,
                            param_scale=param_scale,
                        )
                    traj_slice = (cursor, cursor + traj_pols.shape[0])
                    parts.append(traj_pols)
                    cursor += traj_pols.shape[0]

                # (e) R20: Diverse persistent PeVFA-RL actors (deterministic evaluation copies for CRN leap gating)
                rl_stoch_reps = 0
                if rl_pop is not None:
                    if not rl_pop.initialized:
                        rl_pop.init_from_policies(theta.unsqueeze(0))
                    rl_mat = rl_pop.get_params_cpu()
                    rl_det_slice = (cursor, cursor + rl_mat.shape[0])
                    parts.append(rl_mat)
                    cursor += rl_mat.shape[0]

                # (f) R21c: Single-policy GPI distillation candidate (verified on un-switched CRN seeds)
                if pending_distill_theta is not None:
                    distill_slice = (cursor, cursor + 1)
                    parts.append(pending_distill_theta.unsqueeze(0))
                    cursor += 1
                    pending_distill_theta = None

                if (
                    do_gt
                    or n_global_fresh > 0
                    or (traj_slice[1] > traj_slice[0])
                    or (rl_det_slice[1] > rl_det_slice[0])
                    or (distill_slice[1] > distill_slice[0])
                ):
                    # Anchor current theta on identical CRN seeds for strict head-to-head leap acceptance.
                    idx_anchor = cursor
                    parts.append(theta.unsqueeze(0))
                    cursor += 1

                # Append stochastic RL actor exploration copies AFTER idx_anchor so they collect rich transitions without affecting leap gating
                if rl_pop is not None:
                    rl_stoch_reps = 2 if args.rl_algo == "ppo" else 1
                    rl_stoch_mat = rl_pop.get_params_cpu().repeat(rl_stoch_reps, 1)
                    rl_stoch_slice = (cursor, cursor + rl_stoch_mat.shape[0])
                    parts.append(rl_stoch_mat)
                    cursor += rl_stoch_mat.shape[0]

                candidate_params = torch.cat(parts, dim=0)

            # 2. Evaluate all distinct policies in parallel on shared CRN seeds.
            encoder_cpu = None
            if world_model is not None:
                wm_act_dim = 1 if env_info["action_type"] == "discrete" else action_dim
                encoder_cpu = WorldModel(
                    obs_dim=obs_dim,
                    hidden_dim=args.world_model_hidden_dim,
                    compressed_dim=args.world_model_compressed_dim,
                    action_dim=wm_act_dim,
                )
                encoder_cpu.load_state_dict(world_model.state_dict())
                encoder_cpu.eval()

            collect_trajs = world_model is not None and not encoder_frozen
            collect_traj_transitions = use_traj_state and (encoder_cpu is None)
            collect_bdesc = use_qd_explorer and (not is_cnn) and (world_model is None)
            per_pol_noise = None
            per_pol_det = None
            if rl_pop is not None and (rl_stoch_slice[1] > rl_stoch_slice[0]):
                n_cand_tot = int(candidate_params.shape[0])
                per_pol_noise = [float(args.action_noise_std)] * n_cand_tot
                per_pol_det = [bool(deterministic)] * n_cand_tot
                rl_stds = rl_pop.get_exploration_noise_stds()
                for k_off in range(rl_stoch_slice[1] - rl_stoch_slice[0]):
                    c_i = rl_stoch_slice[0] + k_off
                    a_i = k_off % rl_pop.pop_size
                    per_pol_det[c_i] = False
                    per_pol_noise[c_i] = float(rl_stds[a_i])
            cand_arch_dicts = (
                [arch_dict_from_spec(sp) for sp in candidate_specs]
                if candidate_specs is not None
                else None
            )
            num_cands = len(candidate_params) if candidate_specs is not None else int(candidate_params.shape[0])
            if encoder_cpu is None:
                trajectories, mean_returns, _ = rollout_manager.rollout_flat(
                    flat_params_cpu=candidate_params,
                    layer_dims=None if (cnn_kwargs is not None or candidate_specs is not None) else graph_spec.layer_dims,
                    activation=graph_spec.activation,
                    deterministic=deterministic,
                    episodes_per_policy=args.episodes_per_policy,
                    base_seed=args.seed * 10000 + iter_num * 1000,
                    collect_trajectories=collect_traj_transitions,
                    shared_env_seeds=not args.no_shared_eval_seeds,
                    action_type=env_info["action_type"],
                    action_low=env_info["action_low"],
                    action_high=env_info["action_high"],
                    action_temperature=args.action_temperature,
                    action_noise_std=args.action_noise_std,
                    cnn_kwargs=cnn_kwargs,
                    obs_mean=obs_mean,
                    obs_std=obs_std,
                    collect_behavior_desc=collect_bdesc,
                    collect_obs_stats=use_online_obs_norm,
                    traj_max_steps_per_ep=args.traj_max_steps_per_ep if collect_traj_transitions else None,
                    action_noise_stds=per_pol_noise,
                    deterministics=per_pol_det,
                    traj_gamma=args.gamma,
                    skip_connections=graph_spec.skip_connections,
                    per_policy_specs=cand_arch_dicts,
                )
            else:
                policies = build_policies_from_flat(
                    candidate_params,
                    policy_kwargs,
                    env_info=env_info,
                    encoder_model=encoder_cpu,
                    deterministic=deterministic,
                    action_noise_std=args.action_noise_std,
                    policy_cls=policy_cls,
                )
                trajectories, mean_returns, _ = rollout_manager.rollout(
                    policies=policies,
                    episodes_per_policy=args.episodes_per_policy,
                    base_seed=args.seed * 10000 + iter_num * 1000,
                    collect_trajectories=collect_trajs,
                    shared_env_seeds=not args.no_shared_eval_seeds,
                )
            bdescs = rollout_manager.last_behavior_descs if collect_bdesc else None
            iter_obs_stats = rollout_manager.last_obs_stats if use_online_obs_norm else None
            ep_lengths = (
                torch.as_tensor(rollout_manager.last_ep_lengths, dtype=torch.float32)
                if rollout_manager.last_ep_lengths is not None
                else None
            )
            returns_tensor = torch.tensor(mean_returns, dtype=torch.float32)

            # Compute per-policy discounted initial returns G_0 (consistent with args.gamma!) for state-critic OOS eval
            disc_returns_tensor = returns_tensor
            if use_traj_state and trajectories:
                d_sums = torch.zeros_like(returns_tensor)
                d_cnts = torch.zeros_like(returns_tensor)
                for tr in trajectories:
                    p_i = int(torch.as_tensor(tr.get("policy_idx", -1)).item())
                    if 0 <= p_i < d_sums.shape[0]:
                        g0 = float(torch.as_tensor(tr.get("init_rtg", tr["rtg"][0])).item())
                        d_sums[p_i] += g0
                        d_cnts[p_i] += 1.0
                valid_d = d_cnts > 0
                if valid_d.any():
                    disc_returns_tensor = returns_tensor.clone()
                    disc_returns_tensor[valid_d] = d_sums[valid_d] / d_cnts[valid_d]

            iter_best_idx = int(torch.argmax(returns_tensor).item())
            iter_best_ret = float(returns_tensor[iter_best_idx].item())
            if iter_best_ret > best_return:
                best_return = iter_best_ret

            # 3. Measure out-of-sample Graph Transformer critic correlation on local perturbations BEFORE fitting.
            oos_r = float("nan")
            if (not is_warmup) and (
                (candidate_specs is not None and traj_buffer is not None and len(traj_buffer) >= 4)
                or (candidate_specs is None and len(replay_buffer) >= args.critic_batch_size)
            ):
                eval_n = min(2 * n_pairs, num_cands) if n_pairs > 0 else min(24, num_cands)
                critic.eval()
                with torch.no_grad():
                    if candidate_specs is not None:
                        oos_mean, _ = critic.forward_mean_std_hetero(
                            candidate_specs[:eval_n],
                            [p.to(device) for p in candidate_params[:eval_n]],
                        )
                        oos_mean = oos_mean.cpu()
                    else:
                        m_list = []
                        for s in range(0, eval_n, args.critic_batch_size):
                            pm, _ = critic.forward_mean_std(
                                candidate_params[s : min(s + args.critic_batch_size, eval_n)].to(device)
                            )
                            m_list.append(pm.cpu())
                        oos_mean = torch.cat(m_list, dim=0)
                    oos_target = disc_returns_tensor[:eval_n] if use_traj_state else returns_tensor[:eval_n]
                    oos_r = pearson_corr(oos_mean, critic.transform_return(oos_target))
                critic.train()
                if math.isfinite(oos_r):
                    ema_oos_r = oos_r if post_iter == 1 else (0.75 * ema_oos_r + 0.25 * oos_r)

            # 4. Update replay buffer & MAP-Elites stepping-stone archive.
            tj_r = float("nan")
            if (
                use_traj_state
                and traj_buffer is not None
                and (not is_warmup)
                and len(traj_buffer) >= 4
                and (post_iter <= 5 or post_iter % 5 == 0)
            ):
                tj_eval_n = min(24, 2 * n_pairs, num_cands) if n_pairs > 0 else min(24, num_cands)
                tj_scores = score_policies_unified(
                    critic=critic,
                    flat_params_batch=candidate_params[:tj_eval_n],
                    buffer=traj_buffer,
                    obs_mean=obs_mean,
                    obs_std=obs_std,
                    action_low=env_info["action_low"],
                    action_high=env_info["action_high"],
                    device=device,
                    rssm=rssm_wm,
                    horizon=args.traj_wm_horizon,
                    gamma=args.gamma,
                    discrete_stochastic=not deterministic,
                    policy_specs=None if candidate_specs is None else candidate_specs[:tj_eval_n],
                )
                tj_r = pearson_corr(tj_scores, critic.transform_return(disc_returns_tensor[:tj_eval_n]))

            if collect_traj_transitions and traj_buffer is not None and trajectories:
                traj_buffer.add_trajectories(
                    trajectories,
                    candidate_params,
                    seed_group=iter_num,
                    arch_dicts=cand_arch_dicts,
                )
                if len(traj_buffer) >= 4:
                    init_raw = traj_buffer.sample_init_obs(16, device=device)
                    if init_raw.shape[0] > 0:
                        critic.set_init_obs(normalize_obs_tensor(init_raw, obs_mean, obs_std))
                if (
                    use_node_probes
                    and len(traj_buffer) >= 4
                    and (iter_num == warmup_iters - 1 or ((not is_warmup) and post_iter % 10 == 0))
                ):
                    probe_raw = traj_buffer.sample_states(16, device=device, init_frac=0.25)
                    critic.set_probe_obs(normalize_obs_tensor(probe_raw, obs_mean, obs_std))

            if args.unified_pool or args.pop_gpi_stitch:
                ep_n = rl_stoch_slice[0] if rl_stoch_slice[1] > rl_stoch_slice[0] else num_cands
                if candidate_specs is not None:
                    ep_sigs = (
                        compute_action_signatures_hetero(
                            candidate_specs[:ep_n],
                            candidate_params[:ep_n],
                            ref_obs,
                            env_info["action_type"],
                            obs_mean,
                            obs_std,
                        )
                        if (ref_obs.shape[0] > 0 and world_model is None)
                        else None
                    )
                    elite_pop.add_batch(
                        candidate_params[:ep_n],
                        returns_tensor[:ep_n],
                        signatures=ep_sigs,
                        arch_dicts=cand_arch_dicts[:ep_n],
                    )
                else:
                    ep_sigs = (
                        compute_action_signatures(
                            candidate_params[:ep_n],
                            ref_obs,
                            policy_cls,
                            policy_kwargs,
                            env_info["action_type"],
                            obs_mean,
                            obs_std,
                        )
                        if (ref_obs.shape[0] > 0 and world_model is None)
                        else None
                    )
                    elite_pop.add_batch(candidate_params[:ep_n], returns_tensor[:ep_n], signatures=ep_sigs)

            # R21: Mid-episode policy switching (kept strictly separate from un-switched global J(theta)!)
            if use_switch and (not is_warmup) and encoder_cpu is None and traj_buffer is not None and args.switch_episodes > 0:
                sw_spec = incumbent_spec if nas_enabled else graph_spec
                sw_pscale = (
                    (None if args.no_layerwise_scale else get_cached_param_scales(sw_spec))
                    if nas_enabled
                    else param_scale
                )
                max_carriers = min(16, max(10, int(args.elite_pop_size) // 2))
                sw_pool_list: list[torch.Tensor] = [theta.clone()]
                sw_pool_specs: list[PolicyGraphSpec] | None = [sw_spec] if nas_enabled else None
                if len(elite_pop) > 0:
                    if nas_enabled:
                        assert sw_pool_specs is not None
                        inc_ad = arch_dict_from_spec(sw_spec)
                        ep_pl, ep_adl = elite_pop.get_members_hetero(incumbent_theta=theta, incumbent_arch_dict=inc_ad)
                        for k_e in range(1, len(ep_pl)):
                            if len(sw_pool_list) >= max_carriers:
                                break
                            sp_e = sw_spec if ep_adl[k_e] is None else spec_from_arch_dict(ep_adl[k_e])
                            sw_pool_list.append(ep_pl[k_e].clone())
                            sw_pool_specs.append(sp_e)
                    else:
                        ep_mat = elite_pop.get_params_tensor(incumbent_theta=theta)
                        for k_e in range(1, min(ep_mat.shape[0], max_carriers)):
                            sw_pool_list.append(ep_mat[k_e].clone())
                if (not nas_enabled) and rl_pop is not None:
                    rl_cur = rl_pop.get_params_cpu()
                    for k_r in range(rl_cur.shape[0]):
                        sw_pool_list.append(rl_cur[k_r].clone())
                if (not nas_enabled) and (not args.no_map_elites) and len(map_archive) >= 1:
                    for _ in range(min(4, len(map_archive))):
                        sp = map_archive.sample_stepping_stone()
                        if sp is not None:
                            sw_pool_list.append(sp[1].clone())
                top_k_cand = torch.topk(returns_tensor, k=min(6 if nas_enabled else 3, returns_tensor.shape[0])).indices.tolist()
                for ci in top_k_cand:
                    if len(sw_pool_list) >= max_carriers:
                        break
                    sw_pool_list.append(candidate_params[int(ci)].clone())
                    if sw_pool_specs is not None:
                        sw_pool_specs.append(candidate_specs[int(ci)] if candidate_specs is not None else sw_spec)
                sw_pool_list = sw_pool_list[:max_carriers]
                if sw_pool_specs is not None:
                    sw_pool_specs = sw_pool_specs[:max_carriers]
                carrier_count = len(sw_pool_list)

                # In 'multi_probe' mode, expand pool to args.switch_pool_size with extra fresh random +
                # multi-scale perturbed off-policy policies tested cheaply via random-timestep partial episodes!
                if args.switch_mode == "multi_probe" and args.switch_pool_size > carrier_count:
                    n_extra = int(args.switch_pool_size) - carrier_count
                    sw_r_frac = min(1.0 / 3.0, float(np.clip(args.simple_random_frac, 0.0, 1.0)))
                    n_extra_rand = int(round(n_extra * sw_r_frac))
                    if sw_r_frac > 0.0:
                        n_extra_rand = max(1, min(n_extra, n_extra_rand))
                    n_extra_mut = max(0, n_extra - n_extra_rand)
                    if n_extra_rand > 0:
                        if nas_enabled:
                            assert sw_pool_specs is not None
                            for _ in range(n_extra_rand):
                                sp_r = nas_seed_specs[int(nas_rng.integers(0, len(nas_seed_specs)))]
                                rp_r = make_random_policy_params_for_spec(
                                    sp_r,
                                    count=1,
                                    gains=(0.8, 1.0, math.sqrt(2.0)),
                                    output_gains=(0.05, 0.1, 0.25),
                                    output_bias_stds=(0.0, 0.05, 0.25, 0.5),
                                    rng=nas_rng,
                                )[0]
                                sw_pool_list.append(rp_r)
                                sw_pool_specs.append(sp_r)
                        else:
                            extra_r = make_random_policy_params(
                                n_extra_rand,
                                policy_kwargs,
                                gains=(0.8, 1.0, math.sqrt(2.0)),
                                output_gains=(0.05, 0.1, 0.25),
                                output_bias_stds=(0.0, 0.05, 0.25, 0.5),
                                policy_cls=policy_cls,
                            )
                            for ei in range(extra_r.shape[0]):
                                sw_pool_list.append(extra_r[ei])
                    if n_extra_mut > 0:
                        if nas_enabled:
                            assert sw_pool_specs is not None
                            for mi_e in range(n_extra_mut):
                                ci_p = mi_e % carrier_count
                                c_p = sw_pool_list[ci_p]
                                c_s = sw_pool_specs[ci_p]
                                c_sc = None if args.no_layerwise_scale else get_cached_param_scales(c_s)
                                m_p = generate_constant_energy_subset_mutations(
                                    parents=c_p.unsqueeze(0),
                                    num_mutations=1,
                                    graph_spec=c_s,
                                    sigma0=args.subset_mutation_sigma,
                                    param_scale=c_sc,
                                    p_min=1.0 if args.no_subset_mutations else None,
                                    sigma_min=args.subset_sigma_min,
                                    sigma_max=args.subset_sigma_max,
                                )[0]
                                sw_pool_list.append(m_p)
                                sw_pool_specs.append(c_s)
                        else:
                            carrier_mat = torch.stack(sw_pool_list[:carrier_count], dim=0)
                            mut_sw = generate_constant_energy_subset_mutations(
                                parents=carrier_mat,
                                num_mutations=n_extra_mut,
                                graph_spec=sw_spec,
                                sigma0=args.subset_mutation_sigma,
                                param_scale=sw_pscale,
                                p_min=1.0 if args.no_subset_mutations else None,
                                sigma_min=args.subset_sigma_min,
                                sigma_max=args.subset_sigma_max,
                            )
                            for mi_e in range(mut_sw.shape[0]):
                                sw_pool_list.append(mut_sw[mi_e])

                sw_pool = sw_pool_list if nas_enabled else torch.stack(sw_pool_list, dim=0)
                sw_trajs, sw_rets = rollout_manager.rollout_switched(
                    pool_params_cpu=sw_pool,
                    layer_dims=sw_spec.layer_dims,
                    activation=sw_spec.activation,
                    num_episodes=args.switch_episodes,
                    switch_mode=args.switch_mode,
                    switch_interval=args.switch_interval,
                    switch_min_len=args.switch_min_len,
                    switch_max_len=args.switch_max_len,
                    switch_max_count=args.switch_max_count,
                    carrier_count=carrier_count,
                    probe_prob=args.switch_probe_prob,
                    critic=critic if args.switch_mode in ("gpi", "multi_probe") else None,
                    critic_device=device,
                    lcb_beta=args.lcb_beta,
                    base_seed=args.seed * 30000 + iter_num * 1000,
                    deterministic=deterministic,
                    action_type=env_info["action_type"],
                    action_low=env_info["action_low"],
                    action_high=env_info["action_high"],
                    action_temperature=args.action_temperature,
                    action_noise_std=args.action_noise_std,
                    obs_mean=obs_mean,
                    obs_std=obs_std,
                    traj_gamma=args.gamma,
                    skip_connections=sw_spec.skip_connections,
                    pool_spec=None if nas_enabled else None,
                    pool_specs=sw_pool_specs if nas_enabled else None,
                )
                if sw_rets:
                    last_switch_eval = float(np.mean(sw_rets))
                if sw_trajs:
                    ingest_switched_trajectories(
                        buffer=traj_buffer,
                        switched_trajs=sw_trajs,
                        pool_params=sw_pool,
                        critic=critic,
                        obs_mean=obs_mean,
                        obs_std=obs_std,
                        device=device,
                        bootstrap_mode=args.switch_bootstrap,
                        gamma=args.gamma,
                        switch_lambda=args.switch_lambda,
                        pool_spec=None,
                        pool_specs=sw_pool_specs if nas_enabled else None,
                    )
                    if args.switch_distill:
                        ref_bar = float(returns_tensor[idx_anchor].item()) if idx_anchor >= 0 else float(returns_tensor.mean().item())
                        win_pairs = sorted(
                            ((float(r), t) for t, r in zip(sw_trajs, sw_rets) if float(r) > ref_bar),
                            key=lambda x: x[0],
                            reverse=True,
                        )
                        win_sw = [t for _, t in win_pairs[:3]]
                        if win_sw:
                            pending_distill_theta = distill_switched_trajectories(
                                init_theta=theta,
                                winning_trajs=win_sw,
                                critic=critic,
                                obs_mean=obs_mean,
                                obs_std=obs_std,
                                action_low=env_info["action_low"],
                                action_high=env_info["action_high"],
                                action_type=env_info["action_type"],
                                action_dim=action_dim,
                                device=device,
                                param_scale=sw_pscale,
                                target_spec=sw_spec if nas_enabled else None,
                            )
                            pending_distill_spec = sw_spec

            if candidate_specs is None:
                replay_buffer.add_batch(candidate_params, returns_tensor)
            if (not args.no_map_elites) and ep_lengths is not None and candidate_specs is None:
                map_archive.add_batch(
                    flat_params=candidate_params,
                    returns=returns_tensor,
                    ep_lengths=ep_lengths,
                    state_descs=bdescs,
                )

            # 5. Unified Critic Training:
            #    - When state-conditioned critic is active (use_traj_state): ONE single head (StateActionQHead) with ONE consistent gamma & normalizer!
            #    - Legacy / CNN episode-only mode (not use_traj_state): uses readout_heads on episode returns.
            do_critic_train = is_warmup or (post_iter <= 6) or (post_iter % args.critic_update_every == 0)
            critic_loss_avg = float("nan")
            if use_traj_state:
                if traj_buffer is not None and len(traj_buffer) >= 4:
                    rtg_stats = traj_buffer.sample_rtgs(2048)
                    if rtg_stats.numel() >= 4:
                        critic.set_return_stats_from_raw(rtg_stats)
                    n_joint = (args.traj_joint_updates * 2) if is_warmup else args.traj_joint_updates
                    sc_metrics = train_unified_state_critic_steps(
                        critic=critic,
                        critic_optimizers=critic_optimizers,
                        state_head_optimizers=state_head_optimizers,
                        buffer=traj_buffer,
                        obs_mean=obs_mean,
                        obs_std=obs_std,
                        action_low=env_info["action_low"],
                        action_high=env_info["action_high"],
                        device=device,
                        joint_updates=n_joint,
                        head_updates=args.traj_head_updates,
                        gamma=args.gamma,
                        lcb_beta=args.lcb_beta,
                        grad_clip=args.critic_grad_clip,
                        rank_loss_weight=args.rank_loss_weight,
                    )
                    critic_loss_avg = float(sc_metrics["state_q_loss"])
                    if rssm_wm is not None:
                        rssm_wm.train_steps(
                            buffer=traj_buffer,
                            obs_mean=obs_mean,
                            obs_std=obs_std,
                            action_low=env_info["action_low"],
                            action_high=env_info["action_high"],
                            device=device,
                            num_updates=args.traj_wm_updates,
                        )
            elif do_critic_train and len(replay_buffer) >= min(args.critic_batch_size, 8):
                critic.set_return_stats_from_raw(replay_buffer.returns[: len(replay_buffer)])
                critic.train()
                n_updates = (args.critic_updates_per_iter * 3) if is_warmup else args.critic_updates_per_iter
                c_losses = []
                for member, member_opt in zip(critic.critics, critic_optimizers):
                    for _ in range(n_updates):
                        p_mb, r_mb = replay_buffer.sample_frontier_batch(
                            batch_size=args.critic_batch_size,
                            device=device,
                            recent_frac=0.70,
                            elite_frac=0.20,
                        )
                        loss, metrics = member.compute_loss(
                            p_mb,
                            r_mb,
                            rank_loss_weight=args.rank_loss_weight,
                        )

                        member_opt.zero_grad()
                        loss.backward()
                        if args.critic_grad_clip > 0.0:
                            torch.nn.utils.clip_grad_norm_(member.parameters(), args.critic_grad_clip)
                        member_opt.step()
                        c_losses.append(metrics["total_loss"])
                critic_loss_avg = sum(c_losses) / max(1, len(c_losses))

            # R20: Update diverse persistent PeVFA-SAC / TD3 / PPO actors using unified Graph-Transformer Q_psi(s, a, theta)
            if rl_pop is not None and (not is_warmup) and traj_buffer is not None and len(traj_buffer) >= 4:
                if args.rl_algo == "ppo":
                    actor_trajs: list[list[dict]] = [[] for _ in range(rl_pop.pop_size)]
                    if rl_stoch_slice[1] > rl_stoch_slice[0] and trajectories:
                        for tr in trajectories:
                            p_i = int(torch.as_tensor(tr.get("policy_idx", -1)).item())
                            if rl_stoch_slice[0] <= p_i < rl_stoch_slice[1]:
                                a_i = (p_i - rl_stoch_slice[0]) % rl_pop.pop_size
                                actor_trajs[a_i].append(tr)
                    rl_pop.update_ppo(
                        critic=critic,
                        actor_trajectories=actor_trajs,
                        obs_mean=obs_mean,
                        obs_std=obs_std,
                        action_low=env_info["action_low"],
                        action_high=env_info["action_high"],
                        gamma=args.gamma,
                        param_scale=param_scale,
                    )
                else:
                    rl_pop.update_offpolicy(
                        critic=critic,
                        buffer=traj_buffer,
                        obs_mean=obs_mean,
                        obs_std=obs_std,
                        num_steps=args.rl_updates_per_iter,
                        param_scale=param_scale,
                    )

            if args.guided_es and do_critic_train and len(replay_buffer) >= min(args.critic_batch_size, 8):
                critic.eval()
                theta_req = theta.detach().to(device).unsqueeze(0).requires_grad_(True)
                pm_g, ps_g = critic.forward_mean_std(theta_req)
                obj_g = (pm_g - 0.25 * args.lcb_beta * ps_g).sum()
                grad_theta = torch.autograd.grad(obj_g, theta_req)[0].squeeze(0)
                guided_subspace.add_gradient(grad_theta)
                critic.train()

            # 6. Update persistent policy theta (+ optional QD explorer anchor & diversity archive).
            gt_leaped = False
            if is_warmup:
                warmup_rands.append(float(returns_tensor.mean().item()))
                warmup_all_rets.extend(mean_returns)
                if iter_num == 0:
                    template_ret = float(returns_tensor[0].item())
                    warmup_best_ret = template_ret
                    if bdescs is not None:
                        diversity_archive.add_state_desc(bdescs[0], force=True)
                warmup_std = float(np.std(warmup_all_rets)) if len(warmup_all_rets) > 1 else 0.0
                if iter_best_ret > warmup_best_ret and iter_best_ret > template_ret + 0.5 * max(warmup_std, 1e-4):
                    warmup_best_ret = iter_best_ret
                    theta = candidate_params[iter_best_idx].clone()
                    if candidate_specs is not None:
                        incumbent_spec = candidate_specs[iter_best_idx]
                        v_mom = torch.zeros_like(theta)
                if bdescs is not None:
                    diversity_archive.add_state_desc(bdescs[iter_best_idx])
                    diversity_archive.add_state_desc(bdescs.mean(axis=0))
                # At end of warmup, seed archive with theta and branch theta_exp to the most behaviorally distinct policy.
                if (not nas_enabled) and iter_num == warmup_iters - 1 and ref_obs.shape[0] > 0 and world_model is None:
                    theta_sig = compute_action_signatures(
                        theta, ref_obs, policy_cls, policy_kwargs, env_info["action_type"], obs_mean, obs_std
                    )[0]
                    critic.eval()
                    with torch.no_grad():
                        _, _, theta_z = critic.forward_mean_std_embed(theta.unsqueeze(0).to(device))
                    critic.train()
                    diversity_archive.add(theta_sig, embedding=theta_z[0], ret=warmup_best_ret, force=True)
                    if use_qd_explorer:
                        if bdescs is not None and len(diversity_archive.state_descs) > 0:
                            nov = diversity_archive.state_novelty(bdescs, k=1)
                        else:
                            cand_sigs = compute_action_signatures(
                                candidate_params, ref_obs, policy_cls, policy_kwargs, env_info["action_type"], obs_mean, obs_std
                            )
                            nov = diversity_archive.functional_novelty(cand_sigs, k=1)
                        k_init = min(emitter_pool.num_emitters, candidate_params.shape[0])
                        top_nov_idx = torch.topk(nov, k=k_init).indices.tolist()
                        init_thetas = [candidate_params[int(i)].clone() for i in top_nov_idx]
                        emitter_pool.init_slots(init_thetas)
                        theta_exp = emitter_pool.slots[0]["theta"].clone()
                        v_mom_exp = emitter_pool.slots[0]["v_mom"].clone()
                    if rl_pop is not None and (not rl_pop.initialized):
                        rl_seeds = [theta.clone()]
                        top_r_idx = torch.topk(returns_tensor, k=min(rl_pop.pop_size, candidate_params.shape[0])).indices.tolist()
                        for ri in top_r_idx:
                            if len(rl_seeds) < rl_pop.pop_size:
                                rl_seeds.append(candidate_params[int(ri)].clone())
                        rl_pop.init_from_policies(torch.stack(rl_seeds, dim=0))
            else:
                # Check if any direct Graph Transformer, Trajectory, PeVFA-RL, or GPI-distilled candidate strictly beat anchor on CRN seeds.
                if idx_anchor >= 0:
                    anc_ret = float(returns_tensor[idx_anchor].item())
                    non_empty_starts = [
                        sl[0] for sl in (gt_slice, fresh_slice, traj_slice, rl_det_slice, distill_slice) if sl[1] > sl[0]
                    ]
                    gt_start = min(non_empty_starts) if non_empty_starts else idx_anchor
                    gt_end = idx_anchor
                    if gt_end > gt_start:
                        gt_block = returns_tensor[gt_start:gt_end]
                        pair_mean_r = (
                            float(returns_tensor[: 2 * n_main_pairs].mean().item())
                            if n_main_pairs > 0
                            else -float("inf")
                        )
                        margin = max(0.15, 0.02 * abs(anc_ret))
                        thresh_r = max(anc_ret, pair_mean_r) + margin
                        crn_topk = int(args.crn_verify_topk) if int(args.crn_verify_topk) > 0 else (2 if args.unified_pool else 1)
                        crn_topk = max(1, min(crn_topk, int(gt_block.shape[0])))
                        top_vals, top_rels = torch.topk(gt_block, k=crn_topk)
                        cand_abs_indices = [
                            gt_start + int(top_rels[ci].item())
                            for ci in range(crn_topk)
                            if float(top_vals[ci].item()) > thresh_r
                        ]
                        if cand_abs_indices:
                            crn_eps = max(1, int(args.crn_verify_episodes))
                            win_abs_idx = cand_abs_indices[0]
                            cand_theta = candidate_params[win_abs_idx].clone()
                            cand_spec = candidate_specs[win_abs_idx] if candidate_specs is not None else incumbent_spec
                            confirmed = True
                            if args.episodes_per_policy < crn_eps and encoder_cpu is None:
                                cand_stack = [candidate_params[idx_c].clone() for idx_c in cand_abs_indices] + [theta]
                                crn_per_specs = (
                                    [arch_dict_from_spec(candidate_specs[idx_c]) for idx_c in cand_abs_indices]
                                    + [arch_dict_from_spec(incumbent_spec)]
                                    if candidate_specs is not None
                                    else None
                                )
                                _, ver_rets, ver_ep_rets = rollout_manager.rollout_flat(
                                    flat_params_cpu=cand_stack if candidate_specs is not None else torch.stack(cand_stack, dim=0),
                                    layer_dims=None if (cnn_kwargs is not None or candidate_specs is not None) else graph_spec.layer_dims,
                                    activation=graph_spec.activation,
                                    deterministic=deterministic,
                                    episodes_per_policy=crn_eps,
                                    base_seed=args.seed * 20000 + iter_num * 37 + 19,
                                    collect_trajectories=False,
                                    shared_env_seeds=True,
                                    action_type=env_info["action_type"],
                                    action_low=env_info["action_low"],
                                    action_high=env_info["action_high"],
                                    action_temperature=args.action_temperature,
                                    action_noise_std=args.action_noise_std,
                                    cnn_kwargs=cnn_kwargs,
                                    obs_mean=obs_mean,
                                    obs_std=obs_std,
                                    skip_connections=graph_spec.skip_connections,
                                    per_policy_specs=crn_per_specs,
                                )
                                inc_slot = len(cand_abs_indices)
                                inc_ver_ret = float(ver_rets[inc_slot])
                                best_score = -float("inf")
                                confirmed = False
                                for c_slot, abs_i in enumerate(cand_abs_indices):
                                    if (
                                        float(args.crn_lcb_z) > 0.0
                                        and len(ver_ep_rets) == inc_slot + 1
                                        and len(ver_ep_rets[c_slot]) == len(ver_ep_rets[inc_slot])
                                        and len(ver_ep_rets[c_slot]) >= 2
                                    ):
                                        diffs = np.asarray(ver_ep_rets[c_slot], dtype=np.float64) - np.asarray(
                                            ver_ep_rets[inc_slot], dtype=np.float64
                                        )
                                        mean_d = float(diffs.mean())
                                        se_d = float(diffs.std(ddof=1) / math.sqrt(len(diffs)))
                                        min_gain = max(0.05, 0.005 * abs(inc_ver_ret))
                                        lcb_d = mean_d - float(args.crn_lcb_z) * se_d
                                        if (mean_d > min_gain) and (lcb_d > 0.0) and (lcb_d > best_score):
                                            best_score = lcb_d
                                            win_abs_idx = abs_i
                                            cand_theta = candidate_params[abs_i].clone()
                                            cand_spec = candidate_specs[abs_i] if candidate_specs is not None else incumbent_spec
                                            confirmed = True
                                    else:
                                        gain = float(ver_rets[c_slot]) - inc_ver_ret
                                        if gain > margin and gain > best_score:
                                            best_score = gain
                                            win_abs_idx = abs_i
                                            cand_theta = candidate_params[abs_i].clone()
                                            cand_spec = candidate_specs[abs_i] if candidate_specs is not None else incumbent_spec
                                            confirmed = True
                            if confirmed:
                                theta = cand_theta
                                if candidate_specs is not None:
                                    incumbent_spec = cand_spec
                                    if v_mom.shape != theta.shape:
                                        v_mom = torch.zeros_like(theta)
                                    else:
                                        v_mom.mul_(0.5)
                                else:
                                    v_mom.mul_(0.5)
                                if distill_slice[0] <= win_abs_idx < distill_slice[1]:
                                    distill_wins += 1
                                    if rl_pop is not None:
                                        rl_pop.reset_actor(0, theta)
                                elif rl_det_slice[0] <= win_abs_idx < rl_det_slice[1]:
                                    rl_wins += 1
                                    if rl_pop is not None and (win_abs_idx - rl_det_slice[0]) != 0:
                                        rl_pop.reset_actor(0, theta)
                                elif traj_slice[0] <= win_abs_idx < traj_slice[1]:
                                    traj_wins += 1
                                    if rl_pop is not None:
                                        rl_pop.reset_actor(0, theta)
                                else:
                                    gt_wins += 1
                                    if rl_pop is not None:
                                        rl_pop.reset_actor(0, theta)
                                gt_leaped = True

                # Periodic anti-stagnation: keep exploratory RL actor(s) diverse by reseeding worst explorer
                if rl_pop is not None and rl_pop.pop_size >= 3 and post_iter % 20 == 0:
                    if (not args.no_map_elites) and len(map_archive) >= 2:
                        sp = map_archive.sample_stepping_stone()
                        if sp is not None:
                            rl_pop.reset_actor(rl_pop.pop_size - 1, sp[1])
                    elif args.simple_pevf:
                        fresh_seed = make_random_policy_params(
                            1,
                            policy_kwargs,
                            gains=(0.8, 1.0, math.sqrt(2.0)),
                            output_gains=(0.05, 0.1, 0.25),
                            output_bias_stds=(0.0, 0.05, 0.25, 0.5),
                            policy_cls=policy_cls,
                        )[0]
                        rl_pop.reset_actor(rl_pop.pop_size - 1, fresh_seed)

                if (not gt_leaped) and eps_main is not None:
                    theta_full, v_full = _ars_step(
                        theta=theta,
                        v_mom=v_mom,
                        eps=eps_main,
                        rp=returns_tensor[:n_main_pairs],
                        rn=returns_tensor[n_main_pairs : 2 * n_main_pairs],
                        cur_lr=cur_lr,
                        momentum=args.ars_momentum,
                        weight_decay=args.ars_weight_decay,
                        top_frac=args.ars_top_frac,
                        shaping=args.ars_shaping,
                        param_scale=param_scale,
                    )
                    if args.ars_line_search and encoder_cpu is None:
                        theta_small, v_small = _ars_step(
                            theta=theta,
                            v_mom=v_mom,
                            eps=eps_main,
                            rp=returns_tensor[:n_main_pairs],
                            rn=returns_tensor[n_main_pairs : 2 * n_main_pairs],
                            cur_lr=cur_lr * 0.35,
                            momentum=args.ars_momentum,
                            weight_decay=args.ars_weight_decay,
                            top_frac=args.ars_top_frac,
                            shaping=args.ars_shaping,
                            param_scale=param_scale,
                        )
                        best_pert_idx = int(torch.argmax(returns_tensor[: 2 * n_main_pairs]).item())
                        best_pert = candidate_params[best_pert_idx].clone()
                        ls_cands = torch.stack([theta, theta_full, theta_small, best_pert], dim=0)
                        ls_eps = max(int(args.ars_line_search_eps), int(args.episodes_per_policy))
                        _, ls_rets, _ = rollout_manager.rollout_flat(
                            flat_params_cpu=ls_cands,
                            layer_dims=None if cnn_kwargs is not None else graph_spec.layer_dims,
                            activation=graph_spec.activation,
                            deterministic=deterministic,
                            episodes_per_policy=ls_eps,
                            base_seed=args.seed * 40000 + iter_num * 53 + 11,
                            collect_trajectories=False,
                            shared_env_seeds=True,
                            action_type=env_info["action_type"],
                            action_low=env_info["action_low"],
                            action_high=env_info["action_high"],
                            action_temperature=args.action_temperature,
                            action_noise_std=args.action_noise_std,
                            cnn_kwargs=cnn_kwargs,
                            obs_mean=obs_mean,
                            obs_std=obs_std,
                            skip_connections=graph_spec.skip_connections,
                        )
                        replay_buffer.add_batch(
                            ls_cands[1:3],
                            torch.tensor([ls_rets[1], ls_rets[2]], dtype=torch.float32),
                        )
                        if max(ls_rets) > best_return:
                            best_return = float(max(ls_rets))
                        ls_margin = max(0.01, 0.002 * abs(float(ls_rets[0])))
                        best_ls = int(np.argmax(ls_rets))
                        if best_ls != 0 and float(ls_rets[best_ls]) > float(ls_rets[0]) + ls_margin:
                            if best_ls == 1:
                                theta, v_mom = theta_full, v_full
                            elif best_ls == 2:
                                theta, v_mom = theta_small, v_small
                            elif best_ls == 3:
                                theta = best_pert
                                v_mom.mul_(0.5)
                        else:
                            v_mom.mul_(0.5)
                    else:
                        theta, v_mom = theta_full, v_full

                # Update diversity archive with main exploiter trajectory every 2 iters.
                if (not nas_enabled) and (post_iter % 2 == 0) and ref_obs.shape[0] > 0 and world_model is None:
                    theta_sig = compute_action_signatures(
                        theta, ref_obs, policy_cls, policy_kwargs, env_info["action_type"], obs_mean, obs_std
                    )[0]
                    critic.eval()
                    with torch.no_grad():
                        _, _, theta_z = critic.forward_mean_std_embed(theta.unsqueeze(0).to(device))
                    critic.train()
                    arch_ret = (
                        float(returns_tensor[: 2 * n_main_pairs].mean().item())
                        if n_main_pairs > 0
                        else (float(returns_tensor[idx_anchor].item()) if idx_anchor >= 0 else float(returns_tensor.mean().item()))
                    )
                    diversity_archive.add(
                        theta_sig,
                        embedding=theta_z[0],
                        ret=arch_ret,
                    )
                if bdescs is not None:
                    # Periodically force-refresh theta's state descriptor so FIFO eviction never drops the current exploiter basin.
                    theta_bdesc = (
                        bdescs[: 2 * n_main_pairs].mean(axis=0)
                        if n_main_pairs > 0
                        else (bdescs[idx_anchor] if idx_anchor >= 0 else bdescs.mean(axis=0))
                    )
                    diversity_archive.add_state_desc(
                        theta_bdesc, force=(post_iter % 8 == 0)
                    )

                # Update secondary Quality-Diversity explorer anchor (pure raw return R + adaptive novelty + Voronoi Curiosity Emitter).
                if n_exp_pairs > 0 and eps_exp is not None:
                    es, ee = exp_slice
                    r_exp = returns_tensor[es:ee]
                    exp_q_p = returns_tensor[es : es + n_exp_pairs]
                    exp_q_n = returns_tensor[es + n_exp_pairs : ee]
                    if args.qd_novelty_weight is not None:
                        eff_nov_w = float(args.qd_novelty_weight)
                    else:
                        r_exp_std = float(r_exp.std(unbiased=False).item())
                        r_exp_span = float((r_exp.max() - r_exp.min()).item())
                        r_exp_max = float(r_exp.max().item())
                        if r_exp_std < 0.25 or (r_exp_max <= 0.0 and r_exp_span < 5.0):
                            eff_nov_w = 0.85
                        else:
                            eff_nov_w = 0.35

                    if bdescs is not None and len(diversity_archive.state_descs) > 0:
                        nov_scores = diversity_archive.state_novelty(bdescs[es:ee], k=5)
                        # On flat plateaus (pure novelty search), archive every frontier state to push outward;
                        # during active return climbing, only archive retired/stalled basins + theta so an active
                        # climber is never repelled off its own climbing trajectory back toward theta's basin.
                        if eff_nov_w >= 0.80:
                            diversity_archive.add_state_desc(bdescs[es + int(torch.argmax(nov_scores).item())])
                    else:
                        exp_sigs = compute_action_signatures(
                            candidate_params[es:ee],
                            ref_obs,
                            policy_cls,
                            policy_kwargs,
                            env_info["action_type"],
                            obs_mean,
                            obs_std,
                        )
                        nov_scores = diversity_archive.functional_novelty(exp_sigs, k=5)

                    # Bandit-allocated multi-niche pure-return progress tracking & self-stall rotation.
                    best_exp_rel = int(torch.argmax(r_exp).item())
                    best_exp_ret = float(r_exp[best_exp_rel].item())
                    main_max_ret = float(returns_tensor[: 2 * n_main_pairs].max().item())
                    exp_len = float(ep_lengths[es:ee].mean().item()) if ep_lengths is not None else 0.0
                    exp_sd = None if bdescs is None else bdescs[es:ee].mean(axis=0)
                    exp_bd = map_archive.build_behavior_descriptor(exp_len, state_desc=exp_sd)
                    cur_slot = emitter_pool.slots[active_emitter_idx]
                    should_rotate = emitter_pool.record_step(active_emitter_idx, best_exp_ret, mean_bd=exp_bd)

                    emit_from_map = (
                        (not args.no_map_elites)
                        and (eff_nov_w < 0.80)
                        and (len(map_archive) >= 2)
                        and should_rotate
                    )
                    if emit_from_map:
                        if bdescs is not None:
                            diversity_archive.add_state_desc(exp_sd, force=True)
                        map_archive.record_emitter_outcome(cur_slot["parent_idx"], cur_slot["improved_archive"])
                        main_len = float(ep_lengths[: 2 * n_main_pairs].mean().item()) if ep_lengths is not None else 0.0
                        main_sd = None if bdescs is None else bdescs[: 2 * n_main_pairs].mean(axis=0)
                        main_bd = map_archive.build_behavior_descriptor(main_len, state_desc=main_sd)
                        ss_pick = map_archive.sample_stepping_stone(
                            exclude_bd=main_bd,
                            extra_exclude_bds=emitter_pool.other_bds(active_emitter_idx),
                        )
                        if ss_pick is not None:
                            new_th = ss_pick[1] + (cur_sigma * 1.5) * param_scale * torch.randn_like(theta)
                            emitter_pool.reseed_slot(active_emitter_idx, new_th, parent_idx=int(ss_pick[0]))
                        else:
                            new_th = theta.clone() + (cur_sigma * 2.0) * param_scale * torch.randn_like(theta)
                            emitter_pool.reseed_slot(active_emitter_idx, new_th, parent_idx=-1)
                    elif (eff_nov_w < 0.80) and should_rotate:
                        if bdescs is not None:
                            diversity_archive.add_state_desc(exp_sd, force=True)
                        new_th = theta.clone() + (cur_sigma * 2.0) * param_scale * torch.randn_like(theta)
                        emitter_pool.reseed_slot(active_emitter_idx, new_th, parent_idx=-1)
                    else:
                        new_th, new_v = _ars_step(
                            theta=cur_slot["theta"],
                            v_mom=cur_slot["v_mom"],
                            eps=eps_exp,
                            rp=exp_q_p,
                            rn=exp_q_n,
                            cur_lr=cur_lr * 1.15,
                            momentum=args.ars_momentum,
                            weight_decay=args.ars_weight_decay,
                            top_frac=args.ars_top_frac,
                            shaping="rank",
                            extra_scores_p=nov_scores[:n_exp_pairs],
                            extra_scores_n=nov_scores[n_exp_pairs:],
                            extra_weight=eff_nov_w,
                            param_scale=param_scale,
                        )
                        cur_slot["theta"] = new_th
                        cur_slot["v_mom"] = new_v

                    # Promote QD explorer if it discovers a strictly stronger basin than exploiter theta!
                    if best_exp_ret > main_max_ret + max(5.0, 0.05 * abs(main_max_ret)) and encoder_cpu is None:
                        cand_exp = candidate_params[es + best_exp_rel].clone()
                        _, ver_rets, _ = rollout_manager.rollout_flat(
                            flat_params_cpu=torch.stack([cand_exp, theta], dim=0),
                            layer_dims=None if cnn_kwargs is not None else graph_spec.layer_dims,
                            activation=graph_spec.activation,
                            deterministic=deterministic,
                            episodes_per_policy=max(5, args.episodes_per_policy),
                            base_seed=args.seed * 30000 + iter_num * 41 + 7,
                            collect_trajectories=False,
                            shared_env_seeds=True,
                            action_type=env_info["action_type"],
                            action_low=env_info["action_low"],
                            action_high=env_info["action_high"],
                            action_temperature=args.action_temperature,
                            action_noise_std=args.action_noise_std,
                            cnn_kwargs=cnn_kwargs,
                            obs_mean=obs_mean,
                            obs_std=obs_std,
                            skip_connections=graph_spec.skip_connections,
                        )
                        if ver_rets[0] > ver_rets[1] + max(5.0, 0.03 * abs(ver_rets[1])):
                            # Archive old theta basin, reward curiosity score, promote explorer, and reseed this emitter!
                            map_archive.record_emitter_outcome(emitter_pool.slots[active_emitter_idx]["parent_idx"], True)
                            old_sig = compute_action_signatures(
                                theta, ref_obs, policy_cls, policy_kwargs, env_info["action_type"], obs_mean, obs_std
                            )[0]
                            diversity_archive.add(old_sig, ret=ver_rets[1], force=True)
                            if bdescs is not None:
                                diversity_archive.add_state_desc(bdescs[es + best_exp_rel], force=True)
                            theta = cand_exp
                            v_mom.zero_()
                            qd_promotions += 1
                            fresh_pool = make_random_policy_params(
                                16, policy_kwargs, policy_cls=policy_cls
                            )
                            fp_sigs = compute_action_signatures(
                                fresh_pool, ref_obs, policy_cls, policy_kwargs, env_info["action_type"], obs_mean, obs_std
                            )
                            fp_nov = diversity_archive.functional_novelty(fp_sigs, k=5)
                            emitter_pool.reseed_slot(
                                active_emitter_idx,
                                fresh_pool[int(torch.argmax(fp_nov).item())].clone(),
                                parent_idx=-1,
                            )

                    # Keep legacy single-slot mirrors synced with active slot for checkpoint compatibility
                    cur_slot = emitter_pool.slots[active_emitter_idx]
                    theta_exp = cur_slot["theta"]
                    v_mom_exp = cur_slot["v_mom"]
                    exp_best_ret = float(cur_slot["best_ret"])
                    exp_stall_iters = int(cur_slot["stall_iters"])
                    exp_parent_idx = int(cur_slot["parent_idx"])
                    exp_improved_archive = bool(cur_slot["improved_archive"])

            # 7. Concise logging (every warmup iter, every 5 post-warmup iters, on GT leap, or eval iter).
            should_eval = (not is_warmup) and (
                (post_iter == 1)
                or (post_iter % args.eval_every == 0)
                or (iter_num == end_iter - 1)
                or (gt_leaped and iter_best_ret >= solve_return)
            )
            should_log = is_warmup or (post_iter <= 5) or (post_iter % 5 == 0) or gt_leaped or should_eval
            if should_log:
                def _smean(sl):
                    return float(returns_tensor[sl[0] : sl[1]].mean().item()) if sl[1] > sl[0] else float("nan")

                pair_m = (
                    float(returns_tensor[: 2 * n_main_pairs].mean().item())
                    if (not is_warmup and n_main_pairs > 0)
                    else float("nan")
                )
                elite_m = _smean(gt_slice)
                fresh_m = _smean(fresh_slice)
                rand_m = float(returns_tensor.mean().item()) if is_warmup else float("nan")
                qd_tag = (
                    f" qd_p={qd_promotions} s_arch={len(diversity_archive.state_descs)} map={len(map_archive)}"
                    if use_qd_explorer
                    else f" map={len(map_archive)}"
                )
                tj_tag = (
                    f" tj_r={tj_r:+.2f} tj_wins={traj_wins:2d}"
                    if use_traj_state
                    else ""
                )
                rl_tag = f" rl_w={rl_wins:2d}" if rl_pop is not None else ""
                sw_tag = (
                    f" sw_eval={last_switch_eval:6.1f} dist_w={distill_wins:2d}"
                    if use_switch
                    else ""
                )
                nas_tag = ""
                if nas_enabled:
                    n_u_archs = len({str(m.get("arch_dict")) for m in elite_pop.members}) if len(elite_pop) > 0 else 1
                    nas_tag = f" nas={format_arch_short(incumbent_spec)}({n_u_archs}a)"
                print(
                    f"[iter {iter_num:03d}] mean={float(returns_tensor.mean()):7.1f} "
                    f"elite={elite_m:7.1f} local={pair_m:7.1f} fresh={fresh_m:7.1f} rand={rand_m:7.1f} "
                    f"best_opt={best_return:7.1f} | c_loss={critic_loss_avg:.3f} "
                    f"oos_r={oos_r:+.3f} ema_r={ema_oos_r:+.2f} gt_wins={gt_wins:2d}{tj_tag}{rl_tag}{sw_tag}{nas_tag} "
                    f"arch={len(diversity_archive):3d}{qd_tag} | buf={len(traj_buffer) if nas_enabled and traj_buffer is not None else len(replay_buffer)}",
                    flush=True,
                )

            last_completed_iter = iter_num
            if should_eval:
                eval_kwargs = policy_kwargs_from_spec(incumbent_spec) if nas_enabled else policy_kwargs
                eval_mean, eval_std, _ = evaluate_policy(
                    rollout_manager=rollout_manager,
                    flat_params=theta,
                    template_kwargs=eval_kwargs,
                    env_info=env_info,
                    episodes=args.eval_episodes,
                    encoder_model=encoder_cpu,
                    deterministic=deterministic,
                    base_seed=args.seed * 100000 + iter_num * 500,
                    action_temperature=args.action_temperature,
                    action_noise_std=0.0,
                    cnn_kwargs=cnn_kwargs,
                    obs_mean=obs_mean,
                    obs_std=obs_std,
                )
                arch_eval_str = f" arch={format_arch_short(incumbent_spec)}" if nas_enabled else ""
                print(
                    f"  -> EVAL theta ({args.eval_episodes} eps, "
                    f"{'det' if deterministic else 'stoch'}{arch_eval_str}): "
                    f"mean={eval_mean:.2f} std={eval_std:.2f}",
                    flush=True,
                )
                if not nas_enabled:
                    replay_buffer.add_batch(theta.unsqueeze(0), torch.tensor([eval_mean], dtype=torch.float32))
                if eval_mean > best_eval_return:
                    best_eval_return = eval_mean
                    best_eval_params = theta.clone()
                    best_eval_spec = incumbent_spec
                    if args.save_dir:
                        torch.save(_build_checkpoint(iter_num + 1), os.path.join(args.save_dir, "best_checkpoint.pt"))
                if eval_mean >= solve_return:
                    solved = True
                    print(
                        f"SOLVED {args.env_id}! Critic-optimized mean return {eval_mean:.2f} >= {solve_return:.1f} "
                        f"over {args.eval_episodes} episodes (post_iter={post_iter}).",
                        flush=True,
                    )

            # Update online Welford obs_norm stats after eval (so best_checkpoint matches eval stats, and latest_checkpoint matches next iter!).
            if use_online_obs_norm and iter_obs_stats is not None and obs_mean is not None and obs_std is not None:
                c_new, s_new, sq_new = iter_obs_stats
                if obs_stat_sum is None or obs_stat_sq is None:
                    obs_stat_count = int(c_new)
                    obs_stat_sum = s_new.copy()
                    obs_stat_sq = sq_new.copy()
                else:
                    obs_stat_count += int(c_new)
                    obs_stat_sum += s_new
                    obs_stat_sq += sq_new
                if obs_stat_count > 1:
                    raw_mean = (obs_stat_sum / obs_stat_count).astype(np.float32)
                    raw_var = np.maximum(obs_stat_sq / obs_stat_count - raw_mean.astype(np.float64) ** 2, 0.0)
                    raw_std = np.maximum(np.sqrt(raw_var).astype(np.float32), 0.1)
                    if is_warmup:
                        obs_mean = raw_mean
                        obs_std = raw_std
                    else:
                        # Smoothly damp per-iter shift so theta never receives a sudden input-scale shock.
                        obs_mean = (0.85 * obs_mean + 0.15 * raw_mean).astype(np.float32)
                        ratio = np.clip(raw_std / np.maximum(obs_std, 0.1), 0.85, 1.20)
                        obs_std = np.maximum((obs_std * ratio).astype(np.float32), 0.1)

            if should_eval:
                if args.save_dir:
                    torch.save(_build_checkpoint(iter_num + 1), os.path.join(args.save_dir, "latest_checkpoint.pt"))
                if solved and args.stop_when_solved and post_iter >= args.min_post_warmup_iters:
                    break

        if args.save_dir and last_completed_iter >= start_iter:
            torch.save(_build_checkpoint(last_completed_iter + 1), os.path.join(args.save_dir, "latest_checkpoint.pt"))

    print(
        f"Finished {args.env_id}. Best overall: {best_return:.1f} | Best critic-opt: "
        f"{best_return:.1f} | Best eval mean: {best_eval_return:.2f} | GT wins: {gt_wins} | Solved: {solved}",
        flush=True,
    )


if __name__ == "__main__":
    train()