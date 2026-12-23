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
from policy_graph import PolicyGraphSpec
from policy_model import PolicyModel
from replay_buffer import PolicyReplayBuffer
from rollout_manager import RolloutManager
from strategy_critic_model import StrategyCriticEnsemble
from world_model import WorldModel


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
    gains: tuple[float, ...] = (0.5, 1.0, math.sqrt(2.0), 2.0),
    output_gains: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0),
) -> torch.Tensor:
    rows = []
    for _ in range(count):
        h_gain = random.choice(gains)
        o_gain = random.choice(output_gains)
        model = PolicyModel(
            **template_kwargs,
            hidden_init_gain=h_gain,
            output_init_gain=o_gain,
        )
        with torch.no_grad():
            for layer in model.layers:
                layer.bias.normal_(mean=0.0, std=0.05)
        rows.append(model.flatten_parameters().detach())
    return torch.stack(rows, dim=0)


def build_policies_from_flat(
    flat_params_cpu: torch.Tensor,
    template_kwargs: dict,
    encoder_model=None,
    deterministic: bool = False,
) -> list[Policy]:
    policies = []
    for idx in range(flat_params_cpu.shape[0]):
        model = PolicyModel(**template_kwargs, orthogonal_init=False)
        model.load_flat_parameters(flat_params_cpu[idx])
        model.eval()
        policies.append(Policy(policy_model=model, encoder_model=encoder_model, deterministic=deterministic))
    return policies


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
) -> tuple[torch.Tensor, float, float, float]:
    """Perform LCB conservative gradient ascent on policy weights through the Graph Transformer ensemble."""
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
        optimizer = torch.optim.Adam([params_var], lr=lr)

        last_ret_loss = 0.0
        last_reg_loss = 0.0
        last_unc = 0.0
        n = params_var.shape[0]
        step_bs = max(1, min(microbatch_size, n))

        for _ in range(num_steps):
            optimizer.zero_grad()
            total_ret_val = 0.0
            total_reg_val = 0.0
            total_unc_val = 0.0

            for start in range(0, n, step_bs):
                end = min(start + step_bs, n)
                p_slice = params_var[start:end]
                a_slice = anchor[start:end]
                pred_mean, pred_std = critic.forward_mean_std(p_slice)
                lcb_score = pred_mean - lcb_beta * pred_std if (lcb_beta > 0.0 and critic.num_critics > 1) else pred_mean

                # Sum across policies so per-policy gradient magnitude is batch-size invariant.
                return_loss = -lcb_score.sum()
                reg_loss = params_var.new_tensor(0.0)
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
            optimizer.step()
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
    episodes: int,
    encoder_model=None,
    deterministic: bool = False,
    base_seed: int = 100000,
    action_temperature: float = 1.0,
) -> tuple[float, float, list[float]]:
    if encoder_model is None:
        layer_dims = (
            template_kwargs["input_dim"],
            *template_kwargs["hidden_dims"],
            template_kwargs["action_dim"],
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
            action_temperature=action_temperature,
        )
    else:
        policies = [
            build_policies_from_flat(
                flat_params.unsqueeze(0),
                template_kwargs,
                encoder_model=encoder_model,
                deterministic=deterministic,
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Strategy Critic (Sign-Equivariant Probing-State Graph Transformer Ensemble) training script"
    )
    parser.add_argument("--env-id", type=str, default="CartPole-v1")
    parser.add_argument("--iters", type=int, default=40, help="Post-warmup training iterations")
    parser.add_argument("--warmup-iters", type=int, default=6, help="Random-policy warmup iterations")
    parser.add_argument("--num-policies", type=int, default=32, help="Distinct policies evaluated per iteration")
    parser.add_argument("--episodes-per-policy", type=int, default=5, help="Rollout episodes averaged per policy")
    parser.add_argument("--num-rollout-workers", type=int, default=4, help="Parallel rollout worker processes")
    parser.add_argument("--no-shared-eval-seeds", action="store_true", help="Disable Common Random Numbers per iter")
    parser.add_argument("--action-temperature", type=float, default=1.0, help="Softmax temperature for rollouts")
    parser.add_argument("--seed", type=int, default=42)

    # Policy network (CartPole-v1 standard default: 4 -> 64 -> 64 -> 2, Tanh)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[64, 64])
    parser.add_argument("--activation", type=str, default="tanh", choices=["tanh", "relu", "gelu", "silu"])
    parser.add_argument("--deterministic-rollouts", action="store_true")

    # Optional WorldModel encoder (disabled by default to keep critic target stationary)
    parser.add_argument("--use-world-model-encoder", action="store_true")
    parser.add_argument("--freeze-encoder-after-warmup", action="store_true")
    parser.add_argument("--world-model-hidden-dim", type=int, default=64)
    parser.add_argument("--world-model-compressed-dim", type=int, default=8)
    parser.add_argument("--world-model-minibatch-size", type=int, default=64)
    parser.add_argument("--world-model-sgd-iters", type=int, default=5)
    parser.add_argument("--world-model-lr", type=float, default=1e-3)

    # Graph Transformer critic ensemble + research upgrades
    parser.add_argument("--num-critics", type=int, default=3, help="Number of Graph Transformer ensemble members")
    parser.add_argument("--critic-d-model", type=int, default=24)
    parser.add_argument("--critic-d-edge", type=int, default=8)
    parser.add_argument("--critic-num-layers", type=int, default=3)
    parser.add_argument("--critic-num-heads", type=int, default=4)
    parser.add_argument("--critic-dropout", type=float, default=0.0)
    parser.add_argument("--critic-head-dropout", type=float, default=0.1)
    parser.add_argument("--num-probes", type=int, default=32, help="Learned probing-state channels on input nodes")
    parser.add_argument("--num-bins", type=int, default=32, help="HL-Gauss distributional bins (<=1 uses Huber scalar)")
    parser.add_argument("--max-return", type=float, default=550.0, help="Upper support bound for HL-Gauss bins")
    parser.add_argument("--rank-loss-weight", type=float, default=0.5, help="Pairwise RankNet loss weight")
    parser.add_argument("--no-sign-equivariant", action="store_true")
    parser.add_argument("--no-signed-mp", action="store_true")
    parser.add_argument("--no-update-edges", action="store_true")
    parser.add_argument("--return-transform", type=str, default="log1p", choices=["raw", "log1p"])
    parser.add_argument("--critic-lr", "-lr", type=float, default=2e-3)
    parser.add_argument("--critic-weight-decay", type=float, default=1e-3)
    parser.add_argument("--critic-batch-size", type=int, default=32)
    parser.add_argument("--critic-updates-per-iter", type=int, default=25)
    parser.add_argument("--critic-max-samples-per-iter", type=int, default=1024)
    parser.add_argument("--critic-grad-clip", type=float, default=1.0)
    parser.add_argument("--buffer-size", type=int, default=10000)

    # Conservative LCB policy gradient ascent through critic ensemble + exploration mix
    parser.add_argument("--num-policy-update-iters", type=int, default=30)
    parser.add_argument("--policy-lr", type=float, default=0.015)
    parser.add_argument("--lcb-beta", type=float, default=0.5, help="Uncertainty penalty beta in mu - beta * sigma")
    parser.add_argument("--policy-weight-reg", type=float, default=0.0)
    parser.add_argument("--policy-trust-reg", type=float, default=0.005)
    parser.add_argument("--policy-grad-clip", type=float, default=1.0)
    parser.add_argument("--random-policy-frac", type=float, default=0.25)
    parser.add_argument("--elite-policy-frac", type=float, default=0.25)
    parser.add_argument("--elite-noise-std", type=float, default=0.05)
    parser.add_argument("--elite-pool-size", type=int, default=32)

    # Evaluation & checkpointing
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--solve-return", type=float, default=475.0)
    parser.add_argument("--save-dir", type=str, default="")
    parser.add_argument("--stop-when-solved", action="store_true")
    return parser.parse_args()


def train():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Env: {args.env_id} | Workers: {args.num_rollout_workers}")

    obs_dim = 4
    action_dim = 2
    world_model = None
    world_model_optimizer = None
    encoder_frozen = False

    if args.use_world_model_encoder:
        world_model = WorldModel(
            obs_dim=obs_dim,
            hidden_dim=args.world_model_hidden_dim,
            compressed_dim=args.world_model_compressed_dim,
            action_dim=1,
        ).to(device)
        world_model_optimizer = torch.optim.Adam(world_model.parameters(), lr=args.world_model_lr)
        policy_input_dim = args.world_model_compressed_dim
    else:
        policy_input_dim = obs_dim

    policy_kwargs = {
        "input_dim": policy_input_dim,
        "hidden_dims": tuple(args.hidden_dims),
        "action_dim": action_dim,
        "activation": args.activation,
    }
    template_policy = PolicyModel(**policy_kwargs)
    graph_spec = PolicyGraphSpec.from_policy_model(template_policy)
    print(
        f"PolicyModel layers={graph_spec.layer_dims} act={graph_spec.activation} "
        f"params={graph_spec.total_params} nodes={graph_spec.num_nodes} "
        f"dir_edges={graph_spec.num_dir_edges}"
    )

    critic_kwargs = dict(
        d_model=args.critic_d_model,
        d_edge=args.critic_d_edge,
        num_layers=args.critic_num_layers,
        num_heads=args.critic_num_heads,
        dropout=args.critic_dropout,
        head_dropout=args.critic_head_dropout,
        update_edges=not args.no_update_edges,
        use_signed_mp=not args.no_signed_mp,
        num_probes=args.num_probes,
        sign_equivariant=not args.no_sign_equivariant,
        num_bins=args.num_bins,
        max_return=args.max_return,
        return_transform=args.return_transform,
    )
    critic = StrategyCriticEnsemble(
        graph_spec=graph_spec,
        num_critics=args.num_critics,
        **critic_kwargs,
    ).to(device)
    critic_params_count = sum(p.numel() for p in critic.parameters())
    print(
        f"GraphTransformerEnsemble M={args.num_critics} d_model={args.critic_d_model} "
        f"d_edge={args.critic_d_edge} L={args.critic_num_layers} H={args.critic_num_heads} "
        f"probes={args.num_probes} bins={args.num_bins} sign_eq={critic.critics[0].sign_equivariant} "
        f"rank_w={args.rank_loss_weight} lcb_beta={args.lcb_beta} total_params={critic_params_count}"
    )

    critic_optimizers = [
        torch.optim.AdamW(
            member.parameters(),
            lr=args.critic_lr,
            weight_decay=args.critic_weight_decay,
        )
        for member in critic.critics
    ]
    replay_buffer = PolicyReplayBuffer(capacity=args.buffer_size, param_dim=graph_spec.total_params)

    best_return = -float("inf")
    best_opt_return = -float("inf")
    best_opt_params = None
    best_eval_return = -float("inf")
    probes_initialized = False
    solved = False

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    with RolloutManager(num_rollout_workers=args.num_rollout_workers, env_id=args.env_id) as rollout_manager:
        total_iters = args.warmup_iters + args.iters
        for iter_num in tqdm(range(total_iters), desc="Training"):
            is_warmup = iter_num < args.warmup_iters
            if args.use_world_model_encoder and args.freeze_encoder_after_warmup and iter_num == args.warmup_iters:
                encoder_frozen = True
                print(f"[iter {iter_num}] Freezing WorldModel encoder for stationary critic targets.")

            # 1. Construct candidate policies for this iteration.
            n_total = args.num_policies
            num_elite = 0
            num_fresh_opt = 0
            policy_ret_loss = 0.0
            policy_reg_loss = 0.0
            policy_unc = 0.0

            if is_warmup or len(replay_buffer) < max(args.critic_batch_size, 8):
                candidate_params = make_random_policy_params(n_total, policy_kwargs)
                num_opt = 0
                num_rand = n_total
            else:
                num_rand = max(1, int(round(n_total * args.random_policy_frac)))
                num_opt = max(0, n_total - num_rand)
                num_elite = min(num_opt, int(round(n_total * args.elite_policy_frac)))
                num_fresh_opt = num_opt - num_elite

                init_parts = []
                if num_elite > 0:
                    top_params, _ = replay_buffer.top_k(min(args.elite_pool_size, len(replay_buffer)))
                    pick_idx = torch.randint(0, top_params.shape[0], (num_elite,))
                    elite_seeds = top_params[pick_idx].clone()
                    if args.elite_noise_std > 0.0:
                        elite_seeds = elite_seeds + torch.randn_like(elite_seeds) * args.elite_noise_std
                    init_parts.append(elite_seeds)
                if num_fresh_opt > 0:
                    init_parts.append(make_random_policy_params(num_fresh_opt, policy_kwargs))

                if init_parts:
                    opt_inits = torch.cat(init_parts, dim=0)
                    opt_params, policy_ret_loss, policy_reg_loss, policy_unc = optimize_policies_via_critic(
                        critic=critic,
                        init_params=opt_inits,
                        num_steps=args.num_policy_update_iters,
                        lr=args.policy_lr,
                        lcb_beta=args.lcb_beta,
                        weight_reg=args.policy_weight_reg,
                        trust_reg=args.policy_trust_reg,
                        grad_clip=args.policy_grad_clip,
                        device=device,
                        microbatch_size=args.critic_batch_size,
                    )
                else:
                    opt_params = torch.zeros(0, graph_spec.total_params)

                rand_params = make_random_policy_params(num_rand, policy_kwargs)
                candidate_params = torch.cat([opt_params, rand_params], dim=0)

            # 2. Evaluate EVERY distinct policy in the environment.
            encoder_cpu = None
            if world_model is not None:
                encoder_cpu = WorldModel(
                    obs_dim=obs_dim,
                    hidden_dim=args.world_model_hidden_dim,
                    compressed_dim=args.world_model_compressed_dim,
                    action_dim=1,
                )
                encoder_cpu.load_state_dict(world_model.state_dict())
                encoder_cpu.eval()

            need_obs_for_probes = (args.num_probes > 0) and (not probes_initialized) and (encoder_cpu is None)
            collect_trajs = need_obs_for_probes or (world_model is not None and not encoder_frozen)

            if encoder_cpu is None:
                trajectories, mean_returns, _ = rollout_manager.rollout_flat(
                    flat_params_cpu=candidate_params,
                    layer_dims=graph_spec.layer_dims,
                    activation=graph_spec.activation,
                    deterministic=args.deterministic_rollouts,
                    episodes_per_policy=args.episodes_per_policy,
                    base_seed=args.seed * 10000 + iter_num * 1000,
                    collect_trajectories=collect_trajs,
                    shared_env_seeds=not args.no_shared_eval_seeds,
                    action_temperature=args.action_temperature,
                )
            else:
                policies = build_policies_from_flat(
                    candidate_params,
                    policy_kwargs,
                    encoder_model=encoder_cpu,
                    deterministic=args.deterministic_rollouts,
                )
                trajectories, mean_returns, _ = rollout_manager.rollout(
                    policies=policies,
                    episodes_per_policy=args.episodes_per_policy,
                    base_seed=args.seed * 10000 + iter_num * 1000,
                    collect_trajectories=collect_trajs,
                    shared_env_seeds=not args.no_shared_eval_seeds,
                )
            returns_tensor = torch.tensor(mean_returns, dtype=torch.float32)

            # Seed learnable probing states from real visited environment observations on first rollout.
            if need_obs_for_probes and trajectories:
                all_obs = torch.cat([t["obs"] for t in trajectories], dim=0)
                critic.init_probing_states_from_obs(all_obs, noise_std=0.02)
                probes_initialized = True

            # Track overall best rollout and strictly critic-optimized best policy separately.
            iter_best_ret = float(returns_tensor.max().item())
            if iter_best_ret > best_return:
                best_return = iter_best_ret

            iter_best_opt_ret = -float("inf")
            if num_opt > 0:
                opt_returns = returns_tensor[:num_opt]
                opt_best_idx = int(torch.argmax(opt_returns).item())
                iter_best_opt_ret = float(opt_returns[opt_best_idx].item())
                if iter_best_opt_ret > best_opt_return:
                    best_opt_return = iter_best_opt_ret
                    best_opt_params = candidate_params[opt_best_idx].clone()

            # 3. Measure out-of-sample critic accuracy BEFORE fitting on this batch.
            oos_corr = float("nan")
            oos_std = float("nan")
            if not is_warmup and len(replay_buffer) > 0:
                critic.eval()
                with torch.no_grad():
                    m_list, s_list = [], []
                    for s in range(0, candidate_params.shape[0], args.critic_batch_size):
                        p_mb = candidate_params[s : s + args.critic_batch_size].to(device)
                        pm, ps = critic.forward_mean_std(p_mb)
                        m_list.append(pm.cpu())
                        s_list.append(ps.cpu())
                    oos_mean = torch.cat(m_list, dim=0)
                    oos_std_t = torch.cat(s_list, dim=0)
                    oos_corr = pearson_corr(oos_mean, critic.transform_return(returns_tensor))
                    oos_std = float(oos_std_t.mean().item())
                critic.train()

            # 4. Store new (policy_params, mean_return) evaluations in replay buffer.
            replay_buffer.add_batch(candidate_params, returns_tensor)

            # 5. Train each critic ensemble member on independent shuffled minibatches.
            critic.set_return_stats_from_raw(replay_buffer.returns[: len(replay_buffer)])
            critic.train()
            critic_losses = []
            rank_losses = []
            for member, member_opt in zip(critic.critics, critic_optimizers):
                updates_done = 0
                while updates_done < args.critic_updates_per_iter:
                    for p_mb, r_mb in replay_buffer.iter_minibatches(
                        batch_size=args.critic_batch_size,
                        device=device,
                        max_samples=args.critic_max_samples_per_iter,
                    ):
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

                        critic_losses.append(metrics["total_loss"])
                        rank_losses.append(metrics["rank_loss"])
                        updates_done += 1
                        if updates_done >= args.critic_updates_per_iter:
                            break

            # 6. Optional WorldModel training (only when enabled and not frozen).
            wm_loss_avg = None
            if world_model is not None and not encoder_frozen and trajectories:
                batch = create_batch(trajectories, shuffle=True)
                wm_losses = []
                for _ in range(args.world_model_sgd_iters):
                    batch = shuffle_batch(batch)
                    for mb in create_minibatches(batch, args.world_model_minibatch_size, device=device):
                        pred_next_obs, pred_reward, pred_done = world_model(mb["obs"], mb["action"])
                        obs_loss = F.mse_loss(pred_next_obs, mb["next_obs"])
                        reward_loss = F.mse_loss(pred_reward, mb["reward"])
                        pred_done_clamped = pred_done.clamp(1e-6, 1.0 - 1e-6)
                        done_loss = F.binary_cross_entropy(pred_done_clamped, mb["terminated"])
                        wm_loss = obs_loss + reward_loss + done_loss
                        world_model_optimizer.zero_grad()
                        wm_loss.backward()
                        world_model_optimizer.step()
                        wm_losses.append(float(wm_loss.detach().item()))
                wm_loss_avg = sum(wm_losses) / max(1, len(wm_losses))

            # Log concise metrics separating elite-opt, fresh-opt, and random baselines.
            elite_mean = float(returns_tensor[:num_elite].mean().item()) if num_elite > 0 else float("nan")
            fresh_mean = (
                float(returns_tensor[num_elite:num_opt].mean().item()) if num_fresh_opt > 0 else float("nan")
            )
            rand_mean = float(returns_tensor[num_opt:].mean().item()) if num_rand > 0 else float("nan")
            param_max = float(candidate_params.abs().max().item())
            critic_loss_avg = sum(critic_losses) / max(1, len(critic_losses))
            rank_loss_avg = sum(rank_losses) / max(1, len(rank_losses))
            msg = (
                f"[iter {iter_num:03d}] mean={float(returns_tensor.mean()):6.1f} "
                f"elite={elite_mean:6.1f} fresh={fresh_mean:6.1f} rand={rand_mean:5.1f} "
                f"best_opt={best_opt_return if best_opt_params is not None else 0.0:5.1f} | "
                f"c_loss={critic_loss_avg:.3f} r_loss={rank_loss_avg:.3f} "
                f"oos_r={oos_corr:+.3f} unc={oos_std:.3f} | p_max={param_max:.2f} buf={len(replay_buffer)}"
            )
            if num_opt > 0:
                msg += f" | pi_lcb={-policy_ret_loss:.2f} pi_unc={policy_unc:.3f}"
            if wm_loss_avg is not None:
                msg += f" | wm={wm_loss_avg:.4f}"
            print(msg, flush=True)

            # 7. Unbiased evaluation strictly of critic-optimized policies (never warmup draws).
            should_eval = (not is_warmup) and (best_opt_params is not None) and (
                ((iter_num + 1) % args.eval_every == 0)
                or (iter_best_opt_ret >= args.solve_return)
                or (iter_num == total_iters - 1)
            )
            if should_eval:
                eval_mean, eval_std, _ = evaluate_policy(
                    rollout_manager=rollout_manager,
                    flat_params=best_opt_params,
                    template_kwargs=policy_kwargs,
                    episodes=args.eval_episodes,
                    encoder_model=encoder_cpu,
                    deterministic=args.deterministic_rollouts,
                    base_seed=args.seed * 100000 + iter_num * 500,
                    action_temperature=args.action_temperature,
                )
                print(
                    f"  -> EVAL best_opt ({args.eval_episodes} eps, "
                    f"{'det' if args.deterministic_rollouts else 'stoch'}): "
                    f"mean={eval_mean:.2f} std={eval_std:.2f}",
                    flush=True,
                )
                if eval_mean > best_eval_return:
                    best_eval_return = eval_mean
                    if args.save_dir:
                        ckpt = {
                            "policy_kwargs": policy_kwargs,
                            "critic_kwargs": critic_kwargs,
                            "num_critics": args.num_critics,
                            "best_policy_params": best_opt_params,
                            "best_eval_return": best_eval_return,
                            "critic_state_dict": critic.state_dict(),
                            "args": vars(args),
                        }
                        torch.save(ckpt, os.path.join(args.save_dir, "best_checkpoint.pt"))
                if eval_mean >= args.solve_return:
                    solved = True
                    print(
                        f"SOLVED {args.env_id}! Critic-optimized mean return {eval_mean:.2f} >= {args.solve_return:.1f} "
                        f"over {args.eval_episodes} episodes.",
                        flush=True,
                    )
                    if args.stop_when_solved:
                        break

    print(
        f"Finished. Best overall: {best_return:.1f} | Best critic-opt: "
        f"{best_opt_return if best_opt_params is not None else 0.0:.1f} | "
        f"Best eval mean: {best_eval_return:.2f} | Solved: {solved}"
    )


if __name__ == "__main__":
    train()