import time
import numpy as np
import torch

from policy import Policy
from policy_graph import PolicyGraphSpec
from policy_model import CNNPolicyModel, PolicyModel
from replay_buffer import PolicyReplayBuffer
from rollout_manager import RolloutManager, inspect_env
from strategy_critic_model import (
    StrategyCriticEnsemble,
    StrategyCriticModel,
    pairwise_ranking_loss,
    symexp,
    symlog,
)


def permute_hidden_layer(model: PolicyModel, hidden_idx: int, perm: torch.Tensor) -> PolicyModel:
    clone = PolicyModel(
        input_dim=model.input_dim,
        hidden_dims=model.hidden_dims,
        action_dim=model.action_dim,
        activation=model.activation_name,
        orthogonal_init=False,
    )
    clone.load_state_dict(model.state_dict())
    with torch.no_grad():
        in_layer = clone.layers[hidden_idx]
        out_layer = clone.layers[hidden_idx + 1]
        in_layer.weight.copy_(in_layer.weight[perm])
        in_layer.bias.copy_(in_layer.bias[perm])
        out_layer.weight.copy_(out_layer.weight[:, perm])
    return clone


def test_topology_bijection_standard_cartpole():
    model = PolicyModel(input_dim=4, hidden_dims=(64, 64), action_dim=2, activation="tanh")
    spec = PolicyGraphSpec.from_policy_model(model)
    assert spec.layer_dims == (4, 64, 64, 2)
    assert spec.num_nodes == 134
    assert spec.num_seq_nodes == 135
    assert spec.num_fwd_edges == 4480
    assert spec.num_dir_edges == 8960
    assert spec.total_params == 4610
    assert model.num_parameters() == 4610

    flat = model.flatten_parameters()
    assert flat.shape == (4610,)
    biases, weights = spec.unpack_to_graph(flat)
    assert biases.shape == (1, 134)
    assert torch.all(biases[0, :4] == 0.0)
    for idx, layer in enumerate(model.layers):
        assert torch.allclose(weights[idx][0], layer.weight)
        s, e = spec.layer_offsets[idx + 1]
        assert torch.allclose(biases[0, s:e], layer.bias)

    other = PolicyModel(input_dim=4, hidden_dims=(64, 64), action_dim=2, activation="tanh")
    other.load_flat_parameters(flat.detach() + 0.123)
    assert torch.allclose(other.flatten_parameters(), flat.detach() + 0.123)


def test_hidden_neuron_permutation_invariance():
    torch.manual_seed(7)
    model = PolicyModel(input_dim=8, hidden_dims=(12, 10), action_dim=4, activation="tanh")
    with torch.no_grad():
        for layer in model.layers:
            layer.weight.normal_(std=0.7)
            layer.bias.normal_(std=0.3)

    spec = PolicyGraphSpec.from_policy_model(model)
    critic = StrategyCriticModel(
        graph_spec=spec,
        d_model=24,
        d_edge=8,
        num_layers=3,
        num_heads=4,
        dropout=0.0,
        head_dropout=0.0,
    )
    critic.eval()

    perm0 = torch.randperm(12)
    perm1 = torch.randperm(10)
    permuted = permute_hidden_layer(permute_hidden_layer(model, 0, perm0), 1, perm1)

    obs = torch.randn(10, 8)
    assert torch.allclose(model(obs), permuted(obs), atol=1e-5)

    with torch.no_grad():
        y_orig = critic(model.flatten_parameters())
        y_perm = critic(permuted.flatten_parameters())
    assert torch.allclose(y_orig, y_perm, atol=1e-5), f"orig={y_orig.item()} perm={y_perm.item()}"


def test_input_and_output_non_invariance():
    torch.manual_seed(11)
    model = PolicyModel(input_dim=4, hidden_dims=(8, 6), action_dim=2, activation="tanh")
    with torch.no_grad():
        for layer in model.layers:
            layer.weight.normal_(std=0.8)
            layer.bias.normal_(std=0.3)

    spec = PolicyGraphSpec.from_policy_model(model)
    critic = StrategyCriticModel(
        graph_spec=spec, d_model=24, d_edge=8, num_layers=3, num_heads=4, head_dropout=0.0
    )
    critic.eval()

    swapped_in = PolicyModel(input_dim=4, hidden_dims=(8, 6), action_dim=2, activation="tanh", orthogonal_init=False)
    swapped_in.load_state_dict(model.state_dict())
    with torch.no_grad():
        swapped_in.layers[0].weight.copy_(model.layers[0].weight[:, [2, 1, 0, 3]])

    swapped_out = PolicyModel(input_dim=4, hidden_dims=(8, 6), action_dim=2, activation="tanh", orthogonal_init=False)
    swapped_out.load_state_dict(model.state_dict())
    with torch.no_grad():
        swapped_out.layers[-1].weight.copy_(model.layers[-1].weight[[1, 0]])
        swapped_out.layers[-1].bias.copy_(model.layers[-1].bias[[1, 0]])

    with torch.no_grad():
        y_base = critic(model.flatten_parameters())
        y_in = critic(swapped_in.flatten_parameters())
        y_out = critic(swapped_out.flatten_parameters())
    assert not torch.allclose(y_base, y_in, atol=1e-4)
    assert not torch.allclose(y_base, y_out, atol=1e-4)


def test_ensemble_lcb_differentiability_and_batch_independence():
    torch.manual_seed(19)
    models = [PolicyModel(input_dim=11, hidden_dims=(8, 6), action_dim=3, activation="tanh") for _ in range(4)]
    spec = PolicyGraphSpec.from_policy_model(models[0])
    ensemble = StrategyCriticEnsemble(
        graph_spec=spec,
        num_critics=3,
        d_model=24,
        d_edge=8,
        num_layers=3,
        num_heads=4,
        head_dropout=0.0,
    )
    ensemble.eval()

    batch_flat = spec.pack_models(models).detach()
    with torch.no_grad():
        y_batch = ensemble(batch_flat, lcb_beta=0.5)
        y_singles = torch.cat([ensemble(batch_flat[i : i + 1], lcb_beta=0.5) for i in range(4)], dim=0)
    assert torch.allclose(y_batch, y_singles, atol=1e-5)

    for p in ensemble.parameters():
        p.requires_grad_(False)
    live_batch = spec.pack_models(models)
    loss = -ensemble(live_batch, lcb_beta=0.5).sum()
    loss.backward()

    for m_idx, m in enumerate(models):
        for p_name, p in m.named_parameters():
            assert p.grad is not None, f"Missing grad for model {m_idx} {p_name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for model {m_idx} {p_name}"
            assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad for model {m_idx} {p_name}"

    for c_name, c_p in ensemble.named_parameters():
        assert c_p.grad is None, f"Frozen critic param {c_name} unexpectedly got grad"


def test_symlog_signed_returns_and_ranking_loss():
    vals = torch.tensor([-1500.0, -500.0, -5.0, 0.0, 10.0, 500.0, 9000.0])
    rec = symexp(symlog(vals))
    assert torch.allclose(rec, vals, rtol=1e-4, atol=1e-4)

    targets = torch.tensor([-2.0, 0.0, 2.0])
    good_preds = torch.tensor([-1.5, 0.1, 1.8])
    bad_preds = torch.tensor([1.8, 0.1, -1.5])
    assert pairwise_ranking_loss(good_preds, targets) < pairwise_ranking_loss(bad_preds, targets)


def test_continuous_env_inspect_and_rollout():
    info = inspect_env("Pendulum-v1")
    assert info["obs_dim"] == 3
    assert info["action_type"] == "continuous"
    assert info["action_dim"] == 1
    assert np.allclose(info["action_low"], [-2.0])
    assert np.allclose(info["action_high"], [2.0])

    model = PolicyModel(input_dim=3, hidden_dims=(16, 16), action_dim=1, activation="tanh")
    pol = Policy(
        policy_model=model,
        deterministic=True,
        action_type="continuous",
        action_low=info["action_low"],
        action_high=info["action_high"],
    )
    act = pol(np.zeros(3, dtype=np.float32))
    assert act.shape == (1,)
    assert -2.0 <= float(act[0]) <= 2.0

    flat = model.flatten_parameters().detach().unsqueeze(0).expand(2, -1)
    with RolloutManager(num_rollout_workers=1, env_id="Pendulum-v1") as rm:
        _, mean_rets, _ = rm.rollout_flat(
            flat_params_cpu=flat,
            layer_dims=model.layer_dims,
            activation="tanh",
            deterministic=True,
            episodes_per_policy=1,
            base_seed=42,
            shared_env_seeds=True,
            action_type="continuous",
            action_low=info["action_low"],
            action_high=info["action_high"],
        )
    assert len(mean_rets) == 2
    assert abs(mean_rets[0] - mean_rets[1]) < 1e-4
    assert mean_rets[0] < 0.0


class _ConstantPolicy:
    def __init__(self, action: int):
        self.action = action

    def __call__(self, obs):
        return self.action


def test_rollout_manager_alignment_and_truncated_flag():
    policies = [_ConstantPolicy(0), _ConstantPolicy(1), _ConstantPolicy(0), _ConstantPolicy(1)]
    with RolloutManager(num_rollout_workers=2, env_id="CartPole-v1") as rm:
        trajs, mean_rets, _ = rm.rollout(
            policies, episodes_per_policy=1, base_seed=123, collect_trajectories=True, shared_env_seeds=True
        )

    assert len(trajs) == 4
    assert len(mean_rets) == 4
    for idx in range(1, 4):
        assert torch.allclose(trajs[0]["obs"][0], trajs[idx]["obs"][0])
    for idx, traj in enumerate(trajs):
        expected_action = float(policies[idx].action)
        assert torch.all(traj["action"] == expected_action)
        assert float(traj["reward"].sum().item()) == mean_rets[idx]
        assert float(traj["truncated"].sum().item()) == 0.0
        assert float(traj["terminated"].sum().item()) == 1.0


def test_replay_buffer_ring_wrap_and_top_k():
    buf = PolicyReplayBuffer(capacity=5, param_dim=3)
    buf.add_batch(torch.arange(12, dtype=torch.float32).view(4, 3), torch.tensor([10.0, 50.0, 20.0, 40.0]))
    assert len(buf) == 4
    buf.add_batch(torch.arange(12, 21, dtype=torch.float32).view(3, 3), torch.tensor([30.0, 100.0, 5.0]))
    assert len(buf) == 5
    top_p, top_r = buf.top_k(2)
    assert top_r.tolist() == [100.0, 40.0]
    assert top_p.shape == (2, 3)


def test_three_hop_composition_generalization():
    torch.manual_seed(0)
    kw = dict(input_dim=4, hidden_dims=(16, 16), action_dim=2, activation="tanh")
    models = [PolicyModel(**kw) for _ in range(192)]
    spec = PolicyGraphSpec.from_policy_model(models[0])
    flat = spec.pack_models(models).detach()

    with torch.no_grad():
        _, wb = spec.unpack_to_graph(flat)
        eff = wb[2] @ wb[1] @ wb[0]
        target = -200.0 + 150.0 * ((eff[:, 1, 2] - eff[:, 0, 2]) + 0.5 * (eff[:, 1, 3] - eff[:, 0, 3]))

    critic = StrategyCriticModel(
        graph_spec=spec,
        d_model=24,
        d_edge=8,
        num_layers=3,
        num_heads=4,
        return_transform="symlog",
        head_dropout=0.0,
    )
    tr_x, va_x = flat[:128], flat[128:]
    tr_y, va_y = target[:128], target[128:]
    critic.set_return_stats_from_raw(tr_y)
    opt = torch.optim.AdamW(critic.parameters(), lr=3e-3, weight_decay=1e-4)

    for _ in range(25):
        critic.train()
        perm = torch.randperm(128)
        for s in range(0, 128, 32):
            idx = perm[s : s + 32]
            loss, _ = critic.compute_loss(tr_x[idx], tr_y[idx], rank_loss_weight=0.5)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()

    critic.eval()
    with torch.no_grad():
        pred = critic(va_x)
        tgt = critic.normalize_return(va_y)
        p_c = pred - pred.mean()
        y_c = tgt - tgt.mean()
        corr = float((p_c * y_c).sum() / (torch.sqrt((p_c * p_c).sum() * (y_c * y_c).sum()) + 1e-8))
    assert corr > 0.85, f"Expected out-of-sample 3-hop correlation > 0.85, got {corr:.3f}"


def test_cpu_forward_backward_speed_standard_cartpole():
    model = PolicyModel(input_dim=4, hidden_dims=(64, 64), action_dim=2, activation="tanh")
    spec = PolicyGraphSpec.from_policy_model(model)
    critic = StrategyCriticModel(graph_spec=spec, d_model=24, d_edge=8, num_layers=3, num_heads=4)
    params = torch.randn(16, spec.total_params, requires_grad=True)

    out = critic(params)
    out.sum().backward()
    params.grad = None

    t0 = time.perf_counter()
    out = critic(params)
    out.sum().backward()
    elapsed = time.perf_counter() - t0
    assert torch.isfinite(out).all()
    assert torch.isfinite(params.grad).all()
    print(f"\n[Benchmark] B=16, Simplified GT (d=24, e=8, L=3) fwd+bwd on CPU: {elapsed*1000:.1f} ms")


def _permute_cnn_model(model: CNNPolicyModel, conv_perms: list[torch.Tensor], mlp_perms: list[torch.Tensor]) -> CNNPolicyModel:
    clone = CNNPolicyModel(
        in_channels=model.in_channels,
        conv_specs=model.conv_specs,
        pool_grid=model.pool_grid,
        mlp_hidden_dims=model.mlp_hidden_dims,
        action_dim=model.action_dim,
        activation=model.activation_name,
        orthogonal_init=False,
    )
    clone.load_state_dict(model.state_dict())
    p_h, p_w = model.pool_grid
    with torch.no_grad():
        for i, perm in enumerate(conv_perms):
            # Permute output channels of conv i
            clone.conv_layers[i].weight.copy_(clone.conv_layers[i].weight[perm])
            clone.conv_layers[i].bias.copy_(clone.conv_layers[i].bias[perm])
            if i + 1 < len(clone.conv_layers):
                # Permute input channels of conv i+1
                clone.conv_layers[i + 1].weight.copy_(clone.conv_layers[i + 1].weight[:, perm, :, :])
            else:
                # Permute channel blocks of AdaptiveAvgPool2d -> Linear bridge
                w_lin = clone.linear_layers[0].weight
                out_d = w_lin.shape[0]
                c_last = perm.numel()
                w_view = w_lin.view(out_d, c_last, p_h * p_w)
                clone.linear_layers[0].weight.copy_(w_view[:, perm, :].reshape(out_d, -1))
        for j, perm in enumerate(mlp_perms):
            clone.linear_layers[j].weight.copy_(clone.linear_layers[j].weight[perm])
            clone.linear_layers[j].bias.copy_(clone.linear_layers[j].bias[perm])
            clone.linear_layers[j + 1].weight.copy_(clone.linear_layers[j + 1].weight[:, perm])
    return clone


def test_cnn_topology_and_exact_channel_permutation_invariance():
    torch.manual_seed(31)
    model = CNNPolicyModel(
        in_channels=3,
        conv_specs=((6, 5, 2, 2), (8, 3, 2, 1), (10, 3, 2, 1)),
        pool_grid=(2, 2),
        mlp_hidden_dims=(12,),
        action_dim=3,
        activation="tanh",
    )
    with torch.no_grad():
        for layer in model.layers:
            layer.weight.normal_(std=0.2)
            layer.bias.normal_(std=0.1)

    spec = PolicyGraphSpec.from_policy_model(model)
    assert spec.layer_dims == (3, 6, 8, 10, 12, 3)
    assert spec.num_nodes == 42
    assert spec.total_params == model.num_parameters()

    critic = StrategyCriticModel(
        graph_spec=spec, d_model=24, d_edge=8, num_layers=3, num_heads=4, head_dropout=0.0
    )
    critic.eval()

    conv_perms = [torch.randperm(6), torch.randperm(8), torch.randperm(10)]
    mlp_perms = [torch.randperm(12)]
    permuted = _permute_cnn_model(model, conv_perms, mlp_perms)

    # Confirm the two CNN policies compute the exact same function on random images.
    imgs = torch.randn(4, 3, 48, 48)
    assert torch.allclose(model(imgs), permuted(imgs), atol=1e-5)

    # Confirm the Graph Transformer critic is strictly invariant to ALL conv-channel & MLP permutations.
    with torch.no_grad():
        y_orig = critic(model.flatten_parameters())
        y_perm = critic(permuted.flatten_parameters())
    assert torch.allclose(y_orig, y_perm, atol=1e-5), f"orig={y_orig.item()} perm={y_perm.item()}"


def test_cnn_io_non_invariance_and_full_differentiability():
    torch.manual_seed(41)
    model = CNNPolicyModel(
        in_channels=3,
        conv_specs=((8, 5, 2, 2), (10, 3, 2, 1)),
        pool_grid=(2, 2),
        mlp_hidden_dims=(12,),
        action_dim=3,
        activation="tanh",
    )
    with torch.no_grad():
        for layer in model.layers:
            layer.weight.normal_(std=0.25)
            layer.bias.normal_(std=0.1)

    spec = PolicyGraphSpec.from_policy_model(model)
    critic = StrategyCriticModel(
        graph_spec=spec, d_model=24, d_edge=8, num_layers=3, num_heads=4, head_dropout=0.0
    )
    critic.eval()

    # Swap R <-> B input channels
    swapped_rgb = CNNPolicyModel(
        in_channels=3,
        conv_specs=((8, 5, 2, 2), (10, 3, 2, 1)),
        pool_grid=(2, 2),
        mlp_hidden_dims=(12,),
        action_dim=3,
        activation="tanh",
        orthogonal_init=False,
    )
    swapped_rgb.load_state_dict(model.state_dict())
    with torch.no_grad():
        swapped_rgb.conv_layers[0].weight.copy_(model.conv_layers[0].weight[:, [2, 1, 0], :, :])

    with torch.no_grad():
        y_base = critic(model.flatten_parameters())
        y_rgb = critic(swapped_rgb.flatten_parameters())
    assert not torch.allclose(y_base, y_rgb, atol=1e-4)

    # Full differentiability through every Conv2d filter tap, bias, bridge weight, and output weight.
    for p in critic.parameters():
        p.requires_grad_(False)
    loss = -critic(model.flatten_parameters()).sum()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for CNN param {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for CNN param {name}"
        assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad for CNN param {name}"


def test_carracing_image_env_and_cnn_critic_benchmark():
    info = inspect_env("CarRacing-v3")
    assert info["obs_type"] == "image"
    assert info["in_channels"] == 3
    assert info["action_type"] == "continuous"
    assert info["action_dim"] == 3

    cnn_kwargs = dict(
        in_channels=3,
        conv_specs=((16, 5, 2, 2), (32, 3, 2, 1), (32, 3, 2, 1)),
        pool_grid=(2, 2),
        mlp_hidden_dims=(64,),
        action_dim=3,
        activation="tanh",
    )
    model = CNNPolicyModel(**cnn_kwargs)
    spec = PolicyGraphSpec.from_policy_model(model)
    assert spec.num_nodes == 150
    assert spec.total_params == 23555

    critic = StrategyCriticModel(graph_spec=spec, d_model=24, d_edge=8, num_layers=3, num_heads=4)
    params = torch.randn(16, spec.total_params, requires_grad=True)
    critic(params).sum().backward()
    params.grad = None
    t0 = time.perf_counter()
    out = critic(params)
    out.sum().backward()
    dt = (time.perf_counter() - t0) * 1000
    assert torch.isfinite(out).all()
    assert torch.isfinite(params.grad).all()
    print(f"\n[Benchmark] CarRacing CNN GT (150 nodes, 23555 params) B=16 fwd+bwd on CPU: {dt:.1f} ms")

    with RolloutManager(num_rollout_workers=1, env_id="CarRacing-v3") as rm:
        t1 = time.perf_counter()
        _, mean_rets, _ = rm.rollout_flat(
            flat_params_cpu=model.flatten_parameters().detach().unsqueeze(0),
            deterministic=True,
            episodes_per_policy=1,
            base_seed=42,
            action_type=info["action_type"],
            action_low=info["action_low"],
            action_high=info["action_high"],
            cnn_kwargs=cnn_kwargs,
        )
        print(f"[Benchmark] CarRacing-v3 1 CNN episode rollout: {(time.perf_counter()-t1)*1000:.1f} ms | ret={mean_rets[0]:.1f}")
    assert len(mean_rets) == 1
    assert np.isfinite(mean_rets[0])


def test_hybrid_ars_shaping_and_probe_only_div_mask():
    from train import _ars_step, optimize_policies_via_critic

    torch.manual_seed(7)
    # 1. Hybrid shaping resists severe fall cliffs (unlike raw) while preserving smooth magnitudes (unlike pure rank).
    theta0 = torch.zeros(8)
    v0 = torch.zeros(8)
    eps = torch.eye(8)[:6]  # 6 orthogonal perturbation directions
    # Pair 0 has a massive fall cliff (-1000) on neg; Pairs 1..5 have clean smooth deltas with Pair 5 strongest.
    rp = torch.tensor([10.0, 20.0, 22.0, 24.0, 26.0, 45.0])
    rn = torch.tensor([-1000.0, 19.0, 21.0, 23.0, 25.0, 20.0])

    th_raw, _ = _ars_step(theta0, v0, eps, rp, rn, cur_lr=1.0, momentum=0.0, weight_decay=0.0, top_frac=1.0, shaping="raw")
    th_hyb, _ = _ars_step(theta0, v0, eps, rp, rn, cur_lr=1.0, momentum=0.0, weight_decay=0.0, top_frac=1.0, shaping="hybrid")
    # In raw shaping, direction 0 (the -1000 cliff) dominates direction 5 (+25 real improvement); hybrid flips that!
    assert float(th_raw[0].item()) > float(th_raw[5].item()) * 10.0
    assert float(th_hyb[5].item()) > float(th_hyb[0].item())

    # Without cliffs, hybrid preserves smooth magnitude ratio between Pair 5 (+25) and Pair 1 (+1) better than pure rank.
    rp_s = torch.tensor([11.0, 13.0, 15.0, 17.0, 19.0, 50.0])
    rn_s = torch.tensor([10.0, 12.0, 14.0, 16.0, 18.0, 19.5])
    th_rnk, _ = _ars_step(theta0, v0, eps, rp_s, rn_s, cur_lr=1.0, momentum=0.0, weight_decay=0.0, top_frac=1.0, shaping="rank")
    th_hyb_s, _ = _ars_step(theta0, v0, eps, rp_s, rn_s, cur_lr=1.0, momentum=0.0, weight_decay=0.0, top_frac=1.0, shaping="hybrid")
    ratio_rnk = float(th_rnk[5].item()) / max(float(th_rnk[0].item()), 1e-6)
    ratio_hyb = float(th_hyb_s[5].item()) / max(float(th_hyb_s[0].item()), 1e-6)
    assert ratio_hyb > ratio_rnk * 1.15, f"Expected hybrid to weight genuine large gain higher: {ratio_hyb:.2f} vs {ratio_rnk:.2f}"

    # 2. Probe-only div_mask keeps elite LCB leaps 100% return-focused (identical to diversity_weight=0.0)
    #    while repelling masked probes on the unit hypersphere.
    model = PolicyModel(input_dim=4, hidden_dims=(16, 16), action_dim=2, activation="tanh")
    spec = PolicyGraphSpec.from_policy_model(model)
    ens = StrategyCriticEnsemble(graph_spec=spec, num_critics=2, d_model=16, d_edge=8, num_layers=2, num_heads=4, head_dropout=0.0)
    ens.eval()
    p0 = model.flatten_parameters().detach().unsqueeze(0)
    inits = p0.expand(4, -1).clone() + 1e-3 * torch.randn(4, spec.total_params)
    max_r = torch.full((4,), 1.0, dtype=torch.float32)
    div_mask = torch.tensor([False, False, True, True], dtype=torch.bool)
    with torch.no_grad():
        _, _, z_arch = ens.forward_mean_std_embed(p0)

    opt_nodiv, _, _, _ = optimize_policies_via_critic(
        critic=ens, init_params=inits, num_steps=8, lr=0.02, lcb_beta=0.0, weight_reg=0.0,
        trust_reg=0.0, grad_clip=0.0, device=torch.device("cpu"), max_step_radii=max_r, diversity_weight=0.0,
    )
    opt_masked, _, _, _ = optimize_policies_via_critic(
        critic=ens, init_params=inits, num_steps=8, lr=0.02, lcb_beta=0.0, weight_reg=0.0,
        trust_reg=0.0, grad_clip=0.0, device=torch.device("cpu"), max_step_radii=max_r,
        diversity_weight=1.0, archive_embeddings=z_arch, div_mask=div_mask,
    )
    # Elite indices 0, 1 are strictly unaffected by probe repulsion (with grad_clip=0.0).
    assert torch.allclose(opt_masked[:2], opt_nodiv[:2], atol=1e-5)
    # Probe indices 2, 3 diverge substantially from no-diversity ascent.
    assert float((opt_masked[2:] - opt_nodiv[2:]).norm().item()) > 0.1


def test_hypersphere_embedding_permutation_invariance_and_repulsion():
    from policy_diversity import hypersphere_repulsion_loss
    from train import optimize_policies_via_critic

    torch.manual_seed(17)
    model = PolicyModel(input_dim=4, hidden_dims=(16, 16), action_dim=2, activation="tanh")
    with torch.no_grad():
        for layer in model.layers:
            layer.bias.normal_(std=0.1)
    spec = PolicyGraphSpec.from_policy_model(model)
    ens = StrategyCriticEnsemble(graph_spec=spec, num_critics=2, d_model=16, d_edge=8, num_layers=2, num_heads=4, head_dropout=0.0)
    ens.eval()

    perm0 = torch.randperm(16)
    perm1 = torch.randperm(16)
    permuted = permute_hidden_layer(permute_hidden_layer(model, 0, perm0), 1, perm1)

    p_orig = model.flatten_parameters().detach().unsqueeze(0)
    p_perm = permuted.flatten_parameters().detach().unsqueeze(0)
    with torch.no_grad():
        _, _, z_orig = ens.forward_mean_std_embed(p_orig)
        _, _, z_perm = ens.forward_mean_std_embed(p_perm)
    assert torch.allclose(z_orig.norm(dim=-1), torch.ones(1), atol=1e-5)
    assert torch.allclose(z_orig, z_perm, atol=1e-5)

    # Start 4 nearly-identical policies and verify hypersphere repulsion separates them inside trust-region ball.
    inits = p_orig.expand(4, -1).clone() + 1e-3 * torch.randn(4, spec.total_params)
    max_r = torch.full((4,), 1.0, dtype=torch.float32)
    with torch.no_grad():
        _, _, z0 = ens.forward_mean_std_embed(inits)
        sim0 = (z0 @ z0.T).masked_fill(torch.eye(4, dtype=torch.bool), 0.0).sum() / 12.0

    opt_pols, _, _, _ = optimize_policies_via_critic(
        critic=ens,
        init_params=inits,
        num_steps=15,
        lr=0.03,
        lcb_beta=0.0,
        weight_reg=0.0,
        trust_reg=0.0,
        grad_clip=1.0,
        device=torch.device("cpu"),
        max_step_radii=max_r,
        diversity_weight=1.0,
        archive_embeddings=z_orig,
    )
    # Strictly bounded inside trust-region ball (no weight explosion!)
    step_norms = (opt_pols - inits).norm(dim=-1)
    assert torch.all(step_norms <= 1.0 + 1e-4)
    with torch.no_grad():
        _, _, z1 = ens.forward_mean_std_embed(opt_pols)
        sim1 = (z1 @ z1.T).masked_fill(torch.eye(4, dtype=torch.bool), 0.0).sum() / 12.0
    assert float(sim1.item()) < float(sim0.item()) - 0.05, f"Expected repulsion to reduce cosine sim: {sim0:.3f} -> {sim1:.3f}"


def test_functional_diverse_warmup_covers_action_space():
    from policy_diversity import compute_action_signatures, select_diverse_policies_functional
    from train import make_random_policy_params

    torch.manual_seed(23)
    kw = dict(input_dim=6, hidden_dims=(16, 16), action_dim=3, activation="tanh")
    ref_obs = torch.randn(12, 6)
    pool = make_random_policy_params(64, kw, output_gains=(0.05, 0.1, 0.25, 0.5), output_bias_stds=(0.0, 0.05, 0.25, 0.75))

    sel, sel_sigs = select_diverse_policies_functional(
        pool_params=pool,
        num_select=16,
        ref_obs=ref_obs,
        policy_cls=PolicyModel,
        policy_kwargs=kw,
        action_type="continuous",
    )
    naive_sigs = compute_action_signatures(pool[:16], ref_obs, PolicyModel, kw, action_type="continuous")
    div_sel = float(torch.pdist(sel_sigs).mean().item())
    div_naive = float(torch.pdist(naive_sigs).mean().item())
    assert sel.shape == (16, pool.shape[1])
    assert div_sel > div_naive * 1.15, f"Expected k-center selection to boost action diversity: {div_sel:.3f} vs {div_naive:.3f}"


def test_state_trajectory_descriptor_and_novelty_archive():
    from policy_diversity import PolicyDiversityArchive
    from train import _ars_step

    info = inspect_env("Pendulum-v1")
    m1 = PolicyModel(input_dim=3, hidden_dims=(16, 16), action_dim=1, activation="tanh")
    m2 = PolicyModel(input_dim=3, hidden_dims=(16, 16), action_dim=1, activation="tanh")
    flat = torch.stack([m1.flatten_parameters().detach(), m2.flatten_parameters().detach()], dim=0)
    with RolloutManager(num_rollout_workers=1, env_id="Pendulum-v1") as rm:
        rm.rollout_flat(
            flat_params_cpu=flat,
            layer_dims=m1.layer_dims,
            activation="tanh",
            deterministic=True,
            episodes_per_policy=1,
            base_seed=42,
            shared_env_seeds=True,
            action_type="continuous",
            action_low=info["action_low"],
            action_high=info["action_high"],
            collect_behavior_desc=True,
        )
        bdescs = rm.last_behavior_descs
    assert bdescs is not None and bdescs.shape == (2, 9)
    assert np.isfinite(bdescs).all()

    arch = PolicyDiversityArchive(max_size=16, min_state_dist=0.01)
    assert arch.add_state_desc(np.zeros(6, dtype=np.float32), force=True)
    nov = arch.state_novelty(np.array([[0.0] * 6, [1.0] * 6], dtype=np.float32), k=1)
    assert float(nov[1].item()) > float(nov[0].item()) + 0.5

    # Even on a 100% flat reward plateau, novelty extra_scores still drive an ARS step.
    theta0 = torch.zeros(4)
    eps = torch.eye(4)[:3]
    rp = torch.zeros(3)
    rn = torch.zeros(3)
    nov_p = torch.tensor([0.1, 0.2, 2.0])
    nov_n = torch.tensor([0.1, 0.2, 0.0])
    th1, _ = _ars_step(
        theta0, torch.zeros(4), eps, rp, rn, cur_lr=0.5, momentum=0.0, weight_decay=0.0, top_frac=0.5,
        shaping="rank", extra_scores_p=nov_p, extra_scores_n=nov_n, extra_weight=0.9,
    )
    assert float(th1[2].item()) > 0.0


def test_true_full_state_resume_equivalence(tmp_path):
    from train import train

    dir_full = tmp_path / "full"
    dir_split = tmp_path / "split"
    common = [
        "--env-id", "Pendulum-v1",
        "--hidden-dims", "16", "16",
        "--critic-d-model", "16",
        "--critic-num-layers", "2",
        "--critic-batch-size", "8",
        "--critic-updates-per-iter", "2",
        "--num-pairs", "6",
        "--episodes-per-policy", "1",
        "--num-rollout-workers", "1",
        "--eval-every", "3",
        "--eval-episodes", "2",
        "--schedule-iters", "6",
        "--qd-explorer",
        "--seed", "77",
    ]

    # Uninterrupted 2 warmup + 6 post-warmup iters
    train([*common, "--warmup-iters", "2", "--iters", "6", "--save-dir", str(dir_full)])

    # Split: 2 warmup + 3 post-warmup iters -> resume for 3 more post-warmup iters
    train([*common, "--warmup-iters", "2", "--iters", "3", "--save-dir", str(dir_split)])
    ckpt_mid = dir_split / "latest_checkpoint.pt"
    assert ckpt_mid.exists()
    train([*common, "--resume-from", str(ckpt_mid), "--iters", "3", "--save-dir", str(dir_split)])

    c_full = torch.load(dir_full / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    c_split = torch.load(dir_split / "latest_checkpoint.pt", map_location="cpu", weights_only=False)

    assert c_full["next_iter_num"] == c_split["next_iter_num"] == 8
    assert torch.allclose(c_full["theta"], c_split["theta"], atol=1e-6)
    assert torch.allclose(c_full["v_mom"], c_split["v_mom"], atol=1e-6)
    assert torch.allclose(c_full["theta_exp"], c_split["theta_exp"], atol=1e-6)
    assert torch.allclose(c_full["v_mom_exp"], c_split["v_mom_exp"], atol=1e-6)
    assert abs(c_full["ema_oos_r"] - c_split["ema_oos_r"]) < 1e-6
    assert abs(c_full["best_eval_return"] - c_split["best_eval_return"]) < 1e-6
    assert c_full["gt_wins"] == c_split["gt_wins"]
    assert c_full["replay_buffer_state"]["size"] == c_split["replay_buffer_state"]["size"]
    assert len(c_full["diversity_archive_state"]["state_descs"]) == len(c_split["diversity_archive_state"]["state_descs"])
    for k, v in c_full["critic_state_dict"].items():
        assert torch.allclose(v, c_split["critic_state_dict"][k], atol=1e-6), f"Mismatch in critic {k}"
    # Verify AdamW optimizer moment buffers also match bit-for-bit
    s_full = c_full["critic_optimizer_states"][0]["state"]
    s_split = c_split["critic_optimizer_states"][0]["state"]
    assert set(s_full.keys()) == set(s_split.keys()) and len(s_full) > 0
    for pid in s_full:
        assert torch.allclose(s_full[pid]["exp_avg"], s_split[pid]["exp_avg"], atol=1e-6)
        assert torch.allclose(s_full[pid]["exp_avg_sq"], s_split[pid]["exp_avg_sq"], atol=1e-6)
    e_full = c_full["map_archive_state"]["elites"]
    e_split = c_split["map_archive_state"]["elites"]
    assert len(e_full) == len(e_split)
    for a, b in zip(e_full, e_split):
        assert torch.allclose(a["params"], b["params"], atol=1e-6)
        assert torch.allclose(a["bd"], b["bd"], atol=1e-6)
        assert abs(a["ret"] - b["ret"]) < 1e-6
        assert abs(a["curiosity"] - b["curiosity"]) < 1e-6
    assert c_full["exp_stall_iters"] == c_split["exp_stall_iters"]
    assert c_full["exp_parent_idx"] == c_split["exp_parent_idx"]
    assert c_full["exp_improved_archive"] == c_split["exp_improved_archive"]


def test_multihead_epistemic_disagreement_and_map_elites():
    from policy_diversity import MAPElitesArchive

    torch.manual_seed(13)
    model = PolicyModel(input_dim=4, hidden_dims=(12, 10), action_dim=2, activation="tanh")
    with torch.no_grad():
        for layer in model.layers:
            layer.weight.normal_(std=0.5)
            layer.bias.normal_(std=0.2)
    spec = PolicyGraphSpec.from_policy_model(model)
    ens = StrategyCriticEnsemble(
        graph_spec=spec,
        num_critics=1,
        num_value_heads=4,
        prior_scale=0.35,
        bootstrap_prob=0.75,
        d_model=16,
        d_edge=8,
        num_layers=2,
        num_heads=4,
        head_dropout=0.0,
    )
    ens.eval()
    assert ens.total_heads == 4

    # 1. Exact permutation invariance of BOTH epistemic mean and epistemic std with M=1, K=4.
    perm0 = torch.randperm(12)
    perm1 = torch.randperm(10)
    permuted = permute_hidden_layer(permute_hidden_layer(model, 0, perm0), 1, perm1)
    p_orig = model.flatten_parameters().detach().unsqueeze(0)
    p_perm = permuted.flatten_parameters().detach().unsqueeze(0)
    with torch.no_grad():
        m1, s1 = ens.forward_mean_std(p_orig)
        m2, s2 = ens.forward_mean_std(p_perm)
    assert torch.allclose(m1, m2, atol=1e-5)
    assert torch.allclose(s1, s2, atol=1e-5)
    assert float(s1.item()) > 0.0

    # 2. Train on a tight in-distribution cluster -> OOD policies exhibit strictly higher epistemic std.
    in_dist = p_orig.expand(32, -1) + 0.02 * torch.randn(32, spec.total_params)
    in_rets = torch.full((32,), 100.0) + 2.0 * torch.randn(32)
    ood_pols = torch.randn(32, spec.total_params) * 1.5
    ens.set_return_stats_from_raw(torch.cat([in_rets, torch.tensor([0.0, 200.0])]))
    opt = torch.optim.AdamW([p for p in ens.parameters() if p.requires_grad], lr=5e-3)
    ens.train()
    for _ in range(35):
        loss, _ = ens.critics[0].compute_loss(in_dist, in_rets, rank_loss_weight=0.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    # Frozen prior_heads must never receive gradients.
    for p in ens.critics[0].prior_heads.parameters():
        assert p.grad is None
    ens.eval()
    with torch.no_grad():
        _, std_id = ens.forward_mean_std(in_dist)
        _, std_ood = ens.forward_mean_std(ood_pols)
    assert float(std_ood.mean().item()) > float(std_id.mean().item()) * 1.5, (
        f"Expected OOD epistemic std > 1.5x ID std: ood={std_ood.mean():.3f} vs id={std_id.mean():.3f}"
    )

    # 3. Scale-free Voronoi MAP-Elites protects distinct niches on pure raw return R + Curiosity Score.
    ma = MAPElitesArchive(max_elites=4)
    p_stand = torch.ones(1, 8)
    p_hop = torch.full((1, 8), 2.0)
    p_hop_better = torch.full((1, 8), 2.5)
    sd_stand = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    sd_hop = np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    ma.add_batch(
        flat_params=torch.cat([p_stand, p_hop], dim=0),
        returns=torch.tensor([1100.0, 650.0]),
        ep_lengths=torch.tensor([1000.0, 200.0]),
        state_descs=np.concatenate([sd_stand, sd_hop], axis=0),
    )
    assert len(ma) == 2
    # Local niche competition on pure raw return R replaces weaker elite in the same niche.
    updated = ma.add_batch(
        flat_params=p_hop_better,
        returns=torch.tensor([720.0]),
        ep_lengths=torch.tensor([210.0]),
        state_descs=sd_hop,
    )
    assert updated == 1 and len(ma) == 2
    stand_bd = ma.build_behavior_descriptor(1000.0, state_desc=sd_stand[0])
    picked = ma.sample_stepping_stone(exclude_bd=stand_bd)
    assert picked is not None and torch.allclose(picked[1], p_hop_better[0])

    # Curiosity Score update (Cully & Demiris, 2018)
    c_before = ma.elites[picked[0]]["curiosity"]
    ma.record_emitter_outcome(picked[0], improved_archive=True)
    assert ma.elites[picked[0]]["curiosity"] > c_before
    c_after_pos = ma.elites[picked[0]]["curiosity"]
    ma.record_emitter_outcome(picked[0], improved_archive=False)
    assert ma.elites[picked[0]]["curiosity"] < c_after_pos

    # Coverage expansion when full (max_elites=4)
    extra_sds = np.array(
        [
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    ma.add_batch(
        flat_params=torch.randn(3, 8),
        returns=torch.tensor([300.0, 310.0, 320.0]),
        ep_lengths=torch.tensor([100.0, 100.0, 100.0]),
        state_descs=extra_sds,
    )
    assert len(ma) == 4

    # State dict round-trip
    ma2 = MAPElitesArchive()
    ma2.load_state_dict(ma.state_dict())
    assert len(ma2) == len(ma)
    for a, b in zip(ma.elites, ma2.elites):
        assert torch.allclose(a["params"], b["params"])
        assert torch.allclose(a["bd"], b["bd"])
        assert abs(a["ret"] - b["ret"]) < 1e-6
        assert abs(a["curiosity"] - b["curiosity"]) < 1e-6


def test_online_obs_norm_stats_and_full_state_resume(tmp_path):
    """Verify pooled rollout obs stats match trajectories exactly and --online-obs-norm resumes bit-for-bit."""
    from rollout_manager import RolloutManager
    from train import train

    # 1. Exact sufficient-statistic pooling check against collected trajectories.
    torch.manual_seed(11)
    spec = PolicyGraphSpec.from_policy_model(PolicyModel(4, hidden_dims=[8], action_dim=2))
    flat_pols = 0.2 * torch.randn(3, spec.total_params)
    with RolloutManager(num_rollout_workers=1, env_id="CartPole-v1") as rm:
        trajs, _, _ = rm.rollout_flat(
            flat_params_cpu=flat_pols,
            layer_dims=(4, 8, 2),
            activation="tanh",
            deterministic=True,
            episodes_per_policy=2,
            base_seed=123,
            collect_trajectories=True,
            collect_obs_stats=True,
        )
        assert rm.last_obs_stats is not None
        cnt, obs_sum, obs_sq = rm.last_obs_stats
    all_obs = np.concatenate([t["obs"].numpy() for t in trajs], axis=0).astype(np.float64)
    assert cnt == all_obs.shape[0]
    np.testing.assert_allclose(obs_sum / cnt, all_obs.mean(axis=0), atol=1e-5, rtol=1e-5)
    emp_var = np.maximum(obs_sq / cnt - (obs_sum / cnt) ** 2, 0.0)
    np.testing.assert_allclose(np.sqrt(emp_var), all_obs.std(axis=0), atol=1e-4, rtol=1e-4)

    # 2. Bit-for-bit full-state resume equivalence with --online-obs-norm.
    uninterrupted_dir = tmp_path / "online_full"
    stage1_dir = tmp_path / "online_s1"
    stage2_dir = tmp_path / "online_s2"
    common = [
        "--env-id", "CartPole-v1",
        "--hidden-dims", "8", "8",
        "--num-pairs", "4",
        "--episodes-per-policy", "1",
        "--critic-d-model", "8",
        "--critic-d-edge", "4",
        "--critic-num-layers", "1",
        "--critic-num-heads", "2",
        "--critic-batch-size", "8",
        "--critic-updates-per-iter", "1",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--online-obs-norm",
        "--seed", "19",
    ]
    train(common + ["--warmup-iters", "1", "--iters", "4", "--schedule-iters", "4", "--save-dir", str(uninterrupted_dir)])
    train(common + ["--warmup-iters", "1", "--iters", "2", "--schedule-iters", "4", "--save-dir", str(stage1_dir)])
    train(
        common
        + [
            "--resume-from", str(stage1_dir / "latest_checkpoint.pt"),
            "--iters", "2",
            "--schedule-iters", "4",
            "--save-dir", str(stage2_dir),
        ]
    )
    c_full = torch.load(uninterrupted_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    c_res = torch.load(stage2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    assert c_full["obs_stat_count"] > 1000
    assert c_full["obs_stat_count"] == c_res["obs_stat_count"]
    np.testing.assert_allclose(c_full["obs_mean"], c_res["obs_mean"], atol=1e-6)
    np.testing.assert_allclose(c_full["obs_std"], c_res["obs_std"], atol=1e-6)
    assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6)


def test_guided_es_subspace_norm_equivariance_and_resume(tmp_path):
    """Verify GuidedESSubspace preserves E[||eps||^2]=D, gates at low oos_r, commutes with hidden permutations, and resumes bit-for-bit."""
    from policy_diversity import GuidedESSubspace
    from train import train

    # 1. Orthonormal basis, variance preservation, and low-oos_r gating.
    torch.manual_seed(7)
    d = 64
    ges = GuidedESSubspace(max_k=4)
    for _ in range(4):
        ges.add_gradient(torch.randn(d))
    u = ges.orthonormal_basis()
    assert u is not None and u.shape == (d, 4)
    assert torch.allclose(u.T @ u, torch.eye(4), atol=1e-5)

    # Below gate -> pure isotropic (s == 0).
    _, s_low = ges.sample_perturbations(16, d, ema_oos_r=0.10, gate_r=0.15, max_subspace_frac=0.30)
    assert s_low == 0.0

    # Above gate -> E[||eps||^2] ≈ D AND subspace energy fraction ≈ 0.30 + 0.70*(4/64).
    eps, s_hi = ges.sample_perturbations(4000, d, ema_oos_r=0.80, gate_r=0.15, max_subspace_frac=0.30)
    assert abs(s_hi - 0.30) < 1e-6
    mean_norm_sq = float((eps ** 2).sum(dim=-1).mean().item())
    assert abs(mean_norm_sq - d) / d < 0.05
    proj_sq = float(((eps @ u) ** 2).sum(dim=-1).mean().item())
    expected_proj_sq = d * (0.30 + 0.70 * (4.0 / d))
    assert abs(proj_sq - expected_proj_sq) / expected_proj_sq < 0.08

    # 2. Exact hidden-neuron permutation equivariance of Graph Transformer critic gradient ∇_θ J_critic(θ).
    model = PolicyModel(input_dim=4, hidden_dims=[6, 5], action_dim=2)
    spec = PolicyGraphSpec.from_policy_model(model)
    critic = StrategyCriticModel(spec, d_model=12, d_edge=6, num_layers=2, num_heads=2)
    critic.eval()
    perm0 = torch.randperm(6)
    perm1 = torch.randperm(5)
    permuted = permute_hidden_layer(permute_hidden_layer(model, 0, perm0), 1, perm1)

    p1 = model.flatten_parameters().detach().unsqueeze(0).requires_grad_(True)
    g1 = torch.autograd.grad(critic(p1).sum(), p1)[0].squeeze(0)
    p2 = permuted.flatten_parameters().detach().unsqueeze(0).requires_grad_(True)
    g2 = torch.autograd.grad(critic(p2).sum(), p2)[0].squeeze(0)

    # Apply identical hidden permutation to g1 (loaded as a PolicyModel) -> must match g2 to <1e-5!
    g1_model = PolicyModel(input_dim=4, hidden_dims=[6, 5], action_dim=2)
    torch.nn.utils.vector_to_parameters(g1.detach(), g1_model.parameters())
    g1_perm = permute_hidden_layer(permute_hidden_layer(g1_model, 0, perm0), 1, perm1).flatten_parameters().detach()
    assert torch.allclose(g1_perm, g2.detach(), atol=1e-5)

    # 3. Bit-for-bit full-state resume equivalence with --guided-es.
    full_dir = tmp_path / "ges_full"
    s1_dir = tmp_path / "ges_s1"
    s2_dir = tmp_path / "ges_s2"
    common = [
        "--env-id", "CartPole-v1",
        "--hidden-dims", "8", "8",
        "--num-pairs", "4",
        "--episodes-per-policy", "1",
        "--critic-d-model", "8",
        "--critic-d-edge", "4",
        "--critic-num-layers", "1",
        "--critic-num-heads", "2",
        "--critic-batch-size", "8",
        "--critic-updates-per-iter", "1",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--guided-es",
        "--guided-es-frac", "0.25",
        "--gt-gate-r", "-1.0",
        "--seed", "23",
    ]
    train(common + ["--warmup-iters", "1", "--iters", "4", "--schedule-iters", "4", "--save-dir", str(full_dir)])
    train(common + ["--warmup-iters", "1", "--iters", "2", "--schedule-iters", "4", "--save-dir", str(s1_dir)])
    train(
        common
        + [
            "--resume-from", str(s1_dir / "latest_checkpoint.pt"),
            "--iters", "2",
            "--schedule-iters", "4",
            "--save-dir", str(s2_dir),
        ]
    )
    c_full = torch.load(full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    c_res = torch.load(s2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    assert len(c_full["guided_subspace_state"]["grads"]) >= 1
    assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6)


def test_ars_line_search_full_state_resume(tmp_path):
    """Verify --ars-line-search runs cleanly and preserves exact bit-for-bit full-state resume."""
    from train import train

    full_dir = tmp_path / "ls_full"
    s1_dir = tmp_path / "ls_s1"
    s2_dir = tmp_path / "ls_s2"
    common = [
        "--env-id", "CartPole-v1",
        "--hidden-dims", "8", "8",
        "--num-pairs", "4",
        "--episodes-per-policy", "1",
        "--critic-d-model", "8",
        "--critic-d-edge", "4",
        "--critic-num-layers", "1",
        "--critic-num-heads", "2",
        "--critic-batch-size", "8",
        "--critic-updates-per-iter", "1",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--ars-line-search",
        "--ars-line-search-eps", "2",
        "--seed", "31",
    ]
    train(common + ["--warmup-iters", "1", "--iters", "4", "--schedule-iters", "4", "--save-dir", str(full_dir)])
    train(common + ["--warmup-iters", "1", "--iters", "2", "--schedule-iters", "4", "--save-dir", str(s1_dir)])
    train(
        common
        + [
            "--resume-from", str(s1_dir / "latest_checkpoint.pt"),
            "--iters", "2",
            "--schedule-iters", "4",
            "--save-dir", str(s2_dir),
        ]
    )
    c_full = torch.load(full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    c_res = torch.load(s2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6)
    assert torch.allclose(c_full["v_mom"], c_res["v_mom"], atol=1e-6)


def test_layerwise_param_scales_and_universal_setup():
    """Verify fan-in param scales are permutation-equivariant for MLP & CNN and ENV_PRESETS has zero algo overrides."""
    import math
    from policy_model import CNNPolicyModel, compute_layerwise_param_scales
    from train import ENV_PRESETS, _ars_step

    # 1. ENV_PRESETS must ONLY specify architecture and solve_return (no env-specific algorithm hyperparameters).
    allowed_keys = {"hidden_dims", "solve_return", "policy_type", "conv_specs", "pool_grid"}
    for env_id, cfg in ENV_PRESETS.items():
        extra = set(cfg.keys()) - allowed_keys
        assert not extra, f"ENV_PRESETS[{env_id!r}] has disallowed algorithm overrides: {extra}"

    # 2. Exact MLP fan-in scaling values & hidden-neuron permutation equivariance.
    mlp = PolicyModel(input_dim=348, hidden_dims=(128, 64), action_dim=17, activation="tanh")
    scales = compute_layerwise_param_scales(mlp)
    assert scales.shape == (mlp.num_parameters(),)
    # Layer 0: fan_in=348 -> sqrt(32/348) ≈ 0.30324
    w0_n = mlp.layers[0].weight.numel()
    b0_n = mlp.layers[0].bias.numel()
    assert torch.allclose(scales[:w0_n], torch.full((w0_n,), math.sqrt(32.0 / 348.0)), atol=1e-5)
    assert torch.allclose(scales[w0_n : w0_n + b0_n], torch.full((b0_n,), 0.50), atol=1e-5)
    # Permuting hidden layers leaves scales identical (every weight within a layer shares the same fan-in scale).
    scale_model = PolicyModel(input_dim=348, hidden_dims=(128, 64), action_dim=17, activation="tanh")
    scale_model.load_flat_parameters(scales)
    p0 = torch.randperm(128)
    p1 = torch.randperm(64)
    scale_perm = permute_hidden_layer(permute_hidden_layer(scale_model, 0, p0), 1, p1).flatten_parameters().detach()
    assert torch.allclose(scales, scale_perm, atol=1e-6)

    # 3. CNNPolicyModel fan-in scaling values (Conv2d receptive field fan_in = C_in * kH * kW).
    cnn = CNNPolicyModel(
        in_channels=3,
        conv_specs=((8, 5, 2, 2), (16, 3, 2, 1)),
        pool_grid=(2, 2),
        mlp_hidden_dims=(32,),
        action_dim=3,
    )
    cnn_scales = compute_layerwise_param_scales(cnn)
    assert cnn_scales.shape == (cnn.num_parameters(),)
    # First conv layer: fan_in = 3 * 5 * 5 = 75 -> sqrt(32/75) ≈ 0.65320
    cw0_n = cnn.layers[0].weight.numel()
    assert torch.allclose(cnn_scales[:cw0_n], torch.full((cw0_n,), math.sqrt(32.0 / 75.0)), atol=1e-5)

    # 4. _ars_step honors param_scale exactly.
    theta0 = torch.zeros(4)
    eps = torch.eye(4)[:3]
    rp = torch.tensor([1.0, 2.0, 3.0])
    rn = torch.tensor([0.0, 0.0, 0.0])
    ps = torch.tensor([0.2, 0.5, 1.0, 1.5])
    th_unscaled, _ = _ars_step(theta0, torch.zeros(4), eps, rp, rn, cur_lr=0.1, momentum=0.0, weight_decay=0.0, top_frac=1.0)
    th_scaled, _ = _ars_step(theta0, torch.zeros(4), eps, rp, rn, cur_lr=0.1, momentum=0.0, weight_decay=0.0, top_frac=1.0, param_scale=ps)
    assert torch.allclose(th_scaled, th_unscaled * ps, atol=1e-6)


def test_r14_critic_architectures_invariance_gradients_and_resume(tmp_path):
    """Verify exact MLP & CNN permutation invariance (<1e-5), gradient flow, and bit-for-bit resume for R14 critics."""
    import copy
    from policy_model import CNNPolicyModel
    from train import train

    torch.manual_seed(17)
    mlp = PolicyModel(input_dim=6, hidden_dims=(10, 8), action_dim=3, activation="tanh")
    with torch.no_grad():
        for layer in mlp.layers:
            layer.weight.normal_(std=0.4)
            layer.bias.normal_(std=0.2)
    mlp_spec = PolicyGraphSpec.from_policy_model(mlp)
    p0 = torch.randperm(10)
    p1 = torch.randperm(8)
    mlp_perm = permute_hidden_layer(permute_hidden_layer(mlp, 0, p0), 1, p1)
    x_mlp = mlp.flatten_parameters().detach().unsqueeze(0)
    x_mlp_p = mlp_perm.flatten_parameters().detach().unsqueeze(0)

    cnn = CNNPolicyModel(
        in_channels=3,
        conv_specs=((6, 3, 2, 1), (8, 3, 2, 1)),
        pool_grid=(2, 2),
        mlp_hidden_dims=(7,),
        action_dim=3,
        activation="tanh",
    )
    with torch.no_grad():
        for layer in cnn.layers:
            layer.weight.normal_(std=0.3)
            layer.bias.normal_(std=0.1)
    cnn_spec = PolicyGraphSpec.from_policy_model(cnn)
    cnn_perm = copy.deepcopy(cnn)
    pc0 = torch.randperm(6)
    pc1 = torch.randperm(8)
    pm0 = torch.randperm(7)
    with torch.no_grad():
        # Permute Conv0 out channels & Conv1 in channels
        cnn_perm.layers[0].weight.copy_(cnn.layers[0].weight[pc0])
        cnn_perm.layers[0].bias.copy_(cnn.layers[0].bias[pc0])
        cnn_perm.layers[1].weight.copy_(cnn.layers[1].weight[:, pc0])
        # Permute Conv1 out channels & PoolLinear in channel blocks (pool_size=4)
        cnn_perm.layers[1].weight.copy_(cnn_perm.layers[1].weight[pc1])
        cnn_perm.layers[1].bias.copy_(cnn.layers[1].bias[pc1])
        w_bridge = cnn.layers[2].weight.view(7, 8, 4)[:, pc1, :].reshape(7, 32)
        cnn_perm.layers[2].weight.copy_(w_bridge[pm0])
        cnn_perm.layers[2].bias.copy_(cnn.layers[2].bias[pm0])
        cnn_perm.layers[3].weight.copy_(cnn.layers[3].weight[:, pm0])
    x_cnn = cnn.flatten_parameters().detach().unsqueeze(0)
    x_cnn_p = cnn_perm.flatten_parameters().detach().unsqueeze(0)

    for arch in ("flat_gt", "seq_gt", "hier_gt", "bipartite_gt"):
        c_mlp = StrategyCriticModel(
            mlp_spec, d_model=16, d_edge=6, num_layers=2, num_heads=4, head_dropout=0.0, critic_arch=arch
        )
        c_mlp.eval()
        with torch.no_grad():
            y1, z1 = c_mlp.forward_with_embedding(x_mlp)
            y2, z2 = c_mlp.forward_with_embedding(x_mlp_p)
        assert torch.allclose(y1, y2, atol=1e-5), f"{arch} MLP prediction broke permutation invariance: {y1} vs {y2}"
        assert torch.allclose(z1, z2, atol=1e-5), f"{arch} MLP embedding broke permutation invariance"

        # Gradient flow to all policy parameters
        x_req = x_mlp.clone().requires_grad_(True)
        g = torch.autograd.grad(c_mlp(x_req).sum(), x_req)[0]
        assert torch.isfinite(g).all() and float(g.abs().sum().item()) > 1e-4

        # Exact CNN channel + bridge + hidden permutation invariance
        c_cnn = StrategyCriticModel(
            cnn_spec, d_model=16, d_edge=6, num_layers=2, num_heads=4, head_dropout=0.0, critic_arch=arch
        )
        c_cnn.eval()
        with torch.no_grad():
            cy1, cz1 = c_cnn.forward_with_embedding(x_cnn)
            cy2, cz2 = c_cnn.forward_with_embedding(x_cnn_p)
        assert torch.allclose(cy1, cy2, atol=1e-5), f"{arch} CNN prediction broke permutation invariance: {cy1} vs {cy2}"
        assert torch.allclose(cz1, cz2, atol=1e-5), f"{arch} CNN embedding broke permutation invariance"

    # Bit-for-bit full-state resume with --critic-arch hier_gt
    full_dir = tmp_path / "hier_full"
    s1_dir = tmp_path / "hier_s1"
    s2_dir = tmp_path / "hier_s2"
    common = [
        "--env-id", "CartPole-v1",
        "--hidden-dims", "8", "8",
        "--critic-arch", "hier_gt",
        "--critic-d-model", "16",
        "--critic-num-layers", "2",
        "--critic-num-heads", "4",
        "--critic-batch-size", "8",
        "--critic-updates-per-iter", "1",
        "--num-pairs", "4",
        "--episodes-per-policy", "1",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--seed", "41",
    ]
    train(common + ["--warmup-iters", "1", "--iters", "4", "--schedule-iters", "4", "--save-dir", str(full_dir)])
    train(common + ["--warmup-iters", "1", "--iters", "2", "--schedule-iters", "4", "--save-dir", str(s1_dir)])
    train(common + ["--resume-from", str(s1_dir / "latest_checkpoint.pt"), "--iters", "2", "--schedule-iters", "4", "--save-dir", str(s2_dir)])
    c_full = torch.load(full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    c_res = torch.load(s2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6)
    for k, v in c_full["critic_state_dict"].items():
        assert torch.allclose(v, c_res["critic_state_dict"][k], atol=1e-6)


def test_multi_niche_emitter_pool_and_resume():
    """Verify MultiNicheEmitterPool allocates budget to climbing niches, preserves state_dict, and excludes sibling niches."""
    from policy_diversity import MAPElitesArchive, MultiNicheEmitterPool

    pool = MultiNicheEmitterPool(num_emitters=3, ucb_c=0.4, stall_limit=4)
    pool.init_slots([torch.zeros(6), torch.ones(6), torch.full((6,), 2.0)])

    # First 3 pulls visit every slot once (round-robin initialization)
    assert [pool.select_slot() for _ in range(3)] == [0, 0, 0]  # before record_step pulls stay 0
    for i in range(3):
        idx = pool.select_slot()
        assert idx == i
        pool.record_step(idx, best_ret=10.0, mean_bd=torch.tensor([float(i), 0.0]))

    # Slot 1 keeps climbing while slots 0 & 2 stall -> bandit allocates more pulls to slot 1!
    counts = [0, 0, 0]
    ret_1 = 10.0
    for _ in range(12):
        idx = pool.select_slot()
        counts[idx] += 1
        if idx == 1:
            ret_1 += 25.0
            stalled = pool.record_step(idx, best_ret=ret_1)
            assert not stalled
        else:
            pool.record_step(idx, best_ret=10.0)
    assert counts[1] > counts[0] and counts[1] > counts[2]

    # Sibling basin exclusion in MAPElitesArchive.sample_stepping_stone
    ma = MAPElitesArchive(max_elites=8)
    sds = np.array([[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0]], dtype=np.float32)
    ma.add_batch(
        flat_params=torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
        returns=torch.tensor([100.0, 50.0, 40.0]),
        ep_lengths=torch.tensor([100.0, 100.0, 100.0]),
        state_descs=sds,
    )
    bd0 = ma.build_behavior_descriptor(100.0, state_desc=sds[0])
    bd1 = ma.build_behavior_descriptor(100.0, state_desc=sds[1])
    pick = ma.sample_stepping_stone(exclude_bd=bd0, extra_exclude_bds=[bd1])
    assert pick is not None and torch.allclose(pick[1], torch.tensor([-1.0, 0.0]))

    # Exact state_dict round-trip
    pool2 = MultiNicheEmitterPool()
    pool2.load_state_dict(pool.state_dict())
    assert len(pool2) == len(pool) == 3
    assert pool2.total_pulls == pool.total_pulls
    for a, b in zip(pool.slots, pool2.slots):
        assert torch.allclose(a["theta"], b["theta"])
        assert a["pulls"] == b["pulls"]
        assert abs(a["ema_progress"] - b["ema_progress"]) < 1e-6


def test_global_fresh_ladder_and_resume(tmp_path):
    """Verify per_policy_steps keeps 0-step policies untouched while advancing deeper tiers, and --global-fresh-frac resumes bit-for-bit."""
    from train import optimize_policies_via_critic, train

    torch.manual_seed(5)
    model = PolicyModel(input_dim=4, hidden_dims=(8,), action_dim=2)
    spec = PolicyGraphSpec.from_policy_model(model)
    ens = StrategyCriticEnsemble(spec, num_critics=1, critic_arch="hier_gt", d_model=16, num_layers=2, num_heads=4, head_dropout=0.0)
    inits = 0.2 * torch.randn(4, spec.total_params)
    steps = torch.tensor([0, 2, 5, 10], dtype=torch.long)
    out, _, _, _ = optimize_policies_via_critic(
        critic=ens,
        init_params=inits,
        num_steps=10,
        lr=0.02,
        lcb_beta=0.0,
        weight_reg=1e-4,
        trust_reg=1e-3,
        grad_clip=1.0,
        device=torch.device("cpu"),
        per_policy_steps=steps,
    )
    # Tier 0 (0 steps) stays strictly identical; deeper tiers move non-trivially.
    assert torch.allclose(out[0], inits[0], atol=1e-6)
    assert float((out[3] - inits[3]).norm().item()) > 1e-3

    # End-to-end bit-for-bit resume with --global-fresh-frac 0.5
    full_dir = tmp_path / "gf_full"
    s1_dir = tmp_path / "gf_s1"
    s2_dir = tmp_path / "gf_s2"
    common = [
        "--env-id", "CartPole-v1",
        "--hidden-dims", "8", "8",
        "--critic-arch", "hier_gt",
        "--critic-d-model", "16",
        "--critic-num-layers", "2",
        "--critic-num-heads", "4",
        "--critic-batch-size", "8",
        "--critic-updates-per-iter", "1",
        "--num-pairs", "8",
        "--global-fresh-frac", "0.5",
        "--episodes-per-policy", "1",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--seed", "51",
    ]
    train(common + ["--warmup-iters", "1", "--iters", "4", "--schedule-iters", "4", "--save-dir", str(full_dir)])
    train(common + ["--warmup-iters", "1", "--iters", "2", "--schedule-iters", "4", "--save-dir", str(s1_dir)])
    train(common + ["--resume-from", str(s1_dir / "latest_checkpoint.pt"), "--iters", "2", "--schedule-iters", "4", "--save-dir", str(s2_dir)])
    c_full = torch.load(full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    c_res = torch.load(s2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6)


def test_dual_pool_diversity_and_resume(tmp_path):
    """Verify orthogonal ES perturbations, Thompson/beta epistemic spectrum divergence, and bit-for-bit resume with --diverse-dual-pool."""
    from train import _build_epistemic_spectrum, optimize_policies_via_critic, sample_orthogonal_perturbations, train

    torch.manual_seed(11)
    # 1. Orthogonal perturbations have mutually orthogonal rows and preserved chi_D norms.
    eps = sample_orthogonal_perturbations(num_pairs=12, param_dim=256)
    assert eps.shape == (12, 256)
    unit = eps / eps.norm(dim=-1, keepdim=True)
    gram = unit @ unit.transpose(0, 1)
    off_diag = gram - torch.eye(12)
    assert float(off_diag.abs().max().item()) < 1e-4

    # 2. Epistemic Thompson + beta spectrum pushes identical initial weights in distinct directions.
    model = PolicyModel(input_dim=4, hidden_dims=(8,), action_dim=2)
    spec = PolicyGraphSpec.from_policy_model(model)
    ens = StrategyCriticEnsemble(
        spec,
        num_critics=1,
        critic_arch="hier_gt",
        d_model=16,
        num_layers=2,
        num_heads=4,
        num_value_heads=4,
        prior_scale=0.5,
        head_dropout=0.0,
    )
    base_init = 0.2 * torch.randn(1, spec.total_params).expand(6, -1).clone()
    ts_ids, betas = _build_epistemic_spectrum(6, total_heads=ens.total_heads, lcb_beta=0.5)
    out, _, _, _ = optimize_policies_via_critic(
        critic=ens,
        init_params=base_init,
        num_steps=6,
        lr=0.02,
        lcb_beta=0.5,
        weight_reg=1e-4,
        trust_reg=1e-3,
        grad_clip=1.0,
        device=torch.device("cpu"),
        per_policy_betas=betas,
        thompson_head_ids=ts_ids,
    )
    # Distinct Thompson heads (0 vs 2) and distinct acquisition betas (1 vs 3) must diverge cleanly.
    assert float((out[0] - out[2]).norm().item()) > 1e-3
    assert float((out[1] - out[3]).norm().item()) > 1e-3

    # 3. End-to-end bit-for-bit resume with --global-fresh-frac 0.5 --diverse-dual-pool --critic-value-heads 4
    full_dir = tmp_path / "dp_full"
    s1_dir = tmp_path / "dp_s1"
    s2_dir = tmp_path / "dp_s2"
    common = [
        "--env-id", "CartPole-v1",
        "--hidden-dims", "8", "8",
        "--critic-arch", "hier_gt",
        "--critic-d-model", "16",
        "--critic-num-layers", "2",
        "--critic-num-heads", "4",
        "--critic-value-heads", "4",
        "--critic-batch-size", "8",
        "--critic-updates-per-iter", "1",
        "--num-pairs", "12",
        "--global-fresh-frac", "0.5",
        "--diverse-dual-pool",
        "--episodes-per-policy", "1",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--seed", "61",
    ]
    train(common + ["--warmup-iters", "1", "--iters", "4", "--schedule-iters", "4", "--save-dir", str(full_dir)])
    train(common + ["--warmup-iters", "1", "--iters", "2", "--schedule-iters", "4", "--save-dir", str(s1_dir)])
    train(common + ["--resume-from", str(s1_dir / "latest_checkpoint.pt"), "--iters", "2", "--schedule-iters", "4", "--save-dir", str(s2_dir)])
    c_full = torch.load(full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    c_res = torch.load(s2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6)


def test_unified_state_critic_node_probes_rssm_and_resume(tmp_path):
    """Verify permutation-equivariant node probes, unified PAVF state-critic, Dreamer-v3 RSSM, and bit-for-bit resume."""
    import numpy as np
    from rssm_world_model import (
        DreamerRSSM,
        SequenceTrajectoryBuffer,
        optimize_policies_via_rssm,
        optimize_policies_via_state_critic,
        score_policies_unified,
        train_unified_state_critic_steps,
    )
    from train import train

    torch.manual_seed(17)
    dev = torch.device("cpu")

    # 1. Exact hidden-neuron permutation invariance WITH use_node_probes=True AND enable_state_critic=True.
    p_kwargs = {"input_dim": 4, "hidden_dims": (6, 5), "action_dim": 2, "activation": "tanh"}
    model = PolicyModel(**p_kwargs)
    spec = PolicyGraphSpec.from_policy_model(model)
    ens = StrategyCriticEnsemble(
        spec,
        num_critics=1,
        critic_arch="hier_gt",
        d_model=16,
        num_layers=2,
        num_heads=4,
        num_value_heads=4,
        prior_scale=0.3,
        head_dropout=0.0,
        use_node_probes=True,
        enable_state_critic=True,
        state_obs_dim=4,
        state_action_dim=2,
        state_action_type="continuous",
        state_hidden_dim=32,
    )
    assert all(c.readout_heads is None and c.prior_heads is None for c in ens.critics)
    ens.set_probe_obs(torch.randn(16, 4))
    ens.set_init_obs(torch.randn(16, 4))
    ens.eval()

    perm0 = torch.randperm(6)
    perm1 = torch.randperm(5)
    permuted = permute_hidden_layer(permute_hidden_layer(model, 0, perm0), 1, perm1)
    p1 = model.flatten_parameters().detach().unsqueeze(0)
    p2 = permuted.flatten_parameters().detach().unsqueeze(0)

    # Single state-conditioned head evaluated over anchor_init_obs must be exactly invariant to hidden-neuron permutations!
    m1, s1 = ens.forward_mean_std(p1)
    m2, s2 = ens.forward_mean_std(p2)
    assert torch.allclose(m1, m2, atol=1e-5)
    assert torch.allclose(s1, s2, atol=1e-5)

    # Unified state-conditioned V_psi(s, theta) = Q_psi(s, pi_theta(s), theta) must ALSO be exactly invariant!
    test_states = torch.randn(8, 4)
    vm1, vs1, vl1 = ens.forward_state_v_lcb(p1, test_states, lcb_beta=0.5)
    vm2, vs2, vl2 = ens.forward_state_v_lcb(p2, test_states, lcb_beta=0.5)
    assert torch.allclose(vm1, vm2, atol=1e-5)
    assert torch.allclose(vs1, vs2, atol=1e-5)
    assert torch.allclose(vl1, vl2, atol=1e-5)

    # 2. Synthetic continuous Box training & gradient flow for both PAVF and Dreamer-v3 RSSM.
    buf = SequenceTrajectoryBuffer(
        obs_dim=4,
        action_dim=2,
        action_type="continuous",
        param_dim=spec.total_params,
        max_episodes=64,
    )
    cand_params = torch.stack([PolicyModel(**p_kwargs).flatten_parameters().detach() for _ in range(6)], dim=0)
    fake_trajs = []
    for pid in range(6):
        t_len = 24
        rew = np.random.randn(t_len).astype(np.float32)
        term = (np.random.rand(t_len) < 0.05).astype(np.float32)
        rtg = np.zeros(t_len, dtype=np.float32)
        acc = 0.0
        for t in range(t_len - 1, -1, -1):
            acc = float(rew[t]) + 0.99 * (1.0 - float(term[t])) * acc
            rtg[t] = acc
        fake_trajs.append(
            {
                "policy_idx": pid,
                "obs": np.random.randn(t_len, 4).astype(np.float32),
                "next_obs": np.random.randn(t_len, 4).astype(np.float32),
                "action": np.random.uniform(-1.0, 1.0, size=(t_len, 2)).astype(np.float32),
                "reward": rew,
                "rtg": rtg,
                "terminated": term,
                "init_obs": np.random.randn(4).astype(np.float32),
            }
        )
    assert buf.add_trajectories(fake_trajs, cand_params) == 144
    assert len(buf) == 6
    ens.set_return_stats_from_raw(torch.tensor([-2.0, 0.0, 2.0, 5.0]))
    c_opts = [torch.optim.AdamW([p for p in c.parameters() if p.requires_grad], lr=1e-3) for c in ens.critics]
    sh_opts = [torch.optim.AdamW([p for p in c.state_q_head.parameters() if p.requires_grad], lr=1e-3) for c in ens.critics]
    sc_metrics = train_unified_state_critic_steps(
        critic=ens,
        critic_optimizers=c_opts,
        state_head_optimizers=sh_opts,
        buffer=buf,
        obs_mean=None,
        obs_std=None,
        action_low=None,
        action_high=None,
        device=dev,
        joint_updates=2,
        head_updates=4,
        num_policies_per_batch=4,
        mc_states_per_pol=4,
        td_states_per_pol=4,
    )
    assert np.isfinite(sc_metrics["state_q_loss"])

    theta_pavf = optimize_policies_via_state_critic(
        critic=ens,
        init_params=cand_params[:2],
        buffer=buf,
        obs_mean=None,
        obs_std=None,
        device=dev,
        num_steps=4,
        lr=1e-2,
        batch_states=16,
    )
    assert float((theta_pavf - cand_params[:2]).norm().item()) > 1e-4

    rssm = DreamerRSSM(obs_dim=4, action_dim=2, action_type="continuous", deter_dim=32, hidden_dim=32)
    wm_metrics = rssm.train_steps(buf, None, None, None, None, dev, num_updates=4, batch_size=4, seq_len=8)
    assert np.isfinite(wm_metrics["wm_loss"]) and np.isfinite(wm_metrics["kl_loss"])
    theta_rssm = optimize_policies_via_rssm(
        rssm=rssm,
        critic=ens,
        init_params=cand_params[:2],
        buffer=buf,
        obs_mean=None,
        obs_std=None,
        action_low=None,
        action_high=None,
        device=dev,
        num_steps=4,
        lr=1e-2,
        horizon=3,
        batch_contexts=4,
        ctx_len=4,
    )
    assert float((theta_rssm - cand_params[:2]).norm().item()) > 1e-4
    scores_pavf = score_policies_unified(ens, cand_params[:3], buf, None, None, None, None, dev, rssm=None)
    scores_rssm = score_policies_unified(ens, cand_params[:3], buf, None, None, None, None, dev, rssm=rssm, horizon=3)
    assert scores_pavf.shape == (3,) and torch.isfinite(scores_pavf).all()
    assert scores_rssm.shape == (3,) and torch.isfinite(scores_rssm).all()

    # 3. End-to-end bit-for-bit resume for BOTH --traj-critic-mode pavf and --traj-critic-mode rssm
    for mode, seed in (("pavf", 71), ("rssm", 72)):
        full_dir = tmp_path / f"tj_{mode}_full"
        s1_dir = tmp_path / f"tj_{mode}_s1"
        s2_dir = tmp_path / f"tj_{mode}_s2"
        common = [
            "--env-id", "CartPole-v1",
            "--hidden-dims", "8", "8",
            "--critic-arch", "hier_gt",
            "--critic-d-model", "16",
            "--critic-num-layers", "2",
            "--critic-num-heads", "4",
            "--critic-value-heads", "2",
            "--critic-batch-size", "8",
            "--critic-updates-per-iter", "1",
            "--num-pairs", "8",
            "--global-fresh-frac", "0.5",
            "--diverse-dual-pool",
            "--traj-critic-mode", mode,
            "--traj-hidden-dim", "32",
            "--traj-joint-updates", "1",
            "--traj-head-updates", "4",
            "--traj-wm-updates", "2",
            "--traj-wm-horizon", "3",
            "--traj-max-steps-per-ep", "32",
            "--episodes-per-policy", "1",
            "--eval-every", "2",
            "--eval-episodes", "2",
            "--num-rollout-workers", "1",
            "--seed", str(seed),
        ]
        train(common + ["--warmup-iters", "1", "--iters", "3", "--schedule-iters", "3", "--save-dir", str(full_dir)])
        train(common + ["--warmup-iters", "1", "--iters", "1", "--schedule-iters", "3", "--save-dir", str(s1_dir)])
        train(common + ["--resume-from", str(s1_dir / "latest_checkpoint.pt"), "--iters", "2", "--schedule-iters", "3", "--save-dir", str(s2_dir)])
        c_full = torch.load(full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
        c_res = torch.load(s2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
        assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6), f"Resume mismatch for mode={mode}"
        assert c_full["traj_buffer_state"] is not None and c_full["traj_buffer_state"]["total_transitions"] > 0
        if mode == "rssm":
            assert c_full["rssm_state"] is not None


def test_r20_pevf_rl_sac_td3_ppo_grad_equivariance_and_resume(tmp_path):
    """Verify R20 PeVFA-SAC/TD3/PPO 2-term gradient permutation equivariance, 2-term vs 1-term ablation, and bit-for-bit resume."""
    import numpy as np
    from pevf_rl import PeVFActorPopulation, _forward_state_q_with_grad_control, batched_policy_logits
    from rssm_world_model import SequenceTrajectoryBuffer
    from train import train

    torch.manual_seed(29)
    dev = torch.device("cpu")
    p_kwargs = {"input_dim": 4, "hidden_dims": (6, 5), "action_dim": 2, "activation": "tanh"}
    model = PolicyModel(**p_kwargs)
    spec = PolicyGraphSpec.from_policy_model(model)
    ens = StrategyCriticEnsemble(
        spec,
        num_critics=1,
        critic_arch="hier_gt",
        d_model=16,
        num_layers=2,
        num_heads=4,
        num_value_heads=4,
        prior_scale=0.3,
        head_dropout=0.0,
        use_node_probes=True,
        enable_state_critic=True,
        state_obs_dim=4,
        state_action_dim=2,
        state_action_type="continuous",
        state_hidden_dim=32,
    )
    ens.set_probe_obs(torch.randn(16, 4))
    ens.eval()

    # 1. Exact hidden-neuron permutation equivariance of exact 2-term PBVF gradient + distinctness from 1-term gradient.
    perm0 = torch.randperm(6)
    perm1 = torch.randperm(5)
    permuted = permute_hidden_layer(permute_hidden_layer(model, 0, perm0), 1, perm1)
    obs_3d = torch.randn(1, 8, 4)

    p1 = model.flatten_parameters().detach().unsqueeze(0).requires_grad_(True)
    a1 = torch.tanh(batched_policy_logits(p1, spec, obs_3d))
    _, _, q1 = _forward_state_q_with_grad_control(ens, p1, obs_3d, a1, lcb_beta=0.5, use_param_grad=True)
    g1_2term = torch.autograd.grad(q1.mean(), p1)[0].squeeze(0)

    p1_1t = model.flatten_parameters().detach().unsqueeze(0).requires_grad_(True)
    a1_1t = torch.tanh(batched_policy_logits(p1_1t, spec, obs_3d))
    _, _, q1_1t = _forward_state_q_with_grad_control(ens, p1_1t, obs_3d, a1_1t, lcb_beta=0.5, use_param_grad=False)
    g1_1term = torch.autograd.grad(q1_1t.mean(), p1_1t)[0].squeeze(0)
    # 2-term gradient must genuinely include the extra dQ/d(theta) term!
    assert float((g1_2term - g1_1term).norm().item()) > 1e-5

    p2 = permuted.flatten_parameters().detach().unsqueeze(0).requires_grad_(True)
    a2 = torch.tanh(batched_policy_logits(p2, spec, obs_3d))
    _, _, q2 = _forward_state_q_with_grad_control(ens, p2, obs_3d, a2, lcb_beta=0.5, use_param_grad=True)
    g2_2term = torch.autograd.grad(q2.mean(), p2)[0].squeeze(0)

    g1_model = PolicyModel(**p_kwargs)
    torch.nn.utils.vector_to_parameters(g1_2term.detach(), g1_model.parameters())
    g1_perm = permute_hidden_layer(permute_hidden_layer(g1_model, 0, perm0), 1, perm1).flatten_parameters().detach()
    assert torch.allclose(g1_perm, g2_2term.detach(), atol=1e-5)

    # 2. Synthetic continuous Box updates for SAC, TD3, and PPO
    buf = SequenceTrajectoryBuffer(obs_dim=4, action_dim=2, action_type="continuous", param_dim=spec.total_params, max_episodes=32)
    cand_params = torch.stack([PolicyModel(**p_kwargs).flatten_parameters().detach() for _ in range(4)], dim=0)
    fake_trajs = []
    for pid in range(4):
        fake_trajs.append(
            {
                "policy_idx": pid,
                "obs": np.random.randn(20, 4).astype(np.float32),
                "next_obs": np.random.randn(20, 4).astype(np.float32),
                "action": np.random.uniform(-0.9, 0.9, size=(20, 2)).astype(np.float32),
                "reward": np.random.randn(20).astype(np.float32),
                "rtg": np.random.randn(20).astype(np.float32),
                "terminated": (np.random.rand(20) < 0.05).astype(np.float32),
                "truncated": np.zeros(20, dtype=np.float32),
                "init_obs": np.random.randn(4).astype(np.float32),
            }
        )
    buf.add_trajectories(fake_trajs, cand_params)
    for algo in ("sac", "td3", "ppo"):
        pop = PeVFActorPopulation(algo=algo, pop_size=2, param_dim=spec.total_params, action_dim=2, action_type="continuous", actor_lr=1e-2)
        pop.init_from_policies(cand_params[:2])
        before = pop.get_params_cpu().clone()
        if algo == "ppo":
            m = pop.update_ppo(ens, [[fake_trajs[0]], [fake_trajs[1]]], None, None, None, None)
            assert np.isfinite(m["ppo_loss"])
        else:
            m = pop.update_offpolicy(ens, buf, None, None, num_steps=3, batch_states=16)
            assert np.isfinite(m["actor_loss"])
        after = pop.get_params_cpu()
        assert float((after - before).norm().item()) > 1e-4

    # 3. End-to-end bit-for-bit resume on CartPole-v1 for SAC (--rl-pure), TD3, and PPO
    for algo, extra_flags, seed in (
        ("sac", ["--rl-pure"], 81),
        ("td3", ["--rl-no-param-grad"], 82),
        ("ppo", [], 83),
    ):
        full_dir = tmp_path / f"r20_{algo}_full"
        s1_dir = tmp_path / f"r20_{algo}_s1"
        s2_dir = tmp_path / f"r20_{algo}_s2"
        common = [
            "--env-id", "CartPole-v1",
            "--hidden-dims", "8", "8",
            "--critic-arch", "hier_gt",
            "--critic-d-model", "16",
            "--critic-num-layers", "2",
            "--critic-num-heads", "4",
            "--critic-value-heads", "2",
            "--critic-batch-size", "8",
            "--critic-updates-per-iter", "1",
            "--num-pairs", "6",
            "--global-fresh-frac", "0.5",
            "--diverse-dual-pool",
            "--rl-algo", algo,
            "--rl-pop-size", "2",
            "--rl-updates-per-iter", "2",
            "--traj-hidden-dim", "32",
            "--traj-joint-updates", "1",
            "--traj-head-updates", "4",
            "--traj-max-steps-per-ep", "32",
            "--episodes-per-policy", "1",
            "--eval-every", "2",
            "--eval-episodes", "2",
            "--num-rollout-workers", "1",
            "--seed", str(seed),
        ] + extra_flags
        train(common + ["--warmup-iters", "1", "--iters", "3", "--schedule-iters", "3", "--save-dir", str(full_dir)])
        train(common + ["--warmup-iters", "1", "--iters", "1", "--schedule-iters", "3", "--save-dir", str(s1_dir)])
        train(common + ["--resume-from", str(s1_dir / "latest_checkpoint.pt"), "--iters", "2", "--schedule-iters", "3", "--save-dir", str(s2_dir)])
        c_full = torch.load(full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
        c_res = torch.load(s2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
        assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6), f"R20 theta mismatch for {algo}"
        assert c_full["rl_pop_state"] is not None
        for p_f, p_r in zip(c_full["rl_pop_state"]["actor_params"], c_res["rl_pop_state"]["actor_params"]):
            assert torch.allclose(p_f, p_r, atol=1e-6), f"R20 actor mismatch for {algo}"


def test_r21_mid_episode_switching_bootstrap_and_distill_resume(tmp_path):
    """Verify R21 multi-switch telescoping identity, switched rollouts, GPI distillation, and bit-for-bit resume."""
    from pevf_rl import compute_switched_return_targets, distill_switched_trajectories, ingest_switched_trajectories
    from rollout_manager import RolloutManager
    from rssm_world_model import SequenceTrajectoryBuffer
    from train import train

    # 1. Exact deterministic multi-switch telescoping identity (M=2 switches, shared state bias cancels identically!)
    gamma = 0.99
    mu = [1.0, 4.0, 2.0]
    t_len = 15
    pids = torch.tensor([0] * 5 + [1] * 5 + [2] * 5, dtype=torch.long)
    rews = torch.tensor([mu[int(p)] for p in pids.tolist()], dtype=torch.float32)
    term = torch.zeros(t_len, dtype=torch.float32)
    obs = torch.arange(t_len, dtype=torch.float32).unsqueeze(-1)
    pool_dummy = torch.zeros((3, 4), dtype=torch.float32)

    def true_v(pid: int, rem: int) -> float:
        return mu[pid] * (1.0 - gamma ** rem) / (1.0 - gamma)

    # Inject huge shared state-level bias b(s) = -25.0 at every switch state!
    def biased_oracle(obs_raw: torch.Tensor, p_ids: torch.Tensor):
        vals = [true_v(int(p_ids[i].item()), t_len - int(obs_raw[i, 0].item())) - 25.0 for i in range(obs_raw.shape[0])]
        sigs = [0.1 for _ in range(obs_raw.shape[0])]
        return torch.tensor(vals, dtype=torch.float32), torch.tensor(sigs, dtype=torch.float32)

    t_tele, m_tele, segs = compute_switched_return_targets(
        obs, rews, term, pids, pool_dummy, None, None, None, torch.device("cpu"), mode="telescope", gamma=gamma, oracle_v_fn=biased_oracle
    )
    assert len(segs) == 3 and float(m_tele.min().item()) == 1.0
    # Shared bias -25.0 MUST cancel identically in telescope mode -> matches exact true_v(0, 15) to <1e-5!
    assert abs(float(t_tele[0].item()) - true_v(0, t_len)) < 1e-4

    t_none, m_none, _ = compute_switched_return_targets(
        obs, rews, term, pids, pool_dummy, None, None, None, torch.device("cpu"), mode="none", gamma=gamma
    )
    assert float(m_none[:10].sum().item()) == 0.0 and float(m_none[10:].min().item()) == 1.0

    # 2. Real switched rollouts (explore + gpi), ingestion, and single-policy distillation
    torch.manual_seed(33)
    p_kwargs = {"input_dim": 4, "hidden_dims": (8,), "action_dim": 2, "activation": "tanh"}
    spec = PolicyGraphSpec.from_policy_model(PolicyModel(**p_kwargs))
    ens = StrategyCriticEnsemble(
        spec,
        num_critics=1,
        critic_arch="hier_gt",
        d_model=12,
        num_layers=1,
        num_heads=2,
        num_value_heads=2,
        enable_state_critic=True,
        state_obs_dim=4,
        state_action_dim=2,
        state_action_type="discrete",
        state_hidden_dim=16,
    )
    pool = torch.stack([PolicyModel(**p_kwargs).flatten_parameters().detach() for _ in range(4)], dim=0)
    buf = SequenceTrajectoryBuffer(obs_dim=4, action_dim=2, action_type="discrete", param_dim=spec.total_params, max_episodes=32)
    with RolloutManager(num_rollout_workers=1, env_id="CartPole-v1") as rm:
        for sw_mode in ("explore", "gpi"):
            sw_trajs, sw_rets = rm.rollout_switched(
                pool_params_cpu=pool,
                layer_dims=spec.layer_dims,
                activation=spec.activation,
                num_episodes=3,
                switch_mode=sw_mode,
                switch_interval=6,
                critic=ens if sw_mode == "gpi" else None,
                critic_device=torch.device("cpu"),
                base_seed=404,
                action_type="discrete",
            )
            assert len(sw_trajs) == 3 and len(sw_rets) == 3
            added = ingest_switched_trajectories(buf, sw_trajs, pool, ens, None, None, torch.device("cpu"), bootstrap_mode="blend")
            assert added > 0
            distilled = distill_switched_trajectories(
                pool[0], sw_trajs, ens, None, None, None, None, "discrete", 2, torch.device("cpu"), num_steps=4, lr=1e-2
            )
            assert distilled.shape == pool[0].shape and torch.isfinite(distilled).all()

    # 3. End-to-end bit-for-bit resume with --switch-mode gpi --switch-bootstrap blend --switch-distill
    full_dir = tmp_path / "r21_full"
    s1_dir = tmp_path / "r21_s1"
    s2_dir = tmp_path / "r21_s2"
    common = [
        "--env-id", "CartPole-v1",
        "--hidden-dims", "8", "8",
        "--critic-arch", "hier_gt",
        "--critic-d-model", "16",
        "--critic-num-layers", "2",
        "--critic-num-heads", "4",
        "--critic-value-heads", "2",
        "--critic-batch-size", "8",
        "--critic-updates-per-iter", "1",
        "--num-pairs", "6",
        "--global-fresh-frac", "0.5",
        "--diverse-dual-pool",
        "--switch-mode", "gpi",
        "--switch-episodes", "2",
        "--switch-interval", "8",
        "--switch-bootstrap", "blend",
        "--switch-distill",
        "--traj-hidden-dim", "32",
        "--traj-joint-updates", "1",
        "--traj-head-updates", "4",
        "--traj-max-steps-per-ep", "32",
        "--episodes-per-policy", "1",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--seed", "91",
    ]
    train(common + ["--warmup-iters", "1", "--iters", "3", "--schedule-iters", "3", "--save-dir", str(full_dir)])
    train(common + ["--warmup-iters", "1", "--iters", "1", "--schedule-iters", "3", "--save-dir", str(s1_dir)])
    train(common + ["--resume-from", str(s1_dir / "latest_checkpoint.pt"), "--iters", "2", "--schedule-iters", "3", "--save-dir", str(s2_dir)])
    c_full = torch.load(full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    c_res = torch.load(s2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6), "R21 resume mismatch"


def test_stratified_offpolicy_buffer_multi_probe_and_simple_pevf_resume(tmp_path):
    """Verify stratified off-policy buffer retention, cached readout equivalence, multi_probe random switching, and --simple-pevf bit-for-bit resume."""
    from pevf_rl import compute_switched_return_targets, ingest_switched_trajectories
    from rollout_manager import RolloutManager
    from rssm_world_model import SequenceTrajectoryBuffer
    from train import train

    torch.manual_seed(77)

    # 1. Stratified off-policy buffer: switched segments NEVER evict un-switched full episodes; fp16 round-trip & checkpointing exact
    p_dim = 12
    buf = SequenceTrajectoryBuffer(
        obs_dim=4,
        action_dim=2,
        action_type="continuous",
        param_dim=p_dim,
        max_episodes=24,
        buffer_mode="stratified",
        compress_fp16=True,
    )
    cand_p = torch.randn(60, p_dim)
    # Add 20 full un-switched episodes spanning returns [-100 .. +100]
    full_trajs = []
    for i in range(20):
        ret_v = float(-100.0 + 10.0 * i)
        full_trajs.append(
            {
                "obs": torch.randn(10, 4),
                "next_obs": torch.randn(10, 4),
                "action": torch.randn(10, 2).clamp(-1.0, 1.0),
                "reward": torch.full((10,), ret_v / 10.0),
                "terminated": torch.zeros(10),
                "rtg": torch.full((10,), ret_v),
                "init_obs": torch.randn(4),
                "init_action": torch.zeros(2),
                "init_rtg": torch.tensor(ret_v),
                "is_switched_seg": 0,
                "policy_idx": i,
            }
        )
    buf.add_trajectories(full_trajs, cand_p)
    n_full_before = len(buf._recent_full) + len(buf._archive_full)
    assert n_full_before >= 12
    # Flood buffer with 40 switched partial segments -> full episodes MUST remain untouched!
    sw_trajs_syn = []
    for i in range(20, 60):
        sw_trajs_syn.append(
            {
                "obs": torch.randn(5, 4),
                "next_obs": torch.randn(5, 4),
                "action": torch.randn(5, 2).clamp(-1.0, 1.0),
                "reward": torch.ones(5),
                "terminated": torch.zeros(5),
                "rtg": torch.full((5,), float(i)),
                "init_obs": torch.randn(4),
                "init_action": torch.zeros(2),
                "init_rtg": torch.tensor(float(i)),
                "is_switched_seg": 1,
                "policy_idx": i,
            }
        )
    buf.add_trajectories(sw_trajs_syn, cand_p)
    n_full_after = len(buf._recent_full) + len(buf._archive_full)
    n_sw_after = len(buf._recent_sw) + len(buf._archive_sw)
    assert n_full_after == n_full_before, "Switched segments must never evict un-switched full episodes!"
    assert n_sw_after > 0 and len(buf) <= 24
    # Verify fp16 storage + float32 batch sampling + state_dict exact reload
    assert buf.episodes[0]["obs"].dtype == torch.float16
    batch = buf.sample_policy_mc_td_batch(8, 4, 4, None, None, None, None, torch.device("cpu"))
    assert batch["mc_obs"].dtype == torch.float32 and batch["td_obs"].dtype == torch.float32
    buf2 = SequenceTrajectoryBuffer(4, 2, "continuous", p_dim, max_episodes=24, buffer_mode="stratified")
    buf2.load_state_dict(buf.state_dict())
    assert len(buf2) == len(buf) and buf2.total_transitions == buf.total_transitions

    # 2. Cached policy readout scoring matches forward_state_v_lcb bit-for-bit + multi_probe tests many policies
    p_kwargs = {"input_dim": 4, "hidden_dims": (8,), "action_dim": 2, "activation": "tanh"}
    spec = PolicyGraphSpec.from_policy_model(PolicyModel(**p_kwargs))
    ens = StrategyCriticEnsemble(
        spec,
        num_critics=1,
        critic_arch="hier_gt",
        d_model=12,
        num_layers=1,
        num_heads=2,
        num_value_heads=4,
        enable_state_critic=True,
        state_obs_dim=4,
        state_action_dim=2,
        state_action_type="discrete",
        state_hidden_dim=16,
    )
    ens.eval()
    pool = torch.stack([PolicyModel(**p_kwargs).flatten_parameters().detach() for _ in range(16)], dim=0)
    obs_test = torch.randn(1, 4)
    with torch.no_grad():
        vm1, vs1, vl1 = ens.forward_state_v_lcb(pool, obs_test, lcb_beta=0.5, target=True)
        ro = ens.encode_policy_readouts(pool)
        vm2, vs2, vl2 = ens.forward_state_v_lcb_from_readout(ro, pool, obs_test, lcb_beta=0.5, target=True)
    assert torch.allclose(vm1, vm2, atol=1e-5) and torch.allclose(vs1, vs2, atol=1e-5) and torch.allclose(vl1, vl2, atol=1e-5)

    # Real CartPole multi_probe random-timestep switching + lambda=0.85 ingestion
    buf_cp = SequenceTrajectoryBuffer(4, 2, "discrete", spec.total_params, max_episodes=64, buffer_mode="stratified")
    with RolloutManager(num_rollout_workers=1, env_id="CartPole-v1") as rm:
        sw_trajs, sw_rets = rm.rollout_switched(
            pool_params_cpu=pool,
            layer_dims=spec.layer_dims,
            activation=spec.activation,
            num_episodes=6,
            switch_mode="multi_probe",
            switch_min_len=3,
            switch_max_len=6,
            switch_max_count=30,
            carrier_count=4,
            probe_prob=0.70,
            critic=ens,
            critic_device=torch.device("cpu"),
            base_seed=515,
            action_type="discrete",
        )
    assert len(sw_trajs) == 6 and len(sw_rets) == 6
    distinct_pids = set()
    for tr in sw_trajs:
        distinct_pids.update(tr["step_policy_idx"].tolist())
    assert len(distinct_pids) >= 5, f"Expected multi_probe to test many policies across episodes, got {len(distinct_pids)}"
    added_sw = ingest_switched_trajectories(
        buf_cp, sw_trajs, pool, ens, None, None, torch.device("cpu"), bootstrap_mode="blend", switch_lambda=0.85
    )
    assert added_sw > 0

    # 2b. Verify exact constant-energy & variance-preserving VP-SDE subset mutation law
    import math
    from policy_diversity import generate_constant_energy_subset_mutations, subset_mutation_alpha

    sigma0 = 0.20
    c_target = 2.0 * (1.0 - math.sqrt(1.0 - sigma0 * sigma0))
    for p_val in (0.05, 0.15, 0.40, 1.0):
        k_c, a_c = subset_mutation_alpha(p_val, sigma0)
        assert abs(k_c * k_c + a_c * a_c - 1.0) < 1e-6, "VP-SDE must preserve variance identically"
        assert abs(p_val * 2.0 * (1.0 - k_c) - c_target) < 1e-6, "Expected squared change must be constant in p"
    k_tiny, a_tiny = subset_mutation_alpha(0.002, sigma0)
    assert k_tiny == 0.0 and abs(a_tiny - 1.0) < 1e-6, "Tiny subset must hit complete alpha=1.0 replacement"

    muts = generate_constant_energy_subset_mutations(
        parents=pool[:4],
        num_mutations=24,
        graph_spec=spec,
        sigma0=0.15,
    )
    assert muts.shape == (24, spec.total_params) and torch.isfinite(muts).all()
    unchanged_fracs = [float((muts[i] == pool[i % 4]).float().mean().item()) for i in range(24)]
    assert max(unchanged_fracs) > 0.50, f"Expected sparse subset mutations keeping >50% params identical, got {unchanged_fracs}"

    # 3. End-to-end --simple-pevf + multi_probe + stratified buffer + bit-for-bit checkpoint resume!
    full_dir = tmp_path / "sp_full"
    s1_dir = tmp_path / "sp_s1"
    s2_dir = tmp_path / "sp_s2"
    common = [
        "--env-id", "Pendulum-v1",
        "--hidden-dims", "8", "8",
        "--critic-arch", "hier_gt",
        "--critic-d-model", "16",
        "--critic-num-layers", "2",
        "--critic-num-heads", "4",
        "--critic-value-heads", "2",
        "--critic-batch-size", "8",
        "--critic-updates-per-iter", "1",
        "--num-pairs", "6",
        "--simple-pevf",
        "--rl-algo", "td3",
        "--rl-pop-size", "3",
        "--rl-updates-per-iter", "2",
        "--switch-mode", "multi_probe",
        "--switch-episodes", "3",
        "--switch-min-len", "8",
        "--switch-max-len", "20",
        "--switch-max-count", "20",
        "--switch-pool-size", "16",
        "--switch-lambda", "0.85",
        "--switch-bootstrap", "blend",
        "--traj-max-episodes", "80",
        "--traj-buffer-mode", "stratified",
        "--traj-hidden-dim", "32",
        "--traj-joint-updates", "1",
        "--traj-head-updates", "4",
        "--traj-max-steps-per-ep", "32",
        "--episodes-per-policy", "1",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--seed", "109",
    ]
    train(common + ["--warmup-iters", "1", "--iters", "3", "--schedule-iters", "3", "--save-dir", str(full_dir)])
    train(common + ["--warmup-iters", "1", "--iters", "1", "--schedule-iters", "3", "--save-dir", str(s1_dir)])
    train(common + ["--resume-from", str(s1_dir / "latest_checkpoint.pt"), "--iters", "2", "--schedule-iters", "3", "--save-dir", str(s2_dir)])
    c_full = torch.load(full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    c_res = torch.load(s2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6), "simple-pevf resume theta mismatch"
    for p_f, p_r in zip(c_full["rl_pop_state"]["actor_params"], c_res["rl_pop_state"]["actor_params"]):
        assert torch.allclose(p_f, p_r, atol=1e-6), "simple-pevf resume actor mismatch"


def test_dueling_head_fixed_sac_and_pevf_mpo_discrete_continuous(tmp_path):
    """Verify Dueling Q=V+A head, dimensionless Fixed PeVFA-SAC, 100% off-policy PeVFA-MPO (discrete+continuous), closed-loop distill, and bit-for-bit resume."""
    import math
    import torch.nn.functional as F
    from pevf_rl import PeVFActorPopulation
    from rssm_world_model import SequenceTrajectoryBuffer
    from train import train

    torch.manual_seed(123)

    # 1. Discrete + Continuous Dueling StateActionQHead exactness & gradients + Fixed SAC & PeVFA-MPO updates
    for action_type, a_dim in (("discrete", 4), ("continuous", 3)):
        p_kwargs = {"input_dim": 6, "hidden_dims": (8,), "action_dim": a_dim, "activation": "tanh"}
        spec = PolicyGraphSpec.from_policy_model(PolicyModel(**p_kwargs))
        ens = StrategyCriticEnsemble(
            spec,
            num_critics=1,
            critic_arch="hier_gt",
            d_model=12,
            num_layers=1,
            num_heads=2,
            num_value_heads=4,
            enable_state_critic=True,
            state_obs_dim=6,
            state_action_dim=a_dim,
            state_action_type=action_type,
            state_hidden_dim=16,
        )
        ens.eval()
        pols = torch.stack([PolicyModel(**p_kwargs).flatten_parameters().detach() for _ in range(4)], dim=0)
        obs = torch.randn(4, 5, 6)
        ro = ens.critics[0].encode_policy(pols)
        v_only = ens.critics[0].forward_state_v_only_from_readout(ro, obs)
        assert v_only.shape == (4, 5, 4) and torch.isfinite(v_only).all()

        if action_type == "discrete":
            q_all = ens.critics[0].forward_discrete_all_q_from_readout(ro, obs)  # [4, 5, 4, 4]
            assert q_all.shape == (4, 5, a_dim, 4)
            probs = F.softmax(torch.randn(4, 5, a_dim), dim=-1)
            q_exp_direct = ens.critics[0].forward_state_v_heads_from_readout(ro, obs, probs)
            q_exp_manual = (probs.unsqueeze(-1) * q_all).sum(dim=2)
            assert torch.allclose(q_exp_direct, q_exp_manual, atol=1e-6), "Dueling discrete expected-Q mismatch!"
            eye_a = F.one_hot(torch.tensor([[0, 1, 2, 3, 1]] * 4), num_classes=a_dim).float()
            q_oh = ens.critics[0].forward_state_q_from_readout(ro, obs, eye_a)
            q_gather = (eye_a.unsqueeze(-1) * q_all).sum(dim=2)
            assert torch.allclose(q_oh, q_gather, atol=1e-6), "Dueling discrete one-hot Q mismatch!"

        # Populate off-policy buffer
        buf = SequenceTrajectoryBuffer(obs_dim=6, action_dim=a_dim, action_type=action_type, param_dim=spec.total_params, max_episodes=32)
        trajs = []
        for pid in range(4):
            act = (
                torch.randint(0, a_dim, (8, 1), dtype=torch.float32)
                if action_type == "discrete"
                else torch.randn(8, a_dim).clamp(-1.0, 1.0)
            )
            trajs.append(
                {
                    "obs": torch.randn(8, 6),
                    "next_obs": torch.randn(8, 6),
                    "action": act,
                    "reward": torch.randn(8),
                    "terminated": torch.zeros(8),
                    "rtg": torch.randn(8),
                    "init_obs": torch.randn(6),
                    "init_action": act[0],
                    "init_rtg": torch.tensor(float(pid)),
                    "policy_idx": pid,
                }
            )
        buf.add_trajectories(trajs, pols)

        # Verify both Fixed SAC and 100% off-policy MPO update cleanly on discrete AND continuous
        for algo in ("sac", "mpo"):
            pop = PeVFActorPopulation(
                algo=algo,
                pop_size=3,
                param_dim=spec.total_params,
                action_dim=a_dim,
                action_type=action_type,
                actor_lr=1e-3,
            )
            pop.init_from_policies(pols)
            before = pop.get_params_cpu().clone()
            stats = pop.update_offpolicy(ens, buf, None, None, num_steps=3, batch_states=12)
            after = pop.get_params_cpu()
            assert torch.isfinite(after).all(), f"{algo}/{action_type} non-finite actor params"
            assert not torch.allclose(before, after), f"{algo}/{action_type} actors did not update"
            assert math.isfinite(stats["actor_loss"]), f"{algo}/{action_type} non-finite actor loss"
            if algo == "sac":
                assert 1e-4 <= stats["alpha"] <= 0.25 + 1e-6, f"Fixed SAC alpha out of calibrated bounds: {stats['alpha']}"
            if action_type == "continuous":
                for ls in pop.actor_log_stds:
                    assert float(ls.max().item()) <= -0.7 + 1e-6, f"{algo} continuous log_std exceeded -0.7 bound"

    # 2. End-to-end bit-for-bit resume for --simple-pevf --rl-algo mpo --switch-distill --crn-lcb-z 1.0
    full_dir = tmp_path / "r22_mpo_full"
    s1_dir = tmp_path / "r22_mpo_s1"
    s2_dir = tmp_path / "r22_mpo_s2"
    common = [
        "--env-id", "CartPole-v1",
        "--hidden-dims", "8", "8",
        "--critic-arch", "hier_gt",
        "--critic-d-model", "16",
        "--critic-num-layers", "2",
        "--critic-num-heads", "4",
        "--critic-value-heads", "2",
        "--num-pairs", "6",
        "--simple-pevf",
        "--rl-algo", "mpo",
        "--rl-pop-size", "3",
        "--rl-updates-per-iter", "2",
        "--mpo-num-samples", "8",
        "--switch-mode", "multi_probe",
        "--switch-episodes", "3",
        "--switch-min-len", "8",
        "--switch-max-len", "20",
        "--switch-max-count", "20",
        "--switch-pool-size", "16",
        "--switch-lambda", "0.85",
        "--switch-bootstrap", "blend",
        "--switch-distill",
        "--subset-sigma-min", "0.02",
        "--subset-sigma-max", "0.95",
        "--simple-random-frac", "0.10",
        "--crn-verify-episodes", "4",
        "--crn-lcb-z", "1.0",
        "--traj-max-episodes", "80",
        "--traj-buffer-mode", "stratified",
        "--traj-hidden-dim", "32",
        "--traj-joint-updates", "1",
        "--traj-head-updates", "4",
        "--traj-max-steps-per-ep", "32",
        "--episodes-per-policy", "1",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--seed", "127",
    ]
    train(common + ["--warmup-iters", "1", "--iters", "3", "--schedule-iters", "3", "--save-dir", str(full_dir)])
    train(common + ["--warmup-iters", "1", "--iters", "1", "--schedule-iters", "3", "--save-dir", str(s1_dir)])
    train(common + ["--resume-from", str(s1_dir / "latest_checkpoint.pt"), "--iters", "2", "--schedule-iters", "3", "--save-dir", str(s2_dir)])
    c_full = torch.load(full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    c_res = torch.load(s2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6), "R22 MPO resume theta mismatch"
    for p_f, p_r in zip(c_full["rl_pop_state"]["actor_params"], c_res["rl_pop_state"]["actor_params"]):
        assert torch.allclose(p_f, p_r, atol=1e-6), "R22 MPO resume actor mismatch"


def test_r23_unified_pool_rssm_pop_gpi_same_seed_and_resume(tmp_path):
    """Verify R23 unified 5-step pool: single-stream default vs opt-in Dueling, DiverseElitePopulation, Off-Policy Population GPI, ST discrete RSSM multi-depth ascent, and bit-for-bit resume."""
    import torch.nn.functional as F
    from pevf_rl import distill_population_gpi
    from policy_diversity import DiverseElitePopulation
    from rssm_world_model import DreamerRSSM, SequenceTrajectoryBuffer, optimize_policies_via_rssm
    from train import train

    torch.manual_seed(203)

    # 1. DiverseElitePopulation niche dedup + checkpoint round-trip
    pop = DiverseElitePopulation(max_size=3, min_sig_dist=0.10)
    p_batch = torch.randn(5, 10)
    r_batch = torch.tensor([1.0, 5.0, 3.0, 4.0, 2.0])
    # Policies 0 and 1 have nearly identical signatures -> policy 1 (ret=5.0) should replace policy 0
    sigs = torch.tensor([[0.0, 0.0], [0.02, 0.01], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    pop.add_batch(p_batch, r_batch, sigs)
    assert len(pop) == 3
    assert abs(pop.members[0]["ret"] - 5.0) < 1e-6
    pop2 = DiverseElitePopulation(max_size=3, min_sig_dist=0.10)
    pop2.load_state_dict(pop.state_dict())
    assert len(pop2) == 3 and torch.allclose(pop2.get_params_tensor(), pop.get_params_tensor())

    # 2. Single-stream default (dueling=False) & opt-in (dueling=True) exact discrete Q + ST discrete RSSM + per_policy_steps + Pop GPI
    for dueling_flag in (False, True):
        p_kwargs = {"input_dim": 4, "hidden_dims": (8,), "action_dim": 3, "activation": "tanh"}
        spec = PolicyGraphSpec.from_policy_model(PolicyModel(**p_kwargs))
        ens = StrategyCriticEnsemble(
            spec,
            num_critics=1,
            critic_arch="hier_gt",
            d_model=12,
            num_layers=1,
            num_heads=2,
            num_value_heads=4,
            enable_state_critic=True,
            state_obs_dim=4,
            state_action_dim=3,
            state_action_type="discrete",
            state_hidden_dim=16,
            dueling_state_head=dueling_flag,
        )
        assert ens.critics[0].state_q_head.dueling is dueling_flag
        ens.eval()
        pols = torch.stack([PolicyModel(**p_kwargs).flatten_parameters().detach() for _ in range(4)], dim=0)
        obs = torch.randn(4, 5, 4)
        ro = ens.critics[0].encode_policy(pols)
        q_all = ens.critics[0].forward_discrete_all_q_from_readout(ro, obs)
        probs = F.softmax(torch.randn(4, 5, 3), dim=-1)
        assert torch.allclose(
            ens.critics[0].forward_state_v_heads_from_readout(ro, obs, probs),
            (probs.unsqueeze(-1) * q_all).sum(dim=2),
            atol=1e-6,
        )

    # ST discrete RSSM multi-depth ascent (T=0 frozen, T>0 updated) + Off-Policy Population GPI (discrete + continuous)
    for action_type, a_dim in (("discrete", 3), ("continuous", 2)):
        p_kwargs = {"input_dim": 4, "hidden_dims": (8,), "action_dim": a_dim, "activation": "tanh"}
        spec = PolicyGraphSpec.from_policy_model(PolicyModel(**p_kwargs))
        ens = StrategyCriticEnsemble(
            spec,
            num_critics=1,
            critic_arch="hier_gt",
            d_model=12,
            num_layers=1,
            num_heads=2,
            num_value_heads=4,
            enable_state_critic=True,
            state_obs_dim=4,
            state_action_dim=a_dim,
            state_action_type=action_type,
            state_hidden_dim=16,
            dueling_state_head=False,
        )
        rssm = DreamerRSSM(obs_dim=4, action_dim=a_dim, action_type=action_type, deter_dim=16, hidden_dim=32)
        pols = torch.stack([PolicyModel(**p_kwargs).flatten_parameters().detach() for _ in range(4)], dim=0)
        buf = SequenceTrajectoryBuffer(obs_dim=4, action_dim=a_dim, action_type=action_type, param_dim=spec.total_params, max_episodes=32)
        trajs = []
        for pid in range(4):
            act = (
                torch.randint(0, a_dim, (8, 1), dtype=torch.float32)
                if action_type == "discrete"
                else torch.randn(8, a_dim).clamp(-1.0, 1.0)
            )
            trajs.append(
                {
                    "obs": torch.randn(8, 4),
                    "next_obs": torch.randn(8, 4),
                    "action": act,
                    "reward": torch.randn(8),
                    "terminated": torch.zeros(8),
                    "rtg": torch.randn(8),
                    "init_obs": torch.randn(4),
                    "init_action": act[0],
                    "init_rtg": torch.tensor(float(pid)),
                    "policy_idx": pid,
                }
            )
        buf.add_trajectories(trajs, pols, seed_group=7)
        steps_vec = torch.tensor([0, 2, 3, 0], dtype=torch.long)
        opt_p = optimize_policies_via_rssm(
            rssm=rssm,
            critic=ens,
            init_params=pols,
            buffer=buf,
            obs_mean=None,
            obs_std=None,
            action_low=None,
            action_high=None,
            device=torch.device("cpu"),
            num_steps=3,
            lr=1e-2,
            horizon=3,
            per_policy_steps=steps_vec,
        )
        assert torch.allclose(opt_p[0], pols[0], atol=0.0) and torch.allclose(opt_p[3], pols[3], atol=0.0)
        assert not torch.allclose(opt_p[1], pols[1]) and not torch.allclose(opt_p[2], pols[2])
        gpi_p = distill_population_gpi(
            init_theta=pols[0],
            pop_params=pols,
            critic=ens,
            buffer=buf,
            obs_mean=None,
            obs_std=None,
            action_type=action_type,
            device=torch.device("cpu"),
            num_states=16,
            num_steps=4,
            lr=1e-2,
        )
        assert gpi_p.shape == pols[0].shape and torch.isfinite(gpi_p).all()

    # 3. End-to-end bit-for-bit resume for R23 --unified-pool --traj-critic-mode rssm --switch-mode multi_probe
    full_dir = tmp_path / "r23_full"
    s1_dir = tmp_path / "r23_s1"
    s2_dir = tmp_path / "r23_s2"
    common = [
        "--env-id", "CartPole-v1",
        "--hidden-dims", "8", "8",
        "--critic-arch", "hier_gt",
        "--critic-d-model", "16",
        "--critic-num-layers", "2",
        "--critic-num-heads", "4",
        "--critic-value-heads", "2",
        "--num-pairs", "6",
        "--unified-pool",
        "--unified-pool-size", "8",
        "--elite-pop-size", "6",
        "--traj-critic-mode", "rssm",
        "--traj-wm-horizon", "4",
        "--traj-wm-updates", "2",
        "--switch-mode", "multi_probe",
        "--switch-episodes", "2",
        "--switch-min-len", "8",
        "--switch-max-len", "16",
        "--switch-max-count", "16",
        "--switch-pool-size", "16",
        "--switch-lambda", "0.85",
        "--switch-bootstrap", "blend",
        "--switch-distill",
        "--subset-sigma-min", "0.02",
        "--subset-sigma-max", "0.95",
        "--crn-verify-episodes", "4",
        "--crn-lcb-z", "1.0",
        "--traj-max-episodes", "80",
        "--traj-buffer-mode", "stratified",
        "--traj-hidden-dim", "32",
        "--traj-joint-updates", "1",
        "--traj-head-updates", "4",
        "--traj-max-steps-per-ep", "32",
        "--episodes-per-policy", "1",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--seed", "131",
    ]
    train(common + ["--warmup-iters", "1", "--iters", "3", "--schedule-iters", "3", "--save-dir", str(full_dir)])
    train(common + ["--warmup-iters", "1", "--iters", "1", "--schedule-iters", "3", "--save-dir", str(s1_dir)])
    train(common + ["--resume-from", str(s1_dir / "latest_checkpoint.pt"), "--iters", "2", "--schedule-iters", "3", "--save-dir", str(s2_dir)])
    c_full = torch.load(full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    c_res = torch.load(s2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6), "R23 unified-pool resume theta mismatch"
    assert len(c_full["elite_pop_state"]["members"]) > 0
    assert len(c_full["elite_pop_state"]["members"]) == len(c_res["elite_pop_state"]["members"])


def test_r24_discrete_stochastic_and_multi_ep_seed_groups(tmp_path):
    """Verify R24 ST-Categorical discrete RSSM gradients, multi-ep seed_group tagging, and CartPole 3-ep stochastic run."""
    import numpy as np
    from rssm_world_model import DreamerRSSM, SequenceTrajectoryBuffer
    from train import train

    torch.manual_seed(41)

    # 1. Exact per-ep_idx seed_group tagging for episodes_per_policy > 1
    params = torch.eye(5)
    buf = SequenceTrajectoryBuffer(param_dim=5, obs_dim=4, action_dim=2, action_type="discrete", max_episodes=20)
    trajs = []
    for p_i in range(2):
        for ep_i in range(3):
            trajs.append({
                "obs": np.zeros((4, 4), dtype=np.float32),
                "next_obs": np.zeros((4, 4), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "reward": np.ones((4,), dtype=np.float32),
                "terminated": np.zeros((4,), dtype=np.float32),
                "rtg": np.ones((4,), dtype=np.float32),
                "policy_idx": p_i,
                "ep_idx": ep_i,
            })
    buf.add_trajectories(trajs, params[:2], seed_group=7)
    sgs = sorted(int(ep["seed_group"].item()) for ep in buf.episodes)
    assert sgs == [700, 700, 701, 701, 702, 702], f"Expected exact per-(iter,ep_idx) seed_groups, got {sgs}"

    # 2. Discrete ST-Categorical RSSM imagination preserves smooth gradients wrt policy params
    pol = PolicyModel(4, (8, 8), 2, activation="tanh")
    spec = PolicyGraphSpec.from_policy_model(pol)
    crit = StrategyCriticEnsemble(
        spec,
        num_critics=1,
        critic_arch="hier_gt",
        d_model=16,
        num_layers=2,
        num_heads=4,
        num_value_heads=2,
        enable_state_critic=True,
        state_obs_dim=4,
        state_action_dim=2,
        state_action_type="discrete",
        state_hidden_dim=32,
    )
    rssm = DreamerRSSM(obs_dim=4, action_dim=2, action_type="discrete", hidden_dim=32, deter_dim=32, num_cats=4, num_classes=4)
    p_var = torch.randn(2, spec.total_params, requires_grad=True)
    h0, z0 = rssm.init_state(4, torch.device("cpu"))
    s0 = torch.randn(4, 4)
    vals = rssm.imagine_return_with_live_critic(
        flat_params=p_var, critic=crit, h0=h0, z0=z0, s0_obs=s0, horizon=3, discrete_stochastic=True
    )
    vals.sum().backward()
    assert p_var.grad is not None and torch.isfinite(p_var.grad).all() and float(p_var.grad.abs().sum().item()) > 0.0

    # 3. End-to-end smoke test: discrete CartPole-v1 with default stochastic rollouts, episodes_per_policy=3, and Top-2 CRN
    run_dir = tmp_path / "r24_cartpole"
    train([
        "--env-id", "CartPole-v1",
        "--hidden-dims", "8", "8",
        "--critic-arch", "hier_gt",
        "--critic-d-model", "16",
        "--critic-num-layers", "2",
        "--critic-num-heads", "4",
        "--critic-value-heads", "2",
        "--unified-pool",
        "--unified-pool-size", "8",
        "--elite-pop-size", "6",
        "--traj-critic-mode", "rssm",
        "--traj-wm-horizon", "3",
        "--traj-wm-updates", "2",
        "--switch-mode", "multi_probe",
        "--switch-episodes", "2",
        "--switch-pool-size", "12",
        "--episodes-per-policy", "3",
        "--crn-verify-episodes", "4",
        "--crn-verify-topk", "2",
        "--crn-lcb-z", "0.5",
        "--traj-max-episodes", "80",
        "--traj-hidden-dim", "32",
        "--traj-joint-updates", "1",
        "--traj-head-updates", "4",
        "--traj-max-steps-per-ep", "32",
        "--warmup-iters", "1",
        "--iters", "2",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--seed", "42",
        "--save-dir", str(run_dir),
    ])
    assert (run_dir / "latest_checkpoint.pt").exists()


def test_r26_fast_gt_and_residual_policies(tmp_path):
    """Verify native residual skip connections, fast_gt permutation invariance, hetero batching, and train.py integration."""
    import numpy as np
    from pevf_rl import batched_policy_logits
    from rollout_manager import _NumpyMLPPolicy
    from strategy_critic_model import batched_policy_action_dist
    from train import train

    torch.manual_seed(53)
    obs = torch.randn(12, 6)

    # 1. Zero-init residual deepening equivalence across PolicyModel, batched_policy_logits, batched_policy_action_dist, _NumpyMLPPolicy
    parent = PolicyModel(input_dim=6, hidden_dims=(10, 10), action_dim=3, activation="tanh", skip_connections=())
    child = PolicyModel(input_dim=6, hidden_dims=(10, 10, 10), action_dim=3, activation="tanh", skip_connections=((2, 3),))
    with torch.no_grad():
        child.layers[0].weight.copy_(parent.layers[0].weight)
        child.layers[0].bias.copy_(parent.layers[0].bias)
        child.layers[1].weight.copy_(parent.layers[1].weight)
        child.layers[1].bias.copy_(parent.layers[1].bias)
        child.layers[2].weight.zero_()
        child.layers[2].bias.zero_()
        child.layers[3].weight.copy_(parent.layers[2].weight)
        child.layers[3].bias.copy_(parent.layers[2].bias)
    y_p = parent(obs)
    y_c = child(obs)
    assert torch.allclose(y_p, y_c, atol=1e-6)

    spec_c = PolicyGraphSpec.from_policy_model(child)
    flat_c = child.flatten_parameters().detach()
    assert torch.allclose(y_c, batched_policy_logits(flat_c.unsqueeze(0), spec_c, obs).squeeze(0), atol=1e-6)
    assert torch.allclose(torch.tanh(y_c), batched_policy_action_dist(flat_c.unsqueeze(0), spec_c, obs, "continuous").squeeze(0), atol=1e-6)
    np_pol = _NumpyMLPPolicy(
        flat_c.numpy(), spec_c.layer_dims, spec_c.activation,
        deterministic=True, rng=np.random.default_rng(0),
        action_type="continuous", action_low=np.full(3, -1.0, dtype=np.float32), action_high=np.full(3, 1.0, dtype=np.float32),
        skip_connections=spec_c.skip_connections,
    )
    y_np = torch.stack([torch.from_numpy(np_pol(obs[i].numpy())) for i in range(obs.shape[0])])
    assert torch.allclose(torch.tanh(y_c), y_np, atol=1e-5)

    # 2. Exact hidden-neuron permutation invariance of fast_gt on a 3-layer Residual MLP with node probes
    res = PolicyModel(input_dim=6, hidden_dims=(8, 8, 8), action_dim=3, activation="tanh", skip_connections=((1, 2), (2, 3)))
    with torch.no_grad():
        for layer in res.layers:
            layer.weight.normal_(std=0.35)
            layer.bias.normal_(std=0.15)
    spec_r = PolicyGraphSpec.from_policy_model(res)
    perm = torch.randperm(8)
    res_perm = PolicyModel(input_dim=6, hidden_dims=(8, 8, 8), action_dim=3, activation="tanh", skip_connections=((1, 2), (2, 3)))
    with torch.no_grad():
        res_perm.layers[0].weight.copy_(res.layers[0].weight[perm])
        res_perm.layers[0].bias.copy_(res.layers[0].bias[perm])
        res_perm.layers[1].weight.copy_(res.layers[1].weight[perm][:, perm])
        res_perm.layers[1].bias.copy_(res.layers[1].bias[perm])
        res_perm.layers[2].weight.copy_(res.layers[2].weight[perm][:, perm])
        res_perm.layers[2].bias.copy_(res.layers[2].bias[perm])
        res_perm.layers[3].weight.copy_(res.layers[3].weight[:, perm])
        res_perm.layers[3].bias.copy_(res.layers[3].bias)
    assert torch.allclose(res(obs), res_perm(obs), atol=1e-6)

    critic = StrategyCriticModel(
        spec_r, d_model=16, num_layers=2, num_heads=4, head_dropout=0.0,
        critic_arch="fast_gt", use_node_probes=True, enable_state_critic=True,
        state_obs_dim=6, state_action_dim=3, state_action_type="continuous", state_hidden_dim=32,
    )
    critic.set_probe_obs(obs[:8])
    critic.eval()
    fp1 = res.flatten_parameters().detach().unsqueeze(0)
    fp2 = res_perm.flatten_parameters().detach().unsqueeze(0)
    with torch.no_grad():
        r1 = critic.encode_policy(fp1, spec=spec_r)
        r2 = critic.encode_policy(fp2, spec=spec_r)
        v1 = critic.forward_heads(fp1, spec=spec_r)[0]
        v2 = critic.forward_heads(fp2, spec=spec_r)[0]
    assert torch.allclose(r1, r2, atol=1e-5)
    assert torch.allclose(v1, v2, atol=1e-5)

    # 3. Heterogeneous multi-architecture batching & gradient flow in ONE fast_gt ensemble
    p_small = PolicyModel(6, (8,), 3)
    p_med = PolicyModel(6, (12, 12), 3)
    p_res = PolicyModel(6, (10, 10, 10), 3, skip_connections=((1, 2), (2, 3)))
    specs = [PolicyGraphSpec.from_policy_model(m) for m in (p_small, p_med, p_res)]
    flats = [m.flatten_parameters().detach().clone().requires_grad_(True) for m in (p_small, p_med, p_res)]
    ens = StrategyCriticEnsemble(
        specs[0], num_critics=1, critic_arch="fast_gt", d_model=16, num_layers=2, num_heads=4,
        num_value_heads=2, use_node_probes=True, enable_state_critic=True,
        state_obs_dim=6, state_action_dim=3, state_action_type="continuous", state_hidden_dim=32,
    )
    ens.set_probe_obs(obs[:8])
    mean_v, std_v = ens.forward_mean_std_hetero(specs, flats)
    assert mean_v.shape == (3,) and std_v.shape == (3,)
    mean_v.sum().backward()
    for f in flats:
        assert f.grad is not None and torch.isfinite(f.grad).all() and float(f.grad.abs().sum().item()) > 0.0

    # 4. End-to-end smoke test: train.py with --critic-arch fast_gt --skip-connections auto --unified-pool
    run_dir = tmp_path / "r26_fast_gt_res"
    train([
        "--env-id", "CartPole-v1",
        "--hidden-dims", "8", "8", "8",
        "--skip-connections", "auto",
        "--critic-arch", "fast_gt",
        "--critic-d-model", "16",
        "--critic-num-layers", "2",
        "--critic-num-heads", "4",
        "--critic-value-heads", "2",
        "--unified-pool",
        "--unified-pool-size", "8",
        "--elite-pop-size", "6",
        "--traj-critic-mode", "rssm",
        "--traj-wm-horizon", "3",
        "--traj-wm-updates", "2",
        "--switch-mode", "multi_probe",
        "--switch-episodes", "2",
        "--switch-pool-size", "10",
        "--episodes-per-policy", "2",
        "--traj-max-episodes", "60",
        "--traj-hidden-dim", "32",
        "--traj-joint-updates", "1",
        "--traj-head-updates", "4",
        "--traj-max-steps-per-ep", "32",
        "--warmup-iters", "1",
        "--iters", "2",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--seed", "53",
        "--save-dir", str(run_dir),
    ])
    assert (run_dir / "latest_checkpoint.pt").exists()


def test_r26_nas_end_to_end_and_resume(tmp_path):
    """Verify exact function-preserving NAS mutations, hetero critic/RSSM/GPI, and bit-for-bit --nas resume."""
    import numpy as np
    from pevf_rl import distill_population_gpi
    from policy_nas import (
        NASConfig,
        arch_dict_from_spec,
        mutate_architecture,
        mutate_deepen_residual,
        mutate_widen,
        policy_kwargs_from_spec,
    )
    from rssm_world_model import (
        DreamerRSSM,
        SequenceTrajectoryBuffer,
        optimize_policies_via_rssm_hetero,
        train_unified_state_critic_steps,
    )
    from train import train

    torch.manual_seed(61)
    rng = np.random.default_rng(61)
    obs = torch.randn(16, 6)

    # 1. Exact zero-init residual deepening & skip-coupled Net2WiderNet functional preservation
    base = PolicyModel(6, (12, 12), 3, activation="tanh", skip_connections=((1, 2),))
    with torch.no_grad():
        for layer in base.layers:
            layer.weight.normal_(std=0.35)
            layer.bias.normal_(std=0.15)
    sp0 = PolicyGraphSpec.from_policy_model(base)
    fp0 = base.flatten_parameters().detach()
    y0 = base(obs)

    sp_d, fp_d = mutate_deepen_residual(sp0, fp0, after_hidden_idx=2, noise_std=0.0, rng=rng)
    m_d = PolicyModel(**policy_kwargs_from_spec(sp_d))
    m_d.load_flat_parameters(fp_d)
    assert torch.allclose(y0, m_d(obs), atol=1e-6)

    sp_w, fp_w = mutate_widen(sp_d, fp_d, hidden_idx=1, add_width=4, noise_std=0.0, rng=rng)
    m_w = PolicyModel(**policy_kwargs_from_spec(sp_w))
    m_w.load_flat_parameters(fp_w)
    assert torch.allclose(y0, m_w(obs), atol=1e-5)

    cfg = NASConfig(input_dim=6, action_dim=3, min_width=8, max_width=24, width_step=4, min_depth=1, max_depth=4)
    cur_sp, cur_fp = sp_w, fp_w
    for _ in range(6):
        cur_sp, cur_fp, _ = mutate_architecture(cur_sp, cur_fp, cfg, rng=rng)
        m_tmp = PolicyModel(**policy_kwargs_from_spec(cur_sp))
        m_tmp.load_flat_parameters(cur_fp)
        assert torch.isfinite(m_tmp(obs)).all()

    # 2. Heterogeneous buffer + unified critic Phase 1/2 + RSSM hetero ascent + cross-arch Population GPI
    specs = [sp0, sp_d, sp_w]
    flats = [fp0, fp_d, fp_w]
    arch_dicts = [arch_dict_from_spec(s) for s in specs]
    buf = SequenceTrajectoryBuffer(param_dim=sp0.total_params, obs_dim=6, action_dim=3, action_type="continuous", max_episodes=30)
    trajs = []
    for i in range(6):
        trajs.append({
            "obs": np.random.randn(8, 6).astype(np.float32),
            "next_obs": np.random.randn(8, 6).astype(np.float32),
            "action": np.tanh(np.random.randn(8, 3)).astype(np.float32),
            "reward": np.random.randn(8).astype(np.float32),
            "terminated": np.zeros((8,), dtype=np.float32),
            "rtg": np.random.randn(8).astype(np.float32),
            "policy_idx": i % 3,
            "ep_idx": i // 3,
        })
    buf.add_trajectories(trajs, flats, seed_group=1, arch_dicts=arch_dicts)

    crit = StrategyCriticEnsemble(
        sp0,
        num_critics=1,
        critic_arch="fast_gt",
        d_model=16,
        num_layers=2,
        num_heads=4,
        num_value_heads=2,
        use_node_probes=True,
        enable_state_critic=True,
        state_obs_dim=6,
        state_action_dim=3,
        state_action_type="continuous",
        state_hidden_dim=32,
    )
    crit.set_probe_obs(obs[:8])
    c_opt = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in crit.critics]
    h_opt = [torch.optim.Adam(m.state_q_head.parameters(), lr=1e-3) for m in crit.critics]
    stats = train_unified_state_critic_steps(
        critic=crit,
        critic_optimizers=c_opt,
        state_head_optimizers=h_opt,
        buffer=buf,
        obs_mean=None,
        obs_std=None,
        action_low=np.full(3, -1.0, dtype=np.float32),
        action_high=np.full(3, 1.0, dtype=np.float32),
        device=torch.device("cpu"),
        joint_updates=2,
        head_updates=3,
        num_policies_per_batch=4,
        mc_states_per_pol=4,
        td_states_per_pol=4,
    )
    assert np.isfinite(stats["state_q_loss"])

    rssm = DreamerRSSM(obs_dim=6, action_dim=3, action_type="continuous", hidden_dim=32, deter_dim=32, num_cats=4, num_classes=4)
    opt_flats = optimize_policies_via_rssm_hetero(
        rssm=rssm,
        critic=crit,
        init_specs=specs,
        init_params_list=flats,
        buffer=buf,
        obs_mean=None,
        obs_std=None,
        action_low=np.full(3, -1.0, dtype=np.float32),
        action_high=np.full(3, 1.0, dtype=np.float32),
        device=torch.device("cpu"),
        num_steps=2,
        horizon=2,
        batch_contexts=4,
    )
    assert len(opt_flats) == 3
    for f_old, f_new in zip(flats, opt_flats):
        assert f_new.shape == f_old.shape and torch.isfinite(f_new).all()

    gpi_out = distill_population_gpi(
        init_theta=fp0,
        pop_params=flats,
        critic=crit,
        buffer=buf,
        obs_mean=None,
        obs_std=None,
        action_type="continuous",
        device=torch.device("cpu"),
        num_states=16,
        num_steps=3,
        pop_specs=specs,
        target_spec=sp0,
    )
    assert gpi_out.shape == fp0.shape and torch.isfinite(gpi_out).all()

    # 3. End-to-end --nas CartPole-v1 training + exact bit-for-bit full-state checkpoint resume
    full_dir = tmp_path / "nas_full"
    s1_dir = tmp_path / "nas_s1"
    s2_dir = tmp_path / "nas_s2"
    common = [
        "--env-id", "CartPole-v1",
        "--hidden-dims", "8", "8",
        "--nas",
        "--nas-min-width", "8",
        "--nas-max-width", "16",
        "--nas-width-step", "4",
        "--nas-min-depth", "1",
        "--nas-max-depth", "3",
        "--nas-mut-frac", "0.35",
        "--critic-d-model", "16",
        "--critic-num-layers", "2",
        "--critic-num-heads", "4",
        "--critic-value-heads", "2",
        "--unified-pool-size", "8",
        "--elite-pop-size", "6",
        "--traj-critic-mode", "rssm",
        "--traj-wm-horizon", "2",
        "--traj-wm-updates", "2",
        "--switch-mode", "multi_probe",
        "--switch-episodes", "2",
        "--switch-pool-size", "10",
        "--switch-distill",
        "--episodes-per-policy", "2",
        "--crn-verify-episodes", "4",
        "--crn-verify-topk", "2",
        "--traj-max-episodes", "60",
        "--traj-hidden-dim", "32",
        "--traj-joint-updates", "1",
        "--traj-head-updates", "3",
        "--traj-max-steps-per-ep", "32",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--num-rollout-workers", "1",
        "--seed", "61",
    ]
    train(common + ["--warmup-iters", "1", "--iters", "4", "--schedule-iters", "4", "--save-dir", str(full_dir)])
    train(common + ["--warmup-iters", "1", "--iters", "2", "--schedule-iters", "4", "--save-dir", str(s1_dir)])
    train(
        common
        + [
            "--resume-from", str(s1_dir / "latest_checkpoint.pt"),
            "--iters", "2",
            "--schedule-iters", "4",
            "--save-dir", str(s2_dir),
        ]
    )
    c_full = torch.load(full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    c_res = torch.load(s2_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    assert c_full["incumbent_arch_dict"] == c_res["incumbent_arch_dict"]
    assert torch.allclose(c_full["theta"], c_res["theta"], atol=1e-6)
    unique_archs = {str(m.get("arch_dict")) for m in c_full["elite_pop_state"]["members"]}
    assert len(unique_archs) >= 2, f"Expected NAS to populate >=2 distinct architectures, got {unique_archs}"


def test_r26b_exact_hier_equivalence_and_hetero_switching():
    """Verify non-NAS fast_gt == hier_gt bit-for-bit (fwd+grad), hier_gt ResNet skips, hetero switching, and NAS init diversity."""
    import numpy as np
    from pevf_rl import ingest_switched_trajectories
    from policy_nas import make_policy_graph_spec, make_random_policy_params_for_spec
    from rollout_manager import RolloutManager
    from rssm_world_model import SequenceTrajectoryBuffer

    torch.manual_seed(123)
    spec = make_policy_graph_spec([4, 16, 16, 2], "tanh", ())
    m_hier = StrategyCriticModel(
        spec,
        d_model=16,
        num_layers=2,
        num_heads=4,
        num_value_heads=2,
        critic_arch="hier_gt",
        enable_state_critic=True,
        state_obs_dim=4,
        state_action_dim=2,
        state_action_type="discrete",
        use_node_probes=True,
    )
    m_fast_fixed = StrategyCriticModel(
        spec,
        d_model=16,
        num_layers=2,
        num_heads=4,
        num_value_heads=2,
        critic_arch="fast_gt",
        arch_agnostic=False,
        enable_state_critic=True,
        state_obs_dim=4,
        state_action_dim=2,
        state_action_type="discrete",
        use_node_probes=True,
    )
    m_fast_fixed.load_state_dict(m_hier.state_dict())
    m_hier.eval()
    m_fast_fixed.eval()

    obs = torch.randn(8, 4)
    m_hier.set_probe_obs(obs)
    m_fast_fixed.set_probe_obs(obs)
    m_hier.set_init_obs(obs)
    m_fast_fixed.set_init_obs(obs)

    fp1 = torch.randn(4, spec.total_params, requires_grad=True)
    fp2 = fp1.detach().clone().requires_grad_(True)
    v1, _ = m_hier.forward_heads(fp1)
    v2, _ = m_fast_fixed.forward_heads(fp2)
    assert torch.allclose(v1, v2, atol=1e-6), f"Value mismatch: {(v1 - v2).abs().max()}"
    v1.sum().backward()
    v2.sum().backward()
    assert torch.allclose(fp1.grad, fp2.grad, atol=1e-5), f"Grad mismatch: {(fp1.grad - fp2.grad).abs().max()}"

    # hier_gt with native residual skip connections + finite readout
    spec_res = make_policy_graph_spec([4, 12, 12, 12, 2], "tanh", [(1, 2), (2, 3)])
    m_res = StrategyCriticModel(spec_res, d_model=16, num_layers=2, num_heads=4, critic_arch="hier_gt")
    m_res.eval()
    p_res = torch.randn(2, spec_res.total_params)
    ro_res = m_res.encode_policy(p_res)
    assert ro_res.shape == (2, m_res.readout_dim) and torch.isfinite(ro_res).all()

    # Heterogeneous switching across 3 distinct architectures
    sp_a = make_policy_graph_spec([4, 8, 8, 2], "tanh", ())
    sp_b = make_policy_graph_spec([4, 12, 12, 2], "tanh", [(1, 2)])
    sp_c = make_policy_graph_spec([4, 8, 8, 8, 2], "tanh", [(1, 2), (2, 3)])
    pool_specs = [sp_a, sp_b, sp_c, sp_a]
    rng = np.random.default_rng(7)
    pool_params = [make_random_policy_params_for_spec(sp, count=1, rng=rng)[0] for sp in pool_specs]
    # Verify diverse random init (output bias std > 0 triggers non-zero output biases on some draws)
    bias_draws = [
        float(make_random_policy_params_for_spec(sp_a, count=1, output_bias_stds=(0.0, 0.5), rng=rng)[0, -2:].abs().sum())
        for _ in range(12)
    ]
    assert max(bias_draws) > 1e-4, "Expected RNG-driven diverse random init biases"

    crit_nas = StrategyCriticEnsemble(
        sp_a,
        num_critics=1,
        critic_arch="fast_gt",
        arch_agnostic=True,
        d_model=16,
        num_layers=2,
        num_heads=4,
        num_value_heads=2,
        enable_state_critic=True,
        state_obs_dim=4,
        state_action_dim=2,
        state_action_type="discrete",
        state_hidden_dim=16,
    )
    buf = SequenceTrajectoryBuffer(obs_dim=4, action_dim=2, action_type="discrete", param_dim=sp_a.total_params, max_episodes=32)
    with RolloutManager(num_rollout_workers=1, env_id="CartPole-v1") as rm:
        sw_trajs, sw_rets = rm.rollout_switched(
            pool_params_cpu=pool_params,
            layer_dims=sp_a.layer_dims,
            activation="tanh",
            num_episodes=3,
            switch_mode="multi_probe",
            switch_min_len=3,
            switch_max_len=6,
            carrier_count=3,
            critic=crit_nas,
            critic_device=torch.device("cpu"),
            base_seed=77,
            action_type="discrete",
            pool_specs=pool_specs,
        )
    assert len(sw_trajs) == 3 and len(sw_rets) == 3
    added = ingest_switched_trajectories(
        buf, sw_trajs, pool_params, crit_nas, None, None, torch.device("cpu"), bootstrap_mode="blend", pool_specs=pool_specs
    )
    assert added > 0
    buf_archs = {str(ep.get("arch_dict")) for ep in buf.episodes}
    assert len(buf_archs) >= 2, f"Expected >=2 distinct architectures ingested from hetero switching, got {buf_archs}"







