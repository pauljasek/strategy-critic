import time
import torch

from policy_graph import PolicyGraphSpec
from policy_model import PolicyModel
from replay_buffer import PolicyReplayBuffer
from rollout_manager import RolloutManager
from strategy_critic_model import (
    StrategyCriticEnsemble,
    StrategyCriticModel,
    hl_gauss_targets,
    pairwise_ranking_loss,
)


def permute_hidden_layer(model: PolicyModel, hidden_idx: int, perm: torch.Tensor) -> PolicyModel:
    """Return a copy of `model` with hidden layer `hidden_idx` (0-indexed among hidden layers) permuted."""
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


def flip_hidden_signs(model: PolicyModel, hidden_idx: int, signs: torch.Tensor) -> PolicyModel:
    """Return a copy of `model` with hidden neuron signs flipped (exact symmetry for odd activations like tanh)."""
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
        in_layer.weight.mul_(signs.unsqueeze(1))
        in_layer.bias.mul_(signs)
        out_layer.weight.mul_(signs.unsqueeze(0))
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
    model = PolicyModel(input_dim=4, hidden_dims=(8, 6), action_dim=2, activation="tanh")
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
        num_probes=16,
        sign_equivariant=True,
        dropout=0.0,
        head_dropout=0.0,
    )
    critic.eval()

    perm0 = torch.randperm(8)
    perm1 = torch.randperm(6)
    permuted = permute_hidden_layer(permute_hidden_layer(model, 0, perm0), 1, perm1)

    obs = torch.randn(10, 4)
    assert torch.allclose(model(obs), permuted(obs), atol=1e-5)

    with torch.no_grad():
        y_orig = critic(model.flatten_parameters())
        y_perm = critic(permuted.flatten_parameters())
    assert torch.allclose(y_orig, y_perm, atol=1e-5), f"orig={y_orig.item()} perm={y_perm.item()}"


def test_hidden_neuron_sign_flip_invariance():
    """Verify exact invariance to all 2^H hidden-neuron sign flips for tanh policies."""
    torch.manual_seed(13)
    model = PolicyModel(input_dim=4, hidden_dims=(8, 6), action_dim=2, activation="tanh")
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
        num_probes=16,
        sign_equivariant=True,
        dropout=0.0,
        head_dropout=0.0,
    )
    critic.eval()

    signs0 = torch.where(torch.rand(8) > 0.5, 1.0, -1.0)
    signs1 = torch.where(torch.rand(6) > 0.5, 1.0, -1.0)
    flipped = flip_hidden_signs(flip_hidden_signs(model, 0, signs0), 1, signs1)

    obs = torch.randn(10, 4)
    assert torch.allclose(model(obs), flipped(obs), atol=1e-5)

    with torch.no_grad():
        y_orig = critic(model.flatten_parameters())
        y_flip = critic(flipped.flatten_parameters())
    assert torch.allclose(y_orig, y_flip, atol=1e-5), f"orig={y_orig.item()} flip={y_flip.item()}"


def test_input_and_output_non_invariance():
    torch.manual_seed(11)
    model = PolicyModel(input_dim=4, hidden_dims=(8, 6), action_dim=2, activation="tanh")
    with torch.no_grad():
        for layer in model.layers:
            layer.weight.normal_(std=0.8)
            layer.bias.normal_(std=0.3)

    spec = PolicyGraphSpec.from_policy_model(model)
    critic = StrategyCriticModel(
        graph_spec=spec, d_model=24, d_edge=8, num_layers=3, num_heads=4, num_probes=16, head_dropout=0.0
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
    models = [PolicyModel(input_dim=4, hidden_dims=(8, 6), action_dim=2, activation="tanh") for _ in range(4)]
    spec = PolicyGraphSpec.from_policy_model(models[0])
    ensemble = StrategyCriticEnsemble(
        graph_spec=spec,
        num_critics=3,
        d_model=24,
        d_edge=8,
        num_layers=3,
        num_heads=4,
        num_probes=16,
        head_dropout=0.0,
    )
    ensemble.eval()

    # Batch independence
    batch_flat = spec.pack_models(models).detach()
    with torch.no_grad():
        y_batch = ensemble(batch_flat, lcb_beta=0.5)
        y_singles = torch.cat([ensemble(batch_flat[i : i + 1], lcb_beta=0.5) for i in range(4)], dim=0)
    assert torch.allclose(y_batch, y_singles, atol=1e-5)

    # Differentiability w.r.t. every policy weight and bias through LCB, with critic frozen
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


def test_hl_gauss_and_ranking_losses():
    edges = torch.linspace(0.0, 6.0, 33)
    centers = 0.5 * (edges[:-1] + edges[1:])
    targets = torch.tensor([0.5, 2.5, 5.5])
    probs = hl_gauss_targets(targets, edges, sigma=0.75 * float(edges[1] - edges[0]))
    assert probs.shape == (3, 32)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)
    expected = (probs * centers.unsqueeze(0)).sum(dim=-1)
    assert torch.allclose(expected, targets, atol=0.08)

    good_preds = torch.tensor([1.0, 3.0, 5.0])
    bad_preds = torch.tensor([5.0, 3.0, 1.0])
    assert pairwise_ranking_loss(good_preds, targets) < pairwise_ranking_loss(bad_preds, targets)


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
    # Shared env seeds ensure identical initial observation for all 4 policies.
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


def test_cpu_forward_backward_speed_standard_cartpole():
    model = PolicyModel(input_dim=4, hidden_dims=(64, 64), action_dim=2, activation="tanh")
    spec = PolicyGraphSpec.from_policy_model(model)
    critic = StrategyCriticModel(
        graph_spec=spec, d_model=24, d_edge=8, num_layers=3, num_heads=4, num_probes=32, num_bins=32
    )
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
    print(f"\n[Benchmark] B=16, SignEq Probing GT (d=24, e=8, L=3, K=32) fwd+bwd on CPU: {elapsed*1000:.1f} ms")


def test_nonlinear_policy_behavior_generalization():
    """Verify the upgraded critic generalizes out-of-sample on a nonlinear policy-behavior target."""
    torch.manual_seed(0)
    kw = dict(input_dim=4, hidden_dims=(16, 16), action_dim=2, activation="tanh")
    models = [PolicyModel(**kw) for _ in range(192)]
    spec = PolicyGraphSpec.from_policy_model(models[0])
    flat = spec.pack_models(models).detach()

    # Nonlinear ground-truth score depending on policy action probabilities on CartPole-like states
    eval_states = torch.tensor(
        [
            [0.0, 0.0, 0.08, 0.4],
            [0.0, 0.0, -0.08, -0.4],
            [0.2, 0.5, 0.05, 0.2],
            [-0.2, -0.5, -0.05, -0.2],
        ],
        dtype=torch.float32,
    )
    desired_actions = torch.tensor([1, 0, 1, 0], dtype=torch.long)
    targets = []
    with torch.no_grad():
        for m in models:
            probs = torch.softmax(m(eval_states), dim=-1)
            score = probs[torch.arange(4), desired_actions].mean()
            targets.append(float(10.0 + 490.0 * (score ** 2)))
    targets_t = torch.tensor(targets, dtype=torch.float32)

    critic = StrategyCriticModel(
        graph_spec=spec,
        d_model=24,
        d_edge=8,
        num_layers=3,
        num_heads=4,
        num_probes=16,
        num_bins=32,
        head_dropout=0.0,
    )
    critic.init_probing_states_from_obs(eval_states.repeat(4, 1), noise_std=0.05)
    opt = torch.optim.AdamW(critic.parameters(), lr=3e-3, weight_decay=1e-4)
    tr_x, va_x = flat[:128], flat[128:]
    tr_y, va_y = targets_t[:128], targets_t[128:]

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
        tgt = critic.transform_return(va_y)
        p_c = pred - pred.mean()
        y_c = tgt - tgt.mean()
        corr = float((p_c * y_c).sum() / (torch.sqrt((p_c * p_c).sum() * (y_c * y_c).sum()) + 1e-8))
    assert corr > 0.90, f"Expected out-of-sample nonlinear policy correlation > 0.90, got {corr:.3f}"
