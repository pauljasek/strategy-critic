"""Unit tests for Strategy Critic v3 High-Capacity Modular Core."""

from __future__ import annotations

import torch
import torch.nn as nn

from envs_stoch import StratifiedEpisodeBuffer, build_episode_record, make_stoch_env, rollout_random_episode
from popart import SymlogTwoHot
from strategy_architect import (
    StrategyArchitect,
    compute_architect_j_imag_loss,
    compute_awr_loss,
    compute_rbf_action_diversity_loss,
    select_blame_working_set,
    tanh_normal_sample_and_logprob,
)
from strategy_critic import (
    LiveGraphActor,
    ValueEnsembleCritic,
    compute_consolidation_loss,
    compute_imagination_objective,
    compute_lambda_returns,
    compute_value_critic_loss,
    optimize_graphs_adam,
    soft_update_target,
)
from strategy_graph import StrategyGraph, apply_graph_delta_diff
from train_graph import (
    EliteEntry,
    build_parser,
    policy_ucb_lcb,
    run_training,
    ucb_lcb_select_challenger,
    ucb_lcb_update_elites_and_prune,
)
from world_motor import WorldModel, compute_world_model_loss, evaluate_wm_diagnostics, simnorm


def test_v3_symlog_twohot_roundtrip_and_gradients():
    th = SymlogTwoHot(num_bins=101, vmin=-10.0, vmax=10.0)
    vals = torch.tensor([-500.0, -100.0, -1.5, 0.0, 0.25, 100.0, 250.0])
    probs = th.encode(vals)
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(vals), atol=1e-6)
    logits = torch.log(probs.clamp(min=1e-12))
    decoded = th.decode(logits)
    assert torch.allclose(decoded, vals, rtol=1e-2, atol=0.25)

    # Zero logits decode cleanly to 0.0
    assert abs(float(th.decode(torch.zeros(101)).item())) < 1e-4

    # Bimodal mixture test (no Jensen collapse!): 80% at -100 + 20% at 0 must decode near -80.0 (not -39.1!)
    p_mix = 0.8 * th.encode(torch.tensor(-100.0)) + 0.2 * th.encode(torch.tensor(0.0))
    val_mix = float(th.decode(torch.log(p_mix.clamp(min=1e-12))).item())
    assert abs(val_mix - (-80.0)) < 1.0, f"Expected real-space expectation ~ -80.0, got {val_mix}"

    raw_logits = torch.randn(7, 101, requires_grad=True)
    loss = th.loss(raw_logits, vals).mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert raw_logits.grad is not None and torch.isfinite(raw_logits.grad).all()


def test_v3_modular_graph_capacity_equivariance_mitosis_and_ablation():
    torch.manual_seed(0)
    # High-capacity default (M=64, top_k=4, r_e=8, r_mlp=8, d_s=16) -> 15K..60K+ structured params
    g64 = StrategyGraph.random_init(1, 64, d_z=48, d_a=2, top_k=4, edge_rank=8, node_mlp_rank=8, d_s=16)
    assert 15000 <= g64.num_parameters() <= 65000, f"Unexpected param count: {g64.num_parameters()}"
    assert float(g64.B_w.abs().max().item()) == 0.0, "Micro-expert B_w must be zero-initialized"

    # Give B_w non-zero weights and verify exact permutation equivariance + bounded actions
    g = StrategyGraph.random_init(2, 12, d_z=16, d_a=2, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=8)
    g.B_w.data.normal_(0.0, 0.2)
    z = torch.randn(2, 10, 16)
    fir = torch.zeros(2, 10)
    fir[:, 0] = 1.0
    a1, p1, s1, pd1 = g.route_sequence(z, is_first=fir, return_dense_p=True)
    assert float(a1.abs().max().item()) <= 1.0 + 1e-6
    assert s1.shape == (2, 10, 8)
    # Sparse top-k: at most top_k non-zero entries per step
    assert int((p1 > 0.0).sum(dim=-1).max().item()) <= 4

    perm = torch.randperm(12)
    g_p = g.permute_slots(perm)
    a2, p2, s2 = g_p.route_sequence(z, is_first=fir)
    assert torch.allclose(a1, a2, atol=1e-5)
    assert torch.allclose(p1[:, :, perm], p2, atol=1e-5)
    assert torch.allclose(s1, s2, atol=1e-5)

    # Load balance is >= 0 and == 0 at uniform
    u_bar = torch.full((2, 12), 1.0 / 12.0)
    assert float(StrategyGraph.load_balance_loss(u_bar, u_bar).abs().max().item()) < 1e-6
    assert float(StrategyGraph.load_balance_loss(p1.mean(dim=1), pd1.mean(dim=1)).min().item()) >= 0.0

    # Zero-regression Node Mitosis (exact when all active siblings fit in top_k, e.g., top_k=5 or dense)
    g_m = StrategyGraph.random_init(1, 8, d_z=16, d_a=2, top_k=5, edge_rank=4, node_mlp_rank=4, d_s=4, n_active=4)
    g_m.B_w.data.normal_(0.0, 0.2)
    z_m = torch.randn(1, 6, 16)
    a_before, _, _ = g_m.route_sequence(z_m)
    g_split = g_m.mitosis_split(0, 7, eps=0.0)
    a_after, _, _ = g_split.route_sequence(z_m)
    assert torch.allclose(a_before, a_after, atol=1e-5), "eps=0 Node Mitosis must be exact zero-regression!"

    # Flat ablation (M=16, top_k=16, node_mlp_rank=0, d_s=0)
    g_flat = StrategyGraph.random_init(2, 16, d_z=16, d_a=2, top_k=16, edge_rank=4, node_mlp_rank=0, d_s=0)
    a_f, p_f, s_f = g_flat.route_sequence(z, is_first=fir)
    assert a_f.shape == (2, 10, 2) and s_f.shape == (2, 10, 0) and float(a_f.abs().max().item()) <= 1.0 + 1e-6


def test_v3_world_model_decoder_free_simnorm_multistep_and_swappable_encoder():
    torch.manual_seed(1)
    env = make_stoch_env("LunarLanderContinuous-v3", enable_wind=True, max_episode_steps=30)
    buf = StratifiedEpisodeBuffer(max_episodes=16)
    try:
        for sd in range(4):
            buf.add_episode(rollout_random_episode(env, seed=sd, mode="mixed"))
    finally:
        env.close()

    wm = WorldModel(d_obs=8, d_act=2, d_e=32, simnorm_v=4, d_m=16, d_h=48, n_w=8, k_w=8, rew_bins=51)
    assert not hasattr(wm, "obs_dec"), "WorldModel must be strictly decoder-free!"

    # Verify SimNorm simplex group sums == 1.0
    ep = buf.all_episodes()[0]
    L = ep.ep_len
    e_check = wm.encode_obs(ep.obs[:L], use_ema=True).view(L, 8, 4)
    assert torch.allclose(e_check.sum(dim=-1), torch.ones(L, 8), atol=1e-5)

    # Exact bitwise equivalence between encode_sequence and online step_belief
    z_seq, h_seq, e_seq, _ = wm.encode_sequence(
        ep.obs[:L].unsqueeze(0), ep.act[:L].unsqueeze(0), ep.is_first[:L].unsqueeze(0), use_ema=True
    )
    h_c = torch.zeros(1, wm.d_h)
    a_p = torch.zeros(1, wm.d_act)
    zs = []
    for t in range(L):
        z_t, h_c, _ = wm.step_belief(ep.obs[t : t + 1], a_p, h_c, is_first=(t == 0), use_ema=True)
        a_p = ep.act[t : t + 1]
        zs.append(z_t)
    assert torch.allclose(z_seq[0], torch.cat(zs, dim=0), atol=1e-5)

    # Multi-step H_train=4 & 1-step H_train=1 consistency losses give finite grads to all trainable params, none to enc_ema
    batch = buf.sample_sequences(4, 16, tail_frac=0.25)
    for h_tr in (1, 4):
        wm.zero_grad()
        loss, m = compute_world_model_loss(wm, batch, train_horizon=h_tr)
        assert torch.isfinite(loss) and m["l_dyn"] >= 0.0 and m["l_rew"] >= 0.0
        loss.backward()
        assert all(p.grad is None for p in wm.enc_ema.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in wm.trainable_parameters())

    wm.sync_ema(tau=0.9)
    diag = evaluate_wm_diagnostics(wm, buf.all_episodes(), horizon=4)
    assert "wm_term_rew_mae" in diag and "wm_term_cont_recall" in diag

    # Swappable encoder interface (pixel CNN drop-in test)
    class _DummyCNNEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(8, 32))

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return simnorm(self.net(obs), 4)

    wm_custom = WorldModel(d_obs=8, d_act=2, d_e=32, simnorm_v=4, d_m=8, d_h=32, n_w=4, k_w=4, obs_encoder=_DummyCNNEncoder())
    l_c, _ = compute_world_model_loss(wm_custom, batch, train_horizon=2)
    assert torch.isfinite(l_c)


def test_v3_value_critic_lambda_returns_blame_consolidation_and_live_actor():
    torch.manual_seed(2)
    # Exact TD(lambda) boundary reset (zero cross-episode leakage)
    rew = torch.tensor([[1.0, 2.0, -100.0, 5.0]])
    cont = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
    v_next = torch.tensor([[10.0, 10.0, 999.0, 20.0]])
    is_first_next = torch.tensor([[0.0, 0.0, 0.0, 1.0]])  # step 3 crosses boundary
    g_lam = compute_lambda_returns(rew, cont, v_next, is_first_next=is_first_next, gamma=0.99, lam=0.95)
    assert abs(float(g_lam[0, 2].item()) - (-100.0)) < 1e-5, "Terminal step must not bootstrap!"

    wm = WorldModel(d_obs=8, d_act=2, d_e=16, simnorm_v=4, d_m=8, d_h=32, n_w=4, k_w=4, rew_bins=51)
    critic = ValueEnsembleCritic(d_z=24, d_hid=32, n_ens=5, num_bins=51)
    tgt = critic.make_target_copy()

    z_seq = torch.randn(4, 12, 24)
    act_seq = torch.randn(4, 12, 2).clamp(-1.0, 1.0)
    rew_seq = torch.randn(4, 12) * 10.0
    cont_seq = torch.ones(4, 12)
    cont_seq[:, -2] = 0.0
    fir_seq = torch.zeros(4, 12)
    fir_seq[:, 0] = 1.0
    val_seq = torch.ones(4, 12)

    lv, g_t, m_c = compute_value_critic_loss(critic, tgt, z_seq, rew_seq, cont_seq, fir_seq, warmup=2)
    assert torch.isfinite(lv) and g_t.numel() > 0
    lv.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in critic.parameters())
    soft_update_target(critic, tgt, tau=0.98)
    s_new = critic.update_ret_scale(g_t, sync_target=tgt)
    assert s_new >= 1.0 and torch.allclose(critic.ret_scale, tgt.ret_scale)

    # H=10 imagination + explicit NodeBlame / EdgeBlame + Adam optimization
    g0 = StrategyGraph.random_init(2, 16, d_z=24, d_a=2, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=8)
    e_s = simnorm(torch.randn(2, 4, 16), 4)
    h_s = torch.randn(2, 4, 32)
    z_s = torch.randn(2, 4, 24)
    p_s = torch.full((2, 4, 16), 1.0 / 16.0)
    s_s = torch.zeros(2, 4, 8)

    sc0, blame, m_im = compute_imagination_objective(wm, critic, g0, e_s, h_s, z_s, p_s, s_s, horizon=10, s_particles=1)
    assert sc0.shape == (2,) and torch.isfinite(sc0).all()
    assert blame["occ"].shape == (2, 16)
    assert blame["node_blame"].shape == (2, 16)
    assert blame["edge_blame"].shape == (2, 16, 16)

    # Advantage-Weighted Real Consolidation loss flows cleanly into StrategyGraph
    g_cons = g0.slice_single(0)
    g_cons.U.requires_grad_(True)
    lc, m_cons = compute_consolidation_loss(critic, tgt, g_cons, z_seq, act_seq, rew_seq, cont_seq, fir_seq, val_seq, warmup=2)
    assert lc.shape == (1,) and torch.isfinite(lc).all()
    lc.sum().backward()
    assert g_cons.U.grad is not None and float(g_cons.U.grad.abs().sum().item()) > 0.0

    # LiveGraphActor update + checkpoint round-trip
    live = LiveGraphActor(g0.slice_single(0), lr=5e-3)
    calls = {"n": 0}

    def _start_s(gc: StrategyGraph):
        calls["n"] += 1
        B = gc.batch_size
        return simnorm(torch.randn(B, 4, 16), 4), torch.randn(B, 4, 32), torch.randn(B, 4, 24), torch.zeros(B, 4, 16), torch.zeros(B, 4, 8)

    def _cons_s():
        return z_seq, act_seq, rew_seq, cont_seq, fir_seq, val_seq

    m_live = live.update(wm, critic, tgt, _start_s, cons_sampler=_cons_s, n_steps=3, horizon=6, lambda_cons=0.5)
    assert calls["n"] == 3 and m_live["l_cons"] >= 0.0
    sd = live.state_dict()
    live2 = LiveGraphActor(g0.slice_single(0), lr=5e-3)
    live2.load_state_dict(sd)
    assert torch.allclose(live.graph().U, live2.graph().U)
    assert torch.allclose(live.graph().B_w, live2.graph().B_w)


def test_v3_surgical_sparse_architect_bit_exact_masking_and_detached_rounds():
    torch.manual_seed(11)
    g_p = StrategyGraph.random_init(2, 32, d_z=24, d_a=2, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=8)
    occ = torch.rand(2, 32)
    occ = occ / occ.sum(dim=-1, keepdim=True)
    node_blame = torch.randn(2, 32)
    edge_blame = torch.randn(2, 32, 32)

    # Working set selects K_ctx=12 distinct indices including worst-blamed active node
    ws = select_blame_working_set(g_p, occ, node_blame, k_ctx=12)
    assert ws.shape == (2, 12)
    for b in range(2):
        assert len(set(ws[b].tolist())) == 12

    arch = StrategyArchitect(
        d_z=24, d_a=2, m_max=32, edge_rank=4, node_mlp_rank=4, d_s=8,
        d_model=32, n_heads=4, n_layers=1, k_ctx=12, k_edit=4,
    )
    rf = torch.randn(2, 10, 24 + 2 + 2)
    rm = torch.ones(2, 10)
    g_out, lp, ov, ls, edit_mask = arch.forward_stochastic(
        g_p, rf, rm, occ=occ, node_blame=node_blame, edge_blame=edge_blame, deterministic=False
    )
    assert torch.isfinite(lp).all() and torch.isfinite(ov) and torch.isfinite(ls)
    assert torch.allclose(edit_mask.sum(dim=-1), torch.full((2,), 4.0))

    # Untouched M - K_edit == 28 nodes must be BIT-FOR-BIT identical to g_parent on K, U, E_out, E_in, A, B_w, S_g, S_u!
    untouched = edit_mask < 0.5
    for field_name in ("K", "U", "E_out", "E_in", "A", "B_w", "S_g", "S_u"):
        t_old = getattr(g_p, field_name)[untouched]
        t_new = getattr(g_out, field_name)[untouched]
        assert torch.equal(t_old, t_new), f"Untouched node field {field_name} was modified!"

    # Frozen WM/Critic + detached rounds check
    wm = WorldModel(d_obs=8, d_act=2, d_e=16, simnorm_v=4, d_m=8, d_h=32, n_w=4, k_w=4, rew_bins=51)
    critic = ValueEnsembleCritic(d_z=24, d_hid=32, n_ens=3, num_bins=51)
    tgt = critic.make_target_copy()
    e_s = simnorm(torch.randn(2, 3, 16), 4)
    h_s = torch.randn(2, 3, 32)
    z_s = torch.randn(2, 3, 24)
    p_s = torch.full((2, 3, 32), 1.0 / 32.0)
    s_s = torch.zeros(2, 3, 8)
    bl = {"occ": occ, "node_blame": node_blame, "edge_blame": edge_blame}

    loss, m = compute_architect_j_imag_loss(
        arch, wm, critic, tgt, g_p, rf, rm, bl, e_s, h_s, z_s, p_s, s_s,
        n_drafts=2, n_rounds=2, horizon=4, h_trace=3, s_particles=1, return_round_graphs=True,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert sum(float(p.grad.norm().item()) for p in arch.parameters() if p.grad is not None) > 0.0
    assert all(p.grad is None for p in wm.parameters())
    assert all(p.grad is None for p in critic.parameters())

    # Round 1 must NOT backprop into Round 0 graph
    arch.zero_grad()
    _, m2 = compute_architect_j_imag_loss(
        arch, wm, critic, tgt, g_p, rf, rm, bl, e_s, h_s, z_s, p_s, s_s,
        n_drafts=2, n_rounds=2, horizon=3, h_trace=2, s_particles=1, return_round_graphs=True,
    )
    g0, g1 = m2["_round_graphs"]
    g0.U.retain_grad()
    g1.U.sum().backward()
    assert g0.U.grad is None or float(g0.U.grad.abs().max().item()) == 0.0

    # Bounded log_prob even for extreme raw logits
    _, lp_ext = tanh_normal_sample_and_logprob(torch.tensor([[8.0, -8.0]]), torch.tensor([[-2.0, 0.5]]), deterministic=True)
    assert torch.isfinite(lp_ext).all()


def test_v3_seed_free_adam_only_and_checkpoint_parity(tmp_path, monkeypatch):
    import gymnasium as gym
    import train_graph

    seeded_resets: list[tuple] = []
    orig_make = train_graph.make_stoch_env

    class _NoSeedGuard(gym.Wrapper):
        def reset(self, *args, **kwargs):
            if args or ("seed" in kwargs and kwargs["seed"] is not None):
                seeded_resets.append((args, dict(kwargs)))
            return self.env.reset(*args, **kwargs)

    monkeypatch.setattr(train_graph, "make_stoch_env", lambda *a, **kw: _NoSeedGuard(orig_make(*a, **kw)))

    parser = build_parser()
    base = [
        "--env", "LunarLanderContinuous-v3",
        "--mode", "adam_only",
        "--max-episode-steps", "25",
        "--m-max", "16", "--top-k", "4", "--edge-rank", "4", "--node-mlp-rank", "4", "--d-s", "4",
        "--d-e", "16", "--simnorm-v", "4", "--d-m", "8", "--d-h", "32", "--n-w", "4", "--k-w", "4",
        "--rew-bins", "41", "--val-bins", "41", "--wm-train-horizon", "2",
        "--d-c", "32", "--n-ens", "3",
        "--cold-start-episodes", "4", "--wm-warmup-steps", "2", "--critic-warmup-steps", "2",
        "--wm-steps", "2", "--wm-batch-size", "4", "--wm-seq-len", "12",
        "--critic-steps", "2", "--critic-batch-size", "4", "--critic-seq-len", "12",
        "--cons-batch-size", "4", "--cons-seq-len", "12", "--lambda-cons", "0.5",
        "--n-opt", "2", "--m-start", "4", "--imag-horizon", "4",
        "--live-noisy-eps", "2", "--live-clean-eps", "1",
        "--eval-every", "0", "--eval-step-milestones", "",
        "--seed", "17", "--device", "cpu",
    ]
    ref = run_training(parser.parse_args(base + ["--iterations", "2"]))
    assert not seeded_resets, f"Training called env.reset with seed: {seeded_resets}"
    assert len(ref["history"]) == 2

    ckpt = str(tmp_path / "v3_adam.pt")
    s1 = run_training(parser.parse_args(base + ["--iterations", "1", "--ckpt-every", "1", "--save-ckpt", ckpt]))
    assert len(s1["history"]) == 1
    s2 = run_training(parser.parse_args(base + ["--iterations", "2", "--resume-ckpt", ckpt, "--save-ckpt", ckpt]))
    assert not seeded_resets
    for key in ("env_steps", "screen_best", "elite_return", "l_dyn", "l_v", "l_cons"):
        assert s2["history"][1][key] == ref["history"][1][key], f"adam_only resume mismatch on {key}"


def test_v3_architect_only_zero_adam_guard_and_checkpoint_parity(tmp_path, monkeypatch):
    import train_graph

    def _forbid(*args, **kwargs):
        raise AssertionError("Post-gen Adam must NEVER be called in architect_only mode!")

    monkeypatch.setattr(train_graph, "optimize_graphs_adam", _forbid)
    monkeypatch.setattr(train_graph, "LiveGraphActor", _forbid)

    parser = build_parser()
    base = [
        "--env", "LunarLanderContinuous-v3",
        "--mode", "architect_only",
        "--max-episode-steps", "25",
        "--m-max", "16", "--top-k", "4", "--edge-rank", "4", "--node-mlp-rank", "4", "--d-s", "4",
        "--d-e", "16", "--simnorm-v", "4", "--d-m", "8", "--d-h", "32", "--n-w", "4", "--k-w", "4",
        "--rew-bins", "41", "--val-bins", "41", "--wm-train-horizon", "2",
        "--d-c", "32", "--n-ens", "3", "--d-a", "32", "--arch-k-ctx", "8", "--arch-k-edit", "3",
        "--cold-start-episodes", "4", "--wm-warmup-steps", "2", "--critic-warmup-steps", "2",
        "--wm-steps", "2", "--wm-batch-size", "4", "--wm-seq-len", "12",
        "--critic-steps", "2", "--critic-batch-size", "4", "--critic-seq-len", "12",
        "--cons-batch-size", "4", "--cons-seq-len", "12", "--lambda-cons", "0.5",
        "--arch-j-steps", "2", "--arch-b-parent", "2", "--arch-n-draft", "2", "--arch-rounds", "2",
        "--pool-size", "4", "--m-start", "4", "--imag-horizon", "4",
        "--screen-eps", "2", "--confirm-eps", "1", "--explore-eps", "1",
        "--eval-every", "2", "--eval-step-milestones", "", "--eval-seeds", "2",
        "--seed", "29", "--device", "cpu",
    ]
    ref = run_training(parser.parse_args(base + ["--iterations", "2"]))
    assert len(ref["history"]) == 2
    assert ref["history"][-1]["arch_j_imag"] is not None
    assert ref["history"][-1]["eval_id_w15"] is not None

    ckpt = str(tmp_path / "v3_arch.pt")
    run_training(parser.parse_args(base + ["--iterations", "1", "--ckpt-every", "1", "--save-ckpt", ckpt]))
    s2 = run_training(parser.parse_args(base + ["--iterations", "2", "--resume-ckpt", ckpt, "--save-ckpt", ckpt]))
    for key in ("env_steps", "screen_best", "elite_return", "arch_j_imag", "r_improve", "draft_act_rms"):
        assert s2["history"][1][key] == ref["history"][1][key], f"architect_only resume mismatch on {key}"


def test_v3_ucb_lcb_archive_properties():
    sigma_buf = 100.0
    mk_g = lambda: StrategyGraph.random_init(1, 8, d_z=16, d_a=2, top_k=4, edge_rank=4, node_mlp_rank=0, d_s=0)
    inc = EliteEntry(policy_id=1, graph=mk_g(), mean_return=-100.0, source="live", iteration=1, returns=[-100.0] * 8)
    brittle = EliteEntry(policy_id=2, graph=mk_g(), mean_return=200.0, source="live", iteration=2, returns=[200.0])

    # 1-ep lucky contender earns confirmation but cannot displace mature incumbent
    chosen = ucb_lcb_select_challenger(inc, [brittle], sigma_buf)
    assert chosen is brittle
    elites, contenders, promoted, _ = ucb_lcb_update_elites_and_prune([inc], [brittle], sigma_buf, n_min=4)
    assert promoted is None and elites[0] is inc

    # After proving steady +120 over 4 eps, promotes cleanly
    brittle.returns = [200.0, 110.0, 100.0, 130.0]
    brittle.mean_return = 135.0
    elites, contenders, promoted, _ = ucb_lcb_update_elites_and_prune(elites, contenders, sigma_buf, n_min=4)
    assert promoted is brittle and elites[0] is brittle


def test_v3_0_1_grounding_and_spear_consolidation():
    torch.manual_seed(42)
    env = make_stoch_env("LunarLanderContinuous-v3", enable_wind=True, max_episode_steps=30)
    buf = StratifiedEpisodeBuffer(max_episodes=20, seed=42)
    try:
        for sd in range(8):
            buf.add_episode(rollout_random_episode(env, seed=sd, mode="mixed"))
    finally:
        env.close()

    wm = WorldModel(d_obs=8, d_act=2, d_e=16, simnorm_v=4, d_m=8, d_h=32, n_w=4, k_w=4, rew_bins=51)
    critic = ValueEnsembleCritic(d_z=24, d_hid=32, n_ens=3, num_bins=51)
    tgt = critic.make_target_copy()

    # Zero-init logits decode cleanly to ~0.0
    assert float(critic.v_mean(torch.randn(4, 24)).abs().max().item()) < 1e-4

    # Top-quartile sampling returns ep_ret and recent_median_return is finite
    batch = buf.sample_sequences(6, 16, tail_frac=0.25, top_quartile_prob=0.5)
    assert batch.ep_ret is not None and batch.ep_ret.shape == (6, 16)
    med = buf.recent_median_return()
    assert -1e6 < med < 1e6

    # WM grounding losses (EP-IDM + Barlow Twins + val_aux + O(1) simplex KL) flow to all trainable params
    wm.zero_grad()
    loss, m = compute_world_model_loss(wm, batch, train_horizon=4, lambda_idm=1.0, lambda_bt=1.0, lambda_val_aux=0.5)
    assert torch.isfinite(loss) and m["l_idm"] > 0.0 and m["l_bt"] > 0.0 and m["l_val_aux"] > 0.0
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in wm.trainable_parameters())

    diag = evaluate_wm_diagnostics(wm, buf.all_episodes(), horizon=4)
    assert "e_to_obs_r2_mean" in diag and "e_eff_rank" in diag and "wm_term_exact_e_mae" in diag

    # SPEAR/TSIL recalibrated L_cons zeroes out batches strictly below median_ret
    g = StrategyGraph.random_init(1, 8, d_z=24, d_a=2, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=4)
    with torch.no_grad():
        z_s, _, _, _ = wm.encode_sequence(batch.obs, batch.act, batch.is_first, use_ema=True)
    l_zero, m_zero = compute_consolidation_loss(
        critic, tgt, g, z_s, batch.act, batch.rew, batch.cont, batch.is_first, batch.is_valid_act,
        ep_ret_seq=batch.ep_ret, median_ret=1e9, positive_adv_only=True,
    )
    assert float(l_zero.item()) == 0.0 and m_zero["cons_pos_adv_frac"] == 0.0

    # Read-only topk_flip_rate is returned cleanly in [0, 1]
    e0 = simnorm(torch.randn(1, 4, 16), 4)
    _, _, m_im = compute_imagination_objective(
        wm, critic, g, e0, torch.randn(1, 4, 32), torch.randn(1, 4, 24), torch.zeros(1, 4, 8), torch.zeros(1, 4, 4),
        horizon=5, beta_unc=0.5,
    )
    assert 0.0 <= m_im["topk_flip_rate"] <= 1.0

