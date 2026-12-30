"""Unit tests for Strategy Critic v3.1 (Parallel Strategy Pool, Return Prior, Thompson Allocation, Brief Conditioning)."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from envs_stoch import EpisodeRecord, StratifiedEpisodeBuffer, build_episode_record, make_stoch_env
from rollout_workers import ParallelRolloutPool, RolloutTask, _execute_single_unseeded
from strategy_architect import StrategyArchitect
from strategy_critic import (
    PRIOR_FEAT_DIM,
    PriorReplayBuffer,
    StrategyReturnPrior,
    ValueEnsembleCritic,
    compute_imagination_objective,
    thompson_allocate_batch,
)
from strategy_graph import StrategyGraph, apply_graph_delta_diff
from train_graph import TopKArchive, build_parser, run_training
from world_motor import WorldModel, barlow_twins_loss, compute_world_model_loss, simnorm


def _dummy_ep(ep_return: float, ep_len: int = 4, policy_id: int = 1) -> EpisodeRecord:
    obs = [np.zeros(8, dtype=np.float32) for _ in range(ep_len + 1)]
    act = [np.zeros(2, dtype=np.float32) for _ in range(ep_len)]
    rew = [0.0] * (ep_len - 1) + [float(ep_return)]
    cont = [1.0] * (ep_len - 1) + [0.0]
    return build_episode_record(obs, act, rew, cont, policy_id=policy_id, terminated=True)


def test_v3_1_thompson_allocation_calibrated():
    rng = np.random.default_rng(123)
    N = 20
    # 1. `pending_i += 1` spreads 32 slots across multiple promising candidates (not all 32 on 1 candidate)
    mu_0 = np.zeros(N, dtype=np.float64)
    mu_0[:4] = 1.0  # 4 equally promising candidates
    var_0 = np.ones(N, dtype=np.float64) * 1.0
    n_obs = np.zeros(N, dtype=np.float64)
    mean_obs = np.zeros(N, dtype=np.float64)
    picks = thompson_allocate_batch(mu_0, var_0, n_obs, mean_obs, sigma_env_sq=0.25, n_episodes=32, rng=rng)
    assert len(picks) == 32
    assert len(set(picks)) >= 5, f"Expected Thompson pending updates to spread slots, got {len(set(picks))} unique"

    # 2. `sigma_cal_sq = 1.0` prevents an untrained prior (tiny ensemble variance) from overriding real rollouts
    prior = StrategyReturnPrior(in_dim=PRIOR_FEAT_DIM, hid=32, n_ens=5)
    assert abs(float(prior.sigma_cal_sq.item()) - 1.0) < 1e-6
    feats = torch.randn(4, PRIOR_FEAT_DIM)
    p_mu, p_var = prior.predict_prior(feats)
    assert (p_var >= 1.0 - 1e-5).all(), f"Expected var_0 >= sigma_cal_sq=1.0, got min={p_var.min().item()}"
    # Candidate 0 has n=1 real episode at +3.0 std; candidates 1..3 have n=0 and prior ~0.0
    n_o = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    r_o = np.array([3.0, 0.0, 0.0, 0.0], dtype=np.float64)
    picks_confirm = thompson_allocate_batch(
        p_mu.numpy(), p_var.numpy(), n_o, r_o, sigma_env_sq=0.25, n_episodes=16, rng=np.random.default_rng(7)
    )
    c0_count = sum(1 for p in picks_confirm if p == 0)
    assert c0_count >= 4, f"High-mean n=1 candidate did not get enough confirmation episodes: {c0_count}/16"


def test_v3_1_return_prior_standalone():
    torch.manual_seed(42)
    prior = StrategyReturnPrior(in_dim=PRIOR_FEAT_DIM, hid=32, n_ens=5)
    opt = torch.optim.Adam(prior.trainable_parameters(), lr=5e-3)

    X = torch.randn(128, PRIOR_FEAT_DIM)
    w_true = torch.tensor([1.5, -0.5, 0.3, 0.2, -0.4, 0.1, 0.2, -0.1, 0.5])
    y = X @ w_true

    # Out-of-sample calibration update before training changes sigma_cal_sq cleanly
    mu_before, _ = prior.predict_prior(X[:32])
    loss_before = float(prior.compute_loss(X, y).item())
    cal_after = prior.update_calibration(mu_before, y[:32])
    assert cal_after > 0.0 and cal_after != 1.0

    prior.train()
    for _ in range(80):
        opt.zero_grad()
        loss = prior.compute_loss(X, y)
        loss.backward()
        opt.step()

    loss_after = float(prior.compute_loss(X, y).item())
    assert loss_after < 0.2 * loss_before, f"StrategyReturnPrior failed to fit synthetic data: {loss_before:.3f} -> {loss_after:.3f}"


def test_v3_1_brief_and_vector_beta_unc():
    torch.manual_seed(99)
    d_z, d_a, M = 24, 2, 16
    arch = StrategyArchitect(
        d_z=d_z, d_a=d_a, m_max=M, edge_rank=4, node_mlp_rank=4, d_s=4,
        d_model=32, n_heads=4, n_layers=1, k_ctx=8, k_edit=3,
    )
    g_p = StrategyGraph.random_init(1, M, d_z=d_z, d_a=d_a, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=4)
    rf = torch.randn(1, 8, d_z + d_a + 2)
    rm = torch.ones(1, 8)
    occ = torch.full((1, M), 1.0 / M)
    nb = torch.randn(1, M)
    eb = torch.randn(1, M, M)

    g_pos, _, _, _, _ = arch.forward_stochastic(
        g_p, rf, rm, occ=occ, node_blame=nb, edge_blame=eb, brief=torch.tensor([[1.0]]), deterministic=True
    )
    g_neg, _, _, _, _ = arch.forward_stochastic(
        g_p, rf, rm, occ=occ, node_blame=nb, edge_blame=eb, brief=torch.tensor([[-1.0]]), deterministic=True
    )
    diff_u = float((g_pos.U - g_neg.U).abs().max().item())
    assert diff_u > 1e-5, f"Architect ignored brief=+1 vs brief=-1! diff_u={diff_u}"

    # Vector beta_unc [B] with opposite signs produces distinct scores when critic heads disagree
    wm = WorldModel(d_obs=8, d_act=2, d_e=16, simnorm_v=4, d_m=8, d_h=32, n_w=4, k_w=4, rew_bins=51)
    critic = ValueEnsembleCritic(d_z=24, d_hid=32, n_ens=4, num_bins=51)
    with torch.no_grad():
        for k, h in enumerate(critic.v_heads):
            target_v = -50.0 if k < 2 else +50.0
            h.out.bias.copy_(torch.log(critic.twohot.encode(torch.tensor(target_v)).clamp(min=1e-6)))
    g_pair = StrategyGraph.cat([g_p, g_p])  # two identical graphs
    e_s = simnorm(torch.randn(1, 4, 16), 4).expand(2, -1, -1).contiguous()
    h_s = torch.randn(1, 4, 32).expand(2, -1, -1).contiguous()
    z_s = torch.randn(1, 4, 24).expand(2, -1, -1).contiguous()
    p_s = torch.zeros(2, 4, M)
    s_s = torch.zeros(2, 4, 4)

    torch.manual_seed(0)
    beta_vec = torch.tensor([-0.5, +0.5])  # UCB (optimistic) vs LCB (pessimistic)
    # Use deterministic prior check by testing critic.v_agg directly + compute_imagination_objective shape & j_std
    v_vec = critic.v_agg(z_s, beta_unc=beta_vec)
    assert float(v_vec[0].mean().item()) > float(v_vec[1].mean().item()) + 10.0, (
        f"Vector beta_unc UCB/LCB ordering failed: {v_vec[0].mean().item():.2f} vs {v_vec[1].mean().item():.2f}"
    )
    scores, _, metrics = compute_imagination_objective(
        wm, critic, g_pair, e_s, h_s, z_s, p_s, s_s, horizon=4, beta_unc=beta_vec
    )
    assert scores.shape == (2,)
    assert "j_std" in metrics and metrics["j_std"].shape == (2,)
    assert float(metrics["j_std"].mean().item()) > 1.0
    assert float(scores[0].item()) > float(scores[1].item())

    # Optional --actor-grad reinforce flows finite gradients through stochastic StrategyGraph
    g_st = StrategyGraph.random_init(1, M, d_z=d_z, d_a=d_a, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=4, stochastic=True)
    g_st.U.requires_grad_(True)
    g_st.log_std.requires_grad_(True)  # type: ignore[union-attr]
    sc_rf, _, _ = compute_imagination_objective(
        wm, critic, g_st, e_s[:1], h_s[:1], z_s[:1], p_s[:1], s_s[:1], horizon=3, actor_grad="reinforce"
    )
    (-sc_rf.mean()).backward()
    assert g_st.U.grad is not None and torch.isfinite(g_st.U.grad).all()
    assert g_st.log_std.grad is not None and torch.isfinite(g_st.log_std.grad).all()  # type: ignore[union-attr]


def test_v3_1_edit_mask_and_peer_equivariance():
    torch.manual_seed(31)
    M, d_z, d_a = 16, 24, 2
    g_p = StrategyGraph.random_init(1, M, d_z=d_z, d_a=d_a, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=4)
    # Give non-uniform parent biases in [-5, 0]
    b_init = torch.linspace(-5.0, 0.0, M).unsqueeze(0)
    g_p = StrategyGraph(
        K=g_p.K, U=g_p.U, E_out=g_p.E_out, E_in=g_p.E_in, b=b_init,
        A=g_p.A, B_w=g_p.B_w, S_g=g_p.S_g, S_u=g_p.S_u, top_k=4,
    )
    edit_mask = torch.zeros(1, M)
    edit_mask[0, :3] = 1.0
    # Push edited node 0's bias strongly positive so b_pre.max() shifts > 0!
    db_raw = torch.ones(1, M) * 3.0
    g_out, _ = apply_graph_delta_diff(
        g_p,
        torch.randn_like(g_p.K),
        torch.randn_like(g_p.U),
        torch.randn_like(g_p.E_out),
        torch.randn_like(g_p.E_in),
        db_raw,
        torch.ones(1, M),
        dA_raw=torch.randn_like(g_p.A),
        dB_raw=torch.randn_like(g_p.B_w),
        dSg_raw=torch.randn_like(g_p.S_g),
        dSu_raw=torch.randn_like(g_p.S_u),
        edit_mask=edit_mask,
    )
    # All untouched nodes (indices 3..M-1) MUST be bit-for-bit identical including `b`!
    assert torch.equal(g_out.b[:, 3:], g_p.b[:, 3:]), (
        f"Untouched node biases drifted! max diff={(g_out.b[:, 3:] - g_p.b[:, 3:]).abs().max().item()}"
    )
    assert torch.equal(g_out.U[:, 3:], g_p.U[:, 3:])
    assert torch.equal(g_out.K[:, 3:], g_p.K[:, 3:])

    # peer_G selection is strictly permutation-equivariant even when peer_G.b is identically 0.0!
    arch = StrategyArchitect(
        d_z=d_z, d_a=d_a, m_max=M, edge_rank=4, node_mlp_rank=4, d_s=4,
        d_model=32, n_heads=4, n_layers=1, k_ctx=6, k_edit=3,
    )
    arch.eval()
    peer = StrategyGraph.random_init(1, M, d_z=d_z, d_a=d_a, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=4)
    peer = StrategyGraph(
        K=peer.K, U=peer.U, E_out=peer.E_out, E_in=peer.E_in, b=torch.zeros_like(peer.b),
        A=peer.A, B_w=peer.B_w, S_g=peer.S_g, S_u=peer.S_u, top_k=4,
    )
    perm = torch.randperm(M)
    peer_perm = peer.permute_slots(perm)
    peer_occ = torch.rand(1, M)
    peer_occ_perm = peer_occ[:, perm]

    rf = torch.randn(1, 8, d_z + d_a + 2)
    rm = torch.ones(1, 8)
    occ = torch.linspace(0.01, 0.1, M).unsqueeze(0)
    nb = torch.linspace(-1.0, 1.0, M).unsqueeze(0)
    eb = torch.zeros(1, M, M)

    # Without peer_occ (uses U.norm + B_w.norm)
    out1, _, _, _, _ = arch.forward_stochastic(g_p, rf, rm, occ=occ, node_blame=nb, edge_blame=eb, peer_G=peer, deterministic=True)
    out2, _, _, _, _ = arch.forward_stochastic(g_p, rf, rm, occ=occ, node_blame=nb, edge_blame=eb, peer_G=peer_perm, deterministic=True)
    assert torch.allclose(out1.U, out2.U, atol=1e-5), f"peer_G fallback selection not permutation-equivariant: {(out1.U - out2.U).abs().max().item()}"

    # With explicit peer_occ
    out3, _, _, _, _ = arch.forward_stochastic(
        g_p, rf, rm, occ=occ, node_blame=nb, edge_blame=eb, peer_G=peer, peer_occ=peer_occ, deterministic=True
    )
    out4, _, _, _, _ = arch.forward_stochastic(
        g_p, rf, rm, occ=occ, node_blame=nb, edge_blame=eb, peer_G=peer_perm, peer_occ=peer_occ_perm, deterministic=True
    )
    assert torch.allclose(out3.U, out4.U, atol=1e-5), f"peer_G occ selection not permutation-equivariant: {(out3.U - out4.U).abs().max().item()}"


def test_v3_1_parallel_workers_seed_free():
    env_cfg = dict(
        env_name="LunarLanderContinuous-v3",
        enable_wind=True,
        wind_power=15.0,
        turbulence_power=1.5,
        enable_gust=False,
        max_episode_steps=20,
    )
    wm_cfg = dict(d_obs=8, d_act=2, d_e=16, simnorm_v=4, d_m=8, d_h=32, n_w=4, k_w=4, rew_bins=41)
    wm = WorldModel(**wm_cfg)
    g = StrategyGraph.random_init(1, 16, d_z=24, d_a=2, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=4)

    # 1. Direct guard verifying _execute_single_unseeded passes ZERO seed argument to env.reset()
    seeded_calls: list[tuple] = []

    class _NoSeedEnv(gym.Wrapper):
        def reset(self, *args, **kwargs):
            if args or ("seed" in kwargs and kwargs["seed"] is not None):
                seeded_calls.append((args, dict(kwargs)))
            return self.env.reset(*args, **kwargs)

    env = _NoSeedEnv(make_stoch_env(**env_cfg))
    try:
        ep, eff, act_s, occ = _execute_single_unseeded(env, wm, g, policy_id=1, iteration=1)
        assert not seeded_calls, f"_execute_single_unseeded passed seed: {seeded_calls}"
        assert ep.seed == -1 and ep.ep_len > 0 and abs(float(occ.sum().item()) - 1.0) < 1e-4
    finally:
        env.close()

    # 2. Parallel 2-worker spawn pool runs 8 episodes cleanly with valid EpisodeRecords
    pool = ParallelRolloutPool(env_cfg, wm_cfg, num_workers=2, base_seed=77)
    try:
        tasks = [
            RolloutTask(task_idx=i, graph_state=g.state_dict(), policy_id=10 + i, iteration=1)
            for i in range(8)
        ]
        results = pool.run_batch(wm, tasks)
        assert len(results) == 8
        assert [r.task_idx for r in results] == list(range(8))
        for r in results:
            assert isinstance(r.episode, EpisodeRecord)
            assert r.episode.seed == -1 and r.episode.ep_len > 0
            assert r.episode.obs.shape[0] == r.episode.ep_len + 1
            assert abs(float(r.occ.sum().item()) - 1.0) < 1e-4
    finally:
        pool.close()


def test_v3_1_ckpt_resume_parity(tmp_path):
    # 1. Exact state_dict / load_state_dict parity for TopKArchive, StrategyReturnPrior, and PriorReplayBuffer
    torch.manual_seed(55)
    arch1 = TopKArchive(max_size=4, n_min_crown=2)
    g1 = StrategyGraph.random_init(1, 8, d_z=16, d_a=2, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=4)
    g2 = StrategyGraph.random_init(1, 8, d_z=16, d_a=2, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=4)
    occ1 = torch.full((8,), 1.0 / 8.0)
    arch1.record_episode(1, _dummy_ep(-50.0, policy_id=1), graph=g1, source="live", iteration=1, occ=occ1)
    arch1.record_episode(1, _dummy_ep(-30.0, policy_id=1), occ=occ1)
    arch1.record_episode(2, _dummy_ep(+120.0, policy_id=2), graph=g2, source="adam", iteration=2, occ=occ1)
    arch1.prune()
    # Best must be policy 1 (n=2 >= n_min_crown), while high-mean n=1 policy 2 stays in archive!
    assert arch1.best().policy_id == 1 and len(arch1.entries) == 2

    arch2 = TopKArchive(max_size=1, n_min_crown=9)
    arch2.load_state_dict(arch1.state_dict())
    assert len(arch2.entries) == len(arch1.entries)
    assert arch2.best().policy_id == arch1.best().policy_id
    assert arch2.entries[1].mean_return == arch1.entries[1].mean_return
    assert torch.equal(arch2.entries[0].graph.U, arch1.entries[0].graph.U)

    p1 = StrategyReturnPrior(hid=32, n_ens=5)
    p1.update_calibration(torch.zeros(4), torch.ones(4) * 2.0)
    p2 = StrategyReturnPrior(hid=32, n_ens=5)
    p2.load_state_dict(p1.state_dict())
    x_test = torch.randn(6, PRIOR_FEAT_DIM)
    assert torch.equal(p1.predict_prior(x_test)[0], p2.predict_prior(x_test)[0])
    assert torch.equal(p1.sigma_cal_sq, p2.sigma_cal_sq)

    pb1 = PriorReplayBuffer(max_size=32)
    pb1.add_batch(torch.randn(10, PRIOR_FEAT_DIM), torch.randn(10))
    pb2 = PriorReplayBuffer(max_size=8)
    pb2.load_state_dict(pb1.state_dict())
    assert len(pb2) == len(pb1) == 10
    assert torch.equal(pb1._feats[:10], pb2._feats[:10])
    assert torch.equal(pb1._targets[:10], pb2._targets[:10])

    # 2. End-to-end v3.1 save/resume bit-exact parity across TopKArchive, ReturnPrior, and Thompson allocation
    parser = build_parser()
    base = [
        "--env", "LunarLanderContinuous-v3",
        "--mode", "adam_only",
        "--max-episode-steps", "20",
        "--m-max", "16", "--top-k", "4", "--edge-rank", "4", "--node-mlp-rank", "4", "--d-s", "4",
        "--d-e", "16", "--simnorm-v", "4", "--d-m", "8", "--d-h", "32", "--n-w", "4", "--k-w", "4",
        "--rew-bins", "41", "--val-bins", "41", "--wm-train-horizon", "2",
        "--d-c", "32", "--n-ens", "3",
        "--cold-start-episodes", "4", "--wm-warmup-steps", "2", "--critic-warmup-steps", "2",
        "--wm-steps", "2", "--wm-batch-size", "4", "--wm-seq-len", "12",
        "--critic-steps", "2", "--critic-batch-size", "4", "--critic-seq-len", "12",
        "--cons-batch-size", "4", "--cons-seq-len", "12", "--lambda-cons", "0.15",
        "--n-opt", "2", "--m-start", "4", "--pool-m-start", "4", "--imag-horizon", "4",
        "--pool-size", "8", "--episodes-per-iter", "6", "--num-workers", "1",
        "--prior-steps", "4", "--prior-batch-size", "8",
        "--eval-every", "0", "--eval-step-milestones", "",
        "--seed", "31", "--device", "cpu",
    ]
    ref = run_training(parser.parse_args(base + ["--iterations", "2"]))
    ckpt = str(tmp_path / "v31_parity.pt")
    run_training(parser.parse_args(base + ["--iterations", "1", "--ckpt-every", "1", "--save-ckpt", ckpt]))
    resumed = run_training(parser.parse_args(base + ["--iterations", "2", "--resume-ckpt", ckpt, "--save-ckpt", ckpt]))
    for key in ("env_steps", "screen_best", "elite_return", "sigma_cal", "unique_tested", "tier0_picks", "l_dyn", "l_v"):
        assert resumed["history"][1][key] == ref["history"][1][key], f"v3.1 resume mismatch on {key}"


def test_v3_1_2_barlow_twins_and_detached_pred_e():
    torch.manual_seed(312)
    # 1. Frobenius-per-dim Barlow Twins strongly penalizes partial rank-10 collapse at D=32 and is D-invariant
    N = 512
    z10 = torch.randn(N, 10)
    proj32 = torch.randn(10, 32) / np.sqrt(10.0)
    u_rank10 = (z10 @ proj32) * 1.5
    k_rank10 = u_rank10 + 0.05 * torch.randn_like(u_rank10)
    l_rank10 = float(barlow_twins_loss(u_rank10, k_rank10).item())
    assert l_rank10 > 0.35, f"Expected strong penalty on rank-10 collapse at D=32, got {l_rank10:.4f}"

    u_full32 = torch.randn(N, 32) * 1.5
    l_full32 = float(barlow_twins_loss(u_full32, u_full32 + 0.1 * torch.randn_like(u_full32)).item())
    assert l_full32 < 0.25, f"Expected low loss on full-rank u_std=1.5, got {l_full32:.4f}"

    # Dimension invariance: 50% rank collapse at D=32 vs D=64 should produce comparable loss
    u_half32 = (torch.randn(N, 16) @ (torch.randn(16, 32) / np.sqrt(16.0))) * 1.5
    u_half64 = (torch.randn(N, 32) @ (torch.randn(32, 64) / np.sqrt(32.0))) * 1.5
    l_half32 = float(barlow_twins_loss(u_half32, u_half32 + 0.05 * torch.randn_like(u_half32)).item())
    l_half64 = float(barlow_twins_loss(u_half64, u_half64 + 0.05 * torch.randn_like(u_half64)).item())
    assert abs(l_half32 - l_half64) < 0.25, f"Expected D-invariant half-rank loss: D=32 ({l_half32:.3f}) vs D=64 ({l_half64:.3f})"

    # 2. Detached e_cur in pred_e still flows finite gradients to all WM submodules
    wm = WorldModel(d_obs=8, d_act=2, d_e=16, simnorm_v=4, d_m=8, d_h=32, n_w=4, k_w=4, rew_bins=41)
    buf = StratifiedEpisodeBuffer(max_episodes=16, seed=7)
    for pid in range(4):
        obs = [np.random.randn(8).astype(np.float32) for _ in range(17)]
        act = [np.random.uniform(-1, 1, size=2).astype(np.float32) for _ in range(16)]
        rew = [0.5] * 15 + [-10.0 if pid % 2 == 0 else 10.0]
        cont = [1.0] * 15 + [0.0]
        buf.add_episode(build_episode_record(obs, act, rew, cont, policy_id=pid, terminated=True))
    batch = buf.sample_sequences(4, 12, device="cpu", gamma=0.99)
    wm.zero_grad()
    lw, m = compute_world_model_loss(wm, batch, train_horizon=3, lambda_idm=4.0, lambda_bt=1.0, lambda_val_aux=0.1)
    assert torch.isfinite(lw)
    lw.backward()
    for name, mod in (
        ("obs_encoder", wm.obs_encoder),
        ("dyn_mlp", wm.dyn_mlp),
        ("pred_head", wm.pred_head),
        ("post", wm.post),
        ("prior", wm.prior),
        ("bt_proj", wm.bt_proj),
        ("idm1_head", wm.idm1_head),
        ("idm4_head", wm.idm4_head),
        ("rew_head", wm.rew_head),
        ("cont_head", wm.cont_head),
    ):
        gnorm = sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None)
        assert gnorm > 0.0, f"Zero gradient on WorldModel.{name} after detached pred_e skip!"


def test_v3_1_2_archive_staleness_decay_and_diversity():
    torch.manual_seed(313)
    arch = TopKArchive(max_size=6, n_min_crown=4, eval_window=8, age_decay=0.85)
    graphs = [
        StrategyGraph.random_init(1, 8, d_z=16, d_a=2, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=4)
        for _ in range(6)
    ]
    occ = torch.full((8,), 1.0 / 8.0)

    # Stale n=4 policy from iter 5 (mean=-75)
    for _ in range(4):
        arch.record_episode(1, _dummy_ep(-75.0, policy_id=1), graph=graphs[0], source="adam", iteration=5, occ=occ)
    # Fresh n=3 policy at iter 19 (mean=-65)
    for _ in range(3):
        arch.record_episode(2, _dummy_ep(-65.0, policy_id=2), graph=graphs[1], source="adam", iteration=19, occ=occ)
    # Lucky n=1 policy at iter 19 (same raw mean -65 as policy 2, should rank below proven n=3 under shrinkage)
    arch.record_episode(3, _dummy_ep(-65.0, policy_id=3), graph=graphs[2], source="tier0_rand", iteration=19, occ=occ)
    # Extra diverse policies
    for idx, (pid, ret) in enumerate([(4, -85.0), (5, -90.0), (6, -95.0)], start=3):
        for _ in range(2):
            arch.record_episode(pid, _dummy_ep(ret, policy_id=pid), graph=graphs[idx], source="adam", iteration=18, occ=occ)

    cur_iter = 20
    mu_buf = -150.0
    e_stale = arch.get(1)
    e_fresh = arch.get(2)
    e_lucky = arch.get(3)
    assert e_stale is not None and e_fresh is not None and e_lucky is not None

    # 1. Effective n decays smoothly with staleness
    n_eff_stale = arch.effective_n(e_stale, cur_iter)
    assert abs(n_eff_stale - 4.0 * (0.85 ** 15)) < 1e-6 and n_eff_stale < 0.4
    assert abs(arch.effective_n(e_fresh, cur_iter) - 3.0 * 0.85) < 1e-6

    # 2. Stale n=4 ghost cannot block fresh n=3 from claiming #1
    best_e = arch.best(cur_iter=cur_iter, mu_buf=mu_buf)
    assert best_e is not None and best_e.policy_id == 2, f"Expected fresh policy 2 as #1, got {best_e.policy_id if best_e else None}"

    # 3. Empirical-Bayes shrunk_mean ranks proven n=3 above noisy n=1 at identical raw mean
    assert arch.shrunk_mean(e_fresh, cur_iter, mu_buf) > arch.shrunk_mean(e_lucky, cur_iter, mu_buf)

    # 4. top_k(4) returns 4 distinct policies in descending shrunk_mean order
    top4 = arch.top_k(4, cur_iter=cur_iter, mu_buf=mu_buf)
    assert len(top4) == 4 and len({e.policy_id for e in top4}) == 4
    assert top4[0].policy_id == 2

    # 5. state_dict / load_state_dict preserves last_eval_iter and age_decay
    arch_copy = TopKArchive(max_size=2, n_min_crown=9, age_decay=0.5)
    arch_copy.load_state_dict(arch.state_dict())
    assert abs(arch_copy.age_decay - 0.85) < 1e-9
    assert arch_copy.get(1).last_eval_iter == 5
    assert arch_copy.get(2).last_eval_iter == 19
    assert arch_copy.best(cur_iter=cur_iter, mu_buf=mu_buf).policy_id == 2

