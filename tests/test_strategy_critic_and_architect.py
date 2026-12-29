"""Unit and integration tests for Phase 2 (PopArtTQCStrategyCritic) and Phase 3 (IterativeGraphArchitect)."""

from __future__ import annotations

import torch

from envs_stoch import StratifiedEpisodeBuffer, make_stoch_env, rollout_graph_episode, rollout_random_episode
from strategy_architect import (
    IterativeGraphArchitect,
    build_trajectory_evidence,
    compute_behavioral_supervision_loss,
    compute_imagination_objective,
)
from strategy_critic import (
    PopArtTQCStrategyCritic,
    compute_offpolicy_td_loss,
    compute_onpolicy_mc_loss,
    compute_ref_iql_loss,
    crn_pairwise_ranking_loss,
)
from strategy_graph import StrategyGraph
from world_motor import WorldMotorSubstrate


def test_critic_permutation_invariance_and_ood_epistemic_uncertainty():
    torch.manual_seed(42)
    critic = PopArtTQCStrategyCritic(d_z=32, d_act=2, d_u=8, d_c=48, n_ens=5, n_quant=16, n_vref=3)
    critic.eval()

    g = StrategyGraph.random_init(3, 10, 32, 8, n_active=4)
    z = torch.randn(3, 32)
    a = torch.randn(3, 2).tanh()
    _, p = g.route_step(z, torch.zeros(3, 10))

    perm = torch.randperm(10)
    g_perm = g.permute_slots(perm)
    p_perm = p[:, perm]

    with torch.no_grad():
        qn1, qr1, qm1, se1 = critic.forward_quantiles(z, a, p, g)
        qn2, qr2, qm2, se2 = critic.forward_quantiles(z, a, p_perm, g_perm)

    assert torch.allclose(qn1, qn2, atol=1e-5)
    assert torch.allclose(qr1, qr2, atol=1e-5)
    assert torch.allclose(qm1, qm2, atol=1e-5)
    assert torch.allclose(se1, se2, atol=1e-5)
    # Frozen prior_mlp induces genuine non-zero epistemic uncertainty on arbitrary graphs
    assert bool((se1 > 1e-4).all()), f"Collapsed epistemic uncertainty: {se1}"


def test_critic_popart_lockstep_and_telescoping_blame_identity():
    torch.manual_seed(7)
    critic = PopArtTQCStrategyCritic(d_z=32, d_act=2, d_u=8, d_c=48, n_ens=5, n_quant=16, n_vref=3)
    target = critic.make_target_copy()

    # Check frozen prior_mlp is excluded from all_popart_layers
    popart_layers = critic.all_popart_layers(target)
    prior_modules = set(critic.prior_mlp.modules()) | set(target.prior_mlp.modules())
    for layer in popart_layers:
        assert layer not in prior_modules

    # Exact telescoping identity: Delta_pol + Delta_env == r + gamma * c * V(z') - V(z)
    z_t = torch.randn(6, 32)
    a_t = torch.randn(6, 2).tanh()
    r_t = torch.randn(6) * 10.0
    c_t = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    z_next = torch.randn(6, 32)
    gamma = 0.99

    d_pol, d_env, v_t = critic.compute_blame_signals(z_t, a_t, r_t, c_t, z_next, gamma=gamma)
    _, _, v_next = critic.ref_values(z_next, torch.zeros_like(a_t))
    td_err = r_t + gamma * c_t * v_next - v_t
    assert torch.allclose(d_pol + d_env, td_err, atol=1e-5)

    # Lockstep PopArt update preserves Q_ref and V_ref outputs identically
    q_ref_before, v_mean_before, v_min_before = critic.ref_values(z_t, a_t)
    q_ref_tgt_before, v_mean_tgt_before, _ = target.ref_values(z_t, a_t)
    critic.ret_popart.update(
        torch.tensor([-100.0, 50.0, 200.0]),
        critic.all_popart_layers(target),
        sync_peers=[target.ret_popart],
    )
    q_ref_after, v_mean_after, v_min_after = critic.ref_values(z_t, a_t)
    q_ref_tgt_after, v_mean_tgt_after, _ = target.ref_values(z_t, a_t)
    assert torch.allclose(q_ref_before, q_ref_after, atol=1e-4)
    assert torch.allclose(v_mean_before, v_mean_after, atol=1e-4)
    assert torch.allclose(v_min_before, v_min_after, atol=1e-4)
    assert torch.allclose(q_ref_tgt_before, q_ref_tgt_after, atol=1e-4)
    assert torch.allclose(v_mean_tgt_before, v_mean_tgt_after, atol=1e-4)


def test_critic_losses_distributional_and_scalar_ablation():
    torch.manual_seed(11)
    wm = WorldMotorSubstrate(d_obs=8, d_act=2, d_e=16, d_h=48, n_w=8, k_w=8, d_z=32, d_u=8)
    wm_ema = wm.make_ema_copy()

    for n_quant in (16, 1):  # Test both PopArt-TQC (5x16) and Scalar PopArt MSE (5x1, A3)
        critic = PopArtTQCStrategyCritic(d_z=32, d_act=2, d_u=8, d_c=48, n_ens=5, n_quant=n_quant, n_vref=3)
        target = critic.make_target_copy()

        B, T = 6, 10
        obs = torch.randn(B, T, 8)
        act = torch.randn(B, T, 2).tanh()
        rew = torch.randn(B, T) * 5.0
        cont = torch.ones(B, T)
        is_first = torch.zeros(B, T)
        is_first[:, 0] = 1.0
        with torch.no_grad():
            z_seq, _, _, _, _, _, _ = wm_ema.encode_sequence(obs, act, is_first)

        graphs = StrategyGraph.random_init(B, 8, 32, 8, n_active=3)
        l_ref, y_ref, _ = compute_ref_iql_loss(
            critic, target, z_seq[:, 4], act[:, 4], rew[:, 4], cont[:, 4], z_seq[:, 5]
        )
        l_td, y_td, _ = compute_offpolicy_td_loss(
            critic, target, wm_ema, graphs, z_seq, act, rew, cont, is_first, warmup_steps=4
        )
        _, p_4 = graphs.route_step(z_seq[:, 4], torch.zeros(B, 8))
        l_mc, _ = compute_onpolicy_mc_loss(critic, graphs, z_seq[:, 4], act[:, 4], p_4, torch.randn(B) * 20.0)
        _, _, q_m, _ = critic.forward_quantiles(z_seq[:, 4], act[:, 4], p_4, graphs)
        l_rank = crn_pairwise_ranking_loss(q_m, torch.linspace(-50.0, 50.0, B), scale=50.0)

        total = l_ref + l_td + l_mc + 0.5 * l_rank
        assert torch.isfinite(total)
        total.backward()
        # Frozen prior_mlp must never receive gradients
        for p in critic.prior_mlp.parameters():
            assert p.grad is None
        # Learned output heads must receive finite gradients
        for out in list(critic.q_outs) + [critic.q_ref_out] + list(critic.v_ref_outs):
            assert out.weight.grad is not None and torch.isfinite(out.weight.grad).all()


def test_architect_permutation_equivariance_and_peer_invariance():
    torch.manual_seed(99)
    arch = IterativeGraphArchitect(d_z=32, d_u=8, d_a=64, n_rounds=2, n_heads=4, n_queries=6)
    arch.eval()

    B, M, T = 2, 8, 12
    g_draft = StrategyGraph.random_init(B, M, 32, 8, n_active=4)
    peer_g = StrategyGraph.random_init(B, M, 32, 8, n_active=3)
    telem = torch.randn(B, M, 4)
    stance = torch.tensor([[0.2, 1.0, 0.02], [-0.3, 0.25, 0.05]])

    # Build frame_seq using permutation-equivariant active_node_proj
    p_seq = torch.softmax(torch.randn(B, T, M), dim=-1)
    base_frames = torch.randn(B, T, 32 + 2 * 8 + 5)
    traj_mask = torch.ones(B, T)
    traj_mask[0, 8:] = 0.0
    rel_ret = torch.tensor([[0.5], [-0.8]])

    perm_draft = torch.randperm(M)
    perm_peer = torch.randperm(M)

    with torch.no_grad():
        frames1 = torch.cat([base_frames, arch.compute_active_node_proj(p_seq, g_draft)], dim=-1)
        out1 = arch(
            g_draft,
            telem,
            stance,
            traj_frames=frames1,
            traj_mask=traj_mask,
            rel_ret=rel_ret,
            peer_G=peer_g,
            sym_noise_std=0.0,
        )

        g_draft_p = g_draft.permute_slots(perm_draft)
        p_seq_p = p_seq[:, :, perm_draft]
        telem_p = telem[:, perm_draft, :]
        peer_g_p = peer_g.permute_slots(perm_peer)
        frames2 = torch.cat([base_frames, arch.compute_active_node_proj(p_seq_p, g_draft_p)], dim=-1)
        out2 = arch(
            g_draft_p,
            telem_p,
            stance,
            traj_frames=frames2,
            traj_mask=traj_mask,
            rel_ret=rel_ret,
            peer_G=peer_g_p,
            sym_noise_std=0.0,
        )

    out1_perm = out1.permute_slots(perm_draft)
    assert torch.allclose(out1_perm.K, out2.K, atol=1e-4)
    assert torch.allclose(out1_perm.U, out2.U, atol=1e-4)
    assert torch.allclose(out1_perm.E, out2.E, atol=1e-4)
    assert torch.allclose(out1_perm.b, out2.b, atol=1e-4)


def test_architect_evidence_beh_and_imagination_gradients():
    torch.manual_seed(5)
    wm = WorldMotorSubstrate(d_obs=8, d_act=2, d_e=16, d_h=48, n_w=8, k_w=8, d_z=32, d_u=8)
    wm_ema = wm.make_ema_copy()
    critic = PopArtTQCStrategyCritic(d_z=32, d_act=2, d_u=8, d_c=48, n_ens=5, n_quant=16, n_vref=3)
    arch = IterativeGraphArchitect(d_z=32, d_u=8, d_a=64, n_rounds=2, n_heads=4, n_queries=6)

    env = make_stoch_env("LunarLanderContinuous-v3", enable_wind=True, max_episode_steps=30)
    try:
        ep1 = rollout_random_episode(env, seed=1)
        ep2 = rollout_random_episode(env, seed=2)
    finally:
        env.close()

    g_blank = StrategyGraph.blank_init(2, 8, 32, 8)
    stance = torch.tensor([[0.0, 1.0, 0.02], [0.3, 0.25, 0.05]])

    # Test both blame modes (decomposed vs raw_td for A2)
    for blame_mode in ("decomposed", "raw_td"):
        frames, mask, rel_ret, telem = build_trajectory_evidence(
            wm_ema, critic, arch, g_blank, [ep1, ep2], max_len=24, blame_mode=blame_mode
        )
        assert frames.shape[-1] == arch.d_frame
        assert telem.shape == (2, 8, 4)

    # Freeze wm_ema & critic while training architect on L_beh + J_imag
    for p in wm.parameters():
        p.requires_grad_(False)
    for p in critic.parameters():
        p.requires_grad_(False)

    frames, mask, rel_ret, telem = build_trajectory_evidence(
        wm_ema, critic, arch, g_blank, [ep1, ep2], max_len=24, blame_mode="decomposed"
    )
    buf = StratifiedEpisodeBuffer(max_episodes=16)
    buf.add_episodes([ep1, ep2])
    seq = buf.sample_sequences(batch_size=2, seq_len=16)
    with torch.no_grad():
        z_t, h_t, _, _, e_t, _, _ = wm_ema.encode_sequence(seq.obs, seq.act, seq.is_first)

    l_beh, m_beh = compute_behavioral_supervision_loss(
        arch,
        wm_ema,
        g_blank,
        telem,
        stance,
        z_t,
        seq.act,
        seq.is_first,
        seq.is_valid_act,
        traj_frames=frames,
        traj_mask=mask,
        rel_ret=rel_ret,
    )
    assert torch.isfinite(l_beh)

    # Imagination objective G^(0..H) with alpha_q = 0.0 (action-grad only) and 0.6 (structural + action grad)
    g_out = arch(g_blank, telem, stance, traj_frames=frames, traj_mask=mask, rel_ret=rel_ret)
    h_s = h_t[:, 4:8].detach()  # [2, 4, d_h]
    e_s = e_t[:, 4:8].detach()  # [2, 4, d_e]
    z_s = z_t[:, 4:8].detach()  # [2, 4, d_z]
    p_s = torch.full((2, 4, 8), 1.0 / 8.0)

    j_act_only, _ = compute_imagination_objective(
        wm, critic, g_out, h_s, e_s, z_s, p_s, stance, horizon=4, s_particles=2, alpha_q_blend=0.0
    )
    j_blend, m_imag = compute_imagination_objective(
        wm,
        critic,
        g_out,
        h_s,
        e_s,
        z_s,
        p_s,
        stance,
        horizon=4,
        s_particles=2,
        alpha_q_blend=0.6,
        record_step_grad_norms=True,
    )
    total_loss = l_beh - j_act_only.mean() - j_blend.mean()
    assert torch.isfinite(total_loss)
    total_loss.backward()

    # Verify per-step ST-gradient norms exist across all H=4 steps
    step_norms = [float(a.grad.norm().item()) for a in m_imag["_action_tensors"]]
    assert len(step_norms) == 4
    assert all(n > 0.0 for n in step_norms), f"Zero ST grad at some step: {step_norms}"

    # Verify architect parameters received finite non-zero gradients
    arch_grad_norm = sum(float(p.grad.norm().item()) for p in arch.parameters() if p.grad is not None)
    assert arch_grad_norm > 0.0


def test_train_graph_end_to_end_smoke_a1_control_and_architect():
    from train_graph import build_parser, run_training

    parser = build_parser()
    for mode in ("adam_only", "architect_polish"):
        args = parser.parse_args(
            [
                "--env", "LunarLanderContinuous-v3",
                "--mode", mode,
                "--max-episode-steps", "40",
                "--d-h", "48",
                "--n-w", "8",
                "--k-w", "8",
                "--d-z", "32",
                "--d-u", "8",
                "--m-max", "8",
                "--d-c", "48",
                "--d-a", "64",
                "--arch-rounds", "2",
                "--iterations", "2",
                "--cold-start-episodes", "4",
                "--wm-warmup-steps", "4",
                "--wm-steps", "3",
                "--wm-batch-size", "4",
                "--wm-seq-len", "16",
                "--critic-steps", "3",
                "--critic-batch-size", "6",
                "--arch-steps", "2",
                "--n-opt", "2",
                "--portfolio-size", "3",
                "--n-contenders", "2",
                "--n-stage1", "1",
                "--n-stage2", "1",
                "--explore-episodes", "1",
                "--switch-episodes", "1",
                "--ood-eval-every", "2",
                "--ood-eval-seeds", "1",
                "--seed", "0",
                "--device", "cpu",
            ]
        )
        summary = run_training(args)
        assert summary["best_elite_crn"] is not None
        assert len(summary["history"]) == 2
        final_row = summary["final_row"]
        assert final_row["ood_wind20"] is not None
        assert final_row["eff_nodes"] >= 1.0
        if mode == "architect_polish":
            assert len(final_row["st_grad_norms"]) == 4
            assert final_row["ctx_sens"] >= 0.0


def test_train_graph_checkpoint_and_exact_resume(tmp_path):
    from train_graph import build_parser, run_training

    parser = build_parser()
    base_flags = [
        "--env", "LunarLanderContinuous-v3",
        "--mode", "architect_polish",
        "--max-episode-steps", "30",
        "--d-h", "32",
        "--n-w", "8",
        "--k-w", "8",
        "--d-z", "32",
        "--d-u", "8",
        "--m-max", "6",
        "--d-c", "32",
        "--d-a", "32",
        "--arch-rounds", "1",
        "--cold-start-episodes", "4",
        "--wm-warmup-steps", "3",
        "--wm-steps", "2",
        "--wm-batch-size", "4",
        "--wm-seq-len", "16",
        "--critic-steps", "2",
        "--critic-batch-size", "4",
        "--arch-steps", "2",
        "--n-opt", "2",
        "--portfolio-size", "4",
        "--n-contenders", "2",
        "--n-stage1", "1",
        "--n-stage2", "1",
        "--explore-episodes", "1",
        "--switch-episodes", "1",
        "--ood-eval-every", "0",
        "--seed", "42",
        "--device", "cpu",
    ]

    ref = run_training(parser.parse_args(base_flags + ["--iterations", "2"]))

    ckpt_file = str(tmp_path / "run_ckpt.pt")
    sum_file = str(tmp_path / "run_summary.json")
    s1 = run_training(
        parser.parse_args(
            base_flags + ["--iterations", "1", "--ckpt-every", "1", "--save-ckpt", ckpt_file, "--summary-out", sum_file]
        )
    )
    assert len(s1["history"]) == 1
    s2 = run_training(
        parser.parse_args(
            base_flags
            + ["--iterations", "2", "--resume-ckpt", ckpt_file, "--save-ckpt", ckpt_file, "--summary-out", sum_file]
        )
    )
    assert len(s2["history"]) == 2
    for key in ("iter_best_crn", "elite_best_crn", "ema_oos_r", "nll_gain", "pi_state_sens", "eff_nodes", "buf_eps"):
        assert s2["history"][1][key] == ref["history"][1][key], (
            f"Resume mismatch on {key}: {s2['history'][1][key]} vs {ref['history'][1][key]}"
        )


