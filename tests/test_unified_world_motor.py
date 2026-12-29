"""Unit and integration tests for Phase 0 (popart, strategy_graph, envs_stoch) and Phase 1 (world_motor)."""

from __future__ import annotations

import torch
import torch.nn as nn

from envs_stoch import (
    AdaptiveCRNPanel,
    StratifiedEpisodeBuffer,
    build_episode_record,
    get_benchmark_config,
    make_stoch_env,
    rollout_graph_episode,
    rollout_random_episode,
)
from popart import PopArtScale, symexp, symlog
from strategy_graph import StrategyGraph
from world_motor import (
    WorldMotorSubstrate,
    compute_world_motor_loss,
    sample_valid_segment_indices,
    soft_update_ema,
    sync_elite_graph_to_wm,
)


def test_popart_symlog_and_lockstep_output_preservation():
    x = torch.tensor([-200.0, -10.0, 0.0, 3.5, 150.0])
    assert torch.allclose(symexp(symlog(x)), x, rtol=1e-4, atol=1e-4)

    pa = PopArtScale(beta=0.2)
    pa_tgt = PopArtScale(beta=0.2)
    l_on = nn.Linear(8, 4)
    l_tg = nn.Linear(8, 4)
    l_tg.load_state_dict(l_on.state_dict())

    targets_init = torch.tensor([-100.0, 50.0, 200.0, -50.0])
    s0 = pa.init_from_targets(targets_init, sync_peers=[pa_tgt])
    assert s0 > 50.0
    assert abs(pa.scale.item() - pa_tgt.scale.item()) < 1e-6

    inp = torch.randn(5, 8)
    with torch.no_grad():
        y_on_before = l_on(inp) * pa.scale
        y_tg_before = l_tg(inp) * pa_tgt.scale

    new_targets = torch.tensor([-10.0, 10.0, 5.0])
    s1 = pa.update(new_targets, [l_on, l_tg], sync_peers=[pa_tgt])
    assert s1 != s0
    assert abs(pa.scale.item() - pa_tgt.scale.item()) < 1e-6

    with torch.no_grad():
        y_on_after = l_on(inp) * pa.scale
        y_tg_after = l_tg(inp) * pa_tgt.scale
    assert torch.allclose(y_on_before, y_on_after, atol=1e-5)
    assert torch.allclose(y_tg_before, y_tg_after, atol=1e-5)


def test_strategy_graph_canonicalize_routing_and_permutation_invariance():
    torch.manual_seed(0)
    g = StrategyGraph(
        K=torch.randn(2, 8, 16) * 5.0,
        U=torch.randn(2, 8, 4) * 10.0,
        E=torch.randn(2, 8, 8) * 5.0,
        b=torch.tensor([[3.0, 1.0, -10.0, -2.0, 0.0, 0.0, -20.0, -1.0],
                        [-5.0, -6.0, -7.0, -8.0, -9.0, -10.0, -11.0, -12.0]]),
    ).canonicalize()

    assert torch.allclose(g.K.norm(dim=-1), torch.ones(2, 8), atol=1e-5)
    assert float(g.U.abs().max()) <= 6.0 + 1e-6
    assert float(g.E.abs().max()) <= 2.5 + 1e-6
    assert float(g.b.max()) <= 1e-6
    assert float(g.b.min()) >= -8.0 - 1e-6
    assert torch.allclose(g.b.max(dim=-1).values, torch.zeros(2), atol=1e-6)

    # Permutation equivariance: permuting slots leaves routed u_t identical
    perm = torch.randperm(8)
    g_perm = g.permute_slots(perm)
    z_seq = torch.randn(2, 10, 16)
    is_first = torch.zeros(2, 10)
    is_first[:, 0] = 1.0
    is_first[:, 5] = 1.0

    u_orig, p_orig = g.route_sequence(z_seq, is_first=is_first)
    u_perm, p_perm = g_perm.route_sequence(z_seq, is_first=is_first)
    assert torch.allclose(u_orig, u_perm, atol=1e-5)
    assert torch.allclose(p_orig[:, :, perm], p_perm, atol=1e-5)

    # Unused slot leakage check: slot at b=-8 has tiny leakage when an active slot matches z
    g_sparse = StrategyGraph.random_init(1, 8, 16, 4, n_active=2)
    z_match = g_sparse.K[:, 0, :].clone()
    _, p_match = g_sparse.route_step(z_match, torch.zeros(1, 8))
    assert float(p_match[0, 2:].max()) < 0.005


def test_episode_boundary_invariant_and_stratified_buffer():
    # Synthetic episode with a -100 crash transition at the last step
    ep = build_episode_record(
        obs_list=[[float(i), 0.0] for i in range(6)],
        act_list=[[0.1, -0.2] for _ in range(5)],
        rew_list=[1.0, 1.0, 1.0, 1.0, -100.0],
        cont_list=[1.0, 1.0, 1.0, 1.0, 0.0],
        terminated=True,
    )
    assert ep.obs.shape == (6, 2)
    assert ep.is_first.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert ep.is_valid_act.tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]

    buf = StratifiedEpisodeBuffer(max_episodes=20, recent_frac=0.4, seed=42)
    for k in range(30):
        r_last = -100.0 + 10.0 * (k % 20)
        buf.add_episode(
            build_episode_record(
                obs_list=[[float(i), float(k)] for i in range(8)],
                act_list=[[0.2, -0.1] for _ in range(7)],
                rew_list=[0.5] * 6 + [r_last],
                cont_list=[1.0] * 6 + [0.0],
                terminated=True,
            )
        )
    assert len(buf) == 20
    seq = buf.sample_sequences(batch_size=4, seq_len=24, gamma=0.99)
    assert seq.obs.shape == (4, 24, 2)

    # Every row with is_first[:, t+1] == 1 must be preceded by is_valid_act[:, t] == 0 (the o_terminal row)
    for b in range(4):
        for t in range(23):
            if seq.is_first[b, t + 1] > 0.5:
                assert seq.is_valid_act[b, t] < 0.5

    # sample_valid_segment_indices must never cross is_first == 1 or include is_valid_act == 0
    seg_idx = sample_valid_segment_indices(
        seq.is_first,
        is_valid_act=seq.is_valid_act,
        lengths=(1, 2, 4, 8),
        segments_per_row=4,
    )
    assert len(seg_idx) > 0
    for b, st, L in seg_idx:
        assert bool((seq.is_valid_act[b, st : st + L] > 0.5).all())
        if L > 1:
            assert not bool((seq.is_first[b, st + 1 : st + L] > 0.5).any())


def test_world_motor_exact_zero_l_coord_and_mask_hygiene():
    torch.manual_seed(7)
    wm = WorldMotorSubstrate(d_obs=8, d_act=2, d_e=16, d_h=64, n_w=8, k_w=8, d_z=32, d_u=8)
    wm_ema = wm.make_ema_copy()

    # Exact zero l_coord when wm and wm_ema have identical weights
    buf = StratifiedEpisodeBuffer(max_episodes=16)
    env = make_stoch_env("LunarLanderContinuous-v3", enable_wind=True, max_episode_steps=40)
    try:
        for sd in range(4):
            buf.add_episode(rollout_random_episode(env, seed=sd))
    finally:
        env.close()

    from strategy_critic import PopArtTQCStrategyCritic

    batch = buf.sample_sequences(batch_size=4, seq_len=32)
    dummy_critic = PopArtTQCStrategyCritic(d_z=32, d_act=2, d_u=8, d_c=32, n_ens=2, n_quant=5, n_vref=2)
    loss, metrics = compute_world_motor_loss(
        wm, wm_ema, batch, update_popart=False, val_aux_target_critic=dummy_critic
    )
    assert torch.isfinite(loss)
    assert metrics["l_coord"] < 1e-10, f"Expected exact zero l_coord, got {metrics['l_coord']}"

    # Masked infer_intent must be completely invariant to arbitrary garbage in padded positions
    z_seg = torch.randn(3, 16, 32)
    a_seg = torch.randn(3, 16, 2)
    mask = torch.zeros(3, 16)
    mask[0, :2] = 1.0
    mask[1, :5] = 1.0
    mask[2, :16] = 1.0

    z_seg_noise = z_seg.clone()
    a_seg_noise = a_seg.clone()
    z_seg_noise[mask < 0.5] = 999.0
    a_seg_noise[mask < 0.5] = -999.0

    mu1, ls1 = wm.infer_intent(z_seg, a_seg, mask)
    mu2, ls2 = wm.infer_intent(z_seg_noise, a_seg_noise, mask)
    assert torch.allclose(mu1, mu2, atol=1e-5)
    assert torch.allclose(ls1, ls2, atol=1e-5)

    # Structurally u-gated Pi_theta invariant: zero intent must produce identically zero action mean for any z_t
    a_mu_zero, _ = wm.execute_dist(torch.randn(8, 32), torch.zeros(8, 8))
    assert float(a_mu_zero.abs().max().item()) < 1e-6

    # Backprop check: gradients flow and stay finite
    loss.backward()
    grads_present = sum(1 for p in wm.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert grads_present == sum(1 for p in wm.parameters())


def test_world_motor_offline_learning_and_crn_panel():
    torch.manual_seed(123)
    cfg = get_benchmark_config("LunarLanderContinuous-v3")
    env = make_stoch_env(cfg.env_name, enable_wind=True, wind_power=15.0, turbulence_power=1.5, max_episode_steps=100)
    buf = StratifiedEpisodeBuffer(max_episodes=64)
    try:
        for sd in range(18):
            buf.add_episode(rollout_random_episode(env, seed=sd, mode="mixed"))
    finally:
        env.close()

    wm = WorldMotorSubstrate(
        d_obs=cfg.d_obs,
        d_act=cfg.d_act,
        d_e=cfg.d_e,
        d_h=64,
        n_w=16,
        k_w=8,
        d_z=32,
        d_u=8,
    )
    wm_ema = wm.make_ema_copy()
    rews, _ = buf.collect_targets_for_popart()
    wm.rew_popart.init_from_targets(rews, sync_peers=[wm_ema.rew_popart])

    opt = torch.optim.Adam(wm.parameters(), lr=2e-3)
    for _ in range(140):
        batch = buf.sample_sequences(batch_size=16, seq_len=32)
        opt.zero_grad()
        # Step-0 cold-start warmup disables l_coord until wm_ema hard-sync
        loss, _ = compute_world_motor_loss(wm, wm_ema, batch, coord_anchor_w=0.0, anchor_w=0.0, val_aux_w=0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
        opt.step()
        soft_update_ema(wm, wm_ema, tau=0.99)
    wm_ema.load_state_dict(wm.state_dict())

    wm.eval()
    with torch.no_grad():
        eval_batch = buf.sample_sequences(batch_size=32, seq_len=32)
        _, last_metrics = compute_world_motor_loss(wm, wm_ema, eval_batch, update_popart=False)

    assert last_metrics["e_std_mean"] > 0.5, f"Collapsed encoder e_t: {last_metrics}"
    assert 0.1 < last_metrics["raw_kl_wm"] < 500.0, f"Unhealthy KL: {last_metrics}"
    assert last_metrics["l_epidm"] < last_metrics["epidm_baseline"], (
        f"EP-IDM did not beat mean baseline: {last_metrics['l_epidm']} vs {last_metrics['epidm_baseline']}"
    )
    assert last_metrics["intent_nll_gain"] > 0.05, (
        f"Motor executor bypassed u_t: intent_nll_gain={last_metrics['intent_nll_gain']}"
    )
    assert last_metrics["intent_action_sens"] > 0.05

    # Verify elite sync helper & Adaptive 2-stage CRN panel
    panel = AdaptiveCRNPanel(
        lambda: make_stoch_env(cfg.env_name, enable_wind=True, max_episode_steps=40),
        n_stage1=2,
        n_stage2=2,
        rng_seed=0,
    )
    cands = [StrategyGraph.random_init(1, 8, 32, 8, n_active=3) for _ in range(4)]
    results = panel.evaluate_portfolio(wm, cands, policy_ids=[0, 1, 2, 3], iteration=0, n_contenders=2)
    assert len(results) == 4
    n_stage2 = sum(1 for r in results if r.advanced_to_stage2)
    n_rand_non = sum(1 for r in results if r.is_random_non_contender)
    assert n_stage2 == 3  # 2 contenders + 1 random non-contender
    assert n_rand_non == 1

    # Verify sync_elite_graph_to_wm returns canonicalized graph
    ep = results[0].episodes[0]
    synced = sync_elite_graph_to_wm(
        wm,
        cands[0],
        ep.obs.unsqueeze(0),
        ep.act.unsqueeze(0),
        ep.is_first.unsqueeze(0),
        ep.is_valid_act.unsqueeze(0),
        n_steps=2,
    )
    assert torch.allclose(synced.K.norm(dim=-1), torch.ones(1, 8), atol=1e-5)
    assert torch.allclose(synced.b.max(dim=-1).values, torch.zeros(1), atol=1e-6)
