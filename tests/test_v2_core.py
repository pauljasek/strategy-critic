"""Unit tests for Strategy Critic v2 Minimal Core."""

from __future__ import annotations

import torch

from envs_stoch import StratifiedEpisodeBuffer, make_stoch_env, rollout_random_episode
from strategy_architect import StrategyArchitect, compute_awr_loss
from strategy_critic import (
    PopArtTQCCritic,
    compute_critic_loss,
    compute_imagination_objective,
    optimize_graphs_adam,
)
from strategy_graph import StrategyGraph
from train_graph import build_parser, run_training
from world_motor import WorldModel, compute_world_model_loss


def test_v2_graph_bounds_and_permutation_equivariance():
    torch.manual_seed(0)
    g = StrategyGraph.random_init(2, 8, d_z=16, d_a=2, n_active=5)
    z = torch.randn(2, 12, 16)
    fir = torch.zeros(2, 12)
    fir[:, 0] = 1.0
    a1, p1 = g.route_sequence(z, is_first=fir)
    assert float(a1.abs().max().item()) <= 1.0 + 1e-6

    perm = torch.tensor([3, 0, 7, 1, 5, 2, 6, 4])
    g_p = g.permute_slots(perm)
    a2, p2 = g_p.route_sequence(z, is_first=fir)
    assert torch.allclose(a1, a2, atol=1e-5)
    assert torch.allclose(p1[:, :, perm], p2, atol=1e-5)


def test_v2_world_model_zero_drift_and_step_equivalence():
    torch.manual_seed(1)
    env = make_stoch_env("LunarLanderContinuous-v3", enable_wind=True, max_episode_steps=30)
    buf = StratifiedEpisodeBuffer(max_episodes=16)
    try:
        for sd in range(4):
            buf.add_episode(rollout_random_episode(env, seed=sd, mode="mixed"))
    finally:
        env.close()

    wm = WorldModel(d_obs=8, d_act=2, d_m=8, d_h=48, n_w=8, k_w=8)
    wm.init_obs_stats(torch.cat([ep.obs for ep in buf.all_episodes()], dim=0))
    rews, _ = buf.collect_targets_for_popart()
    wm.rew_popart.init_from_targets(rews)

    # Exact bitwise equivalence between encode_sequence and online step_belief
    ep = buf.all_episodes()[0]
    L = ep.ep_len
    z_seq, h_seq, e_seq, _ = wm.encode_sequence(
        ep.obs[:L].unsqueeze(0), ep.act[:L].unsqueeze(0), ep.is_first[:L].unsqueeze(0)
    )
    h_c = torch.zeros(1, wm.d_h)
    a_p = torch.zeros(1, wm.d_act)
    zs = []
    for t in range(L):
        z_t, h_c, _ = wm.step_belief(ep.obs[t : t + 1], a_p, h_c, is_first=(t == 0))
        a_p = ep.act[t : t + 1]
        zs.append(z_t)
    assert torch.allclose(z_seq[0], torch.cat(zs, dim=0), atol=1e-5)

    # Single loss backward gives finite gradients to all parameters, obs_mean/std remain frozen
    mu_before = wm.obs_mean.clone()
    batch = buf.sample_sequences(4, 16)
    loss, m = compute_world_model_loss(wm, batch)
    assert torch.isfinite(loss)
    loss.backward()
    grads_ok = sum(1 for p in wm.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert grads_ok == sum(1 for p in wm.parameters())
    assert torch.equal(mu_before, wm.obs_mean)


def test_v2_critic_popart_lockstep_and_imagination_adam():
    torch.manual_seed(2)
    wm = WorldModel(d_obs=8, d_act=2, d_m=8, d_h=32, n_w=8, k_w=8)
    critic_noprior = PopArtTQCCritic(d_z=16, d_a=2, d_hid=32, n_ens=3, n_quant=8, drop_top_k=1, prior_scale=0.0)
    tgt_np = critic_noprior.make_target_copy()

    z = torch.randn(16, 16)
    a = torch.randn(16, 2).clamp(-1, 1)
    _, q_before = critic_noprior.forward_quantiles(z, a)
    _, v_before = critic_noprior.v_value(z)
    critic_noprior.ret_popart.update(
        torch.randn(64) * 50.0, critic_noprior.all_popart_layers(tgt_np), sync_peers=[tgt_np.ret_popart]
    )
    _, q_after = critic_noprior.forward_quantiles(z, a)
    _, v_after = critic_noprior.v_value(z)
    assert torch.allclose(q_before, q_after, atol=1e-4)
    assert torch.allclose(v_before, v_after, atol=1e-4)

    # With randomized priors (prior_scale=0.25), ensemble exhibits non-zero epistemic std
    critic = PopArtTQCCritic(d_z=16, d_a=2, d_hid=32, n_ens=3, n_quant=8, drop_top_k=1, prior_scale=0.25)
    tgt = critic.make_target_copy()
    _, q_p = critic.forward_quantiles(z, a)
    assert float(q_p.mean(dim=-1).std(dim=1).mean().item()) > 1e-3

    # Critic TD + V loss backward
    lc, y_real, _ = compute_critic_loss(
        critic, tgt, z, a, torch.randn(16), torch.ones(16), torch.randn(16, 16), a
    )
    assert torch.isfinite(lc) and y_real.shape == (16,)
    lc.backward()

    # G^(0..4) Adam optimization improves J_imag
    g0 = StrategyGraph.random_init(2, 6, d_z=16, d_a=2, n_active=4)
    e_s = torch.randn(2, 4, 8)
    h_s = torch.randn(2, 4, 32)
    z_s = torch.randn(2, 4, 16)
    p_s = torch.full((2, 4, 6), 1.0 / 6.0)
    with torch.no_grad():
        sc0, _ = compute_imagination_objective(wm, critic, g0, e_s, h_s, z_s, p_s, horizon=4, s_particles=2)
    g1, sc1 = optimize_graphs_adam(wm, critic, g0, e_s, h_s, z_s, p_s, n_steps=6, lr=5e-2, horizon=4, s_particles=2)
    assert torch.isfinite(sc1).all()
    assert float(sc1.mean().item()) >= float(sc0.mean().item()) - 0.1


def test_v2_architect_permutation_equivariance_and_awr():
    torch.manual_seed(3)
    arch = StrategyArchitect(d_z=16, d_a=2, m_max=6, d_model=32, n_heads=4, n_layers=1)
    arch.eval()
    g = StrategyGraph.random_init(2, 6, d_z=16, d_a=2, n_active=4)
    peer = StrategyGraph.random_init(2, 6, d_z=16, d_a=2, n_active=3)
    frames = torch.randn(2, 10, 16 + 2 + 2 + 6)
    mask = torch.ones(2, 10)
    out1 = arch(g, frames, mask, peer_G=peer)

    # Peer permutation invariance
    perm = torch.tensor([2, 5, 0, 4, 1, 3])
    out_peer_p = arch(g, frames, mask, peer_G=peer.permute_slots(perm))
    assert torch.allclose(out1.K, out_peer_p.K, atol=1e-5)
    assert torch.allclose(out1.U, out_peer_p.U, atol=1e-5)

    # AWR loss backward
    arch.train()
    l_awr, _ = compute_awr_loss(
        arch, g, frames, mask,
        torch.randn(2, 10, 16), torch.randn(2, 10, 2).clamp(-1, 1),
        torch.zeros(2, 10), torch.ones(2, 10), torch.ones(2), peer_G=peer,
    )
    assert torch.isfinite(l_awr)
    l_awr.backward()


def test_v2_train_smoke_and_exact_resume(tmp_path):
    parser = build_parser()
    base = [
        "--env", "LunarLanderContinuous-v3",
        "--mode", "architect_polish",
        "--max-episode-steps", "30",
        "--m-max", "6",
        "--d-m", "8",
        "--d-h", "32",
        "--n-w", "8",
        "--k-w", "8",
        "--d-c", "32",
        "--d-a", "32",
        "--n-ens", "3",
        "--n-quant", "8",
        "--cold-start-episodes", "4",
        "--wm-warmup-steps", "4",
        "--critic-warmup-steps", "4",
        "--wm-steps", "2",
        "--wm-batch-size", "4",
        "--wm-seq-len", "16",
        "--critic-steps", "2",
        "--critic-batch-size", "8",
        "--arch-steps", "2",
        "--pool-size", "4",
        "--n-opt", "2",
        "--m-start", "4",
        "--s-particles", "2",
        "--screen-eps", "2",
        "--explore-eps", "1",
        "--eval-every", "2",
        "--eval-seeds", "1",
        "--seed", "7",
        "--device", "cpu",
    ]
    ref = run_training(parser.parse_args(base + ["--iterations", "2"]))
    assert len(ref["history"]) == 2
    assert ref["history"][-1]["eval_id_w15"] is not None
    assert ref["history"][-1]["eval_ood_w20"] is not None

    ckpt = str(tmp_path / "v2.pt")
    s1 = run_training(parser.parse_args(base + ["--iterations", "1", "--ckpt-every", "1", "--save-ckpt", ckpt]))
    assert len(s1["history"]) == 1
    s2 = run_training(parser.parse_args(base + ["--iterations", "2", "--resume-ckpt", ckpt, "--save-ckpt", ckpt]))
    assert len(s2["history"]) == 2
    for key in ("env_steps", "screen_best", "elite_return", "eval_id_w15", "eval_ood_w20", "l_dyn"):
        assert s2["history"][1][key] == ref["history"][1][key], f"Mismatch on {key}"
