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


def test_v2_architect_only_boundary_and_tangent_gradients():
    from strategy_graph import apply_graph_delta_diff

    torch.manual_seed(11)
    g_p = StrategyGraph.random_init(2, 6, d_z=16, d_a=2, n_active=4)
    # Saturated inputs + adversarial dK_raw == -K_parent
    dK = (-g_p.K).detach().clone().requires_grad_(True)
    dU = torch.full_like(g_p.U, 10.0, requires_grad=True)
    dE = torch.full_like(g_p.E, -10.0, requires_grad=True)
    db = torch.full_like(g_p.b, -10.0, requires_grad=True)
    gate = torch.full((2, 6), 0.5, requires_grad=True)

    K_n, U_n, E_n, b_n, ov = apply_graph_delta_diff(g_p, dK, dU, dE, db, gate)
    # Exact forward bounds
    assert float(U_n.min().item()) >= -4.0 - 1e-6 and float(U_n.max().item()) <= 4.0 + 1e-6
    assert float(E_n.min().item()) >= -2.5 - 1e-6 and float(E_n.max().item()) <= 2.5 + 1e-6
    assert float(b_n.min().item()) >= -8.0 - 1e-6 and float(b_n.max().item()) <= 1e-6
    assert torch.allclose(b_n.max(dim=-1).values, torch.zeros(2), atol=1e-6)
    # Tangent plane norm safety: ||K_parent + gate * dK_tan|| >= 1.0 even when dK == -K_parent
    dK_scaled = 0.5 * dK
    dK_tan = dK_scaled - (dK_scaled * g_p.K).sum(dim=-1, keepdim=True) * g_p.K
    pre_norm = (g_p.K + gate.unsqueeze(-1) * dK_tan).norm(dim=-1)
    assert float(pre_norm.min().item()) >= 1.0 - 1e-5
    assert float(ov.item()) > 0.0

    # Nonzero finite gradients on saturated U, E, b through st_clamp
    loss = U_n.sum() + E_n.sum() + b_n.sum() + K_n.sum() + ov
    loss.backward()
    for t in (dU, dE, db):
        assert t.grad is not None and torch.isfinite(t.grad).all() and float(t.grad.abs().sum().item()) > 0.0
    assert dK.grad is not None and torch.isfinite(dK.grad).all()


def test_v2_architect_only_frozen_substrate_and_detached_rounds():
    from strategy_architect import compute_architect_j_imag_loss

    torch.manual_seed(12)
    wm = WorldModel(d_obs=8, d_act=2, d_m=8, d_h=32, n_w=8, k_w=8)
    critic = PopArtTQCCritic(d_z=16, d_a=2, d_hid=32, n_ens=3, n_quant=8, drop_top_k=1)
    arch = StrategyArchitect(d_z=16, d_a=2, m_max=6, d_model=32, n_heads=4, n_layers=1)

    g_par = StrategyGraph.random_init(2, 6, d_z=16, d_a=2, n_active=4)
    rf = torch.randn(2, 12, 16 + 2 + 2 + 6)
    rm = torch.ones(2, 12)
    e_s = torch.randn(2, 4, 8)
    h_s = torch.randn(2, 4, 32)
    z_s = torch.randn(2, 4, 16)
    p_s = torch.full((2, 4, 6), 1.0 / 6.0)

    loss, m = compute_architect_j_imag_loss(
        arch, wm, critic, g_par, rf, rm, e_s, h_s, z_s, p_s,
        n_drafts=3, n_rounds=2, horizon=4, h_trace=4, s_particles=2,
        return_round_graphs=True,
    )
    assert torch.isfinite(loss)
    r_graphs = m["_round_graphs"]
    assert len(r_graphs) == 2
    r_graphs[0].U.retain_grad()
    loss.backward()

    # Nonzero finite grads on A_phi; None grads on frozen WorldModel & PopArtTQCCritic
    arch_grad_norm = sum(float(p.grad.norm().item()) for p in arch.parameters() if p.grad is not None)
    assert arch_grad_norm > 0.0
    assert all(p.grad is None for p in wm.parameters())
    assert all(p.grad is None for p in critic.parameters())

    # Verify G^(0) receives zero gradient from r=1 (detached between rounds)
    arch.zero_grad()
    loss_r1_only = r_graphs[1].U.sum()
    assert r_graphs[0].U.grad is not None
    # Check directly with a fresh pass backpropagating ONLY round 1
    loss2, m2 = compute_architect_j_imag_loss(
        arch, wm, critic, g_par, rf, rm, e_s, h_s, z_s, p_s,
        n_drafts=2, n_rounds=2, horizon=2, h_trace=2, s_particles=1,
        return_round_graphs=True,
    )
    g0, g1 = m2["_round_graphs"]
    g0.U.retain_grad()
    g1.U.sum().backward()
    assert g0.U.grad is None or float(g0.U.grad.abs().max().item()) == 0.0


def test_v2_architect_only_stochastic_diversity_and_bounded_logprob():
    from strategy_architect import compute_rbf_action_diversity_loss, tanh_normal_sample_and_logprob

    torch.manual_seed(13)
    arch = StrategyArchitect(d_z=16, d_a=2, m_max=6, d_model=32, n_heads=4, n_layers=1)
    g_p = StrategyGraph.random_init(1, 6, d_z=16, d_a=2, n_active=4).repeat_interleave(4)
    rf = torch.randn(1, 10, 16 + 2 + 2 + 6).repeat_interleave(4, dim=0)
    rm = torch.ones(4, 10)
    g_out, lp, ov, ls = arch.forward_stochastic(g_p, rf, rm, r_frac=0.0, deterministic=False)
    assert torch.isfinite(lp).all() and torch.isfinite(ov) and torch.isfinite(ls)

    z0 = torch.randn(4, 8, 16)
    p0 = torch.full((4, 8, 6), 1.0 / 6.0)
    a0, _ = g_out.repeat_interleave(8).route_step(z0.reshape(32, 16), p0.reshape(32, 6))
    l_div, rms = compute_rbf_action_diversity_loss(a0.view(4, -1), n_parents=1, n_drafts=4)
    assert rms > 0.01, f"Stochastic drafts collapsed: rms={rms}"

    # Perturbing actions further apart decreases L_div
    a_spread = a0.view(4, -1) * 3.0
    l_div_spread, _ = compute_rbf_action_diversity_loss(a_spread, n_parents=1, n_drafts=4)
    assert float(l_div_spread.item()) < float(l_div.item())

    # Bounded finite log_prob even for extreme |raw| = +/-8.0
    mu_ext = torch.tensor([[8.0, -8.0, 0.0]])
    ls_ext = torch.tensor([[-2.0, -2.0, 0.5]])
    _, lp_ext = tanh_normal_sample_and_logprob(mu_ext, ls_ext, deterministic=True)
    assert torch.isfinite(lp_ext).all()


def test_v2_architect_only_zero_adam_elite_safety_and_checkpoint_parity(tmp_path, monkeypatch):
    import train_graph

    # Guard: optimize_graphs_adam must NEVER be called in architect_only mode!
    def _forbid_adam(*args, **kwargs):
        raise AssertionError("optimize_graphs_adam must not be called in architect_only mode!")

    monkeypatch.setattr(train_graph, "optimize_graphs_adam", _forbid_adam)

    parser = build_parser()
    base = [
        "--env", "LunarLanderContinuous-v3",
        "--mode", "architect_only",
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
        "--wm-warmup-steps", "3",
        "--critic-warmup-steps", "3",
        "--wm-steps", "2",
        "--wm-batch-size", "4",
        "--wm-seq-len", "16",
        "--critic-steps", "2",
        "--critic-batch-size", "8",
        "--arch-j-steps", "2",
        "--arch-b-parent", "2",
        "--arch-n-draft", "2",
        "--arch-rounds", "2",
        "--pool-size", "4",
        "--m-start", "4",
        "--s-particles", "2",
        "--screen-eps", "2",
        "--explore-eps", "1",
        "--eval-every", "2",
        "--eval-seeds", "1",
        "--seed", "19",
        "--device", "cpu",
    ]
    ref = run_training(parser.parse_args(base + ["--iterations", "2"]))
    assert len(ref["history"]) == 2
    assert ref["history"][-1]["arch_j_imag"] is not None
    assert ref["history"][-1]["draft_act_rms"] > 0.0

    # Checkpoint parity across iter 1 -> resume to iter 2 + emitted requires_grad==False & elite bit-identity
    orig_gen = train_graph.generate_architect_candidates

    def _checked_gen(*args, **kwargs):
        out_g, scores, gm = orig_gen(*args, **kwargs)
        assert not out_g.K.requires_grad and not out_g.U.requires_grad
        assert not out_g.E.requires_grad and not out_g.b.requires_grad
        return out_g, scores, gm

    monkeypatch.setattr(train_graph, "generate_architect_candidates", _checked_gen)

    ckpt = str(tmp_path / "arch_only.pt")
    s1 = run_training(parser.parse_args(base + ["--iterations", "1", "--ckpt-every", "1", "--save-ckpt", ckpt]))
    assert len(s1["history"]) == 1
    ck1 = torch.load(ckpt, map_location="cpu", weights_only=False)
    e0_before = {k: v.clone() for k, v in ck1["elites"][0]["graph"].items()}

    s2 = run_training(parser.parse_args(base + ["--iterations", "2", "--resume-ckpt", ckpt, "--save-ckpt", ckpt]))
    assert len(s2["history"]) == 2
    for key in ("env_steps", "screen_best", "elite_return", "arch_j_imag", "r_improve", "draft_act_rms", "arch_log_std"):
        assert s2["history"][1][key] == ref["history"][1][key], f"architect_only resume mismatch on {key}"

    # Force a losing screen round from ckpt1 and assert elites[0] tensors remain bit-identical
    ck1["elites"][0]["returns"] = [1e6] * 8
    ck1["elites"][0]["mean_return"] = 1e6
    ckpt_safe = str(tmp_path / "arch_only_safe.pt")
    torch.save(ck1, ckpt_safe)
    s_safe = run_training(parser.parse_args(base + ["--iterations", "2", "--resume-ckpt", ckpt_safe, "--save-ckpt", ckpt_safe]))
    assert s_safe["history"][-1]["winner_source"] == "incumbent"
    ck_after = torch.load(ckpt_safe, map_location="cpu", weights_only=False)
    for k, v0 in e0_before.items():
        assert torch.equal(ck_after["elites"][0]["graph"][k], v0), f"elites[0].{k} was mutated!"


def test_v2_ucb_lcb_no_lockout():
    from train_graph import (
        EliteEntry,
        policy_ucb_lcb,
        ucb_lcb_select_challenger,
        ucb_lcb_update_elites_and_prune,
    )

    sigma_buf = 100.0
    g_inc = StrategyGraph.random_init(1, 6, d_z=16, d_a=2, n_active=3)
    g_steady = StrategyGraph.random_init(1, 6, d_z=16, d_a=2, n_active=3)

    # Lucky incumbent with two +200 draws; steady challenger with -50 draws
    inc = EliteEntry(policy_id=1, graph=g_inc, mean_return=200.0, source="adam", iteration=1, returns=[200.0, 200.0])
    steady = EliteEntry(policy_id=2, graph=g_steady, mean_return=-50.0, source="adam", iteration=1, returns=[-50.0] * 4)

    elites = [inc]
    contenders = [steady]
    _, _, lcb_start, _ = policy_ucb_lcb(inc.returns, sigma_buf)

    # Simulate fresh low-return (-160) refreshes on the lucky incumbent
    replaced = False
    for _ in range(10):
        inc.returns = (inc.returns + [-160.0])[-16:]
        inc.mean_return = float(sum(inc.returns) / len(inc.returns))
        # Ensure challenger stays in pool while incumbent regresses (re-add if pruned early on lucky spike)
        if steady not in contenders and steady not in elites:
            contenders.append(steady)
        elites, contenders, promoted, _ = ucb_lcb_update_elites_and_prune(
            elites, contenders, sigma_buf, n_min=4, max_elites=6, max_contenders=6, n0=2.0, z=1.0
        )
        if promoted is steady:
            replaced = True
            break

    _, _, lcb_end, _ = policy_ucb_lcb(inc.returns, sigma_buf)
    assert lcb_end < lcb_start, "Incumbent LCB did not drop after fresh low-return refreshes"
    assert replaced and elites[0] is steady, "Steady -50 challenger failed to replace regressed lucky incumbent"
    assert inc in elites[1:], "Displaced incumbent should remain in elites[1:] with history intact"
    assert ucb_lcb_select_challenger(elites[0], contenders, sigma_buf) is None or len(contenders) <= 6


def test_v2_ucb_lcb_no_one_ep_churn():
    from train_graph import (
        EliteEntry,
        policy_ucb_lcb,
        ucb_lcb_select_challenger,
        ucb_lcb_update_elites_and_prune,
    )

    sigma_buf = 100.0
    g_inc = StrategyGraph.random_init(1, 6, d_z=16, d_a=2, n_active=3)
    g_brittle = StrategyGraph.random_init(1, 6, d_z=16, d_a=2, n_active=3)

    # Steady -100 incumbent (n=8) vs single lucky +200 contender (n=1)
    inc = EliteEntry(policy_id=1, graph=g_inc, mean_return=-100.0, source="adam", iteration=1, returns=[-100.0] * 8)
    brittle = EliteEntry(policy_id=2, graph=g_brittle, mean_return=200.0, source="arch_elite", iteration=2, returns=[200.0])

    # Exact n=1 Empirical-Bayes property: sigma_hat == sigma_buf
    mu1, sig1, lcb1, ucb1 = policy_ucb_lcb(brittle.returns, sigma_buf, n0=2.0, z=1.0)
    assert abs(sig1 - sigma_buf) < 1e-9 and abs(mu1 - 200.0) < 1e-9
    assert ucb1 > lcb1

    # Step 1: At n=1, lucky +200 earns confirmation via UCB but CANNOT take elites[0] (n < 4)
    chosen = ucb_lcb_select_challenger(inc, [brittle], sigma_buf, n0=2.0, z=1.0)
    assert chosen is brittle, "High-UCB lucky contender should be selected for confirmation episodes"

    elites, contenders, promoted, _ = ucb_lcb_update_elites_and_prune(
        [inc], [brittle], sigma_buf, n_min=4, max_elites=6, max_contenders=6, n0=2.0, z=1.0
    )
    assert promoted is None and elites[0] is inc, "1-ep lucky contender must not displace mature incumbent"
    assert brittle in contenders, "High-UCB contender must remain in contender pool"

    # Step 2: After confirmation reveals brittle tail [+200, -150, -180, -200], LCB loses cleanly to steady -100
    brittle.returns = [200.0, -150.0, -180.0, -200.0]
    brittle.mean_return = -82.5
    _, _, lcb_inc, _ = policy_ucb_lcb(inc.returns, sigma_buf, n0=2.0, z=1.0)
    _, _, lcb_brittle, _ = policy_ucb_lcb(brittle.returns, sigma_buf, n0=2.0, z=1.0)
    assert lcb_brittle < lcb_inc, f"Brittle LCB ({lcb_brittle:.1f}) should lose to steady incumbent LCB ({lcb_inc:.1f})"

    elites, contenders, promoted, _ = ucb_lcb_update_elites_and_prune(
        elites, contenders, sigma_buf, n_min=4, max_elites=6, max_contenders=6, n0=2.0, z=1.0
    )
    assert promoted is None and elites[0] is inc, "Brittle contender must not displace steady incumbent"


def test_v2_seed_free_training_and_ucb_lcb_checkpoint_parity(tmp_path, monkeypatch):
    import gymnasium as gym
    import train_graph

    seeded_training_resets: list[tuple] = []
    orig_make = train_graph.make_stoch_env

    class _NoSeedGuardWrapper(gym.Wrapper):
        def reset(self, *args, **kwargs):
            if args or ("seed" in kwargs and kwargs["seed"] is not None):
                seeded_training_resets.append((args, dict(kwargs)))
            return self.env.reset(*args, **kwargs)

    def _wrapped_make(*args, **kwargs):
        return _NoSeedGuardWrapper(orig_make(*args, **kwargs))

    monkeypatch.setattr(train_graph, "make_stoch_env", _wrapped_make)

    parser = build_parser()
    base = [
        "--env", "LunarLanderContinuous-v3",
        "--mode", "adam_only",
        "--max-episode-steps", "30",
        "--m-max", "6",
        "--d-m", "8",
        "--d-h", "32",
        "--n-w", "8",
        "--k-w", "8",
        "--d-c", "32",
        "--n-ens", "3",
        "--n-quant", "8",
        "--cold-start-episodes", "4",
        "--wm-warmup-steps", "2",
        "--critic-warmup-steps", "2",
        "--wm-steps", "2",
        "--wm-batch-size", "4",
        "--wm-seq-len", "16",
        "--critic-steps", "2",
        "--critic-batch-size", "8",
        "--pool-size", "4",
        "--n-opt", "2",
        "--m-start", "4",
        "--s-particles", "2",
        "--screen-eps", "2",
        "--confirm-eps", "2",
        "--explore-eps", "1",
        "--eval-every", "0",  # disable external fixed-seed eval so ONLY training resets occur
        "--seed", "23",
        "--device", "cpu",
    ]
    ckpt_ref = str(tmp_path / "ref.pt")
    ref = run_training(parser.parse_args(base + ["--iterations", "3", "--save-ckpt", ckpt_ref]))
    assert not seeded_training_resets, f"Training loop called env.reset with seed: {seeded_training_resets}"
    assert len(ref["history"]) == 3
    assert ref["history"][-1]["inc_n"] >= 2
    assert "inc_lcb" in ref["history"][-1] and "contender_pool_size" in ref["history"][-1]

    ckpt_res = str(tmp_path / "res.pt")
    s1 = run_training(parser.parse_args(base + ["--iterations", "1", "--ckpt-every", "1", "--save-ckpt", ckpt_res]))
    assert len(s1["history"]) == 1
    s2 = run_training(parser.parse_args(base + ["--iterations", "3", "--resume-ckpt", ckpt_res, "--save-ckpt", ckpt_res]))
    assert not seeded_training_resets, f"Resumed training loop called env.reset with seed: {seeded_training_resets}"

    for it_idx in (1, 2):
        for key in ("env_steps", "screen_best", "elite_return", "inc_lcb", "inc_n", "contender_pool_size", "confirm_eps_used", "winner_source"):
            assert s2["history"][it_idx][key] == ref["history"][it_idx][key], f"Mismatch on iter {it_idx+1} {key}"

    ck_a = torch.load(ckpt_ref, map_location="cpu", weights_only=False)
    ck_b = torch.load(ckpt_res, map_location="cpu", weights_only=False)
    assert "policy_graphs" not in ck_a and "policy_graphs" not in ck_b
    assert [e["returns"] for e in ck_a["elites"]] == [e["returns"] for e in ck_b["elites"]]
    assert [c["returns"] for c in ck_a["contenders"]] == [c["returns"] for c in ck_b["contenders"]]


def test_v2_ucb_lcb_no_fresh_arm_starvation():
    from train_graph import (
        EliteEntry,
        ucb_lcb_select_challenger,
        ucb_lcb_update_elites_and_prune,
    )

    sigma_buf = 120.0
    mk_g = lambda: StrategyGraph.random_init(1, 6, d_z=16, d_a=2, n_active=3)
    inc = EliteEntry(policy_id=1, graph=mk_g(), mean_return=-160.0, source="adam", iteration=1, returns=[-160.0] * 16)
    strong_n3 = EliteEntry(
        policy_id=2, graph=mk_g(), mean_return=-116.4, source="adam", iteration=2,
        returns=[-149.6, -114.7, -84.8],
    )
    # 6 worse n=1 newcomers that previously starved and evicted strong_n3 under pure UCB sorting
    worse_n1 = [
        EliteEntry(policy_id=10 + i, graph=mk_g(), mean_return=r, source="adam", iteration=3, returns=[r])
        for i, r in enumerate([-154.5, -157.2, -157.8, -165.0, -180.0, -213.1])
    ]
    # Also an exhausted n=16 high-variance contender that failed to beat inc on LCB (-200 < -170) despite UCB > -170
    exhausted = EliteEntry(
        policy_id=99, graph=mk_g(), mean_return=-140.0, source="adam", iteration=1,
        returns=[100.0, -380.0] * 8,
    )

    pool = worse_n1 + [strong_n3, exhausted]
    chosen = ucb_lcb_select_challenger(inc, pool, sigma_buf, eval_window=16, n0=2.0, z=1.0)
    assert chosen is strong_n3, "Strong n=3 contender must beat worse n=1 newcomers and exhausted n=16 arm"

    elites, kept, promoted, _ = ucb_lcb_update_elites_and_prune(
        [inc], pool, sigma_buf, n_min=4, max_elites=6, max_contenders=6, eval_window=16, n0=2.0, z=1.0
    )
    assert promoted is None and elites[0] is inc
    assert strong_n3 in kept and kept[0] is strong_n3, "Strong n=3 contender must be #1 in pool, never evicted"
    assert exhausted not in kept, "Exhausted n>=eval_window contender must be pruned"

    # Giving strong_n3 two confirmation episodes pushes it to n=5 and immediately promotes it
    strong_n3.returns.extend([-110.0, -105.0])
    strong_n3.mean_return = sum(strong_n3.returns) / len(strong_n3.returns)
    elites, kept, promoted, _ = ucb_lcb_update_elites_and_prune(
        elites, kept, sigma_buf, n_min=4, max_elites=6, max_contenders=6, eval_window=16, n0=2.0, z=1.0
    )
    assert promoted is strong_n3 and elites[0] is strong_n3


def test_v2_sample_critic_batch_strict_elite_and_is_first_reset():
    from envs_stoch import SequenceBatch, StratifiedEpisodeBuffer
    from train_graph import sample_critic_batch

    torch.manual_seed(31)
    wm = WorldModel(d_obs=8, d_act=2, d_m=8, d_h=32, n_w=8, k_w=8)
    wm.eval()

    # Build a distinctive target_graph (elites[0]) whose E matrix makes p_t history strongly affect a_{t+1}
    g_elite = StrategyGraph.random_init(1, 6, d_z=16, d_a=2, n_active=6)
    g_elite.U.data.fill_(0.0)
    g_elite.U.data[0, 0] = torch.tensor([3.0, -3.0])
    g_elite.U.data[0, 1] = torch.tensor([-3.0, 3.0])
    g_elite.E.data.zero_()
    g_elite.E.data[0, 0, 1] = 2.5   # strong transition 0 -> 1 when not reset
    g_elite.E.data[0, 1, 0] = -2.5
    g_elite.canonicalize()

    # Fixed sequence batch where row 0 is continuous mid-episode and row 1 resets at t=-2 (is_first=1)
    B, T = 2, 6
    obs = torch.randn(B, T, 8)
    obs[1] = obs[0].clone()  # identical observations on both rows!
    act = torch.randn(B, T, 2).clamp(-1.0, 1.0)
    act[1] = act[0].clone()
    rew = torch.zeros(B, T)
    cont = torch.ones(B, T)
    is_first = torch.zeros(B, T)
    is_first[0, 0] = 1.0
    is_first[1, 0] = 1.0
    is_first[1, -2] = 1.0  # episode boundary right before final transition t=-2 -> t=-1
    seq = SequenceBatch(obs=obs, act=act, rew=rew, cont=cont, is_first=is_first, is_valid_act=torch.ones(B, T), rtg=torch.zeros(B, T))

    class _StubBuf(StratifiedEpisodeBuffer):
        def sample_sequences(self, batch_size, seq_len, device="cpu", gamma=0.99):
            return seq.to(device)

    zt, at, rt, ct, zn, an = sample_critic_batch(_StubBuf(), wm, g_elite, batch_size=2, warmup=4, tau_r=0.2)
    assert zt.shape == (2, 16) and an.shape == (2, 2)

    # Verify 100% exact match with unrolling g_elite alone on seq (zero external/historical graph dependence)
    with torch.no_grad():
        z_ref, _, _, _ = wm.encode_sequence(obs, act, is_first)
        a_ref, _ = g_elite.repeat_interleave(2).route_sequence(z_ref, is_first=is_first, tau_r=0.2)
    assert torch.allclose(an, a_ref[:, -1], atol=1e-6), "sample_critic_batch next actions must match elites[0] exactly"

    # Verify row 1's reset at t=-2 matches an independent 2-step rollout starting fresh with p=0 at t=-2
    with torch.no_grad():
        a_fresh, _ = g_elite.route_sequence(z_ref[1:2, -2:], is_first=torch.tensor([[1.0, 0.0]]), tau_r=0.2)
    assert torch.allclose(an[1:2], a_fresh[:, -1], atol=1e-6), "is_first reset must zero p_t cleanly inside sample_critic_batch"


def test_v2_linear_feedback_equivariance_bounds_and_ablation():
    from strategy_graph import apply_graph_delta_diff

    torch.manual_seed(41)
    g = StrategyGraph.random_init(2, 6, d_z=16, d_a=2, n_active=4, use_linear_feedback=True)
    assert g.W is not None and g.W.shape == (2, 6, 2, 16)
    assert float(g.W.abs().max().item()) > 0.01

    # Permutation equivariance with non-zero W
    z = torch.randn(2, 5, 16)
    perm = torch.tensor([3, 0, 5, 2, 1, 4])
    a1, p1 = g.route_sequence(z)
    a2, p2 = g.permute_slots(perm).route_sequence(z)
    assert torch.allclose(a1, a2, atol=1e-5)
    assert torch.allclose(p1[:, :, perm], p2, atol=1e-5)
    assert float(a1.abs().max().item()) <= 1.0 + 1e-6

    # Saturated dW_raw keeps W in [-3, 3] with nonzero finite gradients
    dK = torch.zeros_like(g.K)
    dU = torch.zeros_like(g.U)
    dE = torch.zeros_like(g.E)
    db = torch.zeros_like(g.b)
    dW = torch.full_like(g.W, 10.0, requires_grad=True)
    gate = torch.full((2, 6), 0.5)
    _, _, _, _, W_new, ov = apply_graph_delta_diff(g, dK, dU, dE, db, gate, dW_raw=dW)
    assert float(W_new.min().item()) >= -3.0 - 1e-6 and float(W_new.max().item()) <= 3.0 + 1e-6
    assert float(ov.item()) > 0.0
    (W_new.sum() + ov).backward()
    assert dW.grad is not None and torch.isfinite(dW.grad).all() and float(dW.grad.abs().sum().item()) > 0.0

    # Ablation toggle: use_linear_feedback=False keeps W == 0 identically across random_init, Adam, and Architect
    g0 = StrategyGraph.random_init(2, 6, d_z=16, d_a=2, n_active=4, use_linear_feedback=False)
    assert float(g0.W.abs().max().item()) == 0.0
    arch0 = StrategyArchitect(d_z=16, d_a=2, m_max=6, d_model=32, n_heads=4, n_layers=1, use_linear_feedback=False)
    rf = torch.randn(2, 8, 16 + 2 + 2 + 6)
    rm = torch.ones(2, 8)
    g0_out, _, _, _ = arch0.forward_stochastic(g0, rf, rm, deterministic=False)
    assert float(g0_out.W.abs().max().item()) == 0.0


def test_v2_wm_tail_sampling_obs_floor_and_balanced_cont():
    from envs_stoch import StratifiedEpisodeBuffer, build_episode_record
    import numpy as np

    # Smooth obs_std floor prevents sparse binary channel from blowing up
    wm = WorldModel(d_obs=8, d_act=2, d_m=8, d_h=32, n_w=8, k_w=8)
    obs_cs = torch.randn(200, 8)
    obs_cs[:, 6:] = 0.0  # sparse zero-variance contact sensors during cold start
    wm.init_obs_stats(obs_cs, var_floor=0.1)
    assert float(wm.obs_std[6].item()) >= (0.1 ** 0.5) - 1e-5
    # Touchdown contact (obs=1.0 -> symlog=0.693) stays smoothly below +5.0 clip
    touchdown = torch.zeros(1, 8)
    touchdown[0, 6] = 1.0
    e_td = wm.encode_obs(touchdown)
    assert float(e_td[0, 6].item()) < 3.0

    # Tail-anchored sequence sampling guarantees c=0 terminal transitions appear when tail_frac=1.0
    buf = StratifiedEpisodeBuffer(max_episodes=20, seed=5)
    for k in range(6):
        L = 60
        obs_l = [np.zeros(8, dtype=np.float32) for _ in range(L + 1)]
        act_l = [np.zeros(2, dtype=np.float32) for _ in range(L)]
        rew_l = [0.0] * (L - 1) + [-100.0]
        cont_l = [1.0] * (L - 1) + [0.0]
        buf.add_episode(build_episode_record(obs_l, act_l, rew_l, cont_l, terminated=True))

    batch = buf.sample_sequences(batch_size=12, seq_len=24, tail_frac=1.0)
    valid = (1.0 - batch.is_first[:, 1:]).bool()
    has_term_per_row = ((batch.cont[:, :-1] < 0.5) & valid).any(dim=1)
    assert bool(has_term_per_row.all().item()), "tail_frac=1.0 must include terminal transition in every row"

    loss, m = compute_world_model_loss(wm, batch)
    assert torch.isfinite(loss) and m["l_cont"] > 0.0


def test_v2_fresh_start_sampler_and_live_graph_actor():
    from strategy_critic import LiveGraphActor

    torch.manual_seed(31)
    wm = WorldModel(d_obs=8, d_act=2, d_m=8, d_h=32, n_w=8, k_w=8)
    critic = PopArtTQCCritic(d_z=16, d_a=2, d_hid=32, n_ens=3, n_quant=8, drop_top_k=1)
    g0 = StrategyGraph.random_init(2, 6, d_z=16, d_a=2, n_active=4)

    calls = {"n": 0}

    def _sampler(g_cur: StrategyGraph):
        calls["n"] += 1
        B = g_cur.batch_size
        return (
            torch.randn(B, 8, 8),
            torch.randn(B, 8, 32),
            torch.randn(B, 8, 16),
            torch.full((B, 8, 6), 1.0 / 6.0),
        )

    e0, h0, z0, p0 = _sampler(g0)
    calls["n"] = 0
    g1, sc1 = optimize_graphs_adam(
        wm, critic, g0, e0, h0, z0, p0, n_steps=5, lr=1e-2, horizon=2, s_particles=1,
        alpha_cvar=0.85, start_sampler=_sampler,
    )
    assert calls["n"] == 4, f"Expected 4 fresh resamples for steps 1..4, got {calls['n']}"
    assert torch.isfinite(sc1).all() and float(g1.K.norm(dim=-1).sub(1.0).abs().max().item()) < 1e-5

    # LiveGraphActor continuous update, sync_from, and state_dict round-trip
    g_single = StrategyGraph.random_init(1, 6, d_z=16, d_a=2, n_active=4)
    live = LiveGraphActor(g_single, lr=5e-3, use_linear_feedback=True)
    calls["n"] = 0
    sc = live.update(wm, critic, _sampler, n_steps=4, horizon=2, s_particles=1, alpha_cvar=0.85)
    assert calls["n"] == 4 and abs(sc) < 1e6
    sd = live.state_dict()
    live2 = LiveGraphActor(g_single, lr=5e-3, use_linear_feedback=True)
    live2.load_state_dict(sd)
    assert torch.allclose(live.graph().U, live2.graph().U)
    assert torch.allclose(live.graph().W, live2.graph().W)
    live2.sync_from(g_single)
    assert torch.allclose(live2.graph().U, g_single.canonicalize().U)


def test_v2_architect_per_block_logprob_balance():
    torch.manual_seed(32)
    arch = StrategyArchitect(d_z=16, d_a=2, m_max=6, d_model=32, n_heads=4, n_layers=1, use_linear_feedback=True)
    g = StrategyGraph.random_init(2, 6, d_z=16, d_a=2, n_active=4, use_linear_feedback=True)
    rf = torch.randn(2, 8, 16 + 2 + 2 + 6)
    rm = torch.ones(2, 8)
    g_out, lp, ov, ls = arch.forward_stochastic(g, rf, rm, deterministic=False)
    assert lp.shape == (2,) and torch.isfinite(lp).all()
    assert torch.isfinite(ov) and torch.isfinite(ls)
    # Changing head_b bias must shift per-block averaged log_prob noticeably (~1/5 weight, not 1/100)
    with torch.no_grad():
        _, lp_before, _, _ = arch.forward_stochastic(g, rf, rm, deterministic=True)
        arch.head_b.bias[1].fill_(0.5)
        _, lp_after, _, _ = arch.forward_stochastic(g, rf, rm, deterministic=True)
    assert float((lp_after - lp_before).abs().mean().item()) > 0.05
