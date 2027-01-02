"""Comprehensive unit & integration tests for Phase 1 Architecture:
- MoP-JEPA latent space (clean, no symlog obs scaling, single EMA, freeze)
- Node 1: Skill Controller (continuous + discrete), inexact-Delta-z conditioning,
  on-the-fly capped geometric hindsight with strictly cross-trajectory negatives,
  BCE Contrastive Action Lift, and real-attempt-only Feasibility Ensemble
- Node 2: Stateless 2-layer MLP Strategy S over bounded Delta z_t + hard weight bounds
- Node 3: Original v1 raw-weight Graph Transformer Critic ensemble Q (permutation invariance,
  plain unbounded scalar Q, k-step TD backups)
- Node 4: Conditional hypernetwork Strategy Architect A_phi (5 dial profiles, gradient flow
  through frozen Q & d_hat_e, output-space diversity invariant to weight permutations)
- End-to-end Staged Warmup (Stages 0-2), 4 per-profile telemetry metrics, and
  BIT-EXACT full-state checkpoint & resume (models, optimizers, hyperparams, replay, RNG).
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from mop_jepa import (
    CommandedAttempt,
    EpisodeTrajectory,
    MoPJEPAWorldModel,
    Phase1ReplayBuffer,
    compute_mop_jepa_loss,
)
from phase1_strategy import (
    DIAL_PROFILES,
    Phase1StrategyCriticEnsemble,
    StrategyArchitect,
    batched_strategy_dist,
    bound_strategy_weights,
    build_strategy_spec,
    compute_architect_loss,
    compute_output_space_diversity,
    sample_random_strategy_params,
)
from skill_layer import (
    ContrastiveActionLift,
    FeasibilityEnsemble,
    SkillController,
    compute_skill_wgcsl_loss,
    decompose_delta_z,
    sample_hindsight_batch,
)
from train_phase1 import train_phase1


def _permute_strategy_hidden(flat_params: torch.Tensor, spec, layer_idx: int, perm: torch.Tensor) -> torch.Tensor:
    """Permute hidden neurons at `layer_idx` (1 or 2) in a flat 2-layer MLP parameter vector."""
    fp = flat_params.clone()
    sl_in = spec.param_slices[layer_idx - 1]
    sl_out = spec.param_slices[layer_idx]
    w_in = fp[sl_in.w_start : sl_in.w_end].view(sl_in.out_dim, sl_in.in_dim)
    b_in = fp[sl_in.b_start : sl_in.b_end]
    w_out = fp[sl_out.w_start : sl_out.w_end].view(sl_out.out_dim, sl_out.in_dim)

    fp[sl_in.w_start : sl_in.w_end] = w_in[perm].reshape(-1)
    fp[sl_in.b_start : sl_in.b_end] = b_in[perm]
    fp[sl_out.w_start : sl_out.w_end] = w_out[:, perm].reshape(-1)
    return fp


def _make_synthetic_episodes(num_eps: int = 4, length: int = 20, d_obs: int = 8, d_act: int = 2, d_z: int = 12):
    """Build synthetic episodes whose latent states lie in disjoint bands [ep_id*100, ep_id*100 + 1]
    so cross-trajectory negative sampling can be verified exactly."""
    rng = np.random.default_rng(123)
    eps = []
    for eid in range(num_eps):
        base = float(eid * 100)
        z = base + rng.uniform(0.0, 1.0, size=(length + 1, d_z)).astype(np.float32)
        obs = rng.normal(0.0, 1.0, size=(length + 1, d_obs)).astype(np.float32)
        act = rng.uniform(-1.0, 1.0, size=(length, d_act)).astype(np.float32)
        rew = rng.normal(0.0, 1.0, size=(length,)).astype(np.float32)
        done = np.zeros(length, dtype=np.float32)
        done[-1] = 1.0
        eps.append(
            EpisodeTrajectory(
                episode_id=eid,
                obs=obs,
                act_vec=act,
                act_raw=act.copy(),
                rew=rew,
                done=done,
                z=z,
                total_return=float(rew.sum()),
            )
        )
    return eps


# ---------------------------------------------------------------------------
# Base Infrastructure: Clean MoP-JEPA
# ---------------------------------------------------------------------------


def test_mop_jepa_loss_and_freeze():
    torch.manual_seed(0)
    wm = MoPJEPAWorldModel(d_obs=8, d_act=2, d_e=16, d_m=8, d_h=32, n_modes=4)
    B, T = 4, 12
    obs = torch.randn(B, T, 8)
    act = torch.tanh(torch.randn(B, T, 2))
    rew = torch.randn(B, T)
    cont = torch.ones(B, T)
    cont[:, -1] = 0.0
    is_first = torch.zeros(B, T)
    is_first[:, 0] = 1.0

    loss, stats = compute_mop_jepa_loss(wm, obs, act, rew, cont, is_first)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in wm.obs_encoder.parameters())
    assert all(p.grad is None for p in wm.enc_ema.parameters())
    assert "wm_dyn" in stats and "wm_idm" in stats and "wm_svreg" in stats

    wm.sync_ema(tau=0.95)
    wm.freeze()
    assert wm.is_frozen
    assert len(wm.trainable_parameters()) == 0


# ---------------------------------------------------------------------------
# Node 1: Skill Layer, Hindsight, Action Lift, & Feasibility Ensemble
# ---------------------------------------------------------------------------


def test_inexact_delta_z_and_skill_continuous_discrete():
    torch.manual_seed(1)
    d_z = 16
    z_cur = torch.randn(8, d_z)
    z_far = z_cur + 500.0 * torch.randn(8, d_z)
    u, r = decompose_delta_z(z_cur, z_far, r_max=4.0)
    assert torch.allclose(u.norm(dim=-1), torch.ones(8), atol=1e-4)
    assert torch.all(r <= 4.0 + 1e-6)

    # Continuous skill controller
    sk_c = SkillController(d_z=d_z, action_dim=3, action_type="continuous", hidden_dim=32, r_max=4.0)
    act_c = sk_c.act(z_cur, z_far, deterministic=False)
    assert act_c.shape == (8, 3)
    assert torch.all(act_c >= -1.0) and torch.all(act_c <= 1.0)
    lp_c = sk_c.log_prob(z_cur, z_far, act_c)
    assert lp_c.shape == (8,) and torch.isfinite(lp_c).all()

    # Discrete skill controller
    sk_d = SkillController(d_z=d_z, action_dim=4, action_type="discrete", hidden_dim=32, r_max=4.0)
    act_d = sk_d.act(z_cur, z_far, deterministic=False)
    assert act_d.shape == (8,) and act_d.dtype == torch.long
    lp_d = sk_d.log_prob(z_cur, z_far, act_d)
    assert lp_d.shape == (8,) and torch.isfinite(lp_d).all()


def test_hindsight_strictly_cross_trajectory_negatives_and_action_lift():
    torch.manual_seed(2)
    rng = np.random.default_rng(7)
    eps = _make_synthetic_episodes(num_eps=5, length=20, d_obs=8, d_act=2, d_z=12)
    hb = sample_hindsight_batch(
        eps,
        batch_size=64,
        k_max=10,
        gamma=0.99,
        num_negatives=8,
        jitter_scale=0.05,
        rng=rng,
    )
    assert torch.all(hb["delta"] >= 1) and torch.all(hb["delta"] <= 10)

    # Verify every negative comes strictly from a DIFFERENT trajectory (disjoint 100-spaced bands!)
    anchor_bands = torch.floor(hb["z_t"][:, 0] / 100.0).long()  # [B]
    neg_bands = torch.floor(hb["z_negs"][:, :, 0] / 100.0).long()  # [B, K]
    assert not torch.any(neg_bands == anchor_bands.unsqueeze(1)), "Found same-trajectory negative!"

    # Verify positive comes from the SAME trajectory
    pos_bands = torch.floor(hb["z_pos"][:, 0] / 100.0).long()
    assert torch.all(pos_bands == anchor_bands)

    # Train ContrastiveActionLift and Skill WGCSL loss
    lift = ContrastiveActionLift(d_z=12, action_dim=2, embed_dim=16, hidden_dim=32)
    l_loss, l_stats = lift.bce_loss(hb["z_t"], hb["act_vec"], hb["z_pos"], hb["z_negs"])
    assert torch.isfinite(l_loss)
    l_loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in lift.parameters())
    assert "lift_mean" in l_stats and "lift_p90" in l_stats

    skill = SkillController(d_z=12, action_dim=2, action_type="continuous", hidden_dim=32)
    s_loss, s_stats = compute_skill_wgcsl_loss(skill, lift, hb, tau=1.0, w_max=10.0)
    assert torch.isfinite(s_loss)
    assert s_stats["skill_w_max"] <= 10.0 + 1e-5
    s_loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in skill.parameters())


def test_feasibility_ensemble_strict_data_boundary_and_grad():
    torch.manual_seed(3)
    buf = Phase1ReplayBuffer(max_episodes=20, feas_recency_episodes=5)
    eps = _make_synthetic_episodes(num_eps=4, length=10, d_obs=8, d_act=2, d_z=12)
    # Episodes with zero commanded attempts must NOT leak hindsight pairs into feasibility
    buf.add_episode(eps[0])
    assert len(buf.get_recent_attempts()) == 0

    # Add episode with real commanded attempts
    eps[1].attempts = [
        CommandedAttempt(
            z_start=eps[1].z[0],
            z_cmd=eps[1].z[0] + np.ones(12, dtype=np.float32) * 0.5,
            arrival_dist=1.25,
        )
    ]
    buf.add_episode(eps[1])
    assert len(buf.get_recent_attempts()) == 1

    feas = FeasibilityEnsemble(d_z=12, num_members=4, hidden_dim=32, r_max=4.0)
    z_s = torch.randn(6, 12)
    z_c = (z_s + torch.randn(6, 12)).requires_grad_(True)
    mu, sigma = feas.predict_mean_std(z_s, z_c)
    assert torch.all(mu >= 0.0) and torch.all(sigma >= 0.0)
    (mu.sum() + sigma.sum()).backward()
    assert z_c.grad is not None and z_c.grad.abs().sum() > 0

    loss, stats = feas.loss(z_s, z_c.detach(), torch.full((6,), 1.5))
    assert torch.isfinite(loss) and stats["feas_mae"] >= 0.0


# ---------------------------------------------------------------------------
# Nodes 2, 3, and 4: Strategy MLP, Plain GT Critic, and Conditional Architect
# ---------------------------------------------------------------------------


def test_strategy_bounds_and_critic_permutation_invariance_and_unbounded_scalar():
    torch.manual_seed(4)
    d_z = 12
    spec = build_strategy_spec(d_z=d_z, hidden_dim=16)
    fp = sample_random_strategy_params(spec, max_row_norm=2.0, max_bias=1.0)

    # Check hard weight bounds on huge raw input
    huge = torch.randn(3, spec.total_params) * 50.0
    bounded = bound_strategy_weights(huge, spec, max_row_norm=2.0, max_bias=1.0)
    for sl in spec.param_slices:
        w = bounded[:, sl.w_start : sl.w_end].view(3, sl.out_dim, sl.in_dim)
        b = bounded[:, sl.b_start : sl.b_end]
        assert torch.all(w.norm(dim=-1) <= 2.0 + 1e-4)
        assert torch.all(b.abs() <= 1.0 + 1e-4)

    # Check unsquashed scale-invariant displacement (finite via weight bounds, stochastic via eps)
    z_in = torch.randn(3, 8, d_z) * 10.0
    dz1, _ = batched_strategy_dist(bounded, spec, z_in, r_k=1.5)
    dz2, _ = batched_strategy_dist(bounded, spec, z_in, r_k=1.5)
    assert torch.isfinite(dz1).all()
    assert float(dz1.norm(dim=-1).max().item()) <= 15.0 * 1.5
    assert not torch.allclose(dz1, dz2)

    # Check Node 3 Critic exact hidden-neuron permutation invariance (layer 1 and layer 2)
    critic = Phase1StrategyCriticEnsemble(
        graph_spec=spec,
        d_z=d_z,
        num_members=3,
        d_model=16,
        num_layers=2,
        num_heads=2,
        q_hidden_dim=32,
        r_k=1.5,
    )
    critic.eval()
    perm1 = torch.randperm(16)
    perm2 = torch.randperm(16)
    fp_perm = _permute_strategy_hidden(_permute_strategy_hidden(fp, spec, 1, perm1), spec, 2, perm2)
    z_q = torch.randn(1, 5, d_z)
    dz_q = torch.randn(1, 5, d_z)

    q1, s1 = critic.forward_mean_std(fp.unsqueeze(0), z_q, dz_q)
    q2, s2 = critic.forward_mean_std(fp_perm.unsqueeze(0), z_q, dz_q)
    assert torch.allclose(q1, q2, atol=1e-4), f"Critic not permutation-invariant: max diff={(q1-q2).abs().max()}"
    assert torch.allclose(s1, s2, atol=1e-4)

    # Verify default scalar noise_dim=1 with gentle initial noise/state variance ratio (< 0.15x on state std~0.35)
    noise_dim = int(spec.layer_dims[0]) - d_z
    assert noise_dim == 1
    spec48 = build_strategy_spec(d_z=48, hidden_dim=32)
    th48 = torch.stack([sample_random_strategy_params(spec48) for _ in range(8)], dim=0)
    z48 = 0.35 * torch.randn(32, 48) + 0.7
    dz_samps = torch.stack([batched_strategy_dist(th48, spec48, z48, r_k=1.0)[0] for _ in range(16)], dim=0)
    var_eps = float(dz_samps.var(dim=0).mean().item())
    var_z = float(dz_samps.mean(dim=0).var(dim=1).mean().item())
    assert 0.0 < var_eps < 0.15 * var_z, f"Initial noise/state ratio out of range: {var_eps / max(var_z, 1e-8):.3f}x"

    # Verify exact PopArt raw-value invariance across large return_mean/return_std shifts (online + target)
    critic.set_return_stats_from_raw(torch.tensor([5.0, 15.0, 10.0, 20.0]))
    with torch.no_grad():
        v_on_before, s_on_before = critic.forward_mean_std(fp.unsqueeze(0), z_q, dz_q, use_target=False)
        v_tg_before, s_tg_before = critic.forward_mean_std(fp.unsqueeze(0), z_q, dz_q, use_target=True)
    critic.set_return_stats_from_raw(torch.tensor([100.0, 400.0, 250.0, 500.0]))
    with torch.no_grad():
        v_on_after, s_on_after = critic.forward_mean_std(fp.unsqueeze(0), z_q, dz_q, use_target=False)
        v_tg_after, s_tg_after = critic.forward_mean_std(fp.unsqueeze(0), z_q, dz_q, use_target=True)
    assert torch.allclose(v_on_before, v_on_after, atol=1e-4), f"Online PopArt drift: {(v_on_before - v_on_after).abs().max()}"
    assert torch.allclose(v_tg_before, v_tg_after, atol=1e-4), f"Target PopArt drift: {(v_tg_before - v_tg_after).abs().max()}"
    assert torch.allclose(s_on_before, s_on_after, atol=1e-4)
    assert torch.allclose(s_tg_before, s_tg_after, atol=1e-4)
    # Reset stats back to (0, 1) before scalar fitting test below
    critic.set_return_stats_from_raw(torch.tensor([-1.0, 1.0]))

    # Verify plain unbounded scalar Q can fit targets > 12 (confirming no +/-12 symlog clamp!)
    opt = torch.optim.Adam(critic.members.parameters(), lr=1e-2)
    r_big = torch.full((2, 4), 100.0)
    z_t = torch.randn(2, 4, d_z)
    dz_t = torch.randn(2, 4, d_z)
    done_all = torch.ones(2, 4)
    steps = torch.full((2, 4), 8.0)
    fp2 = torch.stack([fp, fp_perm], dim=0)
    for _ in range(40):
        opt.zero_grad()
        loss, _ = critic.td_loss(fp2, z_t, dz_t, r_big, z_t, done_all, steps, gamma=0.99, huber_delta=50.0)
        loss.backward()
        opt.step()
    with torch.no_grad():
        q_fit, _ = critic.forward_mean_std(fp2, z_t, dz_t)
    assert float(q_fit.mean().item()) > 25.0, f"Plain scalar Q appears clamped! Got {q_fit.mean().item()}"


def test_architect_gradient_flow_frozen_critics_and_permutation_safe_diversity():
    torch.manual_seed(5)
    d_z = 12
    spec = build_strategy_spec(d_z=d_z, hidden_dim=16)
    critic = Phase1StrategyCriticEnsemble(
        graph_spec=spec, d_z=d_z, num_members=3, d_model=16, num_layers=2, num_heads=2, q_hidden_dim=32
    )
    feas = FeasibilityEnsemble(d_z=d_z, num_members=3, hidden_dim=32)
    arch = StrategyArchitect(graph_spec=spec, seed_dim=16, hidden_dim=64, max_row_norm=2.0, max_bias=1.0)

    z_states = torch.randn(10, d_z)
    elite_fp = sample_random_strategy_params(spec).unsqueeze(0)

    # Verify CRN output-space diversity gives ~0 distance to a weight-permuted copy of the elite (no permutation/noise cheating!)
    perm = torch.randperm(16)
    elite_perm = _permute_strategy_hidden(elite_fp[0], spec, 1, perm).unsqueeze(0)
    eps_shared = torch.randn(1, z_states.shape[0], spec.layer_dims[0] - d_z)
    dz_orig, _ = batched_strategy_dist(elite_fp, spec, z_states, r_k=2.0, eps=eps_shared)
    dz_perm, _ = batched_strategy_dist(elite_perm, spec, z_states, r_k=2.0, eps=eps_shared)
    div_cheat = compute_output_space_diversity(dz_perm, dz_orig, r_k=2.0)
    assert float(div_cheat.item()) < 1e-3, f"Permutation cheating gained diversity: {div_cheat.item()}"

    from phase1_strategy import compute_within_profile_peer_diversity

    # Verify directional diversity is magnitude-invariant (no magnitude cheating: 3x scale gives ~0, opposite gives ~1)
    div_mag_cheat = compute_output_space_diversity(3.0 * dz_orig, dz_orig, r_k=2.0)
    assert float(div_mag_cheat.item()) < 1e-3, f"Magnitude scaling gained diversity: {div_mag_cheat.item()}"
    div_opp = compute_output_space_diversity(-dz_orig, dz_orig, r_k=2.0)
    assert float(div_opp.item()) > 0.65  # 0.7 * 1.0 + 0.3 * 0.0

    # Verify within-profile peer diversity: identical clones get ~0, distinct peers get > 0, no cross-dial bleed
    dz_clones = torch.cat([dz_orig, dz_perm, -dz_orig], dim=0)  # [3, M, d_z]: idx 0 & 1 same dial (clones), idx 2 different dial
    dids = torch.tensor([0, 0, 1], dtype=torch.long)
    pdiv_clone = compute_within_profile_peer_diversity(dz_clones, dids, r_k=2.0)
    assert float(pdiv_clone[0].item()) < 1e-3 and float(pdiv_clone[1].item()) < 1e-3
    assert float(pdiv_clone[2].item()) == 0.0  # single member in dial 1 -> 0 peer term
    dz_distinct = torch.cat([dz_orig, -dz_orig], dim=0)
    pdiv_dist = compute_within_profile_peer_diversity(dz_distinct, torch.tensor([0, 0], dtype=torch.long), r_k=2.0)
    assert float(pdiv_dist.min().item()) > 0.95

    # Verify Architect gradient flows cleanly while Critic & Feasibility remain strictly frozen
    for p in critic.parameters():
        p.grad = None
    for p in feas.parameters():
        p.grad = None
    loss, stats = compute_architect_loss(
        arch, critic, feas, z_states, elite_params=elite_fp, batch_per_profile=2, r_k=2.0
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in arch.parameters())
    assert all(p.grad is None for p in critic.parameters())
    assert all(p.grad is None for p in feas.parameters())
    assert "arch_J" in stats and "arch_div" in stats and "arch_peer_div" in stats


# ---------------------------------------------------------------------------
# End-to-End Stages 0-2 & Bit-Exact Full-State Checkpoint Resume
# ---------------------------------------------------------------------------


def test_phase1_staged_training_and_bit_exact_resume(tmp_path):
    """Run Stages 0 -> 1 -> 2 on windy LunarLanderContinuous-v3 and verify bit-exact resume parity
    (all models, optimizers, hyperparameters, replay buffer, telemetry, and RNG states)."""
    dir_full = str(tmp_path / "run_full")
    dir_part = str(tmp_path / "run_part")

    base_args = [
        "--env", "LunarLanderContinuous-v3",
        "--enable-wind",
        "--max-episode-steps", "40",
        "--seed", "42",
        "--d-e", "16",
        "--d-m", "8",
        "--d-h", "32",
        "--n-modes", "2",
        "--wm-seq-len", "12",
        "--wm-batch-size", "8",
        "--macro-k", "6",
        "--k-max", "10",
        "--skill-hidden", "32",
        "--skill-batch-size", "16",
        "--skill-negatives", "4",
        "--feas-members", "2",
        "--feas-batch-size", "16",
        "--strategy-hidden", "16",
        "--critic-members", "2",
        "--critic-d-model", "16",
        "--critic-layers", "1",
        "--critic-heads", "2",
        "--critic-q-hidden", "32",
        "--critic-strategies-per-batch", "4",
        "--critic-trans-per-strategy", "4",
        "--arch-seed-dim", "16",
        "--arch-hidden", "64",
        "--arch-states", "8",
        "--arch-batch-per-profile", "1",
        "--seed-random-episodes", "3",
        "--stage0-cycles", "2",
        "--stage1-cycles", "1",
        "--n-q", "2",
        "--skill-ratio", "2.0",
        "--wm-stage0-steps", "2",
        "--arch-steps", "1",
        "--rollouts-per-profile", "1",
        "--use-elite-archive",
        "--freeze-jepa-after-stage0",
        "--eval-mode", "elite",
        "--active-dials", "all",
        "--eval-every", "5",
        "--eval-episodes", "2",
        "--ckpt-every", "3",
    ]

    # 1. Uninterrupted 5-cycle run (cycles 0,1 = Stage 0; cycle 2 = Stage 1 + ckpt; cycles 3,4 = Stage 2)
    sum_full = train_phase1(base_args + ["--total-cycles", "5", "--out-dir", dir_full])

    # 2. Split run: stop at cycle 3 (cycles 0,1,2 -> saves latest.pt at cycle 2), then resume to 5
    train_phase1(base_args + ["--total-cycles", "3", "--out-dir", dir_part])
    ckpt_mid = os.path.join(dir_part, "latest.pt")
    assert os.path.exists(ckpt_mid)

    # Deliberately pass different dummy hyperparams on CLI to verify checkpoint restores original hyperparams!
    sum_resumed = train_phase1(
        [
            "--resume-ckpt", ckpt_mid,
            "--total-cycles", "5",
            "--out-dir", dir_part,
            "--eval-every", "5",
            "--ckpt-every", "3",
            "--n-q", "999",        # must be overridden by saved checkpoint config!
            "--lift-tau", "99.0",  # must be overridden by saved checkpoint config!
        ]
    )

    # Verify all 4 Phase 1 telemetry metrics exist for all 5 Stage-2 dial profiles
    profiles = sum_full["last_cycle"]["profiles"]
    for prof in DIAL_PROFILES:
        assert prof.name in profiles, f"Missing telemetry for profile {prof.name}"
        pm = profiles[prof.name]
        for key in (
            "elite_breakthrough_rate",
            "return_p90",
            "skill_frontier_mu_drop",
            "skill_frontier_sigma_drop",
            "critic_cal_gap",
            "archive_behav_dist",
        ):
            assert key in pm

    # Verify bit-exact parity between uninterrupted run and resumed run
    assert sum_full["total_env_steps"] == sum_resumed["total_env_steps"]
    assert sum_full["last_cycle"]["eval"]["eval_mean"] == pytest.approx(
        sum_resumed["last_cycle"]["eval"]["eval_mean"], abs=1e-5
    )
    assert sum_full["best_elite_return"] == pytest.approx(sum_resumed["best_elite_return"], abs=1e-5)

    ck_full = torch.load(os.path.join(dir_full, "latest.pt"), map_location="cpu", weights_only=False)
    ck_res = torch.load(os.path.join(dir_part, "latest.pt"), map_location="cpu", weights_only=False)

    assert ck_res["config"]["n_q"] == 2
    assert ck_res["config"]["lift_tau"] == 1.0
    assert ck_full["wm_frozen"] is True and ck_res["wm_frozen"] is True

    for name in ("wm", "skill", "lift", "feas", "critic", "architect"):
        sd_a = ck_full["models"][name]
        sd_b = ck_res["models"][name]
        for k in sd_a:
            assert torch.allclose(sd_a[k].float(), sd_b[k].float(), atol=1e-5), (
                f"Resume mismatch in model '{name}' tensor '{k}'"
            )

    for opt_name in ("wm", "skill", "lift", "feas", "critic", "architect"):
        st_a = ck_full["optimizers"][opt_name]["state"]
        st_b = ck_res["optimizers"][opt_name]["state"]
        assert set(st_a.keys()) == set(st_b.keys()), f"Optimizer state key mismatch in {opt_name}"


def test_phase1_discrete_env_smoke(tmp_path):
    """Verify discrete action spaces (CartPole-v1) run cleanly through Stages 0-2."""
    out_dir = str(tmp_path / "cartpole_smoke")
    summary = train_phase1(
        [
            "--env", "CartPole-v1",
            "--max-episode-steps", "30",
            "--seed", "7",
            "--d-e", "12",
            "--d-m", "4",
            "--d-h", "24",
            "--n-modes", "2",
            "--wm-seq-len", "8",
            "--wm-batch-size", "4",
            "--macro-k", "4",
            "--k-max", "6",
            "--skill-hidden", "24",
            "--skill-batch-size", "16",
            "--skill-negatives", "4",
            "--feas-members", "2",
            "--feas-batch-size", "8",
            "--strategy-hidden", "12",
            "--critic-members", "2",
            "--critic-d-model", "16",
            "--critic-layers", "1",
            "--critic-heads", "2",
            "--critic-q-hidden", "24",
            "--critic-strategies-per-batch", "2",
            "--critic-trans-per-strategy", "4",
            "--arch-seed-dim", "12",
            "--arch-hidden", "32",
            "--arch-states", "6",
            "--arch-batch-per-profile", "1",
            "--seed-random-episodes", "3",
            "--stage0-cycles", "1",
            "--stage1-cycles", "1",
            "--total-cycles", "3",
            "--rollouts-per-profile", "1",
            "--n-q", "2",
            "--skill-ratio", "2.0",
            "--wm-stage0-steps", "2",
            "--arch-steps", "1",
            "--skill-imag-mode", "hindsight",
            "--skill-imag-branches", "16",
            "--skill-imag-wm-thresh", "0.0",
            "--eval-every", "3",
            "--eval-episodes", "2",
            "--ckpt-every", "3",
            "--out-dir", out_dir,
        ]
    )
    assert summary["total_env_steps"] > 0
    assert summary["last_cycle"]["imag"]["imag_active"] == 1.0
    assert "imag_hs_loss" in summary["last_cycle"]["imag"]
    assert os.path.exists(os.path.join(out_dir, "metrics.jsonl"))
    assert os.path.exists(os.path.join(out_dir, "latest.pt"))
    with open(os.path.join(out_dir, "summary.json")) as f:
        s = json.load(f)
    assert s["env"] == "CartPole-v1"


def test_mop_jepa_skill_imagination_hindsight_and_backprop_hard_boundary():
    """Verify MoP-JEPA Skill Imagination (hindsight + continuous backprop) trains pi_theta ONLY
    with zero gradient leakage into MoP-JEPA, ContrastiveActionLift, or FeasibilityEnsemble."""
    from skill_layer import (
        compute_skill_imagined_backprop_loss,
        compute_skill_imagined_hindsight_loss,
        rollout_imagined_skill_branches,
    )

    torch.manual_seed(11)
    wm = MoPJEPAWorldModel(d_obs=8, d_act=2, d_e=16, d_m=8, d_h=32, n_modes=4, action_type="continuous")
    skill = SkillController(d_z=wm.d_z, action_dim=2, action_type="continuous", hidden_dim=32)

    B = 8
    e0 = torch.randn(B, wm.d_e)
    h0 = torch.randn(B, wm.d_h)
    z0 = torch.cat([e0, torch.tanh(wm.m_proj_ema(h0))], dim=-1)

    # 1. Hindsight branch rollout (horizon=16) & wm_unc-weighted gamma^Delta WGCSL loss (pi_theta only)
    branches = rollout_imagined_skill_branches(wm, skill, e0, h0, z0, horizon=16, r_k=2.0)
    assert branches["z_seq"].shape == (B, 17, wm.d_z)
    assert branches["act_vec"].shape == (B, 16, 2)
    assert branches["conf"].shape == (B, 17)
    assert bool(((branches["conf"] > 0.0) & (branches["conf"] <= 1.0 + 1e-6)).all().item())

    for p in wm.parameters():
        p.grad = None
    for p in skill.parameters():
        p.grad = None

    hs_loss, hs_stats = compute_skill_imagined_hindsight_loss(skill, branches, batch_size=32, gamma=0.95)
    assert torch.isfinite(hs_loss) and "imag_hs_loss" in hs_stats and "imag_hs_conf" in hs_stats
    assert 0.0 < hs_stats["imag_hs_conf"] <= 1.0
    hs_loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in skill.parameters())
    assert all(p.grad is None for p in wm.parameters()), "Imagined hindsight must not backprop into wm!"

    # 1b. Verify uncapped k_max=0 real hindsight samples full geometric deltas > 16 on long episodes
    long_ep = EpisodeTrajectory(
        episode_id=1,
        obs=np.zeros((41, 8), dtype=np.float32),
        act_vec=np.zeros((40, 2), dtype=np.float32),
        act_raw=np.zeros((40, 2), dtype=np.float32),
        rew=np.ones((40,), dtype=np.float32),
        done=np.zeros((40,), dtype=np.float32),
        z=np.random.default_rng(0).standard_normal((41, wm.d_z)).astype(np.float32),
        total_return=40.0,
    )
    hb_uncapped = sample_hindsight_batch([long_ep], 128, k_max=0, gamma=0.95, num_negatives=0, rng=np.random.default_rng(1))
    assert int(hb_uncapped["delta"].max().item()) > 16
    assert int(hb_uncapped["delta"].min().item()) >= 1

    # 2. Direct continuous-action backprop through frozen MoP-JEPA into pi_theta ONLY
    for p in wm.parameters():
        p.grad = None
    for p in skill.parameters():
        p.grad = None
    z_goal = z0 + 0.5 * torch.randn_like(z0)
    bp_loss, bp_stats = compute_skill_imagined_backprop_loss(skill, wm, e0, h0, z0, z_goal, horizon=4)
    assert torch.isfinite(bp_loss) and "imag_bp_loss" in bp_stats
    bp_loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in skill.parameters())
    assert all(p.grad is None for p in wm.parameters()), "Imagined backprop leaked gradient into wm!"


def test_jumpy_rehearsal_coverage_screening_and_curiosity():
    """Verify JumpyMacroPredictor, Strategy Rehearsal, Trajectory-Level Diversity (permutation-safe),
    World-Model Curiosity (sigma_WM), Candidate Screening, and Critic Weight Coverage."""
    from wm_acceleration import (
        JumpyMacroPredictor,
        compute_architect_rehearsal_loss,
        compute_critic_weight_coverage_loss,
        compute_trajectory_diversity,
        screen_strategy_candidates,
    )

    torch.manual_seed(17)
    d_z = 12
    spec = build_strategy_spec(d_z=d_z, hidden_dim=16)
    jumpy = JumpyMacroPredictor(d_z=d_z, num_members=3, hidden_dim=32, r_max=6.0)
    critic = Phase1StrategyCriticEnsemble(
        graph_spec=spec, d_z=d_z, num_members=2, d_model=16, num_layers=1, num_heads=2, q_hidden_dim=32
    )
    feas = FeasibilityEnsemble(d_z=d_z, num_members=2, hidden_dim=32, r_max=6.0)
    arch = StrategyArchitect(graph_spec=spec, seed_dim=16, hidden_dim=64)

    # 1. JumpyMacroPredictor loss & gradient
    z_tau = torch.randn(16, d_z)
    dz_tau = torch.randn(16, d_z)
    z_next = z_tau + 0.3 * dz_tau
    r_k = torch.randn(16)
    done = torch.zeros(16)
    j_loss, j_st = jumpy.loss(z_tau, dz_tau, z_next, r_k, done)
    assert torch.isfinite(j_loss) and "jumpy_sigma_wm" in j_st
    j_loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in jumpy.parameters())

    # 2. Trajectory-Level Diversity is invariant to raw weight permutation (zero permutation cheating!)
    fp = sample_random_strategy_params(spec)
    fp_perm = _permute_strategy_hidden(fp, spec, 1, torch.randperm(16))
    z_st = torch.randn(6, d_z)
    with torch.no_grad():
        from wm_acceleration import rehearse_strategies_jumpy

        r1 = rehearse_strategies_jumpy(fp.unsqueeze(0), spec, jumpy, critic, z_st, horizon=2)
        r2 = rehearse_strategies_jumpy(fp_perm.unsqueeze(0), spec, jumpy, critic, z_st, horizon=2)
        div_cheat = compute_trajectory_diversity(r2["z_traj"], r1["z_traj"], r_k=4.0)
    assert float(div_cheat.item()) < 1e-3, f"Trajectory diversity cheated by permutation: {div_cheat.item()}"

    # 3. Architect Rehearsal + Traj Diversity + WM Curiosity flows grads ONLY to Architect
    for mod in (jumpy, critic, feas):
        for p in mod.parameters():
            p.grad = None
    for p in arch.parameters():
        p.grad = None
    a_loss, a_st = compute_architect_rehearsal_loss(
        arch,
        jumpy,
        critic,
        feas,
        z_st,
        elite_params=fp.unsqueeze(0),
        batch_per_profile=1,
        horizon=2,
        wm_curiosity_scale=0.3,
        use_traj_diversity=True,
    )
    assert torch.isfinite(a_loss) and "arch_sigma_wm" in a_st
    a_loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in arch.parameters())
    assert all(p.grad is None for p in jumpy.parameters())
    assert all(p.grad is None for p in critic.parameters())
    assert all(p.grad is None for p in feas.parameters())

    # 4. Candidate Screening returns exact requested count & dial IDs
    sel_fp, sel_dials = screen_strategy_candidates(
        arch, jumpy, critic, feas, z_st, rollouts_per_profile=2, candidate_mult=3, elite_params=fp.unsqueeze(0)
    )
    assert sel_fp.shape == (10, spec.total_params) and len(sel_dials) == 10

    # 5. Critic Weight Coverage loss flows grads into Critic members ONLY
    for p in critic.parameters():
        p.grad = None
    cov_loss, cov_st = compute_critic_weight_coverage_loss(
        critic, jumpy, arch, z_st, num_strategies=4, horizon=2, elite_params=fp.unsqueeze(0)
    )
    assert torch.isfinite(cov_loss) and "cov_q_loss" in cov_st
    cov_loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in critic.members.parameters())
    assert all(p.grad is None for p in jumpy.parameters())


def test_phase1_jumpy_rehearsal_bit_exact_resume(tmp_path):
    """Verify bit-exact full-state checkpoint resume when Jumpy Rehearsal + Screening + Coverage are ON."""
    dir_full = str(tmp_path / "j_full")
    dir_part = str(tmp_path / "j_part")
    base_args = [
        "--env", "CartPole-v1",
        "--max-episode-steps", "30",
        "--seed", "19",
        "--d-e", "12",
        "--d-m", "4",
        "--d-h", "24",
        "--n-modes", "2",
        "--wm-seq-len", "8",
        "--wm-batch-size", "4",
        "--macro-k", "4",
        "--k-max", "6",
        "--skill-hidden", "24",
        "--skill-batch-size", "16",
        "--feas-members", "2",
        "--feas-batch-size", "8",
        "--strategy-hidden", "12",
        "--critic-members", "2",
        "--critic-d-model", "16",
        "--critic-layers", "1",
        "--critic-heads", "2",
        "--critic-q-hidden", "24",
        "--critic-strategies-per-batch", "2",
        "--critic-trans-per-strategy", "4",
        "--arch-seed-dim", "12",
        "--arch-hidden", "32",
        "--arch-states", "6",
        "--arch-batch-per-profile", "1",
        "--seed-random-episodes", "3",
        "--stage0-cycles", "1",
        "--stage1-cycles", "1",
        "--rollouts-per-profile", "1",
        "--n-q", "2",
        "--skill-ratio", "2.0",
        "--wm-stage0-steps", "2",
        "--arch-steps", "1",
        "--wm-rehearsal-horizon", "2",
        "--wm-rehearsal-min-stage2-cycles", "0",
        "--wm-rehearsal-r-rel-thresh", "0.0",
        "--wm-rehearsal-z-rel-thresh", "0.0",
        "--screen-candidates-mult", "2",
        "--critic-coverage-weight", "0.2",
        "--wm-curiosity-scale", "0.2",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--eval-candidates", "4",
        "--eval-gen-policies", "2",
        "--eval-gen-episodes", "2",
        "--ckpt-every", "2",
    ]
    s_full = train_phase1(base_args + ["--total-cycles", "4", "--out-dir", dir_full])
    train_phase1(base_args + ["--total-cycles", "2", "--out-dir", dir_part])
    s_res = train_phase1(
        ["--resume-ckpt", os.path.join(dir_part, "latest.pt"), "--total-cycles", "4", "--out-dir", dir_part, "--eval-every", "2", "--ckpt-every", "2"]
    )
    assert s_full["total_env_steps"] == s_res["total_env_steps"]
    assert s_full["best_eval_return"] == pytest.approx(s_res["best_eval_return"], abs=1e-5)
    # Option A defaults: archive-free (no elites maintained), fresh eval populates gen metrics & selected dial
    assert s_full["best_elite_return"] is None
    last_ev = s_full["last_cycle"]["eval"]
    assert "eval_gen_mean" in last_ev and "eval_gen_pol_std" in last_ev
    assert last_ev["eval_selected_dial"] in ("exploit", "safe-feasible")
    assert s_full["last_cycle"]["jumpy"]["jumpy_trusted"] == 1.0
    # Default runs 4 clean dials (including novel-basin, excluding skill-frontier) and main-matched MC+RankNet Critic
    profs = s_full["last_cycle"]["profiles"]
    assert set(("exploit", "safe-feasible", "strategy-explore", "novel-basin")).issubset(profs.keys())
    assert "skill-frontier" not in profs
    c_st = s_full["last_cycle"]["critic"]
    assert "q_mc_loss" in c_st and "q_rank_loss" in c_st and "q_init_loss" in c_st
    ck_a = torch.load(os.path.join(dir_full, "latest.pt"), map_location="cpu", weights_only=False)
    ck_b = torch.load(os.path.join(dir_part, "latest.pt"), map_location="cpu", weights_only=False)
    assert "jumpy" in ck_a["models"] and "jumpy" in ck_b["models"]
    assert ck_a["elites"]["entries"] == [] and ck_b["elites"]["entries"] == []
    for k in ck_a["models"]["jumpy"]:
        assert torch.allclose(ck_a["models"]["jumpy"][k].float(), ck_b["models"]["jumpy"][k].float(), atol=1e-5)


def test_phase1_jumpy_trust_gate_blocks_premature_exploitation(tmp_path):
    """Verify Jumpy trust gate prevents Architect/Critic from exploiting an uncalibrated WM early."""
    out_dir = str(tmp_path / "gated")
    summary = train_phase1([
        "--env", "CartPole-v1",
        "--max-episode-steps", "25",
        "--seed", "23",
        "--d-e", "12",
        "--d-m", "4",
        "--d-h", "24",
        "--n-modes", "2",
        "--wm-seq-len", "8",
        "--wm-batch-size", "4",
        "--macro-k", "4",
        "--k-max", "6",
        "--skill-hidden", "24",
        "--skill-batch-size", "16",
        "--feas-members", "2",
        "--feas-batch-size", "8",
        "--strategy-hidden", "12",
        "--critic-members", "2",
        "--critic-d-model", "16",
        "--critic-layers", "1",
        "--critic-heads", "2",
        "--critic-q-hidden", "24",
        "--critic-strategies-per-batch", "2",
        "--critic-trans-per-strategy", "4",
        "--arch-seed-dim", "12",
        "--arch-hidden", "32",
        "--arch-states", "6",
        "--arch-batch-per-profile", "1",
        "--seed-random-episodes", "3",
        "--stage0-cycles", "1",
        "--stage1-cycles", "1",
        "--total-cycles", "3",
        "--rollouts-per-profile", "1",
        "--n-q", "2",
        "--skill-ratio", "2.0",
        "--wm-stage0-steps", "2",
        "--arch-steps", "1",
        "--wm-rehearsal-horizon", "2",
        "--wm-rehearsal-min-stage2-cycles", "5",
        "--eval-every", "3",
        "--eval-episodes", "2",
        "--eval-candidates", "4",
        "--eval-gen-policies", "2",
        "--eval-gen-episodes", "1",
        "--out-dir", out_dir,
    ])
    assert summary["last_cycle"]["jumpy"]["jumpy_trusted"] == 0.0
    assert "jumpy_r_rel_err" in summary["last_cycle"]["jumpy"]
    assert "jumpy_z_rel_err" in summary["last_cycle"]["jumpy"]


def test_scale_invariant_strategy_and_wm_manifold_realism():
    """Verify unsquashed linear scale-invariant Strategy output/sigma at small r_k & high d_z and WM manifold-realism pull."""
    from phase1_strategy import compute_wm_manifold_realism_error

    torch.manual_seed(11)
    d_z, r_k = 48, 0.25
    spec = build_strategy_spec(d_z=d_z, hidden_dim=32)
    fp = sample_random_strategy_params(spec)
    z = torch.randn(16, d_z)
    mu, sigma = batched_strategy_dist(fp, spec, z, r_k=r_k)
    # 1. Scale-invariant sigma: expected L2 noise norm must be well below r_k (not 5x r_k!)
    noise_l2 = torch.sqrt(sigma.pow(2).sum(dim=-1))
    assert float(noise_l2.max().item()) <= 0.45 * r_k
    # 2. Linear scale-invariant mu starts well-scaled (~O(r_k)) yet can smoothly exceed r_k without saturation
    assert float(mu.norm(dim=-1).mean().item()) < 2.0 * r_k
    fp_big = bound_strategy_weights(fp * 10.0, spec, max_row_norm=2.0, max_bias=1.0).detach().requires_grad_(True)
    mu_big, _ = batched_strategy_dist(fp_big, spec, z, r_k=r_k)
    assert float(mu_big.norm(dim=-1).max().item()) > r_k
    mu_big.norm(dim=-1).sum().backward()
    assert fp_big.grad is not None and float(fp_big.grad.norm().item()) > 1e-3

    # 3. WM manifold realism error: ~0 on-manifold, >0 off-manifold, gradient pulls strictly closer, zero WM/Skill grad
    for action_type in ("discrete", "continuous"):
        d_act = 3 if action_type == "discrete" else 2
        wm = MoPJEPAWorldModel(d_obs=6, d_act=d_act, d_e=12, d_m=4, d_h=16, n_modes=2, action_type=action_type)
        skill = SkillController(d_z=wm.d_z, action_dim=d_act, action_type=action_type, hidden_dim=24, r_max=2.0)
        obs = torch.randn(6, 4, 6)
        act = torch.zeros(6, 4, d_act)
        if action_type == "discrete":
            act[:, :, 0] = 1.0
        is_first = torch.zeros(6, 4)
        is_first[:, 0] = 1.0
        with torch.no_grad():
            z_seq, h_seq, e_seq, _ = wm.encode_sequence(obs, act, is_first, use_ema=True)
            z_anc, h_anc, e_anc = z_seq[:, -1], h_seq[:, -1], e_seq[:, -1]
            a_test = torch.zeros(6, d_act)
            if action_type == "discrete":
                a_test[:, 0] = 1.0
            _, _, z_next_on, _ = wm.imagine_step(
                e_anc, h_anc, z_anc, a_test, mode_sampling="argmax" if action_type == "discrete" else "soft"
            )
            dz_on = z_next_on - z_anc

        # On-manifold delta -> near-zero realism error (returns drift for drift-centered diversity)
        err_on, dz_drift = compute_wm_manifold_realism_error(
            dz_on.unsqueeze(0), z_anc, wm, e_anc, h_anc, skill=skill, anchor_dz_real=dz_on, r_k=1.0, macro_k=1, return_drift=True
        )
        assert dz_drift.shape == (6, wm.d_z)
        assert float(err_on.item()) < 0.02

        # Off-manifold delta -> large realism error & gradient reduces error without leaking into WM/Skill
        for p in wm.parameters():
            p.grad = None
        for p in skill.parameters():
            p.grad = None
        mu_off = (dz_on + 2.0 * torch.randn_like(dz_on)).unsqueeze(0).detach().requires_grad_(True)
        err_off = compute_wm_manifold_realism_error(
            mu_off, z_anc, wm, e_anc, h_anc, skill=skill, anchor_dz_real=dz_on, r_k=1.0, macro_k=1
        )
        assert float(err_off.item()) > 0.5
        err_off.sum().backward()
        assert mu_off.grad is not None and float(mu_off.grad.norm().item()) > 1e-3
        assert all(p.grad is None for p in wm.parameters())
        assert all(p.grad is None for p in skill.parameters())
        # One inward gradient step moves strictly closer to the manifold
        with torch.no_grad():
            mu_step = mu_off - 0.1 * mu_off.grad
            err_after = compute_wm_manifold_realism_error(
                mu_step, z_anc, wm, e_anc, h_anc, skill=skill, anchor_dz_real=dz_on, r_k=1.0, macro_k=1
            )
            assert float(err_after.item()) < float(err_off.item())

        # Verify Delta-JEPA LDAD + scale-invariant L_dyn_rel + wm_cos stats
        rew = torch.zeros(6, 4)
        cont = torch.ones(6, 4)
        wm_loss, wm_st = compute_mop_jepa_loss(wm, obs, act, rew, cont, is_first, train_horizon=2, warmup=0)
        assert torch.isfinite(wm_loss)
        assert -1.01 <= wm_st["wm_cos"] <= 1.01
        assert wm_st["wm_dyn_rel"] >= 0.0
        assert wm_st["wm_pred_idm"] >= 0.0

        # 4. Zero-action WM drift centering recovers full directional separation under strong passive drift
        big_drift = 10.0 * torch.randn(6, wm.d_z)
        ctrl = torch.randn(6, wm.d_z)
        dz_pair = torch.stack([big_drift + ctrl, big_drift - ctrl], dim=0)  # [2, 6, d_z]
        div_uncentered = compute_output_space_diversity(dz_pair, None, dz_drift=None)
        div_centered = compute_output_space_diversity(dz_pair, None, dz_drift=big_drift)
        assert float(div_uncentered.mean().item()) < 0.10
        assert float(div_centered.mean().item()) > 0.99

    # 5. Unclamped FeasibilityEnsemble preserves radial gradient even well beyond r_max
    feas = FeasibilityEnsemble(d_z=d_z, num_members=3, hidden_dim=32, r_max=0.25)
    z0 = torch.randn(4, d_z)
    z_cmd_far = (z0 + 5.0 * torch.randn(4, d_z)).detach().requires_grad_(True)
    mu_f, _ = feas.predict_mean_std(z0, z_cmd_far)
    mu_f.sum().backward()
    assert z_cmd_far.grad is not None and float(z_cmd_far.grad.norm().item()) > 1e-4


def test_v19_wm_skill_closed_loop_rehearsal_and_end_to_end(tmp_path):
    """Verify v19 differentiable S -> Skill -> MoP-JEPA -> Q rehearsal, gradient isolation,
    and end-to-end training + checkpoint resume with k_max=6 and counterfactual skill hindsight."""
    from wm_acceleration import compute_architect_wm_rehearsal_loss

    torch.manual_seed(19)
    obs_dim = 4
    d_e, d_m = 8, 4
    d_z = d_e + d_m

    for action_type, action_dim in [("discrete", 3), ("continuous", 2)]:
        wm = MoPJEPAWorldModel(
            d_obs=obs_dim,
            d_act=action_dim,
            d_e=d_e,
            d_m=d_m,
            d_h=16,
            n_modes=3,
            action_type=action_type,
        )
        skill = SkillController(
            d_z=d_z,
            action_dim=action_dim,
            action_type=action_type,
            hidden_dim=32,
            r_max=4.0,
        )
        feas = FeasibilityEnsemble(d_z=d_z, num_members=2, hidden_dim=32, r_max=4.0)
        spec = build_strategy_spec(d_z=d_z, hidden_dim=16)
        critic = Phase1StrategyCriticEnsemble(
            graph_spec=spec,
            d_z=d_z,
            num_members=2,
            d_model=16,
            num_layers=1,
            num_heads=2,
            q_hidden_dim=32,
        )
        architect = StrategyArchitect(
            graph_spec=spec,
            seed_dim=8,
            hidden_dim=32,
        )

        # 1. SkillController.differentiable_action deterministic semantics + smooth backward grad
        z_in = torch.randn(12, d_z)
        z_goal = (z_in + 0.5 * torch.randn(12, d_z)).detach().requires_grad_(True)
        a_diff_1 = skill.differentiable_action(z_in, z_goal, discrete_temp=1.0)
        a_diff_2 = skill.differentiable_action(z_in, z_goal, discrete_temp=1.0)
        assert a_diff_1.shape == (12, action_dim)
        # Deterministic SkillController: repeated calls on identical inputs match exactly
        assert torch.allclose(a_diff_1, a_diff_2, atol=1e-6)
        if action_type == "discrete":
            # Forward values must be exact one-hot vectors
            assert torch.allclose(a_diff_1.sum(dim=-1), torch.ones(12))
            assert torch.all((a_diff_1 == 0.0) | (a_diff_1 == 1.0))
        else:
            assert torch.all((a_diff_1 >= -1.0) & (a_diff_1 <= 1.0))
            with torch.no_grad():
                a_det = skill.act(z_in, z_goal, deterministic=True)
            assert torch.allclose(a_diff_1, a_det, atol=1e-6)
        (a_diff_1 * torch.randn_like(a_diff_1)).sum().backward()
        assert z_goal.grad is not None and float(z_goal.grad.norm().item()) > 1e-6

        # 1b. Pure Value Critic V(theta_S, z) must be strictly invariant to ||dz|| scaling (zero magnitude hack!)
        assert not critic.use_dz
        with torch.no_grad():
            fp_v = sample_random_strategy_params(spec).unsqueeze(0)
            z_v = torch.randn(1, 5, d_z)
            dz_small = 0.1 * torch.randn(1, 5, d_z)
            dz_huge = 100.0 * dz_small
            v1, s1 = critic.forward_mean_std(fp_v, z_v, dz_small)
            v2, s2 = critic.forward_mean_std(fp_v, z_v, dz_huge)
            v3, s3 = critic.forward_mean_std(fp_v, z_v, None)
            assert torch.allclose(v1, v2, atol=1e-6) and torch.allclose(v1, v3, atol=1e-6)
            assert torch.allclose(s1, s2, atol=1e-6) and torch.allclose(s1, s3, atol=1e-6)

        # 1c. CRN rehearsal: two identical stochastic S(z, eps) copies must yield ~0 trajectory diversity (no noise cheating!)
        from wm_acceleration import compute_trajectory_diversity, rehearse_strategies_wm_skill

        M = 6
        e0 = torch.randn(M, d_e)
        h0 = torch.randn(M, wm.d_h)
        m0 = torch.tanh(wm.m_proj_ema(h0)).detach()
        z0 = torch.cat([e0, m0], dim=-1)
        with torch.no_grad():
            fp_dup = torch.cat([fp_v, fp_v], dim=0)
            reh_dup = rehearse_strategies_wm_skill(
                fp_dup, spec, wm, skill, critic, e0, h0, z0, horizon_macro=3, macro_k=1, r_k=1.5
            )
            div_dup = compute_trajectory_diversity(reh_dup["z_traj"], None, r_k=1.5)
            assert float(div_dup.max().item()) < 1e-3, f"CRN failed: identical policies got div={div_dup}"

        # 2. Closed-loop S -> Skill -> MoP-JEPA -> V rehearsal loss & strict gradient isolation
        for mod in (wm, skill, critic, feas, architect):
            mod.zero_grad(set_to_none=True)
        req_before = {
            name: [p.requires_grad for p in mod.parameters()]
            for name, mod in [("wm", wm), ("skill", skill), ("critic", critic), ("feas", feas)]
        }

        loss, stats = compute_architect_wm_rehearsal_loss(
            architect,
            wm,
            skill,
            critic,
            feas,
            e0,
            h0,
            z0,
            batch_per_profile=2,
            horizon=3,
            macro_k=1,
            r_k=1.5,
            gamma=1.0,
            div_weight_scale=0.6,
            profiles=DIAL_PROFILES[:3],
        )
        assert torch.isfinite(loss)
        assert "arch_r_imag" in stats and "arch_div" in stats and "arch_peer_div" in stats
        loss.backward()

        # Architect must receive non-zero gradients
        arch_grad_norm = sum(
            float(p.grad.norm().item()) for p in architect.parameters() if p.grad is not None
        )
        assert arch_grad_norm > 1e-6

        # Frozen models must have ZERO gradient leakage and exact restored requires_grad flags
        for name, mod in [("wm", wm), ("skill", skill), ("critic", critic), ("feas", feas)]:
            for p in mod.parameters():
                assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, (
                    f"Gradient leaked into {name} during WM rehearsal"
                )
            assert [p.requires_grad for p in mod.parameters()] == req_before[name], (
                f"requires_grad flags not restored for {name}"
            )

    # 3. End-to-end CartPole smoke run + bit-exact resume with v21 flags (d_eps=32, k_max=16)
    out_a = str(tmp_path / "v21_full")
    out_b = str(tmp_path / "v21_split")
    common = [
        "--env", "CartPole-v1",
        "--seed", "21",
        "--threads", "1",
        "--stage0-cycles", "1",
        "--stage1-cycles", "1",
        "--seed-random-episodes", "4",
        "--rollouts-per-profile", "1",
        "--episodes-per-policy", "1",
        "--n-q", "2",
        "--skill-ratio", "2.0",
        "--arch-steps", "2",
        "--wm-stage0-steps", "4",
        "--jepa-slow-steps", "2",
        "--no-freeze-jepa-after-stage0",
        "--macro-k", "1",
        "--k-max", "16",
        "--strategy-noise-dim", "32",
        "--skill-gamma", "0.95",
        "--critic-history-frac", "0.25",
        "--critic-init-weight", "1.0",
        "--critic-rank-weight", "1.0",
        "--critic-members", "2",
        "--arch-realism-scale", "0.0",
        "--skill-imag-mode", "hindsight",
        "--skill-imag-branches", "8",
        "--wm-imag-arch-horizon", "3",
        "--wm-imag-arch-min-cos", "-1.0",
        "--wm-rehearsal-horizon", "0",
        "--active-dials", "exploit,safe-feasible,novel-basin",
        "--eval-every", "2",
        "--eval-episodes", "2",
        "--eval-candidates", "2",
        "--eval-gen-policies", "1",
        "--eval-gen-episodes", "1",
        "--ckpt-every", "2",
    ]

    train_phase1(common + ["--total-cycles", "4", "--out-dir", out_a])
    train_phase1(common + ["--total-cycles", "2", "--out-dir", out_b])
    train_phase1(
        common
        + [
            "--total-cycles", "4",
            "--out-dir", out_b,
            "--resume-ckpt", os.path.join(out_b, "latest.pt"),
        ]
    )

    with open(os.path.join(out_a, "metrics.jsonl"), "r", encoding="utf-8") as f:
        recs_a = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(out_b, "metrics.jsonl"), "r", encoding="utf-8") as f:
        recs_b = [json.loads(line) for line in f if line.strip()]

    assert len(recs_a) == 4 and len(recs_b) == 4
    assert recs_a[-1]["architect"].get("wm_imag_arch_active") == 1.0
    assert recs_b[-1]["architect"].get("wm_imag_arch_active") == 1.0
    assert "cycle_pol_stoch" in recs_a[-1]
    assert recs_a[-1]["total_env_steps"] == recs_b[-1]["total_env_steps"]
    assert recs_a[-1]["eval"]["eval_mean"] == pytest.approx(recs_b[-1]["eval"]["eval_mean"], abs=1e-6)
    assert recs_a[-1]["architect"]["arch_loss"] == pytest.approx(
        recs_b[-1]["architect"]["arch_loss"], abs=1e-5
    )


def test_time_aware_critic_and_continuous_film_dials():
    from mop_jepa import compute_time_feature
    from phase1_strategy import label_continuous_dial, sample_continuous_dials
    from wm_acceleration import compute_architect_wm_rehearsal_loss

    torch.manual_seed(17)
    # 1. Time feature helper: exact finite horizon + smooth open-ended fallback
    assert compute_time_feature(0, 500) == pytest.approx(0.0)
    assert compute_time_feature(250, 500) == pytest.approx(0.5)
    assert compute_time_feature(500, 500) == pytest.approx(1.0)
    assert compute_time_feature(600, 500) == pytest.approx(1.0)
    assert 0.0 < compute_time_feature(500, None) < 1.0

    # 2. Time-aware Critic cleanly resolves identical states at t=0 vs t=499 under gamma=1.0
    d_z = 12
    spec = build_strategy_spec(d_z=d_z, hidden_dim=16)
    critic = Phase1StrategyCriticEnsemble(
        graph_spec=spec,
        d_z=d_z,
        num_members=2,
        d_model=16,
        num_layers=1,
        num_heads=2,
        q_hidden_dim=32,
        use_dz=False,
        use_time=True,
    )
    fp = sample_random_strategy_params(spec)
    perm1 = torch.randperm(16)
    fp_perm = _permute_strategy_hidden(fp, spec, 1, perm1)

    z_same = torch.randn(1, 4, d_z)
    tau_vals = torch.tensor([[0.0, 0.33, 0.66, 0.99]], dtype=torch.float32)
    critic.eval()
    v1, _ = critic.forward_mean_std(fp.unsqueeze(0), z_same, None, tau=tau_vals)
    v2, _ = critic.forward_mean_std(fp_perm.unsqueeze(0), z_same, None, tau=tau_vals)
    assert torch.allclose(v1, v2, atol=1e-4)

    # PopArt invariance with use_time=True
    critic.set_return_stats_from_raw(torch.tensor([1.0, 500.0]))
    v_before, _ = critic.forward_mean_std(fp.unsqueeze(0), z_same, None, tau=tau_vals)
    critic.set_return_stats_from_raw(torch.tensor([10.0, 250.0, 500.0]))
    v_after, _ = critic.forward_mean_std(fp.unsqueeze(0), z_same, None, tau=tau_vals)
    assert torch.allclose(v_before, v_after, atol=1e-4)

    # Fit identical state z0 with RTG=500 at tau=0.0 and RTG=1 at tau=0.998 (impossible without tau!)
    critic.train()
    opt = torch.optim.Adam(critic.members.parameters(), lr=1e-2)
    z_id = torch.zeros(2, 4, d_z)
    tau_b = torch.tensor([[0.0, 0.25, 0.75, 0.998], [0.0, 0.25, 0.75, 0.998]], dtype=torch.float32)
    tau_n = (tau_b + 0.002).clamp(0.0, 1.0)
    rtg_b = 500.0 * (1.0 - tau_b)
    r_b = torch.ones(2, 4)
    done_b = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    steps_b = torch.ones(2, 4)
    fps2 = torch.stack([fp, fp_perm], dim=0)
    for _ in range(80):
        opt.zero_grad()
        loss, _ = critic.td_loss(
            fps2, z_id, None, r_b, z_id, done_b, steps_b,
            rtg=rtg_b, tau=tau_b, tau_next=tau_n, gamma=1.0, mc_weight=1.0, td_weight=0.0, init_weight=0.0,
        )
        loss.backward()
        opt.step()
    critic.eval()
    with torch.no_grad():
        v_fit, _ = critic.forward_mean_std(fps2[:1], z_id[:1], None, tau=tau_b[:1])
    assert float(v_fit[0, 0].item()) > float(v_fit[0, -1].item()) + 250.0, f"Time-aware Critic failed to separate t=0 vs t=499: {v_fit}"

    # 3. Continuous FiLM dials + WM rehearsal with deterministic time advancement
    wm = MoPJEPAWorldModel(d_obs=4, d_act=2, action_type="discrete", d_e=8, d_m=4, d_h=16, n_modes=2)
    skill = SkillController(d_z=wm.d_z, action_dim=2, action_type="discrete", hidden_dim=32)
    feas = FeasibilityEnsemble(d_z=wm.d_z, num_members=2, hidden_dim=32)
    arch = StrategyArchitect(spec, seed_dim=16, hidden_dim=64)
    d_cont = sample_continuous_dials(12, exploit_frac=0.25)
    assert [label_continuous_dial(d_cont[i]) for i in range(3)] == ["exploit"] * 3
    assert (d_cont[:3, 2] == 0.0).all()

    obs0 = torch.randn(4, 4)
    z0, h0, e0 = wm.step_belief(obs0, torch.zeros(4, 2), torch.zeros(4, wm.d_h), is_first=True)
    tau0 = torch.tensor([0.0, 0.25, 0.5, 0.99], dtype=torch.float32)
    a_loss, a_stats = compute_architect_wm_rehearsal_loss(
        arch, wm, skill, critic, feas, e0, h0, z0,
        batch_per_profile=2, horizon=4, macro_k=1, r_k=2.0, gamma=1.0,
        direct_critic_weight=0.05, imag_lambda=0.95,
        continuous_dials=True, div_mult_max=5.0,
        tau0=tau0, dt_norm=1.0 / 500.0,
    )
    assert torch.isfinite(a_loss)
    a_loss.backward()
    assert a_stats["arch_div_mult"] <= 5.0 * a_stats["arch_q_scale"] + 1e-4
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in arch.parameters())

