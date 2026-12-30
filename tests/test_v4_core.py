"""Comprehensive unit test suite for Strategy Critic v4.0.

Verifies:
  1. Decoder-free MoP-JEPA WorldModel: 64-d continuous LayerNorm encoder, full EMA belief frontend
     (enc_ema, gru_ema, m_proj_ema keeping m_t drift near zero), detached a_t in imagine_step GRU,
     CNN encoder swappability, TC-SVReg anti-collapse & dimension invariance, finite WM gradients.
  2. Stochastic StrategyGraph + DreamerV3 Imagined REINFORCE & FoG toggle + vector beta_unc.
  3. Brief-conditioned Surgical Sparse StrategyArchitect: bit-exact edit_mask (including b_new & log_std),
     permutation-equivariant peer_G selection, and strict zero-Adam guard in architect_only mode.
  4. Calibrated StrategyReturnPrior + Bayesian Thompson batch allocation + TopKArchive staleness decay.
  5. Strictly seed-free parallel NumPy-IPC rollout workers (zero seed passed to env.reset()).
  6. Bit-exact --ckpt-every / --resume-ckpt parity across adam_only and architect_only.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from envs_stoch import EpisodeRecord, StratifiedEpisodeBuffer, build_episode_record, make_stoch_env
from rollout_workers import ParallelRolloutPool, run_single_episode
from strategy_architect import StrategyArchitect
from strategy_critic import (
    PriorReplayBuffer,
    StrategyReturnPrior,
    ValueEnsembleCritic,
    compute_imagination_objective,
    thompson_allocate_batch,
)
from strategy_graph import StrategyGraph
import train_graph
from train_graph import ArchiveEntry, TopKArchive, build_parser, run_training
from world_motor import WorldModel, compute_world_model_loss, tc_svreg_loss


def _dummy_ep(ep_return: float, ep_len: int = 4, policy_id: int = 1) -> EpisodeRecord:
    obs = [np.zeros(8, dtype=np.float32) for _ in range(ep_len + 1)]
    act = [np.zeros(2, dtype=np.float32) for _ in range(ep_len)]
    rew = [0.0] * (ep_len - 1) + [float(ep_return)]
    cont = [1.0] * (ep_len - 1) + [0.0]
    return build_episode_record(obs, act, rew, cont, policy_id=policy_id, terminated=True)


def test_v4_mop_jepa_ema_detached_gru_and_cnn_hook():
    torch.manual_seed(401)
    wm = WorldModel(d_obs=8, d_act=2, d_e=64, d_m=16, d_h=64, n_modes=4)
    assert not hasattr(wm, "obs_dec"), "WorldModel must remain strictly decoder-free"
    wm.hard_sync_ema()

    # 1. Detached action port at imagine_step GRU: zero out mode_preds -> dm_next/da must be identically 0
    saved_ws = [h[-1].weight.detach().clone() for h in wm.mode_preds]
    with torch.no_grad():
        for h in wm.mode_preds:
            h[-1].weight.zero_()
    e0 = torch.randn(4, 64)
    h0 = torch.randn(4, 64)
    a0 = torch.randn(4, 2, requires_grad=True)
    e1, h1, z1, r1, c1 = wm.imagine_step(e0, h0, a0, deterministic_mode=True)
    assert e1.shape == (4, 64) and z1.shape == (4, 80) and r1.shape == (4,) and c1.shape == (4,)
    g_m = torch.autograd.grad(z1[:, 64:].sum(), a0, allow_unused=True)[0]
    assert g_m is None or float(g_m.abs().max().item()) == 0.0, "Action leaked directly through GRU into m_next!"

    # Restore mode_preds -> physics gradient flows cleanly through e_next
    with torch.no_grad():
        for h, w in zip(wm.mode_preds, saved_ws):
            h[-1].weight.copy_(w)
    a1 = torch.randn(4, 2, requires_grad=True)
    e1b, _, z1b, _, _ = wm.imagine_step(e0, h0, a1, deterministic_mode=True)
    (e1b * torch.arange(64, dtype=e1b.dtype)).sum().backward()
    assert a1.grad is not None and float(a1.grad.abs().max().item()) > 1e-6

    # 2. TC-SVReg strongly penalizes collapsed e_seq and stays low on full-rank dynamic sequences
    e_bad = torch.randn(4, 16, 1).expand(4, 16, 64) * 0.1
    e_good = torch.randn(8, 16, 64) * 1.2
    assert float(tc_svreg_loss(e_bad).item()) > float(tc_svreg_loss(e_good).item()) + 0.5

    # 3. Full EMA belief stability + gradient flow to all WM submodules
    buf = StratifiedEpisodeBuffer(max_episodes=16, seed=7)
    for pid in range(4):
        obs = [np.random.randn(8).astype(np.float32) for _ in range(17)]
        act = [np.random.uniform(-1, 1, size=2).astype(np.float32) for _ in range(16)]
        rew = [0.5] * 15 + [-100.0 if pid % 2 == 0 else 100.0]
        cont = [1.0] * 15 + [0.0]
        buf.add_episode(build_episode_record(obs, act, rew, cont, policy_id=pid, terminated=True))
    batch = buf.sample_sequences(4, 12, device="cpu", gamma=0.99)
    with torch.no_grad():
        _, _, _, m_before = wm.encode_sequence(batch.obs, batch.act, batch.is_first, use_ema=True)
    opt = torch.optim.Adam(wm.trainable_parameters(), lr=1e-3)
    for _ in range(10):
        opt.zero_grad()
        lw, _ = compute_world_model_loss(wm, batch, train_horizon=3)
        assert torch.isfinite(lw)
        lw.backward()
        opt.step()
        wm.sync_ema(tau=0.995)
    with torch.no_grad():
        _, _, _, m_after = wm.encode_sequence(batch.obs, batch.act, batch.is_first, use_ema=True)
    m_cos = float(F.cosine_similarity(m_before.reshape(-1, 16), m_after.reshape(-1, 16), dim=-1).mean().item())
    assert m_cos > 0.98, f"EMA belief m_t drifted too fast: m_cos={m_cos:.4f}"

    # 4. Swappable CNN observation encoder hook
    class _TinyCNN(nn.Module):
        def __init__(self, d_e: int = 32):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2), nn.SiLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.proj = nn.Sequential(nn.Linear(8, d_e), nn.LayerNorm(d_e))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig = x.shape[:-3]
            y = self.proj(self.conv(x.reshape(-1, *x.shape[-3:])))
            return y.reshape(*orig, -1)

    wm_cnn = WorldModel(d_obs=0, d_act=2, d_e=32, d_m=8, d_h=32, n_modes=2, obs_encoder=_TinyCNN(32))
    img = torch.randn(2, 3, 16, 16)
    e_img = wm_cnn.encode_obs(img, use_ema=True)
    assert e_img.shape == (2, 32) and torch.isfinite(e_img).all()


def test_v4_reinforce_fog_and_vector_beta_unc():
    torch.manual_seed(402)
    wm = WorldModel(d_obs=8, d_act=2, d_e=32, d_m=16, d_h=64, n_modes=4)
    critic = ValueEnsembleCritic(wm.d_z, d_hid=64, n_ens=5)
    for mode in ("reinforce", "fog"):
        g = StrategyGraph.random_init(3, 16, wm.d_z, 2, top_k=4)
        g.U.requires_grad_(True)
        g.log_std.requires_grad_(True)
        e_s = torch.randn(3, 4, 32)
        h_s = torch.randn(3, 4, 64)
        z_s = torch.randn(3, 4, 48)
        p_s, s_s = torch.zeros(3, 4, 16), torch.zeros(3, 4, 16)
        betas = torch.tensor([-0.5, 0.0, 0.5])
        obj, _, m = compute_imagination_objective(
            wm, critic, g, e_s, h_s, z_s, p_s, s_s, horizon=4, beta_unc=betas, actor_grad=mode,
        )
        obj.sum().backward()
        assert g.U.grad is not None and float(g.U.grad.abs().sum().item()) > 0.0
        assert m["j_imag_vec"].shape == (3,) and m["j_std_vec"].shape == (3,)


def test_v4_edit_mask_bit_exact_brief_and_peer_equivariance():
    torch.manual_seed(403)
    g = StrategyGraph.random_init(2, 16, 48, 2, top_k=4)
    peer = StrategyGraph.random_init(2, 16, 48, 2, top_k=4)
    arch = StrategyArchitect(48, 2, 16, k_ctx=8, k_edit=2)
    fr = torch.randn(2, 6, 48 + 2 + 2)
    mk = torch.ones(2, 6)
    g1, _, _, _, em = arch.forward_stochastic(g, fr, mk, peer_G=peer, brief=torch.tensor([[1.0], [1.0]]), deterministic=True)
    g2, _, _, _, _ = arch.forward_stochastic(g, fr, mk, peer_G=peer, brief=torch.tensor([[-1.0], [-1.0]]), deterministic=True)
    untouched = em < 0.5
    assert torch.allclose(g1.b[untouched], g.b[untouched], atol=0.0)
    assert torch.allclose(g1.U[untouched], g.U[untouched], atol=0.0)
    assert torch.allclose(g1.log_std[untouched], g.log_std[untouched], atol=0.0)
    assert not torch.allclose(g1.U, g2.U)

    # Permutation equivariance of peer_G slot selection
    perm = torch.randperm(16)
    peer_perm = peer.permute_slots(perm)
    g3, _, _, _, _ = arch.forward_stochastic(g, fr, mk, peer_G=peer_perm, brief=torch.tensor([[1.0], [1.0]]), deterministic=True)
    assert torch.allclose(g1.U, g3.U, atol=1e-5)


def test_v4_thompson_allocation_and_archive_staleness():
    prior = StrategyReturnPrior()
    feats = torch.randn(12, StrategyReturnPrior.FEAT_DIM)
    mu0, var0 = prior.predict_prior(feats)
    assert float(var0.min().item()) >= 1.0
    picks = thompson_allocate_batch(
        mu0.numpy(), var0.numpy(), np.zeros(12), np.zeros(12), budget=24, rng=np.random.default_rng(0)
    )
    assert len(picks) == 24 and len(set(picks)) >= 4

    # Staleness decay prevents stale n=4 ghost from blocking fresh n=3
    arch = TopKArchive(max_size=6, n_min_crown=4, eval_window=8, age_decay=0.85)
    gs = [StrategyGraph.random_init(1, 8, 16, 2, top_k=4, edge_rank=4, node_mlp_rank=4, d_s=4) for _ in range(3)]
    e1 = ArchiveEntry(1, gs[0], "adam", iteration=5, last_eval_iter=5)
    for _ in range(4):
        e1.record_episode(_dummy_ep(-75.0, policy_id=1), iteration=5)
    e2 = ArchiveEntry(2, gs[1], "adam", iteration=19, last_eval_iter=19)
    for _ in range(3):
        e2.record_episode(_dummy_ep(-65.0, policy_id=2), iteration=19)
    e3 = ArchiveEntry(3, gs[2], "t0_rand", iteration=19, last_eval_iter=19)
    e3.record_episode(_dummy_ep(-65.0, policy_id=3), iteration=19)
    for e in (e1, e2, e3):
        arch.upsert(e)
    assert arch.best(cur_iter=20, mu_buf=-150.0).policy_id == 2
    assert arch.shrunk_mean(e2, 20, -150.0) > arch.shrunk_mean(e3, 20, -150.0)
    arch2 = TopKArchive()
    arch2.load_state_dict(arch.state_dict())
    assert arch2.best(cur_iter=20, mu_buf=-150.0).policy_id == 2


def test_v4_parallel_workers_seed_free():
    env_cfg = dict(env_name="LunarLanderContinuous-v3", enable_wind=True, wind_power=15.0, turbulence_power=1.5, max_episode_steps=20)
    wm_cfg = dict(d_obs=8, d_act=2, d_e=32, d_m=16, d_h=64, n_modes=4)
    wm = WorldModel(**wm_cfg)
    gs = [StrategyGraph.random_init(1, 16, wm.d_z, 2, top_k=4) for _ in range(4)]

    # Direct zero-seed guard on run_single_episode(seed=None)
    seeded = []

    class _NoSeedEnv(gym.Wrapper):
        def reset(self, *args, **kwargs):
            if args or ("seed" in kwargs and kwargs["seed"] is not None):
                seeded.append((args, dict(kwargs)))
            return self.env.reset(*args, **kwargs)

    env = _NoSeedEnv(make_stoch_env(**env_cfg))
    try:
        ep, _, _ = run_single_episode(env, wm, gs[0], policy_id=1, iteration=1, deterministic=False, seed=None)
        assert not seeded and ep.seed == -1 and ep.ep_len > 0
    finally:
        env.close()

    pool = ParallelRolloutPool(env_cfg, wm_cfg, num_workers=2, base_seed=0)
    try:
        res = pool.rollout_batch(wm, gs, [1, 2, 3, 4], iteration=1, deterministic=False)
        assert len(res) == 4
        assert all(ep.seed == -1 and ep.ep_len > 0 for ep, _, _ in res)
    finally:
        pool.close()


def test_v4_ckpt_resume_parity_and_architect_zero_adam_guard(tmp_path, monkeypatch):
    parser = build_parser()
    common = [
        "--env", "LunarLanderContinuous-v3",
        "--max-episode-steps", "20",
        "--m-max", "16", "--top-k", "4", "--edge-rank", "4", "--node-mlp-rank", "4", "--d-s", "4",
        "--d-e", "16", "--d-m", "8", "--d-h", "32", "--n-modes", "2",
        "--rew-bins", "41", "--val-bins", "41", "--wm-train-horizon", "2",
        "--d-c", "32", "--n-ens", "3",
        "--cold-start-episodes", "4", "--wm-warmup-steps", "2", "--critic-warmup-steps", "2",
        "--wm-steps", "2", "--wm-batch-size", "4", "--wm-seq-len", "12",
        "--critic-steps", "2", "--critic-batch-size", "4", "--critic-seq-len", "12",
        "--n-opt", "2", "--m-start", "4", "--pool-m-start", "4", "--imag-horizon", "4",
        "--pool-size", "8", "--episodes-per-iter", "6", "--num-workers", "1",
        "--arch-j-steps", "2", "--prior-steps", "4", "--prior-batch-size", "8",
        "--eval-every", "0", "--eval-step-milestones", "",
        "--seed", "40", "--device", "cpu",
    ]

    # 1. Bit-exact checkpoint/resume parity in adam_only
    ref = run_training(parser.parse_args(common + ["--mode", "adam_only", "--iterations", "2"]))
    ckpt = str(tmp_path / "v4_adam_parity.pt")
    run_training(parser.parse_args(common + ["--mode", "adam_only", "--iterations", "1", "--ckpt-every", "1", "--save-ckpt", ckpt]))
    resumed = run_training(parser.parse_args(common + ["--mode", "adam_only", "--iterations", "2", "--resume-ckpt", ckpt, "--save-ckpt", ckpt]))
    for k in ("env_steps", "elite_return", "uniq_tested", "t0_picks", "sigma_cal", "l_dyn", "l_v"):
        assert resumed["history"][1][k] == ref["history"][1][k], f"v4 adam_only resume mismatch on {k}"

    # 2. Strict zero-Adam guard + resume parity in architect_only
    def _forbid_adam(*args, **kwargs):
        raise AssertionError("Post-generation Adam must NEVER run in architect_only mode!")

    monkeypatch.setattr(train_graph, "optimize_graphs_adam", _forbid_adam)
    ref_a = run_training(parser.parse_args(common + ["--mode", "architect_only", "--iterations", "2"]))
    ckpt_a = str(tmp_path / "v4_arch_parity.pt")
    run_training(parser.parse_args(common + ["--mode", "architect_only", "--iterations", "1", "--ckpt-every", "1", "--save-ckpt", ckpt_a]))
    res_a = run_training(parser.parse_args(common + ["--mode", "architect_only", "--iterations", "2", "--resume-ckpt", ckpt_a, "--save-ckpt", ckpt_a]))
    for k in ("env_steps", "elite_return", "uniq_tested", "t0_picks", "sigma_cal", "l_dyn", "l_v"):
        assert res_a["history"][1][k] == ref_a["history"][1][k], f"v4 architect_only resume mismatch on {k}"
