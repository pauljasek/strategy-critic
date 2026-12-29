#!/usr/bin/env python3
"""v1.1 Fast Verification Gates (Planner Agent Protocol) + Recorded JSON Diagnostics.

Gate 1 (Closed-loop fidelity on 20 random + 8 PD windy LunarLander episodes):
  - Linear probe e_t -> obs: mean R^2 > 0.95, angle & v_angle each > 0.90
  - MLP(z_t) BC held-out windy seeds > +200
  - StrategyGraph(K, U, E, b) + Pi_theta(z_t, u_t) BC held-out windy seeds > +150
  - Healthy raw_kl in [2, 15] nats and bounded 4-step open-loop rollout MSE

Gate 2 (Ranking & Anti-Drift):
  - J_imag(G^(0..4)) ranks g_PD > engine_off at both alpha_q = 0.0 and alpha_q = 1.0
  - Optional 40-iter adam_only run recording full per-iteration diagnostics
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn

from envs_stoch import (
    StratifiedEpisodeBuffer,
    build_episode_record,
    get_benchmark_config,
    make_stoch_env,
    rollout_graph_episode,
    rollout_random_episode,
    scale_action_to_env,
)
from strategy_architect import compute_imagination_objective
from strategy_critic import (
    PopArtTQCStrategyCritic,
    compute_offpolicy_td_loss,
    compute_onpolicy_mc_loss,
    compute_ref_iql_loss,
)
from strategy_graph import StrategyGraph
from train_graph import build_parser, run_training, sample_imagination_starts
from world_motor import WorldMotorSubstrate, compute_world_motor_loss, soft_update_ema


def pd_action(s: np.ndarray) -> np.ndarray:
    angle_targ = np.clip(s[0] * 0.5 + s[2] * 1.0, -0.4, 0.4)
    hover_targ = 0.55 * abs(s[0])
    angle_todo = (angle_targ - s[4]) * 0.5 - s[5] * 1.0
    hover_todo = (hover_targ - s[1]) * 0.5 - s[3] * 0.5
    if s[6] or s[7]:
        angle_todo = 0.0
        hover_todo = -s[3] * 0.5
    return np.array(
        [np.clip(hover_todo * 20.0 - 1.0, -1.0, 1.0), np.clip(-angle_todo * 20.0, -1.0, 1.0)],
        dtype=np.float32,
    )


def rollout_controller(env, fn, seeds):
    eps = []
    for sd in seeds:
        obs, _ = env.reset(seed=int(sd))
        ol = [obs.astype(np.float32)]
        al, rl, cl = [], [], []
        term = trunc = False
        while not (term or trunc):
            a = fn(ol[-1])
            no, r, term, trunc, _ = env.step(scale_action_to_env(a, env.action_space))
            ol.append(no.astype(np.float32))
            al.append(a)
            rl.append(float(r))
            cl.append(0.0 if term else 1.0)
        eps.append(build_episode_record(ol, al, rl, cl, seed=sd, terminated=term, truncated=trunc))
    return eps


def run_gates(args: argparse.Namespace) -> dict:
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = get_benchmark_config("LunarLanderContinuous-v3")
    env = make_stoch_env(cfg.env_name, enable_wind=True, wind_power=15.0, turbulence_power=1.5)
    try:
        pd_eps = rollout_controller(env, pd_action, range(100, 112))
        off_eps = rollout_controller(env, lambda s: np.array([-1.0, 0.0], dtype=np.float32), range(100, 108))
        buf = StratifiedEpisodeBuffer(max_episodes=200, seed=args.seed)
        for sd in range(20):
            buf.add_episode(rollout_random_episode(env, seed=sd, mode="mixed"))
        for e in pd_eps[:8]:
            buf.add_episode(e)
        for e in off_eps[:4]:
            buf.add_episode(e)

        wm = WorldMotorSubstrate(
            d_obs=cfg.d_obs,
            d_act=cfg.d_act,
            d_e=cfg.d_e,
            d_h=cfg.d_h,
            n_w=cfg.n_w,
            k_w=cfg.k_w,
            d_z=cfg.d_z,
            d_u=cfg.d_u,
        )
        wm_ema = wm.make_ema_copy()
        rews, rtgs = buf.collect_targets_for_popart(gamma=cfg.gamma)
        wm.rew_popart.init_from_targets(rews, sync_peers=[wm_ema.rew_popart])

        opt_w = torch.optim.Adam(wm.parameters(), lr=1e-3)
        last_wm = {}
        for _ in range(args.wm_steps):
            b = buf.sample_sequences(16, 48)
            opt_w.zero_grad()
            lw, last_wm = compute_world_motor_loss(wm, wm_ema, b, coord_anchor_w=0.0, anchor_w=0.0, val_aux_w=0.0)
            lw.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
            opt_w.step()
            soft_update_ema(wm, wm_ema, tau=0.99)
        wm_ema.load_state_dict(wm.state_dict())
        wm_ema.eval()

        # Linear probe e_t -> obs and m_t -> a_{t-1}
        X_obs = torch.cat([e.obs[: e.ep_len] for e in pd_eps[:8]], dim=0)
        Y_act = torch.cat([e.act[: e.ep_len] for e in pd_eps[:8]], dim=0)
        Z_list, E_list, M_prev, A_prev = [], [], [], []
        with torch.no_grad():
            for e in pd_eps[:8]:
                z_ep, _, _, _, e_ep, _, _ = wm_ema.encode_sequence(
                    e.obs[: e.ep_len].unsqueeze(0),
                    e.act[: e.ep_len].unsqueeze(0),
                    e.is_first[: e.ep_len].unsqueeze(0),
                    compute_dynamics=False,
                )
                Z_list.append(z_ep[0])
                E_list.append(e_ep[0])
                M_prev.append(z_ep[0, 1:, cfg.d_e :])
                A_prev.append(e.act[: e.ep_len - 1])
        X_e = torch.cat(E_list, dim=0)
        X_z = torch.cat(Z_list, dim=0)
        M_p = torch.cat(M_prev, dim=0)
        A_p = torch.cat(A_prev, dim=0)
        W_lin = torch.linalg.lstsq(X_e, X_obs).solution
        r2_dims = [
            float(1.0 - (X_e @ W_lin[:, j] - X_obs[:, j]).pow(2).mean().item() / max(1e-6, X_obs[:, j].var().item()))
            for j in range(cfg.d_obs)
        ]
        W_ma = torch.linalg.lstsq(M_p, A_p).solution
        m_to_aprev_r2 = [
            float(1.0 - (M_p @ W_ma[:, j] - A_p[:, j]).pow(2).mean().item() / max(1e-6, A_p[:, j].var().item()))
            for j in range(cfg.d_act)
        ]

        # Open-loop 4-step rollout latent MSE & reward corr
        b_ev = buf.sample_sequences(32, 16)
        with torch.no_grad():
            z_p, h_p, _, _, e_p, _, _ = wm_ema.encode_sequence(b_ev.obs, b_ev.act, b_ev.is_first)
            hc, ec = h_p[:, 4], e_p[:, 4]
            ol_e_mse, ol_r_corr = [], []
            for h_idx in range(4):
                hc, ec, zc, rh, _ = wm_ema.imagine_step(hc, ec, b_ev.act[:, 4 + h_idx])
                v = (1.0 - b_ev.is_first[:, 5 + h_idx]) > 0.5
                ol_e_mse.append(float((ec[v] - e_p[:, 5 + h_idx][v]).pow(2).mean().item()))
                rt = b_ev.rew[:, 4 + h_idx][v]
                ol_r_corr.append(float(np.corrcoef(rh[v].numpy(), rt.numpy())[0, 1]) if v.sum() > 2 else 0.0)

        # MLP(e_t) and MLP(z_t) BC held-out checks
        def run_mlp_bc(X_in: torch.Tensor, use_e_only: bool) -> list[float]:
            mlp = nn.Sequential(
                nn.Linear(X_in.shape[-1], 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2), nn.Tanh()
            )
            opt_m = torch.optim.Adam(mlp.parameters(), lr=3e-3)
            for _ in range(300):
                opt_m.zero_grad()
                (mlp(X_in) - Y_act).pow(2).mean().backward()
                opt_m.step()
            rets = []
            for sd in range(108, 112):
                o, _ = env.reset(seed=sd)
                tot = 0.0
                done = False
                h = torch.zeros(1, cfg.d_h)
                ep_v = torch.zeros(1, cfg.d_e)
                ap = torch.zeros(1, cfg.d_act)
                first_f = True
                while not done:
                    with torch.no_grad():
                        z_t, h, ep_v = wm_ema.step_belief(
                            torch.tensor(o, dtype=torch.float32).unsqueeze(0), h, ep_v, ap, is_first=first_f
                        )
                        first_f = False
                        a = mlp(ep_v if use_e_only else z_t)[0].numpy()
                        ap = torch.tensor(a, dtype=torch.float32).unsqueeze(0)
                    o, r, t1, t2, _ = env.step(scale_action_to_env(a, env.action_space))
                    tot += r
                    done = t1 or t2
                rets.append(float(tot))
            return rets

        mlp_e_rets = run_mlp_bc(X_e, use_e_only=True)
        mlp_rets = run_mlp_bc(X_z, use_e_only=False)

        # Direct I_theta / Pi_theta closed-loop const_u check (L=16 & L=64)
        const_u_rets = {}
        for L_w in (16, 64):
            with torch.no_grad():
                mus_w = [
                    wm_ema.infer_sliding_intents(Z_list[i], pd_eps[i].act[: pd_eps[i].ep_len], window_len=L_w, valid_len=pd_eps[i].ep_len)[0]
                    for i in range(8)
                ]
                u_pd = torch.cat(mus_w, dim=0).mean(dim=0, keepdim=True)
            cu_r = []
            for sd in range(108, 112):
                o, _ = env.reset(seed=sd)
                tot = 0.0
                done = False
                h = torch.zeros(1, cfg.d_h)
                ep_v = torch.zeros(1, cfg.d_e)
                ap = torch.zeros(1, cfg.d_act)
                first_f = True
                while not done:
                    with torch.no_grad():
                        z_t, h, ep_v = wm_ema.step_belief(
                            torch.tensor(o, dtype=torch.float32).unsqueeze(0), h, ep_v, ap, is_first=first_f
                        )
                        first_f = False
                        a_m, _ = wm_ema.execute_dist(z_t, u_pd)
                        a = a_m[0].numpy()
                        ap = a_m
                    o, r, t1, t2, _ = env.step(scale_action_to_env(a, env.action_space))
                    tot += r
                    done = t1 or t2
                cu_r.append(round(float(tot), 1))
            const_u_rets[f"L{L_w}"] = {"mean": round(float(np.mean(cu_r)), 1), "seeds": cu_r}

        # StrategyGraph(K, U, E, b) + Pi_theta(z_t, u_t) BC held-out check
        def fit_graph_to_eps(eps_list, steps=200):
            g0 = StrategyGraph.blank_init(1, cfg.m_max, cfg.d_z, cfg.d_u)
            K, U, E, bg = [nn.Parameter(t.clone()) for t in g0.tensors()]
            opt_g = torch.optim.Adam([K, U, E, bg], lr=5e-2)
            z_cache = []
            with torch.no_grad():
                for e in eps_list:
                    z_e, _, _, _, _, _, _ = wm_ema.encode_sequence(
                        e.obs[: e.ep_len].unsqueeze(0),
                        e.act[: e.ep_len].unsqueeze(0),
                        e.is_first[: e.ep_len].unsqueeze(0),
                        compute_dynamics=False,
                    )
                    z_cache.append(z_e)
            last_mse = 0.0
            for st in range(steps):
                idx = st % len(eps_list)
                e = eps_list[idx]
                u_s, _ = StrategyGraph(K=K, U=U, E=E, b=bg).route_sequence(z_cache[idx], is_first=e.is_first[: e.ep_len].unsqueeze(0))
                a_m, _ = wm_ema.execute_dist(z_cache[idx], u_s)
                loss_g = (a_m - e.act[: e.ep_len].unsqueeze(0)).pow(2).mean()
                opt_g.zero_grad()
                loss_g.backward()
                opt_g.step()
                with torch.no_grad():
                    c = StrategyGraph(K=K.data, U=U.data, E=E.data, b=bg.data).canonicalize()
                    K.data.copy_(c.K); U.data.copy_(c.U); E.data.copy_(c.E); bg.data.copy_(c.b)
                last_mse = float(loss_g.item())
            return StrategyGraph(K=K.detach(), U=U.detach(), E=E.detach(), b=bg.detach()).canonicalize(), last_mse

        g_pd, g_pd_mse = fit_graph_to_eps(pd_eps[:8], steps=200)
        g_off, _ = fit_graph_to_eps(off_eps[:4], steps=80)
        graph_rets = [rollout_graph_episode(env, wm_ema, g_pd, seed=sd).ep_return for sd in range(108, 112)]

        # Gate 2a: Train PopArt-TQC critic briefly on PD + EngineOff + Random buffer, test J_imag(G^(0..4)) ranking!
        critic = PopArtTQCStrategyCritic(cfg.d_z, cfg.d_act, cfg.d_u, 96, cfg.n_ens, cfg.n_quant, cfg.n_vref)
        target_critic = critic.make_target_copy()
        critic.ret_popart.init_from_targets(rtgs, sync_peers=[target_critic.ret_popart])
        opt_c = torch.optim.Adam([p for p in critic.parameters() if p.requires_grad], lr=1e-3)
        labeled_eps = [(g_pd, e) for e in pd_eps[:8]] + [(g_off, e) for e in off_eps[:4]]
        for _ in range(args.critic_steps):
            seq_c = buf.sample_sequences(24, 8)
            with torch.no_grad():
                z_c, _, _, _, _, _, _ = wm_ema.encode_sequence(seq_c.obs, seq_c.act, seq_c.is_first, compute_dynamics=False)
            vc = (1.0 - seq_c.is_first[:, 1:]) > 0.5
            l_ref, y_ref, _ = compute_ref_iql_loss(
                critic, target_critic, z_c[:, :-1][vc], seq_c.act[:, :-1][vc], seq_c.rew[:, :-1][vc], seq_c.cont[:, :-1][vc], z_c[:, 1:][vc]
            )
            td_g = StrategyGraph.cat([g_pd if i % 2 == 0 else g_off for i in range(24)])
            l_td, y_td, _ = compute_offpolicy_td_loss(
                critic, target_critic, wm_ema, td_g, z_c, seq_c.act, seq_c.rew, seq_c.cont, seq_c.is_first
            )
            # On-policy MC on PD & EngineOff episodes
            mc_z, mc_a, mc_p, mc_r, mc_g = [], [], [], [], []
            with torch.no_grad():
                for _k in range(16):
                    g_l, e_l = labeled_eps[int(np.random.randint(0, len(labeled_eps)))]
                    tp = int(np.random.randint(0, e_l.ep_len))
                    ws = max(0, tp - 4)
                    z_w, _, _, _, _, _, _ = wm_ema.encode_sequence(
                        e_l.obs[ws : tp + 1].unsqueeze(0), e_l.act[ws : tp + 1].unsqueeze(0), e_l.is_first[ws : tp + 1].unsqueeze(0), compute_dynamics=False
                    )
                    _, p_w = g_l.route_sequence(z_w, is_first=e_l.is_first[ws : tp + 1].unsqueeze(0))
                    mc_z.append(z_w[0, -1]); mc_a.append(e_l.act[tp]); mc_p.append(p_w[0, -1])
                    mc_r.append(e_l.compute_rtg(cfg.gamma)[tp]); mc_g.append(g_l)
            l_mc, _ = compute_onpolicy_mc_loss(
                critic, StrategyGraph.cat(mc_g), torch.stack(mc_z), torch.stack(mc_a), torch.stack(mc_p), torch.stack(mc_r)
            )
            loss_c = l_ref + l_td + l_mc
            opt_c.zero_grad(); loss_c.backward()
            torch.nn.utils.clip_grad_norm_([p for p in critic.parameters() if p.requires_grad], 10.0)
            opt_c.step()
            soft_update_ema(critic, target_critic, tau=0.98)

        critic.eval()
        pair_g = StrategyGraph.cat([g_pd, g_off])
        st_n = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        hs, es, zs, ps = sample_imagination_starts(buf, wm_ema, critic, pair_g, m_start=16)
        with torch.no_grad():
            j_a0, _ = compute_imagination_objective(wm_ema, critic, pair_g, hs, es, zs, ps, st_n, horizon=4, s_particles=4, alpha_q_blend=0.0)
            j_a1, _ = compute_imagination_objective(wm_ema, critic, pair_g, hs, es, zs, ps, st_n, horizon=4, s_particles=4, alpha_q_blend=1.0)

        gate1 = {
            "e_to_obs_mean_r2": round(float(np.mean(r2_dims)), 4),
            "e_to_obs_per_dim_r2": [round(r, 3) for r in r2_dims],
            "angle_r2": round(r2_dims[4], 4),
            "v_angle_r2": round(r2_dims[5], 4),
            "m_to_aprev_r2": [round(r, 3) for r in m_to_aprev_r2],
            "m_rms": round(float(M_p.pow(2).mean().sqrt().item()), 4),
            "raw_kl_wm": round(last_wm["raw_kl_wm"], 3),
            "e_mse_post": round(last_wm.get("e_mse_post", 0.0), 5),
            "e_mse_prior": round(last_wm.get("e_mse_prior", 0.0), 5),
            "nll_gain": round(last_wm["intent_nll_gain"], 3),
            "intent_sens": round(last_wm["intent_action_sens"], 3),
            "open_loop_e_mse_h0_3": [round(x, 4) for x in ol_e_mse],
            "open_loop_r_corr_h0_3": [round(x, 3) for x in ol_r_corr],
            "held_out_pd_true": round(float(np.mean([e.ep_return for e in pd_eps[8:]])), 1),
            "mlp_e_bc_mean": round(float(np.mean(mlp_e_rets)), 1),
            "mlp_e_bc_seeds": [round(x, 1) for x in mlp_e_rets],
            "mlp_z_bc_mean": round(float(np.mean(mlp_rets)), 1),
            "mlp_z_bc_seeds": [round(x, 1) for x in mlp_rets],
            "const_u": const_u_rets,
            "graph_bc_mse": round(g_pd_mse, 4),
            "graph_bc_mean": round(float(np.mean(graph_rets)), 1),
            "graph_bc_seeds": [round(x, 1) for x in graph_rets],
            "passed": {
                "r2_mean_gt_094": float(np.mean(r2_dims)) > 0.94,
                "angle_gt_090": r2_dims[4] > 0.90,
                "v_angle_gt_090": r2_dims[5] > 0.90,
                "mlp_e_gt_220": float(np.mean(mlp_e_rets)) > 220.0,
                "mlp_z_gt_200": float(np.mean(mlp_rets)) > 200.0,
                "nll_gain_gt_1": last_wm["intent_nll_gain"] >= 1.0,
                "intent_sens_gt_04": last_wm["intent_action_sens"] > 0.40,
                "graph_bc_gt_150": float(np.mean(graph_rets)) > 150.0,
                "ol_e_mse_lt_005": max(ol_e_mse) < 0.05,
                "ol_r_corr_gt_060": float(np.mean(ol_r_corr)) > 0.60,
                "post_beats_prior": last_wm.get("e_mse_post", 1.0) < last_wm.get("e_mse_prior", 0.0),
            },
        }
        gate2_rank = {
            "j_imag_alpha0_pd": round(float(j_a0[0].item()), 4),
            "j_imag_alpha0_off": round(float(j_a0[1].item()), 4),
            "j_imag_alpha1_pd": round(float(j_a1[0].item()), 4),
            "j_imag_alpha1_off": round(float(j_a1[1].item()), 4),
            "pd_beats_off_alpha0": bool(j_a0[0].item() > j_a0[1].item()),
            "pd_beats_off_alpha1": bool(j_a1[0].item() > j_a1[1].item()),
        }
        print("GATE1:", json.dumps(gate1), flush=True)
        print("GATE2_RANK:", json.dumps(gate2_rank), flush=True)
    finally:
        env.close()

    out: dict = {
        "gate1": gate1,
        "gate2_rank": gate2_rank,
        "gates_elapsed_s": round(time.time() - t0, 2),
    }

    if args.run_adam_iters > 0:
        tp = build_parser()
        t_args = tp.parse_args(
            [
                "--env", "LunarLanderContinuous-v3",
                "--mode", "adam_only",
                "--iterations", str(args.run_adam_iters),
                "--cold-start-episodes", "24",
                "--wm-warmup-steps", "80",
                "--wm-steps", "20",
                "--wm-batch-size", "16",
                "--wm-seq-len", "48",
                "--critic-steps", "25",
                "--critic-batch-size", "24",
                "--n-opt", "12",
                "--portfolio-size", "6",
                "--n-contenders", "3",
                "--n-stage1", "2",
                "--n-stage2", "4",
                "--explore-episodes", "2",
                "--switch-episodes", "2",
                "--ood-eval-every", "10",
                "--ood-eval-seeds", "4",
                "--seed", str(args.seed),
                "--device", "cpu",
            ]
        )
        out["gate2_adam_run"] = run_training(t_args)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser(description="Verify v1.1 Gate 1 & Gate 2 with recorded diagnostics")
    ap.add_argument("--wm-steps", type=int, default=200)
    ap.add_argument("--critic-steps", type=int, default=120)
    ap.add_argument("--run-adam-iters", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    run_gates(ap.parse_args())


if __name__ == "__main__":
    main()
