#!/usr/bin/env python3
"""Deep failure-mode & mode-collapse diagnostic for Phase 1 checkpoints.

Measures on local CPU (ground-truth env rollouts + exact autograd attribution):
  1. Policy / action mode collapse: constant-action rate, state-dependence Var_z(a|z),
     within-dial & between-dial act_div, parameter cosine similarity (Architect collapse).
  2. Critic ranking vs ground-truth real returns on FRESH Architect candidates
     (exploit vs safe-feasible vs explore vs novel-basin), plus screener failure check.
  3. Causal physics gradient vs direct GraphCritic weight gradient in WM rehearsal,
     and SkillController softmax/tanh gradient saturation at commanded ||Delta z||.
  4. Cycle-by-cycle collapse timeline from metrics.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mop_jepa import MoPJEPAWorldModel, Phase1ReplayBuffer
from phase1_strategy import (
    DIAL_PROFILES,
    Phase1StrategyCriticEnsemble,
    StrategyArchitect,
    batched_strategy_dist,
    build_strategy_spec,
    sample_strategy_displacement,
)
from skill_layer import FeasibilityEnsemble, SkillController
from wm_acceleration import rehearse_strategies_wm_skill


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


def load_models_from_ckpt(ckpt_path: str):
    d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = d["config"]
    buf = Phase1ReplayBuffer(max_episodes=2000)
    buf.episodes = d["buffer"]["episodes"]
    buf.strategy_params = d["buffer"]["strategy_params"]

    env_name = str(cfg.get("env", "CartPole-v1"))
    env_kwargs = {}
    if "LunarLander" in env_name and not bool(cfg.get("enable_wind", False)):
        env_kwargs["enable_wind"] = False
    env = gym.make(env_name, **env_kwargs)
    d_obs = int(env.observation_space.shape[0])
    if isinstance(env.action_space, gym.spaces.Discrete):
        action_type = "discrete"
        d_act = int(env.action_space.n)
    else:
        action_type = "continuous"
        d_act = int(env.action_space.shape[0])
    env.close()

    d_z = int(torch.as_tensor(buf.episodes[0].z).shape[-1])
    noise_dim = int(cfg.get("strategy_noise_dim", 0))
    noise_scale = float(cfg.get("strategy_noise_scale", 0.25 if noise_dim > 0 else 1.0))
    spec = build_strategy_spec(
        d_z=d_z,
        hidden_dim=int(cfg.get("strategy_hidden", 32)),
        noise_dim=noise_dim,
        noise_scale=noise_scale,
    )
    r_k = float(cfg.get("r_k", 1.0))
    use_dz = bool(cfg.get("critic_use_dz", True))

    wm = MoPJEPAWorldModel(
        d_obs=d_obs,
        d_act=d_act,
        d_e=int(cfg.get("d_e", 32)),
        d_m=int(cfg.get("d_m", 16)),
        d_h=int(cfg.get("d_h", 128)),
        n_modes=int(cfg.get("n_modes", 4)),
        action_type=action_type,
    )
    wm.load_state_dict(d["models"]["wm"], strict=True)
    wm.eval()

    sk = SkillController(
        d_z=d_z,
        action_dim=d_act,
        action_type=action_type,
        hidden_dim=int(cfg.get("skill_hidden", 128)),
    )
    sk.load_state_dict(d["models"]["skill"], strict=False)
    sk.eval()

    feas = FeasibilityEnsemble(
        d_z=d_z,
        num_members=int(cfg.get("feas_members", 3)),
        hidden_dim=int(cfg.get("feas_hidden", 128)),
    )
    feas.load_state_dict(d["models"]["feas"], strict=True)
    feas.eval()

    # Handle legacy v19/v20/v21 checkpoints whose GraphCritic had noise_input_dim=0 even when noise_dim>0
    critic_sd = d["models"]["critic"]
    has_noise_emb = any("noise_in_emb" in k for k in critic_sd.keys())
    critic = Phase1StrategyCriticEnsemble(
        spec,
        d_z=d_z,
        num_members=int(cfg.get("critic_members", 3)),
        d_model=int(cfg.get("critic_d_model", 32)),
        num_layers=int(cfg.get("critic_layers", 2)),
        num_heads=int(cfg.get("critic_heads", 4)),
        q_hidden_dim=int(cfg.get("critic_q_hidden", 128)),
        use_dz=use_dz,
    )
    if (not has_noise_emb) and noise_dim > 0:
        # Rebuild members with noise_input_dim=0 for legacy v21 checkpoints
        from strategy_critic_model import StrategyCriticModel
        for m in critic.members:
            m.gt_encoder = StrategyCriticModel(
                graph_spec=spec, d_model=int(cfg.get("critic_d_model", 32)), d_edge=8,
                num_layers=int(cfg.get("critic_layers", 2)), num_heads=int(cfg.get("critic_heads", 4)),
                ffn_mult=2, dropout=0.0, head_dropout=0.0, update_edges=False, use_signed_mp=True,
                return_transform="raw", num_value_heads=1, prior_scale=0.0, critic_arch="hier_gt",
                use_node_probes=False, enable_state_critic=False, arch_agnostic=False, noise_input_dim=0,
            )
            m.gt_encoder.readout_heads = None
            m.gt_encoder.prior_heads = None
    critic.load_state_dict(critic_sd, strict=False)
    critic.eval()

    arch = StrategyArchitect(
        spec,
        seed_dim=int(cfg.get("arch_seed_dim", 32)),
        hidden_dim=int(cfg.get("arch_hidden", 256)),
    )
    arch.load_state_dict(d["models"]["architect"], strict=True)
    arch.eval()

    return {
        "ckpt": d,
        "cfg": cfg,
        "buf": buf,
        "spec": spec,
        "r_k": r_k,
        "wm": wm,
        "skill": sk,
        "feas": feas,
        "critic": critic,
        "arch": arch,
        "env_name": env_name,
        "env_kwargs": env_kwargs,
        "action_type": action_type,
        "d_obs": d_obs,
        "d_act": d_act,
        "d_z": d_z,
        "noise_dim": noise_dim,
        "use_dz": use_dz,
    }


def eval_policy_real(env, wm, skill, theta_s, spec, r_k, action_type, d_act, seeds, det_strat=False, det_skill=True):
    rets = []
    act_means = []
    with torch.no_grad():
        for sd in seeds:
            obs, _ = env.reset(seed=int(sd))
            h = torch.zeros(1, wm.d_h)
            a_prev = torch.zeros(1, d_act)
            tot = 0.0
            acts = []
            gen = torch.Generator().manual_seed(int(sd) * 131 + 7)
            for step in range(500):
                o_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                z, h, _ = wm.step_belief(o_t, a_prev, h, is_first=(step == 0), use_ema=True)
                dz = sample_strategy_displacement(
                    theta_s, spec, z.squeeze(0), r_k=r_k, deterministic=det_strat, generator=gen
                )
                a_out = skill.act(z, z + dz.unsqueeze(0), deterministic=det_skill, generator=gen)
                if action_type == "discrete":
                    a_env = int(a_out.item())
                    a_vec = F.one_hot(a_out, num_classes=d_act).float()
                    acts.append(float(a_env))
                else:
                    a_env = a_out.squeeze(0).cpu().numpy()
                    a_vec = a_out.float()
                    acts.append(float(a_env[0]))
                obs, r, term, trunc, _ = env.step(a_env)
                tot += float(r)
                a_prev = a_vec
                if term or trunc:
                    break
            rets.append(tot)
            act_means.append(float(np.mean(acts)) if acts else 0.0)
    return float(np.mean(rets)), float(np.std(rets)), float(np.mean(act_means))


def diagnose_run(run_dir: str, eval_eps_per_cand: int = 4, cands_per_dial: int = 4):
    ckpt_path = os.path.join(run_dir, "latest.pt")
    if not os.path.exists(ckpt_path):
        print(f"MISSING: {ckpt_path}")
        return
    m = load_models_from_ckpt(ckpt_path)
    cfg = m["cfg"]
    c = m["ckpt"]["cycle"]
    spec = m["spec"]
    r_k = m["r_k"]
    wm, sk, feas, critic, arch = m["wm"], m["skill"], m["feas"], m["critic"], m["arch"]
    buf = m["buf"]

    print(
        f"\n======================================================================\n"
        f"RUN: {os.path.basename(run_dir)} (c={c}, steps={m['ckpt']['total_env_steps']}, "
        f"use_dz={m['use_dz']}, d_eps={m['noise_dim']}, k_max={cfg.get('k_max')}, r_k={r_k:.3f})\n"
        f"======================================================================"
    )

    # 1. Architect Mode Collapse & Ground-Truth Candidate Ranking across 4 active dials
    active_names = ["exploit", "safe-feasible", "strategy-explore", "novel-basin"]
    profs = [p for p in DIAL_PROFILES if p.name in active_names]
    anc = buf.sample_recent_wm_anchors(wm, 64, np.random.default_rng(42), recency_episodes=200, macro_k=1)
    e0, h0, z0 = anc["e"], anc["h"], anc["z"]

    torch.manual_seed(123)
    dial_ids_list, dial_names_list = [], []
    for p in profs:
        for _ in range(cands_per_dial):
            dial_ids_list.append(p.index)
            dial_names_list.append(p.name)
    B = len(dial_ids_list)
    xi = torch.randn(B, arch.seed_dim)
    dial_ids = torch.tensor(dial_ids_list, dtype=torch.long)

    with torch.no_grad():
        thetas = arch(xi, dial_ids)  # [B, P]
        # Parameter cosine similarity (within-dial & overall)
        th_n = F.normalize(thetas, dim=-1)
        cos_mat = th_n @ th_n.T
        eye = torch.eye(B, dtype=torch.bool)
        overall_th_cos = float(cos_mat[~eye].mean().item())

        # Behavioral analysis on 64 real states
        dz_det, _ = batched_strategy_dist(thetas, spec, z0, r_k=r_k, deterministic=True)
        dz_sto, sig_sto = batched_strategy_dist(thetas, spec, z0, r_k=r_k, shared_eps=True)
        if m["noise_dim"] == 0:
            dz_sto = dz_sto + sig_sto * torch.randn_like(dz_sto)
        M = z0.shape[0]
        z_rep = z0.unsqueeze(0).expand(B, M, -1).reshape(B * M, -1)
        zg_rep = (z0.unsqueeze(0) + dz_det).reshape(B * M, -1)
        if m["action_type"] == "discrete":
            (lg,) = sk.distribution_params(z_rep, zg_rep)
            probs = F.softmax(lg, dim=-1)
            a_bm = lg.argmax(dim=-1).view(B, M).float()
            logit_gap = float((lg[:, 0] - lg[:, 1]).abs().mean().item())
            # Exact ST softmax Jacobian scale: p*(1-p)
            st_grad_scale = float((probs[:, 0] * probs[:, 1]).mean().item())
            p1_per_pol = a_bm.mean(dim=1)
            # Fraction of policies that are practically constant across all 64 states
            const_frac = float(((p1_per_pol < 0.05) | (p1_per_pol > 0.95)).float().mean().item())
            # State-dependence: within-policy variance of action across states z
            state_dep = float(a_bm.var(dim=1).mean().item())
            pair_act = (a_bm.unsqueeze(1) != a_bm.unsqueeze(0)).float().mean(dim=-1)
        else:
            a_det = sk.act(z_rep, zg_rep, deterministic=True).view(B, M, -1)
            logit_gap = 0.0
            st_grad_scale = float((1.0 - a_det.pow(2)).mean().item())
            const_frac = float((a_det.std(dim=1).mean(dim=-1) < 0.05).float().mean().item())
            state_dep = float(a_det.var(dim=1).mean().item())
            pair_act = 0.5 * (a_det.unsqueeze(1) - a_det.unsqueeze(0)).abs().mean(dim=(-1, -2))

        # Critic V/Q & Feasibility scores on z0
        z_exp = z0.unsqueeze(0).expand(B, M, -1)
        q_bm, sig_bm = critic.forward_mean_std(thetas, z_exp, dz_det if m["use_dz"] else None, use_target=False)
        f_bm, fsig_bm = feas.predict_mean_std(z_exp, z_exp + dz_det)
        q_pol = q_bm.mean(dim=1).numpy()
        sig_pol = sig_bm.mean(dim=1).numpy()
        f_pol = f_bm.mean(dim=1).numpy()
        dz_norm_pol = dz_det.norm(dim=-1).mean(dim=1).numpy()
        # Q_std(policy) / Q_std(state)
        q_std_pol = float(q_bm.mean(dim=1).std().item())
        q_std_state = float(q_bm.mean(dim=0).std().item())
        # Eval screener score (exact formula from train_phase1.py: q - eval_skill_pen * q_scale * f / r_k)
        q_scale_eval = max(float(np.std(q_pol)), 0.1 * float(np.mean(np.abs(q_pol))), 1.0)
        screen_score = q_pol - 0.5 * q_scale_eval * (f_pol / max(r_k, 1e-3))

    # Roll out ALL B fresh candidates in the real env!
    env = gym.make(m["env_name"], **m["env_kwargs"])
    seeds = [10000 + i for i in range(eval_eps_per_cand)]
    true_rets = np.zeros(B, dtype=np.float64)
    true_act_mu = np.zeros(B, dtype=np.float64)
    for b in range(B):
        r_mu, _, a_mu = eval_policy_real(
            env, wm, sk, thetas[b], spec, r_k, m["action_type"], m["d_act"], seeds,
            det_strat=False, det_skill=True,
        )
        true_rets[b] = r_mu
        true_act_mu[b] = a_mu
    env.close()

    print(
        f"  [1] MODE COLLAPSE & SKILL SATURATION:\n"
        f"      param_cos={overall_th_cos:.3f} | const_action_pol={const_frac*100:4.0f}% | "
        f"state_dep Var_z(a)={state_dep:.4f} | act_div(all)={float(pair_act[~eye].mean()):.3f}\n"
        f"      ||dz||={dz_norm_pol.mean():.2f} | logit_gap={logit_gap:.2f} | "
        f"ST_grad_scale p(1-p)={st_grad_scale:.4f} (0.25=max, <0.02=saturated!)"
    )

    print("  [2] PER-DIAL GROUND-TRUTH vs CRITIC / FEASIBILITY / SCREENER:")
    print("      dial             | true_R |  pred_V |  feas | ||dz|| | screen | act_div | th_cos | p(a=1)")
    for p_idx, p in enumerate(profs):
        sl = slice(p_idx * cands_per_dial, (p_idx + 1) * cands_per_dial)
        sub_act = pair_act[sl, sl]
        sub_cos = cos_mat[sl, sl]
        se = torch.eye(cands_per_dial, dtype=torch.bool)
        ad_in = float(sub_act[~se].mean().item()) if cands_per_dial > 1 else 0.0
        tc_in = float(sub_cos[~se].mean().item()) if cands_per_dial > 1 else 1.0
        print(
            f"      {p.name:16s} | {true_rets[sl].mean():6.1f} | {q_pol[sl].mean():7.1f} | "
            f"{f_pol[sl].mean():5.2f} | {dz_norm_pol[sl].mean():6.2f} | {screen_score[sl].mean():6.1f} | "
            f"  {ad_in:.3f} |  {tc_in:.3f} |  {true_act_mu[sl].mean():.3f}"
        )

    rho_v = spearman_corr(q_pol, true_rets)
    rho_screen = spearman_corr(screen_score, true_rets)
    rho_feas = spearman_corr(-f_pol, true_rets)
    best_v_idx = int(np.argmax(q_pol))
    best_sc_idx = int(np.argmax(screen_score))
    best_true_idx = int(np.argmax(true_rets))
    # Also check exploit+safe-feasible pool (exact eval pool!)
    ev_mask = np.array([n in ("exploit", "safe-feasible") for n in dial_names_list])
    ev_idxs = np.where(ev_mask)[0]
    ev_best_v = ev_idxs[int(np.argmax(q_pol[ev_idxs]))]
    ev_best_sc = ev_idxs[int(np.argmax(screen_score[ev_idxs]))]
    ev_best_tr = ev_idxs[int(np.argmax(true_rets[ev_idxs]))]
    print(
        f"  [3] CRITIC & SCREENER RANKING (Fresh {B} candidates, {eval_eps_per_cand} eps each):\n"
        f"      Q_std(pol)/Q_std(state) = {q_std_pol:.2f} / {q_std_state:.2f} = {q_std_pol/(q_std_state+1e-8):.2f}x\n"
        f"      Spearman rho(V, R_true)={rho_v:+.3f} | rho(screen, R_true)={rho_screen:+.3f} | rho(-feas, R_true)={rho_feas:+.3f}\n"
        f"      Eval-pool picks: top-V={true_rets[ev_best_v]:.1f} ({dial_names_list[ev_best_v]}) | "
        f"top-screen={true_rets[ev_best_sc]:.1f} ({dial_names_list[ev_best_sc]}) | "
        f"oracle-best={true_rets[ev_best_tr]:.1f} ({dial_names_list[ev_best_tr]})"
    )

    # 4. Autograd path decomposition in WM Rehearsal:
    #    (a) Causal Physics Path: d(r_imag + V(theta_detached, z_term)) / d(theta_s)  [flows through S -> Skill -> MoP-JEPA!]
    #    (b) Direct GraphCritic Weight Path: d(V(theta_s, z_term_detached)) / d(theta_s)  [pure GraphCritic weight gradient!]
    #    (c) Cosine alignment between the two paths!
    e_sub, h_sub, z_sub = e0[:32], h0[:32], z0[:32]
    th_req = thetas[:8].detach().clone().requires_grad_(True)
    torch.manual_seed(0)
    reh = rehearse_strategies_wm_skill(
        th_req, spec, wm, sk, critic, e_sub, h_sub, z_sub,
        horizon_macro=4, macro_k=1, r_k=r_k, gamma=1.0,
    )
    r_im = reh["r_imag"].mean()
    g_tot = reh["g_hat"].mean()
    z_term = reh["z_traj"][:, -1]  # [B8, 32, d_z]
    # Direct weight path: detach z_term (and dz_term if use_dz)
    dz_term_det = None
    if m["use_dz"]:
        dz_term_full, _ = batched_strategy_dist(th_req, spec, z_term, r_k=r_k, shared_eps=True)
        dz_term_det = dz_term_full.detach()
    v_direct, _ = critic.forward_mean_std(th_req, z_term.detach(), dz_term_det, use_target=False)
    # Physics-only terminal V path: detach th_req inside critic!
    v_phys, _ = critic.forward_mean_std(
        th_req.detach(), z_term,
        (batched_strategy_dist(th_req, spec, z_term, r_k=r_k, shared_eps=True)[0] if m["use_dz"] else None),
        use_target=False,
    )
    g_rim = torch.autograd.grad(r_im, th_req, retain_graph=True, allow_unused=True)[0]
    g_vdir = torch.autograd.grad(v_direct.mean(), th_req, retain_graph=True, allow_unused=True)[0]
    g_vphy = torch.autograd.grad(v_phys.mean(), th_req, retain_graph=True, allow_unused=True)[0]
    g_all = torch.autograd.grad(g_tot, th_req, retain_graph=False, allow_unused=True)[0]

    n_rim = float(g_rim.norm().item()) if g_rim is not None else 0.0
    n_vdir = float(g_vdir.norm().item()) if g_vdir is not None else 0.0
    n_vphy = float(g_vphy.norm().item()) if g_vphy is not None else 0.0
    n_all = float(g_all.norm().item()) if g_all is not None else 0.0
    cos_dir_phy = 0.0
    if g_vdir is not None and g_vphy is not None and n_vdir > 1e-12 and n_vphy > 1e-12:
        cos_dir_phy = float(F.cosine_similarity(g_vdir.reshape(-1), g_vphy.reshape(-1), dim=0).item())
    # Also check radial growth <g, W_out> for each path!
    sl_out = spec.param_slices[-1]
    w_out = th_req.detach()[:, sl_out.w_start:sl_out.w_end]
    def rad_out(g):
        if g is None: return 0.0
        return float((g[:, sl_out.w_start:sl_out.w_end] * w_out).sum(dim=1).mean().item())
    print(
        f"  [4] WM REHEARSAL GRADIENT PATHS (Physics vs Direct GraphCritic):\n"
        f"      ||g_r_imag||={n_rim:.4f} | ||g_V_physics(via WM->Skill)||={n_vphy:.4f} | "
        f"||g_V_direct(GraphCritic)||={n_vdir:.4f} | ratio(direct/phys)={n_vdir/(n_vphy+n_rim+1e-8):.2f}x\n"
        f"      cos(V_direct, V_physics)={cos_dir_phy:+.3f} | "
        f"<g,W_out>: r_im={rad_out(g_rim):+.4f} V_phys={rad_out(g_vphy):+.4f} V_dir={rad_out(g_vdir):+.4f} total={rad_out(g_all):+.4f}"
    )

    # 5. Replay Critic accuracy on recent 200 real episodes (in-sample vs rank corr)
    rec_eps = buf.episodes[-200:]
    ep_z0, ep_dz0, ep_th, ep_ret = [], [], [], []
    for ep in rec_eps:
        if ep.strategy_id in buf.strategy_params and len(ep.z) > 1:
            ep_z0.append(torch.as_tensor(ep.z[0], dtype=torch.float32))
            ep_th.append(torch.as_tensor(buf.strategy_params[ep.strategy_id], dtype=torch.float32))
            ep_ret.append(float(ep.total_return))
            if ep.attempts:
                ep_dz0.append(torch.as_tensor(ep.attempts[0].z_cmd - ep.attempts[0].z_start, dtype=torch.float32))
            else:
                ep_dz0.append(torch.as_tensor(ep.z[1] - ep.z[0], dtype=torch.float32))
    if len(ep_ret) >= 10:
        with torch.no_grad():
            th_r = torch.stack(ep_th, dim=0)
            z0_r = torch.stack(ep_z0, dim=0).unsqueeze(1)
            dz0_r = torch.stack(ep_dz0, dim=0).unsqueeze(1) if m["use_dz"] else None
            q_r_pred, _ = critic.forward_mean_std(th_r, z0_r, dz0_r, use_target=False)
            q_r_np = q_r_pred.squeeze(-1).numpy()
            ret_np = np.array(ep_ret, dtype=np.float64)
            mae_r = float(np.mean(np.abs(q_r_np - ret_np)))
            rho_r = spearman_corr(q_r_np, ret_np)
            print(
                f"  [5] REPLAY CRITIC FIT (last {len(ret_np)} real eps): "
                f"R_true={ret_np.mean():.1f}±{ret_np.std():.1f} | V_pred={q_r_np.mean():.1f}±{q_r_np.std():.1f} | "
                f"MAE={mae_r:.1f} | Spearman rho={rho_r:+.3f}"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--eps", type=int, default=4)
    ap.add_argument("--cands", type=int, default=4)
    args = ap.parse_args()
    for r in args.runs:
        diagnose_run(r, eval_eps_per_cand=args.eps, cands_per_dial=args.cands)


if __name__ == "__main__":
    main()
