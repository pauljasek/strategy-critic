#!/usr/bin/env python3
"""Audit why Phase 1 learning is slow: decomposes Architect gradient norms & alignments,
Critic sensitivity to Strategy weights vs states, Skill IDM tracking on REAL vs COMMANDED
deltas, and step-size movement per cycle.

Usage:
    .venv/bin/python scripts/audit_phase1_gradients.py checkpoints/phase1_v10_*
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from mop_jepa import MoPJEPAWorldModel, Phase1ReplayBuffer, inspect_env_spec, make_phase1_env
from phase1_strategy import (
    Phase1StrategyCriticEnsemble,
    StrategyArchitect,
    batched_strategy_dist,
    build_strategy_spec,
    compute_output_space_diversity,
    compute_within_profile_peer_diversity,
    compute_wm_manifold_realism_error,
    resolve_active_profiles,
)
from skill_layer import FeasibilityEnsemble, SkillController


def _grad_vec(loss: torch.Tensor, params: list[torch.nn.Parameter]) -> torch.Tensor:
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    parts = [g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for g, p in zip(grads, params)]
    return torch.cat(parts)


def audit_run(run_dir: Path) -> None:
    ckpt_p = run_dir / "latest.pt"
    if not ckpt_p.exists():
        return
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    eps = ck["buffer"]["episodes"]
    last = json.loads((run_dir / "metrics.jsonl").read_text().splitlines()[-1])

    # Rebuild models on CPU
    env = make_phase1_env(
        cfg["env"],
        enable_wind=cfg.get("enable_wind", True),
        wind_power=cfg.get("wind_power", 15.0),
        turbulence_power=cfg.get("turbulence_power", 1.5),
        enable_gust=cfg.get("enable_gust", False),
        max_episode_steps=cfg.get("max_episode_steps"),
    )
    spec = inspect_env_spec(env)
    env.close()

    wm = MoPJEPAWorldModel(
        d_obs=spec["obs_dim"],
        d_act=spec["action_dim"],
        d_e=cfg["d_e"],
        d_m=cfg["d_m"],
        d_h=cfg["d_h"],
        n_modes=cfg["n_modes"],
        action_type=spec["action_type"],
    )
    wm.load_state_dict(ck["models"]["wm"])
    wm.eval()

    skill = SkillController(
        d_z=wm.d_z,
        action_dim=spec["action_dim"],
        action_type=spec["action_type"],
        hidden_dim=cfg["skill_hidden"],
        r_max=cfg["r_max"],
    )
    skill.load_state_dict(ck["models"]["skill"])
    skill.eval()

    feas = FeasibilityEnsemble(
        d_z=wm.d_z,
        num_members=cfg["feas_members"],
        hidden_dim=cfg["skill_hidden"],
        r_max=cfg["r_max"],
    )
    feas.load_state_dict(ck["models"]["feas"])
    feas.eval()

    sspec = build_strategy_spec(d_z=wm.d_z, hidden_dim=cfg["strategy_hidden"], activation="tanh")
    critic = Phase1StrategyCriticEnsemble(
        graph_spec=sspec,
        d_z=wm.d_z,
        num_members=cfg["critic_members"],
        d_model=cfg["critic_d_model"],
        num_layers=cfg["critic_layers"],
        num_heads=cfg["critic_heads"],
        q_hidden_dim=cfg["critic_q_hidden"],
        critic_arch="hier_gt",
        r_k=cfg["r_k"],
    )
    critic.load_state_dict(ck["models"]["critic"])
    critic.eval()

    arch = StrategyArchitect(
        graph_spec=sspec,
        seed_dim=cfg["arch_seed_dim"],
        hidden_dim=cfg["arch_hidden"],
        max_row_norm=cfg["strategy_max_row_norm"],
        max_bias=cfg["strategy_max_bias"],
    )
    arch.load_state_dict(ck["models"]["architect"])
    arch.eval()

    # Restore minimal buffer view for anchor sampling
    buf = Phase1ReplayBuffer(max_episodes=len(eps) + 10)
    buf.episodes = eps
    buf.strategy_params = ck["buffer"]["strategy_params"]

    r_k = float(cfg["r_k"])
    rng = np.random.default_rng(123)
    anc = buf.sample_recent_wm_anchors(wm, 32, rng, recency_episodes=600, macro_k=int(cfg["macro_k"]))
    z_s, e_s, h_s, dz_real = anc["z"], anc["e"], anc["h"], anc["dz_real"]

    # 1. Execution geometry (last 64 eps)
    recent_eps = eps[-64:]
    cns, rns, ads, coss = [], [], [], []
    for ep in recent_eps:
        k = max(1, int(cfg.get("macro_k", 1)))
        for idx, a in enumerate(ep.attempts):
            t0 = idx * k
            t1 = min(t0 + k, ep.z.shape[0] - 1)
            if t0 >= ep.z.shape[0] - 1:
                break
            dz_c = a.z_cmd - a.z_start
            dz_r = ep.z[t1] - ep.z[t0]
            cn, rn = float(np.linalg.norm(dz_c)), float(np.linalg.norm(dz_r))
            cns.append(cn)
            rns.append(rn)
            ads.append(float(a.arrival_dist))
            if cn > 1e-6 and rn > 1e-6:
                coss.append(float(np.dot(dz_c, dz_r) / (cn * rn)))

    # 2. Skill IDM accuracy on REAL 1-step pairs (z_t, z_{t+1}) vs COMMANDED (z_t, z_cmd)
    with torch.no_grad():
        a_on_real = skill.act(z_s, z_s + dz_real, deterministic=True)
        if spec["action_type"] == "discrete":
            real_act_idx = anc["act_real"].argmax(dim=-1)
            idm_acc = float((a_on_real == real_act_idx).float().mean().item())
            idm_str = f"IDM_acc={idm_acc*100:.1f}%"
        else:
            idm_mse = float((a_on_real - anc["act_real"]).pow(2).mean().item())
            idm_str = f"IDM_mse={idm_mse:.4f}"

    # 3. Decompose Architect gradients across terms!
    profs = resolve_active_profiles(cfg.get("active_dials"))
    B_per = int(cfg.get("arch_batch_per_profile", 3))
    dial_list, prof_objs = [], []
    for p in profs:
        for _ in range(B_per):
            dial_list.append(p.index)
            prof_objs.append(p)
    B = len(dial_list)
    M = z_s.shape[0]
    torch.manual_seed(7)
    xi = torch.randn(B, arch.seed_dim)
    dial_ids = torch.tensor(dial_list, dtype=torch.long)

    theta_s = arch(xi, dial_ids)
    z_exp = z_s.unsqueeze(0).expand(B, M, -1)
    mu_dz, _ = batched_strategy_dist(theta_s, sspec, z_exp, r_k=r_k)
    z_cmd = z_exp + mu_dz

    for p in critic.parameters():
        p.requires_grad_(False)
    for p in feas.parameters():
        p.requires_grad_(False)

    q_mean, sigma_q = critic.forward_mean_std(theta_s, z_exp, mu_dz, use_target=False)
    mu_skill, _ = feas.predict_mean_std(z_exp, z_cmd)
    q_mean_b = q_mean.mean(dim=-1)
    sigma_q_b = torch.clamp(sigma_q.mean(dim=-1), 0.0, float(cfg.get("arch_sigma_q_clip", 50.0)))
    mu_skill_b = mu_skill.mean(dim=-1)

    with torch.no_grad():
        ref_idx = [i for i, p in enumerate(prof_objs) if p.name in ("exploit", "safe-feasible")]
        ref_dz = mu_dz[ref_idx].detach() if ref_idx else None
        q_scale = torch.maximum(q_mean_b.std(unbiased=False), 0.1 * q_mean_b.abs().mean()).clamp(min=1.0)

    div_b = compute_output_space_diversity(mu_dz, ref_dz, r_k=r_k)
    peer_div_b = compute_within_profile_peer_diversity(mu_dz, dial_ids, r_k=r_k)
    real_err_b = compute_wm_manifold_realism_error(
        mu_dz,
        z_s,
        wm,
        e_s,
        h_s,
        skill=skill,
        anchor_dz_real=dz_real,
        r_k=r_k,
        macro_k=int(cfg["macro_k"]),
        num_action_samples=int(cfg.get("arch_realism_samples", 8)),
    )

    beta_v = torch.tensor([p.beta_q for p in prof_objs])
    l_sk = torch.tensor([p.lambda_skill for p in prof_objs])
    l_dv = torch.tensor([p.lambda_div for p in prof_objs])
    l_pd = torch.tensor([p.lambda_peer_div for p in prof_objs])
    u_sk = torch.stack(
        [-mu_skill_b[i] / max(r_k, 1e-3) if p.skill_mode == "safe_feasible" else torch.zeros(()) for i, p in enumerate(prof_objs)]
    )

    term_q = -q_mean_b.mean()
    term_sig = -(beta_v * sigma_q_b).mean()
    term_sk = -(l_sk * float(cfg.get("arch_skill_scale", 0.5)) * q_scale * u_sk).mean()
    term_div = -((l_dv * div_b + l_pd * peer_div_b) * float(cfg.get("arch_div_scale", 1.5)) * q_scale).mean()
    term_real = (float(cfg.get("arch_realism_scale", 2.0)) * q_scale * real_err_b).mean()

    arch_params = list(arch.parameters())
    g_q = _grad_vec(term_q, arch_params)
    g_sig = _grad_vec(term_sig, arch_params)
    g_sk = _grad_vec(term_sk, arch_params)
    g_div = _grad_vec(term_div, arch_params)
    g_real = _grad_vec(term_real, arch_params)
    g_tot = g_q + g_sig + g_sk + g_div + g_real

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na, nb = float(a.norm().item()), float(b.norm().item())
        return float(torch.dot(a, b).item() / (na * nb + 1e-12)) if (na > 1e-12 and nb > 1e-12) else 0.0

    # Also check: inside Critic Q(theta_s, z, mu_dz), how much gradient flows via graph weights theta_s vs action head mu_dz?
    theta_det = theta_s.detach().requires_grad_(True)
    dz_det = mu_dz.detach().requires_grad_(True)
    q_split, _ = critic.forward_mean_std(theta_det, z_exp, dz_det, use_target=False)
    g_th, g_dz = torch.autograd.grad(-q_split.mean(), [theta_det, dz_det])

    # Check Critic variance across policies vs across states (does Q differentiate policies or mostly states?)
    with torch.no_grad():
        q_std_across_pol = float(q_mean.mean(dim=1).std().item())
        q_std_across_state = float(q_mean.mean(dim=0).std().item())
        # Check how sensitive Q is to a 2x different strategy (random strategy vs Architect)
        rand_fps = torch.stack([arch(torch.randn(1, arch.seed_dim), torch.tensor([0]))[0] for _ in range(8)], dim=0)
        q_arch_spread = float(q_mean_b.std().item())

    # Check Action entropy / diversity of executed actions in last 32 eps
    act_vecs = np.concatenate([ep.act_vec for ep in eps[-32:] if ep.length > 0], axis=0)
    if spec["action_type"] == "discrete":
        act_dist = act_vecs.mean(axis=0)
        act_str = "act_probs=[" + ",".join(f"{x:.2f}" for x in act_dist) + "]"
    else:
        act_str = f"act_std={act_vecs.std(axis=0).mean():.3f} abs_mean={np.abs(act_vecs).mean():.3f}"

    print(f"\n=== {run_dir.name} | c={last['cycle']} steps={last['total_env_steps']} r_k={r_k:.2f} ===")
    print(
        f"  [Skill/Exec] {idm_str} | cmd={np.median(cns):.2f} (sat={np.mean(np.array(cns)>0.95*r_k)*100:.0f}%) "
        f"real={np.median(rns):.2f} arr={np.median(ads):.2f} | dir_cos={np.mean(coss):+.3f} (p90={np.percentile(coss,90):+.3f}) | "
        f"real_e={float(real_err_b.mean().item()):.3f} | {act_str}"
    )
    print(
        f"  [Arch Grads] ||g_Q||={g_q.norm():.2f} ||g_real||={g_real.norm():.2f} ||g_div||={g_div.norm():.2f} "
        f"||g_sig||={g_sig.norm():.2f} ||g_sk||={g_sk.norm():.2f} | ||g_tot||={g_tot.norm():.2f}"
    )
    print(
        f"  [Grad Cos  ] cos(g_Q, g_real)={_cos(g_q, g_real):+.3f} cos(g_Q, g_div)={_cos(g_q, g_div):+.3f} "
        f"cos(g_Q, g_tot)={_cos(g_q, g_tot):+.3f} cos(g_real, g_tot)={_cos(g_real, g_tot):+.3f}"
    )
    print(
        f"  [Critic Sig] q_scale={float(q_scale):.2f} | Q_std(pol)={q_std_across_pol:.2f} vs Q_std(state)={q_std_across_state:.2f} | "
        f"||dQ/dtheta||={g_th.norm():.3f} vs ||dQ/ddz||={g_dz.norm():.3f}"
    )


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]] or sorted(Path("checkpoints").glob("phase1_v10_*"))
    for p in paths:
        if p.is_dir():
            audit_run(p)


if __name__ == "__main__":
    main()
