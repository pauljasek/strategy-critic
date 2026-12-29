#!/usr/bin/env python3
"""Minimal Clean PPO Baseline on Identical Windy LunarLander / Stoch Env Seeds.

Evaluates on the exact same fixed seeds as v2 Core:
  - In-distribution (wind=15): seeds 88800..88803
  - OOD (wind=20):             seeds 77700..77703
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from envs_stoch import get_benchmark_config, make_stoch_env, scale_action_to_env


class ActorCritic(nn.Module):
    def __init__(self, d_obs: int, d_act: int, hid: int = 64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(d_obs, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, d_act)
        )
        self.logstd = nn.Parameter(torch.full((d_act,), -0.5))
        self.critic = nn.Sequential(
            nn.Linear(d_obs, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 1)
        )

    def dist(self, obs: torch.Tensor) -> Normal:
        mean = torch.tanh(self.actor(obs))
        std = torch.exp(self.logstd.clamp(-3.0, 0.5))
        return Normal(mean, std)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


@torch.no_grad()
def eval_ppo(env_fn, policy: ActorCritic, seeds: list[int], device: torch.device) -> float:
    env = env_fn()
    rets = []
    try:
        for sd in seeds:
            o, _ = env.reset(seed=int(sd))
            done = False
            tot = 0.0
            while not done:
                ot = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
                a = torch.tanh(policy.actor(ot))[0].cpu().numpy().astype(np.float32)
                o, r, t1, t2, _ = env.step(scale_action_to_env(a, env.action_space))
                tot += float(r)
                done = t1 or t2
            rets.append(tot)
    finally:
        env.close()
    return round(float(np.mean(rets)), 2)


def main():
    p = argparse.ArgumentParser(description="Clean PPO control baseline on matched windy seeds")
    p.add_argument("--env", type=str, default="LunarLanderContinuous-v3")
    p.add_argument("--total-steps", type=int, default=80000)
    p.add_argument("--rollout-steps", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minibatch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--eval-seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--summary-out", type=str, default="")
    args = p.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    cfg = get_benchmark_config(args.env)

    def env_fn(wind_override: float | None = None):
        return make_stoch_env(
            cfg.env_name,
            enable_wind=cfg.enable_wind,
            wind_power=cfg.wind_power if wind_override is None else wind_override,
            turbulence_power=cfg.turbulence_power,
        )

    env = env_fn()
    policy = ActorCritic(cfg.d_obs, cfg.d_act).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)

    obs, _ = env.reset(seed=args.seed * 1000)
    ep_ret = 0.0
    ep_rets: list[float] = []
    history: list[dict] = []
    steps_done = 0
    ep_idx = 0
    id_seeds = [88800 + k for k in range(args.eval_seeds)]
    ood_seeds = [77700 + k for k in range(args.eval_seeds)]

    try:
        while steps_done < args.total_steps:
            obs_b, act_b, logp_b, rew_b, done_b, val_b = [], [], [], [], [], []
            for _ in range(args.rollout_steps):
                ot = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    dist = policy.dist(ot)
                    a_raw = dist.sample()
                    a_exec = a_raw.clamp(-1.0, 1.0)
                    lp = dist.log_prob(a_exec).sum(dim=-1)
                    v = policy.value(ot)
                a_np = a_exec[0].cpu().numpy().astype(np.float32)
                no, r, t1, t2, _ = env.step(scale_action_to_env(a_np, env.action_space))
                obs_b.append(obs.astype(np.float32))
                act_b.append(a_np)
                logp_b.append(float(lp.item()))
                rew_b.append(float(r))
                done_b.append(1.0 if (t1 or t2) else 0.0)
                val_b.append(float(v.item()))
                ep_ret += float(r)
                steps_done += 1
                obs = no
                if t1 or t2:
                    ep_rets.append(ep_ret)
                    ep_ret = 0.0
                    ep_idx += 1
                    obs, _ = env.reset(seed=args.seed * 1000 + ep_idx)

            with torch.no_grad():
                last_v = float(policy.value(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)).item())

            adv = np.zeros(args.rollout_steps, dtype=np.float32)
            gae = 0.0
            for t in reversed(range(args.rollout_steps)):
                nv = last_v if t == args.rollout_steps - 1 else val_b[t + 1]
                nt = 1.0 - done_b[t]
                delta = rew_b[t] + args.gamma * nv * nt - val_b[t]
                gae = delta + args.gamma * args.gae_lambda * nt * gae
                adv[t] = gae
            rets = adv + np.asarray(val_b, dtype=np.float32)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            obs_t = torch.as_tensor(np.asarray(obs_b), dtype=torch.float32, device=device)
            act_t = torch.as_tensor(np.asarray(act_b), dtype=torch.float32, device=device)
            old_lp_t = torch.as_tensor(np.asarray(logp_b), dtype=torch.float32, device=device)
            adv_t = torch.as_tensor(adv, dtype=torch.float32, device=device)
            ret_t = torch.as_tensor(rets, dtype=torch.float32, device=device)

            N = args.rollout_steps
            for _ in range(args.epochs):
                perm = torch.randperm(N, device=device)
                for st in range(0, N, args.minibatch):
                    idx = perm[st : st + args.minibatch]
                    dist = policy.dist(obs_t[idx])
                    lp = dist.log_prob(act_t[idx]).sum(dim=-1)
                    ratio = torch.exp(lp - old_lp_t[idx])
                    surr1 = ratio * adv_t[idx]
                    surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t[idx]
                    l_pi = -torch.min(surr1, surr2).mean()
                    l_v = 0.5 * (policy.value(obs_t[idx]) - ret_t[idx]).pow(2).mean()
                    l_ent = -0.01 * dist.entropy().sum(dim=-1).mean()
                    opt.zero_grad()
                    (l_pi + l_v + l_ent).backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    opt.step()

            if len(history) == 0 or (steps_done // 8192) > (history[-1]["env_steps"] // 8192) or steps_done >= args.total_steps:
                id15 = eval_ppo(env_fn, policy, id_seeds, device)
                ood20 = eval_ppo(lambda: env_fn(20.0), policy, ood_seeds, device) if cfg.env_name.startswith("LunarLander") else None
                tr_mean = round(float(np.mean(ep_rets[-10:])), 2) if ep_rets else 0.0
                row = {
                    "env_steps": steps_done,
                    "elapsed_s": round(time.time() - t0, 1),
                    "train_last10": tr_mean,
                    "eval_id_w15": id15,
                    "eval_ood_w20": ood20,
                }
                history.append(row)
                print(
                    f"[PPO] steps={steps_done:6d} tr10={tr_mean:7.1f} id15={id15:7.1f} ood20={ood20} dt={row['elapsed_s']:.1f}s",
                    flush=True,
                )
    finally:
        env.close()

    summary = {"config": vars(args), "history": history, "final": history[-1] if history else None}
    if args.summary_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.summary_out)), exist_ok=True)
        with open(args.summary_out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
