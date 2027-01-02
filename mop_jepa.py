"""Phase 1 Base Infrastructure: Clean Anchored MoP-JEPA Latent Space & Replay Storage.

Grounded in v4.0's Hard-Assigned Mixture-of-Predictors JEPA while excluding v2-v4
stabilization plumbing (no PopArt, no symlog observation scaling, no dual EMA).

Provides:
- `MLPObsEncoder`: Decoder-free LayerNorm observation encoder (raw obs, no symlog; swappable with CNN).
- `MoPJEPAWorldModel`: Full-EMA anchored belief state z_t = [e_t, m_t] with K gated residual
  dynamics predictors, router, TC-SVReg, EP-IDM (k=1, k=4), and plain scalar reward/cont heads.
- `compute_mop_jepa_loss`: Self-contained MoP-JEPA training loss + diagnostics.
- `EpisodeTrajectory`, `CommandedAttempt`, `MacroTransition`, `Phase1ReplayBuffer`:
  O(1) raw trajectory storage (no materialized hindsight pairs), strict separation of real
  commanded skill attempts (for Feasibility Ensemble d_hat), and recency-window sampling.
- `make_phase1_env`, `GustImpulseWrapper`, action scaling utilities for continuous & discrete envs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
import math
from typing import Sequence

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Environment & Action Utilities (Continuous + Discrete Ready)
# ---------------------------------------------------------------------------


def _get_max_episode_steps(env: gym.Env) -> int | None:
    """Walk wrapper chain / env spec to extract finite max_episode_steps if available."""
    cur = env
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        ms = getattr(cur, "_max_episode_steps", None)
        if ms is not None and int(ms) > 0:
            return int(ms)
        cur = getattr(cur, "env", None)
    spec = getattr(env, "spec", None)
    if spec is not None and getattr(spec, "max_episode_steps", None):
        ms_spec = int(spec.max_episode_steps)
        if ms_spec > 0:
            return ms_spec
    return None


def compute_time_feature(step: int, max_episode_steps: int | None) -> float:
    """Map episode step index `t` into a normalized progress feature `tau_t in [0, 1]`.

    - Finite-horizon envs: exact `min(1.0, t / T_max)`.
    - Open-ended envs (`max_episode_steps is None`): smooth `tanh(t / 1000.0)`.
    """
    s = max(0, int(step))
    if max_episode_steps is not None and int(max_episode_steps) > 0:
        return float(min(1.0, float(s) / float(int(max_episode_steps))))
    return float(math.tanh(float(s) / 1000.0))


class GustImpulseWrapper(gym.Wrapper):
    """Optional stochastic gust impulse wrapper for LunarLander environments."""

    def __init__(self, env: gym.Env, gust_prob: float = 0.02, gust_impulse: float = 8.0):
        super().__init__(env)
        self.gust_prob = float(gust_prob)
        self.gust_impulse = float(gust_impulse)
        self._rng = np.random.default_rng(0)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(int(seed) + 100003)
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        lander = getattr(self.env.unwrapped, "lander", None)
        if lander is not None and self._rng.random() < self.gust_prob:
            direction = -1.0 if self._rng.random() < 0.5 else 1.0
            mag = float(self._rng.uniform(0.5, 1.0) * self.gust_impulse) * direction
            try:
                lander.ApplyLinearImpulse((mag, 0.0), lander.worldCenter, True)
            except Exception:
                pass
        return self.env.step(action)


def make_phase1_env(
    env_name: str = "LunarLanderContinuous-v3",
    *,
    enable_wind: bool = True,
    wind_power: float = 15.0,
    turbulence_power: float = 1.5,
    enable_gust: bool = False,
    gust_prob: float = 0.02,
    gust_impulse: float = 8.0,
    max_episode_steps: int | None = None,
) -> gym.Env:
    """Create a Phase 1 environment (windy LunarLanderContinuous, Hopper-v5, or discrete envs)."""
    kwargs: dict = {}
    if env_name.startswith("LunarLander"):
        kwargs["enable_wind"] = bool(enable_wind)
        if enable_wind:
            kwargs["wind_power"] = float(wind_power)
            kwargs["turbulence_power"] = float(turbulence_power)
    if max_episode_steps is not None:
        kwargs["max_episode_steps"] = int(max_episode_steps)
    env = gym.make(env_name, **kwargs)
    if enable_gust and env_name.startswith("LunarLander"):
        env = GustImpulseWrapper(env, gust_prob=gust_prob, gust_impulse=gust_impulse)
    return env


def inspect_env_spec(env: gym.Env) -> dict:
    """Return observation/action dimensions, action space metadata, and finite max_episode_steps."""
    obs_dim = int(np.prod(env.observation_space.shape))
    max_ep_steps = _get_max_episode_steps(env)
    if isinstance(env.action_space, gym.spaces.Box):
        return {
            "obs_dim": obs_dim,
            "action_type": "continuous",
            "action_dim": int(np.prod(env.action_space.shape)),
            "act_low": np.asarray(env.action_space.low, dtype=np.float32).reshape(-1),
            "act_high": np.asarray(env.action_space.high, dtype=np.float32).reshape(-1),
            "max_episode_steps": max_ep_steps,
        }
    if isinstance(env.action_space, gym.spaces.Discrete):
        return {
            "obs_dim": obs_dim,
            "action_type": "discrete",
            "action_dim": int(env.action_space.n),
            "act_low": None,
            "act_high": None,
            "max_episode_steps": max_ep_steps,
        }
    raise ValueError(f"Unsupported action space: {env.action_space}")


def scale_action_to_env(action_norm: np.ndarray, act_low: np.ndarray, act_high: np.ndarray) -> np.ndarray:
    """Map normalized action in [-1, 1] to environment Box bounds."""
    clipped = np.clip(np.asarray(action_norm, dtype=np.float32), -1.0, 1.0)
    return act_low + 0.5 * (clipped + 1.0) * (act_high - act_low)


def action_to_vec(action, action_type: str, action_dim: int) -> np.ndarray:
    """Convert normalized continuous action [-1, 1] or discrete int into float32 vector [action_dim]."""
    if action_type == "continuous":
        return np.asarray(action, dtype=np.float32).reshape(action_dim)
    vec = np.zeros(action_dim, dtype=np.float32)
    vec[int(action)] = 1.0
    return vec


# ---------------------------------------------------------------------------
# Clean MoP-JEPA World Model (No symlog obs scaling, no PopArt, single EMA)
# ---------------------------------------------------------------------------


def _mlp(in_dim: int, hidden: Sequence[int], out_dim: int, *, final_ln: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = int(in_dim)
    for h in hidden:
        layers.extend([nn.Linear(cur, int(h)), nn.LayerNorm(int(h)), nn.SiLU()])
        cur = int(h)
    layers.append(nn.Linear(cur, int(out_dim)))
    if final_ln:
        layers.append(nn.LayerNorm(int(out_dim)))
    return nn.Sequential(*layers)


class MLPObsEncoder(nn.Module):
    """Decoder-free LayerNorm observation encoder (raw obs, no symlog; swappable with CNN)."""

    def __init__(self, d_obs: int, d_e: int = 32, hidden: int = 128):
        super().__init__()
        self.d_obs = int(d_obs)
        self.d_e = int(d_e)
        self.net = _mlp(self.d_obs, [int(hidden), int(hidden)], self.d_e, final_ln=True)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def tc_svreg_loss(e_seq: torch.Tensor, *, n_slices: int = 32, target_std: float = 0.75) -> torch.Tensor:
    """Temporally Centered One-Sided Sliced Variance Regularization to prevent representation collapse."""
    B, T, D = e_seq.shape
    if B * T < 4:
        return torch.zeros((), device=e_seq.device, dtype=e_seq.dtype)
    if T >= 2:
        ep_mean = e_seq.mean(dim=1, keepdim=True)
        e_centered = (e_seq - ep_mean).reshape(B * T, D)
    else:
        e_centered = e_seq.reshape(B * T, D)
    # Also include cross-batch variance so global latent space stays well-spread
    e_global = e_seq.reshape(B * T, D)
    e_global = e_global - e_global.mean(dim=0, keepdim=True)

    dirs = torch.randn(D, int(n_slices), device=e_seq.device, dtype=e_seq.dtype)
    dirs = F.normalize(dirs, dim=0, eps=1e-6)

    proj_tc = e_centered @ dirs
    std_tc = torch.sqrt(proj_tc.var(dim=0, unbiased=False) + 1e-4)
    loss_tc = F.relu(float(target_std) * 0.5 - std_tc).pow(2).mean()

    proj_g = e_global @ dirs
    std_g = torch.sqrt(proj_g.var(dim=0, unbiased=False) + 1e-4)
    loss_g = F.relu(float(target_std) - std_g).pow(2).mean()
    return 0.5 * (loss_tc + loss_g)


class MoPJEPAWorldModel(nn.Module):
    """Anchored Latent World Model (MoP-JEPA) for Phase 1.

    Produces anchored belief state z_t = [e_t, m_t] in R^{d_z} carrying observation history.
    Uses a single EMA belief frontend (enc_ema, gru_ema, m_proj_ema) and Hard-Assigned
    Mixture-of-Predictors dynamics with TC-SVReg + EP-IDM grounding.
    Excludes PopArt, symlog obs scaling, and dual EMA machinery.
    """

    def __init__(
        self,
        d_obs: int,
        d_act: int,
        *,
        d_e: int = 32,
        d_m: int = 16,
        d_h: int = 128,
        n_modes: int = 4,
        action_type: str = "continuous",
        obs_encoder: nn.Module | None = None,
    ):
        super().__init__()
        self.d_obs = int(d_obs)
        self.d_act = int(d_act)
        self.d_e = int(d_e)
        self.d_m = int(d_m)
        self.d_z = self.d_e + self.d_m
        self.d_h = int(d_h)
        self.n_modes = max(1, int(n_modes))
        self.action_type = str(action_type)

        # Swappable decoder-free encoder + single EMA target
        self.obs_encoder: nn.Module = (
            obs_encoder
            if obs_encoder is not None
            else MLPObsEncoder(self.d_obs, d_e=self.d_e, hidden=self.d_h)
        )
        self.enc_ema: nn.Module = copy.deepcopy(self.obs_encoder)

        # Recurrent belief core + single EMA mirror
        self.gru = nn.GRUCell(self.d_e + self.d_act, self.d_h)
        self.m_proj = nn.Linear(self.d_h, self.d_m)
        with torch.no_grad():
            self.m_proj.weight.mul_(0.1)
            self.m_proj.bias.zero_()
        self.gru_ema: nn.GRUCell = copy.deepcopy(self.gru)
        self.m_proj_ema: nn.Linear = copy.deepcopy(self.m_proj)

        for mod in (self.enc_ema, self.gru_ema, self.m_proj_ema):
            for p in mod.parameters():
                p.requires_grad_(False)
            mod.eval()

        # MoP-JEPA: action-conditioned context + K gated residual predictor heads + mode router
        self.dyn_mlp = _mlp(self.d_z + self.d_act, [self.d_h, self.d_h], self.d_h, final_ln=True)
        self.mode_router = _mlp(self.d_h, [max(32, self.d_h // 2)], self.n_modes)
        self.mode_preds = nn.ModuleList([_mlp(self.d_h, [self.d_h], self.d_e) for _ in range(self.n_modes)])
        for head in self.mode_preds:
            nn.init.normal_(head[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(head[-1].bias)
        self.res_gate = nn.Parameter(torch.full((self.d_e,), 0.25))
        self.e_post_ln = nn.LayerNorm(self.d_e)

        # Delta-JEPA Latent Difference Action Decoders (LDAD): decode actions directly from latent
        # displacements (e_{t+k} - e_t) instead of concatenated endpoints so action effects must live in Delta e.
        self.idm1_head = _mlp(self.d_e, [self.d_h], self.d_act)
        self.idm4_head = _mlp(self.d_e, [self.d_h], 4 * self.d_act)

        # Plain scalar reward & continuation heads (no PopArt / no symlog two-hot)
        self.rew_head = _mlp(self.d_e + self.d_h, [self.d_h], 1)
        nn.init.zeros_(self.rew_head[-1].weight)
        nn.init.zeros_(self.rew_head[-1].bias)
        self.cont_head = _mlp(self.d_e + self.d_h, [max(64, self.d_h // 2)], 1)

        self._frozen = False

    def freeze(self) -> None:
        """Freeze all MoP-JEPA parameters (for Phase 1 pass-1 isolation after Stage 0 warmup)."""
        self.hard_sync_ema()
        for p in self.parameters():
            p.requires_grad_(False)
        self._frozen = True

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    @torch.no_grad()
    def hard_sync_ema(self) -> None:
        self.enc_ema.load_state_dict(self.obs_encoder.state_dict())
        self.gru_ema.load_state_dict(self.gru.state_dict())
        self.m_proj_ema.load_state_dict(self.m_proj.state_dict())
        for mod in (self.enc_ema, self.gru_ema, self.m_proj_ema):
            for p in mod.parameters():
                p.requires_grad_(False)
            mod.eval()

    @torch.no_grad()
    def sync_ema(self, tau: float = 0.995) -> None:
        pairs = [
            (self.obs_encoder, self.enc_ema),
            (self.gru, self.gru_ema),
            (self.m_proj, self.m_proj_ema),
        ]
        for online, ema in pairs:
            for po, pe in zip(online.parameters(), ema.parameters()):
                pe.data.mul_(tau).add_(po.data, alpha=1.0 - tau)
            for bo, be in zip(online.buffers(), ema.buffers()):
                be.data.copy_(bo.data)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def init_hidden(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        dev = device if device is not None else next(self.parameters()).device
        return torch.zeros(int(batch_size), self.d_h, device=dev, dtype=torch.float32)

    def encode_obs(self, obs: torch.Tensor, *, use_ema: bool = True) -> torch.Tensor:
        enc = self.enc_ema if use_ema else self.obs_encoder
        return enc(obs)

    def predict_modes(self, e_cur: torch.Tensor, d_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return all K gated residual successor predictions `[..., K, d_e]` and router logits `[..., K]`."""
        gate = self.res_gate.view(*([1] * (e_cur.ndim - 1)), self.d_e)
        preds = [self.e_post_ln(e_cur + gate * head(d_cur)) for head in self.mode_preds]
        e_modes = torch.stack(preds, dim=-2)
        router_logits = self.mode_router(d_cur)
        return e_modes, router_logits

    def step_belief(
        self,
        obs_t: torch.Tensor,
        a_prev: torch.Tensor,
        h_prev: torch.Tensor,
        *,
        is_first: bool = False,
        use_ema: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step anchored belief update returning (z_t, h_t, e_t)."""
        e_t = self.encode_obs(obs_t, use_ema=use_ema)
        gru_fn = self.gru_ema if use_ema else self.gru
        m_fn = self.m_proj_ema if use_ema else self.m_proj
        if is_first:
            h_in = torch.zeros_like(h_prev)
            a_in = torch.zeros_like(a_prev)
        else:
            h_in = h_prev
            a_in = a_prev
        h_t = gru_fn(torch.cat([e_t, a_in], dim=-1), h_in)
        m_t = torch.tanh(m_fn(h_t))
        z_t = torch.cat([e_t, m_t], dim=-1)
        return z_t, h_t, e_t

    def encode_sequence(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        is_first: torch.Tensor,
        *,
        use_ema: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode observation-action sequence `[B, T, ...]` into `(z, h, e, m)`."""
        B, T, _ = obs.shape
        device, dtype = obs.device, obs.dtype
        e = self.encode_obs(obs, use_ema=use_ema)
        gru_fn = self.gru_ema if use_ema else self.gru
        m_fn = self.m_proj_ema if use_ema else self.m_proj
        h_cur = torch.zeros(B, self.d_h, device=device, dtype=dtype)
        zero_a = torch.zeros(B, self.d_act, device=device, dtype=dtype)
        hs, ms = [], []
        for t in range(T):
            keep = 1.0 - is_first[:, t : t + 1].to(dtype)
            if t == 0:
                h_prev = torch.zeros(B, self.d_h, device=device, dtype=dtype)
                a_prev = zero_a
            else:
                h_prev = h_cur * keep
                a_prev = act[:, t - 1] * keep
            h_cur = gru_fn(torch.cat([e[:, t], a_prev], dim=-1), h_prev)
            m_t = torch.tanh(m_fn(h_cur))
            hs.append(h_cur)
            ms.append(m_t)
        h = torch.stack(hs, dim=1)
        m = torch.stack(ms, dim=1)
        z = torch.cat([e, m], dim=-1)
        return z, h, e, m

    def imagine_step(
        self,
        e_t: torch.Tensor,
        h_t: torch.Tensor,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        *,
        mode_sampling: str = "categorical",
        detach_gru_action: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance one imagined step inside MoP-JEPA dynamics -> (e_next, h_next, z_next, c_hat).

        Args:
            e_t: [B, d_e], h_t: [B, d_h], z_t: [B, d_z], a_t: [B, d_act]
            mode_sampling:
                - 'categorical': sample a sharp mode from router softmax (for imagined hindsight branches)
                - 'argmax':      highest-probability mode
                - 'soft':        differentiable softmax mixture (for direct continuous-action backprop)
            detach_gru_action: if True, detaches a_t entering gru_ema (blocks trivial action->m shortcut)
        """
        d_t = self.dyn_mlp(torch.cat([z_t, a_t], dim=-1))
        e_modes, r_logits = self.predict_modes(e_t, d_t)  # [B, K, d_e], [B, K]
        probs = F.softmax(r_logits, dim=-1)

        if mode_sampling == "categorical":
            idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
            e_next = e_modes[torch.arange(e_t.shape[0], device=e_t.device), idx]
        elif mode_sampling == "argmax":
            idx = r_logits.argmax(dim=-1)
            e_next = e_modes[torch.arange(e_t.shape[0], device=e_t.device), idx]
        elif mode_sampling == "soft":
            e_next = (e_modes * probs.unsqueeze(-1)).sum(dim=-2)
        else:
            raise ValueError(f"Unsupported mode_sampling '{mode_sampling}'.")

        a_for_gru = a_t.detach() if detach_gru_action else a_t
        h_next = self.gru_ema(torch.cat([e_next, a_for_gru], dim=-1), h_t)
        m_next = torch.tanh(self.m_proj_ema(h_next))
        z_next = torch.cat([e_next, m_next], dim=-1)
        c_hat = torch.sigmoid(self.cont_head(torch.cat([e_next, d_t], dim=-1))).squeeze(-1)
        return e_next, h_next, z_next, c_hat

    def imagine_step_full(
        self,
        e_t: torch.Tensor,
        h_t: torch.Tensor,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        *,
        mode_sampling: str = "soft",
        detach_gru_action: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full imagined step returning `(e_next, h_next, z_next, r_hat, c_hat, wm_unc)`.

        `wm_unc` is the differentiable RMS disagreement across the K MoP-JEPA predictors
        (World-Model Curiosity signal sigma_WM).
        """
        d_t = self.dyn_mlp(torch.cat([z_t, a_t], dim=-1))
        e_modes, r_logits = self.predict_modes(e_t, d_t)  # [B, K, d_e], [B, K]
        probs = F.softmax(r_logits, dim=-1)

        if mode_sampling == "categorical":
            idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
            e_next = e_modes[torch.arange(e_t.shape[0], device=e_t.device), idx]
        elif mode_sampling == "argmax":
            idx = r_logits.argmax(dim=-1)
            e_next = e_modes[torch.arange(e_t.shape[0], device=e_t.device), idx]
        elif mode_sampling == "soft":
            e_next = (e_modes * probs.unsqueeze(-1)).sum(dim=-2)
        else:
            raise ValueError(f"Unsupported mode_sampling '{mode_sampling}'.")

        # Predictor epistemic disagreement across the K MoP heads
        if e_modes.shape[-2] > 1:
            wm_unc = torch.sqrt(e_modes.var(dim=-2, unbiased=False).sum(dim=-1) + 1e-6)
        else:
            wm_unc = torch.zeros(e_t.shape[0], device=e_t.device, dtype=e_t.dtype)

        a_for_gru = a_t.detach() if detach_gru_action else a_t
        h_next = self.gru_ema(torch.cat([e_next, a_for_gru], dim=-1), h_t)
        m_next = torch.tanh(self.m_proj_ema(h_next))
        z_next = torch.cat([e_next, m_next], dim=-1)
        rh_in = torch.cat([e_next, d_t], dim=-1)
        r_hat = self.rew_head(rh_in).squeeze(-1)
        c_hat = torch.sigmoid(self.cont_head(rh_in)).squeeze(-1)
        return e_next, h_next, z_next, r_hat, c_hat, wm_unc


def _gru_warm_mask(is_first: torch.Tensor, warmup: int = 4) -> torch.Tensor:
    B, T = is_first.shape
    t_idx = torch.arange(T, device=is_first.device).unsqueeze(0).expand(B, T)
    seen_reset = torch.cumsum(is_first > 0.5, dim=1) > 0
    return (t_idx >= int(warmup)) | seen_reset


def compute_mop_jepa_loss(
    wm: MoPJEPAWorldModel,
    obs: torch.Tensor,
    act: torch.Tensor,
    rew: torch.Tensor,
    cont: torch.Tensor,
    is_first: torch.Tensor,
    *,
    train_horizon: int = 4,
    gamma_wm: float = 0.8,
    l_coord_weight: float = 0.5,
    lambda_idm: float = 3.0,
    lambda_svreg: float = 1.0,
    lambda_rew: float = 0.25,
    lambda_cont: float = 0.5,
    warmup: int = 4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Phase 1 MoP-JEPA loss on padded/chunked sequences `[B, T, ...]`."""
    z, h, e, m = wm.encode_sequence(obs, act, is_first, use_ema=False)
    with torch.no_grad():
        _, _, e_ema, m_ema = wm.encode_sequence(obs, act, is_first, use_ema=True)

    B, T, _ = obs.shape
    H_tr = max(1, min(int(train_horizon), max(1, T - 1)))
    warm = _gru_warm_mask(is_first, warmup=warmup)
    zero = torch.zeros((), device=z.device, dtype=z.dtype)

    # 1. Single-EMA gauge anchors
    l_coord_e = F.mse_loss(e, e_ema)
    l_coord_m = F.mse_loss(m[warm], m_ema[warm]) if warm.any() else zero
    l_coord = l_coord_e + l_coord_m
    l_m_reg = 0.05 * m.pow(2).sum(dim=-1).mean()

    # 2. Collapse prevention (TC-SVReg)
    l_svreg = tc_svreg_loss(e) if lambda_svreg > 0.0 else zero

    if T <= 1:
        total = l_coord_weight * l_coord + lambda_svreg * l_svreg + l_m_reg
        return total, {
            "wm_loss": float(total.item()),
            "wm_dyn": 0.0,
            "wm_dyn_rel": 0.0,
            "wm_cos": 0.0,
            "wm_router": 0.0,
            "wm_idm": 0.0,
            "wm_pred_idm": 0.0,
            "wm_svreg": float(l_svreg.item()),
            "wm_coord": float(l_coord.item()),
        }

    # 3. Delta-JEPA Latent Difference Action Decoding (LDAD, k=1 and k=4)
    # Decoding actions strictly from displacements (e_{t+k} - e_t) prevents endpoint shortcuts
    # and forces different actions to produce distinguishable latent transitions.
    if lambda_idm > 0.0:
        valid_1 = (1.0 - is_first[:, 1:]) > 0.5
        if valid_1.any():
            de_1 = e[:, 1:][valid_1] - e[:, :-1][valid_1]
            logits_1 = wm.idm1_head(de_1)
            tgt_1 = act[:, :-1][valid_1]
            if wm.action_type == "discrete":
                l_idm1 = F.cross_entropy(logits_1, tgt_1.argmax(dim=-1))
            else:
                l_idm1 = F.mse_loss(torch.tanh(logits_1), tgt_1)
        else:
            l_idm1 = zero

        if T >= 5:
            valid_4 = (
                ((1.0 - is_first[:, 1 : T - 3]) > 0.5)
                & ((1.0 - is_first[:, 2 : T - 2]) > 0.5)
                & ((1.0 - is_first[:, 3 : T - 1]) > 0.5)
                & ((1.0 - is_first[:, 4:T]) > 0.5)
                & (cont[:, 0 : T - 4] > 0.5)
                & (cont[:, 1 : T - 3] > 0.5)
                & (cont[:, 2 : T - 2] > 0.5)
            )
            if valid_4.any():
                de_4 = e[:, 4:][valid_4] - e[:, :-4][valid_4]
                logits_4 = wm.idm4_head(de_4)
                if wm.action_type == "discrete":
                    l4 = logits_4.view(-1, 4, wm.d_act)
                    t4 = torch.stack(
                        [act[:, j : T - 4 + j][valid_4].argmax(dim=-1) for j in range(4)],
                        dim=1,
                    )
                    l_idm4 = F.cross_entropy(l4.reshape(-1, wm.d_act), t4.reshape(-1))
                else:
                    a4_tgt = torch.cat([act[:, j : T - 4 + j][valid_4] for j in range(4)], dim=-1)
                    l_idm4 = F.mse_loss(torch.tanh(logits_4), a4_tgt)
            else:
                l_idm4 = zero
        else:
            l_idm4 = zero
        l_idm = 0.5 * (l_idm1 + l_idm4)
    else:
        l_idm = zero

    # 4. Hard-Assigned MoP-JEPA Multi-Step Dynamics + Scale-Invariant Relative/Directional Loss
    #    + Predicted-Delta LDAD + Plain Scalar k=1 Rew/Cont
    e_cur = e[:, :-1]
    e_anchor = e_ema[:, :-1]
    h_cur = h[:, :-1]
    alive = ((1.0 - is_first[:, 1:]) > 0.5) & warm[:, :-1]

    dyn_acc = zero
    dyn_rel_acc = zero
    router_acc = zero
    l_rew = zero
    l_cont = zero
    l_pred_idm = zero
    wm_cos_val = 0.0
    w_sum = 0.0

    for k in range(1, H_tr + 1):
        L_k = T - k
        if k > 1:
            e_cur = e_cur[:, :-1]
            e_anchor = e_cur.detach()
            h_cur = h_cur[:, :-1]
            alive = alive[:, :-1] & ((1.0 - is_first[:, k:T]) > 0.5) & (cont[:, k - 2 : T - 2] > 0.5)

        if not alive.any():
            break

        act_k = act[:, k - 1 : T - 1]
        e_tgt_k = e_ema[:, k:T]

        m_cur = torch.tanh(wm.m_proj(h_cur))
        d_cur = wm.dyn_mlp(torch.cat([e_cur, m_cur, act_k], dim=-1))
        # Anchor residual prediction at e_ema(t) for k=1 (and e_win.detach() for k>1) so the
        # predicted delta targets pure transition (e_ema(t+k) - e_ema(t)) without EMA-lag noise.
        e_modes, r_logits = wm.predict_modes(e_anchor, d_cur)

        errs = (e_modes - e_tgt_k.unsqueeze(-2)).pow(2).mean(dim=-1)  # [B, L_k, K]
        win_idx = errs.detach().argmin(dim=-1)
        win_err = errs.gather(-1, win_idx.unsqueeze(-1)).squeeze(-1)
        l_dyn_k = win_err[alive].mean()

        win_oh = F.one_hot(win_idx, num_classes=wm.n_modes).to(e_modes.dtype)
        e_win = (e_modes * win_oh.unsqueeze(-1)).sum(dim=-2)

        # Bounded scale-invariant relative MSE + directional cosine loss on pure k-step latent deltas.
        # log1p(MSE / step_var) keeps gradients O(1) on tiny-step envs while still punishing lazy copies.
        de_true = e_tgt_k[alive] - e_ema[:, :L_k][alive]
        de_pred = e_win[alive] - e_ema[:, :L_k][alive]
        step_var = de_true.pow(2).mean().detach().clamp(min=1e-4)
        l_rel_mse_k = torch.log1p(l_dyn_k / step_var)
        cos_k = F.cosine_similarity(de_pred, de_true, dim=-1, eps=1e-6)
        l_dir_k = 0.5 * (1.0 - cos_k).mean()
        l_dyn_rel_k = l_rel_mse_k + l_dir_k

        ce_raw = F.cross_entropy(
            r_logits.reshape(-1, wm.n_modes), win_idx.reshape(-1), reduction="none"
        ).view(B, L_k)
        l_router_k = ce_raw[alive].mean()

        if k == 1:
            wm_cos_val = float(cos_k.detach().mean().item())
            rh_win = torch.cat([e_win[alive], d_cur[alive]], dim=-1)
            rew_pred = wm.rew_head(rh_win).squeeze(-1)
            l_rew = F.smooth_l1_loss(rew_pred, rew[:, :-1][alive])
            l_cont = F.binary_cross_entropy_with_logits(
                wm.cont_head(rh_win).squeeze(-1), cont[:, :-1][alive]
            )
            # Predicted-delta LDAD: forces the forward predictor itself to leave an action trace in de_pred
            if lambda_idm > 0.0:
                pred_a_logits = wm.idm1_head(de_pred)
                a1_tgt = act[:, :-1][alive]
                if wm.action_type == "discrete":
                    l_pred_idm = F.cross_entropy(pred_a_logits, a1_tgt.argmax(dim=-1))
                else:
                    l_pred_idm = F.mse_loss(torch.tanh(pred_a_logits), a1_tgt)

        wk = float(gamma_wm ** (k - 1))
        dyn_acc = dyn_acc + wk * l_dyn_k
        dyn_rel_acc = dyn_rel_acc + wk * l_dyn_rel_k
        router_acc = router_acc + wk * l_router_k
        w_sum += wk

        # Advance open-loop state along winning mode for k+1
        if k < H_tr:
            e_next = e_win
            h_cur = wm.gru(
                torch.cat([e_next.reshape(-1, wm.d_e), act_k.detach().reshape(-1, wm.d_act)], dim=-1),
                h_cur.reshape(-1, wm.d_h),
            ).view(B, L_k, wm.d_h)
            e_cur = e_next

    if w_sum > 0.0:
        l_dyn = dyn_acc / w_sum
        l_dyn_rel = dyn_rel_acc / w_sum
        l_router = router_acc / w_sum
    else:
        l_dyn = zero
        l_dyn_rel = zero
        l_router = zero

    total = (
        l_dyn
        + l_dyn_rel
        + 0.25 * l_router
        + lambda_rew * l_rew
        + lambda_cont * l_cont
        + lambda_idm * l_idm
        + 0.5 * lambda_idm * l_pred_idm
        + lambda_svreg * l_svreg
        + l_coord_weight * l_coord
        + l_m_reg
    )
    stats = {
        "wm_loss": float(total.item()),
        "wm_dyn": float(l_dyn.item()),
        "wm_dyn_rel": float(l_dyn_rel.item()),
        "wm_cos": float(wm_cos_val),
        "wm_pred_idm": float(l_pred_idm.item()),
        "wm_router": float(l_router.item()),
        "wm_rew": float(l_rew.item()),
        "wm_cont": float(l_cont.item()),
        "wm_idm": float(l_idm.item()),
        "wm_svreg": float(l_svreg.item()),
        "wm_coord": float(l_coord.item()),
    }
    return total, stats


# ---------------------------------------------------------------------------
# Phase 1 Replay Storage: O(1) Raw Trajectories + Strict Data Boundaries
# ---------------------------------------------------------------------------


@dataclass
class CommandedAttempt:
    """Single REAL commanded k-step skill attempt (exclusively for Feasibility Ensemble d_hat).

    Hindsight pairs are NEVER converted into CommandedAttempt objects (prevents 0.0 arrival-error leakage).
    """

    z_start: np.ndarray        # [d_z]
    z_cmd: np.ndarray          # [d_z] = z_start + dz_drift + dz_ctrl (absolute target for Skill & real arrival)
    arrival_dist: float        # ||z_{t+k} - z_cmd||_2
    dial_profile: str = "random"
    episode_id: int = -1
    dir_cos: float = 0.0       # cos(z_cmd - z_start, z_{t+k} - z_start) in [-1, 1]
    cmd_sat: float = 0.0       # 1.0 if ||dz_ctrl||_2 > 4.0 * r_k else 0.0
    dz_ctrl: np.ndarray | None = None  # [d_z] pure control residual emitted by Strategy S(z_start)
    ctrl_cos: float = 0.0      # cos(dz_ctrl, (z_{t+k} - z_start) - dz_drift) in [-1, 1]


@dataclass
class MacroTransition:
    """Single k-step macro-transition for Strategy Critic Q(z_tau, dz_tau, S) MC+TD+RankNet training."""

    z_tau: np.ndarray          # [d_z]
    dz_tau: np.ndarray         # [d_z]
    r_k: float                 # sum_{j=0}^{m-1} gamma^j r_{tau+j}
    z_next: np.ndarray         # [d_z] at tau + m
    done: float                # 1.0 at terminal/horizon end, else 0.0
    steps_taken: int           # actual steps m in [1, k]
    strategy_id: int           # index into strategy parameter table
    dial_profile: str = "random"
    episode_id: int = -1
    rtg: float = 0.0           # exact empirical return-to-go from tau to episode end
    is_init: bool = False      # True if this is the first macro-transition (tau=0) of the episode
    tau: float = 0.0           # normalized episode time at transition start in [0, 1]
    tau_next: float = 0.0      # normalized episode time at transition end in [0, 1]


@dataclass
class EpisodeTrajectory:
    """Raw trajectory stored with O(1) overhead (no materialized hindsight pairs)."""

    episode_id: int
    obs: np.ndarray            # [T + 1, d_obs] (includes final obs_{T})
    act_vec: np.ndarray        # [T, d_act] (normalized continuous [-1,1] or one-hot discrete)
    act_raw: np.ndarray        # [T, d_act] float32 (continuous) or [T] int64 (discrete)
    rew: np.ndarray            # [T]
    done: np.ndarray           # [T] (1.0 on true termination)
    z: np.ndarray              # [T + 1, d_z] anchored MoP-JEPA latent beliefs
    total_return: float
    dial_profile: str = "random"
    strategy_id: int = -1
    attempts: list[CommandedAttempt] = field(default_factory=list)
    macro_transitions: list[MacroTransition] = field(default_factory=list)
    max_episode_steps: int | None = None

    @property
    def length(self) -> int:
        return int(self.rew.shape[0])


class Phase1ReplayBuffer:
    """Replay buffer separating:
    1. Long raw trajectory buffer (for MoP-JEPA & Skill Layer WGCSL + Contrastive Action Lift)
    2. Recency-windowed real commanded attempts (exclusively for Feasibility Ensemble d_hat)
    3. Recency-windowed k-step macro-transitions + strategy weight table (for Strategy Critic Q)
    """

    def __init__(
        self,
        *,
        max_episodes: int = 2000,
        critic_recency_episodes: int = 300,
        feas_recency_episodes: int = 300,
    ):
        self.max_episodes = max(10, int(max_episodes))
        self.critic_recency_episodes = max(10, int(critic_recency_episodes))
        self.feas_recency_episodes = max(10, int(feas_recency_episodes))

        self.episodes: list[EpisodeTrajectory] = []
        self.strategy_params: dict[int, np.ndarray] = {}
        self._next_ep_id: int = 0
        self._next_strat_id: int = 0

    def register_strategy(self, flat_params: np.ndarray | torch.Tensor) -> int:
        sid = self._next_strat_id
        self._next_strat_id += 1
        if isinstance(flat_params, torch.Tensor):
            arr = flat_params.detach().cpu().numpy().astype(np.float32, copy=True)
        else:
            arr = np.asarray(flat_params, dtype=np.float32).copy()
        self.strategy_params[sid] = arr
        return sid

    def add_episode(self, ep: EpisodeTrajectory) -> int:
        ep.episode_id = self._next_ep_id
        self._next_ep_id += 1
        for a in ep.attempts:
            a.episode_id = ep.episode_id
        for mt in ep.macro_transitions:
            mt.episode_id = ep.episode_id
        self.episodes.append(ep)
        if len(self.episodes) > self.max_episodes:
            dropped = self.episodes.pop(0)
            # Prune strategy weights that are no longer referenced by any stored episode
            if dropped.strategy_id >= 0:
                still_used = any(e.strategy_id == dropped.strategy_id for e in self.episodes)
                if not still_used:
                    self.strategy_params.pop(dropped.strategy_id, None)
        return ep.episode_id

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def total_env_steps(self) -> int:
        return sum(e.length for e in self.episodes)

    @torch.no_grad()
    def refresh_latents(
        self,
        wm: MoPJEPAWorldModel,
        device: torch.device | str = "cpu",
        *,
        batch_size: int = 64,
    ) -> None:
        """Re-encode stored raw episodes under updated MoP-JEPA EMA belief (batched by length)."""
        if not self.episodes:
            return
        dev = torch.device(device)
        wm.eval()
        # Sort episode indices by length so padded mini-batches waste minimal compute
        order = sorted(range(len(self.episodes)), key=lambda i: self.episodes[i].length)
        bs = max(1, int(batch_size))
        d_obs = self.episodes[0].obs.shape[1]
        d_act = self.episodes[0].act_vec.shape[1]

        for start in range(0, len(order), bs):
            chunk_idxs = order[start : start + bs]
            chunk_eps = [self.episodes[i] for i in chunk_idxs]
            B_c = len(chunk_eps)
            max_tp1 = max(ep.length + 1 for ep in chunk_eps)
            obs_b = np.zeros((B_c, max_tp1, d_obs), dtype=np.float32)
            act_b = np.zeros((B_c, max_tp1, d_act), dtype=np.float32)
            is_first_b = np.zeros((B_c, max_tp1), dtype=np.float32)
            is_first_b[:, 0] = 1.0
            for bi, ep in enumerate(chunk_eps):
                T = ep.length
                obs_b[bi, : T + 1] = ep.obs
                act_b[bi, :T] = ep.act_vec
            obs_t = torch.from_numpy(obs_b).to(dev)
            act_t = torch.from_numpy(act_b).to(dev)
            is_first_t = torch.from_numpy(is_first_b).to(dev)
            z_b, _, _, _ = wm.encode_sequence(obs_t, act_t, is_first_t, use_ema=True)
            z_np = z_b.cpu().numpy().astype(np.float32)
            for bi, ep in enumerate(chunk_eps):
                T = ep.length
                ep.z = z_np[bi, : T + 1].copy()
                # Refresh macro-transition anchor/next latents from refreshed ep.z so Critic
                # history replay stays aligned with live MoP-JEPA coordinates.
                t_cur = 0
                for mt in ep.macro_transitions:
                    t_next = min(T, t_cur + max(1, int(mt.steps_taken)))
                    mt.z_tau = ep.z[t_cur].copy()
                    mt.z_next = ep.z[t_next].copy()
                    t_cur = t_next

    def sample_wm_sequences(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
        device: torch.device | str = "cpu",
        *,
        recency_episodes: int | None = None,
        recency_frac: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        """Sample fixed-length sequence chunks for MoP-JEPA updates.

        When `recency_episodes` is provided and the buffer has grown beyond it, mixes
        `recency_frac` sequences from recent episodes (so MoP-JEPA stays accurate on newly
        discovered good states) with `1 - recency_frac` from full replay (preventing forgetting).
        """
        valid_eps = [e for e in self.episodes if e.length >= 2]
        if not valid_eps:
            raise RuntimeError("Replay buffer has no episodes with length >= 2 for MoP-JEPA sampling.")

        d_obs = valid_eps[0].obs.shape[1]
        d_act = valid_eps[0].act_vec.shape[1]
        L = int(seq_len)

        obs_b = np.zeros((batch_size, L, d_obs), dtype=np.float32)
        act_b = np.zeros((batch_size, L, d_act), dtype=np.float32)
        rew_b = np.zeros((batch_size, L), dtype=np.float32)
        cont_b = np.ones((batch_size, L), dtype=np.float32)
        is_first_b = np.zeros((batch_size, L), dtype=np.float32)

        n_valid = len(valid_eps)
        if recency_episodes is not None and int(recency_episodes) > 0 and n_valid > int(recency_episodes) and recency_frac > 0.0:
            n_rec = int(round(batch_size * float(np.clip(recency_frac, 0.0, 1.0))))
            n_all = batch_size - n_rec
            rec_start = n_valid - int(recency_episodes)
            idx_rec = rng.integers(rec_start, n_valid, size=n_rec) if n_rec > 0 else np.empty(0, dtype=np.int64)
            idx_all = rng.integers(0, n_valid, size=n_all) if n_all > 0 else np.empty(0, dtype=np.int64)
            ep_indices = np.concatenate([idx_rec, idx_all], axis=0)
        else:
            ep_indices = rng.integers(0, n_valid, size=batch_size)
        for i, ei in enumerate(ep_indices):
            ep = valid_eps[int(ei)]
            T = ep.length
            if T >= L:
                start = int(rng.integers(0, T - L + 1))
                obs_b[i] = ep.obs[start : start + L]
                act_b[i] = ep.act_vec[start : start + L]
                rew_b[i] = ep.rew[start : start + L]
                cont_b[i] = 1.0 - ep.done[start : start + L]
                if start == 0:
                    is_first_b[i, 0] = 1.0
            else:
                # Pad shorter episode by repeating/restarting cleanly with is_first marker
                pos = 0
                while pos < L:
                    take = min(T, L - pos)
                    obs_b[i, pos : pos + take] = ep.obs[:take]
                    act_b[i, pos : pos + take] = ep.act_vec[:take]
                    rew_b[i, pos : pos + take] = ep.rew[:take]
                    cont_b[i, pos : pos + take] = 1.0 - ep.done[:take]
                    is_first_b[i, pos] = 1.0
                    pos += take

        dev = torch.device(device)
        return {
            "obs": torch.from_numpy(obs_b).to(dev),
            "act": torch.from_numpy(act_b).to(dev),
            "rew": torch.from_numpy(rew_b).to(dev),
            "cont": torch.from_numpy(cont_b).to(dev),
            "is_first": torch.from_numpy(is_first_b).to(dev),
        }

    def sample_recent_states(
        self,
        num_states: int,
        rng: np.random.Generator,
        *,
        recency_episodes: int | None = None,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Sample anchored latent states z_t from recent episodes (for Architect & behavioral diversity)."""
        win = self.episodes[-int(recency_episodes) :] if recency_episodes else self.episodes
        if not win:
            raise RuntimeError("No episodes in replay buffer.")
        d_z = win[0].z.shape[1]
        out = np.zeros((num_states, d_z), dtype=np.float32)
        ep_idx = rng.integers(0, len(win), size=num_states)
        for i, ei in enumerate(ep_idx):
            ep = win[int(ei)]
            t = int(rng.integers(0, ep.length))
            out[i] = ep.z[t]
        return torch.from_numpy(out).to(torch.device(device))

    def sample_recent_init_states(
        self,
        num_states: int,
        rng: np.random.Generator,
        *,
        recency_episodes: int | None = None,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Sample real episode start states z_0 (exact tau = 0.0) from recent episodes."""
        win = self.episodes[-int(recency_episodes) :] if recency_episodes else self.episodes
        if not win:
            raise RuntimeError("No episodes in replay buffer.")
        d_z = win[0].z.shape[1]
        out = np.zeros((num_states, d_z), dtype=np.float32)
        ep_idx = rng.integers(0, len(win), size=num_states)
        for i, ei in enumerate(ep_idx):
            out[i] = win[int(ei)].z[0]
        return torch.from_numpy(out).to(torch.device(device))

    @torch.no_grad()
    def sample_recent_wm_anchors(
        self,
        wm: MoPJEPAWorldModel,
        num_states: int,
        rng: np.random.Generator,
        *,
        recency_episodes: int | None = None,
        warmup_len: int = 6,
        macro_k: int = 1,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        """Sample recent real anchor states with MoP-JEPA EMA belief `(z, e, h)`, `tau`, and real `dz_real`.

        Used by the Strategy Architect's closed-loop WM rehearsal & manifold-realism telemetry.
        """
        win = self.episodes[-int(recency_episodes) :] if recency_episodes else self.episodes
        valid = [ep for ep in win if ep.length >= 1]
        if not valid:
            raise RuntimeError("No valid episodes in replay buffer.")
        M = int(num_states)
        L = max(1, int(warmup_len))
        k_step = max(1, int(macro_k))
        d_obs = valid[0].obs.shape[1]
        d_act = valid[0].act_vec.shape[1]
        d_z = valid[0].z.shape[1]

        obs_b = np.zeros((M, L, d_obs), dtype=np.float32)
        act_b = np.zeros((M, L, d_act), dtype=np.float32)
        is_first_b = np.zeros((M, L), dtype=np.float32)
        dz_real_b = np.zeros((M, d_z), dtype=np.float32)
        act_real_b = np.zeros((M, d_act), dtype=np.float32)
        tau_b = np.zeros((M,), dtype=np.float32)

        ep_idx = rng.integers(0, len(valid), size=M)
        for i, ei in enumerate(ep_idx):
            ep = valid[int(ei)]
            t = int(rng.integers(0, ep.length))
            take = min(t + 1, L)
            start = t + 1 - take
            pad = L - take
            obs_b[i, pad:] = ep.obs[start : t + 1]
            if take > 1:
                act_b[i, pad : L - 1] = ep.act_vec[start:t]
            is_first_b[i, pad] = 1.0
            t_next = min(t + k_step, ep.length)
            dz_real_b[i] = ep.z[t_next] - ep.z[t]
            act_real_b[i] = ep.act_vec[t]
            tau_b[i] = compute_time_feature(t, getattr(ep, "max_episode_steps", None))

        dev = torch.device(device)
        z_seq, h_seq, e_seq, _ = wm.encode_sequence(
            torch.from_numpy(obs_b).to(dev),
            torch.from_numpy(act_b).to(dev),
            torch.from_numpy(is_first_b).to(dev),
            use_ema=True,
        )
        return {
            "z": z_seq[:, -1],
            "e": e_seq[:, -1],
            "h": h_seq[:, -1],
            "dz_real": torch.from_numpy(dz_real_b).to(dev),
            "act_real": torch.from_numpy(act_real_b).to(dev),
            "tau": torch.from_numpy(tau_b).to(dev),
        }

    def get_recent_attempts(self, recency_episodes: int | None = None) -> list[CommandedAttempt]:
        """Return ONLY real commanded attempts from the recency window (zero hindsight pairs)."""
        w = int(recency_episodes if recency_episodes is not None else self.feas_recency_episodes)
        recent = self.episodes[-w:]
        attempts: list[CommandedAttempt] = []
        for ep in recent:
            attempts.extend(ep.attempts)
        return attempts

    def sample_commanded_attempts(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        recency_episodes: int | None = None,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        """Sample a minibatch of REAL commanded attempts for Feasibility Ensemble d_hat in O(episodes + B)."""
        w = int(recency_episodes if recency_episodes is not None else self.feas_recency_episodes)
        valid_eps = [ep for ep in self.episodes[-w:] if ep.attempts]
        if not valid_eps:
            raise RuntimeError("No real commanded attempts stored yet.")
        counts = np.fromiter((len(ep.attempts) for ep in valid_eps), dtype=np.int64, count=len(valid_eps))
        cum = np.cumsum(counts)
        total = int(cum[-1])
        flat_idx = rng.integers(0, total, size=int(batch_size))
        ep_idxs = np.searchsorted(cum, flat_idx, side="right")
        starts = cum - counts
        local_idxs = flat_idx - starts[ep_idxs]
        chosen = [valid_eps[int(ei)].attempts[int(li)] for ei, li in zip(ep_idxs, local_idxs)]
        z_start = np.stack([a.z_start for a in chosen], axis=0)
        z_cmd = np.stack([a.z_cmd for a in chosen], axis=0)
        z_ctrl_cmd = np.stack(
            [a.z_start + a.dz_ctrl if getattr(a, "dz_ctrl", None) is not None else a.z_cmd for a in chosen],
            axis=0,
        )
        dist = np.array([a.arrival_dist for a in chosen], dtype=np.float32)
        dev = torch.device(device)
        return {
            "z_start": torch.from_numpy(z_start).to(dev),
            "z_cmd": torch.from_numpy(z_cmd).to(dev),
            "z_ctrl_cmd": torch.from_numpy(z_ctrl_cmd).to(dev),
            "arrival_dist": torch.from_numpy(dist).to(dev),
        }

    def get_recent_macro_transitions(self, recency_episodes: int | None = None) -> list[MacroTransition]:
        """Return k-step macro-transitions from the critic's recency window."""
        w = int(recency_episodes if recency_episodes is not None else self.critic_recency_episodes)
        recent = self.episodes[-w:]
        transitions: list[MacroTransition] = []
        for ep in recent:
            for mt in ep.macro_transitions:
                if mt.strategy_id in self.strategy_params:
                    transitions.append(mt)
        return transitions

    def sample_recent_rtgs(
        self,
        num_samples: int,
        rng: np.random.Generator,
        *,
        recency_episodes: int | None = None,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Sample recent macro-transition RTGs in O(episodes + N) to calibrate linear Critic standardization."""
        w = int(recency_episodes if recency_episodes is not None else self.critic_recency_episodes)
        valid_eps = [
            ep
            for ep in self.episodes[-w:]
            if ep.macro_transitions and ep.macro_transitions[0].strategy_id in self.strategy_params
        ]
        if not valid_eps:
            return torch.empty(0, dtype=torch.float32, device=torch.device(device))
        counts = np.fromiter((len(ep.macro_transitions) for ep in valid_eps), dtype=np.int64, count=len(valid_eps))
        cum = np.cumsum(counts)
        total = int(cum[-1])
        n = min(int(num_samples), total)
        flat_idx = rng.integers(0, total, size=n)
        ep_idxs = np.searchsorted(cum, flat_idx, side="right")
        starts = cum - counts
        local_idxs = flat_idx - starts[ep_idxs]
        vals = np.fromiter(
            (
                float(getattr(valid_eps[int(ei)].macro_transitions[int(li)], "rtg", valid_eps[int(ei)].macro_transitions[int(li)].r_k))
                for ei, li in zip(ep_idxs, local_idxs)
            ),
            dtype=np.float32,
            count=n,
        )
        return torch.from_numpy(vals).to(torch.device(device))

    def sample_macro_batch(
        self,
        num_strategies: int,
        transitions_per_strategy: int,
        rng: np.random.Generator,
        *,
        recency_episodes: int | None = None,
        fresh_frac: float = 0.0,
        fresh_episodes: int = 64,
        history_frac: float = 0.0,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        """Sample a policy-grouped batch of k-step macro-transitions in O(episodes + B * M).

        Samples distinct strategies without replacement when possible (maximizing pairwise
        RankNet contrast), mixing:
          - `fresh_frac` strategies from the most recent `fresh_episodes` episodes (fast adaptation),
          - `history_frac` strategies from the full episode buffer (persistent cross-policy contrast),
          - remainder from the recency window `recency_episodes`.
        """
        w = int(recency_episodes if recency_episodes is not None else self.critic_recency_episodes)
        recent = self.episodes[-w:]
        eps_by_sid: dict[int, list[EpisodeTrajectory]] = {}
        fresh_cut = max(0, len(recent) - int(fresh_episodes)) if int(fresh_episodes) > 0 else len(recent)
        fresh_sids_set: set[int] = set()
        for idx_ep, ep in enumerate(recent):
            if not ep.macro_transitions:
                continue
            sid0 = ep.macro_transitions[0].strategy_id
            if sid0 not in self.strategy_params:
                continue
            eps_by_sid.setdefault(sid0, []).append(ep)
            if idx_ep >= fresh_cut:
                fresh_sids_set.add(sid0)

        if not eps_by_sid:
            raise RuntimeError("No macro transitions stored in critic recency window.")

        hf = float(np.clip(history_frac, 0.0, 1.0))
        hist_eps_by_sid: dict[int, list[EpisodeTrajectory]] = {}
        if hf > 0.0 and len(self.episodes) > len(recent):
            for ep in self.episodes[:-w]:
                if not ep.macro_transitions:
                    continue
                sid0 = ep.macro_transitions[0].strategy_id
                if sid0 not in self.strategy_params or sid0 in eps_by_sid:
                    continue
                hist_eps_by_sid.setdefault(sid0, []).append(ep)

        sids = list(eps_by_sid.keys())
        B = int(num_strategies)
        M = int(transitions_per_strategy)
        ff = float(np.clip(fresh_frac, 0.0, 1.0))
        chosen_sids: list[int] = []
        chosen_set: set[int] = set()

        if ff > 0.0 and fresh_sids_set:
            fresh_sids = [s for s in sids if s in fresh_sids_set]
            n_fresh = min(len(fresh_sids), int(round(B * ff)))
            if n_fresh > 0:
                chosen_fresh = [fresh_sids[int(i)] for i in rng.choice(len(fresh_sids), size=n_fresh, replace=False)]
                chosen_sids.extend(chosen_fresh)
                chosen_set.update(chosen_fresh)

        if hf > 0.0 and hist_eps_by_sid and len(chosen_sids) < B:
            hist_sids = list(hist_eps_by_sid.keys())
            n_hist = min(len(hist_sids), B - len(chosen_sids), int(round(B * hf)))
            if n_hist > 0:
                chosen_hist = [hist_sids[int(i)] for i in rng.choice(len(hist_sids), size=n_hist, replace=False)]
                chosen_sids.extend(chosen_hist)
                chosen_set.update(chosen_hist)

        n_rem = B - len(chosen_sids)
        if n_rem > 0:
            rem_sids = [s for s in sids if s not in chosen_set]
            if len(rem_sids) >= n_rem:
                chosen_rem = [rem_sids[int(i)] for i in rng.choice(len(rem_sids), size=n_rem, replace=False)]
            else:
                pool_all = sids + list(hist_eps_by_sid.keys())
                chosen_rem = [pool_all[int(i)] for i in rng.integers(0, len(pool_all), size=n_rem)]
            chosen_sids.extend(chosen_rem)

        all_eps_lookup = eps_by_sid if not hist_eps_by_sid else {**eps_by_sid, **hist_eps_by_sid}
        d_z = all_eps_lookup[chosen_sids[0]][0].macro_transitions[0].z_tau.shape[0]
        d_cmd = all_eps_lookup[chosen_sids[0]][0].macro_transitions[0].dz_tau.shape[0]
        params_list = [self.strategy_params[sid] for sid in chosen_sids]
        flat_params = np.stack(params_list, axis=0)

        z_tau = np.zeros((B, M, d_z), dtype=np.float32)
        dz_tau = np.zeros((B, M, d_cmd), dtype=np.float32)
        r_k = np.zeros((B, M), dtype=np.float32)
        z_next = np.zeros((B, M, d_z), dtype=np.float32)
        done = np.zeros((B, M), dtype=np.float32)
        steps_taken = np.zeros((B, M), dtype=np.float32)
        rtg = np.zeros((B, M), dtype=np.float32)
        tau = np.zeros((B, M), dtype=np.float32)
        tau_next = np.zeros((B, M), dtype=np.float32)

        init_z = np.zeros((B, d_z), dtype=np.float32)
        init_dz = np.zeros((B, d_cmd), dtype=np.float32)
        init_rtg = np.zeros((B,), dtype=np.float32)
        init_tau = np.zeros((B,), dtype=np.float32)

        for bi, sid in enumerate(chosen_sids):
            ep_pool = all_eps_lookup[sid]
            if len(ep_pool) == 1:
                mts = ep_pool[0].macro_transitions
                idxs = rng.integers(0, len(mts), size=M)
                for mi, ti in enumerate(idxs):
                    mt = mts[int(ti)]
                    z_tau[bi, mi] = mt.z_tau
                    dz_tau[bi, mi] = mt.dz_tau
                    r_k[bi, mi] = mt.r_k
                    z_next[bi, mi] = mt.z_next
                    done[bi, mi] = mt.done
                    steps_taken[bi, mi] = float(mt.steps_taken)
                    rtg[bi, mi] = float(getattr(mt, "rtg", mt.r_k))
                    tau[bi, mi] = float(getattr(mt, "tau", 0.0))
                    tau_next[bi, mi] = float(getattr(mt, "tau_next", 0.0))
                mt0 = mts[0]
            else:
                counts = np.fromiter((len(ep.macro_transitions) for ep in ep_pool), dtype=np.int64, count=len(ep_pool))
                cum = np.cumsum(counts)
                flat_idx = rng.integers(0, int(cum[-1]), size=M)
                ep_idxs = np.searchsorted(cum, flat_idx, side="right")
                starts = cum - counts
                local_idxs = flat_idx - starts[ep_idxs]
                for mi in range(M):
                    mt = ep_pool[int(ep_idxs[mi])].macro_transitions[int(local_idxs[mi])]
                    z_tau[bi, mi] = mt.z_tau
                    dz_tau[bi, mi] = mt.dz_tau
                    r_k[bi, mi] = mt.r_k
                    z_next[bi, mi] = mt.z_next
                    done[bi, mi] = mt.done
                    steps_taken[bi, mi] = float(mt.steps_taken)
                    rtg[bi, mi] = float(getattr(mt, "rtg", mt.r_k))
                    tau[bi, mi] = float(getattr(mt, "tau", 0.0))
                    tau_next[bi, mi] = float(getattr(mt, "tau_next", 0.0))
                mt0 = ep_pool[int(rng.integers(0, len(ep_pool)))].macro_transitions[0]

            init_z[bi] = mt0.z_tau
            init_dz[bi] = mt0.dz_tau
            init_rtg[bi] = float(getattr(mt0, "rtg", mt0.r_k))
            init_tau[bi] = float(getattr(mt0, "tau", 0.0))

        dev = torch.device(device)
        return {
            "flat_params": torch.from_numpy(flat_params).to(dev),
            "z_tau": torch.from_numpy(z_tau).to(dev),
            "dz_tau": torch.from_numpy(dz_tau).to(dev),
            "r_k": torch.from_numpy(r_k).to(dev),
            "z_next": torch.from_numpy(z_next).to(dev),
            "done": torch.from_numpy(done).to(dev),
            "steps_taken": torch.from_numpy(steps_taken).to(dev),
            "rtg": torch.from_numpy(rtg).to(dev),
            "tau": torch.from_numpy(tau).to(dev),
            "tau_next": torch.from_numpy(tau_next).to(dev),
            "init_z": torch.from_numpy(init_z).to(dev),
            "init_dz": torch.from_numpy(init_dz).to(dev),
            "init_rtg": torch.from_numpy(init_rtg).to(dev),
            "init_tau": torch.from_numpy(init_tau).to(dev),
        }

    def sample_flat_macro_transitions(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        recency_episodes: int | None = None,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        """Sample flat real k-step MacroTransitions in O(episodes + B) for Jumpy Macro Predictor."""
        w = int(recency_episodes if recency_episodes is not None else self.critic_recency_episodes)
        valid_eps = [
            ep
            for ep in self.episodes[-w:]
            if ep.macro_transitions and ep.macro_transitions[0].strategy_id in self.strategy_params
        ]
        if not valid_eps:
            raise RuntimeError("No macro transitions stored yet.")
        counts = np.fromiter((len(ep.macro_transitions) for ep in valid_eps), dtype=np.int64, count=len(valid_eps))
        cum = np.cumsum(counts)
        flat_idx = rng.integers(0, int(cum[-1]), size=int(batch_size))
        ep_idxs = np.searchsorted(cum, flat_idx, side="right")
        starts = cum - counts
        local_idxs = flat_idx - starts[ep_idxs]
        chosen = [valid_eps[int(ei)].macro_transitions[int(li)] for ei, li in zip(ep_idxs, local_idxs)]
        z_tau = np.stack([mt.z_tau for mt in chosen], axis=0)
        dz_tau = np.stack([mt.dz_tau for mt in chosen], axis=0)
        z_next = np.stack([mt.z_next for mt in chosen], axis=0)
        r_k = np.array([mt.r_k for mt in chosen], dtype=np.float32)
        done = np.array([mt.done for mt in chosen], dtype=np.float32)
        steps_taken = np.array([float(mt.steps_taken) for mt in chosen], dtype=np.float32)
        dev = torch.device(device)
        return {
            "z_tau": torch.from_numpy(z_tau).to(dev),
            "dz_tau": torch.from_numpy(dz_tau).to(dev),
            "z_next": torch.from_numpy(z_next).to(dev),
            "r_k": torch.from_numpy(r_k).to(dev),
            "done": torch.from_numpy(done).to(dev),
            "steps_taken": torch.from_numpy(steps_taken).to(dev),
        }

    def sample_crash_rewind_states(
        self,
        num_states: int,
        rng: np.random.Generator,
        *,
        rewind_window: int = 16,
        crash_frac: float = 0.35,
        recency_episodes: int | None = None,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Mix replay states with Crash-Rewound states shortly before real failures (`ep.done[-1] > 0.5`).

        Enables imagined branching shortly before real crashes to test alternative recovery paths.
        Falls back cleanly to uniform recent states if no terminated episodes exist yet.
        """
        win = self.episodes[-int(recency_episodes) :] if recency_episodes else self.episodes
        if not win:
            raise RuntimeError("No episodes in replay buffer.")
        crash_eps = [e for e in win if e.length >= 2 and float(e.done[-1]) > 0.5]
        n_crash = int(round(int(num_states) * float(crash_frac))) if crash_eps else 0
        n_uniform = int(num_states) - n_crash

        d_z = win[0].z.shape[1]
        parts: list[np.ndarray] = []
        if n_uniform > 0:
            u_out = np.empty((n_uniform, d_z), dtype=np.float32)
            ep_idx = rng.integers(0, len(win), size=n_uniform)
            for i, ei in enumerate(ep_idx):
                ep = win[int(ei)]
                u_out[i] = ep.z[int(rng.integers(0, ep.length))]
            parts.append(u_out)

        if n_crash > 0:
            c_out = np.empty((n_crash, d_z), dtype=np.float32)
            ep_idx = rng.integers(0, len(crash_eps), size=n_crash)
            w_rew = max(2, int(rewind_window))
            for i, ei in enumerate(ep_idx):
                ep = crash_eps[int(ei)]
                lo = max(0, ep.length - w_rew)
                hi = max(lo + 1, ep.length - 1)
                t = int(rng.integers(lo, hi))
                c_out[i] = ep.z[t]
            parts.append(c_out)

        out = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        return torch.from_numpy(out).to(torch.device(device))

    def sample_crash_rewind_sequences(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
        *,
        rewind_window: int = 16,
        crash_frac: float = 0.35,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        """Sample sequence prefixes whose end states include `crash_frac` pre-crash rewind anchors."""
        valid = [e for e in self.episodes if e.length >= 2]
        if not valid:
            raise RuntimeError("No valid episodes for sequence sampling.")
        crash_eps = [e for e in valid if float(e.done[-1]) > 0.5]
        n_crash = int(round(int(batch_size) * float(crash_frac))) if crash_eps else 0
        n_uniform = int(batch_size) - n_crash

        if n_crash <= 0:
            return self.sample_wm_sequences(batch_size, seq_len, rng, device=device)

        base = self.sample_wm_sequences(max(1, n_uniform), seq_len, rng, device="cpu") if n_uniform > 0 else None
        d_obs = valid[0].obs.shape[1]
        d_act = valid[0].act_vec.shape[1]
        L = int(seq_len)
        obs_c = np.zeros((n_crash, L, d_obs), dtype=np.float32)
        act_c = np.zeros((n_crash, L, d_act), dtype=np.float32)
        rew_c = np.zeros((n_crash, L), dtype=np.float32)
        cont_c = np.ones((n_crash, L), dtype=np.float32)
        first_c = np.zeros((n_crash, L), dtype=np.float32)

        w_rew = max(2, int(rewind_window))
        ep_idx = rng.integers(0, len(crash_eps), size=n_crash)
        for i, ei in enumerate(ep_idx):
            ep = crash_eps[int(ei)]
            T = ep.length
            lo = max(0, T - w_rew)
            hi = max(lo + 1, T - 1)
            end_t = int(rng.integers(lo, hi))  # anchor step shortly before crash
            start = max(0, end_t - L + 1)
            take = end_t - start + 1
            pad = L - take
            obs_c[i, pad:] = ep.obs[start : end_t + 1]
            act_c[i, pad:] = ep.act_vec[start : end_t + 1]
            rew_c[i, pad:] = ep.rew[start : end_t + 1]
            cont_c[i, pad:] = 1.0 - ep.done[start : end_t + 1]
            first_c[i, pad] = 1.0
            if pad > 0:
                first_c[i, :pad] = 1.0

        dev = torch.device(device)
        if base is None:
            return {
                "obs": torch.from_numpy(obs_c).to(dev),
                "act": torch.from_numpy(act_c).to(dev),
                "rew": torch.from_numpy(rew_c).to(dev),
                "cont": torch.from_numpy(cont_c).to(dev),
                "is_first": torch.from_numpy(first_c).to(dev),
            }
        return {
            "obs": torch.cat([base["obs"], torch.from_numpy(obs_c)], dim=0).to(dev),
            "act": torch.cat([base["act"], torch.from_numpy(act_c)], dim=0).to(dev),
            "rew": torch.cat([base["rew"], torch.from_numpy(rew_c)], dim=0).to(dev),
            "cont": torch.cat([base["cont"], torch.from_numpy(cont_c)], dim=0).to(dev),
            "is_first": torch.cat([base["is_first"], torch.from_numpy(first_c)], dim=0).to(dev),
        }
