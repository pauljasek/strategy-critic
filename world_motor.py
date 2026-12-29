"""Single-Objective, Modality-Appropriate World Model (WorldModel).

Vector/proprioceptive default:
  - Instantaneous state e_t = clip((symlog(o_t) - mu_0) / std_0, -5, 5) with frozen Step-0 stats (zero drift!).
  - Minimal-sufficient recurrent belief: h_t = GRU([e_t, a_{t-1}], h_{t-1}), m_t = tanh(W_m h_t) (small-init, no LN).
  - State readout: z_t = [e_t, m_t].
  - Residual stochastic dynamics through d_t = dyn_mlp([e_t, m_t, a_t]), discrete w_{t+1} (16x16 categorical, 1% unimix),
    e_hat_{t+1} = e_t + Pred([d_t, w_{t+1}]), r_hat & c_hat from [e_{t+1}, d_t].
  - Single loss: L_W = l_dyn + 0.1 * l_kl + l_rew + 0.5 * l_cont + 0.005 * l_m_reg.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from envs_stoch import SequenceBatch
from popart import PopArtScale, symlog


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


def unimix_probs(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    if unimix > 0.0:
        probs = (1.0 - unimix) * probs + (unimix / logits.shape[-1])
    return probs


def sample_cat_st(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    probs = unimix_probs(logits, unimix=unimix)
    flat = probs.reshape(-1, probs.shape[-1])
    idx = torch.multinomial(flat, num_samples=1).squeeze(-1)
    one_hot = F.one_hot(idx, num_classes=probs.shape[-1]).to(probs.dtype).view_as(probs)
    st = one_hot + (probs - probs.detach())
    return st.reshape(*logits.shape[:-2], logits.shape[-2] * logits.shape[-1])


def cat_kl(p_logits: torch.Tensor, q_logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    p = unimix_probs(p_logits, unimix=unimix).clamp(min=1e-8)
    q = unimix_probs(q_logits, unimix=unimix).clamp(min=1e-8)
    return (p * (p.log() - q.log())).sum(dim=(-2, -1))


def balanced_kl(
    q_logits: torch.Tensor,
    p_logits: torch.Tensor,
    *,
    free_bits: float = 1.0,
    dyn_weight: float = 0.8,
    unimix: float = 0.01,
) -> torch.Tensor:
    kl_dyn = cat_kl(q_logits.detach(), p_logits, unimix=unimix).clamp(min=free_bits).mean()
    kl_rep = cat_kl(q_logits, p_logits.detach(), unimix=unimix).clamp(min=free_bits).mean()
    return dyn_weight * kl_dyn + (1.0 - dyn_weight) * kl_rep


class WorldModel(nn.Module):
    """Minimal, zero-drift, belief-factored stochastic World Model."""

    def __init__(
        self,
        d_obs: int,
        d_act: int,
        *,
        d_m: int | None = None,
        d_h: int = 128,
        n_w: int = 16,
        k_w: int = 16,
    ):
        super().__init__()
        self.d_obs = int(d_obs)
        self.d_act = int(d_act)
        self.d_e = self.d_obs
        self.d_m = min(16, max(8, self.d_obs)) if d_m is None else int(d_m)
        self.d_z = self.d_e + self.d_m
        self.d_h = int(d_h)
        self.n_w = int(n_w)
        self.k_w = int(k_w)
        self.d_w = self.n_w * self.k_w

        # Frozen Step-0 observation statistics (symlog space -> zero coordinate drift)
        self.register_buffer("obs_mean", torch.zeros(self.d_obs))
        self.register_buffer("obs_std", torch.ones(self.d_obs))

        # Minimal-sufficient recurrent belief core (small-init W_m, no LayerNorm)
        self.gru = nn.GRUCell(self.d_e + self.d_act, self.d_h)
        self.m_proj = nn.Linear(self.d_h, self.d_m)
        with torch.no_grad():
            self.m_proj.weight.mul_(0.1)
            self.m_proj.bias.zero_()

        # Belief-factored residual stochastic dynamics
        self.dyn_mlp = _mlp(self.d_z + self.d_act, [self.d_h], self.d_h, final_ln=True)
        self.prior = _mlp(self.d_h, [128], self.d_w)
        self.post = _mlp(self.d_h + self.d_e, [128], self.d_w)
        self.pred_head = _mlp(self.d_h + self.d_w, [128], self.d_e)
        nn.init.normal_(self.pred_head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.pred_head[-1].bias)

        # PopArt Reward & Continue heads on [e_{t+1}, dyn_ctx_t]
        self.rew_trunk = _mlp(self.d_e + self.d_h, [128], 128)
        self.rew_out = nn.Linear(128, 1)
        self.rew_popart = PopArtScale()
        self.cont_head = _mlp(self.d_e + self.d_h, [64], 1)

    @torch.no_grad()
    def init_obs_stats(self, obs_all: torch.Tensor, *, var_floor: float = 0.1) -> None:
        """Freeze Step-0 symlog observation mean and smooth std sqrt(var + var_floor) from cold-start buffer."""
        s = symlog(obs_all.reshape(-1, self.d_obs).to(self.obs_mean.device, self.obs_mean.dtype))
        self.obs_mean.copy_(s.mean(dim=0))
        self.obs_std.copy_(torch.sqrt(s.var(dim=0, unbiased=False) + max(float(var_floor), 1e-4)))

    def encode_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """Zero-drift instantaneous state e_t in [-5, 5]^{d_e} (swappable for pixels later)."""
        return ((symlog(obs) - self.obs_mean) / self.obs_std).clamp(-5.0, 5.0)

    def step_belief(
        self,
        obs_t: torch.Tensor,
        a_prev: torch.Tensor,
        h_prev: torch.Tensor,
        *,
        is_first: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single online belief step: (o_t, a_{t-1}, h_{t-1}) -> (z_t, h_t, e_t)."""
        e_t = self.encode_obs(obs_t)
        if is_first:
            h_in = torch.zeros_like(h_prev)
            a_in = torch.zeros_like(a_prev)
        else:
            h_in = h_prev
            a_in = a_prev
        h_t = self.gru(torch.cat([e_t, a_in], dim=-1), h_in)
        m_t = torch.tanh(self.m_proj(h_t))
        z_t = torch.cat([e_t, m_t], dim=-1)
        return z_t, h_t, e_t

    def encode_sequence(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        is_first: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministic belief rollout over [B, T, d_obs] -> (z, h, e, m)."""
        B, T, _ = obs.shape
        device, dtype = obs.device, obs.dtype
        e = self.encode_obs(obs)  # [B, T, d_e]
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
            h_cur = self.gru(torch.cat([e[:, t], a_prev], dim=-1), h_prev)
            m_t = torch.tanh(self.m_proj(h_cur))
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
        a_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stochastic prior imagination step: (e_t, h_t, a_t) -> (e_hat_{t+1}, h_{t+1}, z_hat_{t+1}, r_hat, c_hat)."""
        m_t = torch.tanh(self.m_proj(h_t))
        d_t = self.dyn_mlp(torch.cat([e_t, m_t, a_t], dim=-1))
        p_logits = self.prior(d_t).view(h_t.shape[0], self.n_w, self.k_w)
        w_next = sample_cat_st(p_logits, unimix=0.01)
        e_next = (e_t + self.pred_head(torch.cat([d_t, w_next], dim=-1))).clamp(-5.0, 5.0)
        h_next = self.gru(torch.cat([e_next, a_t], dim=-1), h_t)
        m_next = torch.tanh(self.m_proj(h_next))
        z_next = torch.cat([e_next, m_next], dim=-1)
        rh_in = torch.cat([e_next, d_t], dim=-1)
        r_hat = self.rew_out(self.rew_trunk(rh_in)).squeeze(-1) * self.rew_popart.scale
        c_hat = torch.sigmoid(self.cont_head(rh_in)).squeeze(-1)
        return e_next, h_next, z_next, r_hat, c_hat


def compute_world_model_loss(
    wm: WorldModel,
    batch: SequenceBatch,
    *,
    update_popart: bool | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Single clean WorldModel loss: l_dyn + 0.1*l_kl + l_rew + 0.5*l_cont + 0.005*l_m_reg."""
    z, h, e, m = wm.encode_sequence(batch.obs, batch.act, batch.is_first)
    B, T, _ = batch.obs.shape
    valid = (1.0 - batch.is_first[:, 1:]).bool()  # [B, T-1]

    if valid.any() and T > 1:
        d_ctx = wm.dyn_mlp(torch.cat([e[:, :-1], m[:, :-1], batch.act[:, :-1]], dim=-1))  # [B, T-1, d_h]
        p_log = wm.prior(d_ctx).view(B, T - 1, wm.n_w, wm.k_w)
        q_log = wm.post(torch.cat([d_ctx, e[:, 1:].detach()], dim=-1)).view(B, T - 1, wm.n_w, wm.k_w)
        w_post = sample_cat_st(q_log, unimix=0.01)

        e_curr = e[:, :-1].detach()
        e_next = e[:, 1:].detach()
        e_hat = e_curr + wm.pred_head(torch.cat([d_ctx, w_post], dim=-1))
        l_dyn = 0.5 * (e_hat - e_next).pow(2).sum(dim=-1)[valid].mean()
        l_kl = balanced_kl(q_log[valid], p_log[valid], free_bits=1.0, dyn_weight=0.8)

        do_popart = wm.training if update_popart is None else bool(update_popart)
        rew_tgt = batch.rew[:, :-1][valid]
        if do_popart:
            s_rew = wm.rew_popart.update(rew_tgt, [wm.rew_out])
        else:
            s_rew = float(wm.rew_popart.scale.item())

        rh_in = torch.cat([e[:, 1:], d_ctx], dim=-1)
        r_pred_norm = wm.rew_out(wm.rew_trunk(rh_in)).squeeze(-1)
        l_rew = F.mse_loss(r_pred_norm[valid], rew_tgt / s_rew)
        c_logits = wm.cont_head(rh_in).squeeze(-1)[valid]
        c_tgt = batch.cont[:, :-1][valid]
        n_neg = (c_tgt < 0.5).sum()
        if int(n_neg.item()) > 0:
            n_pos = (c_tgt >= 0.5).sum().to(c_tgt.dtype)
            neg_w = (n_pos / n_neg.to(c_tgt.dtype).clamp(min=1.0)).clamp(1.0, 10.0)
            w_cont = torch.where(c_tgt < 0.5, neg_w, torch.ones_like(c_tgt))
            l_cont = (F.binary_cross_entropy_with_logits(c_logits, c_tgt, reduction="none") * w_cont).sum() / w_cont.sum()
        else:
            l_cont = F.binary_cross_entropy_with_logits(c_logits, c_tgt)

        with torch.no_grad():
            raw_kl = float(cat_kl(q_log[valid], p_log[valid], unimix=0.01).mean().item())
            e_mse_post = float((e_hat - e_next).pow(2)[valid].mean().item())
            w_prior = sample_cat_st(p_log, unimix=0.01)
            e_hat_prior = e_curr + wm.pred_head(torch.cat([d_ctx, w_prior], dim=-1))
            e_mse_prior = float((e_hat_prior - e_next).pow(2)[valid].mean().item())
    else:
        s_rew = float(wm.rew_popart.scale.item())
        l_dyn = torch.zeros((), device=z.device, dtype=z.dtype)
        l_kl = torch.zeros((), device=z.device, dtype=z.dtype)
        l_rew = torch.zeros((), device=z.device, dtype=z.dtype)
        l_cont = torch.zeros((), device=z.device, dtype=z.dtype)
        raw_kl = e_mse_post = e_mse_prior = 0.0

    l_m_reg = 0.005 * m.pow(2).sum(dim=-1).mean()
    total = l_dyn + 0.1 * l_kl + l_rew + 0.5 * l_cont + l_m_reg

    metrics = {
        "loss": float(total.item()),
        "l_dyn": float(l_dyn.item()),
        "l_kl": float(l_kl.item()),
        "raw_kl": raw_kl,
        "e_mse_post": e_mse_post,
        "e_mse_prior": e_mse_prior,
        "l_rew": float(l_rew.item()),
        "l_cont": float(l_cont.item()),
        "l_m_reg": float(l_m_reg.item()),
        "m_rms": float(m.detach().pow(2).mean().sqrt().item()),
        "rew_scale": s_rew,
    }
    return total, metrics
