"""Cold-start-initialized Scale-Only PopArt normalizer and symlog utilities."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Stationary symmetric logarithmic scaling: sign(x) * log(1 + |x|)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(y: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog: sign(y) * (exp(|y|) - 1)."""
    return torch.sign(y) * torch.expm1(torch.abs(y))


class PopArtScale(nn.Module):
    """Scale-only RMS PopArt normalizer shared across online AND target linear output layers.

    Initialize from the cold-start replay buffer via `init_from_targets(...)` before optimizer
    step 1 so Adam moments never experience a 1.0 -> 100.0 warmup shock.

    Note: Scale-only PopArt assumes targets straddle 0 (e.g. LunarLander, BipedalWalkerHardcore).
    For strictly shifted-cost tasks (e.g. Pendulum/Reacher), swap to shift-and-scale PopArt.
    """

    def __init__(self, beta: float = 0.01, min_scale: float = 1e-2):
        super().__init__()
        self.beta = float(beta)
        self.min_scale = float(min_scale)
        self.register_buffer("scale", torch.tensor(1.0, dtype=torch.float32))

    @torch.no_grad()
    def init_from_targets(
        self,
        targets: torch.Tensor,
        sync_peers: Sequence["PopArtScale"] | None = None,
    ) -> float:
        """Cold-start initialize scale directly from target RMS (no layer rescaling needed before step 1)."""
        if targets.numel() == 0:
            s_init = float(self.scale.item())
        else:
            s_init = max(
                self.min_scale,
                float(targets.detach().float().pow(2).mean().add(1e-4).sqrt().item()),
            )
        self.scale.fill_(s_init)
        if sync_peers is not None:
            for peer in sync_peers:
                peer.scale.fill_(s_init)
        return s_init

    @torch.no_grad()
    def update(
        self,
        targets: torch.Tensor,
        linear_layers: Sequence[nn.Linear],
        sync_peers: Sequence["PopArtScale"] | None = None,
    ) -> float:
        """Update RMS scale and rescale BOTH online and target output layers in lockstep.

        Never pass frozen prior layers (e.g. critic `prior_mlp`) into `linear_layers`.
        """
        s_old = float(self.scale.item())
        if targets.numel() == 0:
            return s_old
        s_batch = max(
            self.min_scale,
            float(targets.detach().float().pow(2).mean().add(1e-4).sqrt().item()),
        )
        s_new = max(self.min_scale, (1.0 - self.beta) * s_old + self.beta * s_batch)
        ratio = s_old / s_new
        for layer in linear_layers:
            layer.weight.mul_(ratio)
            if layer.bias is not None:
                layer.bias.mul_(ratio)
        self.scale.fill_(s_new)
        if sync_peers is not None:
            for peer in sync_peers:
                peer.scale.fill_(s_new)
        return s_new

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x / self.scale

    def denormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        return x_norm * self.scale


class SymlogTwoHot(nn.Module):
    """Scale-free symlog two-hot categorical regression (DreamerV3 / TD-MPC2).

    Maps arbitrary scalar targets x in [-symexp(vmax), +symexp(vmax)] into a two-hot
    distribution over `num_bins` linearly spaced bins in symlog space [vmin, vmax].
    Default: 101 bins in [-10.0, 10.0] (real range ~[-22,025, +22,025], symlog step 0.2).
    """

    def __init__(self, num_bins: int = 101, vmin: float = -10.0, vmax: float = 10.0):
        super().__init__()
        assert num_bins >= 3 and vmax > vmin
        self.num_bins = int(num_bins)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.delta = (self.vmax - self.vmin) / float(self.num_bins - 1)
        bins = torch.linspace(self.vmin, self.vmax, self.num_bins, dtype=torch.float32)
        self.register_buffer("bins", bins)
        self.register_buffer("bin_values", symexp(bins))
        # Scale-free observed symlog target range for masking unreachable extreme bins during FoG
        self.register_buffer("obs_symlog_min", torch.tensor(self.vmin, dtype=torch.float32))
        self.register_buffer("obs_symlog_max", torch.tensor(self.vmax, dtype=torch.float32))
        self.register_buffer("has_range", torch.tensor(0, dtype=torch.int64))

    @torch.no_grad()
    def update_range(
        self,
        x_real: torch.Tensor,
        *,
        sync_peers: Sequence["SymlogTwoHot"] | None = None,
    ) -> None:
        """Expand tracked observed symlog range from real targets (monotonic, scale-free)."""
        flat = x_real.detach().float().reshape(-1)
        if flat.numel() == 0:
            return
        y = symlog(flat).clamp(self.vmin, self.vmax)
        y_lo = float(y.min().item())
        y_hi = float(y.max().item())
        if int(self.has_range.item()) == 0:
            self.obs_symlog_min.fill_(y_lo)
            self.obs_symlog_max.fill_(y_hi)
            self.has_range.fill_(1)
        else:
            self.obs_symlog_min.fill_(min(float(self.obs_symlog_min.item()), y_lo))
            self.obs_symlog_max.fill_(max(float(self.obs_symlog_max.item()), y_hi))
        if sync_peers is not None:
            for peer in sync_peers:
                peer.obs_symlog_min.copy_(self.obs_symlog_min)
                peer.obs_symlog_max.copy_(self.obs_symlog_max)
                peer.has_range.copy_(self.has_range)

    def encode(self, x_real: torch.Tensor) -> torch.Tensor:
        """Encode real scalar targets `[...]` -> two-hot probabilities `[..., num_bins]`."""
        y = symlog(x_real.float()).clamp(self.vmin, self.vmax)
        pos = (y - self.vmin) / self.delta
        k_lo = pos.floor().long().clamp(0, self.num_bins - 2)
        k_hi = k_lo + 1
        w_hi = (pos - k_lo.to(pos.dtype)).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        out = torch.zeros(*x_real.shape, self.num_bins, device=x_real.device, dtype=torch.float32)
        out.scatter_(-1, k_lo.unsqueeze(-1), w_lo.unsqueeze(-1))
        out.scatter_(-1, k_hi.unsqueeze(-1), w_hi.unsqueeze(-1))
        return out.to(x_real.dtype)

    def decode(self, logits: torch.Tensor, *, pad_symlog: float = 1.5) -> torch.Tensor:
        """Decode logits `[..., num_bins]` -> exact real-space expectation `probs @ symexp(bins)`.

        When `has_range == 1`, masks bins outside `[obs_symlog_min - pad, obs_symlog_max + pad]`
        to prevent FoG actors from hijacking unreachable extreme bins (e.g., +/-22,025).
        """
        if int(self.has_range.item()) == 1 and pad_symlog >= 0.0:
            lo = self.obs_symlog_min - float(pad_symlog)
            hi = self.obs_symlog_max + float(pad_symlog)
            active = (self.bins >= lo) & (self.bins <= hi)
            if int(active.sum().item()) >= 2:
                logits = logits.masked_fill(~active, -1e9)
        probs = torch.softmax(logits, dim=-1)
        return (probs * self.bin_values.to(logits.dtype)).sum(dim=-1)

    def loss(self, logits: torch.Tensor, x_real: torch.Tensor) -> torch.Tensor:
        """Elementwise cross-entropy loss `[...]` between `logits [..., num_bins]` and `x_real [...]`."""
        target = self.encode(x_real.detach())
        log_probs = torch.log_softmax(logits, dim=-1)
        return -(target * log_probs).sum(dim=-1)

