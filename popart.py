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
