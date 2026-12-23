from typing import Sequence
import math
import torch
import torch.nn as nn


ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}


class PolicyModel(nn.Module):
    """Configurable MLP policy network (default: CartPole-v1 standard 4 -> 64 -> 64 -> 2)."""

    def __init__(
        self,
        input_dim: int = 4,
        hidden_dims: Sequence[int] = (64, 64),
        action_dim: int = 2,
        activation: str = "tanh",
        orthogonal_init: bool = True,
        hidden_init_gain: float | None = None,
        output_init_gain: float = 1.0,
    ):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{activation}'. Choose from {list(ACTIVATIONS)}.")
        if len(hidden_dims) < 1:
            raise ValueError("hidden_dims must contain at least one hidden layer width.")

        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.action_dim = int(action_dim)
        self.activation_name = activation
        self.layer_dims = (self.input_dim, *self.hidden_dims, self.action_dim)

        act_cls = ACTIVATIONS[activation]
        self.layers = nn.ModuleList()
        self.activations = nn.ModuleList()
        for idx in range(len(self.layer_dims) - 1):
            self.layers.append(nn.Linear(self.layer_dims[idx], self.layer_dims[idx + 1]))
            if idx < len(self.layer_dims) - 2:
                self.activations.append(act_cls())

        if hidden_init_gain is None:
            hidden_init_gain = nn.init.calculate_gain(activation) if activation in ("tanh", "relu") else math.sqrt(2.0)

        self.hidden_init_gain = float(hidden_init_gain)
        self.output_init_gain = float(output_init_gain)
        if orthogonal_init:
            self.reset_parameters(
                hidden_gain=self.hidden_init_gain,
                output_gain=self.output_init_gain,
            )

    def reset_parameters(self, hidden_gain: float | None = None, output_gain: float | None = None) -> None:
        h_gain = self.hidden_init_gain if hidden_gain is None else float(hidden_gain)
        o_gain = self.output_init_gain if output_gain is None else float(output_gain)
        for idx, layer in enumerate(self.layers):
            gain = o_gain if idx == len(self.layers) - 1 else h_gain
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = state
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if idx < len(self.activations):
                x = self.activations[idx](x)
        return x

    def flatten_parameters(self) -> torch.Tensor:
        """Return a 1D differentiable vector containing all weights and biases in canonical layer order."""
        chunks = []
        for layer in self.layers:
            chunks.append(layer.weight.reshape(-1))
            chunks.append(layer.bias.reshape(-1))
        return torch.cat(chunks, dim=0)

    def load_flat_parameters(self, flat_params: torch.Tensor) -> None:
        """Copy parameters from a canonical 1D vector into this module without tracking gradients."""
        expected = self.num_parameters()
        if flat_params.numel() != expected:
            raise ValueError(f"Expected {expected} parameters, got {flat_params.numel()}.")
        cursor = 0
        with torch.no_grad():
            for layer in self.layers:
                w_size = layer.weight.numel()
                w = flat_params[cursor : cursor + w_size].view_as(layer.weight)
                layer.weight.copy_(w)
                cursor += w_size

                b_size = layer.bias.numel()
                b = flat_params[cursor : cursor + b_size].view_as(layer.bias)
                layer.bias.copy_(b)
                cursor += b_size

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
