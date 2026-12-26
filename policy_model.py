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
        skip_connections: Sequence[tuple[int, int]] = (),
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
        self.edge_specs = tuple((1, 1, "linear") for _ in range(len(self.layer_dims) - 1))

        # Validate & canonicalize hidden-to-hidden equal-width identity residual skip connections (src -> dst)
        num_layers = len(self.layer_dims)
        clean_skips: list[tuple[int, int]] = []
        for s_raw, d_raw in skip_connections:
            src, dst = int(s_raw), int(d_raw)
            if not (0 < src < dst < num_layers - 1):
                raise ValueError(
                    f"Residual skip ({src}, {dst}) must satisfy 0 < src < dst < {num_layers - 1} (hidden-to-hidden)."
                )
            if self.layer_dims[src] != self.layer_dims[dst]:
                raise ValueError(
                    f"Residual skip ({src}, {dst}) requires equal widths, got {self.layer_dims[src]} vs {self.layer_dims[dst]}."
                )
            if (src, dst) not in clean_skips:
                clean_skips.append((src, dst))
        clean_skips.sort()
        self.skip_connections = tuple(clean_skips)
        self._incoming_skips: dict[int, tuple[int, ...]] = {}
        for src, dst in self.skip_connections:
            self._incoming_skips[dst] = self._incoming_skips.get(dst, ()) + (src,)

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
        if not self.skip_connections:
            for idx, layer in enumerate(self.layers):
                x = layer(x)
                if idx < len(self.activations):
                    x = self.activations[idx](x)
            return x
        h_cache: list[torch.Tensor] = [x]
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            dst_layer = idx + 1
            if idx < len(self.activations):
                x = self.activations[idx](x)
                srcs = self._incoming_skips.get(dst_layer)
                if srcs:
                    for s_l in srcs:
                        x = x + h_cache[s_l]
            h_cache.append(x)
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


class CNNPolicyModel(nn.Module):
    """Principled CNN + MLP policy network for image-observation environments (e.g., CarRacing-v3).

    Exposes exact channel/neuron graph metadata (`layer_dims`, `edge_specs`) so `PolicyGraphSpec`
    represents every Conv2d filter as a `(k_h, k_w)` spatial edge between channel nodes and the
    `AdaptiveAvgPool2d -> Linear` bridge as a `(p_h, p_w)` spatial edge preserving exact channel
    permutation equivariance across all conv and linear layers.
    """

    def __init__(
        self,
        in_channels: int = 3,
        conv_specs: Sequence[tuple[int, int, int, int]] = (
            (16, 5, 2, 2),
            (32, 3, 2, 1),
            (32, 3, 2, 1),
        ),
        pool_grid: tuple[int, int] = (2, 2),
        mlp_hidden_dims: Sequence[int] = (64,),
        action_dim: int = 3,
        activation: str = "tanh",
        orthogonal_init: bool = True,
        hidden_init_gain: float | None = None,
        output_init_gain: float = 1.0,
    ):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{activation}'. Choose from {list(ACTIVATIONS)}.")
        if len(conv_specs) < 1:
            raise ValueError("conv_specs must contain at least one Conv2d layer.")

        self.in_channels = int(in_channels)
        self.conv_specs = tuple((int(c), int(k), int(s), int(p)) for c, k, s, p in conv_specs)
        self.pool_grid = (int(pool_grid[0]), int(pool_grid[1]))
        self.mlp_hidden_dims = tuple(int(h) for h in mlp_hidden_dims)
        self.action_dim = int(action_dim)
        self.activation_name = activation

        act_cls = ACTIVATIONS[activation]
        self.conv_layers = nn.ModuleList()
        self.conv_activations = nn.ModuleList()

        layer_dims = [self.in_channels]
        edge_specs = []
        c_in = self.in_channels
        for c_out, k_size, stride, padding in self.conv_specs:
            self.conv_layers.append(nn.Conv2d(c_in, c_out, kernel_size=k_size, stride=stride, padding=padding))
            self.conv_activations.append(act_cls())
            layer_dims.append(c_out)
            edge_specs.append((k_size, k_size, "conv2d"))
            c_in = c_out

        self.pool = nn.AdaptiveAvgPool2d(self.pool_grid)
        p_h, p_w = self.pool_grid

        self.linear_layers = nn.ModuleList()
        self.linear_activations = nn.ModuleList()

        mlp_dims = (*self.mlp_hidden_dims, self.action_dim)
        for idx, out_d in enumerate(mlp_dims):
            if idx == 0:
                in_d = c_in * p_h * p_w
                edge_specs.append((p_h, p_w, "pool_linear"))
            else:
                in_d = mlp_dims[idx - 1]
                edge_specs.append((1, 1, "linear"))
            self.linear_layers.append(nn.Linear(in_d, out_d))
            layer_dims.append(out_d)
            if idx < len(mlp_dims) - 1:
                self.linear_activations.append(act_cls())

        self.layer_dims = tuple(layer_dims)
        self.edge_specs = tuple(edge_specs)
        # Unified ordered list of parameterized layers (Conv2d... then Linear...)
        self.layers = nn.ModuleList([*self.conv_layers, *self.linear_layers])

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

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        squeeze_batch = obs.dim() == 3
        x = obs.unsqueeze(0) if squeeze_batch else obs
        for conv, act in zip(self.conv_layers, self.conv_activations):
            x = act(conv(x))
        x = self.pool(x)
        x = x.reshape(x.shape[0], -1)
        for idx, lin in enumerate(self.linear_layers):
            x = lin(x)
            if idx < len(self.linear_activations):
                x = self.linear_activations[idx](x)
        return x.squeeze(0) if squeeze_batch else x

    def flatten_parameters(self) -> torch.Tensor:
        chunks = []
        for layer in self.layers:
            chunks.append(layer.weight.reshape(-1))
            chunks.append(layer.bias.reshape(-1))
        return torch.cat(chunks, dim=0)

    def load_flat_parameters(self, flat_params: torch.Tensor) -> None:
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


def compute_layerwise_param_scales(
    policy: PolicyModel | CNNPolicyModel,
    ref_fan_in: float = 32.0,
    min_scale: float = 0.20,
    max_scale: float = 1.50,
    bias_scale: float = 0.50,
) -> torch.Tensor:
    """Compute a 1D per-parameter scale vector aligned with `policy.flatten_parameters()`.

    Scales each Linear/Conv2d weight tensor by `clip(sqrt(ref_fan_in / fan_in), min_scale, max_scale)`
    so perturbation pre-activation magnitudes stay O(1) across any input dimension, hidden width,
    or conv kernel size without per-environment sigma/lr tuning. Exact permutation-equivariant.
    """
    chunks = []
    for layer in policy.layers:
        w_shape = layer.weight.shape
        fan_in = float(math.prod(w_shape[1:]))
        w_scale = max(float(min_scale), min(float(max_scale), math.sqrt(float(ref_fan_in) / max(fan_in, 1.0))))
        chunks.append(torch.full((layer.weight.numel(),), w_scale, dtype=torch.float32))
        chunks.append(torch.full((layer.bias.numel(),), float(bias_scale), dtype=torch.float32))
    return torch.cat(chunks, dim=0)

