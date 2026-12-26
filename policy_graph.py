from dataclasses import dataclass
from typing import Sequence
import torch
import torch.nn as nn

from policy_model import CNNPolicyModel, PolicyModel


ACT_TO_ID = {
    "none": 0,
    "tanh": 1,
    "relu": 2,
    "gelu": 3,
    "silu": 4,
}

ROLE_INPUT = 0
ROLE_HIDDEN = 1
ROLE_OUTPUT = 2


@dataclass(frozen=True)
class LayerParamSlice:
    w_start: int
    w_end: int
    b_start: int
    b_end: int
    in_dim: int
    out_dim: int
    src_layer: int
    dst_layer: int
    spatial_h: int = 1
    spatial_w: int = 1
    edge_kind: str = "linear"

    @property
    def spatial_size(self) -> int:
        return self.spatial_h * self.spatial_w


class PolicyGraphSpec(nn.Module):
    """Exact neuron/channel graph topology derived dynamically from an MLP or CNN+MLP policy.

    - For MLP layers (`Linear`), nodes are neurons and edges carry a 1x1 scalar weight (`spatial_size=1`).
    - For Conv2d layers, nodes are channels and edges carry a `(k_h, k_w)` spatial kernel (`spatial_size=k_h*k_w`).
    - For `AdaptiveAvgPool2d(p_h, p_w) -> Linear` bridge layers, edges connect conv channel nodes to
      MLP hidden neuron nodes with a `(p_h, p_w)` spatial weight vector (`spatial_size=p_h*p_w`).

    Hidden channels and hidden MLP neurons intentionally carry NO within-layer index embedding so models
    built on this spec are strictly invariant to both conv-channel permutations and MLP-neuron permutations.
    """

    def __init__(
        self,
        layer_dims: Sequence[int],
        activation: str = "tanh",
        edge_specs: Sequence[tuple[int, int, str]] | None = None,
        skip_connections: Sequence[tuple[int, int]] = (),
    ):
        super().__init__()
        if len(layer_dims) < 2:
            raise ValueError("layer_dims must contain at least input and output sizes.")
        if activation not in ACT_TO_ID:
            raise ValueError(f"Unsupported activation '{activation}'. Choose from {list(ACT_TO_ID)}.")

        self.layer_dims = tuple(int(d) for d in layer_dims)
        self.activation = activation
        self.num_layers = len(self.layer_dims)
        self.num_weight_layers = self.num_layers - 1
        if edge_specs is None:
            self.edge_specs = tuple((1, 1, "linear") for _ in range(self.num_weight_layers))
        else:
            if len(edge_specs) != self.num_weight_layers:
                raise ValueError(
                    f"Expected {self.num_weight_layers} edge_specs, got {len(edge_specs)}."
                )
            self.edge_specs = tuple((int(sh), int(sw), str(kind)) for sh, sw, kind in edge_specs)

        clean_skips: list[tuple[int, int]] = []
        for s_raw, d_raw in skip_connections:
            src, dst = int(s_raw), int(d_raw)
            if not (0 < src < dst < self.num_layers - 1):
                raise ValueError(
                    f"Residual skip ({src}, {dst}) must satisfy 0 < src < dst < {self.num_layers - 1}."
                )
            if self.layer_dims[src] != self.layer_dims[dst]:
                raise ValueError(
                    f"Residual skip ({src}, {dst}) requires equal widths, got {self.layer_dims[src]} vs {self.layer_dims[dst]}."
                )
            if (src, dst) not in clean_skips:
                clean_skips.append((src, dst))
        clean_skips.sort()
        self.skip_connections = tuple(clean_skips)
        in_skips: dict[int, tuple[int, ...]] = {}
        out_skips: dict[int, tuple[int, ...]] = {}
        for src, dst in self.skip_connections:
            in_skips[dst] = in_skips.get(dst, ()) + (src,)
            out_skips[src] = out_skips.get(src, ()) + (dst,)
        self.incoming_skips = in_skips
        self.outgoing_skips = out_skips
        self.arch_key = (self.layer_dims, self.activation, self.skip_connections, self.edge_specs)

        self.num_nodes = sum(self.layer_dims)
        self.num_seq_nodes = self.num_nodes + 1  # prepend [CLS] token at index 0

        layer_offsets = []
        cursor = 0
        for d in self.layer_dims:
            layer_offsets.append((cursor, cursor + d))
            cursor += d
        self.layer_offsets = tuple(layer_offsets)
        self.seq_layer_offsets = tuple((s + 1, e + 1) for s, e in layer_offsets)

        param_slices = []
        p_cursor = 0
        num_fwd_edges = 0
        for layer_idx in range(self.num_weight_layers):
            in_dim = self.layer_dims[layer_idx]
            out_dim = self.layer_dims[layer_idx + 1]
            sh, sw, kind = self.edge_specs[layer_idx]
            spatial_size = sh * sw
            w_size = out_dim * in_dim * spatial_size
            w_start, w_end = p_cursor, p_cursor + w_size
            p_cursor = w_end
            b_start, b_end = p_cursor, p_cursor + out_dim
            p_cursor = b_end
            num_fwd_edges += out_dim * in_dim
            param_slices.append(
                LayerParamSlice(
                    w_start=w_start,
                    w_end=w_end,
                    b_start=b_start,
                    b_end=b_end,
                    in_dim=in_dim,
                    out_dim=out_dim,
                    src_layer=layer_idx,
                    dst_layer=layer_idx + 1,
                    spatial_h=sh,
                    spatial_w=sw,
                    edge_kind=kind,
                )
            )
        self.param_slices = tuple(param_slices)
        self.total_params = p_cursor
        self.num_fwd_edges = num_fwd_edges
        self.num_dir_edges = 2 * num_fwd_edges

        # Static node metadata buffers (length = num_nodes)
        node_layer_ids = torch.zeros(self.num_nodes, dtype=torch.long)
        node_role_ids = torch.zeros(self.num_nodes, dtype=torch.long)
        node_input_ids = torch.zeros(self.num_nodes, dtype=torch.long)
        node_output_ids = torch.zeros(self.num_nodes, dtype=torch.long)
        node_has_bias = torch.zeros(self.num_nodes, dtype=torch.float32)
        node_act_ids = torch.zeros(self.num_nodes, dtype=torch.long)

        act_id = ACT_TO_ID[activation]
        for layer_idx, (start, end) in enumerate(self.layer_offsets):
            node_layer_ids[start:end] = layer_idx
            if layer_idx == 0:
                node_role_ids[start:end] = ROLE_INPUT
                node_input_ids[start:end] = torch.arange(end - start, dtype=torch.long)
                node_has_bias[start:end] = 0.0
                node_act_ids[start:end] = ACT_TO_ID["none"]
            elif layer_idx == self.num_layers - 1:
                node_role_ids[start:end] = ROLE_OUTPUT
                node_output_ids[start:end] = torch.arange(end - start, dtype=torch.long)
                node_has_bias[start:end] = 1.0
                node_act_ids[start:end] = ACT_TO_ID["none"]
            else:
                node_role_ids[start:end] = ROLE_HIDDEN
                node_has_bias[start:end] = 1.0
                node_act_ids[start:end] = act_id

        self.register_buffer("node_layer_ids", node_layer_ids)
        self.register_buffer("node_role_ids", node_role_ids)
        self.register_buffer("node_input_ids", node_input_ids)
        self.register_buffer("node_output_ids", node_output_ids)
        self.register_buffer("node_has_bias", node_has_bias)
        self.register_buffer("node_act_ids", node_act_ids)

        # Pair type matrix for Graphormer structural attention bias:
        # groups: 0 = [CLS], 1..num_layers = layers 0..num_layers-1
        num_groups = self.num_layers + 1
        seq_group_ids = torch.zeros(self.num_seq_nodes, dtype=torch.long)
        for layer_idx, (s_start, s_end) in enumerate(self.seq_layer_offsets):
            seq_group_ids[s_start:s_end] = layer_idx + 1
        pair_type_ids = seq_group_ids.unsqueeze(1) * num_groups + seq_group_ids.unsqueeze(0)
        is_self = torch.eye(self.num_seq_nodes, dtype=torch.long)
        self.num_pair_types = num_groups * num_groups
        self.register_buffer("pair_type_ids", pair_type_ids)
        self.register_buffer("is_self", is_self)

    @classmethod
    def from_policy_model(cls, policy_model: PolicyModel | CNNPolicyModel) -> "PolicyGraphSpec":
        return cls(
            layer_dims=policy_model.layer_dims,
            activation=policy_model.activation_name,
            edge_specs=getattr(policy_model, "edge_specs", None),
            skip_connections=getattr(policy_model, "skip_connections", ()),
        )

    def pack_models(self, policy_models: Sequence[PolicyModel | CNNPolicyModel]) -> torch.Tensor:
        return torch.stack([model.flatten_parameters() for model in policy_models], dim=0)

    def unpack_to_spatial_graph(self, flat_params: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Slice flat parameter batch [B, P] into differentiable node biases [B, N] and 4D spatial edge blocks.

        Returns:
            node_biases: [B, num_nodes] (zeros on input layer)
            spatial_weight_blocks: list of length num_weight_layers, each [B, out_dim, in_dim, spatial_size]
        """
        if flat_params.dim() == 1:
            flat_params = flat_params.unsqueeze(0)
        if flat_params.shape[-1] != self.total_params:
            raise ValueError(
                f"Expected flat parameter dim {self.total_params}, got {flat_params.shape[-1]}."
            )

        batch_size = flat_params.shape[0]
        bias_parts = [flat_params.new_zeros(batch_size, self.layer_dims[0])]
        weight_blocks = []
        for sl in self.param_slices:
            w = flat_params[:, sl.w_start : sl.w_end].view(batch_size, sl.out_dim, sl.in_dim, sl.spatial_size)
            b = flat_params[:, sl.b_start : sl.b_end]
            weight_blocks.append(w)
            bias_parts.append(b)
        node_biases = torch.cat(bias_parts, dim=1)
        return node_biases, weight_blocks

    def unpack_to_graph(self, flat_params: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Backwards-compatible unpack returning [B, out_dim, in_dim] for linear layers and native shapes for conv."""
        node_biases, spatial_blocks = self.unpack_to_spatial_graph(flat_params)
        out_blocks = []
        for sl, w4 in zip(self.param_slices, spatial_blocks):
            if sl.edge_kind == "linear":
                out_blocks.append(w4.squeeze(-1))
            elif sl.edge_kind == "conv2d":
                out_blocks.append(w4.view(w4.shape[0], sl.out_dim, sl.in_dim, sl.spatial_h, sl.spatial_w))
            else:
                out_blocks.append(w4.view(w4.shape[0], sl.out_dim, sl.in_dim * sl.spatial_size))
        return node_biases, out_blocks
