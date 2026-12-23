from dataclasses import dataclass
from typing import Sequence
import torch
import torch.nn as nn

from policy_model import PolicyModel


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


class PolicyGraphSpec(nn.Module):
    """Exact neuron-graph topology derived dynamically from an MLP PolicyModel.

    Nodes correspond to neurons across all layers (index 0 in sequence tensors is
    reserved for the [CLS] global readout token; neurons occupy indices 1..N).
    Hidden neurons intentionally carry no within-layer index embedding so models
    built on this spec remain strictly invariant to hidden-neuron permutations.
    """

    def __init__(self, layer_dims: Sequence[int], activation: str = "tanh"):
        super().__init__()
        if len(layer_dims) < 2:
            raise ValueError("layer_dims must contain at least input and output sizes.")
        if activation not in ACT_TO_ID:
            raise ValueError(f"Unsupported activation '{activation}'. Choose from {list(ACT_TO_ID)}.")

        self.layer_dims = tuple(int(d) for d in layer_dims)
        self.activation = activation
        self.num_layers = len(self.layer_dims)
        self.num_weight_layers = self.num_layers - 1
        self.num_nodes = sum(self.layer_dims)
        self.num_seq_nodes = self.num_nodes + 1  # prepend [CLS] token at index 0

        # Neuron slices (0-indexed over neuron nodes, and +1 for sequence tensors with [CLS])
        layer_offsets = []
        cursor = 0
        for d in self.layer_dims:
            layer_offsets.append((cursor, cursor + d))
            cursor += d
        self.layer_offsets = tuple(layer_offsets)
        self.seq_layer_offsets = tuple((s + 1, e + 1) for s, e in layer_offsets)

        # Canonical flat parameter slices aligned with PolicyModel.flatten_parameters()
        param_slices = []
        p_cursor = 0
        num_fwd_edges = 0
        for layer_idx in range(self.num_weight_layers):
            in_dim = self.layer_dims[layer_idx]
            out_dim = self.layer_dims[layer_idx + 1]
            w_size = out_dim * in_dim
            w_start, w_end = p_cursor, p_cursor + w_size
            p_cursor = w_end
            b_start, b_end = p_cursor, p_cursor + out_dim
            p_cursor = b_end
            num_fwd_edges += w_size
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
        # groups: 0 = [CLS], 1..num_layers = neuron layers 0..num_layers-1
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
    def from_policy_model(cls, policy_model: PolicyModel) -> "PolicyGraphSpec":
        return cls(layer_dims=policy_model.layer_dims, activation=policy_model.activation_name)

    def pack_models(self, policy_models: Sequence[PolicyModel]) -> torch.Tensor:
        """Stack canonical flat parameter tensors from a sequence of PolicyModels while preserving autograd."""
        return torch.stack([model.flatten_parameters() for model in policy_models], dim=0)

    def unpack_to_graph(self, flat_params: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Slice flat parameter batch [B, P] into differentiable node biases [B, N] and layer weight blocks.

        Returns:
            node_biases: [B, num_nodes] (zeros on input layer neurons)
            weight_blocks: list of length num_weight_layers, each [B, out_dim, in_dim]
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
            w = flat_params[:, sl.w_start : sl.w_end].view(batch_size, sl.out_dim, sl.in_dim)
            b = flat_params[:, sl.b_start : sl.b_end]
            weight_blocks.append(w)
            bias_parts.append(b)
        node_biases = torch.cat(bias_parts, dim=1)
        return node_biases, weight_blocks
