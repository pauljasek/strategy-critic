import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from policy_graph import PolicyGraphSpec


def _apply_policy_activation(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "tanh":
        return torch.tanh(x)
    if name == "relu":
        return F.relu(x)
    if name == "gelu":
        return F.gelu(x)
    if name == "silu":
        return F.silu(x)
    if name == "none":
        return x
    raise ValueError(f"Unsupported activation '{name}'.")


def hl_gauss_targets(
    values: torch.Tensor,
    bin_edges: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Compute smooth HL-Gauss histogram target probabilities for scalar targets `values`.

    Args:
        values: [B] scalar targets in transformed return space.
        bin_edges: [num_bins + 1] monotonically increasing bin boundaries.
        sigma: Gaussian smoothing std in transformed return space.
    Returns:
        probs: [B, num_bins] valid probability distributions summing to 1.
    """
    v = values.unsqueeze(-1).clamp(bin_edges[0], bin_edges[-1])
    cdf = 0.5 * (1.0 + torch.erf((bin_edges.unsqueeze(0) - v) / (math.sqrt(2.0) * sigma)))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def pairwise_ranking_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    margin_eps: float = 0.05,
    temperature: float = 4.0,
) -> torch.Tensor:
    """RankNet pairwise ranking loss on pairs separated by more than `margin_eps`."""
    if preds.numel() < 2:
        return preds.new_tensor(0.0)
    diff_t = targets.unsqueeze(1) - targets.unsqueeze(0)  # [B, B]
    mask = diff_t > margin_eps
    if not torch.any(mask):
        return preds.new_tensor(0.0)
    diff_p = preds.unsqueeze(1) - preds.unsqueeze(0)
    # Weight pairs smoothly by their normalized gap so major inversions get stronger signal.
    weights = diff_t[mask].clamp(max=2.0)
    losses = F.softplus(-temperature * diff_p[mask])
    return (losses * weights).sum() / weights.sum().clamp(min=1e-8)


def propagate_probing_states(
    probing_states: torch.Tensor,
    node_biases: torch.Tensor,
    weight_blocks: list[torch.Tensor],
    spec: PolicyGraphSpec,
) -> list[torch.Tensor]:
    """Propagate K probing-state channels directly through the policy's exact neuron graph.

    Args:
        probing_states: [K, input_dim] learned probing observations.
        node_biases: [B, num_nodes]
        weight_blocks: list of [B, out_dim, in_dim]
        spec: PolicyGraphSpec
    Returns:
        layer_acts: list of length num_layers, each [B, layer_dim, K]
    """
    batch_size = node_biases.shape[0]
    h = probing_states.transpose(0, 1).unsqueeze(0).expand(batch_size, -1, -1)  # [B, in_dim, K]
    layer_acts = [h]
    for idx, w in enumerate(weight_blocks):
        ls, le = spec.layer_offsets[idx + 1]
        b = node_biases[:, ls:le].unsqueeze(-1)  # [B, out_dim, 1]
        z = torch.bmm(w, h) + b
        if idx < spec.num_weight_layers - 1:
            h = _apply_policy_activation(z, spec.activation)
        else:
            h = z
        layer_acts.append(h)
    return layer_acts


class NodeEncoder(nn.Module):
    """Dual-stream (even + odd) neuron encoder preserving permutation and tanh sign-flip symmetries.

    - `x_even` ([B, N_seq, d_model]): strictly invariant to hidden-neuron sign flips (when enabled)
      and equivariant to hidden-neuron permutations; feeds global Graph Transformer self-attention.
    - `x_odd` ([B, N_nodes, d_model]): strictly sign-equivariant to hidden-neuron sign flips
      (flips sign with the neuron under `tanh`); feeds signed synaptic message passing W @ x_odd.
    """

    def __init__(
        self,
        spec: PolicyGraphSpec,
        d_model: int,
        num_probes: int = 32,
        sign_equivariant: bool = True,
    ):
        super().__init__()
        self.spec = spec
        self.d_model = d_model
        self.num_probes = int(num_probes)
        self.sign_equivariant = bool(sign_equivariant and spec.activation == "tanh")

        # Canonical embeddings ONLY for input and output neurons (never hidden neurons).
        self.in_odd_emb = nn.Embedding(spec.layer_dims[0], d_model)
        self.out_odd_emb = nn.Embedding(spec.layer_dims[-1], d_model)
        self.in_even_emb = nn.Embedding(spec.layer_dims[0], d_model)
        self.out_even_emb = nn.Embedding(spec.layer_dims[-1], d_model)
        nn.init.orthogonal_(self.in_odd_emb.weight)
        nn.init.orthogonal_(self.out_odd_emb.weight)
        nn.init.normal_(self.in_even_emb.weight, std=0.2)
        nn.init.normal_(self.out_even_emb.weight, std=0.2)

        self.layer_even_emb = nn.Embedding(spec.num_layers, d_model)
        nn.init.normal_(self.layer_even_emb.weight, std=0.05)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.05)

        num_non_input = spec.num_layers - 1
        # Odd bias encoders (no constant offset -> strictly odd under b -> -b).
        self.bias_odd_lin = nn.Parameter(torch.randn(num_non_input, 1, d_model) * 0.4)
        self.bias_odd_tanh = nn.Parameter(torch.randn(num_non_input, 1, d_model) * 0.25)

        # Even bias encoder for hidden neurons: [log1p(b^2), b * tanh(b)] when sign_equivariant,
        # or [b, asinh(b)] otherwise.
        self.hid_bias_even_proj = nn.ModuleList(
            [nn.Linear(2, d_model) for _ in range(max(0, spec.num_layers - 2))]
        )
        self.out_bias_even_proj = nn.Linear(2, d_model)

        if self.num_probes > 0:
            # Odd (bias-free) activation projections per hidden layer and output layer.
            self.hid_act_odd_proj = nn.ModuleList(
                [nn.Linear(self.num_probes, d_model, bias=False) for _ in range(max(0, spec.num_layers - 2))]
            )
            # Even activation projections per hidden layer (2*K smooth even features).
            even_act_in = 2 * self.num_probes if self.sign_equivariant else self.num_probes
            self.hid_act_even_proj = nn.ModuleList(
                [nn.Linear(even_act_in, d_model) for _ in range(max(0, spec.num_layers - 2))]
            )
            # Output neurons are invariant to hidden sign flips, so encode both logits and action probs.
            self.out_act_odd_proj = nn.Linear(2 * self.num_probes, d_model, bias=False)
            self.out_act_even_proj = nn.Linear(2 * self.num_probes, d_model)

    def forward(
        self,
        node_biases: torch.Tensor,
        layer_acts: list[torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = node_biases.shape[0]
        in_s, in_e = self.spec.layer_offsets[0]
        out_s, out_e = self.spec.layer_offsets[-1]

        in_ids = self.spec.node_input_ids[in_s:in_e]
        out_ids = self.spec.node_output_ids[out_s:out_e]

        cls = self.cls_token.expand(batch_size, -1, -1)
        x_in_odd = self.in_odd_emb(in_ids).unsqueeze(0).expand(batch_size, -1, -1)
        x_in_even = (
            self.in_even_emb(in_ids).unsqueeze(0) + self.layer_even_emb.weight[0].view(1, 1, -1)
        ).expand(batch_size, -1, -1)

        odd_parts = [x_in_odd]
        even_parts = [cls, x_in_even]

        for layer_idx in range(1, self.spec.num_layers):
            ls, le = self.spec.layer_offsets[layer_idx]
            b = node_biases[:, ls:le].unsqueeze(-1)  # [B, d_l, 1]
            b_odd = b * self.bias_odd_lin[layer_idx - 1] + torch.tanh(b) * self.bias_odd_tanh[layer_idx - 1]
            layer_e = self.layer_even_emb.weight[layer_idx].view(1, 1, -1)

            if layer_idx < self.spec.num_layers - 1:
                h_idx = layer_idx - 1
                if self.sign_equivariant:
                    b_even_in = torch.cat([torch.log1p(b * b), b * torch.tanh(b)], dim=-1)
                else:
                    b_even_in = torch.cat([b, torch.asinh(b)], dim=-1)
                e_node = self.hid_bias_even_proj[h_idx](b_even_in) + layer_e
                o_node = b_odd

                if layer_acts is not None:
                    a = layer_acts[layer_idx]  # [B, d_l, K]
                    o_node = o_node + self.hid_act_odd_proj[h_idx](a)
                    if self.sign_equivariant:
                        a_even = torch.cat([a * a, a * torch.tanh(a)], dim=-1)
                    else:
                        a_even = a
                    e_node = e_node + self.hid_act_even_proj[h_idx](a_even)

                odd_parts.append(o_node)
                even_parts.append(e_node)
            else:
                b_out_in = torch.cat([b, torch.asinh(b)], dim=-1)
                e_node = self.out_even_emb(out_ids).unsqueeze(0) + self.out_bias_even_proj(b_out_in) + layer_e
                o_node = self.out_odd_emb(out_ids).unsqueeze(0) + b_odd

                if layer_acts is not None:
                    logits = layer_acts[layer_idx]  # [B, action_dim, K]
                    probs = torch.softmax(logits, dim=1)
                    out_feat = torch.cat([torch.asinh(logits), probs], dim=-1)
                    o_node = o_node + self.out_act_odd_proj(out_feat)
                    e_node = e_node + self.out_act_even_proj(out_feat)

                odd_parts.append(o_node)
                even_parts.append(e_node)

        return torch.cat(even_parts, dim=1), torch.cat(odd_parts, dim=1)


class EdgeEncoder(nn.Module):
    """Sign-invariant directed edge encoder combining magnitude and Hebbian activation-aligned weight."""

    def __init__(
        self,
        spec: PolicyGraphSpec,
        d_edge: int,
        use_probe_alignment: bool = True,
        sign_equivariant: bool = True,
    ):
        super().__init__()
        self.spec = spec
        self.num_weight_layers = spec.num_weight_layers
        self.use_probe_alignment = use_probe_alignment
        self.sign_equivariant = bool(sign_equivariant and spec.activation == "tanh")

        self.edge_type_emb = nn.Embedding(2 * self.num_weight_layers, d_edge)
        nn.init.normal_(self.edge_type_emb.weight, std=0.05)

        # Features per directed edge:
        # - sign_equivariant=True: [log1p(w_s^2), w_s*tanh(w_s)] (+ [hebb, asinh(hebb)] if probes)
        # - sign_equivariant=False: [w_s, asinh(w_s)] (+ [hebb, asinh(hebb)] if probes)
        in_dim = 4 if use_probe_alignment else 2
        self.weight_proj = nn.Linear(in_dim, d_edge)

    def _encode_block(
        self,
        w: torch.Tensor,
        hebb: torch.Tensor | None,
        edge_type_idx: int,
        layer_scale: float,
    ) -> torch.Tensor:
        w_s = w * layer_scale
        if self.sign_equivariant:
            feats = [torch.log1p(w_s * w_s), w_s * torch.tanh(w_s)]
        else:
            feats = [w_s, torch.asinh(w_s)]
        if hebb is not None:
            h_s = hebb * layer_scale
            feats.extend([h_s, torch.asinh(h_s)])
        w_feat = torch.stack(feats, dim=-1)
        type_bias = self.edge_type_emb.weight[edge_type_idx].view(1, 1, 1, -1)
        return self.weight_proj(w_feat) + type_bias

    def forward(
        self,
        weight_blocks: list[torch.Tensor],
        layer_acts: list[torch.Tensor] | None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        fwd_edges = []
        bwd_edges = []
        for idx, w in enumerate(weight_blocks):
            layer_scale = math.sqrt(max(w.shape[-1], w.shape[-2]))
            hebb_fwd = None
            hebb_bwd = None
            if self.use_probe_alignment and layer_acts is not None:
                a_src = layer_acts[idx]  # [B, in_dim, K]
                a_dst = layer_acts[idx + 1]  # [B, out_dim, K]
                # Hebbian product: w_vu * mean_k(a_v(s_k) * a_u(s_k)).
                # Under hidden sign flips s_v, s_u: (s_v s_u w_vu) * (s_v a_v)(s_u a_u) = invariant!
                k_dim = float(a_src.shape[-1])
                corr = torch.bmm(a_dst, a_src.transpose(-1, -2)) / max(k_dim, 1.0)
                hebb_fwd = w * corr
                hebb_bwd = hebb_fwd.transpose(-1, -2)

            fwd_edges.append(self._encode_block(w, hebb_fwd, 2 * idx, layer_scale))
            bwd_edges.append(self._encode_block(w.transpose(-1, -2), hebb_bwd, 2 * idx + 1, layer_scale))
        return fwd_edges, bwd_edges


class GraphTransformerBlock(nn.Module):
    """Dual-stream Sign-Equivariant Block-Sparse Graph Transformer layer."""

    def __init__(
        self,
        spec: PolicyGraphSpec,
        d_model: int,
        d_edge: int,
        num_heads: int,
        ffn_mult: int = 2,
        dropout: float = 0.0,
        update_edges: bool = True,
        use_signed_mp: bool = True,
        sign_equivariant: bool = True,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")

        self.spec = spec
        self.d_model = d_model
        self.d_edge = d_edge
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.update_edges = update_edges
        self.use_signed_mp = use_signed_mp
        self.sign_equivariant = bool(sign_equivariant and spec.activation == "tanh")
        self.num_weight_layers = spec.num_weight_layers

        # Global Graph Transformer attention on even (sign-invariant) stream.
        self.norm_node1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.pair_type_bias = nn.Embedding(spec.num_pair_types, num_heads)
        self.self_bias = nn.Embedding(2, num_heads)
        nn.init.zeros_(self.pair_type_bias.weight)
        nn.init.zeros_(self.self_bias.weight)

        self.fwd_edge_attn_bias = nn.ModuleList([nn.Linear(d_edge, num_heads) for _ in range(self.num_weight_layers)])
        self.bwd_edge_attn_bias = nn.ModuleList([nn.Linear(d_edge, num_heads) for _ in range(self.num_weight_layers)])
        self.fwd_edge_val_out = nn.Parameter(torch.empty(self.num_weight_layers, num_heads, d_edge, self.head_dim))
        self.bwd_edge_val_out = nn.Parameter(torch.empty(self.num_weight_layers, num_heads, d_edge, self.head_dim))
        nn.init.normal_(self.fwd_edge_val_out, std=0.1 / math.sqrt(d_edge))
        nn.init.normal_(self.bwd_edge_val_out, std=0.1 / math.sqrt(d_edge))

        self.attn_scale = nn.Parameter(torch.full((d_model,), 0.25))
        self.ffn_scale = nn.Parameter(torch.full((d_model,), 0.25))

        # Sign-equivariant synaptic message passing on odd stream + cross-stream coupling.
        if use_signed_mp:
            self.fwd_mp_proj = nn.ModuleList(
                [nn.Linear(d_model, d_model, bias=False) for _ in range(self.num_weight_layers)]
            )
            self.bwd_mp_proj = nn.ModuleList(
                [nn.Linear(d_model, d_model, bias=False) for _ in range(self.num_weight_layers)]
            )
            for layer_list in (self.fwd_mp_proj, self.bwd_mp_proj):
                for lin in layer_list:
                    nn.init.orthogonal_(lin.weight, gain=0.8)

            # Even stream gates odd synaptic updates (even * odd = odd -> strictly sign-equivariant!).
            self.even_to_odd_gate = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.even_to_odd_gate.weight)
            nn.init.zeros_(self.even_to_odd_gate.bias)

            # Odd stream feeds back into even stream via sign-invariant projection on hidden neurons
            # and direct projection on fixed-orientation IO neurons.
            self.odd_to_even_io = nn.Linear(d_model, d_model)
            self.odd_to_even_hid = nn.Linear(d_model, d_model)
            self.mp_scale = nn.Parameter(torch.full((d_model,), 1.0))
            self.odd_to_even_scale = nn.Parameter(torch.full((d_model,), 0.25))

        self.norm_node2 = nn.LayerNorm(d_model)
        ffn_hidden = d_model * ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden, d_model),
            nn.Dropout(dropout),
        )

        if update_edges:
            self.norm_edge_node = nn.LayerNorm(d_model)
            self.fwd_edge_dst_proj = nn.ModuleList(
                [nn.Linear(d_model, d_edge, bias=False) for _ in range(self.num_weight_layers)]
            )
            self.fwd_edge_src_proj = nn.ModuleList(
                [nn.Linear(d_model, d_edge, bias=False) for _ in range(self.num_weight_layers)]
            )
            self.fwd_edge_mlp = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(d_edge, d_edge * 2),
                        nn.GELU(),
                        nn.Linear(d_edge * 2, d_edge),
                    )
                    for _ in range(self.num_weight_layers)
                ]
            )
            self.bwd_edge_dst_proj = nn.ModuleList(
                [nn.Linear(d_model, d_edge, bias=False) for _ in range(self.num_weight_layers)]
            )
            self.bwd_edge_src_proj = nn.ModuleList(
                [nn.Linear(d_model, d_edge, bias=False) for _ in range(self.num_weight_layers)]
            )
            self.bwd_edge_mlp = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(d_edge, d_edge * 2),
                        nn.GELU(),
                        nn.Linear(d_edge * 2, d_edge),
                    )
                    for _ in range(self.num_weight_layers)
                ]
            )
            self.edge_upd_scale = nn.Parameter(torch.full((d_edge,), 0.1))

    def forward(
        self,
        x_even: torch.Tensor,
        x_odd: torch.Tensor,
        fwd_edges: list[torch.Tensor],
        bwd_edges: list[torch.Tensor],
        weight_blocks: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        batch_size, num_seq, _ = x_even.shape
        x_norm = self.norm_node1(x_even)

        qkv = self.qkv(x_norm).view(batch_size, num_seq, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        base_bias = (
            self.pair_type_bias(self.spec.pair_type_ids) + self.self_bias(self.spec.is_self)
        ).permute(2, 0, 1).unsqueeze(0)
        dynamic_bias = x_even.new_zeros(batch_size, self.num_heads, num_seq, num_seq)
        for idx in range(self.num_weight_layers):
            src_s, src_e = self.spec.seq_layer_offsets[idx]
            dst_s, dst_e = self.spec.seq_layer_offsets[idx + 1]
            fwd_b = self.fwd_edge_attn_bias[idx](fwd_edges[idx]).permute(0, 3, 1, 2)
            bwd_b = self.bwd_edge_attn_bias[idx](bwd_edges[idx]).permute(0, 3, 1, 2)
            dynamic_bias[:, :, dst_s:dst_e, src_s:src_e] = fwd_b
            dynamic_bias[:, :, src_s:src_e, dst_s:dst_e] = bwd_b

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale + base_bias + dynamic_bias
        attn_weights = torch.softmax(attn_logits, dim=-1)
        attn_weights_drop = self.attn_drop(attn_weights)
        node_out = torch.matmul(attn_weights_drop, v)

        layer_edge_msgs: list[list[torch.Tensor]] = [[] for _ in range(self.spec.num_layers)]
        for idx in range(self.num_weight_layers):
            src_s, src_e = self.spec.seq_layer_offsets[idx]
            dst_s, dst_e = self.spec.seq_layer_offsets[idx + 1]

            alpha_fwd = attn_weights_drop[:, :, dst_s:dst_e, src_s:src_e]
            agg_fwd = torch.einsum("bhds,bdse->bhde", alpha_fwd, fwd_edges[idx])
            msg_fwd = torch.einsum("bhde,hek->bhdk", agg_fwd, self.fwd_edge_val_out[idx])
            layer_edge_msgs[idx + 1].append(msg_fwd)

            alpha_bwd = attn_weights_drop[:, :, src_s:src_e, dst_s:dst_e]
            agg_bwd = torch.einsum("bhsd,bsde->bhse", alpha_bwd, bwd_edges[idx])
            msg_bwd = torch.einsum("bhse,hek->bhsk", agg_bwd, self.bwd_edge_val_out[idx])
            layer_edge_msgs[idx].append(msg_bwd)

        out_parts = [node_out[:, :, :1, :]]
        for layer_idx, (ls, le) in enumerate(self.spec.seq_layer_offsets):
            part = node_out[:, :, ls:le, :]
            for msg in layer_edge_msgs[layer_idx]:
                part = part + msg
            out_parts.append(part)
        combined = torch.cat(out_parts, dim=2).transpose(1, 2).reshape(batch_size, num_seq, self.d_model)
        attn_update = self.resid_drop(self.out_proj(combined)) * self.attn_scale.view(1, 1, -1)
        x_even = x_even + attn_update

        # Sign-equivariant bidirectional synaptic message passing on odd stream.
        if self.use_signed_mp:
            mp_bound = 4.0
            mp_acc: list[list[torch.Tensor]] = [[] for _ in range(self.spec.num_layers)]
            for idx, w in enumerate(weight_blocks):
                src_s, src_e = self.spec.layer_offsets[idx]
                dst_s, dst_e = self.spec.layer_offsets[idx + 1]
                h_src = x_odd[:, src_s:src_e, :]
                h_dst = x_odd[:, dst_s:dst_e, :]
                mp_fwd = mp_bound * torch.tanh(torch.bmm(w, self.fwd_mp_proj[idx](h_src)) / mp_bound)
                mp_bwd = mp_bound * torch.tanh(
                    torch.bmm(w.transpose(-1, -2), self.bwd_mp_proj[idx](h_dst)) / mp_bound
                )
                mp_acc[idx + 1].append(mp_fwd)
                mp_acc[idx].append(mp_bwd)

            mp_parts = []
            for layer_idx in range(self.spec.num_layers):
                layer_sum = mp_acc[layer_idx][0]
                for m in mp_acc[layer_idx][1:]:
                    layer_sum = layer_sum + m
                mp_parts.append(layer_sum)
            mp_raw = torch.cat(mp_parts, dim=1)  # [B, N_nodes, d_model]
            # Even gate modulates odd update (even * odd = odd).
            even_gate = 2.0 * torch.sigmoid(self.even_to_odd_gate(x_norm[:, 1:, :]))
            x_odd = x_odd + even_gate * mp_raw * self.mp_scale.view(1, 1, -1)

            # Feed odd stream into even stream in a strictly sign-invariant way.
            in_s, in_e = self.spec.layer_offsets[0]
            out_s, out_e = self.spec.layer_offsets[-1]
            o_in = self.odd_to_even_io(x_odd[:, in_s:in_e, :])
            o_out = self.odd_to_even_io(x_odd[:, out_s:out_e, :])
            h_odd = x_odd[:, in_e:out_s, :]
            h_even_feat = h_odd * torch.tanh(h_odd) if self.sign_equivariant else h_odd
            o_hid = self.odd_to_even_hid(h_even_feat)
            cross_upd = torch.cat(
                [x_even.new_zeros(batch_size, 1, self.d_model), o_in, o_hid, o_out],
                dim=1,
            )
            x_even = x_even + cross_upd * self.odd_to_even_scale.view(1, 1, -1)

        x_even = x_even + self.ffn(self.norm_node2(x_even)) * self.ffn_scale.view(1, 1, -1)

        if self.update_edges:
            x_post = self.norm_edge_node(x_even)
            e_scale = self.edge_upd_scale.view(1, 1, 1, -1)
            new_fwd = []
            new_bwd = []
            for idx in range(self.num_weight_layers):
                src_s, src_e = self.spec.seq_layer_offsets[idx]
                dst_s, dst_e = self.spec.seq_layer_offsets[idx + 1]
                h_src = x_post[:, src_s:src_e, :]
                h_dst = x_post[:, dst_s:dst_e, :]

                f_in = (
                    fwd_edges[idx]
                    + self.fwd_edge_dst_proj[idx](h_dst).unsqueeze(2)
                    + self.fwd_edge_src_proj[idx](h_src).unsqueeze(1)
                )
                new_fwd.append(fwd_edges[idx] + self.fwd_edge_mlp[idx](f_in) * e_scale)

                b_in = (
                    bwd_edges[idx]
                    + self.bwd_edge_dst_proj[idx](h_src).unsqueeze(2)
                    + self.bwd_edge_src_proj[idx](h_dst).unsqueeze(1)
                )
                new_bwd.append(bwd_edges[idx] + self.bwd_edge_mlp[idx](b_in) * e_scale)
            return x_even, x_odd, new_fwd, new_bwd

        return x_even, x_odd, fwd_edges, bwd_edges


class StrategyCriticModel(nn.Module):
    """Sign-Equivariant Probing-State Graph Transformer strategy critic.

    Properties:
    - Exact 1-to-1 neuron-connection graph representation (weights as directed edges, biases as nodes).
    - Learned probing-state channels propagated directly through the policy graph using its exact
      activation function, plus Hebbian activation-aligned edge embeddings.
    - Provably invariant to hidden-neuron permutations AND (for `tanh`) hidden-neuron sign flips.
    - HL-Gauss distributional return head (stationary bounded support) + optional scalar regression.
    - Fully differentiable w.r.t. every policy weight and bias.
    """

    def __init__(
        self,
        graph_spec: PolicyGraphSpec,
        d_model: int = 24,
        d_edge: int = 8,
        num_layers: int = 3,
        num_heads: int = 4,
        ffn_mult: int = 2,
        dropout: float = 0.0,
        head_dropout: float = 0.1,
        update_edges: bool = True,
        use_signed_mp: bool = True,
        num_probes: int = 32,
        sign_equivariant: bool = True,
        num_bins: int = 32,
        max_return: float = 550.0,
        return_transform: str = "log1p",
        return_mean: float = 0.0,
        return_std: float = 1.0,
    ):
        super().__init__()
        if return_transform not in ("raw", "log1p"):
            raise ValueError(f"Unsupported return_transform '{return_transform}'. Choose 'raw' or 'log1p'.")

        self.graph_spec = graph_spec
        self.d_model = d_model
        self.d_edge = d_edge
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_probes = int(num_probes)
        self.sign_equivariant = bool(sign_equivariant and graph_spec.activation == "tanh")
        self.num_bins = int(num_bins)
        self.max_return = float(max_return)
        self.return_transform = return_transform

        # Learnable probing-state channels on input neurons (can be initialized from real env obs).
        if self.num_probes > 0:
            self.probing_states = nn.Parameter(
                torch.randn(self.num_probes, graph_spec.layer_dims[0]) * 0.3
            )
        else:
            self.register_parameter("probing_states", None)

        self.node_encoder = NodeEncoder(
            graph_spec,
            d_model=d_model,
            num_probes=self.num_probes,
            sign_equivariant=self.sign_equivariant,
        )
        self.edge_encoder = EdgeEncoder(
            graph_spec,
            d_edge=d_edge,
            use_probe_alignment=(self.num_probes > 0),
            sign_equivariant=self.sign_equivariant,
        )
        self.blocks = nn.ModuleList(
            [
                GraphTransformerBlock(
                    spec=graph_spec,
                    d_model=d_model,
                    d_edge=d_edge,
                    num_heads=num_heads,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                    update_edges=(update_edges and idx < num_layers - 1),
                    use_signed_mp=use_signed_mp,
                    sign_equivariant=self.sign_equivariant,
                )
                for idx in range(num_layers)
            ]
        )

        # Distributional HL-Gauss bin support over transformed return space.
        if self.num_bins > 1:
            t_min = 0.0
            t_max = math.log1p(self.max_return) if self.return_transform == "log1p" else self.max_return
            edges = torch.linspace(t_min, t_max, self.num_bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            bin_width = float((edges[1] - edges[0]).item())
            self.register_buffer("bin_edges", edges)
            self.register_buffer("bin_centers", centers)
            self.hl_sigma = 0.75 * bin_width
        else:
            self.register_buffer("bin_edges", torch.empty(0))
            self.register_buffer("bin_centers", torch.empty(0))
            self.hl_sigma = 0.0

        num_hidden_layers = graph_spec.num_layers - 2
        readout_dim = d_model * (
            1  # [CLS]
            + 2 * graph_spec.layer_dims[0]  # ordered input neurons (even + odd)
            + 2 * graph_spec.layer_dims[-1]  # ordered output neurons (even + odd)
            + 3 * num_hidden_layers  # hidden mean(even) + RMS(even) + RMS(odd)
        )
        if self.num_probes > 0:
            # Direct invariant action-margin & probability readout across K probing states.
            out_dim = graph_spec.layer_dims[-1]
            self.probe_out_dim = max(16, d_model)
            self.probe_readout = nn.Sequential(
                nn.Linear(2 * out_dim * self.num_probes, self.probe_out_dim),
                nn.GELU(),
            )
            readout_dim += self.probe_out_dim
        else:
            self.probe_out_dim = 0
            self.probe_readout = None

        head_hidden = max(64, d_model * 3)
        out_head_dim = self.num_bins if self.num_bins > 1 else 1
        self.readout_head = nn.Sequential(
            nn.Linear(readout_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, head_hidden // 2),
            nn.GELU(),
            nn.Linear(head_hidden // 2, out_head_dim),
        )

        self.register_buffer("return_mean", torch.tensor(float(return_mean), dtype=torch.float32))
        self.register_buffer("return_std", torch.tensor(max(float(return_std), 1e-4), dtype=torch.float32))

    @torch.no_grad()
    def init_probing_states_from_obs(self, obs_batch: torch.Tensor, noise_std: float = 0.02) -> None:
        """Seed learnable probing states with real visited environment observations."""
        if self.probing_states is None or obs_batch.numel() == 0:
            return
        obs = obs_batch.detach().to(device=self.probing_states.device, dtype=torch.float32)
        if obs.dim() != 2 or obs.shape[1] != self.graph_spec.layer_dims[0]:
            return
        n = obs.shape[0]
        if n >= self.num_probes:
            idx = torch.randperm(n, device=obs.device)[: self.num_probes]
        else:
            idx = torch.randint(0, n, (self.num_probes,), device=obs.device)
        chosen = obs[idx]
        if noise_std > 0.0:
            chosen = chosen + torch.randn_like(chosen) * noise_std
        self.probing_states.copy_(chosen)

    def transform_return(self, returns: torch.Tensor) -> torch.Tensor:
        if self.return_transform == "log1p":
            return torch.log1p(torch.clamp(returns, min=0.0))
        return returns

    def inverse_transform_return(self, transformed: torch.Tensor) -> torch.Tensor:
        if self.return_transform == "log1p":
            return torch.expm1(torch.clamp(transformed, min=-2.0, max=10.0))
        return transformed

    def set_return_stats_from_raw(self, raw_returns: torch.Tensor) -> None:
        t = self.transform_return(raw_returns.detach().float())
        mean = float(t.mean().item())
        std = float(t.std(unbiased=False).item())
        self.set_return_stats(mean, std)

    def set_return_stats(self, mean: float, std: float) -> None:
        self.return_mean.fill_(float(mean))
        self.return_std.fill_(max(float(std), 1e-3))

    def normalize_return(self, raw_returns: torch.Tensor) -> torch.Tensor:
        t = self.transform_return(raw_returns)
        if self.num_bins > 1:
            return t
        return (t - self.return_mean) / self.return_std

    def denormalize_return(self, pred_values: torch.Tensor) -> torch.Tensor:
        if self.num_bins > 1:
            return self.inverse_transform_return(pred_values)
        t = pred_values * self.return_std + self.return_mean
        return self.inverse_transform_return(t)

    def _encode_readout(self, flat_params: torch.Tensor) -> torch.Tensor:
        node_biases, weight_blocks = self.graph_spec.unpack_to_graph(flat_params)
        layer_acts = (
            propagate_probing_states(self.probing_states, node_biases, weight_blocks, self.graph_spec)
            if self.probing_states is not None
            else None
        )

        x_even, x_odd = self.node_encoder(node_biases, layer_acts)
        fwd_edges, bwd_edges = self.edge_encoder(weight_blocks, layer_acts)

        for block in self.blocks:
            x_even, x_odd, fwd_edges, bwd_edges = block(x_even, x_odd, fwd_edges, bwd_edges, weight_blocks)

        batch_size = x_even.shape[0]
        cls_repr = x_even[:, 0, :]

        in_ss, in_se = self.graph_spec.seq_layer_offsets[0]
        out_ss, out_se = self.graph_spec.seq_layer_offsets[-1]
        in_s, in_e = self.graph_spec.layer_offsets[0]
        out_s, out_e = self.graph_spec.layer_offsets[-1]

        pool_parts = [
            cls_repr,
            x_even[:, in_ss:in_se, :].reshape(batch_size, -1),
            x_odd[:, in_s:in_e, :].reshape(batch_size, -1),
            x_even[:, out_ss:out_se, :].reshape(batch_size, -1),
            x_odd[:, out_s:out_e, :].reshape(batch_size, -1),
        ]

        for layer_idx in range(1, self.graph_spec.num_layers - 1):
            hs, he = self.graph_spec.seq_layer_offsets[layer_idx]
            os_, oe_ = self.graph_spec.layer_offsets[layer_idx]
            h_e = x_even[:, hs:he, :]
            h_o = x_odd[:, os_:oe_, :]
            pool_parts.append(h_e.mean(dim=1))
            pool_parts.append(torch.sqrt(h_e.pow(2).mean(dim=1) + 1e-6))
            pool_parts.append(torch.sqrt(h_o.pow(2).mean(dim=1) + 1e-6))

        if layer_acts is not None and self.probe_readout is not None:
            logits = layer_acts[-1]  # [B, action_dim, K]
            probs = torch.softmax(logits, dim=1)
            probe_flat = torch.cat([torch.asinh(logits), probs], dim=1).reshape(batch_size, -1)
            pool_parts.append(self.probe_readout(probe_flat))

        return torch.cat(pool_parts, dim=-1)

    def forward_logits(self, flat_params: torch.Tensor) -> torch.Tensor:
        """Return raw head outputs ([B, num_bins] when distributional, else [B, 1])."""
        readout = self._encode_readout(flat_params)
        return self.readout_head(readout)

    def expected_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if self.num_bins > 1:
            probs = torch.softmax(logits, dim=-1)
            return torch.sum(probs * self.bin_centers.unsqueeze(0), dim=-1)
        raw_norm = logits.squeeze(-1)
        return 12.0 * torch.tanh(raw_norm / 12.0)

    def forward(self, flat_params: torch.Tensor) -> torch.Tensor:
        """Return predicted transformed (or normalized scalar) return for a batch of policies."""
        logits = self.forward_logits(flat_params)
        return self.expected_from_logits(logits)

    def compute_loss(
        self,
        flat_params: torch.Tensor,
        raw_returns: torch.Tensor,
        rank_loss_weight: float = 0.5,
        rank_margin_eps: float = 0.05,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute HL-Gauss distributional KL (or Huber) loss + optional pairwise ranking loss."""
        logits = self.forward_logits(flat_params)
        preds = self.expected_from_logits(logits)
        targets = self.normalize_return(raw_returns)

        if self.num_bins > 1:
            target_probs = hl_gauss_targets(targets, self.bin_edges, self.hl_sigma)
            log_probs = F.log_softmax(logits, dim=-1)
            primary_loss = -(target_probs * log_probs).sum(dim=-1).mean()
        else:
            primary_loss = F.huber_loss(preds, targets, delta=2.0)

        rank_loss = preds.new_tensor(0.0)
        if rank_loss_weight > 0.0:
            rank_loss = pairwise_ranking_loss(preds, targets, margin_eps=rank_margin_eps)

        total = primary_loss + rank_loss_weight * rank_loss
        return total, {
            "primary_loss": float(primary_loss.detach().item()),
            "rank_loss": float(rank_loss.detach().item()),
            "total_loss": float(total.detach().item()),
        }

    def predict_return(self, flat_params: torch.Tensor) -> torch.Tensor:
        """Return predicted UNNORMALIZED return in environment units."""
        return self.denormalize_return(self.forward(flat_params))


class StrategyCriticEnsemble(nn.Module):
    """Ensemble of independent Graph Transformer critics supporting LCB conservative ascent."""

    def __init__(self, graph_spec: PolicyGraphSpec, num_critics: int = 3, **critic_kwargs):
        super().__init__()
        self.graph_spec = graph_spec
        self.num_critics = max(1, int(num_critics))
        self.critics = nn.ModuleList(
            [StrategyCriticModel(graph_spec=graph_spec, **critic_kwargs) for _ in range(self.num_critics)]
        )

    @property
    def return_transform(self) -> str:
        return self.critics[0].return_transform

    def transform_return(self, returns: torch.Tensor) -> torch.Tensor:
        return self.critics[0].transform_return(returns)

    def denormalize_return(self, values: torch.Tensor) -> torch.Tensor:
        return self.critics[0].denormalize_return(values)

    @torch.no_grad()
    def init_probing_states_from_obs(self, obs_batch: torch.Tensor, noise_std: float = 0.02) -> None:
        for c in self.critics:
            c.init_probing_states_from_obs(obs_batch, noise_std=noise_std)

    def set_return_stats_from_raw(self, raw_returns: torch.Tensor) -> None:
        for c in self.critics:
            c.set_return_stats_from_raw(raw_returns)

    def forward_all(self, flat_params: torch.Tensor) -> torch.Tensor:
        """Return stacked predictions [M, B] from every ensemble member."""
        return torch.stack([c(flat_params) for c in self.critics], dim=0)

    def forward_mean_std(self, flat_params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        preds = self.forward_all(flat_params)
        mean = preds.mean(dim=0)
        if self.num_critics == 1:
            std = torch.zeros_like(mean)
        else:
            std = torch.sqrt(preds.var(dim=0, unbiased=False) + 1e-6)
        return mean, std

    def forward(self, flat_params: torch.Tensor, lcb_beta: float = 0.0) -> torch.Tensor:
        """Return ensemble mean (or LCB = mean - beta * std when lcb_beta > 0)."""
        mean, std = self.forward_mean_std(flat_params)
        if lcb_beta > 0.0 and self.num_critics > 1:
            return mean - lcb_beta * std
        return mean

    def predict_return(self, flat_params: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward_mean_std(flat_params)
        return self.denormalize_return(mean)
