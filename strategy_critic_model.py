import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from policy_graph import PolicyGraphSpec


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Smooth, signed, monotonic compression handling both negative and positive heavy-tailed returns."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(y: torch.Tensor) -> torch.Tensor:
    """Exact inverse of symlog, clamped safely for numerical stability."""
    y_c = torch.clamp(y, min=-12.0, max=12.0)
    return torch.sign(y_c) * torch.expm1(torch.abs(y_c))


def pairwise_ranking_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    margin_eps: float = 0.05,
    temperature: float = 4.0,
) -> torch.Tensor:
    """Scale-invariant RankNet pairwise ranking loss normalized by within-batch target spread."""
    if preds.numel() < 2:
        return preds.new_tensor(0.0)
    t_std = targets.detach().std(unbiased=False).clamp(min=1e-4)
    norm_t = (targets - targets.detach().mean()) / t_std
    diff_t = norm_t.unsqueeze(1) - norm_t.unsqueeze(0)
    mask = diff_t > margin_eps
    if not torch.any(mask):
        return preds.new_tensor(0.0)
    diff_p = preds.unsqueeze(1) - preds.unsqueeze(0)
    weights = diff_t[mask].clamp(max=2.0)
    losses = F.softplus(-temperature * diff_p[mask])
    return (losses * weights).sum() / weights.sum().clamp(min=1e-8)


def _init_spatial_basis(spatial_h: int, spatial_w: int, num_bases: int) -> torch.Tensor:
    """Build orthogonal 2D geometric filter bases [S, num_bases] (DC, x-grad, y-grad, curvature).

    Ensures zero-mean edge-detector conv filters (like Sobel [-1, 0, +1]) transmit O(1)
    synaptic messages at initialization rather than cancelling to zero.
    """
    s = spatial_h * spatial_w
    if s == 1:
        return torch.ones(1, 1, dtype=torch.float32)

    ys = torch.linspace(-1.0, 1.0, spatial_h)
    xs = torch.linspace(-1.0, 1.0, spatial_w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    candidates = [
        torch.ones_like(xx),
        xx,
        yy,
        xx * yy,
        xx * xx - yy * yy,
    ]
    cols = [c.reshape(-1) for c in candidates[:num_bases]]
    while len(cols) < num_bases:
        cols.append(torch.randn(s))
    mat = torch.stack(cols, dim=1)  # [S, num_bases]
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q[:, :num_bases].contiguous()


class NodeEncoder(nn.Module):
    """Encodes neuron/channel biases and canonical IO identities without constant hidden offsets.

    Hidden conv channels and hidden MLP neurons carry NO index embedding and NO constant layer offset,
    preserving exact channel/neuron permutation invariance and preventing W @ const row-sum noise.
    """

    def __init__(self, spec: PolicyGraphSpec, d_model: int):
        super().__init__()
        self.spec = spec
        self.d_model = d_model

        self.input_id_emb = nn.Embedding(spec.layer_dims[0], d_model)
        self.output_id_emb = nn.Embedding(spec.layer_dims[-1], d_model)
        nn.init.orthogonal_(self.input_id_emb.weight)
        nn.init.orthogonal_(self.output_id_emb.weight)

        num_non_input = spec.num_layers - 1
        self.bias_lin_vec = nn.Parameter(torch.randn(num_non_input, 1, d_model) * 0.5)
        self.bias_asinh_vec = nn.Parameter(torch.randn(num_non_input, 1, d_model) * 0.25)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.05)

    def forward(self, node_biases: torch.Tensor) -> torch.Tensor:
        batch_size = node_biases.shape[0]
        in_s, in_e = self.spec.layer_offsets[0]
        out_s, out_e = self.spec.layer_offsets[-1]

        cls = self.cls_token.expand(batch_size, -1, -1)
        h_in = self.input_id_emb(self.spec.node_input_ids[in_s:in_e]).unsqueeze(0).expand(batch_size, -1, -1)

        parts = [cls, h_in]
        for layer_idx in range(1, self.spec.num_layers):
            ls, le = self.spec.layer_offsets[layer_idx]
            b = node_biases[:, ls:le].unsqueeze(-1)
            b_enc = b * self.bias_lin_vec[layer_idx - 1] + torch.asinh(b) * self.bias_asinh_vec[layer_idx - 1]
            if layer_idx == self.spec.num_layers - 1:
                out_emb = self.output_id_emb(self.spec.node_output_ids[out_s:out_e]).unsqueeze(0)
                parts.append(out_emb + b_enc)
            else:
                parts.append(b_enc)

        return torch.cat(parts, dim=1)


class EdgeEncoder(nn.Module):
    """Position-aware spatial encoder for directed edges (Linear 1x1, Conv2d kxk, PoolLinear pxp)."""

    def __init__(self, spec: PolicyGraphSpec, d_edge: int):
        super().__init__()
        self.spec = spec
        self.num_weight_layers = spec.num_weight_layers
        self.edge_type_emb = nn.Embedding(2 * self.num_weight_layers, d_edge)
        nn.init.normal_(self.edge_type_emb.weight, std=0.05)
        # Per-layer linear projection preserves exact 2D kernel/grid positions (dy, dx).
        self.weight_projs = nn.ModuleList(
            [nn.Linear(2 * sl.spatial_size, d_edge) for sl in spec.param_slices]
        )

    def _encode_block(
        self,
        w4: torch.Tensor,
        layer_idx: int,
        edge_type_idx: int,
        layer_scale: float,
    ) -> torch.Tensor:
        w_s = w4 * layer_scale
        w_feat = torch.cat([w_s, torch.asinh(w_s)], dim=-1)  # [B, dst, src, 2 * S]
        type_bias = self.edge_type_emb.weight[edge_type_idx].view(1, 1, 1, -1)
        return self.weight_projs[layer_idx](w_feat) + type_bias

    def forward(self, spatial_weight_blocks: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        fwd_edges = []
        bwd_edges = []
        for idx, (sl, w4) in enumerate(zip(self.spec.param_slices, spatial_weight_blocks)):
            # Variance-preserving scale matching orthogonal / Kaiming init across both Linear and Conv2d.
            layer_scale = math.sqrt(max(sl.in_dim * sl.spatial_size, sl.out_dim))
            fwd_edges.append(self._encode_block(w4, idx, 2 * idx, layer_scale))
            bwd_edges.append(self._encode_block(w4.transpose(1, 2), idx, 2 * idx + 1, layer_scale))
        return fwd_edges, bwd_edges


class GraphTransformerBlock(nn.Module):
    """Block-sparse edge-biased Graph Transformer layer supporting Linear, Conv2d, and PoolLinear edges.

    For spatial edges (`spatial_size > 1`), synaptic message passing contracts the `(k_h, k_w)` or
    `(p_h, p_w)` spatial kernel against `B_s = min(S, 4)` orthogonal geometric filter bases
    (DC, x-gradient, y-gradient, curvature) so edge-detector filters propagate full-strength
    signed messages while remaining 100% equivariant to channel and neuron permutations.
    """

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
        max_spatial_bases: int = 4,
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
        self.num_weight_layers = spec.num_weight_layers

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

        self.attn_scale = nn.Parameter(torch.full((d_model,), 0.2))
        self.ffn_scale = nn.Parameter(torch.full((d_model,), 0.2))

        if use_signed_mp:
            self.spatial_bases = nn.ParameterList()
            self.fwd_mp_projs = nn.ModuleList()
            self.bwd_mp_projs = nn.ModuleList()
            for sl in spec.param_slices:
                n_bases = 1 if sl.spatial_size == 1 else min(sl.spatial_size, max_spatial_bases)
                basis = _init_spatial_basis(sl.spatial_h, sl.spatial_w, n_bases)
                self.spatial_bases.append(nn.Parameter(basis, requires_grad=(sl.spatial_size > 1)))
                fwd_list = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_bases)])
                bwd_list = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_bases)])
                for lin in (*fwd_list, *bwd_list):
                    nn.init.orthogonal_(lin.weight, gain=0.8 / math.sqrt(n_bases))
                self.fwd_mp_projs.append(fwd_list)
                self.bwd_mp_projs.append(bwd_list)
            self.mp_scale = nn.Parameter(torch.full((d_model,), 1.0))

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
        x: torch.Tensor,
        fwd_edges: list[torch.Tensor],
        bwd_edges: list[torch.Tensor],
        spatial_weight_blocks: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        batch_size, num_seq, _ = x.shape
        x_norm = self.norm_node1(x)

        qkv = self.qkv(x_norm).view(batch_size, num_seq, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        base_bias = (
            self.pair_type_bias(self.spec.pair_type_ids) + self.self_bias(self.spec.is_self)
        ).permute(2, 0, 1).unsqueeze(0)
        dynamic_bias = x.new_zeros(batch_size, self.num_heads, num_seq, num_seq)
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

        if self.use_signed_mp:
            mp_bound = 4.0
            mp_acc: list[list[torch.Tensor]] = [[] for _ in range(self.spec.num_layers)]
            for idx, (sl, w4) in enumerate(zip(self.spec.param_slices, spatial_weight_blocks)):
                src_s, src_e = self.spec.seq_layer_offsets[idx]
                dst_s, dst_e = self.spec.seq_layer_offsets[idx + 1]
                h_src = x[:, src_s:src_e, :]
                h_dst = x[:, dst_s:dst_e, :]

                if sl.spatial_size == 1:
                    w2 = w4.squeeze(-1)
                    raw_fwd = torch.bmm(w2, self.fwd_mp_projs[idx][0](h_src))
                    raw_bwd = torch.bmm(w2.transpose(-1, -2), self.bwd_mp_projs[idx][0](h_dst))
                else:
                    # Contract [B, dst, src, S] against orthogonal 2D geometric basis [S, B_s] -> [B, B_s, dst, src]
                    basis = self.spatial_bases[idx]
                    # Scale by sqrt(spatial_size) so orthogonal Conv2d/PoolLinear has O(1) operator norm per basis
                    m_bases = torch.einsum("bdis,sr->brdi", w4, basis) * math.sqrt(sl.spatial_size)
                    raw_fwd = None
                    raw_bwd = None
                    for r in range(basis.shape[1]):
                        m_r = m_bases[:, r, :, :]
                        f_r = torch.bmm(m_r, self.fwd_mp_projs[idx][r](h_src))
                        b_r = torch.bmm(m_r.transpose(-1, -2), self.bwd_mp_projs[idx][r](h_dst))
                        raw_fwd = f_r if raw_fwd is None else (raw_fwd + f_r)
                        raw_bwd = b_r if raw_bwd is None else (raw_bwd + b_r)

                mp_acc[idx + 1].append(mp_bound * torch.tanh(raw_fwd / mp_bound))
                mp_acc[idx].append(mp_bound * torch.tanh(raw_bwd / mp_bound))

            mp_parts = [x.new_zeros(batch_size, 1, self.d_model)]
            for layer_idx in range(self.spec.num_layers):
                layer_sum = mp_acc[layer_idx][0]
                for m in mp_acc[layer_idx][1:]:
                    layer_sum = layer_sum + m
                mp_parts.append(layer_sum)
            mp_update = torch.cat(mp_parts, dim=1) * self.mp_scale.view(1, 1, -1)
            x = x + attn_update + self.resid_drop(mp_update)
        else:
            x = x + attn_update

        x = x + self.ffn(self.norm_node2(x)) * self.ffn_scale.view(1, 1, -1)

        if self.update_edges:
            x_post = self.norm_edge_node(x)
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
            return x, new_fwd, new_bwd

        return x, fwd_edges, bwd_edges


class StrategyCriticModel(nn.Module):
    """Unified Block-Sparse Graph Transformer strategy critic for both MLP and CNN+MLP policies.

    Properties:
    - Exact 1-to-1 graph representation of every policy parameter:
      * Linear weights -> 1x1 directed edges; Conv2d kernels -> (k_h, k_w) directed edges;
        Pool->Linear bridge weights -> (p_h, p_w) directed edges; biases -> node features.
    - Strictly invariant to hidden conv-channel permutations AND hidden MLP-neuron permutations.
    - Signed `symlog` return transform + Huber + pairwise RankNet loss adapts automatically to any
      environment return scale.
    - Fully differentiable w.r.t. every weight and bias for direct policy gradient ascent.
    """

    def __init__(
        self,
        graph_spec: PolicyGraphSpec,
        d_model: int = 32,
        d_edge: int = 8,
        num_layers: int = 3,
        num_heads: int = 4,
        ffn_mult: int = 2,
        dropout: float = 0.0,
        head_dropout: float = 0.1,
        update_edges: bool = True,
        use_signed_mp: bool = True,
        return_transform: str = "symlog",
        return_mean: float = 0.0,
        return_std: float = 1.0,
        num_value_heads: int = 4,
        prior_scale: float = 0.25,
        bootstrap_prob: float = 0.75,
    ):
        super().__init__()
        if return_transform not in ("raw", "symlog", "log1p"):
            raise ValueError(f"Unsupported return_transform '{return_transform}'. Choose 'symlog', 'raw', or 'log1p'.")

        self.graph_spec = graph_spec
        self.d_model = d_model
        self.d_edge = d_edge
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.return_transform = return_transform
        self.num_value_heads = max(1, int(num_value_heads))
        self.prior_scale = float(prior_scale)
        self.bootstrap_prob = float(bootstrap_prob)

        self.node_encoder = NodeEncoder(graph_spec, d_model=d_model)
        self.edge_encoder = EdgeEncoder(graph_spec, d_edge=d_edge)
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
                )
                for idx in range(num_layers)
            ]
        )

        self.d_io = min(d_model, max(8, 128 // max(1, graph_spec.layer_dims[0] + graph_spec.layer_dims[-1])))
        self.input_readout_proj = nn.Linear(d_model, self.d_io) if self.d_io < d_model else nn.Identity()
        self.output_readout_proj = nn.Linear(d_model, self.d_io) if self.d_io < d_model else nn.Identity()

        num_hidden_layers = graph_spec.num_layers - 2
        readout_dim = (
            d_model
            + graph_spec.layer_dims[0] * self.d_io
            + graph_spec.layer_dims[-1] * self.d_io
            + 2 * num_hidden_layers * d_model
        )
        head_hidden = max(64, d_model * 3)
        self.readout_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(readout_dim, head_hidden),
                    nn.GELU(),
                    nn.Dropout(head_dropout),
                    nn.Linear(head_hidden, head_hidden // 2),
                    nn.GELU(),
                    nn.Linear(head_hidden // 2, 1),
                )
                for _ in range(self.num_value_heads)
            ]
        )
        if self.num_value_heads > 1 and self.prior_scale > 0.0:
            self.prior_heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(readout_dim, head_hidden // 2),
                        nn.GELU(),
                        nn.Linear(head_hidden // 2, 1),
                    )
                    for _ in range(self.num_value_heads)
                ]
            )
            for p in self.prior_heads.parameters():
                p.requires_grad_(False)
        else:
            self.prior_heads = None

        self.register_buffer("return_mean", torch.tensor(float(return_mean), dtype=torch.float32))
        self.register_buffer("return_std", torch.tensor(max(float(return_std), 1e-4), dtype=torch.float32))

    def transform_return(self, returns: torch.Tensor) -> torch.Tensor:
        if self.return_transform == "symlog":
            return symlog(returns)
        if self.return_transform == "log1p":
            return torch.log1p(torch.clamp(returns, min=0.0))
        return returns

    def inverse_transform_return(self, transformed: torch.Tensor) -> torch.Tensor:
        if self.return_transform == "symlog":
            return symexp(transformed)
        if self.return_transform == "log1p":
            return torch.expm1(torch.clamp(transformed, min=-2.0, max=12.0))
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
        return (t - self.return_mean) / self.return_std

    def denormalize_return(self, norm_returns: torch.Tensor) -> torch.Tensor:
        t = norm_returns * self.return_std + self.return_mean
        return self.inverse_transform_return(t)

    def encode_policy(self, flat_params: torch.Tensor) -> torch.Tensor:
        """Compute the permutation-invariant Graph Transformer readout embedding [B, D_readout]."""
        node_biases, spatial_weight_blocks = self.graph_spec.unpack_to_spatial_graph(flat_params)
        x = self.node_encoder(node_biases)
        fwd_edges, bwd_edges = self.edge_encoder(spatial_weight_blocks)

        for block in self.blocks:
            x, fwd_edges, bwd_edges = block(x, fwd_edges, bwd_edges, spatial_weight_blocks)

        batch_size = x.shape[0]
        cls_repr = x[:, 0, :]
        in_s, in_e = self.graph_spec.seq_layer_offsets[0]
        out_s, out_e = self.graph_spec.seq_layer_offsets[-1]
        in_repr = self.input_readout_proj(x[:, in_s:in_e, :]).reshape(batch_size, -1)
        out_repr = self.output_readout_proj(x[:, out_s:out_e, :]).reshape(batch_size, -1)

        pool_parts = [cls_repr, in_repr, out_repr]
        for layer_idx in range(1, self.graph_spec.num_layers - 1):
            hs, he = self.graph_spec.seq_layer_offsets[layer_idx]
            h_layer = x[:, hs:he, :]
            pool_parts.append(h_layer.mean(dim=1))
            pool_parts.append(torch.sqrt(h_layer.pow(2).mean(dim=1) + 1e-6))

        return torch.cat(pool_parts, dim=-1)

    def forward_heads(self, flat_params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (all value head predictions [B, K], unit-hypersphere embedding [B, D])."""
        readout = self.encode_policy(flat_params)
        z_hat = F.normalize(readout, p=2, dim=-1, eps=1e-6)
        head_outs = []
        for idx, head in enumerate(self.readout_heads):
            raw_k = head(readout).squeeze(-1)
            if self.prior_heads is not None:
                raw_k = raw_k + self.prior_scale * self.prior_heads[idx](readout).squeeze(-1)
            head_outs.append(12.0 * torch.tanh(raw_k / 12.0))
        preds = torch.stack(head_outs, dim=-1)  # [B, K]
        return preds, z_hat

    def forward_with_embedding(self, flat_params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mean normalized return prediction [B], unit-hypersphere permutation-invariant embedding [B, D])."""
        head_preds, z_hat = self.forward_heads(flat_params)
        return head_preds.mean(dim=-1), z_hat

    def forward(self, flat_params: torch.Tensor) -> torch.Tensor:
        pred, _ = self.forward_with_embedding(flat_params)
        return pred

    def compute_loss(
        self,
        flat_params: torch.Tensor,
        raw_returns: torch.Tensor,
        rank_loss_weight: float = 0.5,
        rank_margin_eps: float = 0.05,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        head_preds, _ = self.forward_heads(flat_params)  # [B, K]
        targets = self.normalize_return(raw_returns)
        b_size, k_heads = head_preds.shape

        if k_heads == 1:
            preds = head_preds[:, 0]
            primary_loss = F.huber_loss(preds, targets, delta=2.0)
            rank_loss = preds.new_tensor(0.0)
            if rank_loss_weight > 0.0:
                rank_loss = pairwise_ranking_loss(preds, targets, margin_eps=rank_margin_eps)
            head_std_val = 0.0
        else:
            p_losses = []
            r_losses = []
            use_boot = (self.bootstrap_prob < 1.0) and (b_size >= 6)
            for k in range(k_heads):
                pk = head_preds[:, k]
                if use_boot:
                    mask = torch.rand(b_size, device=pk.device) < self.bootstrap_prob
                    if int(mask.sum().item()) < 4:
                        mask = torch.ones(b_size, dtype=torch.bool, device=pk.device)
                    pk_m = pk[mask]
                    tk_m = targets[mask]
                else:
                    pk_m = pk
                    tk_m = targets
                p_losses.append(F.huber_loss(pk_m, tk_m, delta=2.0))
                if rank_loss_weight > 0.0:
                    r_losses.append(pairwise_ranking_loss(pk_m, tk_m, margin_eps=rank_margin_eps))
            primary_loss = torch.stack(p_losses).mean()
            rank_loss = torch.stack(r_losses).mean() if r_losses else head_preds.new_tensor(0.0)
            head_std_val = float(torch.sqrt(head_preds.detach().var(dim=-1, unbiased=False) + 1e-6).mean().item())

        total = primary_loss + rank_loss_weight * rank_loss
        return total, {
            "primary_loss": float(primary_loss.detach().item()),
            "rank_loss": float(rank_loss.detach().item()),
            "total_loss": float(total.detach().item()),
            "head_std": head_std_val,
        }

    def predict_return(self, flat_params: torch.Tensor) -> torch.Tensor:
        return self.denormalize_return(self.forward(flat_params))


class StrategyCriticEnsemble(nn.Module):
    """Ensemble of Graph Transformer critics with multi-head epistemic disagreement (LCB/UCB) and hypersphere diversity."""

    def __init__(self, graph_spec: PolicyGraphSpec, num_critics: int = 1, **critic_kwargs):
        super().__init__()
        self.graph_spec = graph_spec
        self.num_critics = max(1, int(num_critics))
        self.critics = nn.ModuleList(
            [StrategyCriticModel(graph_spec=graph_spec, **critic_kwargs) for _ in range(self.num_critics)]
        )

    @property
    def total_heads(self) -> int:
        return sum(c.num_value_heads for c in self.critics)

    @property
    def return_transform(self) -> str:
        return self.critics[0].return_transform

    def transform_return(self, returns: torch.Tensor) -> torch.Tensor:
        return self.critics[0].transform_return(returns)

    def denormalize_return(self, values: torch.Tensor) -> torch.Tensor:
        return self.critics[0].denormalize_return(values)

    def set_return_stats_from_raw(self, raw_returns: torch.Tensor) -> None:
        for c in self.critics:
            c.set_return_stats_from_raw(raw_returns)

    def forward_all(self, flat_params: torch.Tensor) -> torch.Tensor:
        """Return predictions across all ensemble members and value heads [M * K, B]."""
        blocks = [c.forward_heads(flat_params)[0].transpose(0, 1) for c in self.critics]
        return torch.cat(blocks, dim=0)

    def forward_mean_std(self, flat_params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        preds = self.forward_all(flat_params)  # [M * K, B]
        mean = preds.mean(dim=0)
        if preds.shape[0] <= 1:
            std = torch.zeros_like(mean)
        else:
            std = torch.sqrt(preds.var(dim=0, unbiased=False) + 1e-6)
        return mean, std

    def forward_mean_std_embed(self, flat_params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mean_pred [B], epistemic_std [B], concatenated unit-hypersphere embedding [B, D])."""
        preds_list = []
        embeds_list = []
        for c in self.critics:
            pk, z = c.forward_heads(flat_params)  # [B, K], [B, D]
            preds_list.append(pk.transpose(0, 1))
            embeds_list.append(z)
        preds = torch.cat(preds_list, dim=0)  # [M * K, B]
        mean = preds.mean(dim=0)
        std = torch.zeros_like(mean) if preds.shape[0] <= 1 else torch.sqrt(preds.var(dim=0, unbiased=False) + 1e-6)
        z_cat = F.normalize(torch.cat(embeds_list, dim=-1), p=2, dim=-1, eps=1e-6)
        return mean, std, z_cat

    def forward(self, flat_params: torch.Tensor, lcb_beta: float = 0.0) -> torch.Tensor:
        mean, std = self.forward_mean_std(flat_params)
        if lcb_beta > 0.0 and self.total_heads > 1:
            return mean - lcb_beta * std
        return mean

    def predict_return(self, flat_params: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward_mean_std(flat_params)
        return self.denormalize_return(mean)
