import copy
import math
from typing import Sequence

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


def _apply_policy_activation(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "tanh":
        return torch.tanh(x)
    if name == "relu":
        return F.relu(x)
    if name == "gelu":
        return F.gelu(x)
    if name == "silu":
        return F.silu(x)
    raise ValueError(f"Unsupported policy activation '{name}'.")


def batched_policy_action_dist(
    flat_params: torch.Tensor,
    spec: PolicyGraphSpec,
    norm_obs: torch.Tensor,
    action_type: str,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Vectorized differentiable policy forward for B MLP policies over M states each.

    Args:
        flat_params: [B, P] flat policy parameters.
        spec: PolicyGraphSpec (MLP where spatial_size == 1 for all layers).
        norm_obs: [B, M, D_in] or [M, D_in] normalized observations.
        action_type: 'continuous' (returns tanh(raw) in [-1, 1]) or 'discrete' (returns softmax(raw/T)).
    Returns:
        [B, M, A] differentiable w.r.t. both flat_params and norm_obs.
    """
    node_biases, spatial_blocks = spec.unpack_to_spatial_graph(flat_params)
    b_size = flat_params.shape[0]
    if norm_obs.ndim == 2:
        h = norm_obs.unsqueeze(0).expand(b_size, -1, -1)
    else:
        h = norm_obs
    num_w = len(spatial_blocks)
    skips = getattr(spec, "incoming_skips", None)
    h_cache = [h] if skips else None
    for l_idx, w4 in enumerate(spatial_blocks):
        w = w4.squeeze(-1)  # [B, out, in]
        ls, le = spec.layer_offsets[l_idx + 1]
        bias = node_biases[:, ls:le].unsqueeze(1)  # [B, 1, out]
        h = torch.einsum("boi,bmi->bmo", w, h) + bias
        if l_idx < num_w - 1:
            h = _apply_policy_activation(h, spec.activation)
            if h_cache is not None:
                srcs = skips.get(l_idx + 1)
                if srcs:
                    for s_l in srcs:
                        h = h + h_cache[s_l]
        if h_cache is not None:
            h_cache.append(h)
    if action_type == "continuous":
        return torch.tanh(h)
    return F.softmax(h / max(float(temperature), 0.1), dim=-1)


def batched_policy_action_dist_hetero(
    specs: Sequence[PolicyGraphSpec],
    flat_params_list: Sequence[torch.Tensor],
    norm_obs: torch.Tensor,
    action_type: str,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Differentiable vectorized policy forward across B heterogeneous architectures via bucketing.

    Args:
        specs: length-B sequence of PolicyGraphSpec.
        flat_params_list: length-B sequence of 1D flat parameter tensors [P_i] (differentiable).
        norm_obs: [B, M, D_in] or [M, D_in] normalized observations.
        action_type: 'continuous' or 'discrete'.
    Returns:
        [B, M, A] differentiable w.r.t. every tensor in flat_params_list and norm_obs.
    """
    n = len(flat_params_list)
    if n == 0:
        dev = norm_obs.device
        m_dim = norm_obs.shape[1] if norm_obs.ndim == 3 else norm_obs.shape[0]
        return torch.zeros((0, m_dim, 0), dtype=norm_obs.dtype, device=dev)
    buckets: dict[tuple, tuple[PolicyGraphSpec, list[int], list[torch.Tensor]]] = {}
    for i, (sp, fp) in enumerate(zip(specs, flat_params_list)):
        key = sp.arch_key
        if key not in buckets:
            buckets[key] = (sp, [], [])
        buckets[key][1].append(i)
        buckets[key][2].append(fp.reshape(-1))
    if len(buckets) == 1:
        sp, _, plist = next(iter(buckets.values()))
        p_b = torch.stack(plist, dim=0)
        return batched_policy_action_dist(p_b, sp, norm_obs, action_type, temperature=temperature)
    act_slots: list[torch.Tensor | None] = [None] * n
    obs_is_3d = norm_obs.ndim == 3
    for sp, idxs, plist in buckets.values():
        p_b = torch.stack(plist, dim=0)
        o_b = norm_obs[idxs] if obs_is_3d else norm_obs
        a_b = batched_policy_action_dist(p_b, sp, o_b, action_type, temperature=temperature)
        for j, orig_i in enumerate(idxs):
            act_slots[orig_i] = a_b[j]
    return torch.stack(act_slots, dim=0)  # type: ignore[arg-type]


def compute_node_probe_features(
    node_biases: torch.Tensor,
    spatial_weight_blocks: list[torch.Tensor],
    spec: PolicyGraphSpec,
    probe_obs: torch.Tensor,
) -> list[torch.Tensor] | None:
    """Compute strictly permutation-equivariant per-neuron activation moments [B, n_l, 3] on real trajectory probe states."""
    if probe_obs is None or probe_obs.numel() == 0:
        return None
    if any(sl.spatial_size != 1 for sl in spec.param_slices):
        return None
    b_size = node_biases.shape[0]
    h = probe_obs.to(device=node_biases.device, dtype=node_biases.dtype).unsqueeze(0).expand(b_size, -1, -1)
    num_w = len(spatial_weight_blocks)
    skips = getattr(spec, "incoming_skips", None)
    h_cache = [h] if skips else None
    feats: list[torch.Tensor] = []
    for l_idx, w4 in enumerate(spatial_weight_blocks):
        w = w4.squeeze(-1)  # [B, out, in]
        ls, le = spec.layer_offsets[l_idx + 1]
        bias = node_biases[:, ls:le].unsqueeze(1)
        pre = torch.einsum("boi,bmi->bmo", w, h) + bias
        act = _apply_policy_activation(pre, spec.activation) if l_idx < num_w - 1 else pre
        if l_idx < num_w - 1 and h_cache is not None:
            srcs = skips.get(l_idx + 1)
            if srcs:
                for s_l in srcs:
                    act = act + h_cache[s_l]
        if h_cache is not None:
            h_cache.append(act)
        m_act = act.mean(dim=1)
        s_act = torch.sqrt(act.var(dim=1, unbiased=False) + 1e-5)
        sat = torch.tanh(pre.abs() / 2.5).mean(dim=1)
        feats.append(torch.stack([m_act, s_act, sat], dim=-1))  # [B, n_l, 3]
        h = act
    return feats


def pairwise_ranking_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    margin_eps: float = 0.05,
    temperature: float = 4.0,
    pair_weight_mat: torch.Tensor | None = None,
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
    if pair_weight_mat is not None:
        weights = weights * pair_weight_mat[mask]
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
    """Encodes neuron/channel biases, optional permutation-equivariant trajectory probe activations, and IO identities.

    Hidden conv channels and hidden MLP neurons carry NO index embedding and NO constant layer offset,
    preserving exact channel/neuron permutation invariance and preventing W @ const row-sum noise.
    When `arch_agnostic=True`, bias and probe projections are shared across depths so one encoder handles
    arbitrary depths, hidden widths, and residual skip graphs for the same (obs_dim, action_dim).
    """

    def __init__(
        self,
        spec: PolicyGraphSpec,
        d_model: int,
        use_node_probes: bool = False,
        arch_agnostic: bool = False,
        noise_input_dim: int = 0,
    ):
        super().__init__()
        self.spec = spec
        self.d_model = d_model
        self.use_node_probes = bool(use_node_probes)
        self.arch_agnostic = bool(arch_agnostic)
        self.noise_input_dim = max(0, int(noise_input_dim))
        self.state_in_dim = int(spec.layer_dims[0]) - self.noise_input_dim
        if self.state_in_dim <= 0:
            raise ValueError(
                f"noise_input_dim ({self.noise_input_dim}) must be strictly less than input layer dim ({spec.layer_dims[0]})."
            )

        self.input_id_emb = nn.Embedding(self.state_in_dim, d_model)
        self.output_id_emb = nn.Embedding(spec.layer_dims[-1], d_model)
        nn.init.orthogonal_(self.input_id_emb.weight)
        nn.init.orthogonal_(self.output_id_emb.weight)
        if self.noise_input_dim > 0:
            # All isotropic noise inputs eps_0..eps_{d_eps-1} share ONE identical embedding
            # so GraphCritic is strictly permutation-invariant over columns of W_eps.
            self.noise_in_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.1)
        else:
            self.noise_in_emb = None

        if self.arch_agnostic:
            self.bias_lin_vec = nn.Parameter(torch.randn(1, 1, d_model) * 0.5)
            self.bias_asinh_vec = nn.Parameter(torch.randn(1, 1, d_model) * 0.25)
            self.out_bias_lin_vec = nn.Parameter(torch.randn(1, 1, d_model) * 0.5)
            self.out_bias_asinh_vec = nn.Parameter(torch.randn(1, 1, d_model) * 0.25)
            if self.use_node_probes:
                self.probe_proj = nn.Linear(3, d_model, bias=False)
                self.out_probe_proj = nn.Linear(3, d_model, bias=False)
                nn.init.normal_(self.probe_proj.weight, std=0.05)
                nn.init.normal_(self.out_probe_proj.weight, std=0.05)
                self.probe_projs = None
            else:
                self.probe_proj = None
                self.out_probe_proj = None
                self.probe_projs = None
        else:
            num_non_input = spec.num_layers - 1
            self.bias_lin_vec = nn.Parameter(torch.randn(num_non_input, 1, d_model) * 0.5)
            self.bias_asinh_vec = nn.Parameter(torch.randn(num_non_input, 1, d_model) * 0.25)
            self.probe_proj = None
            self.out_probe_proj = None
            if self.use_node_probes:
                self.probe_projs = nn.ModuleList([nn.Linear(3, d_model, bias=False) for _ in range(num_non_input)])
                for p in self.probe_projs:
                    nn.init.normal_(p.weight, std=0.05)
            else:
                self.probe_projs = None

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.05)

    def forward(
        self,
        node_biases: torch.Tensor,
        probe_feats: list[torch.Tensor] | None = None,
        spec: PolicyGraphSpec | None = None,
    ) -> torch.Tensor:
        active_spec = self.spec if spec is None else spec
        batch_size = node_biases.shape[0]
        device = node_biases.device
        in_s, in_e = active_spec.layer_offsets[0]
        out_s, out_e = active_spec.layer_offsets[-1]

        cls = self.cls_token.expand(batch_size, -1, -1)
        out_ids = active_spec.node_output_ids[out_s:out_e].to(device=device)
        if self.noise_input_dim > 0:
            state_end = in_s + self.state_in_dim
            state_in_ids = active_spec.node_input_ids[in_s:state_end].to(device=device)
            h_state_in = self.input_id_emb(state_in_ids).unsqueeze(0).expand(batch_size, -1, -1)
            n_noise = in_e - state_end
            h_noise_in = self.noise_in_emb.expand(batch_size, n_noise, -1)
            h_in = torch.cat([h_state_in, h_noise_in], dim=1)
        else:
            in_ids = active_spec.node_input_ids[in_s:in_e].to(device=device)
            h_in = self.input_id_emb(in_ids).unsqueeze(0).expand(batch_size, -1, -1)

        if self.arch_agnostic:
            out_emb = self.output_id_emb(out_ids).unsqueeze(0)
            b_out = node_biases[:, out_s:out_e].unsqueeze(-1)
            h_out = out_emb + b_out * self.out_bias_lin_vec + torch.asinh(b_out) * self.out_bias_asinh_vec
            if self.out_probe_proj is not None and probe_feats is not None:
                h_out = h_out + self.out_probe_proj(probe_feats[-1])
            if out_s > in_e:
                b_hid = node_biases[:, in_e:out_s].unsqueeze(-1)
                h_hid = b_hid * self.bias_lin_vec + torch.asinh(b_hid) * self.bias_asinh_vec
                if self.probe_proj is not None and probe_feats is not None and len(probe_feats) > 1:
                    h_hid = h_hid + self.probe_proj(torch.cat(probe_feats[:-1], dim=1))
                return torch.cat([cls, h_in, h_hid, h_out], dim=1)
            return torch.cat([cls, h_in, h_out], dim=1)

        parts = [cls, h_in]
        for layer_idx in range(1, active_spec.num_layers):
            ls, le = active_spec.layer_offsets[layer_idx]
            b = node_biases[:, ls:le].unsqueeze(-1)
            b_enc = b * self.bias_lin_vec[layer_idx - 1] + torch.asinh(b) * self.bias_asinh_vec[layer_idx - 1]
            if self.probe_projs is not None and probe_feats is not None:
                b_enc = b_enc + self.probe_projs[layer_idx - 1](probe_feats[layer_idx - 1])
            if layer_idx == active_spec.num_layers - 1:
                out_emb = self.output_id_emb(out_ids).unsqueeze(0)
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
        sequential_mp: bool = False,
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
        self.sequential_mp = sequential_mp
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

    def _signed_fwd(self, idx: int, sl, w4: torch.Tensor, h_src: torch.Tensor) -> torch.Tensor:
        if sl.spatial_size == 1:
            return torch.bmm(w4.squeeze(-1), self.fwd_mp_projs[idx][0](h_src))
        basis = self.spatial_bases[idx]
        m_bases = torch.einsum("bdis,sr->brdi", w4, basis) * math.sqrt(sl.spatial_size)
        out = None
        for r in range(basis.shape[1]):
            f_r = torch.bmm(m_bases[:, r, :, :], self.fwd_mp_projs[idx][r](h_src))
            out = f_r if out is None else (out + f_r)
        return out

    def _signed_bwd(self, idx: int, sl, w4: torch.Tensor, h_dst: torch.Tensor) -> torch.Tensor:
        if sl.spatial_size == 1:
            return torch.bmm(w4.squeeze(-1).transpose(-1, -2), self.bwd_mp_projs[idx][0](h_dst))
        basis = self.spatial_bases[idx]
        m_bases = torch.einsum("bdis,sr->brdi", w4, basis) * math.sqrt(sl.spatial_size)
        out = None
        for r in range(basis.shape[1]):
            b_r = torch.bmm(m_bases[:, r, :, :].transpose(-1, -2), self.bwd_mp_projs[idx][r](h_dst))
            out = b_r if out is None else (out + b_r)
        return out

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
            mp_s = self.mp_scale.view(1, 1, -1)
            if self.sequential_mp:
                # DNG-Encoder style layer-ordered forward (0->L-1) then backward (L-1->0) signed sweep:
                # full input->output->input signal composition inside every single block regardless of depth.
                x_mid = x + attn_update
                h_cls = x_mid[:, :1, :]
                h_layers = [x_mid[:, ls:le, :] for (ls, le) in self.spec.seq_layer_offsets]
                for idx, (sl, w4) in enumerate(zip(self.spec.param_slices, spatial_weight_blocks)):
                    raw_fwd = self._signed_fwd(idx, sl, w4, h_layers[idx])
                    h_layers[idx + 1] = h_layers[idx + 1] + self.resid_drop(
                        mp_bound * torch.tanh(raw_fwd / mp_bound) * mp_s
                    )
                for idx in range(self.num_weight_layers - 1, -1, -1):
                    sl = self.spec.param_slices[idx]
                    w4 = spatial_weight_blocks[idx]
                    raw_bwd = self._signed_bwd(idx, sl, w4, h_layers[idx + 1])
                    h_layers[idx] = h_layers[idx] + self.resid_drop(
                        mp_bound * torch.tanh(raw_bwd / mp_bound) * mp_s
                    )
                x = torch.cat([h_cls, *h_layers], dim=1)
            else:
                mp_acc: list[list[torch.Tensor]] = [[] for _ in range(self.spec.num_layers)]
                for idx, (sl, w4) in enumerate(zip(self.spec.param_slices, spatial_weight_blocks)):
                    src_s, src_e = self.spec.seq_layer_offsets[idx]
                    dst_s, dst_e = self.spec.seq_layer_offsets[idx + 1]
                    raw_fwd = self._signed_fwd(idx, sl, w4, x[:, src_s:src_e, :])
                    raw_bwd = self._signed_bwd(idx, sl, w4, x[:, dst_s:dst_e, :])
                    mp_acc[idx + 1].append(mp_bound * torch.tanh(raw_fwd / mp_bound))
                    mp_acc[idx].append(mp_bound * torch.tanh(raw_bwd / mp_bound))

                mp_parts = [x.new_zeros(batch_size, 1, self.d_model)]
                for layer_idx in range(self.spec.num_layers):
                    layer_sum = mp_acc[layer_idx][0]
                    for m in mp_acc[layer_idx][1:]:
                        layer_sum = layer_sum + m
                    mp_parts.append(layer_sum)
                mp_update = torch.cat(mp_parts, dim=1) * mp_s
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


class _MultiHeadCrossAttn(nn.Module):
    """Lightweight Multi-Head Attention supporting both self-attention and cross-attention."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        b, nq, _ = q_in.shape
        nk = kv_in.shape[1]
        q = self.q_proj(q_in).view(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(kv_in).view(b, nk, 2, self.num_heads, self.head_dim)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(self.attn_drop(attn), v).transpose(1, 2).reshape(b, nq, self.d_model)
        return self.resid_drop(self.out_proj(out))


class HierarchicalGraphTransformerBlock(nn.Module):
    """Hierarchical Sequential Graph Metanetwork block (H-GMN + DNG-Encoder, O(N) attention).

    Eliminates the O(N^2) dense attention bottleneck on wide policies (e.g. Humanoid 621 nodes):
      1. Sequential layer-ordered forward (0->L-1) then backward (L-1->0) signed + edge-magnitude MP.
      2. Bottom-up attention pooling: per-layer summary tokens (K per layer) attend over layer neurons (O(N*K)).
      3. Global hierarchical self-attention over [CLS] + all layer summary tokens (O((L*K+1)^2)).
      4. Top-down cross-attention broadcast from [CLS, layer_tokens] back to neurons (O(N*K)) + FFN.
    Exact hidden-neuron & conv-channel permutation equivariance (<1e-5).
    """

    def __init__(
        self,
        spec: PolicyGraphSpec,
        d_model: int,
        num_heads: int,
        num_layer_tokens: int = 2,
        ffn_mult: int = 2,
        dropout: float = 0.0,
        max_spatial_bases: int = 4,
        use_bipartite_attn: bool = False,
        d_edge: int = 8,
    ):
        super().__init__()
        self.spec = spec
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_layer_tokens = num_layer_tokens
        self.num_weight_layers = spec.num_weight_layers
        self.use_bipartite_attn = use_bipartite_attn
        self.d_edge = d_edge
        self.resid_drop = nn.Dropout(dropout)

        # 1. Sequential signed + unsigned edge-magnitude message passing
        self.spatial_bases = nn.ParameterList()
        self.fwd_mp_projs = nn.ModuleList()
        self.bwd_mp_projs = nn.ModuleList()
        self.fwd_mag_projs = nn.ModuleList()
        self.bwd_mag_projs = nn.ModuleList()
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

            f_mag = nn.Linear(d_model, d_model, bias=False)
            b_mag = nn.Linear(d_model, d_model, bias=False)
            nn.init.orthogonal_(f_mag.weight, gain=0.25)
            nn.init.orthogonal_(b_mag.weight, gain=0.25)
            self.fwd_mag_projs.append(f_mag)
            self.bwd_mag_projs.append(b_mag)
        self.mp_scale = nn.Parameter(torch.full((d_model,), 1.0))
        self.skip_bwd_scale = (
            nn.Parameter(torch.full((d_model,), 0.5)) if bool(spec.skip_connections) else None
        )

        # Optional edge-sparse bipartite attention strictly along adjacent connected layers (O(E), no N x N!)
        if use_bipartite_attn:
            self.norm_bip = nn.LayerNorm(d_model)
            self.bip_qkv = nn.Linear(d_model, 3 * d_model)
            self.bip_out = nn.Linear(d_model, d_model)
            self.bip_drop = nn.Dropout(dropout)
            self.bip_scale_attn = 1.0 / math.sqrt(self.head_dim)
            self.fwd_edge_attn_bias = nn.ModuleList([nn.Linear(d_edge, num_heads) for _ in range(self.num_weight_layers)])
            self.bwd_edge_attn_bias = nn.ModuleList([nn.Linear(d_edge, num_heads) for _ in range(self.num_weight_layers)])
            self.fwd_edge_val_out = nn.Parameter(torch.empty(self.num_weight_layers, num_heads, d_edge, self.head_dim))
            self.bwd_edge_val_out = nn.Parameter(torch.empty(self.num_weight_layers, num_heads, d_edge, self.head_dim))
            nn.init.normal_(self.fwd_edge_val_out, std=0.1 / math.sqrt(d_edge))
            nn.init.normal_(self.bwd_edge_val_out, std=0.1 / math.sqrt(d_edge))
            self.bip_resid_scale = nn.Parameter(torch.full((d_model,), 0.2))

        # 2. Hierarchical Neurons -> Layer Tokens -> Global Self-Attn -> Neurons
        self.norm_pool_q = nn.LayerNorm(d_model)
        self.norm_pool_kv = nn.LayerNorm(d_model)
        self.pool_attn = _MultiHeadCrossAttn(d_model, num_heads, dropout=dropout)
        self.pool_scale = nn.Parameter(torch.full((d_model,), 0.5))

        self.norm_global1 = nn.LayerNorm(d_model)
        self.global_attn = _MultiHeadCrossAttn(d_model, num_heads, dropout=dropout)
        self.global_scale = nn.Parameter(torch.full((d_model,), 0.5))
        self.norm_global2 = nn.LayerNorm(d_model)
        self.global_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )
        self.global_ffn_scale = nn.Parameter(torch.full((d_model,), 0.3))

        self.norm_bcast_q = nn.LayerNorm(d_model)
        self.norm_bcast_kv = nn.LayerNorm(d_model)
        self.bcast_attn = _MultiHeadCrossAttn(d_model, num_heads, dropout=dropout)
        self.bcast_scale = nn.Parameter(torch.full((d_model,), 0.25))

        self.norm_node_ffn = nn.LayerNorm(d_model)
        self.node_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )
        self.node_ffn_scale = nn.Parameter(torch.full((d_model,), 0.25))

    def _mp_fwd(
        self,
        idx: int,
        sl,
        w4: torch.Tensor,
        h_src: torch.Tensor,
        w_fwd_pre: torch.Tensor | None = None,
        w_mag_pre: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sl.spatial_size == 1:
            w2 = w4.squeeze(-1) if w_fwd_pre is None else w_fwd_pre
            w_mag = (w2.abs() / math.sqrt(max(sl.in_dim, 1))) if w_mag_pre is None else w_mag_pre
            w_cat = torch.cat([self.fwd_mp_projs[idx][0].weight, self.fwd_mag_projs[idx].weight], dim=0)
            p_s, p_m = F.linear(h_src, w_cat).chunk(2, dim=-1)
            return torch.bmm(w2, p_s) + torch.bmm(w_mag, p_m)
        basis = self.spatial_bases[idx]
        m_bases = torch.einsum("bdis,sr->brdi", w4, basis) * math.sqrt(sl.spatial_size)
        signed = None
        for r in range(basis.shape[1]):
            f_r = torch.bmm(m_bases[:, r, :, :], self.fwd_mp_projs[idx][r](h_src))
            signed = f_r if signed is None else (signed + f_r)
        w_mag = torch.sqrt(w4.pow(2).mean(dim=-1) + 1e-8) * math.sqrt(sl.spatial_size / max(sl.in_dim, 1))
        mag = torch.bmm(w_mag, self.fwd_mag_projs[idx](h_src))
        return signed + mag

    def _mp_bwd(
        self,
        idx: int,
        sl,
        w4: torch.Tensor,
        h_dst: torch.Tensor,
        w_bwd_pre: torch.Tensor | None = None,
        w_mag_pre: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sl.spatial_size == 1:
            w2_t = w4.squeeze(-1).transpose(-1, -2) if w_bwd_pre is None else w_bwd_pre
            w_mag = (w2_t.abs() / math.sqrt(max(sl.out_dim, 1))) if w_mag_pre is None else w_mag_pre
            w_cat = torch.cat([self.bwd_mp_projs[idx][0].weight, self.bwd_mag_projs[idx].weight], dim=0)
            p_s, p_m = F.linear(h_dst, w_cat).chunk(2, dim=-1)
            return torch.bmm(w2_t, p_s) + torch.bmm(w_mag, p_m)
        basis = self.spatial_bases[idx]
        m_bases = torch.einsum("bdis,sr->brdi", w4, basis) * math.sqrt(sl.spatial_size)
        signed = None
        for r in range(basis.shape[1]):
            b_r = torch.bmm(m_bases[:, r, :, :].transpose(-1, -2), self.bwd_mp_projs[idx][r](h_dst))
            signed = b_r if signed is None else (signed + b_r)
        w_mag = (
            torch.sqrt(w4.pow(2).mean(dim=-1) + 1e-8).transpose(-1, -2)
            * math.sqrt(sl.spatial_size / max(sl.out_dim, 1))
        )
        mag = torch.bmm(w_mag, self.bwd_mag_projs[idx](h_dst))
        return signed + mag

    def forward(
        self,
        h_layers: list[torch.Tensor],
        cls_token: torch.Tensor,
        layer_tokens: list[torch.Tensor],
        spatial_weight_blocks: list[torch.Tensor],
        fwd_edges: list[torch.Tensor] | None = None,
        bwd_edges: list[torch.Tensor] | None = None,
        precomp_weights: tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]] | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor]]:
        h_layers = list(h_layers)
        mp_bound = 4.0
        mp_s = self.mp_scale.view(1, 1, -1)
        in_skips = self.spec.incoming_skips
        out_skips = self.spec.outgoing_skips

        # (a) Optional O(E) edge-sparse bipartite attention strictly along adjacent connected layers
        if self.use_bipartite_attn and fwd_edges is not None and bwd_edges is not None:
            q_list, k_list, v_list = [], [], []
            for h_l in h_layers:
                b, n_l, _ = h_l.shape
                qkv = self.bip_qkv(self.norm_bip(h_l)).view(b, n_l, 3, self.num_heads, self.head_dim)
                q_l, k_l, v_l = qkv.unbind(dim=2)
                q_list.append(q_l.transpose(1, 2))
                k_list.append(k_l.transpose(1, 2))
                v_list.append(v_l.transpose(1, 2))

            bip_acc: list[list[torch.Tensor]] = [[] for _ in range(self.spec.num_layers)]
            for idx in range(self.num_weight_layers):
                fwd_b = self.fwd_edge_attn_bias[idx](fwd_edges[idx]).permute(0, 3, 1, 2)
                logits_f = torch.matmul(q_list[idx + 1], k_list[idx].transpose(-2, -1)) * self.bip_scale_attn + fwd_b
                alpha_f = self.bip_drop(torch.softmax(logits_f, dim=-1))
                out_f = torch.matmul(alpha_f, v_list[idx])
                agg_f = torch.einsum("bhds,bdse->bhde", alpha_f, fwd_edges[idx])
                msg_f = torch.einsum("bhde,hek->bhdk", agg_f, self.fwd_edge_val_out[idx])
                bip_acc[idx + 1].append(out_f + msg_f)

                bwd_b = self.bwd_edge_attn_bias[idx](bwd_edges[idx]).permute(0, 3, 1, 2)
                logits_b = torch.matmul(q_list[idx], k_list[idx + 1].transpose(-2, -1)) * self.bip_scale_attn + bwd_b
                alpha_b = self.bip_drop(torch.softmax(logits_b, dim=-1))
                out_b = torch.matmul(alpha_b, v_list[idx + 1])
                agg_b = torch.einsum("bhsd,bsde->bhse", alpha_b, bwd_edges[idx])
                msg_b = torch.einsum("bhse,hek->bhsk", agg_b, self.bwd_edge_val_out[idx])
                bip_acc[idx].append(out_b + msg_b)

            bip_s = self.bip_resid_scale.view(1, 1, -1)
            for l_idx in range(self.spec.num_layers):
                acc = bip_acc[l_idx][0]
                for m in bip_acc[l_idx][1:]:
                    acc = acc + m
                acc = acc * (1.0 / len(bip_acc[l_idx]))
                b, _, n_l, _ = acc.shape
                upd = self.resid_drop(self.bip_out(acc.transpose(1, 2).reshape(b, n_l, self.d_model))) * bip_s
                h_layers[l_idx] = h_layers[l_idx] + upd

        # (b) Sequential layer-ordered forward (0->L-1) then backward (L-1->0) signed + edge-mag sweep
        w_fwd_l = precomp_weights[0] if precomp_weights is not None else None
        w_bwd_l = precomp_weights[1] if precomp_weights is not None else None
        w_mf_l = precomp_weights[2] if precomp_weights is not None else None
        w_mb_l = precomp_weights[3] if precomp_weights is not None else None
        for idx, (sl, w4) in enumerate(zip(self.spec.param_slices, spatial_weight_blocks)):
            raw_fwd = self._mp_fwd(
                idx,
                sl,
                w4,
                h_layers[idx],
                w_fwd_pre=None if w_fwd_l is None else w_fwd_l[idx],
                w_mag_pre=None if w_mf_l is None else w_mf_l[idx],
            )
            dst = idx + 1
            h_dst = h_layers[dst] + self.resid_drop(mp_bound * torch.tanh(raw_fwd / mp_bound) * mp_s)
            if in_skips:
                srcs = in_skips.get(dst)
                if srcs:
                    for s_l in srcs:
                        h_dst = h_dst + h_layers[s_l]
            h_layers[dst] = h_dst

        sb_s = self.skip_bwd_scale.view(1, 1, -1) if self.skip_bwd_scale is not None else None
        for idx in range(self.num_weight_layers - 1, -1, -1):
            sl = self.spec.param_slices[idx]
            w4 = spatial_weight_blocks[idx]
            raw_bwd = self._mp_bwd(
                idx,
                sl,
                w4,
                h_layers[idx + 1],
                w_bwd_pre=None if w_bwd_l is None else w_bwd_l[idx],
                w_mag_pre=None if w_mb_l is None else w_mb_l[idx],
            )
            h_src = h_layers[idx] + self.resid_drop(mp_bound * torch.tanh(raw_bwd / mp_bound) * mp_s)
            if out_skips and sb_s is not None:
                dsts = out_skips.get(idx)
                if dsts:
                    for d_l in dsts:
                        h_src = h_src + mp_bound * torch.tanh(h_layers[d_l] / mp_bound) * sb_s
            h_layers[idx] = h_src

        # (c) Batched single-tensor Bottom-up Neurons -> Layer Summary Tokens (100% mathematically identical to per-layer loop!)
        b_size = cls_token.shape[0]
        n_lay = self.spec.num_layers
        k_tok = self.num_layer_tokens
        h_all = torch.cat(h_layers, dim=1)  # [B, N, d]
        s_all = torch.cat(layer_tokens, dim=1)  # [B, L*K, d]

        q_p = self.pool_attn.q_proj(self.norm_pool_q(s_all)).view(b_size, n_lay, k_tok, self.num_heads, self.head_dim)
        kv_p = self.pool_attn.kv_proj(self.norm_pool_kv(h_all)).view(b_size, -1, 2, self.num_heads, self.head_dim)
        k_p, v_p = kv_p[:, :, 0], kv_p[:, :, 1]
        pooled_heads = []
        for l_idx, (ls, le) in enumerate(self.spec.layer_offsets):
            q_l = q_p[:, l_idx].transpose(1, 2)        # [B, H, K, Dh]
            k_l = k_p[:, ls:le].transpose(1, 2)        # [B, H, n_l, Dh]
            v_l = v_p[:, ls:le].transpose(1, 2)        # [B, H, n_l, Dh]
            attn = torch.softmax(torch.matmul(q_l, k_l.transpose(-2, -1)) * self.pool_attn.scale, dim=-1)
            out_l = torch.matmul(self.pool_attn.attn_drop(attn), v_l).transpose(1, 2).reshape(b_size, k_tok, self.d_model)
            pooled_heads.append(out_l)
        pooled_cat = self.pool_attn.resid_drop(self.pool_attn.out_proj(torch.cat(pooled_heads, dim=1)))
        s_all = s_all + pooled_cat * self.pool_scale.view(1, 1, -1)

        # (d) Global Hierarchical Self-Attention over [CLS] + all layer summary tokens (O((L*K + 1)^2))
        global_seq = torch.cat([cls_token, s_all], dim=1)
        g_norm = self.norm_global1(global_seq)
        global_seq = global_seq + self.global_attn(g_norm, g_norm) * self.global_scale.view(1, 1, -1)
        global_seq = global_seq + self.global_ffn(self.norm_global2(global_seq)) * self.global_ffn_scale.view(1, 1, -1)

        cls_token = global_seq[:, :1, :]
        upd_lt_4d = global_seq[:, 1:, :].view(b_size, n_lay, k_tok, self.d_model)
        updated_layer_tokens = [upd_lt_4d[:, l_idx] for l_idx in range(n_lay)]

        # (e) Batched single-tensor Top-down Broadcast ([CLS, layer_tokens_l] -> Neurons) + Single-Tensor Neuron FFN
        cls_exp = cls_token.unsqueeze(1).expand(b_size, n_lay, 1, self.d_model)
        ctx_all = torch.cat([cls_exp, upd_lt_4d], dim=2)  # [B, L, K+1, d]
        q_b = self.bcast_attn.q_proj(self.norm_bcast_q(h_all)).view(b_size, -1, self.num_heads, self.head_dim)
        kv_b = self.bcast_attn.kv_proj(self.norm_bcast_kv(ctx_all)).view(
            b_size, n_lay, k_tok + 1, 2, self.num_heads, self.head_dim
        )
        k_b, v_b = kv_b[:, :, :, 0], kv_b[:, :, :, 1]
        bcast_heads = []
        for l_idx, (ls, le) in enumerate(self.spec.layer_offsets):
            q_l = q_b[:, ls:le].transpose(1, 2)        # [B, H, n_l, Dh]
            k_l = k_b[:, l_idx].transpose(1, 2)        # [B, H, K+1, Dh]
            v_l = v_b[:, l_idx].transpose(1, 2)        # [B, H, K+1, Dh]
            attn = torch.softmax(torch.matmul(q_l, k_l.transpose(-2, -1)) * self.bcast_attn.scale, dim=-1)
            out_l = torch.matmul(self.bcast_attn.attn_drop(attn), v_l).transpose(1, 2).reshape(b_size, le - ls, self.d_model)
            bcast_heads.append(out_l)
        bcast_cat = self.bcast_attn.resid_drop(self.bcast_attn.out_proj(torch.cat(bcast_heads, dim=1)))
        h_all = h_all + bcast_cat * self.bcast_scale.view(1, 1, -1)
        h_all = h_all + self.node_ffn(self.norm_node_ffn(h_all)) * self.node_ffn_scale.view(1, 1, -1)

        out_layers = [h_all[:, ls:le, :] for (ls, le) in self.spec.layer_offsets]
        return out_layers, cls_token, updated_layer_tokens


class FastGraphTransformerBlock(nn.Module):
    """Architecture-Agnostic Graph Transformer block for Critic-Guided NAS and arbitrary Residual-MLP depths.

    Matches HierarchicalGraphTransformerBlock's full multi-head attentive pooling, global self-attention,
    and multi-head cross-attention top-down broadcast (using batched single-tensor QKV/OutProj/FFN fusion),
    while sharing message-passing projections across arbitrary depths L, hidden widths n_l, and residual skips.
    Strictly hidden-neuron permutation equivariant (<1e-5) across arbitrary MLP & Residual-MLP topologies.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layer_tokens: int = 2,
        ffn_mult: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_layer_tokens = num_layer_tokens
        self.resid_drop = nn.Dropout(dropout)

        # 1. Shared fused signed + edge-magnitude linear projections (1 BLAS call per direction per layer)
        self.fwd_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.bwd_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.fwd_proj.weight[:d_model], gain=0.8)
            nn.init.orthogonal_(self.fwd_proj.weight[d_model:], gain=0.25)
            nn.init.orthogonal_(self.bwd_proj.weight[:d_model], gain=0.8)
            nn.init.orthogonal_(self.bwd_proj.weight[d_model:], gain=0.25)
        self.mp_scale = nn.Parameter(torch.full((d_model,), 1.0))
        self.skip_bwd_scale = nn.Parameter(torch.full((d_model,), 0.5))

        # 2. Exact Multi-Head Cross-Attention Pooling (batched single-tensor QKV/OutProj)
        self.norm_pool_q = nn.LayerNorm(d_model)
        self.norm_pool_kv = nn.LayerNorm(d_model)
        self.pool_attn = _MultiHeadCrossAttn(d_model, num_heads, dropout=dropout)
        self.pool_scale = nn.Parameter(torch.full((d_model,), 0.5))

        # 3. Global Self-Attention over [CLS] + all layer summary tokens (tiny O((L*K+1)^2))
        self.norm_global1 = nn.LayerNorm(d_model)
        self.global_attn = _MultiHeadCrossAttn(d_model, num_heads, dropout=dropout)
        self.global_scale = nn.Parameter(torch.full((d_model,), 0.5))
        self.norm_global2 = nn.LayerNorm(d_model)
        self.global_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )
        self.global_ffn_scale = nn.Parameter(torch.full((d_model,), 0.3))

        # 4. Exact Multi-Head Cross-Attention Top-Down Broadcast + Single-Tensor Node FFN on [B, N, d]
        self.norm_bcast_q = nn.LayerNorm(d_model)
        self.norm_bcast_kv = nn.LayerNorm(d_model)
        self.bcast_attn = _MultiHeadCrossAttn(d_model, num_heads, dropout=dropout)
        self.bcast_scale = nn.Parameter(torch.full((d_model,), 0.25))

        self.norm_node_ffn = nn.LayerNorm(d_model)
        self.node_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )
        self.node_ffn_scale = nn.Parameter(torch.full((d_model,), 0.25))

    def forward(
        self,
        h_layers: list[torch.Tensor],
        cls_token: torch.Tensor,
        layer_tokens: torch.Tensor,
        spatial_weight_blocks: list[torch.Tensor],
        spec: PolicyGraphSpec,
        precomp_weights: tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]] | None = None,
        node_lids: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Forward pass over arbitrary MLP / Residual-MLP spec.

        Args:
            h_layers: list of length L, each [B, n_l, d_model]
            cls_token: [B, 1, d_model]
            layer_tokens: [B, L, K, d_model]
            spatial_weight_blocks: list of length L-1, each [B, out, in, spatial]
            spec: active PolicyGraphSpec for this batch
        """
        h_layers = list(h_layers)
        mp_bound = 4.0
        mp_s = self.mp_scale.view(1, 1, -1)
        num_w = spec.num_weight_layers
        in_skips = spec.incoming_skips
        out_skips = spec.outgoing_skips

        if precomp_weights is None:
            w_fwd_list, w_bwd_list, w_mag_fwd_list, w_mag_bwd_list = [], [], [], []
            for idx in range(num_w):
                sl = spec.param_slices[idx]
                w4 = spatial_weight_blocks[idx]
                w2 = w4.squeeze(-1) if sl.spatial_size == 1 else w4.mean(dim=-1) * math.sqrt(sl.spatial_size)
                w_abs = w2.abs()
                w_fwd_list.append(w2)
                w_bwd_list.append(w2.transpose(-1, -2))
                w_mag_fwd_list.append(w_abs * (1.0 / math.sqrt(max(sl.in_dim, 1))))
                w_mag_bwd_list.append(w_abs.transpose(-1, -2) * (1.0 / math.sqrt(max(sl.out_dim, 1))))
        else:
            w_fwd_list, w_bwd_list, w_mag_fwd_list, w_mag_bwd_list = precomp_weights

        # (a) Sequential layer-ordered forward (0 -> L-1) sweep with exact identity skip pass-through
        for idx in range(num_w):
            p_s, p_m = self.fwd_proj(h_layers[idx]).chunk(2, dim=-1)
            raw_fwd = torch.bmm(w_fwd_list[idx], p_s) + torch.bmm(w_mag_fwd_list[idx], p_m)
            delta = self.resid_drop(mp_bound * torch.tanh(raw_fwd / mp_bound) * mp_s)
            dst = idx + 1
            h_dst = h_layers[dst] + delta
            if in_skips:
                srcs = in_skips.get(dst)
                if srcs:
                    for s_l in srcs:
                        h_dst = h_dst + h_layers[s_l]
            h_layers[dst] = h_dst

        # (b) Sequential layer-ordered backward (L-1 -> 0) sweep with bounded skip return
        sb_s = self.skip_bwd_scale.view(1, 1, -1)
        for idx in range(num_w - 1, -1, -1):
            p_s, p_m = self.bwd_proj(h_layers[idx + 1]).chunk(2, dim=-1)
            raw_bwd = torch.bmm(w_bwd_list[idx], p_s) + torch.bmm(w_mag_bwd_list[idx], p_m)
            h_src = h_layers[idx] + self.resid_drop(mp_bound * torch.tanh(raw_bwd / mp_bound) * mp_s)
            if out_skips:
                dsts = out_skips.get(idx)
                if dsts:
                    for d_l in dsts:
                        h_src = h_src + mp_bound * torch.tanh(h_layers[d_l] / mp_bound) * sb_s
            h_layers[idx] = h_src

        # (c) Batched single-tensor Multi-Head Cross-Attention Pooling ([B, N, d] -> [B, L, K, d])
        b_size = cls_token.shape[0]
        k_tok = self.num_layer_tokens
        n_lay = spec.num_layers
        h_all = torch.cat(h_layers, dim=1)  # [B, N, d]
        s_all = layer_tokens.reshape(b_size, n_lay * k_tok, self.d_model)

        q_p = self.pool_attn.q_proj(self.norm_pool_q(s_all)).view(b_size, n_lay, k_tok, self.num_heads, self.head_dim)
        kv_p = self.pool_attn.kv_proj(self.norm_pool_kv(h_all)).view(b_size, -1, 2, self.num_heads, self.head_dim)
        k_p, v_p = kv_p[:, :, 0], kv_p[:, :, 1]
        pooled_heads = []
        for l_idx, (ls, le) in enumerate(spec.layer_offsets):
            q_l = q_p[:, l_idx].transpose(1, 2)
            k_l = k_p[:, ls:le].transpose(1, 2)
            v_l = v_p[:, ls:le].transpose(1, 2)
            attn = torch.softmax(torch.matmul(q_l, k_l.transpose(-2, -1)) * self.pool_attn.scale, dim=-1)
            out_l = torch.matmul(self.pool_attn.attn_drop(attn), v_l).transpose(1, 2).reshape(b_size, k_tok, self.d_model)
            pooled_heads.append(out_l)
        pooled_cat = self.pool_attn.resid_drop(self.pool_attn.out_proj(torch.cat(pooled_heads, dim=1)))
        s_all = s_all + pooled_cat * self.pool_scale.view(1, 1, -1)

        # (d) Global Self-Attention over [CLS, all layer summary tokens]
        global_seq = torch.cat([cls_token, s_all], dim=1)
        g_norm = self.norm_global1(global_seq)
        global_seq = global_seq + self.global_attn(g_norm, g_norm) * self.global_scale.view(1, 1, -1)
        global_seq = global_seq + self.global_ffn(self.norm_global2(global_seq)) * self.global_ffn_scale.view(1, 1, -1)

        cls_token = global_seq[:, :1, :]
        layer_tokens = global_seq[:, 1:, :].view(b_size, n_lay, k_tok, self.d_model)

        # (e) Batched single-tensor Multi-Head Cross-Attention Top-Down Broadcast + Node FFN on [B, N, d]
        cls_exp = cls_token.unsqueeze(1).expand(b_size, n_lay, 1, self.d_model)
        ctx_all = torch.cat([cls_exp, layer_tokens], dim=2)  # [B, L, K+1, d]
        q_b = self.bcast_attn.q_proj(self.norm_bcast_q(h_all)).view(b_size, -1, self.num_heads, self.head_dim)
        kv_b = self.bcast_attn.kv_proj(self.norm_bcast_kv(ctx_all)).view(
            b_size, n_lay, k_tok + 1, 2, self.num_heads, self.head_dim
        )
        k_b, v_b = kv_b[:, :, :, 0], kv_b[:, :, :, 1]
        bcast_heads = []
        for l_idx, (ls, le) in enumerate(spec.layer_offsets):
            q_l = q_b[:, ls:le].transpose(1, 2)
            k_l = k_b[:, l_idx].transpose(1, 2)
            v_l = v_b[:, l_idx].transpose(1, 2)
            attn = torch.softmax(torch.matmul(q_l, k_l.transpose(-2, -1)) * self.bcast_attn.scale, dim=-1)
            out_l = torch.matmul(self.bcast_attn.attn_drop(attn), v_l).transpose(1, 2).reshape(b_size, le - ls, self.d_model)
            bcast_heads.append(out_l)
        bcast_cat = self.bcast_attn.resid_drop(self.bcast_attn.out_proj(torch.cat(bcast_heads, dim=1)))
        h_all = h_all + bcast_cat * self.bcast_scale.view(1, 1, -1)
        h_all = h_all + self.node_ffn(self.norm_node_ffn(h_all)) * self.node_ffn_scale.view(1, 1, -1)

        out_layers = [h_all[:, ls:le, :] for (ls, le) in spec.layer_offsets]
        return out_layers, cls_token, layer_tokens



class StateActionQHead(nn.Module):
    """Unified multi-head state-action readout Q_psi(s, a, theta) conditioned on StrategyCriticModel's policy readout.

    Uses K epistemic heads + fixed randomized priors on top of the shared Graph Transformer embedding (NO separate Twin-Q):
    - Default (`dueling=False`): clean single-stream MLP fusing policy readout with [s, a] (continuous) or s (discrete,
      outputting all A exact action values Q_k(s, e_a, theta) = 12 * tanh(raw_k / 12) in a single pass and dotting with pi(a|s)).
    - Opt-in (`dueling=True`): Dueling Q_psi(s, a, theta) = V_psi(s, theta) + A_psi(s, a, theta) decomposition.
    """

    def __init__(
        self,
        readout_dim: int,
        obs_dim: int,
        action_dim: int,
        action_type: str,
        hidden_dim: int = 128,
        num_value_heads: int = 8,
        prior_scale: float = 0.25,
        dueling: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.action_type = str(action_type)
        self.hidden_dim = int(hidden_dim)
        self.num_value_heads = max(1, int(num_value_heads))
        self.prior_scale = float(prior_scale)
        self.dueling = bool(dueling)

        self.policy_proj = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        if not self.dueling:
            in_sa = (self.obs_dim + self.action_dim) if self.action_type == "continuous" else self.obs_dim
            self.sa_proj = nn.Sequential(
                nn.Linear(in_sa, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.fusion = nn.Sequential(
                nn.Linear(3 * hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            out_dim = 1 if self.action_type == "continuous" else self.action_dim
            self.heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim // 2),
                        nn.SiLU(),
                        nn.Linear(hidden_dim // 2, out_dim),
                    )
                    for _ in range(self.num_value_heads)
                ]
            )
            if self.num_value_heads > 1 and self.prior_scale > 0.0:
                self.prior_heads = nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim // 2),
                            nn.SiLU(),
                            nn.Linear(hidden_dim // 2, out_dim),
                        )
                        for _ in range(self.num_value_heads)
                    ]
                )
                for p in self.prior_heads.parameters():
                    p.requires_grad_(False)
            else:
                self.prior_heads = None
            self.state_proj = None
            self.v_fusion = None
            self.v_heads = None
            self.a_fusion = None
            self.adv_heads = None
            self.v_prior_heads = None
            self.adv_prior_heads = None
        else:
            self.fusion = None
            self.heads = None
            self.prior_heads = None
            # Pure state-policy value stream V(s, theta)
            self.state_proj = nn.Sequential(
                nn.Linear(self.obs_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.v_fusion = nn.Sequential(
                nn.Linear(3 * hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.v_heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim // 2),
                        nn.SiLU(),
                        nn.Linear(hidden_dim // 2, 1),
                    )
                    for _ in range(self.num_value_heads)
                ]
            )
            if self.action_type == "continuous":
                self.sa_proj = nn.Sequential(
                    nn.Linear(self.obs_dim + self.action_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                )
                self.a_fusion = nn.Sequential(
                    nn.Linear(3 * hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                )
                adv_out_dim = 1
            else:
                self.sa_proj = None
                self.a_fusion = None
                adv_out_dim = self.action_dim

            self.adv_heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim // 2),
                        nn.SiLU(),
                        nn.Linear(hidden_dim // 2, adv_out_dim),
                    )
                    for _ in range(self.num_value_heads)
                ]
            )
            if self.num_value_heads > 1 and self.prior_scale > 0.0:
                self.v_prior_heads = nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim // 2),
                            nn.SiLU(),
                            nn.Linear(hidden_dim // 2, 1),
                        )
                        for _ in range(self.num_value_heads)
                    ]
                )
                self.adv_prior_heads = nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim // 2),
                            nn.SiLU(),
                            nn.Linear(hidden_dim // 2, adv_out_dim),
                        )
                        for _ in range(self.num_value_heads)
                    ]
                )
                for p in self.v_prior_heads.parameters():
                    p.requires_grad_(False)
                for p in self.adv_prior_heads.parameters():
                    p.requires_grad_(False)
            else:
                self.v_prior_heads = None
                self.adv_prior_heads = None

    def _encode_state_policy(self, readout: torch.Tensor, norm_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b_size, m_states, _ = norm_obs.shape
        z_pol = self.policy_proj(readout).unsqueeze(1).expand(b_size, m_states, -1)
        z_s = self.state_proj(norm_obs)
        h_v = self.v_fusion(torch.cat([z_pol, z_s, z_pol * z_s], dim=-1))
        return z_pol, h_v

    def _raw_v_heads(self, h_v: torch.Tensor) -> list[torch.Tensor]:
        v_list = []
        for idx, head in enumerate(self.v_heads):
            v_k = head(h_v)  # [B, M, 1]
            if self.v_prior_heads is not None:
                v_k = v_k + self.prior_scale * self.v_prior_heads[idx](h_v)
            v_list.append(v_k)
        return v_list

    def forward_v_only(self, readout: torch.Tensor, norm_obs: torch.Tensor) -> torch.Tensor:
        """Compute state-policy value V_psi(s, theta) [B, M, K] (exact Dueling stream when dueling=True)."""
        if self.dueling:
            _, h_v = self._encode_state_policy(readout, norm_obs)
            outs = [12.0 * torch.tanh(v_k.squeeze(-1) / 12.0) for v_k in self._raw_v_heads(h_v)]
            return torch.stack(outs, dim=-1)  # [B, M, K]
        if self.action_type != "continuous":
            return self.forward_discrete_all_q(readout, norm_obs).mean(dim=2)
        zero_act = torch.zeros(
            (norm_obs.shape[0], norm_obs.shape[1], self.action_dim),
            dtype=norm_obs.dtype,
            device=norm_obs.device,
        )
        return self.forward(readout, norm_obs, zero_act)

    def forward_discrete_all_q(self, readout: torch.Tensor, norm_obs: torch.Tensor) -> torch.Tensor:
        """Compute exact Q_k(s, e_a, theta) for ALL A discrete actions in one pass -> [B, M, A, K]."""
        if self.action_type != "discrete":
            raise RuntimeError("forward_discrete_all_q is only valid for discrete action spaces.")
        if not self.dueling:
            b_size, m_states, _ = norm_obs.shape
            z_pol = self.policy_proj(readout).unsqueeze(1).expand(b_size, m_states, -1)
            z_sa = self.sa_proj(norm_obs)
            h = self.fusion(torch.cat([z_pol, z_sa, z_pol * z_sa], dim=-1))
            outs = []
            for idx, head in enumerate(self.heads):
                raw_k = head(h)  # [B, M, A]
                if self.prior_heads is not None:
                    raw_k = raw_k + self.prior_scale * self.prior_heads[idx](h)
                outs.append(12.0 * torch.tanh(raw_k / 12.0))
            return torch.stack(outs, dim=-1)  # [B, M, A, K]

        _, h_v = self._encode_state_policy(readout, norm_obs)
        v_list = self._raw_v_heads(h_v)
        outs = []
        for idx, (v_k, adv_head) in enumerate(zip(v_list, self.adv_heads)):
            adv_k = adv_head(h_v)  # [B, M, A]
            if self.adv_prior_heads is not None:
                adv_k = adv_k + self.prior_scale * self.adv_prior_heads[idx](h_v)
            adv_centered = adv_k - adv_k.mean(dim=-1, keepdim=True)
            q_all_k = 12.0 * torch.tanh((v_k + adv_centered) / 12.0)  # [B, M, A]
            outs.append(q_all_k)
        return torch.stack(outs, dim=-1)  # [B, M, A, K]

    def forward(
        self,
        readout: torch.Tensor,
        norm_obs: torch.Tensor,
        act_dist: torch.Tensor,
    ) -> torch.Tensor:
        """Compute K epistemic Q predictions [B, M, K] for B policies over M (s, a) pairs each.

        For discrete actions, computes exact sum_a act_dist[a] * Q_k(s, e_a, theta) in a single vectorized pass,
        so both one-hot actions and categorical distributions pi(a|s) are exact without OOD interior queries.
        """
        if self.action_type != "continuous":
            q_all = self.forward_discrete_all_q(readout, norm_obs)  # [B, M, A, K]
            return (act_dist.unsqueeze(-1) * q_all).sum(dim=2)  # [B, M, K]

        if not self.dueling:
            b_size, m_states, _ = norm_obs.shape
            z_pol = self.policy_proj(readout).unsqueeze(1).expand(b_size, m_states, -1)
            z_sa = self.sa_proj(torch.cat([norm_obs, act_dist], dim=-1))
            h = self.fusion(torch.cat([z_pol, z_sa, z_pol * z_sa], dim=-1))
            outs = []
            for idx, head in enumerate(self.heads):
                raw_k = head(h)
                if self.prior_heads is not None:
                    raw_k = raw_k + self.prior_scale * self.prior_heads[idx](h)
                q_k = raw_k.squeeze(-1)
                outs.append(12.0 * torch.tanh(q_k / 12.0))
            return torch.stack(outs, dim=-1)  # [B, M, K]

        z_pol, h_v = self._encode_state_policy(readout, norm_obs)
        v_list = self._raw_v_heads(h_v)
        z_sa = self.sa_proj(torch.cat([norm_obs, act_dist], dim=-1))
        h_a = self.a_fusion(torch.cat([z_pol, z_sa, z_pol * z_sa], dim=-1))
        outs = []
        for idx, (v_k, adv_head) in enumerate(zip(v_list, self.adv_heads)):
            adv_k = adv_head(h_a)  # [B, M, 1]
            if self.adv_prior_heads is not None:
                adv_k = adv_k + self.prior_scale * self.adv_prior_heads[idx](h_a)
            q_k = (v_k + adv_k).squeeze(-1)
            outs.append(12.0 * torch.tanh(q_k / 12.0))
        return torch.stack(outs, dim=-1)  # [B, M, K]


class StrategyCriticModel(nn.Module):
    """Unified Block-Sparse Graph Transformer strategy critic for both MLP and CNN+MLP policies.

    Properties:
    - Exact 1-to-1 graph representation of every policy parameter:
      * Linear weights -> 1x1 directed edges; Conv2d kernels -> (k_h, k_w) directed edges;
        Pool->Linear bridge weights -> (p_h, p_w) directed edges; biases -> node features.
    - Strictly invariant to hidden conv-channel permutations AND hidden MLP-neuron permutations.
    - Signed `symlog` return transform + Huber + pairwise RankNet loss adapts automatically to any
      environment return scale.
    - Optional differentiable trajectory probe activations on hidden nodes (`use_node_probes`) and
      unified parameter-and-state-conditioned Q_psi(s, a, theta) readout (`enable_state_critic`).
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
        num_value_heads: int = 1,
        prior_scale: float = 0.25,
        bootstrap_prob: float = 0.75,
        critic_arch: str = "flat_gt",
        num_layer_tokens: int = 2,
        use_node_probes: bool = False,
        num_probe_states: int = 16,
        enable_state_critic: bool = False,
        state_obs_dim: int = 0,
        state_action_dim: int = 0,
        state_action_type: str = "continuous",
        state_hidden_dim: int = 128,
        dueling_state_head: bool = False,
        arch_agnostic: bool | None = None,
        noise_input_dim: int = 0,
    ):
        super().__init__()
        if return_transform not in ("raw", "symlog", "log1p"):
            raise ValueError(f"Unsupported return_transform '{return_transform}'. Choose 'symlog', 'raw', or 'log1p'.")
        if critic_arch not in ("flat_gt", "seq_gt", "hier_gt", "bipartite_gt", "fast_gt"):
            raise ValueError(
                f"Unsupported critic_arch '{critic_arch}'. Choose 'flat_gt', 'seq_gt', 'hier_gt', 'bipartite_gt', or 'fast_gt'."
            )

        self.graph_spec = graph_spec
        self.d_model = d_model
        self.d_edge = d_edge
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.critic_arch = critic_arch
        self.num_layer_tokens = max(1, int(num_layer_tokens))
        self.return_transform = return_transform
        self.num_value_heads = max(1, int(num_value_heads))
        self.prior_scale = float(prior_scale)
        self.bootstrap_prob = float(bootstrap_prob)
        self.use_node_probes = bool(use_node_probes)
        self.num_probe_states = max(1, int(num_probe_states))
        self.enable_state_critic = bool(enable_state_critic)
        self.state_obs_dim = int(state_obs_dim)
        self.state_action_dim = int(state_action_dim)
        self.state_action_type = str(state_action_type)
        self.dueling_state_head = bool(dueling_state_head)
        self.noise_input_dim = max(0, int(noise_input_dim))
        self.state_in_dim = int(graph_spec.layer_dims[0]) - self.noise_input_dim
        if self.state_in_dim <= 0:
            raise ValueError(
                f"noise_input_dim ({self.noise_input_dim}) must be < input layer dim ({graph_spec.layer_dims[0]})."
            )
        self.arch_agnostic = (critic_arch == "fast_gt") if arch_agnostic is None else bool(arch_agnostic)
        # Only use topology-agnostic shared-weight blocks when arch_agnostic=True (NAS / variable depth).
        # For fixed architectures (arch_agnostic=False), fast_gt uses the exact optimized hier_gt path!
        self.is_fast_gt = (critic_arch == "fast_gt") and self.arch_agnostic
        self.is_hierarchical = (critic_arch in ("hier_gt", "bipartite_gt")) or (
            (critic_arch == "fast_gt") and (not self.arch_agnostic)
        )

        self.node_encoder = NodeEncoder(
            graph_spec,
            d_model=d_model,
            use_node_probes=self.use_node_probes,
            arch_agnostic=self.is_fast_gt,
            noise_input_dim=self.noise_input_dim,
        )
        if self.use_node_probes:
            self.register_buffer("probe_obs", torch.zeros(self.num_probe_states, graph_spec.layer_dims[0], dtype=torch.float32))
            self.register_buffer("probe_obs_valid", torch.tensor(0, dtype=torch.long))

        if self.is_fast_gt:
            self.edge_encoder = None
            self.layer_summary_init = None
            # Role + continuous normalized-depth layer summary templates (works for ANY policy depth L >= 2)
            self.in_layer_summary_init = nn.Parameter(torch.randn(1, self.num_layer_tokens, d_model) * 0.05)
            self.out_layer_summary_init = nn.Parameter(torch.randn(1, self.num_layer_tokens, d_model) * 0.05)
            self.hid_layer_summary_init = nn.Parameter(torch.randn(1, self.num_layer_tokens, d_model) * 0.05)
            self.hid_depth_proj = nn.Linear(2, self.num_layer_tokens * d_model)
            nn.init.normal_(self.hid_depth_proj.weight, std=0.05)
            nn.init.zeros_(self.hid_depth_proj.bias)
            self.blocks = nn.ModuleList(
                [
                    FastGraphTransformerBlock(
                        d_model=d_model,
                        num_heads=num_heads,
                        num_layer_tokens=self.num_layer_tokens,
                        ffn_mult=ffn_mult,
                        dropout=dropout,
                    )
                    for _ in range(num_layers)
                ]
            )
        elif self.is_hierarchical:
            use_bip = critic_arch == "bipartite_gt"
            self.edge_encoder = EdgeEncoder(graph_spec, d_edge=d_edge) if use_bip else None
            self.layer_summary_init = nn.Parameter(
                torch.randn(graph_spec.num_layers, self.num_layer_tokens, d_model) * 0.05
            )
            self.blocks = nn.ModuleList(
                [
                    HierarchicalGraphTransformerBlock(
                        spec=graph_spec,
                        d_model=d_model,
                        num_heads=num_heads,
                        num_layer_tokens=self.num_layer_tokens,
                        ffn_mult=ffn_mult,
                        dropout=dropout,
                        use_bipartite_attn=use_bip,
                        d_edge=d_edge,
                    )
                    for _ in range(num_layers)
                ]
            )
        else:
            self.edge_encoder = EdgeEncoder(graph_spec, d_edge=d_edge)
            self.layer_summary_init = None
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
                        sequential_mp=(critic_arch == "seq_gt"),
                    )
                    for idx in range(num_layers)
                ]
            )

        self.d_io = min(d_model, max(8, 128 // max(1, self.state_in_dim + graph_spec.layer_dims[-1])))
        self.input_readout_proj = nn.Linear(d_model, self.d_io) if self.d_io < d_model else nn.Identity()
        self.output_readout_proj = nn.Linear(d_model, self.d_io) if self.d_io < d_model else nn.Identity()
        noise_pool_dim = (2 * d_model) if self.noise_input_dim > 0 else 0

        if self.is_fast_gt:
            # 100% fixed-size IO-anchored readout independent of policy depth, hidden widths, and skip connections,
            # preserving hier_gt's input/output tokens, pooled hidden tokens, and hidden-neuron mean/RMS statistics.
            readout_dim = (
                3 * d_model
                + 4 * self.num_layer_tokens * d_model
                + self.state_in_dim * self.d_io
                + noise_pool_dim
                + graph_spec.layer_dims[-1] * self.d_io
            )
        else:
            num_hidden_layers = graph_spec.num_layers - 2
            hier_tok_dim = (graph_spec.num_layers * self.num_layer_tokens * d_model) if self.is_hierarchical else 0
            readout_dim = (
                d_model
                + hier_tok_dim
                + self.state_in_dim * self.d_io
                + noise_pool_dim
                + graph_spec.layer_dims[-1] * self.d_io
                + 2 * num_hidden_layers * d_model
            )
        self.readout_dim = readout_dim
        head_hidden = max(64, d_model * 3)
        use_state_head = bool(self.enable_state_critic and self.state_obs_dim > 0 and self.state_action_dim > 0)
        if use_state_head:
            # Single unified state+parameter-conditioned head ONLY — no redundant non-state-conditioned head!
            self.readout_heads = None
            self.prior_heads = None
            self.state_q_head = StateActionQHead(
                readout_dim=readout_dim,
                obs_dim=self.state_obs_dim,
                action_dim=self.state_action_dim,
                action_type=self.state_action_type,
                hidden_dim=state_hidden_dim,
                num_value_heads=self.num_value_heads,
                prior_scale=self.prior_scale,
                dueling=self.dueling_state_head,
            )
            self.state_q_target = copy.deepcopy(self.state_q_head)
            for p in self.state_q_target.parameters():
                p.requires_grad_(False)
            self.num_anchor_init_states = 16
            self.register_buffer("anchor_init_obs", torch.zeros(self.num_anchor_init_states, self.state_obs_dim, dtype=torch.float32))
            self.register_buffer("anchor_init_obs_valid", torch.tensor(0, dtype=torch.int64))
        else:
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
            self.state_q_head = None
            self.state_q_target = None
            self.num_anchor_init_states = 0
            self.register_buffer("anchor_init_obs", torch.zeros(0, dtype=torch.float32))
            self.register_buffer("anchor_init_obs_valid", torch.tensor(0, dtype=torch.int64))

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

    def set_probe_obs(self, norm_obs: torch.Tensor) -> None:
        """Update fixed-shape anchor probe observations [M, D_in] for differentiable node activation features."""
        if not self.use_node_probes or norm_obs is None or norm_obs.numel() == 0:
            return
        src = norm_obs.detach().to(device=self.probe_obs.device, dtype=torch.float32)
        if src.ndim == 1:
            src = src.unsqueeze(0)
        n = src.shape[0]
        m = self.num_probe_states
        if n >= m:
            idx = torch.linspace(0, n - 1, steps=m, device=src.device).long()
            picked = src[idx]
        else:
            reps = (m + n - 1) // n
            picked = src.repeat(reps, 1)[:m]
        self.probe_obs.copy_(picked)
        self.probe_obs_valid.fill_(1)

    def set_init_obs(self, norm_init_obs: torch.Tensor) -> None:
        """Update fixed-shape initial-state batch S_0 [M0, D_obs] used to evaluate E_{s0}[V_psi(s0, theta)]."""
        if self.state_q_head is None or norm_init_obs is None or norm_init_obs.numel() == 0:
            return
        src = norm_init_obs.detach().to(device=self.anchor_init_obs.device, dtype=torch.float32)
        if src.ndim == 1:
            src = src.unsqueeze(0)
        n = src.shape[0]
        m = self.num_anchor_init_states
        if n >= m:
            idx = torch.linspace(0, n - 1, steps=m, device=src.device).long()
            picked = src[idx]
        else:
            reps = (m + n - 1) // n
            picked = src.repeat(reps, 1)[:m]
        self.anchor_init_obs.copy_(picked)
        self.anchor_init_obs_valid.fill_(1)

    @torch.no_grad()
    def soft_update_state_target(self, tau: float = 0.01) -> None:
        if self.state_q_head is None or self.state_q_target is None:
            return
        for p, pt in zip(self.state_q_head.parameters(), self.state_q_target.parameters()):
            pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    def encode_policy(
        self,
        flat_params: torch.Tensor,
        spec: PolicyGraphSpec | None = None,
    ) -> torch.Tensor:
        """Compute the permutation-invariant Graph Transformer readout embedding [B, D_readout].

        When `critic_arch == 'fast_gt'`, accepts ANY `spec` with matching `(obs_dim, action_dim)` —
        supporting arbitrary hidden depths, widths, and residual skip connections with a fixed readout_dim.
        """
        active_spec = self.graph_spec if spec is None else spec
        node_biases, spatial_weight_blocks = active_spec.unpack_to_spatial_graph(flat_params)
        probe_feats = None
        if self.use_node_probes and int(self.probe_obs_valid.item()) > 0:
            probe_feats = compute_node_probe_features(node_biases, spatial_weight_blocks, active_spec, self.probe_obs)
        x = self.node_encoder(node_biases, probe_feats=probe_feats, spec=active_spec)
        batch_size = x.shape[0]

        if self.is_fast_gt:
            cls_token = x[:, :1, :]
            h_layers = [x[:, ls:le, :] for (ls, le) in active_spec.seq_layer_offsets]
            n_lay = active_spec.num_layers
            n_hid = max(0, n_lay - 2)
            tok_parts = [self.in_layer_summary_init]
            if n_hid > 0:
                denom = float(max(n_lay - 1, 1))
                d_feats = torch.tensor(
                    [[float(l_idx) / denom, float(n_lay - 1 - l_idx) / denom] for l_idx in range(1, n_lay - 1)],
                    dtype=x.dtype,
                    device=x.device,
                )  # [n_hid, 2]
                hid_pos = self.hid_depth_proj(d_feats).view(n_hid, self.num_layer_tokens, self.d_model)
                tok_parts.append(self.hid_layer_summary_init.expand(n_hid, -1, -1) + hid_pos)
            tok_parts.append(self.out_layer_summary_init)
            layer_tokens = torch.cat(tok_parts, dim=0).unsqueeze(0).expand(batch_size, -1, -1, -1)

            w_fwd_list, w_bwd_list, w_mag_fwd_list, w_mag_bwd_list = [], [], [], []
            for idx in range(active_spec.num_weight_layers):
                sl = active_spec.param_slices[idx]
                w4 = spatial_weight_blocks[idx]
                w2 = w4.squeeze(-1) if sl.spatial_size == 1 else w4.mean(dim=-1) * math.sqrt(sl.spatial_size)
                w_abs = w2.abs()
                w_fwd_list.append(w2)
                w_bwd_list.append(w2.transpose(-1, -2))
                w_mag_fwd_list.append(w_abs * (1.0 / math.sqrt(max(sl.in_dim, 1))))
                w_mag_bwd_list.append(w_abs.transpose(-1, -2) * (1.0 / math.sqrt(max(sl.out_dim, 1))))
            precomp_w = (w_fwd_list, w_bwd_list, w_mag_fwd_list, w_mag_bwd_list)
            for block in self.blocks:
                h_layers, cls_token, layer_tokens = block(
                    h_layers,
                    cls_token,
                    layer_tokens,
                    spatial_weight_blocks,
                    active_spec,
                    precomp_weights=precomp_w,
                )
            cls_repr = cls_token[:, 0, :]
            in_tok_repr = layer_tokens[:, 0].reshape(batch_size, -1)
            out_tok_repr = layer_tokens[:, -1].reshape(batch_size, -1)
            if n_hid > 0:
                hid_toks = layer_tokens[:, 1:-1]  # [B, n_hid, K, d]
                hid_tok_mean = hid_toks.mean(dim=1).reshape(batch_size, -1)
                hid_tok_max = hid_toks.max(dim=1).values.reshape(batch_size, -1)
                h_hid_cat = torch.cat(h_layers[1:-1], dim=1)
                hid_node_mean = h_hid_cat.mean(dim=1)
                hid_node_rms = torch.sqrt(h_hid_cat.pow(2).mean(dim=1) + 1e-6)
            else:
                hid_tok_mean = x.new_zeros(batch_size, self.num_layer_tokens * self.d_model)
                hid_tok_max = x.new_zeros(batch_size, self.num_layer_tokens * self.d_model)
                hid_node_mean = x.new_zeros(batch_size, self.d_model)
                hid_node_rms = x.new_zeros(batch_size, self.d_model)
            in_repr = self._encode_input_readout(h_layers[0])
            out_repr = self.output_readout_proj(h_layers[-1]).reshape(batch_size, -1)
            return torch.cat(
                [cls_repr, in_tok_repr, out_tok_repr, hid_tok_mean, hid_tok_max, hid_node_mean, hid_node_rms, in_repr, out_repr],
                dim=-1,
            )

        if self.is_hierarchical:
            fwd_edges, bwd_edges = (
                self.edge_encoder(spatial_weight_blocks) if self.edge_encoder is not None else (None, None)
            )
            cls_token = x[:, :1, :]
            h_layers = [x[:, ls:le, :] for (ls, le) in active_spec.seq_layer_offsets]
            layer_tokens = [
                self.layer_summary_init[l_idx].unsqueeze(0).expand(batch_size, -1, -1)
                for l_idx in range(active_spec.num_layers)
            ]
            precomp_w = None
            if all(sl.spatial_size == 1 for sl in active_spec.param_slices):
                w_fwd_list, w_bwd_list, w_mag_fwd_list, w_mag_bwd_list = [], [], [], []
                for idx in range(active_spec.num_weight_layers):
                    sl = active_spec.param_slices[idx]
                    w2 = spatial_weight_blocks[idx].squeeze(-1)
                    w_abs = w2.abs()
                    w_fwd_list.append(w2)
                    w_bwd_list.append(w2.transpose(-1, -2))
                    w_mag_fwd_list.append(w_abs * (1.0 / math.sqrt(max(sl.in_dim, 1))))
                    w_mag_bwd_list.append(w_abs.transpose(-1, -2) * (1.0 / math.sqrt(max(sl.out_dim, 1))))
                precomp_w = (w_fwd_list, w_bwd_list, w_mag_fwd_list, w_mag_bwd_list)
            for block in self.blocks:
                h_layers, cls_token, layer_tokens = block(
                    h_layers,
                    cls_token,
                    layer_tokens,
                    spatial_weight_blocks,
                    fwd_edges=fwd_edges,
                    bwd_edges=bwd_edges,
                    precomp_weights=precomp_w,
                )
            cls_repr = cls_token[:, 0, :]
            layer_tok_repr = torch.cat(layer_tokens, dim=1).reshape(batch_size, -1)
            in_repr = self._encode_input_readout(h_layers[0])
            out_repr = self.output_readout_proj(h_layers[-1]).reshape(batch_size, -1)
            pool_parts = [cls_repr, layer_tok_repr, in_repr, out_repr]
            for layer_idx in range(1, active_spec.num_layers - 1):
                h_layer = h_layers[layer_idx]
                pool_parts.append(h_layer.mean(dim=1))
                pool_parts.append(torch.sqrt(h_layer.pow(2).mean(dim=1) + 1e-6))
            return torch.cat(pool_parts, dim=-1)

        fwd_edges, bwd_edges = self.edge_encoder(spatial_weight_blocks)
        for block in self.blocks:
            x, fwd_edges, bwd_edges = block(x, fwd_edges, bwd_edges, spatial_weight_blocks)

        cls_repr = x[:, 0, :]
        in_s, in_e = active_spec.seq_layer_offsets[0]
        out_s, out_e = active_spec.seq_layer_offsets[-1]
        in_repr = self._encode_input_readout(x[:, in_s:in_e, :])
        out_repr = self.output_readout_proj(x[:, out_s:out_e, :]).reshape(batch_size, -1)

        pool_parts = [cls_repr, in_repr, out_repr]
        for layer_idx in range(1, active_spec.num_layers - 1):
            hs, he = active_spec.seq_layer_offsets[layer_idx]
            h_layer = x[:, hs:he, :]
            pool_parts.append(h_layer.mean(dim=1))
            pool_parts.append(torch.sqrt(h_layer.pow(2).mean(dim=1) + 1e-6))

        return torch.cat(pool_parts, dim=-1)

    def _encode_input_readout(self, h_in: torch.Tensor) -> torch.Tensor:
        """Readout input layer tokens: per-index for state dims, symmetric mean+RMS pool for noise dims."""
        batch_size = h_in.shape[0]
        if self.noise_input_dim <= 0:
            return self.input_readout_proj(h_in).reshape(batch_size, -1)
        h_state = h_in[:, : self.state_in_dim, :]
        h_noise = h_in[:, self.state_in_dim :, :]
        state_repr = self.input_readout_proj(h_state).reshape(batch_size, -1)
        noise_mean = h_noise.mean(dim=1)
        noise_rms = torch.sqrt(h_noise.pow(2).mean(dim=1) + 1e-6)
        return torch.cat([state_repr, noise_mean, noise_rms], dim=-1)

    def encode_policy_hetero(
        self,
        specs: Sequence[PolicyGraphSpec],
        flat_params_list: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Encode a heterogeneous batch of (spec_i, flat_params_i) policies via topology bucket-batching -> [B, D_readout].

        Preserves exact differentiability w.r.t. every tensor in `flat_params_list`.
        """
        n = len(flat_params_list)
        if n == 0:
            dev = next(self.parameters()).device
            return torch.zeros((0, self.readout_dim), dtype=torch.float32, device=dev)
        if not self.is_fast_gt:
            # Homogeneous fallback
            return self.encode_policy(torch.stack([p.reshape(-1) for p in flat_params_list], dim=0), spec=specs[0])

        buckets: dict[tuple, tuple[PolicyGraphSpec, list[int], list[torch.Tensor]]] = {}
        for i, (sp, fp) in enumerate(zip(specs, flat_params_list)):
            key = sp.arch_key
            if key not in buckets:
                buckets[key] = (sp, [], [])
            buckets[key][1].append(i)
            buckets[key][2].append(fp.reshape(-1))

        if len(buckets) == 1:
            sp, _, plist = next(iter(buckets.values()))
            return self.encode_policy(torch.stack(plist, dim=0), spec=sp)

        out_slots: list[torch.Tensor | None] = [None] * n
        for sp, idxs, plist in buckets.values():
            ro_b = self.encode_policy(torch.stack(plist, dim=0), spec=sp)
            for j, orig_i in enumerate(idxs):
                out_slots[orig_i] = ro_b[j]
        return torch.stack(out_slots, dim=0)  # type: ignore[arg-type]

    def forward_heads_from_readout(self, readout: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute legacy non-state-conditioned episode heads [B, K] and unit embedding [B, D]."""
        z_hat = F.normalize(readout, p=2, dim=-1, eps=1e-6)
        assert self.readout_heads is not None, "Non-state-conditioned readout_heads disabled when state_q_head is active."
        head_outs = []
        for idx, head in enumerate(self.readout_heads):
            raw_k = head(readout).squeeze(-1)
            if self.prior_heads is not None:
                raw_k = raw_k + self.prior_scale * self.prior_heads[idx](readout).squeeze(-1)
            head_outs.append(12.0 * torch.tanh(raw_k / 12.0))
        preds = torch.stack(head_outs, dim=-1)  # [B, K]
        return preds, z_hat

    def forward_heads(
        self,
        flat_params: torch.Tensor,
        spec: PolicyGraphSpec | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (all value head predictions [B, K], unit-hypersphere embedding [B, D]).

        When state-conditioned critic is enabled (the unified single-head design), evaluates
        E_{s0 in anchor_init_obs}[Q_psi(s0, pi_theta(s0), theta)] directly through StateActionQHead
        with exact 2-term gradients w.r.t. flat_params!
        """
        active_spec = self.graph_spec if spec is None else spec
        readout = self.encode_policy(flat_params, spec=active_spec)
        if self.state_q_head is not None:
            z_hat = F.normalize(readout, p=2, dim=-1, eps=1e-6)
            obs_3d = self.anchor_init_obs.unsqueeze(0).expand(flat_params.shape[0], -1, -1)
            act_dist = batched_policy_action_dist(flat_params, active_spec, obs_3d, self.state_action_type)
            q_k = self.forward_state_v_heads_from_readout(readout, obs_3d, act_dist, target=False)  # [B, M0, K]
            return q_k.mean(dim=1), z_hat
        return self.forward_heads_from_readout(readout)

    def forward_state_q_from_readout(
        self,
        readout: torch.Tensor,
        norm_obs: torch.Tensor,
        act_dist: torch.Tensor,
        target: bool = False,
    ) -> torch.Tensor:
        """Compute unified K-head state-action values Q_psi(s, a, theta) [B, M, K] from policy readout."""
        head = self.state_q_target if target else self.state_q_head
        if head is None:
            raise RuntimeError("State-conditioned critic head is not enabled on this StrategyCriticModel.")
        return head(readout, norm_obs, act_dist)

    def forward_state_v_only_from_readout(
        self,
        readout: torch.Tensor,
        norm_obs: torch.Tensor,
        target: bool = False,
    ) -> torch.Tensor:
        """Compute pure Dueling state-policy value stream V_psi(s, theta) [B, M, K] (action-independent)."""
        head = self.state_q_target if target else self.state_q_head
        if head is None:
            raise RuntimeError("State-conditioned critic head is not enabled on this StrategyCriticModel.")
        return head.forward_v_only(readout, norm_obs)

    def forward_discrete_all_q_from_readout(
        self,
        readout: torch.Tensor,
        norm_obs: torch.Tensor,
        target: bool = False,
    ) -> torch.Tensor:
        """Compute exact Dueling Q_psi(s, e_a, theta) for all A discrete actions in one pass -> [B, M, A, K]."""
        head = self.state_q_target if target else self.state_q_head
        if head is None:
            raise RuntimeError("State-conditioned critic head is not enabled on this StrategyCriticModel.")
        return head.forward_discrete_all_q(readout, norm_obs)

    def forward_state_v_heads_from_readout(
        self,
        readout: torch.Tensor,
        norm_obs: torch.Tensor,
        act_dist: torch.Tensor,
        target: bool = False,
    ) -> torch.Tensor:
        """Compute K-head state value V_psi(s, theta) [B, M, K] from policy readout and action/prob distribution.

        - Continuous: evaluates Dueling Q_psi(s, a, theta) directly at continuous action a in [-1, 1]^A.
        - Discrete:   evaluates exact expected Q over all A one-hot action vertices in a single Dueling pass:
                      sum_{a=0}^{A-1} pi(a | s) * Q_psi(s, e_a, theta).
        """
        return self.forward_state_q_from_readout(readout, norm_obs, act_dist, target=target)

    def forward_state_q(
        self,
        flat_params: torch.Tensor,
        norm_obs: torch.Tensor,
        act_dist: torch.Tensor,
        target: bool = False,
    ) -> torch.Tensor:
        readout = self.encode_policy(flat_params)
        return self.forward_state_q_from_readout(readout, norm_obs, act_dist, target=target)

    def forward_state_v_lcb(
        self,
        flat_params: torch.Tensor,
        norm_obs: torch.Tensor,
        lcb_beta: float = 0.5,
        target: bool = False,
        readout: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute live V_psi(s, theta) = E_{a~pi_theta}[Q_psi(s, a, theta)] -> (mean [B, M], std [B, M], lcb [B, M]).

        Fully differentiable w.r.t. BOTH flat_params (unified 2-term gradient: local action credit + global GT foresight)
        AND norm_obs (for Dreamer RSSM backpropagation through imagined terminal states).
        """
        if readout is None:
            readout = self.encode_policy(flat_params)
        obs_3d = norm_obs.unsqueeze(0).expand(flat_params.shape[0], -1, -1) if norm_obs.ndim == 2 else norm_obs
        act_dist = batched_policy_action_dist(flat_params, self.graph_spec, obs_3d, self.state_action_type)
        q_k = self.forward_state_v_heads_from_readout(readout, obs_3d, act_dist, target=target)  # [B, M, K]
        q_mean = q_k.mean(dim=-1)
        q_std = torch.zeros_like(q_mean) if q_k.shape[-1] <= 1 else torch.sqrt(q_k.var(dim=-1, unbiased=False) + 1e-6)
        q_lcb = q_mean - lcb_beta * q_std if (lcb_beta > 0.0 and q_k.shape[-1] > 1) else q_mean
        return q_mean, q_std, q_lcb

    def compute_state_q_loss_from_readout(
        self,
        readout: torch.Tensor,
        flat_params: torch.Tensor | None,
        norm_obs: torch.Tensor,
        act_norm: torch.Tensor,
        raw_rtg: torch.Tensor | None = None,
        td_norm_obs: torch.Tensor | None = None,
        td_act_norm: torch.Tensor | None = None,
        td_raw_rew: torch.Tensor | None = None,
        td_next_norm_obs: torch.Tensor | None = None,
        td_terminated: torch.Tensor | None = None,
        gamma: float = 0.99,
        mc_weight: float = 0.5,
        td_weight: float = 0.5,
        td_lcb_beta: float = 0.5,
        mc_mask: torch.Tensor | None = None,
        init_norm_obs: torch.Tensor | None = None,
        init_act_norm: torch.Tensor | None = None,
        init_raw_rtg: torch.Tensor | None = None,
        init_weight: float = 0.5,
        rank_loss_weight: float = 0.5,
        rank_margin_eps: float = 0.05,
        v_anchor_weight: float = 0.25,
        seed_groups: torch.Tensor | None = None,
        spec: PolicyGraphSpec | None = None,
        td_next_act_dist: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Unified loss: Initial-state RankNet+Huber (with same-seed counterfactual weighting) + MC RTG + Off-Policy Bellman TD."""
        device = readout.device
        mc_loss = torch.tensor(0.0, device=device)
        v_loss = torch.tensor(0.0, device=device)
        td_loss = torch.tensor(0.0, device=device)
        init_loss = torch.tensor(0.0, device=device)

        # 1. Exact unbiased MC return-to-go supervision on generating policy's own transitions
        #    (Plus optional Dueling V_psi(s, theta) identifiability anchor when --dueling-state-head is active.)
        if mc_weight > 0.0 and raw_rtg is not None and norm_obs.numel() > 0:
            q_mc = self.forward_state_q_from_readout(readout, norm_obs, act_norm, target=False)  # [B, M, K]
            t_mc = self.normalize_return(raw_rtg).unsqueeze(-1).expand_as(q_mc)
            if mc_mask is not None:
                m_w = mc_mask.to(device=device, dtype=q_mc.dtype).unsqueeze(-1).expand_as(q_mc)
                denom = m_w.sum().clamp(min=1.0)
                mc_loss = (F.huber_loss(q_mc, t_mc, delta=2.0, reduction="none") * m_w).sum() / denom
            else:
                mc_loss = F.huber_loss(q_mc, t_mc, delta=2.0)
            if self.dueling_state_head and v_anchor_weight > 0.0:
                v_mc = self.forward_state_v_only_from_readout(readout, norm_obs, target=False)  # [B, M, K]
                if mc_mask is not None:
                    v_loss = (F.huber_loss(v_mc, t_mc, delta=2.0, reduction="none") * m_w).sum() / denom
                else:
                    v_loss = F.huber_loss(v_mc, t_mc, delta=2.0)

        # 2. Initial-state Huber + RankNet pairwise policy ranking directly on Q_psi(s_0, a_0, theta) -> G_0!
        #    Pairs evaluated on the exact same CRN seed_group get 3x ranking weight (cancels env seed noise).
        if (
            init_weight > 0.0
            and init_norm_obs is not None
            and init_act_norm is not None
            and init_raw_rtg is not None
            and init_raw_rtg.numel() >= 2
        ):
            q_init_k = self.forward_state_q_from_readout(
                readout, init_norm_obs.unsqueeze(1), init_act_norm.unsqueeze(1), target=False
            )[:, 0, :]  # [B, K]
            t_init = self.normalize_return(init_raw_rtg)  # [B]
            b_size, k_heads = q_init_k.shape
            sg_dev = None if seed_groups is None else seed_groups.to(device=device, dtype=torch.long)
            use_boot = (self.bootstrap_prob < 1.0) and (b_size >= 6) and (k_heads > 1)
            p_losses, r_losses = [], []
            for k in range(k_heads):
                pk = q_init_k[:, k]
                if use_boot:
                    bmask = torch.rand(b_size, device=device) < self.bootstrap_prob
                    if int(bmask.sum().item()) < 4:
                        bmask = torch.ones(b_size, dtype=torch.bool, device=device)
                    pk_m, tg_m = pk[bmask], t_init[bmask]
                    sg_m = sg_dev[bmask] if sg_dev is not None else None
                else:
                    pk_m, tg_m = pk, t_init
                    sg_m = sg_dev
                p_losses.append(F.huber_loss(pk_m, tg_m, delta=2.0))
                if rank_loss_weight > 0.0:
                    pw_mat = None
                    if sg_m is not None and sg_m.numel() >= 2:
                        valid_sg = (sg_m >= 0).unsqueeze(1) & (sg_m >= 0).unsqueeze(0)
                        same_sg = valid_sg & (sg_m.unsqueeze(1) == sg_m.unsqueeze(0))
                        pw_mat = 1.0 + 2.0 * same_sg.to(dtype=pk_m.dtype)
                    r_losses.append(
                        pairwise_ranking_loss(pk_m, tg_m, margin_eps=rank_margin_eps, pair_weight_mat=pw_mat)
                    )
            init_huber = torch.stack(p_losses).mean()
            init_rank = torch.stack(r_losses).mean() if r_losses else torch.tensor(0.0, device=device)
            init_loss = init_huber + rank_loss_weight * init_rank

        # 3. Cross-policy off-policy Bellman stitching: Q(s, a, theta) <- r + gamma*(1-d)*V_targ_LCB(s', theta)
        if td_weight > 0.0 and td_norm_obs is not None and td_next_norm_obs is not None and td_norm_obs.numel() > 0:
            q_td = self.forward_state_q_from_readout(readout, td_norm_obs, td_act_norm, target=False)  # [B, M_td, K]
            with torch.no_grad():
                if td_next_act_dist is not None:
                    next_a = td_next_act_dist
                else:
                    assert flat_params is not None
                    active_spec = self.graph_spec if spec is None else spec
                    next_a = batched_policy_action_dist(flat_params, active_spec, td_next_norm_obs, self.state_action_type)
                if self.state_action_type == "continuous":
                    noise = (0.10 * torch.randn_like(next_a)).clamp(-0.25, 0.25)
                    next_a = (next_a + noise).clamp(-1.0, 1.0)
                q_next_k = self.forward_state_v_heads_from_readout(readout.detach(), td_next_norm_obs, next_a, target=True)
                qn_mean = q_next_k.mean(dim=-1)
                qn_std = (
                    torch.zeros_like(qn_mean)
                    if q_next_k.shape[-1] <= 1
                    else torch.sqrt(q_next_k.var(dim=-1, unbiased=False) + 1e-6)
                )
                qn_lcb_norm = qn_mean - td_lcb_beta * qn_std if (td_lcb_beta > 0.0 and q_next_k.shape[-1] > 1) else qn_mean
                qn_raw = self.denormalize_return(qn_lcb_norm)
                y_raw = td_raw_rew + gamma * (1.0 - td_terminated) * qn_raw
                t_td = self.normalize_return(y_raw).unsqueeze(-1).expand_as(q_td)
            td_loss = F.huber_loss(q_td, t_td, delta=2.0)

        total = mc_weight * (mc_loss + v_anchor_weight * v_loss) + td_weight * td_loss + init_weight * init_loss
        return total, {
            "mc_loss": float(mc_loss.detach().item()),
            "v_loss": float(v_loss.detach().item()),
            "td_loss": float(td_loss.detach().item()),
            "init_loss": float(init_loss.detach().item()),
            "state_q_loss": float(total.detach().item()),
        }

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
    """Ensemble of Graph Transformer critics with multi-head epistemic disagreement (LCB/UCB), node probes, and unified state-Q readout."""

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
    def has_state_critic(self) -> bool:
        return self.critics[0].state_q_head is not None

    @property
    def return_transform(self) -> str:
        return self.critics[0].return_transform

    def transform_return(self, returns: torch.Tensor) -> torch.Tensor:
        return self.critics[0].transform_return(returns)

    def normalize_return(self, raw_returns: torch.Tensor) -> torch.Tensor:
        return self.critics[0].normalize_return(raw_returns)

    def denormalize_return(self, values: torch.Tensor) -> torch.Tensor:
        return self.critics[0].denormalize_return(values)

    def set_return_stats_from_raw(self, raw_returns: torch.Tensor) -> None:
        for c in self.critics:
            c.set_return_stats_from_raw(raw_returns)

    def set_probe_obs(self, norm_obs: torch.Tensor) -> None:
        for c in self.critics:
            c.set_probe_obs(norm_obs)

    def set_init_obs(self, norm_init_obs: torch.Tensor) -> None:
        for c in self.critics:
            c.set_init_obs(norm_init_obs)

    def soft_update_state_target(self, tau: float = 0.01) -> None:
        for c in self.critics:
            c.soft_update_state_target(tau=tau)

    def forward_all(
        self,
        flat_params: torch.Tensor,
        spec: PolicyGraphSpec | None = None,
    ) -> torch.Tensor:
        """Return predictions across all ensemble members and value heads [M * K, B]."""
        blocks = [c.forward_heads(flat_params, spec=spec)[0].transpose(0, 1) for c in self.critics]
        return torch.cat(blocks, dim=0)

    def forward_mean_std(
        self,
        flat_params: torch.Tensor,
        spec: PolicyGraphSpec | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        preds = self.forward_all(flat_params, spec=spec)  # [M * K, B]
        mean = preds.mean(dim=0)
        if preds.shape[0] <= 1:
            std = torch.zeros_like(mean)
        else:
            std = torch.sqrt(preds.var(dim=0, unbiased=False) + 1e-6)
        return mean, std

    def forward_all_and_embed(
        self,
        flat_params: torch.Tensor,
        spec: PolicyGraphSpec | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (all head predictions [M * K, B], concatenated unit-hypersphere embedding [B, D])."""
        preds_list = []
        embeds_list = []
        for c in self.critics:
            pk, z = c.forward_heads(flat_params, spec=spec)  # [B, K], [B, D]
            preds_list.append(pk.transpose(0, 1))
            embeds_list.append(z)
        preds = torch.cat(preds_list, dim=0)  # [M * K, B]
        z_cat = F.normalize(torch.cat(embeds_list, dim=-1), p=2, dim=-1, eps=1e-6)
        return preds, z_cat

    def forward_mean_std_embed(
        self,
        flat_params: torch.Tensor,
        spec: PolicyGraphSpec | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mean_pred [B], epistemic_std [B], concatenated unit-hypersphere embedding [B, D])."""
        preds, z_cat = self.forward_all_and_embed(flat_params, spec=spec)
        mean = preds.mean(dim=0)
        std = torch.zeros_like(mean) if preds.shape[0] <= 1 else torch.sqrt(preds.var(dim=0, unbiased=False) + 1e-6)
        return mean, std, z_cat

    def encode_policy_readouts(
        self,
        flat_params: torch.Tensor,
        spec: PolicyGraphSpec | None = None,
    ) -> list[torch.Tensor]:
        """Precompute Graph Transformer policy readouts [B, D_ro] once per ensemble member for fast repeated state queries."""
        return [c.encode_policy(flat_params, spec=spec) for c in self.critics]

    def encode_policy_readouts_hetero(
        self,
        specs: Sequence[PolicyGraphSpec],
        flat_params_list: Sequence[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Precompute Graph Transformer readouts [B, D_ro] across a mixed-architecture batch via bucket-batching."""
        return [c.encode_policy_hetero(specs, flat_params_list) for c in self.critics]

    def _reduce_state_q_blocks(
        self,
        q_blocks: list[torch.Tensor],
        lcb_beta: float = 0.5,
        per_policy_betas: torch.Tensor | None = None,
        thompson_head_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_all = torch.cat(q_blocks, dim=-1)  # [B, M, M_ens * K]
        q_mean = q_all.mean(dim=-1)
        q_std = torch.zeros_like(q_mean) if q_all.shape[-1] <= 1 else torch.sqrt(q_all.var(dim=-1, unbiased=False) + 1e-6)
        if q_all.shape[-1] <= 1:
            q_obj = q_mean
        else:
            if per_policy_betas is not None:
                betas = per_policy_betas.to(device=q_mean.device, dtype=q_mean.dtype).view(-1, 1)
                q_obj = q_mean - betas * q_std
            else:
                q_obj = q_mean - lcb_beta * q_std if lcb_beta > 0.0 else q_mean
            if thompson_head_ids is not None:
                ts_ids = thompson_head_ids.to(device=q_all.device, dtype=torch.long)
                ts_mask = ts_ids >= 0
                if bool(ts_mask.any().item()):
                    b_idx = torch.arange(q_all.shape[0], device=q_all.device)[ts_mask]
                    h_idx = ts_ids[ts_mask].clamp(0, q_all.shape[-1] - 1)
                    q_obj = q_obj.clone()
                    q_obj[ts_mask] = q_all[b_idx, :, h_idx]
        return q_mean, q_std, q_obj

    def forward_state_v_lcb_from_readout(
        self,
        readouts: list[torch.Tensor],
        flat_params: torch.Tensor | None,
        norm_obs: torch.Tensor,
        lcb_beta: float = 0.5,
        target: bool = False,
        per_policy_betas: torch.Tensor | None = None,
        thompson_head_ids: torch.Tensor | None = None,
        spec: PolicyGraphSpec | None = None,
        act_dist: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast V_psi(s, theta) = Q_psi(s, pi_theta(s), theta) reusing precomputed GT readouts (skips GNN pass!)."""
        b_size = readouts[0].shape[0]
        obs_3d = norm_obs.unsqueeze(0).expand(b_size, -1, -1) if norm_obs.ndim == 2 else norm_obs
        if act_dist is None:
            assert flat_params is not None
            active_spec = self.graph_spec if spec is None else spec
            act_dist = batched_policy_action_dist(flat_params, active_spec, obs_3d, self.critics[0].state_action_type)
        q_blocks = [
            c.forward_state_v_heads_from_readout(ro, obs_3d, act_dist, target=target)
            for c, ro in zip(self.critics, readouts)
        ]
        return self._reduce_state_q_blocks(
            q_blocks,
            lcb_beta=lcb_beta,
            per_policy_betas=per_policy_betas,
            thompson_head_ids=thompson_head_ids,
        )

    def forward_state_v_lcb(
        self,
        flat_params: torch.Tensor,
        norm_obs: torch.Tensor,
        lcb_beta: float = 0.5,
        target: bool = False,
        per_policy_betas: torch.Tensor | None = None,
        thompson_head_ids: torch.Tensor | None = None,
        spec: PolicyGraphSpec | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unified live V_psi(s, theta) = Q_psi(s, pi_theta(s), theta) across all ensemble members & heads."""
        readouts = self.encode_policy_readouts(flat_params, spec=spec)
        return self.forward_state_v_lcb_from_readout(
            readouts=readouts,
            flat_params=flat_params,
            norm_obs=norm_obs,
            lcb_beta=lcb_beta,
            target=target,
            per_policy_betas=per_policy_betas,
            thompson_head_ids=thompson_head_ids,
            spec=spec,
        )

    def forward_state_v_lcb_from_readout_hetero(
        self,
        readouts: list[torch.Tensor],
        specs: Sequence[PolicyGraphSpec],
        flat_params_list: Sequence[torch.Tensor],
        norm_obs: torch.Tensor,
        lcb_beta: float = 0.5,
        target: bool = False,
        per_policy_betas: torch.Tensor | None = None,
        thompson_head_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Heterogeneous V_psi(s, theta) reusing precomputed GT readouts in a single batched StateActionQHead call."""
        b_size = len(flat_params_list)
        obs_3d = norm_obs.unsqueeze(0).expand(b_size, -1, -1) if norm_obs.ndim == 2 else norm_obs
        act_dist = batched_policy_action_dist_hetero(
            specs, flat_params_list, obs_3d, self.critics[0].state_action_type
        )
        return self.forward_state_v_lcb_from_readout(
            readouts=readouts,
            flat_params=None,
            norm_obs=obs_3d,
            lcb_beta=lcb_beta,
            target=target,
            per_policy_betas=per_policy_betas,
            thompson_head_ids=thompson_head_ids,
            act_dist=act_dist,
        )

    def forward_state_v_lcb_hetero(
        self,
        specs: Sequence[PolicyGraphSpec],
        flat_params_list: Sequence[torch.Tensor],
        norm_obs: torch.Tensor,
        lcb_beta: float = 0.5,
        target: bool = False,
        per_policy_betas: torch.Tensor | None = None,
        thompson_head_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unified live heterogeneous V_psi(s, theta) across mixed NAS architectures (single batched Q-head)."""
        readouts = self.encode_policy_readouts_hetero(specs, flat_params_list)
        return self.forward_state_v_lcb_from_readout_hetero(
            readouts=readouts,
            specs=specs,
            flat_params_list=flat_params_list,
            norm_obs=norm_obs,
            lcb_beta=lcb_beta,
            target=target,
            per_policy_betas=per_policy_betas,
            thompson_head_ids=thompson_head_ids,
        )

    def forward_mean_std_hetero(
        self,
        specs: Sequence[PolicyGraphSpec],
        flat_params_list: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate anchor initial-state value mean and epistemic std across mixed architectures."""
        if not flat_params_list:
            dev = next(self.parameters()).device
            z = torch.zeros((0,), dtype=torch.float32, device=dev)
            return z, z
        readouts = self.encode_policy_readouts_hetero(specs, flat_params_list)
        if self.critics[0].state_q_head is not None:
            obs_2d = self.critics[0].anchor_init_obs
            n = len(flat_params_list)
            obs_3d = obs_2d.unsqueeze(0).expand(n, -1, -1)
            act_all = batched_policy_action_dist_hetero(
                specs, flat_params_list, obs_3d, self.critics[0].state_action_type
            )
            q_blocks = [
                c.forward_state_v_heads_from_readout(ro, obs_3d, act_all, target=False).mean(dim=1)
                for c, ro in zip(self.critics, readouts)
            ]
            preds = torch.cat(q_blocks, dim=-1).transpose(0, 1)  # [M * K, B]
        else:
            blocks = [c.forward_heads_from_readout(ro)[0].transpose(0, 1) for c, ro in zip(self.critics, readouts)]
            preds = torch.cat(blocks, dim=0)
        mean = preds.mean(dim=0)
        std = torch.zeros_like(mean) if preds.shape[0] <= 1 else torch.sqrt(preds.var(dim=0, unbiased=False) + 1e-6)
        return mean, std

    def forward(self, flat_params: torch.Tensor, lcb_beta: float = 0.0) -> torch.Tensor:
        mean, std = self.forward_mean_std(flat_params)
        if lcb_beta > 0.0 and self.total_heads > 1:
            return mean - lcb_beta * std
        return mean

    def predict_return(self, flat_params: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward_mean_std(flat_params)
        return self.denormalize_return(mean)
