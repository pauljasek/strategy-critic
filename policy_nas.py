"""Constrained Function-Preserving Neural Architecture Search (NAS) for Strategy Critic.

Provides a compact, topology-aware Residual-MLP search space and exact/near-exact
function-preserving structural mutations (Net2WiderNet widening, zero-init Residual
deepening, skip toggling, and importance-based narrowing) plus spec caching and
architecture-bucketing helpers for heterogeneous `fast_gt` batches.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from policy_graph import PolicyGraphSpec
from policy_model import PolicyModel, compute_layerwise_param_scales


@dataclass(frozen=True)
class NASConfig:
    """Bounds for the constrained Residual-MLP NAS space."""

    input_dim: int
    action_dim: int
    activation: str = "tanh"
    min_width: int = 32
    max_width: int = 128
    width_step: int = 16
    min_depth: int = 1
    max_depth: int = 4
    allow_skips: bool = True
    mut_noise_std: float = 1e-3


# Process-local cache of PolicyGraphSpec keyed by canonical (layer_dims, activation, skip_connections)
_SPEC_CACHE: dict[tuple[tuple[int, ...], str, tuple[tuple[int, int], ...]], PolicyGraphSpec] = {}
_SCALE_CACHE: dict[tuple[tuple[int, ...], str, tuple[tuple[int, int], ...]], torch.Tensor] = {}


def make_policy_graph_spec(
    layer_dims: Sequence[int],
    activation: str = "tanh",
    skip_connections: Sequence[tuple[int, int]] = (),
) -> PolicyGraphSpec:
    """Create or fetch a cached PolicyGraphSpec for an MLP / Residual-MLP architecture."""
    ld = tuple(int(d) for d in layer_dims)
    if len(ld) < 3:
        raise ValueError(f"Expected at least 3 layer_dims (in, hidden..., out), got {ld}.")
    act = str(activation)
    skips = tuple(sorted({(int(s), int(d)) for s, d in skip_connections}))
    key = (ld, act, skips)
    spec = _SPEC_CACHE.get(key)
    if spec is None:
        with torch.random.fork_rng():
            model = PolicyModel(
                input_dim=ld[0],
                hidden_dims=ld[1:-1],
                action_dim=ld[-1],
                activation=act,
                skip_connections=skips,
            )
            spec = PolicyGraphSpec.from_policy_model(model)
        _SPEC_CACHE[key] = spec
    return spec


def get_cached_param_scales(spec: PolicyGraphSpec) -> torch.Tensor:
    """Return cached fan-in layerwise parameter scales [P] for any MLP/ResNet PolicyGraphSpec."""
    key = (spec.layer_dims, spec.activation, spec.skip_connections)
    scales = _SCALE_CACHE.get(key)
    if scales is None:
        with torch.random.fork_rng():
            model = PolicyModel(
                input_dim=spec.layer_dims[0],
                hidden_dims=spec.layer_dims[1:-1],
                action_dim=spec.layer_dims[-1],
                activation=spec.activation,
                skip_connections=spec.skip_connections,
            )
            scales = compute_layerwise_param_scales(model)
        _SCALE_CACHE[key] = scales
    return scales


def arch_dict_from_spec(spec: PolicyGraphSpec) -> dict[str, Any]:
    """Serialize a PolicyGraphSpec's architecture to a plain Python dict (checkpoint-safe)."""
    return {
        "layer_dims": [int(d) for d in spec.layer_dims],
        "activation": str(spec.activation),
        "skip_connections": [[int(s), int(d)] for s, d in spec.skip_connections],
    }


def spec_from_arch_dict(arch_dict: dict[str, Any]) -> PolicyGraphSpec:
    """Reconstruct (from cache) a PolicyGraphSpec from an arch_dict."""
    skips = tuple((int(pair[0]), int(pair[1])) for pair in arch_dict.get("skip_connections", ()))
    return make_policy_graph_spec(
        layer_dims=arch_dict["layer_dims"],
        activation=arch_dict.get("activation", "tanh"),
        skip_connections=skips,
    )


def policy_kwargs_from_spec(spec: PolicyGraphSpec) -> dict[str, Any]:
    """Convert a PolicyGraphSpec to PolicyModel constructor kwargs."""
    return {
        "input_dim": int(spec.layer_dims[0]),
        "hidden_dims": tuple(int(d) for d in spec.layer_dims[1:-1]),
        "action_dim": int(spec.layer_dims[-1]),
        "activation": str(spec.activation),
        "skip_connections": tuple(spec.skip_connections),
    }


def group_by_arch(
    specs: Sequence[PolicyGraphSpec],
) -> list[tuple[PolicyGraphSpec, list[int]]]:
    """Group item indices by canonical architecture key, preserving deterministic first-seen order."""
    buckets: dict[tuple, list[int]] = {}
    key_to_spec: dict[tuple, PolicyGraphSpec] = {}
    for idx, sp in enumerate(specs):
        k = sp.arch_key
        if k not in buckets:
            buckets[k] = []
            key_to_spec[k] = sp
        buckets[k].append(idx)
    return [(key_to_spec[k], idxs) for k, idxs in buckets.items()]


def _unpack_mlp_weights(
    spec: PolicyGraphSpec, flat_params: torch.Tensor
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Unpack flat 1D params into lists of (W_l [out, in], b_l [out]) tensors."""
    flat = flat_params.detach().cpu().to(dtype=torch.float32)
    weights: list[torch.Tensor] = []
    biases: list[torch.Tensor] = []
    for sl in spec.param_slices:
        w = flat[sl.w_start : sl.w_end].reshape(sl.out_dim, sl.in_dim).clone()
        b = flat[sl.b_start : sl.b_end].reshape(sl.out_dim).clone()
        weights.append(w)
        biases.append(b)
    return weights, biases


def _pack_mlp_weights(weights: Sequence[torch.Tensor], biases: Sequence[torch.Tensor]) -> torch.Tensor:
    """Pack lists of (W_l, b_l) back into a contiguous 1D flat parameter tensor."""
    parts = []
    for w, b in zip(weights, biases):
        parts.append(w.reshape(-1))
        parts.append(b.reshape(-1))
    return torch.cat(parts, dim=0).contiguous()


def _skip_connected_component(num_hidden: int, skip_connections: Sequence[tuple[int, int]], start_layer: int) -> list[int]:
    """Return sorted hidden layer indices (1..num_hidden) connected to `start_layer` via skip edges."""
    adj: dict[int, set[int]] = {i: set() for i in range(1, num_hidden + 1)}
    for s, d in skip_connections:
        if s in adj and d in adj:
            adj[s].add(d)
            adj[d].add(s)
    visited: set[int] = set()
    stack = [int(start_layer)]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for nxt in adj.get(cur, ()):
            if nxt not in visited:
                stack.append(nxt)
    return sorted(visited)


def mutate_deepen_residual(
    spec: PolicyGraphSpec,
    flat_params: torch.Tensor,
    after_hidden_idx: int,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[PolicyGraphSpec, torch.Tensor]:
    """Exact function-preserving residual deepening: insert a zero-init hidden layer with identity skip.

    Inserts a new hidden layer `dst = after_hidden_idx + 1` of equal width to `src = after_hidden_idx`,
    adds identity skip `(src, dst)`, shifts existing skips at layers `>= dst` by +1, and initializes the
    new layer's weights & biases to zero (+ optional tiny `noise_std` to break gradient symmetry).
    Because `act(0) = 0` for tanh/relu/silu/gelu, `h_dst = act(0) + h_src == h_src` identically at `noise_std=0`.
    """
    num_hidden = len(spec.layer_dims) - 2
    src = int(after_hidden_idx)
    if not (1 <= src <= num_hidden):
        raise ValueError(f"after_hidden_idx={src} must be in [1, {num_hidden}].")

    weights, biases = _unpack_mlp_weights(spec, flat_params)
    width = int(spec.layer_dims[src])
    dst = src + 1

    w_new = torch.zeros((width, width), dtype=torch.float32)
    b_new = torch.zeros((width,), dtype=torch.float32)
    if noise_std > 0.0:
        if rng is None:
            w_new.normal_(std=noise_std)
        else:
            w_new.copy_(torch.from_numpy(rng.normal(0.0, noise_std, size=(width, width)).astype(np.float32)))

    # Existing layer `src - 1` produces hidden `src`, layer `src` consumes hidden `src` -> insert new layer at index `src`
    weights.insert(src, w_new)
    biases.insert(src, b_new)

    new_layer_dims = list(spec.layer_dims)
    new_layer_dims.insert(dst, width)

    # Shift skip indices >= dst by +1; note: skips originating at `src` going to `> src` now originate at `dst`
    # OR stay at `src` (since h_dst == h_src identically!). Keeping orig at `src` and shifting target >= dst preserves exactness.
    new_skips: list[tuple[int, int]] = []
    for s, d in spec.skip_connections:
        ns = s + 1 if s >= dst else s
        nd = d + 1 if d >= dst else d
        new_skips.append((ns, nd))
    new_skips.append((src, dst))

    new_spec = make_policy_graph_spec(new_layer_dims, spec.activation, new_skips)
    new_flat = _pack_mlp_weights(weights, biases).to(dtype=flat_params.dtype, device=flat_params.device)
    return new_spec, new_flat


def mutate_widen(
    spec: PolicyGraphSpec,
    flat_params: torch.Tensor,
    hidden_idx: int,
    add_width: int,
    noise_std: float = 1e-3,
    rng: np.random.Generator | None = None,
) -> tuple[PolicyGraphSpec, torch.Tensor]:
    """Net2WiderNet function-preserving widening of a hidden layer (and any skip-coupled layers).

    Splits randomly chosen parent neurons into duplicates and divides their outgoing weights by
    their multiplicity so the network's output function is preserved exactly (up to optional tiny
    symmetry-breaking noise `noise_std`). When `hidden_idx` is connected by residual skip edges,
    all layers in its connected skip component are widened with the SAME neuron split mapping so
    skip dimensions remain matched and `h_dst = act(...) + h_src` stays exact.
    """
    num_hidden = len(spec.layer_dims) - 2
    h_idx = int(hidden_idx)
    if not (1 <= h_idx <= num_hidden):
        raise ValueError(f"hidden_idx={h_idx} must be in [1, {num_hidden}].")
    add_w = int(add_width)
    if add_w <= 0:
        return spec, flat_params.clone()

    comp = _skip_connected_component(num_hidden, spec.skip_connections, h_idx)
    old_w = int(spec.layer_dims[h_idx])
    new_w = old_w + add_w

    # Choose which existing neurons to clone (same mapping across the entire skip component!)
    if rng is None:
        extra_src = np.random.randint(0, old_w, size=add_w)
    else:
        extra_src = rng.integers(0, old_w, size=add_w)
    src_map = np.concatenate([np.arange(old_w, dtype=np.int64), extra_src.astype(np.int64)])
    counts = np.bincount(src_map, minlength=old_w).astype(np.float32)
    inv_mult = torch.from_numpy(1.0 / counts[src_map])  # [new_w]
    src_idx_t = torch.from_numpy(src_map)

    weights, biases = _unpack_mlp_weights(spec, flat_params)
    new_layer_dims = list(spec.layer_dims)
    for l_idx in comp:
        new_layer_dims[l_idx] = new_w
        # Incoming weight matrix is weights[l_idx - 1]: [out=old_w, in] -> [new_w, in]
        w_in = weights[l_idx - 1][src_idx_t, :].clone()
        b_in = biases[l_idx - 1][src_idx_t].clone()
        if noise_std > 0.0:
            # Tiny zero-mean symmetry-breaking noise only on the newly cloned rows
            if rng is None:
                n_w = torch.randn((add_w, w_in.shape[1]), dtype=torch.float32) * noise_std
            else:
                n_w = torch.from_numpy(rng.normal(0.0, noise_std, size=(add_w, w_in.shape[1])).astype(np.float32))
            w_in[old_w:] += n_w
        weights[l_idx - 1] = w_in
        biases[l_idx - 1] = b_in

        # Outgoing weight matrix is weights[l_idx]: [out, in=old_w] -> [out, new_w] scaled by 1/count
        w_out = weights[l_idx][:, src_idx_t].clone() * inv_mult.unsqueeze(0)
        weights[l_idx] = w_out

    new_spec = make_policy_graph_spec(new_layer_dims, spec.activation, spec.skip_connections)
    new_flat = _pack_mlp_weights(weights, biases).to(dtype=flat_params.dtype, device=flat_params.device)
    return new_spec, new_flat


def mutate_narrow(
    spec: PolicyGraphSpec,
    flat_params: torch.Tensor,
    hidden_idx: int,
    drop_width: int,
) -> tuple[PolicyGraphSpec, torch.Tensor]:
    """Importance-guided narrowing: prune the `drop_width` lowest-outgoing-norm neurons in a layer/skip-component."""
    num_hidden = len(spec.layer_dims) - 2
    h_idx = int(hidden_idx)
    if not (1 <= h_idx <= num_hidden):
        raise ValueError(f"hidden_idx={h_idx} must be in [1, {num_hidden}].")
    old_w = int(spec.layer_dims[h_idx])
    drop_w = int(drop_width)
    if drop_w <= 0 or old_w - drop_w < 1:
        return spec, flat_params.clone()

    comp = _skip_connected_component(num_hidden, spec.skip_connections, h_idx)
    weights, biases = _unpack_mlp_weights(spec, flat_params)

    # Aggregate neuron importance across all layers in the skip component by outgoing column L2 norm
    importance = torch.zeros(old_w, dtype=torch.float32)
    for l_idx in comp:
        importance += weights[l_idx].pow(2).sum(dim=0).sqrt()
    keep_w = old_w - drop_w
    keep_idx = torch.topk(importance, k=keep_w, largest=True).indices.sort().values

    new_layer_dims = list(spec.layer_dims)
    for l_idx in comp:
        new_layer_dims[l_idx] = keep_w
        weights[l_idx - 1] = weights[l_idx - 1][keep_idx, :].clone()
        biases[l_idx - 1] = biases[l_idx - 1][keep_idx].clone()
        weights[l_idx] = weights[l_idx][:, keep_idx].clone()

    new_spec = make_policy_graph_spec(new_layer_dims, spec.activation, spec.skip_connections)
    new_flat = _pack_mlp_weights(weights, biases).to(dtype=flat_params.dtype, device=flat_params.device)
    return new_spec, new_flat


def mutate_toggle_skip(
    spec: PolicyGraphSpec,
    flat_params: torch.Tensor,
    rng: np.random.Generator | None = None,
) -> tuple[PolicyGraphSpec, torch.Tensor, bool]:
    """Add a valid equal-width residual skip or remove an existing skip (same parameter vector!)."""
    num_hidden = len(spec.layer_dims) - 2
    existing = set(spec.skip_connections)
    addable: list[tuple[int, int]] = []
    for s in range(1, num_hidden):
        for d in range(s + 1, min(num_hidden, s + 2) + 1):
            if spec.layer_dims[s] == spec.layer_dims[d] and (s, d) not in existing:
                addable.append((s, d))
    removable = list(spec.skip_connections)

    if not addable and not removable:
        return spec, flat_params.clone(), False

    r = float(rng.random()) if rng is not None else float(np.random.random())
    if addable and (not removable or r < 0.65):
        pick = addable[int(rng.integers(0, len(addable)) if rng is not None else np.random.randint(0, len(addable)))]
        new_skips = tuple(sorted(existing | {pick}))
    else:
        pick = removable[int(rng.integers(0, len(removable)) if rng is not None else np.random.randint(0, len(removable)))]
        new_skips = tuple(sorted(existing - {pick}))

    new_spec = make_policy_graph_spec(spec.layer_dims, spec.activation, new_skips)
    return new_spec, flat_params.clone(), True


def mutate_architecture(
    spec: PolicyGraphSpec,
    flat_params: torch.Tensor,
    cfg: NASConfig,
    rng: np.random.Generator | None = None,
) -> tuple[PolicyGraphSpec, torch.Tensor, str]:
    """Apply one valid structural mutation within `NASConfig` bounds.

    Returns `(new_spec, new_flat_params, op_name)`. Falls back to identity if no valid mutation exists.
    """
    num_hidden = len(spec.layer_dims) - 2
    ops: list[tuple[str, float]] = []

    # 1. Deepen via zero-init residual block (requires allow_skips and depth < max_depth)
    if cfg.allow_skips and num_hidden < cfg.max_depth:
        ops.append(("deepen_res", 0.30))

    # 2. Widen a hidden layer (and its skip component) if width + step <= max_width
    widenable = [i for i in range(1, num_hidden + 1) if spec.layer_dims[i] + cfg.width_step <= cfg.max_width]
    if widenable:
        ops.append(("widen", 0.35))

    # 3. Toggle an equal-width skip connection
    if cfg.allow_skips and num_hidden >= 2:
        has_toggle = bool(spec.skip_connections) or any(
            spec.layer_dims[s] == spec.layer_dims[d]
            for s in range(1, num_hidden)
            for d in range(s + 1, min(num_hidden, s + 2) + 1)
        )
        if has_toggle:
            ops.append(("toggle_skip", 0.15))

    # 4. Narrow a hidden layer to prevent parameter bloat
    narrowable = [i for i in range(1, num_hidden + 1) if spec.layer_dims[i] - cfg.width_step >= cfg.min_width]
    if narrowable:
        ops.append(("narrow", 0.20))

    if not ops:
        return spec, flat_params.clone(), "noop"

    names = [o[0] for o in ops]
    probs = np.array([o[1] for o in ops], dtype=np.float64)
    probs /= probs.sum()
    op = str(rng.choice(names, p=probs) if rng is not None else np.random.choice(names, p=probs))

    if op == "deepen_res":
        after_l = int(rng.integers(1, num_hidden + 1) if rng is not None else np.random.randint(1, num_hidden + 1))
        new_sp, new_fp = mutate_deepen_residual(spec, flat_params, after_l, noise_std=cfg.mut_noise_std, rng=rng)
        return new_sp, new_fp, f"deepen_res@{after_l}"

    if op == "widen":
        h_idx = int(widenable[int(rng.integers(0, len(widenable)) if rng is not None else np.random.randint(0, len(widenable)))])
        new_sp, new_fp = mutate_widen(spec, flat_params, h_idx, cfg.width_step, noise_std=cfg.mut_noise_std, rng=rng)
        return new_sp, new_fp, f"widen@{h_idx}+{cfg.width_step}"

    if op == "toggle_skip":
        new_sp, new_fp, changed = mutate_toggle_skip(spec, flat_params, rng=rng)
        return new_sp, new_fp, "toggle_skip" if changed else "noop"

    if op == "narrow":
        h_idx = int(narrowable[int(rng.integers(0, len(narrowable)) if rng is not None else np.random.randint(0, len(narrowable)))])
        new_sp, new_fp = mutate_narrow(spec, flat_params, h_idx, cfg.width_step)
        return new_sp, new_fp, f"narrow@{h_idx}-{cfg.width_step}"

    return spec, flat_params.clone(), "noop"


def sample_seed_nas_specs(base_spec: PolicyGraphSpec, cfg: NASConfig) -> list[PolicyGraphSpec]:
    """Construct a small diverse set of valid seed architectures within `NASConfig` for warmup diversity."""
    specs: list[PolicyGraphSpec] = [base_spec]
    seen = {base_spec.arch_key}
    in_d, out_d, act = cfg.input_dim, cfg.action_dim, cfg.activation

    # Compact 1-layer, standard 2-layer, 2-layer ResNet, and 3-layer ResNet (all clamped to NASConfig bounds)
    mid_w = int(np.clip(base_spec.layer_dims[1], cfg.min_width, cfg.max_width))
    lo_w = max(cfg.min_width, mid_w - cfg.width_step)
    hi_w = min(cfg.max_width, mid_w + cfg.width_step)

    candidates: list[tuple[tuple[int, ...], tuple[tuple[int, int], ...]]] = []
    if cfg.min_depth <= 1 <= cfg.max_depth:
        candidates.append(((in_d, mid_w, out_d), ()))
    if cfg.min_depth <= 2 <= cfg.max_depth:
        candidates.append(((in_d, lo_w, lo_w, out_d), ((1, 2),) if cfg.allow_skips else ()))
        candidates.append(((in_d, mid_w, mid_w, out_d), ((1, 2),) if cfg.allow_skips else ()))
        candidates.append(((in_d, hi_w, mid_w, out_d), ()))
    if cfg.min_depth <= 3 <= cfg.max_depth:
        candidates.append(
            ((in_d, mid_w, mid_w, mid_w, out_d), ((1, 2), (2, 3)) if cfg.allow_skips else ())
        )

    for dims, skips in candidates:
        sp = make_policy_graph_spec(dims, act, skips)
        if sp.arch_key not in seen:
            seen.add(sp.arch_key)
            specs.append(sp)
    return specs


def make_random_policy_params_for_spec(
    spec: PolicyGraphSpec,
    count: int = 1,
    gains: tuple[float, ...] = (0.7, 1.0, 1.3),
    output_gains: tuple[float, ...] = (0.05, 0.15, 0.35),
    output_bias_stds: tuple[float, ...] = (0.0, 0.05, 0.15),
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Sample `count` random flat parameter vectors for an arbitrary MLP / Residual-MLP spec."""
    kwargs = policy_kwargs_from_spec(spec)
    rows = []
    for i in range(count):
        if rng is not None:
            g = gains[int(rng.integers(0, len(gains)))]
            og = output_gains[int(rng.integers(0, len(output_gains)))]
            obs_b = output_bias_stds[int(rng.integers(0, len(output_bias_stds)))]
        else:
            g = gains[i % len(gains)]
            og = output_gains[(i // len(gains)) % len(output_gains)]
            obs_b = output_bias_stds[(i // (len(gains) * len(output_gains))) % len(output_bias_stds)]
        model = PolicyModel(**kwargs, hidden_init_gain=g, output_init_gain=og)
        if obs_b > 0.0:
            with torch.no_grad():
                model.layers[-1].bias.normal_(std=obs_b)
        rows.append(model.flatten_parameters().detach().cpu())
    return torch.stack(rows, dim=0)


def format_arch_short(spec: PolicyGraphSpec) -> str:
    """Compact human-readable label like '64x64[1-2]' for logging."""
    h_str = "x".join(str(d) for d in spec.layer_dims[1:-1])
    if spec.skip_connections:
        sk = ",".join(f"{s}-{d}" for s, d in spec.skip_connections)
        return f"{h_str}[{sk}]"
    return h_str
