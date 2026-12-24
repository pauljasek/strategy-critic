"""Offline multi-environment benchmark for R14 weight-space critic architectures.

Evaluates critic architectures (flat_gt, seq_gt, hier_gt, bipartite_gt, plus width/depth/update_edges scaling)
on real saved online replay buffers using a strict temporal train/val split (first 75% -> unseen future 25%).
Measures OOS Pearson r (symlog), Spearman rho, Top-10% return lift, parameter count, and CPU ms/step.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from policy_graph import PolicyGraphSpec
from policy_model import CNNPolicyModel, PolicyModel
from strategy_critic_model import StrategyCriticModel, symlog

DEFAULT_DATASETS: dict[str, str] = {
    "CarRacing-CNN": "checkpoints/shift_free/CarRacing-v3/latest_checkpoint.pt",
    "Hopper-64": "checkpoints/shift_free/Hopper-v5_map_v2/latest_checkpoint.pt",
    "BW-Hardcore-128": "checkpoints/shift_free/BipedalWalkerHardcore-v3_v2/latest_checkpoint.pt",
    "Humanoid-128": "checkpoints/universal_v1/Humanoid-v5/latest_checkpoint.pt",
}

DEFAULT_VARIANTS: list[dict] = [
    {"name": "flat_24_L3", "critic_arch": "flat_gt", "d_model": 24, "d_edge": 8, "num_layers": 3, "num_heads": 4, "update_edges": False},
    {"name": "flat_48_L4", "critic_arch": "flat_gt", "d_model": 48, "d_edge": 12, "num_layers": 4, "num_heads": 4, "update_edges": False},
    {"name": "flat_24_L3_updE", "critic_arch": "flat_gt", "d_model": 24, "d_edge": 8, "num_layers": 3, "num_heads": 4, "update_edges": True},
    {"name": "seq_24_L3", "critic_arch": "seq_gt", "d_model": 24, "d_edge": 8, "num_layers": 3, "num_heads": 4, "update_edges": False},
    {"name": "seq_48_L4", "critic_arch": "seq_gt", "d_model": 48, "d_edge": 12, "num_layers": 4, "num_heads": 4, "update_edges": False},
    {"name": "hier_32_L3", "critic_arch": "hier_gt", "d_model": 32, "d_edge": 8, "num_layers": 3, "num_heads": 4, "update_edges": False},
    {"name": "hier_48_L4", "critic_arch": "hier_gt", "d_model": 48, "d_edge": 8, "num_layers": 4, "num_heads": 4, "update_edges": False},
    {"name": "hier_64_L5", "critic_arch": "hier_gt", "d_model": 64, "d_edge": 8, "num_layers": 5, "num_heads": 8, "update_edges": False},
    {"name": "bip_32_L3", "critic_arch": "bipartite_gt", "d_model": 32, "d_edge": 8, "num_layers": 3, "num_heads": 4, "update_edges": False},
]


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.sqrt(np.sum(xc * xc) * np.sum(yc * yc)))
    return 0.0 if denom < 1e-8 else float(np.sum(xc * yc) / denom)


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return pearson_r(rx, ry)


def load_buffer_dataset(ckpt_path: Path, max_samples: int = 2400) -> tuple[PolicyGraphSpec, torch.Tensor, torch.Tensor]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cls_name = ckpt["policy_cls"]
    p_cls = CNNPolicyModel if cls_name == "CNNPolicyModel" else PolicyModel
    template = p_cls(**ckpt["policy_kwargs"])
    spec = PolicyGraphSpec.from_policy_model(template)
    rb = ckpt["replay_buffer_state"]
    sz = int(rb["size"])
    # Preserve chronological order even if circular buffer wrapped
    ptr = int(rb.get("ptr", sz))
    params_all = rb["params"][:sz].float()
    rets_all = rb["returns"][:sz].float()
    if sz == rb["params"].shape[0] and ptr < sz:
        params_all = torch.cat([params_all[ptr:], params_all[:ptr]], dim=0)
        rets_all = torch.cat([rets_all[ptr:], rets_all[:ptr]], dim=0)
    if sz > max_samples:
        # Take evenly strided chronological window preserving full trajectory span
        idx = torch.linspace(0, sz - 1, steps=max_samples).long()
        params_all = params_all[idx]
        rets_all = rets_all[idx]
    return spec, params_all, rets_all


def eval_variant(
    spec: PolicyGraphSpec,
    tr_p: torch.Tensor,
    tr_r: torch.Tensor,
    va_p: torch.Tensor,
    va_r: torch.Tensor,
    vcfg: dict,
    steps: int = 120,
    batch_size: int = 24,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = StrategyCriticModel(
        graph_spec=spec,
        critic_arch=vcfg["critic_arch"],
        d_model=vcfg["d_model"],
        d_edge=vcfg["d_edge"],
        num_layers=vcfg["num_layers"],
        num_heads=vcfg["num_heads"],
        update_edges=vcfg["update_edges"],
        return_transform="symlog",
    )
    model.set_return_stats_from_raw(tr_r)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    n_tr = tr_p.shape[0]

    # Measure training throughput accurately
    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        idx = torch.randint(0, n_tr, (min(batch_size, n_tr),))
        loss, _ = model.compute_loss(tr_p[idx], tr_r[idx], rank_loss_weight=0.5)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    ms_per_step = 1000.0 * (time.perf_counter() - t0) / max(1, steps)

    # Evaluate on strictly unseen temporal future split
    model.eval()
    preds_list = []
    with torch.no_grad():
        for s in range(0, va_p.shape[0], 64):
            preds_list.append(model(va_p[s : s + 64]).cpu())
    preds = torch.cat(preds_list, dim=0).numpy()
    va_sym = symlog(va_r).numpy()
    va_raw = va_r.numpy()

    r_val = pearson_r(preds, va_sym)
    rho_val = spearman_rho(preds, va_raw)
    k_top = max(5, int(round(0.10 * len(va_raw))))
    top_idx = np.argsort(preds)[-k_top:]
    top10_lift = float((va_raw[top_idx].mean() - va_raw.mean()) / max(float(va_raw.std()), 1e-4))
    return {
        "name": vcfg["name"],
        "arch": vcfg["critic_arch"],
        "params": n_params,
        "oos_r": round(r_val, 4),
        "spearman": round(rho_val, 4),
        "top10_z": round(top10_lift, 3),
        "ms_step": round(ms_per_step, 1),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark R14 critic architectures on real saved replay buffers.")
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS.keys()))
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=str(ROOT / "checkpoints" / "r14_critic_bench.json"))
    args = parser.parse_args(argv)

    all_results: dict[str, list[dict]] = {}
    for ds_name in args.datasets:
        ckpt_rel = DEFAULT_DATASETS[ds_name]
        ckpt_path = ROOT / ckpt_rel
        if not ckpt_path.exists():
            print(f"SKIP {ds_name}: missing {ckpt_path}", flush=True)
            continue
        spec, params_all, rets_all = load_buffer_dataset(ckpt_path)
        n = params_all.shape[0]
        split = int(0.75 * n)
        tr_p, tr_r = params_all[:split], rets_all[:split]
        va_p, va_r = params_all[split:], rets_all[split:]
        print(
            f"\n=== {ds_name} (nodes={spec.num_nodes}, layers={spec.layer_dims}, "
            f"train={split}, val={n - split}, val_ret=[{va_r.min():.1f}, {va_r.max():.1f}]) ===",
            flush=True,
        )
        print(f"{'Variant':18s} | {'Params':>7s} | {'OOS r':>7s} | {'Spear':>7s} | {'Top10 z':>7s} | {'ms/st':>6s}", flush=True)
        print("-" * 68, flush=True)
        ds_rows = []
        for vcfg in DEFAULT_VARIANTS:
            res = eval_variant(spec, tr_p, tr_r, va_p, va_r, vcfg, steps=args.steps, batch_size=args.batch_size, seed=args.seed)
            ds_rows.append(res)
            print(
                f"{res['name']:18s} | {res['params']:7d} | {res['oos_r']:+7.4f} | {res['spearman']:+7.4f} | "
                f"{res['top10_z']:+7.3f} | {res['ms_step']:6.1f}",
                flush=True,
            )
        all_results[ds_name] = ds_rows
        Path(args.out).write_text(json.dumps(all_results, indent=2))

    # Aggregate mean across all evaluated datasets
    if len(all_results) > 1:
        print("\n=== AGGREGATE MEAN ACROSS ALL DATASETS ===", flush=True)
        print(f"{'Variant':18s} | {'Mean r':>7s} | {'Mean rho':>8s} | {'Mean T10z':>9s} | {'Mean ms':>7s}", flush=True)
        print("-" * 62, flush=True)
        for idx, vcfg in enumerate(DEFAULT_VARIANTS):
            rows = [all_results[d][idx] for d in all_results]
            print(
                f"{vcfg['name']:18s} | {np.mean([r['oos_r'] for r in rows]):+7.4f} | "
                f"{np.mean([r['spearman'] for r in rows]):+8.4f} | "
                f"{np.mean([r['top10_z'] for r in rows]):+9.3f} | "
                f"{np.mean([r['ms_step'] for r in rows]):7.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
