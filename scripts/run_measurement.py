#!/usr/bin/env python3
"""Weeks 5–8 deliverable: block-level redundancy measurement for GPT-2.

Computes Block Influence (BI), linear CKA, cosine similarity, and
residual-update norms.  Generates all plots and saves numeric results.

Usage:
    uv run python scripts/run_measurement.py --config configs/measurement.json
    uv run python scripts/run_measurement.py --max-windows 50   # quick test
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import platform

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from redundancy.models import get_device, load_model
from redundancy.data import load_wikitext, prepare_encodings
from redundancy.metrics import (
    extract_hidden_states,
    compute_block_influence,
    compute_residual_norms,
    compute_cosine_similarity_matrix,
    compute_linear_cka,
)
from redundancy.plotting import (
    plot_block_influence,
    plot_residual_norms,
    plot_similarity_heatmap,
    plot_combined_summary,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Block-level redundancy measurement (Weeks 5–8).",
    )
    p.add_argument("--config", type=str, default=None, help="JSON config file.")
    p.add_argument("--model", type=str, default=None, help="HuggingFace model name.")
    p.add_argument("--max-length", type=int, default=None, help="Context window size.")
    p.add_argument("--stride", type=int, default=None, help="Sliding window stride.")
    p.add_argument("--max-windows", type=int, default=None,
                    help="Max calibration windows (None = all).")
    p.add_argument("--max-tokens-cka", type=int, default=None,
                    help="Max tokens for CKA/cosine computation (default: 4096).")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="experiments")
    p.add_argument("--skip-cka", action="store_true",
                    help="Skip CKA computation (faster).")
    return p.parse_args()


def build_measurement_config(args) -> dict:
    """Merge JSON config with CLI overrides."""
    cfg = {}
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)

    return {
        "model_name":     args.model        or cfg.get("model_name", "gpt2"),
        "dataset":        cfg.get("dataset", "wikitext-2-raw-v1"),
        "max_length":     args.max_length   or cfg.get("max_length", 1024),
        "stride":         args.stride       or cfg.get("stride", 512),
        "max_windows":    args.max_windows  if args.max_windows is not None
                          else cfg.get("max_windows", 100),
        "max_tokens_cka": args.max_tokens_cka or cfg.get("max_tokens_cka", 4096),
        "seed":           args.seed if args.seed is not None else cfg.get("seed", 42),
        "device":         args.device       or cfg.get("device"),
        "output_dir":     args.output_dir,
        "skip_cka":       args.skip_cka     or cfg.get("skip_cka", False),
    }


def main():
    args = parse_args()
    cfg = build_measurement_config(args)

    print("=" * 60)
    print("BLOCK-LEVEL REDUNDANCY MEASUREMENT")
    print("Weeks 5–8 — Block Influence, CKA, Cosine Sim, Residual Norms")
    print("=" * 60)
    print(f"  model      = {cfg['model_name']}")
    print(f"  max_length = {cfg['max_length']}  stride = {cfg['stride']}")
    print(f"  max_windows = {cfg['max_windows']}")
    print(f"  seed       = {cfg['seed']}")
    print(f"  skip_cka   = {cfg['skip_cka']}")
    print("=" * 60)

    torch.manual_seed(cfg["seed"])
    device = get_device(cfg["device"])

    model, tokenizer = load_model(cfg["model_name"], device=str(device))
    dataset = load_wikitext(split="test")
    input_ids = prepare_encodings(dataset, tokenizer, cfg["max_length"], cfg["stride"])

    print("\nExtracting hidden states ...")
    hidden_states = extract_hidden_states(
        model, input_ids, device, max_windows=cfg["max_windows"],
    )
    n_layers = len(hidden_states) - 1
    print(f"  {n_layers} transformer blocks detected")

    print("\nComputing Block Influence (BI) scores ...")
    bi_scores = compute_block_influence(hidden_states)
    for i, bi in enumerate(bi_scores):
        print(f"  Layer {i:2d}: BI = {bi:.6f}")

    print("\nComputing residual-update norms ...")
    residual_norms = compute_residual_norms(hidden_states)
    for i, rn in enumerate(residual_norms):
        print(f"  Layer {i:2d}: ‖ΔX‖ = {rn:.4f}")

    print("\nComputing cosine similarity matrix ...")
    cosine_matrix = compute_cosine_similarity_matrix(
        hidden_states, max_tokens=cfg["max_tokens_cka"],
    )

    cka_matrix = None
    if not cfg["skip_cka"]:
        print("\nComputing linear CKA matrix ...")
        cka_matrix = compute_linear_cka(
            hidden_states, max_tokens=cfg["max_tokens_cka"],
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_short = cfg["model_name"].replace("/", "_")
    fig_dir = Path(cfg["output_dir"]) / "figures"

    print("\nGenerating plots ...")
    plot_block_influence(
        bi_scores,
        fig_dir / f"bi_scores_{model_short}_{ts}.png",
        model_name=cfg["model_name"],
    )
    plot_residual_norms(
        residual_norms,
        fig_dir / f"residual_norms_{model_short}_{ts}.png",
        model_name=cfg["model_name"],
    )
    plot_similarity_heatmap(
        cosine_matrix,
        fig_dir / f"cosine_heatmap_{model_short}_{ts}.png",
        title=f"Cosine Similarity — {cfg['model_name']}",
        cmap="RdYlBu_r",
        vmin=0.0,
        vmax=1.0,
    )
    if cka_matrix is not None:
        plot_similarity_heatmap(
            cka_matrix,
            fig_dir / f"cka_heatmap_{model_short}_{ts}.png",
            title=f"Linear CKA — {cfg['model_name']}",
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
        )
    plot_combined_summary(
        bi_scores,
        residual_norms,
        fig_dir / f"combined_summary_{model_short}_{ts}.png",
        model_name=cfg["model_name"],
    )

    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": cfg["model_name"],
        "dataset": cfg["dataset"],
        "max_length": cfg["max_length"],
        "stride": cfg["stride"],
        "max_windows": cfg["max_windows"],
        "seed": cfg["seed"],
        "device": str(device),
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "n_layers": n_layers,
        "block_influence": {f"layer_{i}": round(bi, 6) for i, bi in enumerate(bi_scores)},
        "residual_norms": {f"layer_{i}": round(rn, 6) for i, rn in enumerate(residual_norms)},
        "cosine_similarity_matrix": cosine_matrix.tolist(),
    }
    if cka_matrix is not None:
        results["cka_matrix"] = cka_matrix.tolist()

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"measurement_{model_short}_{ts}.json"
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {result_path}")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Model:  {cfg['model_name']} ({n_layers} blocks)")

    ranked = sorted(range(n_layers), key=lambda i: bi_scores[i])
    print(f"\n  Most redundant layers (lowest BI):")
    for rank, idx in enumerate(ranked[:3]):
        print(f"    #{rank + 1}  Layer {idx}  (BI = {bi_scores[idx]:.6f})")

    print(f"\n  Most important layers (highest BI):")
    for rank, idx in enumerate(ranked[-3:][::-1]):
        print(f"    #{rank + 1}  Layer {idx}  (BI = {bi_scores[idx]:.6f})")

    print("=" * 60)


if __name__ == "__main__":
    main()
