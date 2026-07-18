"""Visualization for block-level redundancy measurements.

Generates publication-quality bar charts and heatmaps using matplotlib/seaborn.
All plots are saved to experiments/figures/.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})


def _ensure_dir(path: str | Path) -> Path:
    """Ensure the parent directory exists."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def plot_block_influence(
    bi_scores: list[float],
    save_path: str | Path,
    model_name: str = "GPT-2",
) -> Path:
    """Bar chart of Block Influence scores across layers.

    Args:
        bi_scores: List of L BI scores (one per transformer block).
        save_path: Where to save the figure.
        model_name: For the plot title.

    Returns:
        Path to the saved figure.
    """
    save_path = _ensure_dir(save_path)
    n_layers = len(bi_scores)
    layers = list(range(n_layers))

    fig, ax = plt.subplots(figsize=(10, 5))

    norm = plt.Normalize(vmin=min(bi_scores), vmax=max(bi_scores))
    colors = plt.cm.RdYlBu_r(norm(bi_scores))

    bars = ax.bar(layers, bi_scores, color=colors, edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Transformer Block")
    ax.set_ylabel("Block Influence (BI)")
    ax.set_title(f"Block Influence — {model_name}\n(lower = more redundant)")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{i}" for i in layers])

    min_idx = int(np.argmin(bi_scores))
    max_idx = int(np.argmax(bi_scores))
    ax.annotate(
        f"most redundant\n(BI={bi_scores[min_idx]:.4f})",
        xy=(min_idx, bi_scores[min_idx]),
        xytext=(min_idx, bi_scores[min_idx] + 0.02 * max(bi_scores)),
        ha="center", fontsize=8, color="blue",
        arrowprops=dict(arrowstyle="->", color="blue", lw=0.8),
    )
    ax.annotate(
        f"most important\n(BI={bi_scores[max_idx]:.4f})",
        xy=(max_idx, bi_scores[max_idx]),
        xytext=(max_idx, bi_scores[max_idx] + 0.02 * max(bi_scores)),
        ha="center", fontsize=8, color="red",
        arrowprops=dict(arrowstyle="->", color="red", lw=0.8),
    )

    plt.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved: {save_path}")
    return save_path


def plot_residual_norms(
    norms: list[float],
    save_path: str | Path,
    model_name: str = "GPT-2",
) -> Path:
    """Bar chart of residual-update norms across layers.

    Args:
        norms: List of L residual norms.
        save_path: Where to save the figure.
        model_name: For the plot title.

    Returns:
        Path to the saved figure.
    """
    save_path = _ensure_dir(save_path)
    n_layers = len(norms)
    layers = list(range(n_layers))

    fig, ax = plt.subplots(figsize=(10, 5))

    norm_vals = plt.Normalize(vmin=min(norms), vmax=max(norms))
    colors = plt.cm.YlOrRd(norm_vals(norms))

    ax.bar(layers, norms, color=colors, edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Transformer Block")
    ax.set_ylabel("Mean Residual Norm  ‖X_{i+1} − X_i‖₂")
    ax.set_title(f"Residual-Update Norms — {model_name}\n(smaller = less change = more redundant)")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{i}" for i in layers])

    plt.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved: {save_path}")
    return save_path


def plot_similarity_heatmap(
    matrix: np.ndarray,
    save_path: str | Path,
    title: str = "Layer Similarity",
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
) -> Path:
    """Heatmap of an L×L similarity matrix.

    Args:
        matrix: (L+1, L+1) similarity matrix.
        save_path: Where to save the figure.
        title: Plot title.
        cmap: Colormap name.
        vmin, vmax: Color scale bounds.

    Returns:
        Path to the saved figure.
    """
    save_path = _ensure_dir(save_path)
    n = matrix.shape[0]
    labels = [f"Emb"] + [f"L{i}" for i in range(n - 1)]

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        matrix,
        ax=ax,
        xticklabels=labels,
        yticklabels=labels,
        annot=n <= 16,
        fmt=".2f" if n <= 16 else "",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Similarity"},
    )
    ax.set_title(title)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Layer")

    plt.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved: {save_path}")
    return save_path


def plot_combined_summary(
    bi_scores: list[float],
    norms: list[float],
    save_path: str | Path,
    model_name: str = "GPT-2",
) -> Path:
    """Side-by-side comparison of BI scores and residual norms.

    Args:
        bi_scores: List of L BI scores.
        norms: List of L residual norms.
        save_path: Where to save the figure.
        model_name: For the plot title.

    Returns:
        Path to the saved figure.
    """
    save_path = _ensure_dir(save_path)
    n_layers = len(bi_scores)
    layers = list(range(n_layers))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.bar(layers, bi_scores, color="#4C72B0", edgecolor="black", linewidth=0.5)
    ax1.set_xlabel("Transformer Block")
    ax1.set_ylabel("Block Influence (BI)")
    ax1.set_title(f"Block Influence — {model_name}")
    ax1.set_xticks(layers)
    ax1.set_xticklabels([f"L{i}" for i in layers])

    ax2.bar(layers, norms, color="#DD8452", edgecolor="black", linewidth=0.5)
    ax2.set_xlabel("Transformer Block")
    ax2.set_ylabel("Mean Residual Norm")
    ax2.set_title(f"Residual-Update Norms — {model_name}")
    ax2.set_xticks(layers)
    ax2.set_xticklabels([f"L{i}" for i in layers])

    fig.suptitle(
        f"Block-Level Redundancy Measurement — {model_name}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Saved: {save_path}")
    return save_path
