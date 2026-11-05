"""Shared plotting helpers for the causal-interpretability scripts (head heatmaps, k-shot colors)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fixed categorical order (one color per k-shot, never cycled); markers give a second encoding
SHOT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SHOT_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, MUTED = "#0b0b0b", "#52514e"


def head_heatmap(ax, values, title, diverging=False, fmt=".2f", vmin=None, vmax=None, highlight=None, xlabel="Head", ylabel="Layer",
                 xticklabels=None, yticklabels=None, annotate=True, cbar_label=None):
    """
    [rows, cols] heatmap. Sequential (one hue, light -> dark) for magnitudes; diverging (two hues, neutral at 0)
    for signed effects such as an accuracy drop. highlight: list of (row, col) cells to outline.
    """
    values = np.asarray(values, dtype=float)
    if diverging:
        lim = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 1.0
        lim = lim if lim > 0 else 1.0
        im = ax.imshow(values, cmap="RdBu_r", vmin=-lim if vmin is None else vmin, vmax=lim if vmax is None else vmax, aspect="auto")
    else:
        im = ax.imshow(values, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if cbar_label:
        cb.set_label(cbar_label, color=MUTED)
    rows, cols = values.shape
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticklabels(xticklabels if xticklabels is not None else range(cols), fontsize=8)
    ax.set_yticklabels(yticklabels if yticklabels is not None else range(rows), fontsize=8)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, color=INK, fontsize=10)
    if annotate and rows * cols <= 128:
        norm = im.norm
        for r in range(rows):
            for c in range(cols):
                v = values[r, c]
                if not np.isfinite(v):
                    continue
                dark = abs(norm(v) - 0.5) > 0.3 if diverging else norm(v) > 0.6
                ax.text(c, r, format(v, fmt), ha="center", va="center", fontsize=7, color="white" if dark else INK)
    for (r, c) in highlight or []:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=2))
    return im


def save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {path}")
