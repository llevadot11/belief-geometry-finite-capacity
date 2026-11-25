"""Plotting helpers with a consistent, publication-style look."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .geometry import TRIANGLE, simplex_to_2d  # noqa: E402

__all__ = ["setup_style", "draw_simplex", "belief_colors", "savefig"]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def belief_colors(beliefs: np.ndarray) -> np.ndarray:
    """RGB colour = belief vector (for 3 states); used to colour points by ground truth."""
    b = np.clip(np.asarray(beliefs)[:, :3], 0.0, 1.0)
    return b / np.maximum(b.max(axis=1, keepdims=True), 1e-12)


def draw_simplex(ax, points_2d=None, beliefs=None, colors=None, s: float = 0.4, outline: bool = True, title=None):
    """Scatter points in the 2-simplex. Pass either ``points_2d`` or 3-state ``beliefs``."""
    if points_2d is None:
        points_2d = simplex_to_2d(beliefs)
    if colors is None and beliefs is not None:
        colors = belief_colors(beliefs)
    if outline:
        tri = np.vstack([TRIANGLE, TRIANGLE[:1]])
        ax.plot(tri[:, 0], tri[:, 1], color="0.6", lw=0.8)
    ax.scatter(points_2d[:, 0], points_2d[:, 1], c=colors, s=s, linewidths=0, rasterized=True)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title)
    return ax


def savefig(fig, path) -> None:
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
