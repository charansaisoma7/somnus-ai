"""Report figures (matplotlib, Agg backend). Uses the SomnusAI stage palette."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from somnus.constants import STAGES

STAGE_COLORS = {
    "Wake": "#F5B544",  # amber
    "N1": "#5EC8F2",  # sky
    "N2": "#6C72F0",  # indigo
    "N3": "#4B2A9A",  # deep violet
    "REM": "#F06BB0",  # pink
}
BG = "#0B1026"
FG = "#E6E9F5"
MUTED = "#8A93B8"


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color("#2A3263")
    ax.tick_params(colors=MUTED)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)


def plot_confusion(cm: np.ndarray, title: str, path: str | Path) -> None:
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6), facecolor=BG)
    _style(ax)
    im = ax.imshow(norm, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(len(STAGES)), STAGES)
    ax.set_yticks(range(len(STAGES)), STAGES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Expert label")
    ax.set_title(title)
    for i in range(len(STAGES)):
        for j in range(len(STAGES)):
            ax.text(
                j,
                i,
                f"{norm[i, j]:.2f}\n({int(cm[i, j])})",
                ha="center",
                va="center",
                fontsize=7,
                color="black" if norm[i, j] > 0.6 else FG,
            )
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.ax.tick_params(colors=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


# Display order top->bottom on a hypnogram.
_HYP_ORDER = {"Wake": 4, "REM": 3, "N1": 2, "N2": 1, "N3": 0}


def plot_hypnogram(y_true: np.ndarray, y_pred: np.ndarray, title: str, path: str | Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 4), sharex=True, facecolor=BG)
    hours = np.arange(len(y_true)) / 120
    for ax, y, lab in zip(axes, (y_true, y_pred), ("Expert", "Model"), strict=True):
        _style(ax)
        lv = np.array([_HYP_ORDER[STAGES[v]] if v >= 0 else np.nan for v in y], dtype=float)
        ax.step(hours, lv, where="post", color="#C9CEF0", lw=0.8)
        for s in STAGES:
            m = np.array([v >= 0 and STAGES[v] == s for v in y])
            ax.scatter(hours[m], lv[m], s=2, color=STAGE_COLORS[s])
        ax.set_yticks(list(_HYP_ORDER.values()), list(_HYP_ORDER))
        ax.set_ylabel(lab)
    axes[0].set_title(title)
    axes[-1].set_xlabel("Hours")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


def plot_bar(
    xs: Sequence[str | int],
    series: dict[str, Sequence[float]],
    title: str,
    xlabel: str,
    path: str | Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8), facecolor=BG)
    _style(ax)
    palette = ["#8B7CF6", "#F06BB0", "#5EC8F2", "#F5B544"]
    for (name, vals), c in zip(series.items(), palette, strict=False):
        ax.plot([str(x) for x in xs], vals, marker="o", color=c, label=name, lw=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(alpha=0.15)
    leg = ax.legend(facecolor=BG, edgecolor="#2A3263")
    for t in leg.get_texts():
        t.set_color(FG)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)
