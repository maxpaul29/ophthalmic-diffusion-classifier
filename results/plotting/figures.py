"""
Plot functions for the result figures. Each function takes the already-loaded
data (see data.py) and the output path(s); which data goes into which figure
is defined in results/make_figures.py.

The visual style (colours, sizes, markers, dpi) is the one of the original,
hand-filled plot scripts these functions replace.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

from data import metric_series  # noqa: E402

METRICS = ["accuracy", "f1", "precision", "recall", "auc"]
METRIC_COLORS = {
    "accuracy": "#4C72B0",
    "f1": "#DD8452",
    "precision": "#55A868",
    "recall": "#C44E52",
    "auc": "#8172B2",
}
FOLD_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2",
               "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]
DPI = 150


def _save(fig, path, **kwargs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=kwargs.pop("dpi", DPI), **kwargs)
    plt.close(fig)
    print(f"  saved {path}")


def _score_ylim():
    # 0..1 with a small upper margin so markers at 1.0 are not clipped
    return 0.0, 1.02


# ── validation metrics of one training run ───────────────────────────────────

def metric_curve(run, metric, path):
    """One validation metric over the training epochs."""
    epochs, values = metric_series(run, metric)
    color = METRIC_COLORS[metric]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, values, marker="o", linewidth=2, markersize=5, color=color, label=metric)
    ax.fill_between(epochs, values, alpha=0.10, color=color)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel(metric.capitalize(), fontsize=12)
    ax.set_ylim(*_score_ylim())
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=10)
    fig.tight_layout()
    _save(fig, path)


def all_metrics(run, path):
    """All validation metrics of one run in one axis."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for metric in METRICS:
        epochs, values = metric_series(run, metric)
        ax.plot(epochs, values, marker="o", linewidth=2, markersize=5,
                color=METRIC_COLORS[metric], label=metric.capitalize())
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(*_score_ylim())
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=10, loc="lower right")
    fig.tight_layout()
    _save(fig, path)


def metrics_grid(run, title, path):
    """One panel per validation metric."""
    ncols, nrows = 3, (len(METRICS) + 2) // 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    for ax, metric in zip(axes.flat, METRICS):
        epochs, values = metric_series(run, metric)
        color = METRIC_COLORS[metric]
        ax.plot(epochs, values, marker="o", linewidth=2, markersize=5, color=color)
        ax.fill_between(epochs, values, alpha=0.10, color=color)
        ax.set_title(metric.capitalize(), fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel("Score", fontsize=10)
        ax.set_ylim(*_score_ylim())
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.grid(True, linestyle="--", alpha=0.5)
    for ax in axes.flat[len(METRICS):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, path, bbox_inches="tight")


def train_loss(run, path):
    """Training loss per epoch (the 2-class runs log no validation loss)."""
    epochs = list(run["train_loss"].keys())
    values = list(run["train_loss"].values())
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, values, linewidth=2, color="#4C72B0", label="Train loss")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Reconstruction loss", fontsize=12)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.margins(y=0.02)
    ax.legend(fontsize=10)
    fig.tight_layout()
    _save(fig, path)


# ── cross-validation ─────────────────────────────────────────────────────────

def cv_metric_per_fold(runs, metric, path):
    """One validation metric over the training epochs, one line per fold."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for fold, run in runs.items():
        epochs, values = metric_series(run, metric)
        ax.plot(epochs, values, marker="o", linewidth=2, markersize=4,
                color=FOLD_COLORS[fold % len(FOLD_COLORS)], label=f"Fold {fold}")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel({"f1": "F1 score"}.get(metric, metric.capitalize()), fontsize=12)
    ax.set_ylim(*_score_ylim())
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=10, loc="lower right")
    fig.tight_layout()
    _save(fig, path)


# ── test-set evaluations ─────────────────────────────────────────────────────

def accuracy_vs_n(sweep, path):
    """Test accuracy against the number N of Monte-Carlo evaluations per class."""
    ns = list(sweep.keys())
    accs = [sweep[n]["accuracy"] for n in ns]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ns, accs, marker="o", linewidth=2, markersize=6, color="#4C72B0")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("Classification steps (N)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    _save(fig, path)


def uncertainty_filtering(predictions, path):
    """
    Accuracy on the remaining test images after removing the i most uncertain
    ones (uncertainty = p(1-p) of the winning class's vote share), i = 0..n-1,
    as in Favero et al.
    """
    ordered = sorted(predictions, key=lambda p: p["uncertainty"], reverse=True)
    n = len(ordered)
    removed = [100.0 * i / n for i in range(n)]
    accuracy = [sum(p["correct"] for p in ordered[i:]) / (n - i) for i in range(n)]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(removed, accuracy, marker="o", linewidth=2, markersize=4, color="#4C72B0")
    ax.set_xlabel("Removed data (%, most uncertain first)", fontsize=12)
    ax.set_ylabel("Accuracy on remaining data", fontsize=12)
    ax.set_xlim(0, 102)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    _save(fig, path)


# ── counterfactual images ────────────────────────────────────────────────────

def difference_colorbar(path):
    """
    Legend for the "Difference" panel of the images written by explain.py.

    explain.py draws |counterfactual - input| (grey values) with cmap="jet" and
    no fixed vmin/vmax, i.e. every image is scaled to its own minimum and
    maximum. The colorbar therefore has no numbers: blue = no/little change,
    red = strongest change within that image; colours are not comparable
    across images.
    """
    fig, ax = plt.subplots(figsize=(1.0, 5))
    cbar = mpl.colorbar.ColorbarBase(ax, cmap="jet", norm=mpl.colors.Normalize(vmin=0, vmax=1))
    cbar.set_ticks([])
    cbar.ax.text(0.5, -0.02, "no change", ha="center", va="top", transform=cbar.ax.transAxes, fontsize=9)
    cbar.ax.text(0.5, 1.02, "strong change", ha="center", va="bottom", transform=cbar.ax.transAxes, fontsize=9)
    cbar.ax.text(1.8, 0.5, "(relative to this image only —\nnot comparable across images)",
                 ha="left", va="center", transform=cbar.ax.transAxes, fontsize=7, style="italic")
    _save(fig, path, dpi=300, bbox_inches="tight")
