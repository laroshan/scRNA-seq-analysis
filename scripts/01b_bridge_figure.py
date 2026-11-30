"""One picture of the bridge results, drawn from results/bridge_pbmc_runs.csv.

Run after scripts/01_bridge_pbmc.py:
    uv run python scripts/01b_bridge_figure.py
Writes figures/bridge_pbmc.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BLUE, INK, INK2, MUTED, GRID, SURFACE = "#2a78d6", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
METHODS = ["PCA Full", "PCA Randomized", "GRP", "SRP", "MatchingSRP"]
NAMES = ["PCA\nfull SVD", "PCA\nrandomized", "Gaussian\nRP", "Sparse\nRP", "Matching\nSparsity RP"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def main():
    runs = pd.read_csv(ROOT / "results" / "bridge_pbmc_runs.csv")
    lab = pd.read_csv(ROOT / "data" / "lab_pbmc" / "Labeled_PBMC_evaluation.csv").set_index("Method")
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    panels = [("C", "1. The lab's route (with UMAP): accuracy", "accuracy", "Accuracy", True),
              ("D", "2. Without UMAP: accuracy", "accuracy", None, False)]
    for ax, (exp, title, metric, lab_col, show_lab) in zip(axes, panels):
        for i, m in enumerate(METHODS):
            vals = runs[(runs.experiment.str.startswith(exp)) & (runs.method == m)][metric].values
            ax.plot([i, i], [vals.min(), vals.max()], color=MUTED, lw=1.5, zorder=1)
            ax.scatter(i + rng.uniform(-0.08, 0.08, len(vals)), vals, s=46, color=BLUE, edgecolor=SURFACE,
                       linewidth=1, zorder=3, label="our runs, seeds 0–4" if i == 0 else None)
            ax.plot([i - 0.22, i + 0.22], [np.median(vals)] * 2, color=INK, lw=2, zorder=2,
                    label="median of our 5 runs" if i == 0 else None)
            if show_lab:
                a = runs[(runs.experiment.str.startswith("A")) & (runs.method == m)][metric].values[0]
                ax.scatter(i + 0.3, a, s=70, facecolor=SURFACE, edgecolor=BLUE, linewidth=2, zorder=4,
                           label="our run with the lab's seed (42)" if i == 0 else None)
                if m in lab.index:
                    ax.scatter(i + 0.3, lab.loc[m, lab_col], s=80, marker="D", color=INK, zorder=4,
                               label="lab's committed number" if i == 0 else None)
        ax.set_xticks(range(len(METHODS)))
        ax.set_xticklabels(NAMES)
        ax.set_xlim(-0.6, len(METHODS) - 0.3)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("accuracy (share of cells in the right group)")
    axes[0].set_ylim(0.35, 0.92)
    axes[0].legend(loc="upper left", fontsize=9.5, ncol=2)
    fig.text(0.01, -0.03, "Lab's sorted-PBMC data, 2,882 cells, 7 cell types. Grey line = range over 5 seeds. "
             "Matching Sparsity RP has no committed number.", color=INK2, fontsize=9.5)
    out = ROOT / "figures" / "bridge_pbmc.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
