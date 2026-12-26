"""Compare variation in the target with variation in generalization error."""

import sys
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

INK, BLUE, TEAL, RUST = "#142743", "#2456c4", "#08796d", "#b4472a"


def panel(title, subtitle):
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7))
    fig.subplots_adjust(left=0.09, right=0.965, top=0.72, bottom=0.14, wspace=0.34)
    fig.text(0.045, 0.88, title, fontsize=19, weight="bold")
    fig.text(0.045, 0.805, subtitle, color="#485c79", fontsize=12)
    for ax in axes:
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="x", color="#e4ebf5")
        ax.set_axisbelow(True)
    return fig, axes


if __name__ == "__main__":
    df = pd.read_excel(sys.argv[1]).dropna(subset=["Y1"])
    rows = pd.read_csv("results/folds.csv")
    fig, (a, b) = panel(
        "How well do predictions travel to a new design?",
        "Energy Efficiency    /    768 configurations    /    Buildings with the same relative compactness stay together",
    )
    a.grid(False)
    a.hist(df.Y1, bins=np.arange(0, 49, 2), color=BLUE, rwidth=0.90)
    a.set(xlabel="Heating load", ylabel="Configurations")
    y = np.arange(len(rows))
    b.hlines(y, rows.linear, rows.knn, color="#afc4df", lw=3)
    b.scatter(rows.linear, y, color=BLUE, s=65, label="Least squares", zorder=3)
    b.scatter(rows.knn, y, color=RUST, s=65, label="5 neighbors", zorder=3)
    b.set_yticks(y, [f"Fold {n}" for n in rows.fold])
    b.set(
        ylim=(4.6, -0.6), xlim=(0, 8), xlabel="Mean absolute error  ·  lower is better"
    )
    b.legend(frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.16))
    fig.savefig("results/distribution.png", dpi=160)
