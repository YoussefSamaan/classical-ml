"""Recreate the figures and per-fold results from the two source files."""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scratch import linear, knn, logistic
from tabular import energy_splits, bankruptcy_splits
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

OUT = Path("results")
blue = "#215bc6"
rust = "#ba502c"
ink = "#142743"


def render(fig, name):
    fig.tight_layout(pad=1.5)
    fig.savefig(OUT / name, dpi=165)
    plt.close(fig)


def analyze(excel, csv):
    OUT.mkdir(exist_ok=True)
    df = pd.read_excel(excel).dropna(subset=["Y1"])
    x = df[[f"X{i}" for i in range(1, 9)]].to_numpy(float)
    y = df.Y1.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    rows = []
    for i, (a, b) in enumerate(energy_splits(df), 1):
        z = (x - x[a].mean(0)) / x[a].std(0).clip(1e-9)
        row = {"fold": i, "energy_rows": len(b)}
        for ax, f in zip(axes, [linear, knn]):
            pred = f(z[a], y[a], z[b])
            row[f.__name__] = np.abs(pred - y[b]).mean()
            ax.scatter(y[b], pred, s=10, color=blue, alpha=0.38, linewidths=0)
        rows.append(row)
    for ax, name in zip(axes, ["Least squares", "Five nearest neighbors"]):
        ax.plot([0, 45], [0, 45], "--", color=rust, lw=1.5)
        ax.set(title=name, xlabel="Reference heating load", xlim=(0, 46), ylim=(0, 46))
        ax.set_aspect("equal")
    axes[0].set_ylabel("Predicted heating load")
    render(fig, "predictions.png")
    data = pd.read_csv(csv, header=None)
    features = data.iloc[:, :6]
    labels = pd.factorize(data.iloc[:, 6])[0]
    assert data.iloc[0, 6] == "NB"
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    counts = np.zeros((2, 2, 2), dtype=int)
    for row, (a, b) in zip(rows, bankruptcy_splits(features, labels), strict=True):
        train = pd.get_dummies(features.iloc[a], dtype=float)
        test = pd.get_dummies(features.iloc[b], dtype=float).reindex(
            columns=train.columns, fill_value=0
        )
        for j, f in enumerate([logistic, knn]):
            pred = f(train.to_numpy(), labels[a], test.to_numpy()) >= 0.5
            counts[j] += confusion_matrix(labels[b], pred, labels=[0, 1])
            row["bank_" + f.__name__] = balanced_accuracy_score(labels[b], pred)
    for ax, name, m in zip(
        axes, ["Logistic regression", "Five nearest neighbors"], counts
    ):
        ax.imshow(m, cmap="Blues", vmin=0, vmax=150)
        ax.set(
            title=name,
            xlabel="Predicted",
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Solvent", "Bankrupt"],
            yticklabels=["Solvent", "Bankrupt"],
        )
        for (i, j), n in np.ndenumerate(m):
            ax.text(
                j,
                i,
                str(n),
                ha="center",
                va="center",
                color="white" if n > 75 else rust,
                fontsize=20,
                weight="bold",
            )
    axes[0].set_ylabel("Actual")
    render(fig, "errors.png")
    pd.DataFrame(rows).to_csv(OUT / "folds.csv", index=False, float_format="%.5f")
    print(counts)


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )
    analyze(*sys.argv[1:])
