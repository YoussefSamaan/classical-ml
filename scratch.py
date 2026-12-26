"""Fit three models directly with NumPy. Reuse the benchmark's grouped folds."""

import sys

import numpy as np
import pandas as pd
from tabular import bankruptcy_splits, energy_splits


def linear(x, y, test):
    # A column of ones lets the intercept move independently of the features.
    a = np.column_stack((np.ones(len(x)), x))
    weights = np.linalg.lstsq(a, y, rcond=None)[0]
    return weights[0] + test @ weights[1:]


def logistic(x, y, test, steps=1000):
    a = np.column_stack((np.ones(len(x)), x))
    w = np.zeros(a.shape[1])
    for _ in range(steps):
        # For binary cross entropy the derivative wrt each logit is p - y.
        p = 1 / (1 + np.exp(-np.clip(a @ w, -50, 50)))
        w -= 0.2 * (a.T @ (p - y)) / len(y)
    return w[0] + test @ w[1:] >= 0


def knn(x, y, test, k=5):
    # Squaring preserves distance order. Average labels for a vote or a prediction.
    if not 1 <= k <= len(x):
        raise ValueError("Invalid neighborhood size")
    return np.array(
        [
            y[np.argsort(((x - row) ** 2).sum(1), kind="stable")[:k]].mean()
            for row in test
        ]
    )


def run(excel, csv):
    frame = pd.read_excel(excel).dropna(subset=["Y1"])
    x = frame[[f"X{i}" for i in range(1, 9)]].to_numpy(float)
    y = frame.Y1.to_numpy()
    scores = []
    for a, b in energy_splits(frame):
        # Scale with training statistics only so large units don't dominate KNN.
        z = (x - x[a].mean(0)) / x[a].std(0).clip(1e-9)
        scores.append([abs(f(z[a], y[a], z[b]) - y[b]).mean() for f in (linear, knn)])
    print("MAE linear / KNN", np.mean(scores, 0))
    data = pd.read_csv(csv, header=None)
    features = data.iloc[:, :6]
    y = pd.factorize(data.iloc[:, 6])[0]
    scores = []
    for a, b in bankruptcy_splits(features, y):
        # Unseen categories map to all zeros within their feature block.
        train = pd.get_dummies(features.iloc[a], dtype=float)
        test = pd.get_dummies(features.iloc[b], dtype=float).reindex(
            columns=train.columns, fill_value=0
        )
        fold = []
        for f in (logistic, knn):
            pred = f(train.to_numpy(), y[a], test.to_numpy()) >= 0.5
            fold.append(np.mean([np.mean(pred[y[b] == c] == c) for c in (0, 1)]))
        scores.append(fold)
    print("Balanced accuracy logistic / KNN", np.mean(scores, 0))


if __name__ == "__main__":
    run(*sys.argv[1:])
