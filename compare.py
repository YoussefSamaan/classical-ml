"""Paired predictions on the same grouped folds as scratch.py."""

import csv
import sys

import numpy as np
import pandas as pd
import torch
from scratch import knn, linear, logistic
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from tabular import bankruptcy_splits, energy_splits


def torch_logistic(x, y, test):
    model = torch.nn.Linear(x.shape[1], 1, dtype=torch.float64)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    for _ in range(1000):
        optimizer.zero_grad()
        logits = model(torch.from_numpy(x)).flatten()
        torch.nn.functional.binary_cross_entropy_with_logits(
            logits, torch.tensor(y, dtype=torch.float64)
        ).backward()
        optimizer.step()
    return model(torch.from_numpy(test)).detach().numpy().ravel() >= 0


def compare(writer, task, fold, x, y, t, truth):
    energy = task == "energy"
    metric = mean_absolute_error if energy else balanced_accuracy_score

    def record(model, a, b):
        writer.writerow(
            [
                task,
                fold,
                model,
                len(t),
                metric(truth, a),
                metric(truth, b),
                (~np.isclose(a, b, atol=1e-8, rtol=0)).sum(),
            ]
        )

    if energy:
        record("OLS", linear(x, y, t), LinearRegression().fit(x, y).predict(t))
    else:
        a = logistic(x, y, t)
        record("logistic-torch", a, torch_logistic(x, y, t))
        record(
            "logistic-lbfgs",
            a,
            LogisticRegression(alpha=0.0, max_iter=1000).fit(x, y).predict(t),
        )
    estimator = KNeighborsRegressor if energy else KNeighborsClassifier
    a = knn(x, y, t)
    if not energy:
        a = a >= 0.5
    native = estimator(n_neighbors=5, algorithm="brute").fit(x, y).predict(t)
    record("KNN", a, native)
    # Encode stable training-row tie breaks as unique ranks. Uniform KNN
    # only needs ordering, so ranks have the same effect as sorted distances.
    distances = np.array([((x - row) ** 2).sum(1) for row in t])
    ordered = np.sort(distances, axis=1)
    changed = ~np.isclose(a, native, atol=1e-8, rtol=0)
    assert np.allclose(ordered[changed, 4], ordered[changed, 5], rtol=1e-10, atol=1e-12)
    ranks = distances.argsort(axis=1, kind="stable").argsort(axis=1)
    ref = estimator(n_neighbors=5, metric="precomputed", algorithm="brute")
    # The training distance matrix is required for precomputed queries.
    from sklearn.metrics.pairwise import euclidean_distances

    ref.fit(euclidean_distances(x), y)
    record("KNN-stable", a, ref.predict(ranks))


def run(excel, source, writer):
    frame = pd.read_excel(excel).dropna(subset=["Y1"])
    x = frame[[f"X{i}" for i in range(1, 9)]].to_numpy(float)
    y = frame.Y1.to_numpy()
    for i, (a, b) in enumerate(energy_splits(frame), 1):
        z = (x - x[a].mean(0)) / x[a].std(0).clip(1e-9)
        compare(writer, "energy", i, z[a], y[a], z[b], y[b])
    data = pd.read_csv(source, header=None)
    features = data.iloc[:, :6]
    y = pd.factorize(data.iloc[:, 6])[0]
    for i, (a, b) in enumerate(bankruptcy_splits(features, y), 1):
        train = pd.get_dummies(features.iloc[a], dtype=float)
        test = pd.get_dummies(features.iloc[b], dtype=float).reindex(
            columns=train.columns, fill_value=0
        )
        compare(writer, "bankruptcy", i, train.to_numpy(), y[a], test.to_numpy(), y[b])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with open("results/comparison.csv", "w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            ["task", "fold", "model", "n", "scratch", "library", "disagreements"]
        )
        run(*sys.argv[1:], writer)
