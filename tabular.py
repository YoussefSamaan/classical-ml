"""Two distinct supervised learning tasks on UCI datasets."""

import argparse

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def energy_splits(frame):
    # Glazing and orientation variants of a building must stay together.
    return list(GroupKFold(5).split(frame, groups=frame["X1"]))


def energy(frame):
    x = frame[[f"X{i}" for i in range(1, 9)]]
    y = frame["Y1"]
    folds = energy_splits(frame)
    for estimator in (DummyRegressor(), LinearRegression(), KNeighborsRegressor()):
        scores = -cross_val_score(
            make_pipeline(StandardScaler(), estimator),
            x,
            y,
            cv=folds,
            scoring="neg_mean_absolute_error",
            error_score="raise",
        )
        print(
            "Heating load", type(estimator).__name__, "MAE", round(np.mean(scores), 4)
        )


def bankruptcy_splits(x, y):
    groups = pd.factorize(pd.MultiIndex.from_frame(x))[0]
    return list(
        StratifiedGroupKFold(5, shuffle=True, random_state=42).split(x, y, groups)
    )


def bankruptcy(frame):
    x, y = frame.iloc[:, :6], frame.iloc[:, 6]
    folds = bankruptcy_splits(x, y)
    for estimator in (DummyClassifier(), LogisticRegression(), KNeighborsClassifier()):
        scores = cross_val_score(
            make_pipeline(OneHotEncoder(handle_unknown="ignore"), estimator),
            x,
            y,
            cv=folds,
            scoring="balanced_accuracy",
            error_score="raise",
        )
        print(
            "Bankruptcy",
            type(estimator).__name__,
            "balanced accuracy",
            round(np.mean(scores), 4),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("xlsx")
    parser.add_argument("csv")
    args = parser.parse_args()
    energy(pd.read_excel(args.xlsx).dropna(subset=["Y1"]))
    bankruptcy(pd.read_csv(args.csv, header=None))
