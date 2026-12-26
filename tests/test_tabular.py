import pandas as pd
from tabular import bankruptcy_splits, energy_splits


def test_groups():
    x = pd.DataFrame({"X1": list(range(30)) * 2})
    y = x.X1 % 2
    for folds in (energy_splits(x), bankruptcy_splits(x, y)):
        assert len(folds) == 5
        for train, test in folds:
            assert set(x.X1.iloc[train]).isdisjoint(x.X1.iloc[test])
