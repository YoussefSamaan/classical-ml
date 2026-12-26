import numpy as np
from scratch import knn, linear, logistic


def test_models():
    x = np.arange(-3.0, 4.0)[:, None]
    y = x[:, 0]
    assert np.allclose(linear(x, 2 * y + 1, x), 2 * y + 1)
    assert np.allclose(knn(x, y, x, 1), y)
    assert logistic(x, y > 0, x[[0, -1]]).tolist() == [False, True]
