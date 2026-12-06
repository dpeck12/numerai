import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from numerai_lab.models import ChunkedRidge


def make(n=3000, p=8, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.integers(0, 5, (n, p)).astype("float64"), columns=[f"feature_{i}" for i in range(p)])
    y = x["feature_0"] * 0.3 - x["feature_1"] * 0.2 + rng.normal(0, 0.5, n)
    return x, y


def test_matches_sklearn_ridge_regardless_of_chunk_size():
    x, y = make()
    ref = Ridge(alpha=50.0).fit(x, y)
    for chunk in (7, 500, 10_000):
        m = ChunkedRidge(alpha=50.0, chunk=chunk).fit(x, y)
        assert m.coef_ == pytest.approx(ref.coef_, rel=1e-6, abs=1e-8)
        assert m.intercept_ == pytest.approx(ref.intercept_, rel=1e-6, abs=1e-8)
        assert m.predict(x) == pytest.approx(ref.predict(x), abs=1e-8)


def test_missing_values_are_filled_with_the_middle_bin_and_column_order_is_free():
    x, y = make()
    m = ChunkedRidge(alpha=10.0).fit(x, y)
    x2 = x.copy()
    x2.iloc[:20, 3] = np.nan
    filled = x.copy()
    filled.iloc[:20, 3] = 2.0
    assert m.predict(x2) == pytest.approx(m.predict(filled))
    assert m.predict(x[x.columns[::-1]]) == pytest.approx(m.predict(x))


def test_learns_the_signal():
    x, y = make()
    pred = ChunkedRidge(alpha=10.0).fit(x, y).predict(x)
    assert np.corrcoef(pred, y)[0, 1] > 0.5
