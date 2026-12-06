"""A small linear model that is cheap to train and different from the tree models."""
from __future__ import annotations

import numpy as np
import pandas as pd


class ChunkedRidge:
    """Ridge regression solved from chunked normal equations.

    Features are Numerai's small integer bins, so the data is read in chunks and only the
    p x p matrix X'X is kept: memory stays at one chunk plus about 10 MB for 1,039 features,
    however many rows there are. Missing values are filled with `fill` (2 = the middle bin).
    Pure numpy at predict time, so a pickled instance runs anywhere numpy does.
    """

    def __init__(self, alpha: float = 1e5, fill: float = 2.0, chunk: int = 50_000):
        self.alpha = alpha
        self.fill = fill
        self.chunk = chunk

    def _block(self, x: pd.DataFrame, start: int) -> np.ndarray:
        block = x.iloc[start : start + self.chunk].to_numpy(dtype="float64")
        return np.nan_to_num(block, nan=self.fill)

    def fit(self, x: pd.DataFrame, y) -> "ChunkedRidge":
        y = np.asarray(y, dtype="float64")
        p = x.shape[1]
        xtx = np.zeros((p, p))
        xty = np.zeros(p)
        sx = np.zeros(p)
        for start in range(0, len(x), self.chunk):
            xb = self._block(x, start)
            yb = y[start : start + self.chunk]
            xtx += xb.T @ xb
            xty += xb.T @ yb
            sx += xb.sum(axis=0)
        n = len(x)
        mean_x = sx / n
        mean_y = y.mean()
        cov = xtx - n * np.outer(mean_x, mean_x)
        cxy = xty - n * mean_x * mean_y
        self.coef_ = np.linalg.solve(cov + self.alpha * np.eye(p), cxy)
        self.intercept_ = float(mean_y - mean_x @ self.coef_)
        self.columns_ = list(x.columns)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        x = x[self.columns_]
        out = np.empty(len(x))
        for start in range(0, len(x), self.chunk):
            out[start : start + self.chunk] = self._block(x, start) @ self.coef_ + self.intercept_
        return out
