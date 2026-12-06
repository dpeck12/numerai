"""Format and check a Numerai Signals submission.

Signals takes an uploaded file with a ticker column and a `signal` column strictly
between 0 and 1, at least 100 valid live tickers, and no repeated ticker (Numerai docs,
checked 6 Dec 2026). Uploading needs your own API key and secret, which never go in
this repo; see docs/SIGNALS.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TICKER = "numerai_ticker"
MIN_TICKERS = 100


def to_signals_submission(tickers: pd.Series, predictions: pd.Series) -> pd.DataFrame:
    """Turn raw predictions into a Signals file: rank them and map into (0, 1)."""
    df = pd.DataFrame({TICKER: tickers.to_numpy(), "x": predictions.to_numpy()})
    df = df.dropna()
    n = len(df)
    df["signal"] = (df["x"].rank(method="average") - 0.5) / n  # strictly inside (0, 1)
    return df[[TICKER, "signal"]].reset_index(drop=True)


def check_submission(df: pd.DataFrame, live_tickers=None) -> list[str]:
    """Return a list of problems (empty means the file looks valid)."""
    problems = []
    if TICKER not in df or "signal" not in df:
        return [f"needs columns {TICKER} and signal"]
    if df[TICKER].duplicated().any():
        problems.append("a ticker appears more than once")
    s = df["signal"]
    if not np.isfinite(s).all():
        problems.append("signal has NaN or infinite values")
    elif not ((s > 0) & (s < 1)).all():
        problems.append("signal must be strictly between 0 and 1")
    valid = df[TICKER] if live_tickers is None else df[TICKER][df[TICKER].isin(set(live_tickers))]
    if valid.nunique() < MIN_TICKERS:
        problems.append(f"fewer than {MIN_TICKERS} valid tickers")
    return problems
