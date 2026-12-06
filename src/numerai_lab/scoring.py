"""Per-date scores and summary metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numerai_tools.scoring import correlation_contribution, numerai_corr


def per_date_corr(df: pd.DataFrame, pred: str, target: str = "target") -> pd.Series:
    """Numerai CORR of `pred` against `target`, one value per date."""
    out = {}
    for date, g in df.groupby("date", sort=True):
        g = g.dropna(subset=[pred, target])
        if len(g) > 1:
            out[date] = numerai_corr(g[[pred]], g[target]).iloc[0]
    return pd.Series(out, dtype="float64")


def per_date_contribution(
    df: pd.DataFrame, pred: str, benchmark: str = "benchmark", target: str = "target"
) -> pd.Series:
    """Contribution of `pred` over `benchmark` (stand-in for MMC), one value per date."""
    out = {}
    for date, g in df.groupby("date", sort=True):
        g = g.dropna(subset=[pred, benchmark, target])
        if len(g) > 1:
            out[date] = correlation_contribution(g[[pred]], g[benchmark], g[target]).iloc[0]
    return pd.Series(out, dtype="float64")


def max_drawdown(scores: pd.Series) -> float:
    """Largest peak-to-trough fall of the cumulative score."""
    cum = scores.cumsum()
    return float((cum.cummax() - cum).max())


def summarize(scores: pd.Series) -> dict[str, float]:
    """mean, std, sharpe (mean / std), max drawdown and number of dates."""
    if scores.empty:
        return {"mean": np.nan, "std": np.nan, "sharpe": np.nan, "max_drawdown": np.nan, "dates": 0}
    mean = float(scores.mean())
    std = float(scores.std(ddof=0))
    return {
        "mean": mean,
        "std": std,
        "sharpe": mean / std if std > 0 else np.nan,
        "max_drawdown": max_drawdown(scores),
        "dates": int(len(scores)),
    }
