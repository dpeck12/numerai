"""Partial neutralisation of predictions, to Numerai's neutraliser matrix or to features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numerai_tools.scoring import neutralize
from scipy.stats import norm

from . import data

KEYS = data.KEY_COLUMNS


def load_neutralizers(dates) -> pd.DataFrame:
    """Rows of validation_neutralizer.parquet for the given dates only (the file is 4.7 GB)."""
    table = pq.read_table(
        data.ensure("validation_neutralizer.parquet"),
        filters=[("date", "in", sorted(set(dates)))],
    )
    df = table.to_pandas()
    cols = [c for c in df.columns if c.startswith("neutralizer_column_")]
    return df[KEYS + cols]


def _neutralize_one_date(pred: pd.Series, x: pd.DataFrame, proportion: float) -> np.ndarray:
    """Rank and gaussianise `pred`, remove `proportion` of its projection onto `x`,
    then rank to 0-1 again. `pred` and `x` share one date and one index."""
    ranks = pred.rank(method="average")
    gauss = pd.DataFrame({"p": norm.ppf((ranks.to_numpy() - 0.5) / len(pred))}, index=pred.index)
    neut = neutralize(gauss, x.astype("float64"), proportion)["p"]
    return neut.rank(pct=True).to_numpy()


def neutralize_by_date(
    df: pd.DataFrame, pred: str, neutralizers: pd.DataFrame, proportion: float
) -> pd.Series:
    """Return `pred` with `proportion` of its exposure to the neutralisers removed.

    The neutralisers come from Numerai's neutraliser file, matched on ticker and date.
    Rows with no neutraliser data get NaN. The result is aligned to `df.index`.
    """
    cols = [c for c in neutralizers.columns if c not in KEYS]
    m = df[KEYS + [pred]].reset_index().merge(neutralizers, on=KEYS, how="inner")
    m = m.dropna(subset=[pred] + cols)
    out = pd.Series(np.nan, index=df.index, dtype="float64")
    for _, g in m.groupby("date", sort=False):
        if len(g) < 2:
            continue
        out.loc[g["index"].to_numpy()] = _neutralize_one_date(g[pred], g[cols], proportion)
    return out


def neutralize_to_features(
    df: pd.DataFrame, pred: str, feature_cols: list[str], proportion: float
) -> pd.Series:
    """Same as `neutralize_by_date`, but the neutralisers are feature columns of `df` itself.

    This needs nothing beyond the live features, so it can run inside an uploaded
    `predict(live_features, live_benchmark_models)` function. A few factor features
    have missing values (17 of the 1,039 in validation); they are filled with 2, the
    middle bin and the value Numerai uses for missing data elsewhere.
    """
    out = pd.Series(np.nan, index=df.index, dtype="float64")
    for _, g in df[["date", pred] + feature_cols].dropna(subset=[pred]).groupby("date", sort=False):
        if len(g) < 2:
            continue
        out.loc[g.index] = _neutralize_one_date(g[pred], g[feature_cols].fillna(2), proportion)
    return out
