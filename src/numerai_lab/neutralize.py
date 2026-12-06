"""Partial neutralisation of predictions to Numerai's neutraliser matrix."""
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


def neutralize_by_date(
    df: pd.DataFrame, pred: str, neutralizers: pd.DataFrame, proportion: float
) -> pd.Series:
    """Return `pred` with `proportion` of its exposure to the neutralisers removed.

    Per date: rank and gaussianise, subtract the least-squares projection onto the
    neutraliser columns (scaled by `proportion`), then rank to 0-1 again. Rows with
    no neutraliser data get NaN. The result is aligned to `df.index`.
    """
    cols = [c for c in neutralizers.columns if c not in KEYS]
    m = df[KEYS + [pred]].reset_index().merge(neutralizers, on=KEYS, how="inner")
    m = m.dropna(subset=[pred] + cols)
    out = pd.Series(np.nan, index=df.index, dtype="float64")
    for _, g in m.groupby("date", sort=False):
        if len(g) < 2:
            continue
        ranks = g[pred].rank(method="average")
        gauss = pd.DataFrame(
            {pred: norm.ppf((ranks.to_numpy() - 0.5) / len(g))}, index=g.index
        )
        neut = neutralize(gauss, g[cols].astype("float64"), proportion)[pred]
        out.loc[g["index"].to_numpy()] = neut.rank(pct=True).to_numpy()
    return out
