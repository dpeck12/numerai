"""Offline test of partial neutralisation with synthetic neutralisers."""
import numpy as np
import pandas as pd
import pytest

from numerai_lab.neutralize import neutralize_by_date, neutralize_to_features


def make(n=800, dates=("2020-01-03", "2020-01-10"), seed=0):
    rng = np.random.default_rng(seed)
    frames, neut = [], []
    for d in dates:
        tick = [f"T{i}" for i in range(n)]
        n0 = rng.normal(size=n)
        n1 = rng.normal(size=n)
        pred = 0.8 * n0 + 0.2 * rng.normal(size=n)  # mostly exposure to neutraliser 0
        frames.append(pd.DataFrame({"numerai_ticker": tick, "date": d, "prediction": pred}))
        neut.append(pd.DataFrame({"numerai_ticker": tick, "date": d,
                                  "neutralizer_column_0": n0, "neutralizer_column_1": n1}))
    return pd.concat(frames, ignore_index=True), pd.concat(neut, ignore_index=True)


def exposure(df, neut, col):
    m = df.merge(neut, on=["numerai_ticker", "date"])
    return m.groupby("date").apply(lambda g: g[col].corr(g["neutralizer_column_0"])).abs().mean()


def test_full_neutralisation_removes_exposure_and_partial_reduces_it():
    df, neut = make()
    base = exposure(df, neut, "prediction")
    assert base > 0.9
    for p in (0.5, 1.0):
        df[f"n{p}"] = neutralize_by_date(df, "prediction", neut, p)
    half = exposure(df, neut, "n0.5")
    full = exposure(df, neut, "n1.0")
    assert full < 0.05
    assert full < half < base


def test_feature_neutralisation_matches_the_file_version_and_removes_exposure():
    df, neut = make()
    both = df.merge(neut, on=["numerai_ticker", "date"])
    cols = ["neutralizer_column_0", "neutralizer_column_1"]
    by_features = neutralize_to_features(both, "prediction", cols, 1.0)
    by_file = neutralize_by_date(both, "prediction", neut, 1.0)
    assert by_features.corr(by_file, method="spearman") == pytest.approx(1.0)
    both["n"] = by_features
    assert exposure(both[["numerai_ticker", "date", "n"]], neut, "n") < 0.05
    assert by_features.index.equals(both.index)


def test_feature_neutralisation_copes_with_missing_feature_values():
    df, neut = make(n=400)
    both = df.merge(neut, on=["numerai_ticker", "date"])
    both.loc[both.index[:30], "neutralizer_column_1"] = np.nan
    out = neutralize_to_features(
        both, "prediction", ["neutralizer_column_0", "neutralizer_column_1"], 1.0
    )
    assert out.notna().all() and out.between(0, 1).all()


def test_zero_proportion_keeps_the_ranking_and_missing_rows_become_nan():
    df, neut = make(n=300)
    neut = neut.iloc[10:]  # first 10 rows of the first date have no neutraliser data
    out = neutralize_by_date(df, "prediction", neut, 0.0)
    assert out.iloc[:10].isna().all()
    ok = df.iloc[10:300]
    assert out.iloc[10:300].corr(ok["prediction"], method="spearman") == pytest.approx(1.0)
    assert out.index.equals(df.index)
