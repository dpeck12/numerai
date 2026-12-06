"""Offline tests: synthetic data only, no downloads."""
import numpy as np
import pandas as pd
import pytest

from numerai_lab.data import thin_dates
from numerai_lab.experiment import append_result, parse_neutralize_spec, rank_blend, weighted_blend
from numerai_lab.folds import make_split
from numerai_lab.scoring import max_drawdown, per_date_contribution, per_date_corr, summarize


def weekly(start, n):
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(start, periods=n, freq="7D")]


# ---- folds ----

def test_embargo_dev_and_holdout_do_not_overlap():
    train = weekly("2010-01-01", 200)  # ends about 2013-10
    val = weekly("2013-10-08", 400)  # about 7.7 years
    s = make_split(train, val)
    assert set(s.dev_dates).isdisjoint(s.holdout_dates)
    assert set(s.dev_dates).isdisjoint(s.embargoed_dates)
    assert set(s.holdout_dates).isdisjoint(s.embargoed_dates)
    assert len(s.dev_dates) + len(s.holdout_dates) + len(s.embargoed_dates) == len(set(val))


def test_embargo_is_at_least_90_days_after_last_train_date():
    train = weekly("2010-01-01", 100)
    last_train = pd.to_datetime(max(train))
    s = make_split(train, weekly("2011-12-01", 300))
    earliest = pd.to_datetime(min(s.dev_dates))
    assert (earliest - last_train).days > 90


def test_holdout_is_the_last_two_years():
    val = weekly("2014-01-03", 500)
    s = make_split(weekly("2010-01-01", 100), val)
    span = (pd.to_datetime(max(s.holdout_dates)) - pd.to_datetime(min(s.holdout_dates))).days
    assert 700 <= span <= 730
    assert max(s.dev_dates) < min(s.holdout_dates)
    assert max(s.holdout_dates) == max(val)


def test_thin_dates_keeps_every_nth_date():
    df = pd.DataFrame({"date": np.repeat(weekly("2020-01-03", 12), 3), "x": 1})
    out = thin_dates(df, 4)
    assert out["date"].nunique() == 3
    assert thin_dates(df, 1) is df


# ---- scoring ----

def make_frame(n_dates=6, n_stocks=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in weekly("2020-01-03", n_dates):
        target = rng.integers(0, 5, n_stocks) / 4
        rows.append(pd.DataFrame({
            "date": d,
            "target": target,
            "good": target + rng.normal(0, 0.3, n_stocks),
            "noise": rng.normal(0, 1, n_stocks),
            "benchmark": rng.normal(0, 1, n_stocks),
        }))
    return pd.concat(rows, ignore_index=True)


def test_corr_is_high_for_informative_and_near_zero_for_noise():
    df = make_frame(n_dates=8, n_stocks=1500)
    good = per_date_corr(df, "good")
    noise = per_date_corr(df, "noise")
    assert len(good) == 8
    assert good.mean() > 0.5
    assert abs(noise.mean()) < 0.1


def test_corr_ignores_rows_with_missing_target():
    df = make_frame(n_dates=2, n_stocks=300)
    df.loc[df.index[:50], "target"] = np.nan
    assert len(per_date_corr(df, "good")) == 2


def test_contribution_positive_when_prediction_has_new_signal():
    df = make_frame(n_dates=8, n_stocks=1500)
    assert per_date_contribution(df, "good").mean() > 0.1


def test_max_drawdown_and_summary():
    s = pd.Series([0.1, 0.1, -0.05, -0.1, 0.2])
    assert max_drawdown(s) == pytest.approx(0.15)
    out = summarize(s)
    assert out["dates"] == 5
    assert out["mean"] == pytest.approx(0.05)
    assert out["sharpe"] == pytest.approx(0.05 / s.std(ddof=0))
    assert np.isnan(summarize(pd.Series(dtype=float))["mean"])


# ---- blending ----

def test_rank_blend_ranks_within_each_date_and_averages():
    dates = pd.Series(["a", "a", "a", "b", "b", "b"])
    p1 = pd.Series([1.0, 2.0, 3.0, 30.0, 20.0, 10.0])
    p2 = pd.Series([3.0, 2.0, 1.0, 100.0, 200.0, 300.0])  # opposite on date a, reversed on b
    out = rank_blend([p1, p2], dates)
    assert list(out[:3]) == pytest.approx([2 / 3, 2 / 3, 2 / 3])  # ranks cancel on date a
    assert rank_blend([p1], dates)[0] == pytest.approx(1 / 3)
    assert out.between(0, 1).all()


def test_rank_blend_is_unaffected_by_scale_of_each_model():
    dates = pd.Series(["a"] * 5)
    base = pd.Series([0.1, 0.5, 0.3, 0.9, 0.7])
    assert rank_blend([base, base * 1000], dates).equals(rank_blend([base, base], dates))


def test_weighted_blend():
    a = pd.Series([0.0, 0.5, 1.0])
    b = pd.Series([1.0, 0.5, 0.0])
    assert weighted_blend(a, b, 0).equals(a)
    assert list(weighted_blend(a, b, 0.25)) == pytest.approx([0.25, 0.5, 0.75])
    assert list(weighted_blend(a, b, 1.0)) == pytest.approx(list(b))


def test_parse_neutralize_spec():
    assert parse_neutralize_spec("0.5") == ("file", None, 0.5)
    assert parse_neutralize_spec(" 1 ") == ("file", None, 1.0)
    assert parse_neutralize_spec("feat-medium:0.75") == ("features", "medium", 0.75)
    for bad in ("feat-huge:1", "feat-all"):
        with pytest.raises(ValueError):
            parse_neutralize_spec(bad)


# ---- results log ----

def test_append_result_adds_rows_and_new_columns(tmp_path):
    path = tmp_path / "results" / "experiments.csv"
    append_result({"name": "a", "corr_mean": 0.01}, path)
    out = append_result({"name": "b", "corr_mean": 0.02, "holdout_corr_mean": 0.03}, path)
    assert list(out["name"]) == ["a", "b"]
    assert "holdout_corr_mean" in out.columns
    assert len(pd.read_csv(path)) == 2
