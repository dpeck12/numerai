"""run() end to end on small synthetic data (no downloads).

Guards against a real bug: after the benchmark merge `val` gets a new row index, and model
outputs kept as separate Series lined up with the wrong rows, so scores collapsed to ~0.
The validation rows here are shuffled so the index is not already in order.
"""
import numpy as np
import pandas as pd
import pytest

from numerai_lab import data
from numerai_lab.experiment import Config, run

FEATS = [f"feature_f{i}" for i in range(6)]
KEYS = ["numerai_ticker", "date"]


def weekly(start, n):
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(start, periods=n, freq="7D")]


def make_frame(dates, targets, seed, n_stocks=120):
    rng = np.random.default_rng(seed)
    rows = []
    for d in dates:
        x = rng.integers(0, 5, (n_stocks, len(FEATS)))
        signal = x[:, 0] / 4 + 0.5 * x[:, 1] / 4
        df = pd.DataFrame(x, columns=FEATS)
        df.insert(0, "date", d)
        df.insert(0, "numerai_ticker", [f"{i:05d} XX" for i in range(n_stocks)])
        noisy = signal + rng.normal(0, 0.6, n_stocks)
        for t in targets:
            df[t] = noisy
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def fake_data(monkeypatch):
    train_dates = weekly("2005-01-07", 260)  # to about 2009-12
    val_dates = weekly("2010-03-05", 420)  # to about 2018-03; the last 730 days are the hold-out
    benchmark = make_frame(val_dates, [], seed=9)[KEYS].assign(
        benchmark=np.random.default_rng(3).normal(size=420 * 120)
    )

    def load_train(features, targets, date_step=1):
        return make_frame(train_dates, targets, seed=1)

    def load_validation(features, targets, date_step=1):
        df = make_frame(val_dates, targets, seed=2)
        return df.sample(frac=1.0, random_state=5)  # shuffled: index is out of order

    monkeypatch.setattr(data, "feature_set", lambda name: list(FEATS))
    monkeypatch.setattr(data, "load_train", load_train)
    monkeypatch.setattr(data, "load_validation", load_validation)
    monkeypatch.setattr(data, "load_benchmark", lambda: benchmark)
    return val_dates


def base_cfg(**kw):
    kw = {"name": "t", "n_estimators": 40, "n_seeds": 2, "date_step": 1, "val_date_step": 1, **kw}
    return Config(**kw)


def test_scores_are_not_scrambled_by_the_index(fake_data, tmp_path):
    rows = run(base_cfg(), tmp_path / "r.csv")
    assert len(rows) == 1
    assert rows[0]["corr_mean"] > 0.15  # the data has a clear signal; the bug gave about 0
    assert rows[0]["corr_dates"] > 100


def test_ridge_blend_weights_all_keep_alignment(fake_data, tmp_path):
    cfg = base_cfg(extra_models="ridge", extra_weight="0,0.5,1", ridge_alpha=10.0)
    rows = run(cfg, tmp_path / "r.csv")
    assert [r["extra_weight"] for r in rows] == [0.0, 0.5, 1.0]
    assert all(r["corr_mean"] > 0.15 for r in rows)  # trees alone, a blend, and ridge alone


def test_neutralising_to_features_still_scores_sensibly(fake_data, tmp_path):
    rows = run(base_cfg(neutralize="0,feat-small:0.5"), tmp_path / "r.csv")
    assert rows[0]["corr_mean"] > 0.15
    assert rows[1]["corr_mean"] > 0.0  # partial neutralisation removes some signal here, not all


def test_validation_years_in_training_respect_the_embargo(fake_data, tmp_path):
    plain = run(base_cfg(), tmp_path / "a.csv")[0]
    extra = run(base_cfg(extra_val_until="2011-12-30"), tmp_path / "b.csv")[0]
    assert extra["train_rows"] > plain["train_rows"]
    assert pd.Timestamp(extra["first_dev_date"]) > pd.Timestamp("2011-12-30") + pd.Timedelta(days=90)
    assert extra["corr_mean"] > 0.15


def test_validation_years_cannot_reach_the_holdout(fake_data, tmp_path):
    holdout_start = pd.Timestamp(fake_data[-1]) - pd.Timedelta(days=730)
    for until in (fake_data[-1], holdout_start.strftime("%Y-%m-%d")):  # the very end, and the boundary
        with pytest.raises(ValueError, match="hold-out"):
            run(base_cfg(extra_val_until=until), tmp_path / "c.csv")
    # far enough before the hold-out that dev dates remain after the 90 day embargo: allowed
    allowed = (holdout_start - pd.Timedelta(days=300)).strftime("%Y-%m-%d")
    row = run(base_cfg(extra_val_until=allowed), tmp_path / "c.csv")[0]
    assert row["corr_dates"] > 10 and row["corr_mean"] > 0.15


def test_extra_weight_without_extra_models_is_rejected(fake_data, tmp_path):
    with pytest.raises(ValueError, match="extra-models"):
        run(base_cfg(extra_weight="0.5"), tmp_path / "d.csv")


def test_catboost_blend_weights_keep_alignment(fake_data, tmp_path):
    cfg = base_cfg(extra_models="catboost", extra_weight="0,0.5,1", cb_iterations=60, cb_depth=4, cb_rsm=1.0)
    rows = run(cfg, tmp_path / "r.csv")
    assert [r["extra_weight"] for r in rows] == [0.0, 0.5, 1.0]
    assert all(r["corr_mean"] > 0.15 for r in rows)  # trees alone, a blend, and catboost alone


def test_catboost_can_use_its_own_feature_set(fake_data, tmp_path, monkeypatch):
    sets = {"small": FEATS[:3], "medium": FEATS[:5], "all": FEATS}
    monkeypatch.setattr(data, "feature_set", lambda name: list(sets[name]))
    cfg = base_cfg(features="small", extra_models="catboost", extra_weight="0.5", cb_features="all",
                   cb_iterations=40, cb_depth=3, cb_rsm=1.0)
    assert run(cfg, tmp_path / "r.csv")[0]["corr_mean"] > 0.1


def test_unknown_extra_model_is_rejected(fake_data, tmp_path):
    with pytest.raises(ValueError, match="catboost"):
        run(base_cfg(extra_models="xgboost", extra_weight="0.5"), tmp_path / "r.csv")
