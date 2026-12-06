"""Tests for the upload pickle's predict function (tiny synthetic models, no downloads)."""
import subprocess
import sys

import cloudpickle
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

import build_upload
from numerai_lab.neutralize import neutralize_to_features

FEATS = [f"feature_f{i}" for i in range(12)]
NEUT = FEATS[:6]


def make_live(n=400, seed=0, date="2026-12-04"):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.integers(0, 5, (n, len(FEATS))).astype("float64"), columns=FEATS)
    df.insert(0, "date", date)
    df.insert(0, "numerai_ticker", [f"{i:06d} XX" for i in range(n)])
    df.insert(2, "feature_country", "XX")
    df.index = pd.RangeIndex(100, 100 + n)  # not starting at 0, like a real slice
    return df


def make_models(n_models=2):
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.integers(0, 5, (1500, len(FEATS))), columns=FEATS)
    y = x[FEATS[0]] / 4 + rng.normal(0, 0.3, 1500)
    return [
        lgb.LGBMRegressor(n_estimators=20, random_state=k, n_jobs=1, verbose=-1).fit(x, y)
        for k in range(n_models)
    ]


def test_predict_returns_valid_frame_on_the_input_index():
    live = make_live()
    predict = build_upload.make_predict(make_models(), FEATS, NEUT)
    out = predict(live, pd.DataFrame(index=live.index))
    assert list(out.columns) == ["prediction"]
    assert out.index.equals(live.index)
    assert out["prediction"].notna().all() and out["prediction"].between(0, 1).all()
    assert out.index.is_unique


def test_predict_handles_missing_feature_values():
    live = make_live()
    live.loc[live.index[:25], FEATS[1]] = np.nan  # a neutraliser column
    live.loc[live.index[10:40], FEATS[8]] = np.nan  # a model-only column (LightGBM handles NaN)
    out = build_upload.make_predict(make_models(), FEATS, NEUT)(live, pd.DataFrame())
    assert out["prediction"].notna().all()


def test_predict_matches_the_harness_neutralisation():
    live = make_live()
    models = make_models()
    out = build_upload.make_predict(models, FEATS, NEUT, 1.0)(live, pd.DataFrame())
    ranked = [pd.Series(m.predict(live[FEATS]), index=live.index).rank(pct=True) for m in models]
    frame = live[["date"] + NEUT].copy()
    frame["prediction"] = pd.concat(ranked, axis=1).mean(axis=1)
    expected = neutralize_to_features(frame, "prediction", NEUT, 1.0)
    assert out["prediction"].corr(expected, method="spearman") == pytest.approx(1.0)


def test_predict_removes_exposure_to_the_neutraliser_features():
    live = make_live(n=1500)
    models = make_models()
    raw = build_upload.make_predict(models, FEATS, NEUT, 0.0)(live, pd.DataFrame())["prediction"]
    neut = build_upload.make_predict(models, FEATS, NEUT, 1.0)(live, pd.DataFrame())["prediction"]
    exposure = lambda p: max(abs(p.corr(live[c])) for c in NEUT)  # noqa: E731
    # The linear exposure is removed exactly before the final rank to 0-1; that last,
    # non-linear step puts a little back (here the raw blend is 98% one feature, an extreme case).
    assert exposure(raw) > 0.9
    assert exposure(neut) < 0.25
    assert exposure(neut) < exposure(raw) / 4


def test_pickle_runs_without_this_repo_on_the_path(tmp_path):
    """Pickle by value, then load it in a fresh interpreter that cannot import build_upload."""
    cloudpickle.register_pickle_by_value(build_upload)
    predict = build_upload.make_predict(make_models(), FEATS, NEUT)
    pkl = tmp_path / "m.pkl"
    pkl.write_bytes(cloudpickle.dumps(predict))
    live = make_live()
    live.to_parquet(tmp_path / "live.parquet")
    code = (
        "import pandas as pd, sys\n"
        f"m = pd.read_pickle(r'{pkl}')\n"
        f"live = pd.read_parquet(r'{tmp_path / 'live.parquet'}')\n"
        "out = m(live, pd.DataFrame(index=live.index))\n"
        "assert 'build_upload' not in sys.modules\n"
        "print(len(out), float(out['prediction'].min()), float(out['prediction'].max()))\n"
    )
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split()[0] == "400"
