"""Build the Classic model-upload pickle.

    python build_upload.py --out models/classic_v1.pkl

Trains LightGBM models on the v6.0 train file, then pickles a `predict` function that
(1) rank-averages the models, (2) neutralises to the `medium` features, and (3) returns
a `prediction` column in [0, 1] on the same index as the live rows.

The pickle must run on Numerai's runtime, which does not have this repo. So `predict`
and everything it calls live in this file and are pickled by value, and they use only
numpy, pandas and scipy. Build it in an environment with the same library versions as
the runtime (requirements-upload.txt) so unpickling matches.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


def _neutralize_rank(pred: np.ndarray, x: np.ndarray, proportion: float) -> np.ndarray:
    """Gaussian-rank `pred`, subtract `proportion` of its least-squares projection onto the
    columns of `x` (plus an intercept), then rank to 0-1. Same maths as
    numerai_lab.neutralize.neutralize_to_features, repeated here so the pickle is self-contained."""
    ranks = pd.Series(pred).rank(method="average").to_numpy()
    gauss = norm.ppf((ranks - 0.5) / len(pred))
    xa = np.hstack([x, np.ones((len(x), 1))])
    beta = np.linalg.lstsq(xa, gauss, rcond=1e-6)[0]
    neutral = gauss - proportion * xa.dot(beta)
    return pd.Series(neutral).rank(pct=True).to_numpy()


def make_predict(models, feature_cols, neutralizer_cols, proportion=1.0):
    """Return the `predict(live_features, live_benchmark_models)` function to pickle."""
    models = list(models)
    feature_cols = list(feature_cols)
    neutralizer_cols = list(neutralizer_cols)

    def predict(live_features: pd.DataFrame, live_benchmark_models: pd.DataFrame) -> pd.DataFrame:
        idx = live_features.index
        dates = live_features["date"] if "date" in live_features else pd.Series("live", index=idx)
        x = live_features[feature_cols]
        ranked = [
            pd.Series(m.predict(x), index=idx).groupby(dates).rank(pct=True) for m in models
        ]
        blend = pd.concat(ranked, axis=1).mean(axis=1)

        out = pd.Series(np.nan, index=idx, dtype="float64")
        for _, rows in live_features.groupby(dates).groups.items():
            if len(rows) < 2:
                out.loc[rows] = 0.5
                continue
            neut = live_features.loc[rows, neutralizer_cols].astype("float64").fillna(2).to_numpy()
            out.loc[rows] = _neutralize_rank(blend.loc[rows].to_numpy(), neut, proportion)
        if out.isna().any() or not out.between(0, 1).all():
            raise ValueError("predictions must be present and between 0 and 1")
        return pd.DataFrame({"prediction": out}, index=idx)

    return predict


def train_models(feature_set, date_step, n_estimators, learning_rate, max_depth,
                 colsample_bytree, n_seeds, seed, target):
    import lightgbm as lgb

    from numerai_lab import data

    feats = data.feature_set(feature_set)
    train = data.load_train(feats, [target], date_step)
    models = []
    for k in range(n_seeds):
        m = lgb.LGBMRegressor(
            n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
            num_leaves=2**max_depth - 1, colsample_bytree=colsample_bytree,
            random_state=seed + k, n_jobs=-1, verbose=-1,
        )
        m.fit(train[feats], train[target])
        m.set_params(n_jobs=1)  # the upload runtime has one CPU
        models.append(m)
    return models, feats, len(train)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="models/classic_v1.pkl")
    p.add_argument("--features", default="all", choices=["small", "medium", "all"])
    p.add_argument("--date-step", type=int, default=4)
    p.add_argument("--n-estimators", type=int, default=600)
    p.add_argument("--learning-rate", type=float, default=0.02)
    p.add_argument("--max-depth", type=int, default=5)
    p.add_argument("--colsample-bytree", type=float, default=0.1)
    p.add_argument("--n-seeds", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--target", default="target")
    p.add_argument("--neutralize-to", default="medium", choices=["small", "medium", "all"])
    p.add_argument("--proportion", type=float, default=1.0)
    a = p.parse_args()

    sys.path.insert(0, str(Path(__file__).parent / "src"))
    import cloudpickle
    from numerai_lab import data

    cloudpickle.register_pickle_by_value(sys.modules[__name__])  # also when imported by tests

    start = time.time()
    models, feats, n_rows = train_models(
        a.features, a.date_step, a.n_estimators, a.learning_rate, a.max_depth,
        a.colsample_bytree, a.n_seeds, a.seed, a.target,
    )
    predict = make_predict(models, feats, data.feature_set(a.neutralize_to), a.proportion)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(cloudpickle.dumps(predict))

    import lightgbm
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except Exception:
        commit = ""
    meta = {
        "pickle": out.name, "size_mb": round(out.stat().st_size / 1e6, 1),
        "git_commit": commit, "python": platform.python_version(),
        "lightgbm": lightgbm.__version__, "pandas": pd.__version__, "numpy": np.__version__,
        "cloudpickle": cloudpickle.__version__,
        "features": a.features, "n_features": len(feats), "date_step": a.date_step,
        "train_rows": n_rows, "n_estimators": a.n_estimators, "learning_rate": a.learning_rate,
        "max_depth": a.max_depth, "colsample_bytree": a.colsample_bytree,
        "n_seeds": a.n_seeds, "seed": a.seed, "target": a.target,
        "neutralize_to": a.neutralize_to, "proportion": a.proportion,
        "build_seconds": round(time.time() - start),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
