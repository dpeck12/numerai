"""Score a built upload pickle on the dev validation dates (never the hold-out).

    python scripts/score_pickle.py --model models/classic_v1.pkl --name ship:classic_v1

Calls the pickled `predict` on validation rows exactly as Numerai would on live rows
(full frame, plain index), scores per date against `target`, and logs a row in
results/experiments.csv. Run it in the environment from requirements-upload.txt.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from numerai_lab import data  # noqa: E402
from numerai_lab.experiment import RESULTS_PATH, append_result, _git_commit  # noqa: E402
from numerai_lab.folds import make_split  # noqa: E402
from numerai_lab.scoring import per_date_contribution, per_date_corr, summarize  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--val-date-step", type=int, default=4)
    a = p.parse_args()

    start = time.time()
    predict = pd.read_pickle(a.model)
    feats = data.feature_set("all")
    val = data.load_validation(feats, ["target"], a.val_date_step)
    train_dates = pd.read_parquet(data.ensure("train.parquet"), columns=["date"])["date"].unique()
    split = make_split(train_dates, val["date"].unique())
    val = val[val["date"].isin(set(split.dev_dates))].reset_index(drop=True)  # dev only

    out = predict(val, pd.DataFrame(index=val.index))
    val["prediction"] = out["prediction"]
    val = val.merge(data.load_benchmark(), on=data.KEY_COLUMNS, how="left")

    row = {
        "time": time.strftime("%Y-%m-%d %H:%M"), "git_commit": _git_commit(), "name": a.name,
        "val_date_step": a.val_date_step, "rows_scored": len(val),
        **{f"corr_{k}": v for k, v in summarize(per_date_corr(val, "prediction")).items()},
        **{f"bmc_{k}": v for k, v in summarize(per_date_contribution(val, "prediction")).items()},
        "seconds": round(time.time() - start, 1),
    }
    append_result(row, RESULTS_PATH)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == "__main__":
    main()
