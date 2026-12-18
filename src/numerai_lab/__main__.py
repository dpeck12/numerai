"""Command line: `python run.py run|reference|results`."""
from __future__ import annotations

import argparse

import pandas as pd

from .experiment import RESULTS_PATH, Config, reference, run


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="numerai_lab")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="train one model and log its dev-validation scores")
    r.add_argument("--name", required=True)
    r.add_argument("--features", default="small", choices=["small", "medium", "all"])
    r.add_argument("--train-target", default="target")
    r.add_argument("--date-step", type=int, default=8)
    r.add_argument("--val-date-step", type=int, default=4)
    r.add_argument("--n-estimators", type=int, default=200)
    r.add_argument("--learning-rate", type=float, default=0.02)
    r.add_argument("--max-depth", type=int, default=5)
    r.add_argument("--colsample-bytree", type=float, default=0.1)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--n-seeds", type=int, default=1, help="models per target (different seeds), rank-averaged")
    r.add_argument("--neutralize", default="0", help="comma separated: a number = neutralise to Numerai's neutraliser file, "
                        "feat-small|medium|all:P = neutralise to those features, e.g. 0,1,feat-all:1")
    r.add_argument("--extra-models", default="", help="other model family to blend in: ridge or catboost")
    r.add_argument("--extra-weight", default="0", help="blend weights of the extra models, comma separated")
    r.add_argument("--ridge-alpha", type=float, default=1e5)
    r.add_argument("--cb-features", default="", choices=["", "small", "medium", "all"],
                   help="feature set for CatBoost (default: same as --features)")
    r.add_argument("--cb-iterations", type=int, default=500)
    r.add_argument("--cb-depth", type=int, default=6)
    r.add_argument("--cb-learning-rate", type=float, default=0.05)
    r.add_argument("--cb-rsm", type=float, default=0.1)
    r.add_argument("--extra-val-until", default="", help="also train on validation rows up to YYYY-MM-DD")
    r.add_argument("--score-after", default="", help="only score dev dates after YYYY-MM-DD")
    r.add_argument("--final", action="store_true", help="also score the hold-out (use once)")

    ref = sub.add_parser("reference", help="score Numerai's benchmark model on the dev dates")
    ref.add_argument("--val-date-step", type=int, default=4)
    ref.add_argument("--final", action="store_true", help="also score the benchmark on the hold-out")

    sub.add_parser("results", help="print the experiment log")

    a = p.parse_args(argv)
    if a.cmd == "run":
        cfg = Config(
            name=a.name, features=a.features, train_target=a.train_target,
            date_step=a.date_step, val_date_step=a.val_date_step,
            n_estimators=a.n_estimators, learning_rate=a.learning_rate,
            max_depth=a.max_depth, colsample_bytree=a.colsample_bytree,
            seed=a.seed, n_seeds=a.n_seeds, neutralize=a.neutralize,
            extra_models=a.extra_models, extra_weight=a.extra_weight, ridge_alpha=a.ridge_alpha,
            cb_features=a.cb_features, cb_iterations=a.cb_iterations, cb_depth=a.cb_depth,
            cb_learning_rate=a.cb_learning_rate, cb_rsm=a.cb_rsm,
            extra_val_until=a.extra_val_until, score_after=a.score_after, final=a.final,
        )
        for row in run(cfg):
            keep = ("name", "train_target", "neutralize", "extra_weight", "first_dev_date", "corr_mean",
                    "corr_sharpe", "corr_max_drawdown", "bmc_mean", "holdout_corr_mean", "seconds")
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k in keep})
    elif a.cmd == "reference":
        row = reference(a.val_date_step, final=a.final)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    else:
        if not RESULTS_PATH.exists():
            print("no results yet")
            return
        cols = ["name", "features", "neutralize", "date_step", "n_estimators",
                "corr_mean", "corr_sharpe", "corr_max_drawdown", "bmc_mean", "seconds"]
        df = pd.read_csv(RESULTS_PATH)
        print(df[[c for c in cols if c in df.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
