"""Run one experiment: train, score on dev validation dates, log one row."""
from __future__ import annotations

import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import data
from .folds import make_split
from .scoring import per_date_contribution, per_date_corr, summarize

RESULTS_PATH = Path("results") / "experiments.csv"


@dataclass
class Config:
    name: str
    features: str = "small"  # small, medium or all
    train_target: str = "target"  # scoring always uses "target"
    date_step: int = 8  # train on every Nth weekly date
    val_date_step: int = 4  # score on every Nth weekly date
    n_estimators: int = 200
    learning_rate: float = 0.02
    max_depth: int = 5
    colsample_bytree: float = 0.1
    seed: int = 1
    n_seeds: int = 1  # models per target, seeds seed .. seed+n_seeds-1, rank-averaged
    neutralize: str = "0"  # proportions to neutralise by, comma separated, e.g. "0,0.25,0.5"
    final: bool = False  # also score the hold-out; use once, for a model you intend to ship


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return ""


def append_result(row: dict, path: Path = RESULTS_PATH) -> pd.DataFrame:
    """Append one row to the results CSV (columns may grow over time)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def _score_block(df: pd.DataFrame, prefix: str, pred: str = "prediction") -> dict:
    row = {}
    corr = summarize(per_date_corr(df, pred))
    row.update({f"{prefix}corr_{k}": v for k, v in corr.items()})
    if "benchmark" in df:
        bmc = summarize(per_date_contribution(df, pred))
        row.update({f"{prefix}bmc_{k}": v for k, v in bmc.items()})
    return row


def parse_neutralize_spec(text: str) -> tuple[str, str | None, float]:
    """'0.5' -> ('file', None, 0.5): neutralise to Numerai's neutraliser file.
    'feat-medium:1' -> ('features', 'medium', 1.0): neutralise to the features in that set.
    """
    text = text.strip()
    if text.startswith("feat-"):
        name, _, prop = text[len("feat-"):].partition(":")
        if name not in ("small", "medium", "all") or not prop:
            raise ValueError(f"bad neutralize spec {text!r}; use feat-small|medium|all:<proportion>")
        return "features", name, float(prop)
    return "file", None, float(text)


def rank_blend(preds: list[pd.Series], dates: pd.Series) -> pd.Series:
    """Rank each prediction within its date (0-1), then average the ranks."""
    ranked = [p.groupby(dates).rank(pct=True) for p in preds]
    return pd.concat(ranked, axis=1).mean(axis=1)


def run(cfg: Config, results_path: Path = RESULTS_PATH) -> list[dict]:
    """Train, then log one row per neutralisation proportion in `cfg.neutralize`."""
    import lightgbm as lgb

    start = time.time()
    feats = data.feature_set(cfg.features)
    train_targets = cfg.train_target.split(",")  # several targets: one model each, rank-averaged
    targets = sorted({"target", *train_targets})
    specs = [parse_neutralize_spec(s) for s in str(cfg.neutralize).split(",")]
    neut_feats = {s: data.feature_set(s) for kind, s, _ in specs if kind == "features"}
    load_feats = sorted(set(feats).union(*neut_feats.values()))
    train = data.load_train(feats, targets, cfg.date_step)
    val = data.load_validation(load_feats, ["target"], cfg.val_date_step)

    split = make_split(train["date"].unique(), val["date"].unique())
    val = val[val["date"].isin(set(split.dev_dates) | set(split.holdout_dates))].copy()
    parts = []
    for t in train_targets:
        for k in range(cfg.n_seeds):  # seeds seed, seed+1, ...: same data, different trees
            model = lgb.LGBMRegressor(
                n_estimators=cfg.n_estimators,
                learning_rate=cfg.learning_rate,
                max_depth=cfg.max_depth,
                num_leaves=2**cfg.max_depth - 1,
                colsample_bytree=cfg.colsample_bytree,
                random_state=cfg.seed + k,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(train[feats], train[t])
            parts.append(pd.Series(model.predict(val[feats]), index=val.index))
    val["prediction"] = rank_blend(parts, val["date"])
    val = val.merge(data.load_benchmark(), on=data.KEY_COLUMNS, how="left")

    score_dates = set(split.dev_dates) | (set(split.holdout_dates) if cfg.final else set())
    neutralizers = None
    if any(kind == "file" and p > 0 for kind, _, p in specs):
        from .neutralize import load_neutralizers

        neutralizers = load_neutralizers(score_dates)
    base_pred = val["prediction"].copy()
    in_score = val["date"].isin(score_dates)

    rows = []
    for spec_text, (kind, set_name, p) in zip(str(cfg.neutralize).split(","), specs):
        val["prediction"] = base_pred  # always start from the un-neutralised predictions
        if p > 0 and kind == "file":
            from .neutralize import neutralize_by_date

            val["prediction"] = neutralize_by_date(val, "prediction", neutralizers, p)
            val["prediction"] = val["prediction"].where(in_score)
        elif p > 0:
            from .neutralize import neutralize_to_features

            # only the dates we score, so the hold-out is not even touched in dev runs
            val["prediction"] = neutralize_to_features(
                val[in_score], "prediction", neut_feats[set_name], p
            ).reindex(val.index)
        dev = val[val["date"].isin(set(split.dev_dates))]
        row = {
            "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "git_commit": _git_commit(),
            **asdict(cfg),
            "neutralize": spec_text.strip(),
            "train_rows": len(train),
            "n_features": len(feats),
            **_score_block(dev, ""),
        }
        if cfg.final:
            hold = val[val["date"].isin(set(split.holdout_dates))]
            row.update(_score_block(hold, "holdout_"))
        row["seconds"] = round(time.time() - start, 1)
        append_result(row, results_path)
        rows.append(row)
    return rows


def reference(val_date_step: int = 4, results_path: Path = RESULTS_PATH, final: bool = False) -> dict:
    """Score Numerai's benchmark model on the same dev dates as our models.

    The `validation_example_preds` file is identical to this benchmark (checked
    6 Dec 2026), so it is not scored separately.
    """
    val = data.load_validation([], ["target"], val_date_step)
    train_dates = pd.read_parquet(data.ensure("train.parquet"), columns=["date"])["date"].unique()
    split = make_split(train_dates, val["date"].unique())
    val = val.merge(data.load_benchmark(), on=data.KEY_COLUMNS, how="left")
    dev = val[val["date"].isin(set(split.dev_dates))]

    row = {
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "git_commit": _git_commit(),
        "name": "ref:lgbm_jupiter_60" + (":holdout" if final else ""),
        "val_date_step": val_date_step,
        **{f"corr_{k}": v for k, v in summarize(per_date_corr(dev, "benchmark")).items()},
    }
    if final:  # the benchmark is not our model, so scoring it on the hold-out costs nothing
        hold = val[val["date"].isin(set(split.holdout_dates))]
        row.update({f"holdout_corr_{k}": v for k, v in summarize(per_date_corr(hold, "benchmark")).items()})
    append_result(row, results_path)
    return row
