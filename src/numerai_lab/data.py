"""Download and load Numerai v6.0 files.

Data lives under NUMERAI_DATA_DIR (default: the current folder), in a `v6.0/` subfolder.
Files are downloaded once and reused.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from . import DATA_VERSION

KEY_COLUMNS = ["numerai_ticker", "date"]
TEXT_FEATURES = {"feature_country"}  # text, not a numeric feature


def data_dir() -> Path:
    return Path(os.environ.get("NUMERAI_DATA_DIR", "."))


def ensure(name: str) -> Path:
    """Return the local path of a v6.0 file, downloading it if needed."""
    path = data_dir() / DATA_VERSION / name
    if not path.exists():
        from numerapi import NumerAPI

        path.parent.mkdir(parents=True, exist_ok=True)
        NumerAPI().download_dataset(f"{DATA_VERSION}/{name}", dest_path=str(path))
    return path


def feature_set(name: str) -> list[str]:
    """Numeric feature names for 'small', 'medium' or 'all'."""
    meta = json.loads(ensure("features.json").read_text(encoding="utf-8"))
    return [f for f in meta["feature_sets"][name] if f not in TEXT_FEATURES]


def thin_dates(df: pd.DataFrame, step: int) -> pd.DataFrame:
    """Keep every `step`-th date (dates are weekly), to save memory and time."""
    if step <= 1:
        return df
    keep = df["date"].drop_duplicates().sort_values().iloc[::step]
    return df[df["date"].isin(set(keep))]


def load_train(features: list[str], targets: list[str], date_step: int = 1) -> pd.DataFrame:
    cols = KEY_COLUMNS + targets + features
    df = pd.read_parquet(ensure("train.parquet"), columns=cols)
    return thin_dates(df, date_step).reset_index(drop=True)


def load_validation(features: list[str], targets: list[str], date_step: int = 1) -> pd.DataFrame:
    cols = KEY_COLUMNS + ["data_type"] + targets + features
    df = pd.read_parquet(ensure("validation.parquet"), columns=cols)
    df = df[df["data_type"] == "validation"].drop(columns="data_type")
    return thin_dates(df, date_step).reset_index(drop=True)


def load_benchmark() -> pd.DataFrame:
    """Validation predictions of Numerai's benchmark model (stand-in for the Meta Model)."""
    df = pd.read_parquet(ensure("validation_benchmark_models.parquet"))
    return df.rename(columns={"lgbm_jupiter_60": "benchmark"})[KEY_COLUMNS + ["benchmark"]]
