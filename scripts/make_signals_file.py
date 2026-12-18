"""Turn a built Classic upload pickle into a Numerai Signals predictions file. Writes a CSV; never uploads.

    python scripts/make_signals_file.py --model models/classic_v1.pkl \
        --live signals-v3.1/live.parquet --benchmarks v6.0/live_benchmark_models.parquet --out signals.csv

Signals shares Classic's features and live file (docs/SIGNALS.md), so the pickle's `predict(live_features,
live_benchmark_models)` runs on the Signals live file as is. The output is ranked into (0, 1) as a `signal`
column next to `numerai_ticker` and checked against the documented rules. Use the environment the pickle
was built in (requirements-upload.txt for a Classic upload pickle).

Uploading is a separate step that needs your own Signals model id, API key and secret. Keep those in
environment variables, never in a file: see docs/SIGNALS.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from numerai_lab.signals import check_submission, to_signals_submission  # noqa: E402


def build(predict, live: pd.DataFrame, benchmarks: pd.DataFrame) -> pd.DataFrame:
    """Run `predict` on the live rows and return the Signals file (numerai_ticker, signal)."""
    preds = predict(live, benchmarks)
    col = "prediction" if "prediction" in preds else preds.columns[0]
    if len(preds) != len(live):
        raise ValueError(f"predict returned {len(preds)} rows for {len(live)} live rows")
    tickers = live["numerai_ticker"] if "numerai_ticker" in live else live.index.to_series()
    return to_signals_submission(tickers.reset_index(drop=True), preds[col].reset_index(drop=True))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--live", required=True)
    p.add_argument("--benchmarks", required=True)
    p.add_argument("--out", default="signals.csv")
    a = p.parse_args()

    predict = pd.read_pickle(a.model)
    live = pd.read_parquet(a.live)
    benchmarks = pd.read_parquet(a.benchmarks)
    sub = build(predict, live, benchmarks)

    tickers = live["numerai_ticker"] if "numerai_ticker" in live else live.index.to_series()
    problems = check_submission(sub, live_tickers=tickers)
    for msg in problems:
        print("FAIL:", msg)
    if problems:
        return 1
    sub.to_csv(a.out, index=False)
    print(f"ok: wrote {a.out} with {len(sub)} tickers (signal min {sub['signal'].min():.4f}, max {sub['signal'].max():.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
