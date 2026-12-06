"""Run Numerai's own predict.py on a pickle and report time, peak memory and output checks.

    python scripts/run_numerai_predict.py --runner path/to/numerai-predict/predict.py \
        --model models/classic_v1.pkl --live v6.0/live.parquet \
        --benchmarks v6.0/live_benchmark_models.parquet

Use the environment from requirements-upload.txt (Python 3.12 library versions of
Numerai's runtime). The runner is the file `predict.py` from github.com/numerai/numerai-predict.
It is run on one thread, as Numerai's upload runtime has one CPU (docs.numer.ai, model uploads).
This checks the contract and rough cost; it is not Numerai's container, so there are no
hard CPU or memory limits here.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import psutil


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runner", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--live", required=True)
    p.add_argument("--benchmarks", required=True)
    a = p.parse_args()

    out_dir = Path(tempfile.mkdtemp(prefix="numerai_predict_"))
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    cmd = [sys.executable, a.runner, "--debug", "--model", a.model, "--dataset", a.live,
           "--benchmarks", a.benchmarks, "--output_dir", str(out_dir)]

    start = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ps = psutil.Process(proc.pid)
    peak = 0
    while proc.poll() is None:
        try:
            peak = max(peak, ps.memory_info().rss + sum(c.memory_info().rss for c in ps.children(True)))
        except psutil.Error:
            pass
        time.sleep(0.05)
    seconds = time.time() - start
    log = proc.stdout.read()

    print(log[-1500:])
    print(f"exit code {proc.returncode}   wall time {seconds:.1f}s   peak memory {peak / 1e9:.2f} GB")
    if proc.returncode != 0:
        return proc.returncode

    csvs = sorted(out_dir.glob("live_predictions-*.csv"))
    if not csvs:
        print("FAIL: no predictions file written")
        return 1
    preds = pd.read_csv(csvs[-1], index_col=0)
    live = pd.read_parquet(a.live, columns=["numerai_ticker"])
    col = preds.columns[0]
    checks = {
        "rows equal live rows": len(preds) == len(live),
        "tickers unique": preds.index.is_unique,
        "tickers match live": set(preds.index.astype(str)) == set(live["numerai_ticker"].astype(str)),
        "no NaN": bool(preds[col].notna().all()),
        "values in [0, 1]": bool(preds[col].between(0, 1).all()),
        "spread (std > 0.2)": float(preds[col].std()) > 0.2,
    }
    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    print(f"output {csvs[-1]}  column '{col}'  rows {len(preds)}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
