import numpy as np
import pandas as pd

from numerai_lab.signals import check_submission, to_signals_submission


def tickers(n):
    return pd.Series([f"{i:06d} XX" for i in range(n)])


def test_submission_is_strictly_inside_zero_one_and_keeps_order():
    preds = pd.Series(np.random.default_rng(0).normal(size=500))
    sub = to_signals_submission(tickers(500), preds)
    assert len(sub) == 500
    assert sub["signal"].min() > 0 and sub["signal"].max() < 1
    assert sub["signal"].corr(preds, method="spearman") > 0.999
    assert check_submission(sub, live_tickers=tickers(500)) == []


def test_nan_predictions_are_dropped_and_ties_stay_valid():
    preds = pd.Series([1.0, 1.0, np.nan] + list(range(200)))
    sub = to_signals_submission(tickers(len(preds)), preds)
    assert len(sub) == len(preds) - 1
    assert check_submission(sub) == []


def test_check_flags_problems():
    base = to_signals_submission(tickers(300), pd.Series(np.arange(300.0)))
    dup = pd.concat([base, base.iloc[:1]])
    assert any("more than once" in p for p in check_submission(dup))
    bad = base.copy(); bad.loc[0, "signal"] = 1.0
    assert any("strictly between" in p for p in check_submission(bad))
    assert any("fewer than" in p for p in check_submission(base.iloc[:50]))
    assert any("fewer than" in p for p in check_submission(base, live_tickers=tickers(40)))
    assert check_submission(pd.DataFrame({"a": [1]})) == ["needs columns numerai_ticker and signal"]
