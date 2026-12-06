"""Time-based split with an embargo and a final hold-out that dev runs never score."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

EMBARGO_DAYS = 90  # the v6 `target` looks 60 business days (about 84 calendar days) ahead
HOLDOUT_DAYS = 730  # last two years of validation, kept for the final check only


@dataclass(frozen=True)
class Split:
    dev_dates: list[str]  # validation dates used while experimenting
    holdout_dates: list[str]  # validation dates reserved for a final check
    embargoed_dates: list[str]  # dropped: too close to the last train date


def make_split(
    train_dates,
    validation_dates,
    embargo_days: int = EMBARGO_DAYS,
    holdout_days: int = HOLDOUT_DAYS,
) -> Split:
    """Split validation dates into embargoed, dev and hold-out groups.

    Dates are ISO strings (YYYY-MM-DD). Nothing in `dev_dates` is within
    `embargo_days` of the last train date, and `holdout_dates` is the last
    `holdout_days` days of validation.
    """
    last_train = pd.to_datetime(pd.Series(list(train_dates))).max()
    val = pd.Series(sorted(set(validation_dates)))
    val_ts = pd.to_datetime(val)
    embargo_end = last_train + pd.Timedelta(days=embargo_days)
    holdout_start = val_ts.max() - pd.Timedelta(days=holdout_days)

    embargoed = val[val_ts <= embargo_end]
    after = val_ts > embargo_end
    holdout = val[after & (val_ts > holdout_start)]
    dev = val[after & (val_ts <= holdout_start)]
    return Split(list(dev), list(holdout), list(embargoed))
