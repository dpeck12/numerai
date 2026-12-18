# Model lineup (agreed 15 Dec 2026)

The 15 models that existed before `classic_v1` are years old and stay as they are (unused, history is permanent on Numerai). New work goes into a deliberate lineup: one control and four challengers. Each challenger has one hypothesis and a pass/fail rule fixed **before** results are seen.

Account `dtp12`. All models: Classic, dataset v6.0, unstaked until a separate staking decision.

| Model | Hypothesis | Issue |
|---|---|---|
| `classic_v1` | Control. Uploaded 15 Dec 2026 (Python 3.12, `all` features, 3 seeds, neutralised to `medium`). | #3 |
| `multitarget_v1` | Training the same LightGBM on several 60-day targets and rank-averaging beats training on `target` alone. Earlier small-feature runs (PLAN.md) were inside seed noise; blend A (`target` + `eleven_60`) hinted at about +0.0015. Low prior. Notebook: `notebooks/colab_multitarget_v1.ipynb`. | #4 |
| `lowexp_v1` | Neutralising harder (proportions 0.5 to 1.0, larger feature set) gives a lower-drawdown model with similar CORR. One training, five neutralisation settings. Notebook: `notebooks/colab_lowexp_v1.ipynb`. | #5 |
| `catboost_v1` | A small CatBoost rank-averaged with LightGBM adds diversity (CatBoost models were the best of the old ones). One CatBoost on `medium` features, blend weights 0, 0.3, 0.5, 1. Needs `--extra-models catboost` (added 18 Dec 2026). Notebook: `notebooks/colab_catboost_v1.ipynb`. | #6 |
| `shallow_v1` | Shallower trees on `medium` features, every 4th date, matches `classic_v1` at lower cost. Expected to be close to the control, so it will probably fail rule 2 below. Depths 3 and 4, compared with the stored `classic_v1` dev row. Notebook: `notebooks/colab_shallow_v1.ipynb`. | #7 |

Left out on purpose: ridge blend and extra validation years in training (both tested 7 Dec 2026, neither helped; see PLAN.md).

## Pass rules per experiment (fixed before any result)

Each notebook ends with its own rule, written before the run. In short:

| Experiment | Passes if (neutralised rows) |
|---|---|
| `multitarget_v1` | CORR at least +0.0010 over the single-target control, Sharpe and contribution not lower. |
| `lowexp_v1` | Against `feat-medium:1`: CORR no more than 0.0010 lower, Sharpe not lower, max drawdown at least 25% lower. Four variants are tried, so the best is a candidate, not a proof. |
| `catboost_v1` | At weight 0.3 or 0.5: CORR at least +0.0010 over LightGBM alone, Sharpe and contribution not lower. |
| `shallow_v1` | Against the stored `classic_v1` dev row: CORR within 0.0010, Sharpe within 0.10, contribution within 0.0010. |

Passing the dev rule only earns the model a pickle and the checks below. It is not a reason to upload.

## Rules for a challenger to be uploaded

1. On the dev dates, beats the `lgbm_jupiter_60` benchmark on CORR mean and Sharpe, with positive contribution (PLAN.md success criteria).
2. Its predictions on the live file have rank correlation below 0.9 with `classic_v1`. Above that it is the same model and is not worth a slot.
3. The pickle runs through `scripts/run_numerai_predict.py` with the output checks passing.
4. Number of configurations tried is recorded in `results/experiments.csv`. Dev numbers are optimistic after about 20 configurations (see PLAN.md); do not read them as forecasts.

The hold-out (last 730 days) is spent for `classic_v1`. Challengers are judged on dev dates plus live rounds. A fresh hold-out by moving the cut is possible but not done.

## Where it runs

Heavy training runs on Google Colab (free CPU runtime), not the laptop. Colab's Python is 3.13; the upload dialog offers "Python 3.13 (Google Colab)" so a pickle built in Colab can be uploaded with that runtime selected. Never upload a pickle built on one Python version with a different version selected.

Each notebook is its own Colab session and downloads the 3.6 GB data once (about 25 minutes). Free Colab allows about two sessions at once, so start the next when one finishes. Keep the tab open and the computer awake: a dropped session is rerun from the clone cell and finished runs are skipped.

## Judging

Rounds resolve about 89 days after they close, so first final scores arrive about 3 months after upload. Judge on 8 to 12 resolved rounds. Do not add more models while waiting.

## Signals

See [SIGNALS.md](SIGNALS.md). Signals shares the Classic data, so a lineup model can later produce a Signals file. Not started; needs a Signals slot and API key from the account owner.
