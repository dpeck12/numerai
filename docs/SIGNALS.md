# Numerai Signals

Written 6 Dec 2026. Facts about Signals come from docs.numer.ai (read by a research agent, not re-checked line by line) and from the files themselves; gaps are marked.

## Key finding: the Signals data is the Classic data

`numerapi.SignalsAPI().list_datasets()` offers `signals/v3.1/` with its own train, validation, live, neutraliser and benchmark files. We downloaded the small ones and compared them with Classic `v6.0`:

- `live.parquet`: identical (same 7,023 rows, 1,068 columns, same date `2026-12-04`).
- `features.json`: identical (same feature sets, same 24 targets).
- `live_example_preds.csv`: identical.
- Not compared: `train` and `validation` (3.6 GB). The docs also say Classic v6 and Signals v3.1 share one benchmark, which fits.

So a model trained and validated with this repo's Classic harness can also produce a Signals submission. No new data work is needed to start.

## What differs

| | Classic | Signals |
|---|---|---|
| Upload | pickled model (`predict`) or predictions | predictions file only, via `SignalsAPI().upload_predictions` (no hosted pickles documented) |
| Column | `prediction` | `signal`, strictly between 0 and 1 |
| Validity | n/a | at least 100 valid live tickers, no ticker repeated |
| Payout score | `8 x NCORR + 32 x NMMC` from round 1393 | `0.5 x NCORR + 2 x NMMC` on Jupiter 60D2L from round 1363 |
| Staking | optional | optional ("you can submit and receive performance without staking") |

Both pay far more per unit of NMMC than NCORR, so what a model adds beyond the Meta Model matters more than raw correlation. That is the reason Phase 2 tracks contribution against the benchmark and neutralisation, not only CORR.

## What is in the repo

- `src/numerai_lab/signals.py`: `to_signals_submission` (rank predictions into (0, 1), drop NaN) and `check_submission` (the rules above). Tested offline in `tests/test_signals.py`.
- `scripts/make_signals_file.py` (added 18 Dec 2026): runs a Classic upload pickle on the Signals live file and writes the checked `numerai_ticker,signal` CSV. It never uploads. Tested offline with a fake pickled `predict`.

## Plan (18 Dec 2026)

Signals is not worth a slot of its own yet. The lineup models are unproven (the first resolved Classic rounds land from 12 Mar 2027), and Signals would score the same predictions on a different payout (`0.5 x NCORR + 2 x NMMC`), so there is nothing to learn from it that Classic does not already show. The cheap, honest path:

1. **Now:** nothing to do. The tooling above is built and tested.
2. **When a lineup model passes its dev rule and is uploaded to Classic:** build the Signals file from the same pickle with `scripts/make_signals_file.py`, in the environment the pickle was built in. Inspect the CSV by eye (row count, signal range).
3. **Needs you, once:** create a Signals model slot on numer.ai and an API key with upload permission. Give the key to the shell as environment variables (`NUMERAI_PUBLIC_ID`, `NUMERAI_SECRET_KEY`), never in a file we commit and never pasted into a chat. I will not look for or handle keys.
4. **Upload by hand the first time** (one `SignalsAPI(...).upload_predictions(...)` call, or the website upload box), then check the submission shows as valid on numer.ai before automating anything.
5. **Judge** after 8 to 12 resolved rounds, like Classic. Unstaked Signals models are scored but carry no Meta Model weight, same as Classic.

What I have not verified against a real upload: the exact column names Signals accepts (the docs say a ticker column plus `signal`; the tests use `numerai_ticker`), and whether a hosted Signals pickle is now offered. Check the upload page before the first upload and adjust `signals.py` if the names differ.

## Next steps

1. Pick the Classic model to ship (end of Phase 3).
2. Train it, predict `signals/v3.1/live.parquet` (same features as Classic live), run it through `to_signals_submission` and `check_submission`, write a CSV.
3. **Needs you:** create a Signals model slot on numer.ai and an API key and secret with upload permission. Keep them in environment variables or `.env` (already git-ignored), never in a file we commit. Then `SignalsAPI(public_id, secret_key).upload_predictions("signals.csv", model_id=...)`.
4. Judge live scores after 8 to 12 rounds, as for Classic.

## Open questions

- Round schedule and close times for Signals (docs defer to the Classic submissions page).
- Whether `train` and `validation` for `signals/v3.1` are identical to Classic `v6.0`.
- Whether a Signals round can be uploaded the same day as Classic from the same model.
- Whether uniqueness (NMMC) is better served by bringing our own data later. The docs name Yahoo Finance, Quandl and Koyfin as free sources. That is a bigger project and not started.
