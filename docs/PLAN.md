# Plan: better Numerai models on a small compute budget

Written 6 Dec 2026. Facts about Numerai come from its docs (docs.numer.ai) and the `v6.0` files; where the docs are silent this says so.

## Where we are

- Account `dtp12`: 14 models, one holds 0.0017 NMR, the rest are unstaked. CORR is slightly positive on most; MMC is slightly negative on all active ones. Best CORR: `DTP_LGBM`, `DTP_CTB`, `MI_INFO_CTB`. `L1_L2_XGB_LIGHTGBM` shows all zeros (probably not submitting).
- Baseline check on the ported notebook (small features, every 16th date, 100 trees, 25 validation dates, 23 s): CORR mean 0.0101, Sharpe 0.63; contribution vs `lgbm_jupiter_60` mean 0.0006. Too few dates to trust, it only proves the pipeline works.
- Data (`v6.0`): about 5,200 stocks per weekly `date`; train 2003-01 to 2018-12 (835 dates); validation 2019-01 to 2026-11 (413 dates); 1,039 numeric features in bins 0 to 4 (`small` 100, `medium` 350, `all` 1,039, plus text `feature_country` which must be excluded); 24 targets. `target` is an alias of `target_jupiter_60` (60 business days).
- Upload runtime (docs): 1 CPU, 4 GB RAM, 10 minutes. Inference for a LightGBM on 7,000 live rows is far inside that. Training happens on our side, so the limit that matters is the laptop and Colab free tier.

## Budget rules

- One experiment: 5 minutes of CPU or less, under 4 GB RAM. Use `small` or `medium` features and every 4th to 16th date while exploring; run the final model on every 2nd or all dates once.
- No GPU, no large neural nets, no hyperparameter searches beyond a handful of runs.

## Phase 1: reproducible harness (done 6 Dec 2026)

Built in `src/numerai_lab/`, run with `run.py` (see README). First results on 71 dev dates (2019-04 to 2024-11, every 4th week), logged in `results/experiments.csv`:

| Model | CORR mean | Sharpe | Max drawdown | Contribution vs benchmark |
|---|---|---|---|---|
| `ref:lgbm_jupiter_60` (Numerai benchmark) | 0.0373 | 1.92 | 0.00 | n/a |
| `baseline-small-lgbm` (100 features, 8x thinned train, 200 trees, 19 s) | 0.0102 | 0.83 | 0.035 | -0.0011 |

So the bar to beat is well above the baseline. The benchmark's own scores look strong (every dev date positive); we have not checked how it was trained, so treat it as a ceiling to approach, not a fair like-for-like target. `validation_example_preds` is identical to the benchmark file.

Original plan for this phase:

- Move the notebook logic into `src/` functions: load data, make folds, train, score per date (CORR and benchmark contribution with `numerai-tools`), append one row per experiment to `results/experiments.csv` (config, mean, Sharpe, max drawdown, seconds).
- Validation rule: train on dates up to a cutoff, drop 90 days after it (60-day target), score the rest. Hold out the last 2 years untouched until a model is final, so we do not tune to them.
- Compare every model with the benchmark files (`validation_benchmark_models.parquet`) and `validation_example_preds`.

## Phase 2: cheap improvements, in this order

1. **Targets.** Train the same small LightGBM on several of the 24 targets (for example `target_jupiter_60`, `target_factor_neutral_60`, `target_factor_feat_neutral_60`, `target_camille_60`, `target_sydney_60`) and score each against `target`. Average the ranks of the best few. Costs one training per target.
2. **Neutralisation.** `train/validation/live_neutralizer.parquet` are provided. Partially neutralise predictions (try proportions 0.25, 0.5, 0.75) and keep the proportion with the best Sharpe and smallest drawdown. No retraining, seconds per run.
3. **Model size.** Compare `small` vs `medium` features and shallow trees (depth 4 to 6, `colsample_bytree` 0.1, 200 to 2000 rounds at learning rate 0.01 to 0.05) on every 4th date. Stop where more rounds stop helping.
4. **Diversity.** Add one cheap different family (ridge or linear on `medium`, maybe a small CatBoost like the existing `*_CTB` models) and rank-average with LightGBM. Keep a model only if the blend raises Sharpe or contribution.

## Phase 3: pick and package

- Select 1 to 3 models by validation Sharpe and max drawdown on the held-out period, not by best single CORR. Record what was tried so the number of trials is visible.
- Build `predict(live_features, live_benchmark_models)` returning a `prediction` column, pickle with `cloudpickle`, and test the pickle locally on the live file first (the notebook already does this).
- Match Python to `numerai-predict` before uploading. Upload to an existing model slot (a person does the upload in the Numerai UI).

## Phase 4: live tracking and staking

- Targets resolve over 60 days, so judge live performance after at least 8 to 12 rounds, not a few.
- Staking is a separate decision. Docs say unstaked models are scored exactly like staked ones but carry zero Meta Model weight, and there is a 0.1 NMR per round minimum for a V3 stake authorisation. From round 1393 payouts are `8 x NCORR + 32 x NMMC`; those two terms are not defined in the pages we read, so check scoring docs before relying on them.

## Success criteria

- A model that beats the `lgbm_jupiter_60` benchmark on validation CORR mean and Sharpe, with positive contribution vs the benchmark, on the held-out final 2 years.
- Any model that cannot is not uploaded.

## Open questions

- Whether the Meta Model or its history is downloadable anywhere for `v6.0` (not in the file list). Until then contribution is measured against a benchmark.
- Exact MMC and NCORR/NMMC definitions for payouts.
- Python and cloudpickle versions the upload runtime expects (check `numerai-predict`).
