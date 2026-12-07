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

## Phase 2 results so far (6 Dec 2026, steps 1 and 2)

All runs: 100 `small` features, every 8th training date, 200 trees, scored on the same 71 dev dates, logged in `results/experiments.csv`.

**1. Other targets: no clear gain.** Training on each of 22 other targets, scored against `target`: none beat the default (CORR 0.0102, Sharpe 0.83). Best were `target_eleven_60` (0.0084 / 0.68), `target_sydney_60` (0.0080 / 0.53) and `target_camille_60` (0.0072 / 0.51). 20-day targets were worse (0.0008 to 0.0062).

**Seed noise is as big as these differences.** The same baseline with seeds 1, 2, 3 gave CORR 0.0102, 0.0077, 0.0080 and Sharpe 0.83, 0.60, 0.67. Target blends scored 0.0085 to 0.0113, inside that spread, so none can be called better or worse. Blend D (no default target, five alternatives) scored 0.0085, about the seed average of 0.0086, so alternatives are at least as good as the default on average and are a fair source of diversity. The seed-1 baseline was a lucky draw: treat about 0.0086 and Sharpe 0.70 as the real baseline.

| Run | CORR mean | Sharpe | Max drawdown | Contribution vs benchmark |
|---|---|---|---|---|
| baseline, seeds 1 / 2 / 3 | 0.0102 / 0.0077 / 0.0080 | 0.83 / 0.60 / 0.67 | 0.035 / 0.098 / 0.078 | -0.0011 / -0.0027 / -0.0021 |
| blend A (`target` + `eleven_60`) | 0.0113 | 0.84 | 0.039 | -0.0016 |
| blend D (5 alternatives, no `target`) | 0.0085 | 0.63 | 0.062 | -0.0023 |

**2. Neutralisation: a real, paired gain.** Same trained model, only the neutralisation changes, so seed noise does not apply:

| Neutralised by | Baseline CORR / Sharpe / contribution / drawdown | Blend A CORR / Sharpe / contribution / drawdown |
|---|---|---|
| 0 | 0.0102 / 0.83 / -0.0011 / 0.035 | 0.0113 / 0.84 / -0.0016 / 0.039 |
| 0.25 | 0.0111 / 0.85 / -0.0008 / 0.035 | not run |
| 0.5 | 0.0121 / 0.88 / -0.0003 / 0.039 | 0.0128 / 0.88 / -0.0002 / 0.045 |
| 0.75 | 0.0129 / 0.89 / +0.0002 / 0.046 | not run |
| 1.0 | 0.0134 / 0.90 / +0.0007 / 0.053 | 0.0138 / 0.91 / +0.0016 / 0.042 |

CORR, Sharpe and contribution rise with the proportion on both models and contribution turns positive. Drawdown does not fall consistently (baseline up, blend A about flat). Cost is about 75 seconds per proportion on 71 dates. Still well below the benchmark (CORR 0.0373).

**3. Seed averaging: much less noise.** `--n-seeds 5` trains 5 models per target (seeds `seed` to `seed+4`, same data) and rank-averages them.

| Run | CORR mean | Sharpe | Max drawdown | Contribution vs benchmark | Time |
|---|---|---|---|---|---|
| single seeds 1 to 5 | 0.0102, 0.0077, 0.0080, 0.0113, 0.0102 (mean 0.0095) | 0.83, 0.60, 0.67, 0.82, 0.78 (mean 0.74) | 0.035 to 0.098 | -0.0027 to 0.0000 | 19 s each |
| 5-seed average, seeds 1 to 5 | 0.0105 | 0.83 | 0.064 | -0.0013 | 60 s |
| 5-seed average, seeds 6 to 10 | 0.0103 | 0.82 | 0.062 | -0.0020 | 62 s |
| blend A (`target` + `eleven_60`), 5 seeds | 0.0119 | 0.87 | 0.041 | -0.0019 | 116 s |
| blend A, 5 seeds, neutralised 1.0 | **0.0151** | **0.98** | 0.057 | +0.0016 | 254 s |

The spread across single seeds is 0.0036 CORR; two independent 5-seed averages differ by 0.0002 (only two averages, so tentative). Averaging also lifts the result a little above the single-seed mean (0.0105 vs 0.0095). Max drawdown is not improved (about 0.06, the same as the single-seed average). With the noise down, blend A's 5-seed score (0.0119) sits above the plain 5-seed average (about 0.0104), so adding `target_eleven_60` may help by roughly 0.0015, but that is one comparison, not proof. Neutralising adds about another 0.003.

Best so far on the dev dates: blend A, 5 seeds, neutralised 1.0, CORR 0.0151, Sharpe 0.98, contribution +0.0016. The benchmark is still more than twice as good (0.0373), so the gap is mostly model capacity and data, which steps 3 and 4 below address.

**4. Model size: features matter most.** Every run averages 3 seeds, trains on `target`, and is scored on the same 71 dev dates without neutralisation unless stated. "Every Nth" is the training date step.

| Features | Train dates | Trees | CORR mean | Sharpe | Max drawdown | Contribution vs benchmark | Seconds (3 models) |
|---|---|---|---|---|---|---|---|
| small (100) | every 8th | 200 | 0.0093 | 0.76 | 0.065 | -0.0021 | 32 |
| small | every 8th | 200, depth 7 | 0.0099 | 0.71 | 0.092 | -0.0025 | 58 |
| small | every 8th | 600 | 0.0113 | 0.92 | 0.065 | -0.0025 | 91 |
| small | every 4th | 200 | 0.0108 | 0.91 | 0.050 | -0.0017 | 59 |
| small | every 2nd | 200 | 0.0115 | 0.97 | 0.057 | -0.0014 | 88 |
| medium (350) | every 8th | 200 | 0.0171 | 1.05 | 0.066 | -0.0007 | 88 |
| medium | every 8th | 600 | 0.0229 | 1.38 | 0.055 | +0.0004 | 200 |
| medium | every 2nd | 200 | 0.0206 | 1.23 | 0.056 | +0.0006 | 232 |
| medium | every 4th | 600 | 0.0259 | 1.60 | 0.038 | +0.0018 | 343 |
| all (1,039) | every 8th | 200 | 0.0250 | 1.31 | 0.034 | +0.0027 | 316 |
| **all** | **every 8th** | **600** | **0.0304** | **1.68** | **0.012** | **+0.0040** | 459 |
| all, neutralised 1.0 | every 8th | 600 | **0.0350** | 1.67 | 0.014 | **+0.0105** | 567 |

- **Features:** at 8th-date and 200 trees, CORR goes 0.0093 (small), 0.0171 (medium), 0.0250 (all).
- **Trees:** 200 to 600 adds about 22% (small), 34% (medium) and 22% (all). Depth 7 does not help.
- **Training dates:** every 8th to every 2nd or 4th adds roughly 16 to 24%, for 2 to 4 times the cost.
- **Neutralisation** still helps on the best model: CORR 0.0304 to 0.0350 and contribution 0.0040 to 0.0105, Sharpe unchanged, drawdown barely up.
- **Best so far:** `all` features, every 8th date, 600 trees, 3 seeds, neutralised 1.0. CORR 0.0350 against the benchmark's 0.0373 (Sharpe 1.67 vs 1.92). About 9 minutes for the 3 models plus neutralisation on one laptop CPU.
- **Caveat:** about 20 configurations were tried on the same 71 dev dates, so these numbers are somewhat optimistic. The 60-day target also overlaps heavily from week to week, so 71 dates is fewer independent samples than it looks. The hold-out (last 730 days) has not been touched.
- **Not tried yet:** `all` with denser dates, more than 600 trees, a lower learning rate. They would cost 2 to 4 times more.

**Shipping constraint to resolve in Phase 3.** A Classic model upload runs `predict(live_features, live_benchmark_models)` and does not receive Numerai's neutraliser file, so neutralising to the 300 neutraliser columns inside the pickle is not possible as it stands. Options: (a) feature-neutralise inside `predict` using `live_features` (we would need to confirm it recovers most of the gain), or (b) generate predictions on our own machine with `live_neutralizer.parquet` and submit them with `numerapi` (needs API keys, repeated each round). Signals only takes uploaded prediction files anyway, so (b) already applies there.

## Hold-out check (6 Dec 2026)

The candidate (`all` features, every 8th train date, 600 trees, 3 seeds) was scored once on the hold-out: the last 730 days of validation, 27 dates (every 4th week), which no earlier run had scored. Run name `final:all s8 t600 x3` in `results/experiments.csv`.

| | Dev CORR / Sharpe / contribution | Hold-out CORR / Sharpe / max drawdown / contribution |
|---|---|---|
| Candidate, not neutralised | 0.0304 / 1.68 / +0.0040 | 0.0225 / 1.30 / 0.033 / +0.0017 |
| **Candidate, neutralised 1.0** | 0.0350 / 1.67 / +0.0105 | **0.0259 / 1.41 / 0.033 / +0.0069** |
| Numerai benchmark `lgbm_jupiter_60` | 0.0373 / 1.92 | 0.0311 / 1.70 / 0.003 |

- **It holds up, with less shine.** The neutralised candidate keeps a positive CORR, Sharpe above 1.4 and positive contribution on data it never saw. CORR fell 26% from dev to hold-out (0.0350 to 0.0259); the benchmark fell 17% (0.0373 to 0.0311). So we reach about 83% of the benchmark's CORR on the hold-out, against 94% on dev. The drop is the expected optimism from choosing among about 20 configurations on the dev dates.
- **Neutralisation still helps** out of sample: CORR +0.0034, contribution +0.0052, Sharpe 1.30 to 1.41, drawdown unchanged.
- **Wide error bars.** 27 dates with overlapping 60-day targets is a small sample. A naive standard error on the hold-out mean is about 0.0035 (0.0183 / sqrt(27)), and the true one is larger because neighbouring dates overlap. Read the result as "clearly positive, probably 0.02 to 0.03", not as 0.0259.
- **The hold-out is spent for this candidate.** Do not tune against it again. Further model changes should be judged on live rounds (8 to 12 of them), or on a fresh hold-out made by moving the cut.

## Option 1 test: neutralise to the features (6 Dec 2026)

A Classic upload only gets `live_features`, so the question was whether neutralising to the features inside `predict` keeps the gain from Numerai's neutraliser file. One trained model (the candidate above), six ways of neutralising, scored on the 71 dev dates only (the hold-out was not touched). `feat-X:P` means neutralise by proportion P to the features in set X; missing feature values are filled with 2.

| Neutralisation | CORR mean | CORR Sharpe | Max drawdown | Contribution | Contribution Sharpe |
|---|---|---|---|---|---|
| none | 0.0304 | 1.68 | 0.012 | +0.0040 | 0.39 |
| Numerai file, 1.0 | **0.0350** | 1.67 | 0.014 | +0.0105 | 0.85 |
| features `all`, 1.0 | 0.0268 | 1.93 | 0.004 | +0.0100 | 1.05 |
| features `all`, 0.5 | 0.0328 | 1.94 | 0.004 | +0.0068 | 0.74 |
| **features `medium`, 1.0** | 0.0308 | **2.15** | **0.000** | **+0.0111** | **1.19** |
| features `small`, 1.0 | 0.0326 | 1.82 | 0.007 | +0.0083 | 0.89 |

- **Option 1 works.** Neutralising to the 350 `medium` features gives contribution +0.0111 (file version +0.0105), a steadier score (Sharpe 2.15 vs 1.67, no drawdown at all on these dates), and about the same CORR as no neutralisation. What it gives up is the file version's extra CORR (0.0308 vs 0.0350).
- **Which variant.** `medium` at 1.0 has the best Sharpe and contribution here. The variants are close and I picked among four on the dev dates, so the choice between them is within noise; any of `medium` 1.0, `all` 0.5 or `small` 1.0 would be defensible.
- **Not scored on the hold-out.** That is spent for the candidate. A single confirmatory look at one pre-chosen variant (`feat-medium:1`) would be a mild second use; the alternative is to ship and judge on live rounds.
- Cost is small at predict time: one least-squares solve per date, on about 7,000 rows by 350 columns.

## Phase 3: packaging (6 Dec 2026)

`build_upload.py` trains the models and pickles a self-contained `predict(live_features, live_benchmark_models)`: it rank-averages 3 LightGBM models, neutralises to the `medium` features (missing values filled with 2), and returns a `prediction` column in [0, 1] on the input index. Everything `predict` needs is inside the pickle (pickled by value, only numpy, pandas, scipy and lightgbm), because Numerai's runtime does not have this repo.

**Built to match Numerai's runtime.** Numerai's `numerai-predict` repo pins Python 3.12 libraries (`lightgbm 4.5.0`, `pandas 2.3.1`, `numpy 2.1.3`, `scipy 1.16.0`, `cloudpickle 3.1.1`). The model was trained and pickled in an environment with exactly those versions (`requirements-upload.txt`). Re-read that file in the numerai-predict repo before each build.

**Model `classic_v1`:** `all` 1,039 features, every 4th train date (1,082,697 rows), 600 trees, depth 5, learning rate 0.02, `colsample_bytree` 0.1, 3 seeds, `target`, neutralised 1.0 to `medium`. Build time 8 minutes; pickle 6.1 MB. Recorded in `models/classic_v1.json`.

**Checked with Numerai's own `predict.py`** (`scripts/run_numerai_predict.py`, one thread, Numerai's library versions, local files, not their container):

| Check | Result |
|---|---|
| Runner accepts the pickle | yes (exit code 0) |
| Rows / tickers | 7,023 predictions, unique, same tickers as the live file |
| Missing values / range | none / all within [0, 1] |
| Wall time, one thread | 6.8 s (limit: 10 minutes) |
| Peak memory | 0.27 GB (limit: 4 GB) |
| Live rank correlation with the benchmark | 0.47 (not a copy, not inverted) |

**Scored on the 71 dev dates** (`scripts/score_pickle.py`, calling the pickled `predict` on validation rows; hold-out not touched):

| Model | CORR mean | CORR Sharpe | Max drawdown | Contribution | Contribution Sharpe |
|---|---|---|---|---|---|
| `classic_v1` (every 4th date) | **0.0330** | **2.17** | 0.001 | **+0.0122** | 1.25 |
| same recipe, every 8th date | 0.0308 | 2.15 | 0.000 | +0.0111 | 1.19 |
| Numerai benchmark | 0.0373 | 1.92 | 0.000 | n/a | n/a |

Training on every 4th date instead of every 8th added about +0.0022 CORR (7%), less than the 16 to 24% seen on weaker models. On the dev dates this beats the benchmark's Sharpe and trails its CORR. Remember the dev optimism: the neutralised file-version candidate fell from 0.0350 on dev to 0.0259 on the hold-out. `classic_v1` itself has not been scored on the hold-out.

**Limits and open points**
- The model trains on `train.parquet` only (dates to 2018). The validation years 2019 to 2026 are unused for training; adding them would likely help live performance but cannot be validated here.
- Cost is trivial at predict time; Numerai's real limits are 1 CPU, 4 GB, 10 minutes (docs, model uploads).
- Upload is a manual step in the Numerai site (model slot, Python 3.12). Which slot to use, and whether to stake, are your decisions.
- Signals needs an uploaded predictions file, not this pickle: see `docs/SIGNALS.md`.

**What to do next:** upload `classic_v1.pkl`, then judge it on 8 to 12 live rounds. Later options: add the validation years to training, and a second model family for diversity.

## Harness additions for the next two experiments (6 Dec 2026)

Added a second model family and a way to train on early validation years. Results are not in yet.

- `ChunkedRidge` (`models.py`): ridge regression from chunked normal equations, pure numpy, matches scikit-learn `Ridge` exactly (tested). `--extra-models ridge --extra-weight 0,0.2,...` rank-blends it with the LightGBM models.
- `--extra-val-until DATE`: also train on validation rows up to DATE. The 90-day embargo applies after it, and `--score-after` lets a train-only baseline be scored on the same dates. It refuses any date that reaches the 730-day hold-out.
- `NUMERAI_THREADS` limits LightGBM threads (default: all cores).

**A bug caught before any result was kept.** The first batch scored about 0.001 CORR where about 0.03 was expected. After the benchmark merge the table had a new row index, and model outputs held as separate Series lined up with the wrong rows. Fix: predictions stay as columns of the same table. Those 13 rows were removed from `results/experiments.csv` (65 rows, all earlier results, untouched). `tests/test_run_end_to_end.py` runs `run()` on shuffled synthetic data and checks scores are not scrambled. I have not confirmed that this test fails on the old code.

**A second flaw fixed:** the hold-out guard only looked at dates after the embargo, so training data reaching into the hold-out could have passed. It now checks the hold-out start directly.

### Results (7 Dec 2026): neither helps, `classic_v1` stays

Setup: `all` features, every 8th train date, 600 trees, 3 seeds, 71 dev dates from 2019-03-29. Weight 0 reproduces the earlier 0.0304 / 0.0308, which confirms the fix.

**Ridge blend** (neutralised to `medium` at 1.0 unless stated):

| Ridge weight | CORR, no neutralising | CORR Sharpe | CORR, neutralised | CORR Sharpe | Contribution, neutralised |
|---|---|---|---|---|---|
| 0 | 0.0304 | 1.68 | 0.0308 | 2.15 | +0.0111 |
| 0.1 | 0.0295 | 1.58 | 0.0306 | 2.06 | +0.0111 |
| 0.2 | 0.0286 | 1.52 | 0.0301 | 1.99 | +0.0109 |
| 0.35 | 0.0271 | 1.44 | 0.0288 | 1.85 | +0.0105 |
| 0.5 | 0.0255 | 1.35 | 0.0266 | 1.65 | +0.0097 |
| 1 (ridge only) | 0.0170 | 0.97 | 0.0105 | 0.65 | +0.0040 |

Every ridge weight lowers CORR and Sharpe. Ridge alone is far weaker (0.017). A linear model adds no useful diversity here.

**Validation years in training** (neutralised, scored on 2021-10-08 onward, the same dates for both):

| Model | CORR | CORR Sharpe | Contribution |
|---|---|---|---|
| A: train only (to 2018) | 0.0306 | 2.33 | +0.0112 |
| B: train plus validation to 2021-06 | 0.0295 | 1.87 | +0.0100 |

B is slightly worse on these dates, a small difference on a short window and not clearly meaningful. There is no evidence that adding 2019 to mid-2021 helps. Not adopted.

Caveat: the `seconds` column in these rows is not a clean run time (the laptop was running at low priority with 2 threads).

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
