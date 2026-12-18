# numerai

Experiments for the [Numerai](https://numer.ai) Classic tournament (account `dtp12`). Goal: train better models without heavy compute, see [docs/PLAN.md](docs/PLAN.md).

## What is here

| File | What it is |
|---|---|
| `hello_numerai.ipynb` | Numerai's "Hello Numerai" starter, ported to the `v6.0` dataset (`numerai_ticker` and `date` instead of `id` and `era`, LightGBM, 90 day embargo). Ran end to end on 6 Dec 2026 with the quick settings below. |
| `requirements.txt` | Package versions tested on Python 3.12 (includes `pytest`). |
| `docs/PLAN.md` | Plan for low-compute model improvements, with results so far. |
| `docs/SIGNALS.md` | Numerai Signals: it uses the same data as Classic; how to submit. |
| `src/numerai_lab/`, `run.py` | Experiment harness (Phase 1): data loading, time split, scoring, results log. |
| `tests/` | Offline tests for the harness and the upload pickle (synthetic data, no downloads). |
| `build_upload.py`, `requirements-upload.txt` | Trains the shipping model and builds the upload pickle, in an environment that matches Numerai's Python 3.12 runtime. |
| `scripts/run_numerai_predict.py` | Runs Numerai's own `predict.py` on a pickle; reports time, memory and output checks. |
| `scripts/make_signals_file.py` | Turns a Classic upload pickle into a checked Numerai Signals CSV (never uploads). |
| `docs/LINEUP.md`, `notebooks/` | The model lineup with a pass rule per experiment, and one Colab notebook per experiment (built by `scripts/build_colab_notebook.py`). |
| `scripts/score_pickle.py` | Scores a built pickle on the dev validation dates (never the hold-out). |
| `models/` | `classic_v1.json` records how the pickle was built. The `.pkl` itself is git-ignored. |
| `results/experiments.csv` | One row per experiment run. |

## Experiment harness

```
python run.py reference                       # score Numerai's benchmark on the dev dates
python run.py run --name my-try --features small --date-step 8 --n-estimators 200
python run.py run --name blend --train-target target,target_eleven_60   # one model per target, rank-averaged
python run.py run --name avg --n-seeds 5              # 5 models per target with different seeds, rank-averaged
python run.py run --name neut --neutralize 0,0.5,1    # one row per neutralisation proportion (about 75 s each)
python run.py run --name cb --extra-models catboost --extra-weight 0,0.3,0.5 --cb-features medium   # blend a CatBoost in
python run.py results                         # print the log
python -m pytest                              # tests
```

Build and check an upload (use an environment from `requirements-upload.txt`, Python 3.12):

```
python build_upload.py --out models/classic_v1.pkl
python scripts/run_numerai_predict.py --runner <numerai-predict>/predict.py --model models/classic_v1.pkl --live v6.0/live.parquet --benchmarks v6.0/live_benchmark_models.parquet
python scripts/score_pickle.py --model models/classic_v1.pkl --name ship:classic_v1
```

Set `NUMERAI_DATA_DIR` to a folder that holds (or will hold) `v6.0/` so the 3.6 GB of data is downloaded once and not into the repo.

Rules built in:
- Train on the train file only. Validation dates within 90 days of the last train date are dropped (60 day target).
- The last 730 days of validation are a **hold-out**: normal runs never score them. `--final` scores them too, so use it once for a model you intend to ship.
- Scores are per date: CORR, plus contribution against the `lgbm_jupiter_60` benchmark. Each run logs mean, std, Sharpe, max drawdown, date count, seconds and the git commit.

## Run it

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter lab hello_numerai.ipynb
```

Or open it in Colab with the badge in the notebook.

The first cells set `FEATURE_SET_NAME`, `DATE_STEP` and `N_ESTIMATORS`. Defaults (medium features, every 4th date, 2000 rounds) are for a real run. For a quick check use `"small"`, `16` and `100`: that took 23 seconds on a laptop CPU.

Downloads go to `v6.0/` in the working folder (about 3.6 GB for train and validation). `.gitignore` keeps data and `.pkl` files out of git.

## Notes

- Numerai only serves `v6.0` now. The earlier `v5.0` and `v4.3` files in the original notebook no longer exist.
- The Meta Model file is not in the `v6.0` file list, so the notebook scores contribution against the `lgbm_jupiter_60` benchmark instead. That is a stand-in for MMC, not MMC.
- Model uploads: check the Python version in the upload dialog against [numerai-predict](https://github.com/numerai/numerai-predict) before uploading the `.pkl`.
