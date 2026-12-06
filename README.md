# numerai

Experiments for the [Numerai](https://numer.ai) Classic tournament (account `dtp12`). Goal: train better models without heavy compute, see [docs/PLAN.md](docs/PLAN.md).

## What is here

| File | What it is |
|---|---|
| `hello_numerai.ipynb` | Numerai's "Hello Numerai" starter, ported to the `v6.0` dataset (`numerai_ticker` and `date` instead of `id` and `era`, LightGBM, 90 day embargo). Ran end to end on 6 Dec 2026 with the quick settings below. |
| `requirements.txt` | Package versions tested on Python 3.12. |
| `docs/PLAN.md` | Plan for low-compute model improvements. |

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
