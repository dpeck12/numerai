"""Build the Colab notebooks in notebooks/ (multitarget_v1, lowexp_v1, catboost_v1, shallow_v1).

    python scripts/build_colab_notebook.py

Edit the cells in this file, not the .ipynb, then rebuild. The notebook only trains and scores models on
Numerai's public v6.0 data. It never uploads anything to Numerai and needs no Numerai API key.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"

REPO = "dpeck12/numerai"


def badge(model: str) -> str:
    return (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/colab_{model}.ipynb)")

SETUP_NOTE = """
## Before you run it

1. **No token needed.** The repo is public, so the clone cell needs no secret. (If it is ever made private again,
   add a `GITHUB_TOKEN` secret in Colab: a fine-grained, read-only token for this one repo, with notebook access on.)
2. **No Numerai key needed.** The data is public and nothing here uploads to Numerai.
3. **Runtime.** The free CPU runtime is enough (about 12 GB RAM). Expect {TIME} in total and a 3.6 GB data
   download. Keep this tab open and the computer awake: the free runtime disconnects when the tab goes away. Each run is appended to `results/experiments.csv` as it finishes, so if the session drops, rerun from the
   clone cell and only the missing runs need doing. Colab files are temporary: the last cell downloads the results.
4. **Set `FAST = True`** in the first code cell for a 5-minute smoke test (small features, few trees, one run).
"""

PRELUDE = r'''import os, subprocess, sys

FAST = False   # True = quick smoke test: small features, 50 trees, only the control run

_hidden = []   # secret values, masked in any output

def secret(name):
    """A secret from Colab Secrets (the key icon in the left bar), else the environment. Never printed."""
    value = None
    try:
        from google.colab import userdata
        value = userdata.get(name)
    except Exception:
        value = os.environ.get(name)
    if value:
        _hidden.append(value)
    return value

def sh(cmd, env=None, show=True):
    """Run a shell command, print the tail of its output (secrets masked), stop on failure."""
    if show:
        print("$", cmd)
    p = subprocess.run(cmd, shell=True, text=True, encoding="utf-8", errors="replace",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
    out = p.stdout
    for s in _hidden:
        out = out.replace(s, "***")
    print(out[-6000:])
    if p.returncode:
        raise RuntimeError(f"command failed with exit code {p.returncode}")
    return None  # output is already printed; returning it would echo it twice in a notebook cell

PY = f'"{sys.executable}"'
print("Python", sys.version.split()[0])
'''

CLONE = r'''REPO, NAME = "dpeck12/numerai", "numerai"
WORK = os.environ.get("NOTEBOOK_DIR", "/content")
path = os.path.join(WORK, NAME)
if not os.path.isdir(path):
    token = secret("GITHUB_TOKEN")  # only needed while the repo is private
    url = f"https://{token}@github.com/{REPO}.git" if token else f"https://github.com/{REPO}.git"
    sh(f'git clone -q "{url}" "{path}"', show=False)
    sh(f'git -C "{path}" remote set-url origin https://github.com/{REPO}.git', show=False)  # drop the token
os.chdir(path)
print("working in", os.getcwd())
sh(f"{PY} -m pip install -q -r requirements.txt")
os.environ["NUMERAI_DATA_DIR"] = os.path.join(WORK, "numerai-data")   # data stays out of the repo
'''

RUNS = r'''# Same shipping settings as classic_v1 (all features, 600 trees, depth 5, lr 0.02, colsample 0.1, 3 seeds per target),
# every 8th train date, scored on the same 71 dev dates. Each run logs two rows: no neutralising, and neutralised to the
# `medium` features (what classic_v1 does inside predict). The hold-out is never touched.
BASE = ("--features {feat} --date-step 8 --n-estimators {trees} --learning-rate 0.02 --max-depth 5 "
        "--colsample-bytree 0.1 --n-seeds {seeds} --neutralize 0,feat-medium:1")
feat, trees, seeds = ("small", 50, 1) if FAST else ("all", 600, 3)
base = BASE.format(feat=feat, trees=trees, seeds=seeds)

RUN_LIST = [
    ("mt1:A control (target)",                       "target"),
    ("mt1:B target+eleven_60",                       "target,target_eleven_60"),
    ("mt1:C target+eleven+sydney+camille",           "target,target_eleven_60,target_sydney_60,target_camille_60"),
]
if FAST:
    RUN_LIST = RUN_LIST[:1]

import csv
done = set()
if os.path.exists("results/experiments.csv"):
    done = {r["name"] for r in csv.DictReader(open("results/experiments.csv", encoding="utf-8"))}

for name, targets in RUN_LIST:
    if name in done and not FAST:
        print("already done, skipping:", name)
        continue
    sh(f'{PY} run.py run --name "{name}" --train-target {targets} {base}')
'''

SUMMARY = r'''import pandas as pd
pd.set_option("display.width", 200, "display.max_columns", 20)

df = pd.read_csv("results/experiments.csv")
mt = df[df["name"].str.startswith("mt1:")].copy()
cols = ["name", "neutralize", "corr_mean", "corr_sharpe", "corr_max_drawdown", "bmc_mean", "n_seeds", "seconds", "corr_dates"]
print(mt[cols].to_string(index=False))

ctrl = mt[mt["name"].str.contains("A control")]
for _, r in mt[~mt["name"].str.contains("A control")].iterrows():
    c = ctrl[ctrl["neutralize"] == r["neutralize"]]
    if len(c):
        c = c.iloc[-1]
        print(f'{r["name"]} [neutralize {r["neutralize"]}]: CORR {r["corr_mean"] - c["corr_mean"]:+.4f}, '
              f'Sharpe {r["corr_sharpe"] - c["corr_sharpe"]:+.2f}, contribution {r["bmc_mean"] - c["bmc_mean"]:+.4f} vs control')
'''

RULE = """
## How to read it (rule fixed before any result)

Compare each blend with the control on the **neutralised** rows (`feat-medium:1`), which is the shipped form.
A blend **passes** only if CORR mean is at least **+0.0010** above the control, Sharpe does not fall, and contribution does
not fall. Earlier small-feature runs (`docs/PLAN.md`) put seed noise at about 0.002 for a single seed and about 0.0002
between two 5-seed averages, so smaller gaps are not evidence. A pass is a reason to build the pickle and run the other
checks in `docs/LINEUP.md`, not a reason to upload. If nothing passes, record that and drop `multitarget_v1`.
"""

DOWNLOAD = r'''# Save the rows from this session and download them. Drop the file into results/ in the repo and ask for it to be merged.
mt.to_csv("multitarget_v1_results.csv", index=False)
try:
    from google.colab import files
    files.download("multitarget_v1_results.csv")
except Exception:
    print("Not on Colab: the file is at", os.path.abspath("multitarget_v1_results.csv"))
'''


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


# ---------------------------------------------------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------------------------------------------------

DOWNLOAD_TMPL = r'''# Save the rows from this session and download them. Drop the file into results/ in the repo and ask for it to be merged.
out.to_csv("{FILE}", index=False)
try:
    from google.colab import files
    files.download("{FILE}")
except Exception:
    print("Not on Colab: the file is at", os.path.abspath("{FILE}"))
'''

# Every notebook starts the same way: prelude, clone, tests, benchmark.
def common_head(title: str, intro: str, model: str, duration: str) -> list[dict]:
    note = SETUP_NOTE.replace("{TIME}", duration)
    return [
        md(f"# {title}\n\n{badge(model)}\n\n{intro}\n{note}"),
        code(PRELUDE),
        md("## 1. Get the code"),
        code(CLONE),
        md("## 2. Offline tests (no data needed)"),
        code('sh(f"{PY} -m pytest -q -p no:cacheprovider tests")'),
        md("## 3. Download the data and score Numerai's benchmark on the dev dates\n\nThis downloads about 3.6 GB the first "
           "time. Expect the benchmark near CORR 0.037."),
        code('sh(f"{PY} run.py reference --val-date-step 4")'),
    ]


LOAD_RESULTS = r'''import pandas as pd
pd.set_option("display.width", 220, "display.max_columns", 30)
df = pd.read_csv("results/experiments.csv")
'''

# ---------------------------------------------------------------------------------------------------------------------
# multitarget_v1 (issue #4)
# ---------------------------------------------------------------------------------------------------------------------

MT_RUNS = r'''# Same shipping settings as classic_v1 (all features, 600 trees, depth 5, lr 0.02, colsample 0.1, 3 seeds per target),
# every 8th train date, scored on the same 71 dev dates. Each run logs two rows: no neutralising, and neutralised to the
# `medium` features (what classic_v1 does inside predict). The hold-out is never touched.
BASE = ("--features {feat} --date-step 8 --n-estimators {trees} --learning-rate 0.02 --max-depth 5 "
        "--colsample-bytree 0.1 --n-seeds {seeds} --neutralize 0,feat-medium:1")
feat, trees, seeds = ("small", 50, 1) if FAST else ("all", 600, 3)
base = BASE.format(feat=feat, trees=trees, seeds=seeds)

RUN_LIST = [
    ("mt1:A control (target)",                       "target"),
    ("mt1:B target+eleven_60",                       "target,target_eleven_60"),
    ("mt1:C target+eleven+sydney+camille",           "target,target_eleven_60,target_sydney_60,target_camille_60"),
]
if FAST:
    RUN_LIST = RUN_LIST[:1]

import csv
done = set()
if os.path.exists("results/experiments.csv"):
    done = {r["name"] for r in csv.DictReader(open("results/experiments.csv", encoding="utf-8"))}

for name, targets in RUN_LIST:
    if name in done and not FAST:
        print("already done, skipping:", name)
        continue
    sh(f'{PY} run.py run --name "{name}" --train-target {targets} {base}')
'''

MT_SUMMARY = r'''import pandas as pd
pd.set_option("display.width", 200, "display.max_columns", 20)

df = pd.read_csv("results/experiments.csv")
mt = df[df["name"].str.startswith("mt1:")].copy()
out = mt
cols = ["name", "neutralize", "corr_mean", "corr_sharpe", "corr_max_drawdown", "bmc_mean", "n_seeds", "seconds", "corr_dates"]
print(mt[cols].to_string(index=False))

ctrl = mt[mt["name"].str.contains("A control")]
for _, r in mt[~mt["name"].str.contains("A control")].iterrows():
    c = ctrl[ctrl["neutralize"] == r["neutralize"]]
    if len(c):
        c = c.iloc[-1]
        print(f'{r["name"]} [neutralize {r["neutralize"]}]: CORR {r["corr_mean"] - c["corr_mean"]:+.4f}, '
              f'Sharpe {r["corr_sharpe"] - c["corr_sharpe"]:+.2f}, contribution {r["bmc_mean"] - c["bmc_mean"]:+.4f} vs control')
'''

MT_RULE = """
## How to read it (rule fixed before any result)

Compare each blend with the control on the **neutralised** rows (`feat-medium:1`), which is the shipped form.
A blend **passes** only if CORR mean is at least **+0.0010** above the control, Sharpe does not fall, and contribution does
not fall. Earlier small-feature runs (`docs/PLAN.md`) put seed noise at about 0.002 for a single seed and about 0.0002
between two 5-seed averages, so smaller gaps are not evidence. A pass is a reason to build the pickle and run the other
checks in `docs/LINEUP.md`, not a reason to upload. If nothing passes, record that and drop `multitarget_v1`.
"""

MULTITARGET = ("multitarget_v1", common_head(
    "multitarget_v1: does blending several 60-day targets beat the single target?",
    "Issue #4. Earlier runs on `small` features with 200 trees (see `docs/PLAN.md`) found no clear gain from other targets\n"
    "and suggested `target` + `target_eleven_60` might add about 0.0015. This is the first test on the shipping settings\n"
    "(`all` features, 600 trees, 3 seeds per target), with the same neutralising as `classic_v1`.",
    "multitarget_v1", "roughly 1 to 2 hours") + [
    md("## 4. The three runs\n\nControl, blend A and a four-target blend. Each logs two rows (not neutralised, neutralised)."),
    code(MT_RUNS),
    md("## 5. Results"),
    code(MT_SUMMARY),
    md(MT_RULE),
    md("## 6. Keep the results"),
    code(DOWNLOAD_TMPL.replace("{FILE}", "multitarget_v1_results.csv")),
])

# ---------------------------------------------------------------------------------------------------------------------
# lowexp_v1 (issue #5): one training, five neutralisation settings
# ---------------------------------------------------------------------------------------------------------------------

LX_RUNS = r'''# One training (classic_v1 settings: all features, 600 trees, depth 5, lr 0.02, colsample 0.1, 3 seeds, every 8th date),
# scored five ways on the same 71 dev dates. Neutralising is applied to the predictions afterwards, so one training
# gives all five rows. `feat-medium:1` is what classic_v1 ships, so it is the control. The hold-out is never touched.
NEUT = "0,feat-medium:0.5,feat-medium:1,feat-all:0.5,feat-all:1"
feat, trees, seeds = ("small", 50, 1) if FAST else ("all", 600, 3)
NAME = "lx1:lowexp"

import csv
done = set()
if os.path.exists("results/experiments.csv"):
    done = {r["name"] for r in csv.DictReader(open("results/experiments.csv", encoding="utf-8"))}

if NAME in done and not FAST:
    print("already done, skipping:", NAME)
else:
    sh(f'{PY} run.py run --name "{NAME}" --features {feat} --date-step 8 --n-estimators {trees} --learning-rate 0.02 '
       f'--max-depth 5 --colsample-bytree 0.1 --n-seeds {seeds} --neutralize {NEUT}')
'''

LX_SUMMARY = LOAD_RESULTS + r'''out = df[df["name"] == "lx1:lowexp"].copy()
cols = ["neutralize", "corr_mean", "corr_sharpe", "corr_max_drawdown", "bmc_mean", "corr_dates"]
print(out[cols].to_string(index=False))

ctrl = out[out["neutralize"] == "feat-medium:1"]
if len(ctrl):
    c = ctrl.iloc[-1]
    print("\nversus the control (feat-medium:1):")
    for _, r in out.iterrows():
        if r["neutralize"] == "feat-medium:1":
            continue
        dd = (r["corr_max_drawdown"] / c["corr_max_drawdown"] - 1) * 100 if c["corr_max_drawdown"] else float("nan")
        print(f'  {r["neutralize"]:>15}: CORR {r["corr_mean"] - c["corr_mean"]:+.4f}, Sharpe {r["corr_sharpe"] - c["corr_sharpe"]:+.2f}, '
              f'max drawdown {dd:+.0f}%, contribution {r["bmc_mean"] - c["bmc_mean"]:+.4f}')
'''

LX_RULE = """
## How to read it (rule fixed before any result)

The control is `feat-medium:1`, which is how `classic_v1` is neutralised. The hypothesis is *lower drawdown with similar CORR*,
so a setting **passes** only if all three hold against the control: CORR mean is no more than **0.0010 lower**, Sharpe does not
fall, and max drawdown is at least **25% lower**. The `0` row (no neutralising) is only for reference, and
`feat-medium:0.5` and `feat-all` rows are four tries, so the best of them is a candidate, not a proof. Max drawdown over
71 dates is noisy. A pass is a reason to build the pickle and run the other checks in `docs/LINEUP.md`. If nothing passes,
record that and drop `lowexp_v1`.
"""

LOWEXP = ("lowexp_v1", common_head(
    "lowexp_v1: does neutralising harder give a lower-drawdown model with similar CORR?",
    "Issue #5. One training on the `classic_v1` settings, scored with five neutralisation settings. Neutralising removes the\n"
    "part of a prediction that is linear in the features, which usually costs a little CORR and can cut risk.",
    "lowexp_v1", "roughly 40 to 90 minutes") + [
    md("## 4. One training, five neutralisation settings"),
    code(LX_RUNS),
    md("## 5. Results"),
    code(LX_SUMMARY),
    md(LX_RULE),
    md("## 6. Keep the results"),
    code(DOWNLOAD_TMPL.replace("{FILE}", "lowexp_v1_results.csv")),
])

# ---------------------------------------------------------------------------------------------------------------------
# catboost_v1 (issue #6): LightGBM + a small CatBoost
# ---------------------------------------------------------------------------------------------------------------------

CB_RUNS = r'''# LightGBM on classic_v1 settings (all features, 600 trees, 3 seeds, every 8th date) plus ONE CatBoost on the `medium`
# features (600 iterations, depth 6, learning rate 0.05, rsm 0.1, trained on `target`). The two are rank-averaged with
# CatBoost weights 0, 0.3, 0.5 and 1 (weight 0 is the LightGBM-only control, weight 1 is CatBoost alone). Each weight is scored
# unneutralised and neutralised to `medium`, so one run gives eight rows. The hold-out is never touched.
feat, trees, seeds = ("small", 50, 1) if FAST else ("all", 600, 3)
cb_iter = 40 if FAST else 600
NAME = "cb1:lgbm+catboost"

import csv
done = set()
if os.path.exists("results/experiments.csv"):
    done = {r["name"] for r in csv.DictReader(open("results/experiments.csv", encoding="utf-8"))}

if NAME in done and not FAST:
    print("already done, skipping:", NAME)
else:
    sh(f'{PY} run.py run --name "{NAME}" --features {feat} --date-step 8 --n-estimators {trees} --learning-rate 0.02 '
       f'--max-depth 5 --colsample-bytree 0.1 --n-seeds {seeds} --neutralize 0,feat-medium:1 '
       f'--extra-models catboost --extra-weight 0,0.3,0.5,1 --cb-features {"small" if FAST else "medium"} '
       f'--cb-iterations {cb_iter} --cb-depth 6 --cb-learning-rate 0.05 --cb-rsm 0.1')
'''

CB_SUMMARY = LOAD_RESULTS + r'''out = df[df["name"] == "cb1:lgbm+catboost"].copy()
cols = ["extra_weight", "neutralize", "corr_mean", "corr_sharpe", "corr_max_drawdown", "bmc_mean", "seconds", "corr_dates"]
print(out[cols].to_string(index=False))

ctrl = out[(out["extra_weight"] == 0) & (out["neutralize"] == "feat-medium:1")]
if len(ctrl):
    c = ctrl.iloc[-1]
    print("\nneutralised rows versus LightGBM alone:")
    for _, r in out[(out["neutralize"] == "feat-medium:1") & (out["extra_weight"] > 0)].iterrows():
        print(f'  catboost weight {r["extra_weight"]}: CORR {r["corr_mean"] - c["corr_mean"]:+.4f}, '
              f'Sharpe {r["corr_sharpe"] - c["corr_sharpe"]:+.2f}, contribution {r["bmc_mean"] - c["bmc_mean"]:+.4f}')
'''

CB_RULE = """
## How to read it (rule fixed before any result)

Compare the **neutralised** rows (`feat-medium:1`) with the weight-0 row (LightGBM alone). A blend **passes** only if CORR
mean is at least **+0.0010** above LightGBM alone, Sharpe does not fall, and contribution does not fall. Weights 0.3 and 0.5
are two tries, so take the better one as a candidate, not a proof. The weight-1 row is for information (is CatBoost alone
any good?). A pass is a reason to build the pickle and run the other checks in `docs/LINEUP.md`, including the one that
matters most for this model: its live predictions must have rank correlation below 0.9 with `classic_v1`. If nothing
passes, record that and drop `catboost_v1`.
"""

CATBOOST = ("catboost_v1", common_head(
    "catboost_v1: does adding a small CatBoost to LightGBM add useful diversity?",
    "Issue #6. Several of the old models on the account were CatBoost and scored best of that old group. This tests one\n"
    "CatBoost on the `medium` features, rank-averaged with the `classic_v1`-style LightGBM. CatBoost support was added to\n"
    "the harness for this (`--extra-models catboost`).",
    "catboost_v1", "roughly 60 to 120 minutes") + [
    md("## 4. LightGBM plus CatBoost, four blend weights"),
    code(CB_RUNS),
    md("## 5. Results"),
    code(CB_SUMMARY),
    md(CB_RULE),
    md("## 6. Keep the results"),
    code(DOWNLOAD_TMPL.replace("{FILE}", "catboost_v1_results.csv")),
])

# ---------------------------------------------------------------------------------------------------------------------
# shallow_v1 (issue #7): shallower trees on medium features
# ---------------------------------------------------------------------------------------------------------------------

SH_RUNS = r'''# Shallower trees on the `medium` features, trained on every 4th date and 3 seeds, the same date step and seeds as the
# classic_v1 dev run. Two depths. The scores are compared with that stored classic_v1 row (all features, depth 5), so
# there is no control to retrain here. The hold-out is never touched.
BASE = ("--features {feat} --date-step 4 --n-estimators {trees} --learning-rate 0.02 --max-depth {depth} "
        "--colsample-bytree 0.1 --n-seeds {seeds} --neutralize 0,feat-medium:1")
RUN_LIST = [
    ("sh1:medium depth 3", dict(feat="medium", trees=800, depth=3, seeds=3)),
    ("sh1:medium depth 4", dict(feat="medium", trees=700, depth=4, seeds=3)),
]
if FAST:
    RUN_LIST = [(n, dict(feat="small", trees=50, depth=d["depth"], seeds=1)) for n, d in RUN_LIST[:1]]

import csv
done = set()
if os.path.exists("results/experiments.csv"):
    done = {r["name"] for r in csv.DictReader(open("results/experiments.csv", encoding="utf-8"))}

for name, kw in RUN_LIST:
    if name in done and not FAST:
        print("already done, skipping:", name)
        continue
    sh(f'{PY} run.py run --name "{name}" {BASE.format(**kw)}')
'''

SH_SUMMARY = LOAD_RESULTS + r'''out = df[df["name"].str.startswith("sh1:")].copy()
cols = ["name", "neutralize", "corr_mean", "corr_sharpe", "corr_max_drawdown", "bmc_mean", "seconds", "corr_dates"]
print(out[cols].to_string(index=False))

ref = df[df["name"].str.startswith("ship:classic_v1")]
if len(ref):
    c = ref.iloc[0]
    print(f'\nclassic_v1 stored dev row: CORR {c["corr_mean"]:.4f}, Sharpe {c["corr_sharpe"]:.2f}, contribution {c["bmc_mean"]:.4f}')
    for _, r in out[out["neutralize"] == "feat-medium:1"].iterrows():
        print(f'  {r["name"]}: CORR {r["corr_mean"] - c["corr_mean"]:+.4f}, Sharpe {r["corr_sharpe"] - c["corr_sharpe"]:+.2f}, '
              f'contribution {r["bmc_mean"] - c["bmc_mean"]:+.4f} vs classic_v1, {r["seconds"]:.0f}s for the run')
'''

SH_RULE = """
## How to read it (rule fixed before any result)

The hypothesis is *matches `classic_v1` at lower cost*. A depth **passes** if, on the neutralised row, CORR mean is no more
than **0.0010 below** the stored `classic_v1` dev row (CORR 0.0330), Sharpe is no more than **0.10 below** it (2.17), and
contribution is no more than **0.0010 below** it. The classic_v1 row trained on `all` features and the runs here on `medium`,
so a small gap either way is expected. Be honest about what a pass buys: a model this close to `classic_v1` will probably
fail the rank-correlation rule in `docs/LINEUP.md` (below 0.9 with `classic_v1`), so a pass here is more likely to
mean *cheaper to retrain* than *worth a new slot*. If both depths fail, record it and drop `shallow_v1`.
"""

SHALLOW = ("shallow_v1", common_head(
    "shallow_v1: do shallower trees on medium features match classic_v1 at lower cost?",
    "Issue #7. Expected to be close to the control, so the interesting result is how little is lost, not a gain.",
    "shallow_v1", "roughly 30 to 60 minutes") + [
    md("## 4. Two depths"),
    code(SH_RUNS),
    md("## 5. Results"),
    code(SH_SUMMARY),
    md(SH_RULE),
    md("## 6. Keep the results"),
    code(DOWNLOAD_TMPL.replace("{FILE}", "shallow_v1_results.csv")),
])

ALL = [MULTITARGET, LOWEXP, CATBOOST, SHALLOW]


def main() -> None:
    NOTEBOOKS.mkdir(exist_ok=True)
    for model, cells in ALL:
        nb = {
            "cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        out = NOTEBOOKS / f"colab_{model}.ipynb"
        out.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
        print("wrote", out)


if __name__ == "__main__":
    main()
