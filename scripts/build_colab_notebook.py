"""Build notebooks/colab_multitarget_v1.ipynb.

    python scripts/build_colab_notebook.py

Edit the cells in this file, not the .ipynb, then rebuild. The notebook only trains and scores models on
Numerai's public v6.0 data. It never uploads anything to Numerai and needs no Numerai API key.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "colab_multitarget_v1.ipynb"

REPO = "dpeck12/numerai"
BADGE = (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
         f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/colab_multitarget_v1.ipynb)")

SETUP_NOTE = """
## Before you run it

1. **Private repo.** In Colab open the key icon (Secrets) and add a `GITHUB_TOKEN` secret: a fine-grained token with
   read-only Contents access to this one repo, with notebook access switched on. It is never printed and is removed from
   the clone's remote after cloning. Not needed once the repo is public.
2. **No Numerai key needed.** The data is public and nothing here uploads to Numerai.
3. **Runtime.** The free CPU runtime is enough (about 12 GB RAM). Expect roughly 1 to 2 hours in total and a 3.6 GB data
   download. Each run is appended to `results/experiments.csv` as it finishes, so if the session drops, rerun from the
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


CELLS = [
    md(f"""
# multitarget_v1: does blending several 60-day targets beat the single target?

{BADGE}

Issue #4. Earlier runs on `small` features with 200 trees (see `docs/PLAN.md`) found no clear gain from other targets
and suggested `target` + `target_eleven_60` might add about 0.0015. This is the first test on the shipping settings
(`all` features, 600 trees, 3 seeds per target), with the same neutralising as `classic_v1`.
{SETUP_NOTE}"""),
    code(PRELUDE),
    md("## 1. Get the code"),
    code(CLONE),
    md("## 2. Offline tests (no data needed)"),
    code('sh(f"{PY} -m pytest -q -p no:cacheprovider tests")'),
    md("## 3. Download the data and score Numerai's benchmark on the dev dates\n\nThis downloads about 3.6 GB the first "
       "time. Expect the benchmark near CORR 0.037."),
    code('sh(f"{PY} run.py reference --val-date-step 4")'),
    md("## 4. The three runs\n\nControl, blend A and a four-target blend. Each logs two rows (not neutralised, neutralised)."),
    code(RUNS),
    md("## 5. Results"),
    code(SUMMARY),
    md(RULE),
    md("## 6. Keep the results"),
    code(DOWNLOAD),
]


def main() -> None:
    nb = {
        "cells": CELLS,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
