# CreditLens — Default Probability and Loss Given Default

[![CI](https://github.com/Zenish2001/CreditLens/actions/workflows/ci.yml/badge.svg)](https://github.com/Zenish2001/CreditLens/actions/workflows/ci.yml)

**INFO7374 Trading System Engineering — Final Project**
Dataset: `Lecture04_Synthetic_Credit_Risk_Dataset.csv` (1,000 × 202)

Predicting two credit-risk quantities from 200 anonymised features:

- **PD** — `Default_Probability`, the chance a borrower defaults
- **LGD** — `Loss_Given_Default`, the fraction of exposure lost if they do

Together these give **Expected Loss = PD × LGD × EAD**, the quantity a lender
actually prices against.

---

## Quick start

```bash
# 1. Environment (uv-managed, pinned)
uv venv --python cpython-3.12-macos-aarch64 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# macOS only: XGBoost needs the OpenMP runtime
brew install libomp

# 2. Launch the app
.venv/bin/streamlit run app/main.py
```

The app loads pre-trained models from `artifacts/`, so it starts instantly.
To regenerate everything from scratch, run the notebooks in order.

Only the selected-feature models are committed. The full-feature models are
large and are recreated by notebook 03.

## Tests

```bash
.venv/bin/pip install pytest ruff
.venv/bin/python -m pytest
```

The suite checks the data contract (shape, 0/1 features, a reproducible split),
the metric and selection helpers, that each shipped model reproduces its
leaderboard score on the held-out split, and every page of the Streamlit app.
GitHub Actions runs it, plus a lint and a notebook-validity check, on every push.

---

## Repository layout

```
├── data/                   Lecture04_Synthetic_Credit_Risk_Dataset.csv
├── notebooks/
│   ├── 01_EDA.ipynb                  Data verification, targets, signal screen
│   ├── 02_Feature_Selection.ipynb    Ridge / LASSO / ElasticNet / LARS
│   └── 03_Models_RF_XGBoost.ipynb    Random Forest & XGBoost, both targets
├── src/
│   ├── config.py           Paths, seed, schema — the single source of truth
│   ├── data.py             Loading and the canonical train/test split
│   ├── eda.py              EDA computations
│   ├── modeling.py         Model factories, metrics, CV helpers
│   ├── selection.py        Penalized selectors + bootstrap stability selection
│   └── training.py         Tree-ensemble tuning and evaluation
├── app/                    Streamlit application
├── artifacts/
│   ├── models/             Serialized tuned models
│   ├── figures/            Exported figures
│   └── results/            Metrics tables, selected feature sets
├── scripts/                Notebook builders and the app smoke test
├── tests/                  pytest suite run by CI
└── .github/workflows/      CI
```

---

## How the three guideline items are addressed

**1. Model selection — Ridge, LASSO, ElasticNet, Least Angle Regression**
(`02_Feature_Selection.ipynb`)

All four are fit per target inside a `Pipeline(StandardScaler → estimator)`,
with the penalty chosen by internal cross-validation. Because a single LASSO
fit is an unstable estimate of a feature *set* at n/p ≈ 4, selection is decided
by **bootstrap stability selection**: 300 refits on random 50% subsamples,
keeping only features retained in ≥ 80% of them.

**2. Random Forest and XGBoost, two separate regression tasks**
(`03_Models_RF_XGBoost.ipynb`)

Both models are tuned by randomized search over K-fold CV and trained on **both**
the full 200 features and the selected subset — a 2×2×2 design that tests
whether selection discarded anything the trees could have used.

**3. UI** — `app/`, Streamlit.

---

## Methodology notes

- **Seed 42 everywhere**, set in `src/config.py`. The train/test split is
  derived from it, so notebooks and the app see identical partitions.
- **The 20% test set is scored exactly once**, in notebook 03. All tuning and
  selection uses cross-validation on the training split only.
- **Scaling happens inside the pipeline**, so it is refit within each CV fold
  and no test-fold statistics leak into training. This matters: the numeric
  features span an ~80× range of standard deviations.
- **Repeated K-fold (3 × 5)** is used for reporting, because at n = 800 a single
  5-fold split is too noisy to rank models on.

---

## Key results

**Feature selection** (200 features in):

| | PD | LGD |
|---|---|---|
| Retained | 8 | 5 |
| Driver overlap between targets | none — the sets are disjoint | |
| CV R², full 200 features (LASSO) | 0.556 | 0.402 |
| CV R², selected features (LASSO) | **0.574** | **0.421** |

Cutting 96% of the features *improved* accuracy. Ridge, which cannot select,
reached only 0.427 / 0.252 — the clearest argument for selection in the project.

**Final held-out test performance** (tuned XGBoost on selected features):

| Target | Test RMSE | Test MAE | Test R² |
|---|---|---|---|
| PD | 0.1156 | 0.0906 | 0.570 |
| LGD | 0.1183 | 0.0966 | 0.316 |

Feature selection improved both tree models on both targets, on CV and the
test set, and made tuning about 9× faster. XGBoost beat Random Forest on both
targets, but the trees barely improve on the linear LASSO baseline: XGBoost
only narrowly beats it on PD (test R² 0.570 vs 0.561), and LASSO is best on
LGD (0.369 vs about 0.316).

**A finding from auditing our own work.** Notebook 02's stability rule admitted
`Feature_95` for PD at 0.81 against an 0.80 threshold. A drop-column ablation in
notebook 03 shows its contribution is zero within noise — the same magnitude as
adding a known-noise control feature. PD really has **7** drivers. The
8-feature set is kept as the headline result to avoid selecting on the test set,
and the 7-feature model is flagged as the one worth deploying.

See the notebooks for full tables and figures.
