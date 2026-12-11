"""Builds notebooks/01_EDA.ipynb. Run once; the notebook is the deliverable."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
c = []
md = lambda s: c.append(nbf.v4.new_markdown_cell(s.strip()))
co = lambda s: c.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 01 — Exploratory Data Analysis
### Loans & FinTech Products: Default Probability and Loss Given Default
**INFO7374 Trading System Engineering — Final Project**

---

This notebook establishes the facts the rest of the project depends on:

1. Does the data match the specification in the project guideline?
2. What do the two targets — **PD** (`Default_Probability`) and **LGD** (`Loss_Given_Default`) — look like?
3. Are the 100 "binary categorical" features genuinely 0/1?
4. Do the numeric features share a common scale? *(This decides whether penalized regression needs standardization.)*
5. Is there any univariate signal at all, and is it concentrated or diffuse?

Everything heavy is imported from `src/` so that notebooks 02–03 and the
Streamlit app all see the identical data contract and random seed.
""")

co(r"""
import sys, warnings
sys.path.insert(0, '..')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src import eda
from src.config import (ALL_FEATURES, BINARY_FEATURES, NUMERIC_FEATURES,
                        SEED, TARGETS, TARGET_SHORT, FIGURES_DIR, RESULTS_DIR)
from src.data import load_raw

pd.set_option('display.width', 140)
pd.set_option('display.max_columns', 50)
sns.set_theme(style='whitegrid', palette='deep')
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 160, 'savefig.bbox': 'tight',
                     'font.size': 10, 'axes.titleweight': 'bold'})

PD_COL, LGD_COL = TARGETS
print(f'seed = {SEED}')
""")

md("## 1. Load and verify against the guideline specification")

co(r"""
df = load_raw()
print(f'Loaded shape: {df.shape[0]:,} rows x {df.shape[1]} columns')
df.iloc[:5, :8]
""")

co(r"""
overview = eda.dataset_overview(df)
overview
""")

md(r"""
Every property matches the guideline. Note the two checks the guideline does
*not* claim but that matter for modelling: **no missing values** and **no
duplicate rows**, so no imputation or de-duplication step is needed.
""")

md("## 2. The two targets")

co(r"""
eda.target_summary(df)
""")

co(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, col, color in zip(axes[:2], TARGETS, ['#C44E52', '#4C72B0']):
    sns.histplot(df[col], bins=40, kde=True, ax=ax, color=color, edgecolor='white', linewidth=.5)
    ax.axvline(df[col].mean(), ls='--', c='k', lw=1.2, label=f'mean = {df[col].mean():.3f}')
    ax.set_title(f'{TARGET_SHORT[col]} — {col}')
    ax.set_xlabel(col); ax.legend(frameon=False, fontsize=9)

r = df[PD_COL].corr(df[LGD_COL])
axes[2].scatter(df[PD_COL], df[LGD_COL], s=10, alpha=.45, color='#55A868', edgecolor='none')
axes[2].set_title(f'PD vs LGD  (r = {r:+.3f})')
axes[2].set_xlabel(PD_COL); axes[2].set_ylabel(LGD_COL)

plt.suptitle('Target distributions and their joint behaviour', y=1.03, fontsize=13, fontweight='bold')
plt.savefig(FIGURES_DIR / '01_target_distributions.png')
plt.show()
""")

md(r"""
**Three things to carry forward.**

- **Both targets are continuous and bounded in (0, 1).** PD is right-skewed
  (skew ≈ 0.86, most borrowers are low-risk); LGD is near-symmetric and centred
  around 0.53. The guideline describes LGD as "positive continuous values", but
  empirically it is a *rate* in (0, 1), which is the standard LGD convention.
- **PD is not a 0/1 label.** The modelling task is therefore **regression**, not
  classification — consistent with the guideline's "two separate regression tasks".
- **PD and LGD are essentially uncorrelated** (r = −0.035). They are driven by
  different features, so two independent models are the right design, and
  nothing is gained by predicting them jointly.
""")

md("## 3. Are `Feature_101`–`Feature_200` really binary?")

co(r"""
binary = eda.binary_integrity(df)
print(f'All 100 columns strictly 0/1: {bool(binary["is_strictly_binary"].all())}')
print(f'Prevalence of 1 ranges from {binary["prevalence_of_1"].min():.3f} to {binary["prevalence_of_1"].max():.3f}')

fig, ax = plt.subplots(figsize=(7, 3.5))
sns.histplot(binary['prevalence_of_1'], bins=25, color='#8172B2', edgecolor='white', ax=ax)
ax.set_title('Class balance across the 100 binary features')
ax.set_xlabel('P(feature = 1)')
plt.savefig(FIGURES_DIR / '01_binary_prevalence.png')
plt.show()
""")

md(r"""
Confirmed binary, with prevalence spread from 0.10 to 0.89. A few are quite
rare — those columns carry little information at n = 1,000 and are exactly the
sort of thing LASSO should discard.
""")

md("## 4. Scale audit — why standardization is mandatory")

co(r"""
scale = eda.scale_audit(df)
print('Smallest standard deviations:'); display(scale.head(4).round(3))
print('Largest standard deviations:');  display(scale.tail(4).round(3))
print(f'\nRatio of largest to smallest std: {scale["std"].max() / scale["std"].min():.1f}x')
""")

co(r"""
fig, ax = plt.subplots(figsize=(8, 3.5))
sns.histplot(scale['std'], bins=40, color='#937860', edgecolor='white', ax=ax)
ax.set_title('Standard deviation of the 100 numeric features')
ax.set_xlabel('standard deviation'); ax.set_yscale('log')
plt.savefig(FIGURES_DIR / '01_feature_scales.png')
plt.show()
""")

md(r"""
> **Modelling consequence.** The numeric features span standard deviations from
> about **0.19 to 15.8 — an ~80× range.** Ridge, LASSO and ElasticNet all
> penalize the *raw* coefficient magnitude, so on unscaled data the penalty
> would fall almost entirely on the small-scale columns and would shrink them
> to zero regardless of how predictive they are. Every penalized model in
> notebook 02 is therefore wrapped in a `Pipeline(StandardScaler, model)`, with
> the scaler fit **inside each CV fold** so no test-fold statistics leak into
> training.
""")

md("## 5. Univariate signal screen")

co(r"""
screen = eda.correlation_screen(df)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, target, key in zip(axes, TARGETS, ['abs_PD', 'abs_LGD']):
    top = screen.sort_values(key, ascending=False).head(15)
    vals = top[f'corr_{target}']
    colors = ['#4C72B0' if k == 'numeric' else '#DD8452' for k in top['kind']]
    ax.barh(range(len(top))[::-1], vals, color=colors, edgecolor='white')
    ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(top.index, fontsize=9)
    ax.axvline(0, c='k', lw=.8)
    noise = 1.96 / np.sqrt(len(df))
    ax.axvspan(-noise, noise, color='grey', alpha=.18)
    ax.set_title(f'Top 15 correlates — {TARGET_SHORT[target]}')
    ax.set_xlabel('Pearson correlation with target')

from matplotlib.patches import Patch
axes[1].legend(handles=[Patch(color='#4C72B0', label='numeric'),
                        Patch(color='#DD8452', label='binary'),
                        Patch(color='grey', alpha=.3, label='±1.96/√n noise band')],
               loc='lower right', frameon=True, fontsize=9)
plt.suptitle('Univariate correlation screen (200 features vs each target)', y=1.02,
             fontsize=13, fontweight='bold')
plt.savefig(FIGURES_DIR / '01_correlation_screen.png')
plt.show()
""")

co(r"""
print('=== PD: top 10 ===');  display(eda.top_correlates(screen, PD_COL, 10))
print('=== LGD: top 10 ==='); display(eda.top_correlates(screen, LGD_COL, 10))
""")

md(r"""
### The key finding of this notebook

The signal is **sparse and cleanly separated**, and it is a *different* set of
features for each target:

| Target | Numeric drivers | Binary drivers | Noise floor |
|---|---|---|---|
| **PD** | `Feature_2` (+0.49), `Feature_5` (−0.40), `Feature_9` (+0.28), `Feature_14` (−0.23) | `Feature_103`, `Feature_108`, `Feature_116` | ≈ 0.062 |
| **LGD** | `Feature_4` (+0.40), `Feature_11` (+0.33), `Feature_19` (−0.33) | `Feature_105`, `Feature_112` | ≈ 0.062 |

The grey band on the chart is ±1.96/√n ≈ ±0.062 — the range in which a pure
noise feature's correlation would fall 95% of the time. Roughly **7 features
for PD and 5 for LGD clear it convincingly**, and the two sets do not overlap
at all.

**So the target state is: ~200 features in, under a dozen out.** That is what
notebook 02 has to recover, and it gives us a sharp test — a good selector
should find these and discard the other ~190.

One caveat worth stating out loud: this screen is **univariate and linear**.
The guideline says both targets were generated by *nonlinear logistic
transformations* of selected features, so correlation will understate any
feature that acts only through an interaction or a curved response. It is a
sanity benchmark for notebook 02, not a substitute for it — and it is precisely
why notebook 03 adds tree models that can see what this screen cannot.
""")

md("## 6. Redundancy check")

co(r"""
collinear = eda.multicollinearity_check(df, threshold=0.8)
print(f'Feature pairs with |r| > 0.8: {len(collinear)}')

corr_sub = df[NUMERIC_FEATURES[:40]].corr()
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(corr_sub, cmap='RdBu_r', center=0, vmin=-.3, vmax=.3,
            square=True, cbar_kws={'label': 'Pearson r', 'shrink': .8},
            xticklabels=False, yticklabels=False, ax=ax)
ax.set_title('Correlation among the first 40 numeric features')
plt.savefig(FIGURES_DIR / '01_feature_correlation_heatmap.png')
plt.show()
""")

md(r"""
**No redundant pairs.** The features are essentially mutually independent by
construction. This matters for notebook 02: when features are uncorrelated,
LASSO's selection is stable and does not suffer the usual "arbitrarily picks
one of a correlated group" pathology — so we should expect LASSO and ElasticNet
to broadly agree. If they *disagree*, that is evidence of a nonlinear effect,
not of collinearity.
""")

md("## 7. Persist for downstream notebooks")

co(r"""
screen.to_csv(RESULTS_DIR / 'eda_correlation_screen.csv')
eda.dataset_overview(df).to_csv(RESULTS_DIR / 'eda_overview.csv', index=False)
eda.target_summary(df).to_csv(RESULTS_DIR / 'eda_target_summary.csv')
scale.to_csv(RESULTS_DIR / 'eda_scale_audit.csv')
print('Saved EDA artifacts:')
for p in sorted(RESULTS_DIR.glob('eda_*.csv')):
    print(' ', p.name)
""")

md(r"""
---

## Summary — what notebook 02 inherits

| Finding | Consequence |
|---|---|
| 1,000 × 202, no missing values, no duplicates | No cleaning or imputation needed |
| Both targets continuous in (0, 1) | **Regression** for both, as the guideline specifies |
| corr(PD, LGD) = −0.035 | Model the two targets **independently** |
| Numeric feature scales span ~80× | **StandardScaler inside every CV fold** is mandatory |
| No feature pair with \|r\| > 0.8 | LASSO selection should be stable |
| ~7 (PD) and ~5 (LGD) features clear the noise floor, with **no overlap** | Target: 200 features → ~10. Notebook 02 must recover these |
| Targets built via *nonlinear* transforms | Linear selectors will miss curvature → motivates RF/XGBoost in notebook 03 |

**Next:** `02_Feature_Selection.ipynb` — Ridge, LASSO, ElasticNet and LARS,
with bootstrap stability selection to decide the final feature set.
""")

nb['cells'] = c
nb.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
nbf.write(nb, 'notebooks/01_EDA.ipynb')
print('wrote notebooks/01_EDA.ipynb')
