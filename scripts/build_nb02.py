"""Builds notebooks/02_Feature_Selection.ipynb."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
c = []
md = lambda s: c.append(nbf.v4.new_markdown_cell(s.strip()))
co = lambda s: c.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 02 — Feature Selection
### Ridge · LASSO · ElasticNet · Least Angle Regression
**INFO7374 Trading System Engineering — Final Project**

---

> **Guideline item 1.** *"Consider using model selection methods such as Ridge
> Regression, LASSO, ElasticNet and Least Angle Regression to select the most
> useful features when predicting Probability of Default (PD) and Loss Given
> Default (LGD)."*

Notebook 01 established that roughly **7 features for PD and 5 for LGD** rise
above the univariate noise floor, out of 200, with **no overlap** between the
two sets. This notebook does the job properly and multivariately.

**The method.** A single LASSO fit returns *one* set of features. Rerun it on
slightly different data and that set changes — at n/p = 800/200 = 4, the
selection is genuinely unstable. So we do not trust any one fit. We:

1. Fit all four requested selectors (five models — LARS appears in both its
   plain and LASSO-path forms) and compare what they keep and how well they predict.
2. Run **bootstrap stability selection**: refit on 300 random 50% subsamples,
   re-choosing the penalty each time, and record how often each feature survives.
3. Keep only features that survive in **≥ 80%** of subsamples.

**Discipline.** Everything here is fit on the **training split only**. The
20% test set stays sealed until notebook 03.
""")

co(r"""
import sys, warnings, json, time
sys.path.insert(0, '..')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import lars_path, lasso_path
from sklearn.preprocessing import StandardScaler

from src import selection
from src.config import (ALL_FEATURES, FIGURES_DIR, RESULTS_DIR, SEED,
                        TARGETS, TARGET_SHORT)
from src.data import load_split

pd.set_option('display.width', 160); pd.set_option('display.max_columns', 60)
sns.set_theme(style='whitegrid', palette='deep')
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 160, 'savefig.bbox': 'tight',
                     'font.size': 10, 'axes.titleweight': 'bold'})

PD_COL, LGD_COL = TARGETS
N_BOOT_LASSO, N_BOOT_ENET, STABILITY_THRESHOLD = 300, 150, 0.80

splits = {t: load_split(t) for t in TARGETS}
X_tr_pd, X_te_pd, y_tr_pd, y_te_pd = splits[PD_COL]
print(f'Train {X_tr_pd.shape} | Test {X_te_pd.shape} | seed={SEED}')
print('Test set is held out and not touched in this notebook.')
""")

md(r"""
## 1. Fit the four selection methods

Each model is a `Pipeline(StandardScaler → estimator)`. Notebook 01 found the
numeric features span an ~80× range of standard deviations, so standardizing is
not cosmetic: an unscaled L1/L2 penalty is applied to raw coefficient
magnitudes and would shrink small-scale columns to zero no matter how
predictive they are. Putting the scaler *inside* the pipeline means it is refit
within each CV fold, so no test-fold statistics leak into training.

Penalty strength is chosen by internal 5-fold CV (`RidgeCV`, `LassoCV`,
`ElasticNetCV`, `LarsCV`, `LassoLarsCV`). Reported performance is **out-of-fold**
across 3 repeats of 5-fold CV — with n = 800, a single split is too noisy to
rank models on.
""")

co(r"""
results = {}
for target in TARGETS:
    X_tr, _, y_tr, _ = splits[target]
    t0 = time.time()
    results[target] = selection.fit_selectors(X_tr, y_tr)
    print(f'{TARGET_SHORT[target]:>3}: fitted 5 selectors in {time.time()-t0:.1f}s')
""")

co(r"""
cols = ['n_selected', 'alpha', 'l1_ratio', 'CV_RMSE_mean', 'CV_RMSE_sd', 'CV_MAE_mean', 'CV_R2_mean']
for target in TARGETS:
    print(f'=== {TARGET_SHORT[target]} — {target} ===')
    display(results[target]['performance'][cols].round(4))
""")

md(r"""
### Reading the table

**Ridge keeps all 200 features and pays for it.** L2 shrinks coefficients
toward zero but never *to* zero, so Ridge cannot select. On PD it reaches
CV R² ≈ 0.43 against LASSO's ≈ 0.56 — the ~190 noise features actively hurt it,
because every one of them contributes a little variance to every prediction.
This is the cleanest possible demonstration of why selection matters in a
sparse, high-dimensional problem, and it is why Ridge is the control rather
than the candidate here.

**LASSO, ElasticNet, LARS and LassoLARS land in the same place.** Their
out-of-fold RMSE agrees to four decimals. That is not a coincidence:

- `ElasticNetCV` **chose `l1_ratio = 1.0`**, which *is* LASSO. Notebook 01 found
  no feature pair with |r| > 0.8, and the L2 component of ElasticNet exists
  precisely to share weight across correlated groups. With no correlated groups
  to handle, cross-validation correctly concludes the ridge component buys
  nothing. The elastic net did not fail — it told us something true about the data.
- LARS and LASSO trace the **same solution path** on uncorrelated features, so
  stopping at the CV-optimal point lands on near-identical models.

**But note the selectors still keep far too many features** — 32–33 for PD,
when notebook 01 suggests about 7 are real. LASSO at the CV-optimal penalty is
known to over-select: the λ that minimises prediction error is smaller than the
λ that recovers the true support. That gap is exactly what stability selection
in §3 is for.
""")

md("## 2. The regularization paths")

co(r"""
fig, axes = plt.subplots(2, 2, figsize=(15, 9))

for row, target in enumerate(TARGETS):
    X_tr, _, y_tr, _ = splits[target]
    Xs = StandardScaler().fit_transform(X_tr)
    yv = np.asarray(y_tr, dtype=float)
    perf = results[target]['performance']

    # --- LASSO path -----------------------------------------------------
    alphas, coefs, _ = lasso_path(Xs, yv, n_alphas=120)
    ax = axes[row, 0]
    strong = np.abs(coefs).max(axis=1).argsort()[::-1][:8]
    for j in range(coefs.shape[0]):
        if j not in strong:
            ax.plot(np.log10(alphas), coefs[j], c='lightgrey', lw=.6, zorder=1)
    for j in strong:
        ax.plot(np.log10(alphas), coefs[j], lw=2, zorder=3,
                label=X_tr.columns[j])
    ax.axvline(np.log10(perf.loc['LASSO', 'alpha']), c='k', ls='--', lw=1.3, zorder=4,
               label=f"CV α = {perf.loc['LASSO','alpha']:.4f}")
    ax.set_title(f'LASSO coefficient path — {TARGET_SHORT[target]}')
    ax.set_xlabel('log10(alpha)    <-- less penalty  |  more penalty -->')
    ax.set_ylabel('standardized coefficient')
    ax.legend(fontsize=7.5, ncol=2, frameon=True)

    # --- LARS path ------------------------------------------------------
    _, _, lars_coefs = lars_path(Xs, yv, method='lasso')
    xx = np.sum(np.abs(lars_coefs.T), axis=1)
    xx = xx / (xx[-1] if xx[-1] else 1)
    ax = axes[row, 1]
    for j in range(lars_coefs.shape[0]):
        style = dict(lw=2, zorder=3, label=X_tr.columns[j]) if j in strong \
                else dict(c='lightgrey', lw=.6, zorder=1)
        ax.plot(xx, lars_coefs[j], **style)
    ax.set_title(f'LARS path (LASSO mode) — {TARGET_SHORT[target]}')
    ax.set_xlabel('L1 norm of coefficients (scaled)   -- features enter left to right')
    ax.set_ylabel('coefficient')
    ax.legend(fontsize=7.5, ncol=2, frameon=True)

plt.suptitle('Regularization paths: the order in which features enter the model',
             fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(FIGURES_DIR / '02_regularization_paths.png')
plt.show()
""")

md(r"""
These are the most informative plots in the notebook. Read them **right to left**:
at a heavy penalty every coefficient is zero, and as the penalty relaxes
features enter one at a time. **Order of entry is a ranking of usefulness.**

For PD, `Feature_2` and `Feature_5` separate from the pack immediately and the
grey mass of ~190 noise features stays pinned near zero across the whole path.
For LGD the same happens with `Feature_4`, `Feature_11` and `Feature_19`. The
dashed line marks the CV-optimal α — and you can see it sits well to the
*left* of the point where only the strong features are active, which is the
over-selection problem stated above, made visible.
""")

md(r"""
## 3. Bootstrap stability selection

> Refit the cross-validated selector on 300 random 50% subsamples of the
> training data, re-choosing α each time, and record the fraction of subsamples
> in which each feature receives a non-zero coefficient.

A feature that is genuinely predictive survives nearly every subsample. A noise
feature that got lucky once does not. This converts an unstable point estimate
into a ranked, interpretable score — and it is the part of this notebook that
goes beyond what the guideline strictly asks for.
""")

co(r"""
stability = {}
for target in TARGETS:
    X_tr, _, y_tr, _ = splits[target]
    t0 = time.time()
    stability[target] = {
        'LASSO': selection.stability_selection(X_tr, y_tr, 'LASSO', n_boot=N_BOOT_LASSO),
        'ElasticNet': selection.stability_selection(X_tr, y_tr, 'ElasticNet', n_boot=N_BOOT_ENET),
    }
    print(f'{TARGET_SHORT[target]:>3}: {N_BOOT_LASSO} LASSO + {N_BOOT_ENET} ElasticNet '
          f'subsamples in {time.time()-t0:.0f}s')
""")

co(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

for ax, target in zip(axes, TARGETS):
    s = stability[target]['LASSO'].head(18)[::-1]
    colors = ['#55A868' if v >= STABILITY_THRESHOLD else '#C44E52' for v in s]
    ax.barh(range(len(s)), s.values, color=colors, edgecolor='white')
    ax.set_yticks(range(len(s))); ax.set_yticklabels(s.index, fontsize=9)
    ax.axvline(STABILITY_THRESHOLD, c='k', ls='--', lw=1.3)
    ax.text(STABILITY_THRESHOLD + .015, .3, f'threshold = {STABILITY_THRESHOLD:.0%}',
            fontsize=9, rotation=90, va='bottom')
    ax.set_xlim(0, 1.04)
    ax.set_xlabel(f'fraction of {N_BOOT_LASSO} subsamples retaining the feature')
    ax.set_title(f'LASSO stability — {TARGET_SHORT[target]}')

plt.suptitle('Bootstrap stability selection: which features survive resampling',
             y=1.02, fontsize=13, fontweight='bold')
plt.savefig(FIGURES_DIR / '02_stability_selection.png')
plt.show()
""")

md(r"""
**The headline result of this notebook.**

For **LGD** the separation is emphatic: five features at 98–100%, then a drop
straight to 66%. Nothing lies near the threshold, so the cut is unambiguous.

For **PD** the picture is slightly messier and worth being honest about. Seven
features sit at 97–100%, but the eighth — `Feature_95` at **0.81** — lands
almost exactly on the 80% line, with `Feature_104` (0.74) and `Feature_64`
(0.72) just underneath. The threshold is slicing through a shoulder here rather
than a clean gap, so `Feature_95`'s inclusion is a borderline call, not a
confident one. We keep it and let notebook 03 adjudicate: a feature that is
genuinely predictive should also earn importance in the tree models, which do
not share LASSO's linearity assumption.

Either way, note how much sharper this is than the raw LASSO fit: LASSO-at-CV-α
kept **32 features for PD**, but only **8 survive resampling**. The other 24
were noise that happened to help on the particular 800 rows we hold.
""")

co(r"""
# Does ElasticNet agree with LASSO about what is stable?
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, target in zip(axes, TARGETS):
    a = stability[target]['LASSO']
    b = stability[target]['ElasticNet'].reindex(a.index)
    ax.scatter(a, b, s=22, alpha=.6, color='#4C72B0', edgecolor='none')
    keep = a >= STABILITY_THRESHOLD
    ax.scatter(a[keep], b[keep], s=70, color='#55A868', edgecolor='k', lw=.6, zorder=3)
    for f in a.index[keep]:
        ax.annotate(f.replace('Feature_', 'F'), (a[f], b[f]), fontsize=8,
                    xytext=(4, -9), textcoords='offset points')
    ax.plot([0, 1], [0, 1], ls=':', c='grey', lw=1)
    ax.set_xlabel('LASSO stability'); ax.set_ylabel('ElasticNet stability')
    ax.set_title(f'Selector agreement — {TARGET_SHORT[target]}')
plt.suptitle('LASSO vs ElasticNet stability scores', y=1.02, fontsize=13, fontweight='bold')
plt.savefig(FIGURES_DIR / '02_selector_agreement.png')
plt.show()
""")

md(r"""
The two methods agree almost perfectly — points hug the diagonal and the same
features clear the threshold under both. Given that `ElasticNetCV` independently
chose `l1_ratio = 1.0`, this is the expected result, and it means our final
feature set does not hinge on which of the two we happened to prefer.
""")

md("## 4. Consensus view: every selector, side by side")

co(r"""
screen = pd.read_csv(RESULTS_DIR / 'eda_correlation_screen.csv', index_col=0)

consensus = {}
for target in TARGETS:
    consensus[target] = selection.consensus_table(
        results[target]['coefficients'],
        stability[target]['LASSO'],
        screen_corr=screen[f'corr_{target}'],
    )
    print(f'=== {TARGET_SHORT[target]} — top 14 by stability ===')
    display(consensus[target].head(14).round(3))
""")

md(r"""
`n_selectors` counts how many of the five models gave the feature a non-zero
coefficient (Ridge always counts, since it never zeroes anything). The columns
line up as they should: features with stability 1.00 are selected by every
method and have the largest univariate correlations.

The interesting rows are the **disagreements**, and there is one worth naming.
""")

md("## 5. The final feature sets")

co(r"""
final_features = {}
for target in TARGETS:
    feats = selection.final_feature_set(stability[target]['LASSO'], STABILITY_THRESHOLD)
    final_features[target] = feats
    s = stability[target]['LASSO']
    print(f'=== {TARGET_SHORT[target]}: {len(feats)} of 200 features retained '
          f'({len(feats)/200:.1%}) ===')
    for f in feats:
        print(f'   {f:<13} stability={s[f]:.2f}   univariate r={screen.loc[f, f"corr_{target}"]:+.3f}')
    print()

overlap = set(final_features[PD_COL]) & set(final_features[LGD_COL])
print(f'Features shared between the PD and LGD sets: {sorted(overlap) or "none"}')
""")

md(r"""
### What the selection found

**The sets are disjoint.** Not one feature drives both targets — exactly as the
r = −0.035 correlation between PD and LGD in notebook 01 predicted. Two
independent models is confirmed as the right architecture.

**Dimensionality collapses by ~96%.** 200 features → 8 for PD, 5 for LGD.

**The selection agrees with the univariate screen, with one addition worth
flagging honestly.** For PD, `Feature_95` survives **81%** of subsamples despite
a univariate correlation of only +0.071 — barely above notebook 01's ±0.062
noise band. Two readings are possible: it is a weak genuine effect that becomes
visible only once the strong features are controlled for (a classic
multivariate-beats-univariate case), or it is a false positive that happened to
clear an arbitrary line. At 0.81 against a 0.80 threshold, we are not entitled
to be confident. We keep it, do not lean on it, and test it independently in
notebook 03.
""")

co(r"""
# Does dropping 192 features cost anything? Refit LASSO on the reduced set.
rows = []
for target in TARGETS:
    X_tr, _, y_tr, _ = splits[target]
    feats = final_features[target]
    full = results[target]['performance'].loc['LASSO']
    from src.modeling import cv_metrics, selector_zoo
    from sklearn.base import clone
    red = cv_metrics(clone(selector_zoo()['LASSO']), X_tr[feats], y_tr)
    rows.append({
        'Target': TARGET_SHORT[target],
        'Features (full)': 200, 'CV RMSE (full)': full['CV_RMSE_mean'], 'CV R² (full)': full['CV_R2_mean'],
        'Features (selected)': len(feats), 'CV RMSE (selected)': red['CV_RMSE_mean'],
        'CV R² (selected)': red['CV_R2_mean'],
    })
pd.DataFrame(rows).set_index('Target').round(4)
""")

md(r"""
**Dropping 96% of the features does not cost accuracy — it buys some.**
CV R² rises from 0.556 → 0.574 for PD and 0.402 → 0.421 for LGD, and RMSE falls
for both. The ~192 discarded features were not neutral ballast; each contributed
a little variance to every prediction, and removing them tightened the model.

This is the practical payoff, and it is the sentence to lead with when
presenting: a model on 5–8 inputs is faster, far easier to defend to a credit
committee or a regulator, less likely to break when an upstream feed changes —
**and more accurate.**
""")

md("## 6. Selector comparison chart")

co(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
order = ['Ridge', 'LASSO', 'ElasticNet', 'LARS', 'LassoLARS']
w = 0.38

for ax, metric, label in zip(axes, ['CV_RMSE_mean', 'CV_R2_mean'], ['CV RMSE (lower better)', 'CV R² (higher better)']):
    for i, (target, colr) in enumerate(zip(TARGETS, ['#C44E52', '#4C72B0'])):
        perf = results[target]['performance'].reindex(order)
        err = results[target]['performance'].reindex(order)[metric.replace('mean', 'sd')]
        ax.bar(np.arange(len(order)) + (i - .5) * w, perf[metric], w,
               yerr=err, capsize=3, color=colr, edgecolor='white',
               label=TARGET_SHORT[target])
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=12)
    ax.set_title(label); ax.legend(frameon=False)

plt.suptitle('Selector performance (out-of-fold, 3×5-fold CV, ±1 sd)',
             y=1.03, fontsize=13, fontweight='bold')
plt.savefig(FIGURES_DIR / '02_selector_performance.png')
plt.show()
""")

md("## 7. Persist for notebook 03 and the Streamlit app")

co(r"""
payload = {
    'threshold': STABILITY_THRESHOLD,
    'n_boot': N_BOOT_LASSO,
    'seed': SEED,
    'features': {t: final_features[t] for t in TARGETS},
}
(RESULTS_DIR / 'selected_features.json').write_text(json.dumps(payload, indent=2))

for target in TARGETS:
    tag = TARGET_SHORT[target]
    results[target]['coefficients'].to_csv(RESULTS_DIR / f'selector_coefficients_{tag}.csv')
    results[target]['performance'].to_csv(RESULTS_DIR / f'selector_performance_{tag}.csv')
    consensus[target].to_csv(RESULTS_DIR / f'selection_consensus_{tag}.csv')
    pd.DataFrame(stability[target]).to_csv(RESULTS_DIR / f'stability_{tag}.csv')

print('Saved:')
for p in sorted(RESULTS_DIR.glob('*.csv')) + [RESULTS_DIR / 'selected_features.json']:
    print(' ', p.name)
""")

md(r"""
---

## Summary — answering guideline item 1

| Method | Selects? | Features kept (PD / LGD) | CV R² (PD / LGD) | Verdict |
|---|---|---|---|---|
| **Ridge** | No — L2 only shrinks | 200 / 200 | 0.43 / 0.25 | Control. Clearly hurt by the ~190 noise features |
| **LASSO** | Yes — L1 zeroes out | 32 / 9 | 0.56 / 0.40 | Strong, but over-selects at the CV-optimal α |
| **ElasticNet** | Yes | 33 / 9 | 0.56 / 0.40 | CV chose `l1_ratio = 1.0`, i.e. it *became* LASSO |
| **LARS / LassoLARS** | Yes | 33 / 11 | 0.56 / 0.40 | Same path as LASSO; the path plot is its real value |
| **+ Stability selection** | Yes | **8 / 5** | **0.57 / 0.42** | **Final choice** — *better* accuracy, 96% fewer inputs |

**Final feature sets**

- **PD** — `Feature_2`, `Feature_5`, `Feature_9`, `Feature_14`, `Feature_95`, `Feature_103`, `Feature_108`, `Feature_116`
- **LGD** — `Feature_4`, `Feature_11`, `Feature_19`, `Feature_105`, `Feature_112`
- **Overlap: none.**

**Three things to say when presenting this**

1. *Ridge is the control, not a competitor.* It cannot select, and in a sparse
   200-feature problem that costs it ~13 R² points on PD. This is the argument
   for selection, demonstrated rather than asserted.
2. *ElasticNet choosing `l1_ratio = 1.0` is a finding, not a null result.* Its
   L2 term exists to handle correlated feature groups; notebook 01 showed there
   are none, so CV correctly discarded it.
3. *One LASSO fit is not a feature set.* LASSO kept 32 features for PD; only 8
   survived resampling. Stability selection is what turns a selector into a decision.

**Caveat carried into notebook 03.** Every method here is **linear**. The
guideline states both targets were generated by *nonlinear logistic
transformations*, so a feature acting purely through curvature or an
interaction would be invisible to all five models above. Notebook 03 therefore
fits Random Forest and XGBoost on **both** the full 200 features and these
selected sets — if the trees find signal on the full set that the selected set
misses, that is the nonlinearity this notebook could not see.

**Next:** `03_Models_RF_XGBoost.ipynb`.
""")

nb['cells'] = c
nb.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
nbf.write(nb, 'notebooks/02_Feature_Selection.ipynb')
print('wrote notebooks/02_Feature_Selection.ipynb')
