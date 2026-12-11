"""Feature selection: the four penalized methods plus bootstrap stability selection.

Guideline item 1 asks us to "consider using model selection methods such as
Ridge Regression, LASSO, ElasticNet and Least Angle Regression to select the
most useful features".

A single LASSO fit on one sample is a *point estimate of a set* -- rerun it on
slightly different data and the set changes, especially at n/p = 5 as here.
So rather than trusting one fit, `stability_selection` refits the selector on
many 50% subsamples and reports how often each feature survives. Features that
survive almost always are real; features that appear in 20% of subsamples are
noise that happened to be convenient once.

Reference: Meinshausen & Buhlmann (2010), "Stability Selection", JRSS-B.

Everything here is fit on the TRAINING split only. The held-out test set is not
touched until notebook 03's final evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LassoCV, ElasticNetCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ALL_FEATURES, SEED
from .modeling import (
    coefficients,
    cv_metrics,
    kfold_cv,
    selected_features,
    selector_zoo,
)

# ---------------------------------------------------------------------------
# 1. Fit every selector, collect coefficients and out-of-fold performance
# ---------------------------------------------------------------------------

def fit_selectors(X: pd.DataFrame, y: pd.Series) -> dict:
    """Fit all five penalized models; return fitted objects, coefs and metrics."""
    fitted, coefs, rows = {}, {}, []

    for name, est in selector_zoo().items():
        est = clone(est)
        est.fit(X, y)
        fitted[name] = est
        coefs[name] = coefficients(est, X.columns)

        chosen = selected_features(est, X.columns)
        model = est.named_steps["model"]
        alpha = getattr(model, "alpha_", np.nan)
        l1_ratio = getattr(model, "l1_ratio_", np.nan)

        row = {
            "Selector": name,
            "n_selected": len(chosen),
            "alpha": float(alpha) if np.isfinite(alpha) else np.nan,
            "l1_ratio": float(l1_ratio) if np.isfinite(np.atleast_1d(l1_ratio)[0]) else np.nan,
        }
        row.update(cv_metrics(est, X, y))
        rows.append(row)

    perf = pd.DataFrame(rows).set_index("Selector")
    coef_df = pd.DataFrame(coefs)
    coef_df.index.name = "feature"
    return {"fitted": fitted, "coefficients": coef_df, "performance": perf}


# ---------------------------------------------------------------------------
# 2. Bootstrap stability selection
# ---------------------------------------------------------------------------

def _fresh_selector(kind: str):
    folds = kfold_cv()
    if kind == "LASSO":
        model = LassoCV(n_alphas=100, cv=folds, random_state=SEED, max_iter=20_000)
    elif kind == "ElasticNet":
        model = ElasticNetCV(
            l1_ratio=[0.3, 0.5, 0.7, 0.9, 0.99],
            n_alphas=60,
            cv=folds,
            random_state=SEED,
            max_iter=20_000,
        )
    else:
        raise ValueError(f"stability selection supports LASSO/ElasticNet, got {kind!r}")
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def stability_selection(
    X: pd.DataFrame,
    y: pd.Series,
    kind: str = "LASSO",
    n_boot: int = 300,
    subsample: float = 0.5,
    seed: int = SEED,
) -> pd.Series:
    """Fraction of subsamples in which each feature receives a non-zero coefficient.

    Each iteration draws `subsample` of the rows *without* replacement and
    re-runs the full cross-validated selector, so the penalty strength is
    re-chosen every time rather than frozen at a value tuned on the full data.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    k = int(round(subsample * n))
    counts = pd.Series(0, index=X.columns, dtype=int)

    Xv, yv = X.to_numpy(), np.asarray(y)
    for _ in range(n_boot):
        idx = rng.choice(n, size=k, replace=False)
        est = _fresh_selector(kind)
        est.fit(Xv[idx], yv[idx])
        coef = np.ravel(est.named_steps["model"].coef_)
        counts.iloc[np.flatnonzero(np.abs(coef) > 1e-8)] += 1

    freq = (counts / n_boot).astype(float)
    freq.name = f"stability_{kind}"
    return freq.sort_values(ascending=False)


def consensus_table(
    coef_df: pd.DataFrame,
    stability: pd.Series,
    screen_corr: pd.Series | None = None,
) -> pd.DataFrame:
    """Side-by-side view: which selectors kept each feature, and how stable it is."""
    out = pd.DataFrame(index=coef_df.index)
    for col in coef_df.columns:
        out[col] = (coef_df[col].abs() > 1e-8).astype(int)
    out["n_selectors"] = out.sum(axis=1)
    out["stability"] = stability.reindex(out.index)
    if screen_corr is not None:
        out["univariate_corr"] = screen_corr.reindex(out.index)
    return out.sort_values(["stability", "n_selectors"], ascending=False)


def final_feature_set(stability: pd.Series, threshold: float = 0.8) -> list[str]:
    """Features surviving in at least `threshold` of subsamples."""
    return sorted(
        stability.index[stability >= threshold],
        key=lambda f: int(f.split("_")[1]),
    )
