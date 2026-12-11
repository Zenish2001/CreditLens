"""Model factories, metrics, and cross-validation helpers.

Two families live here:

* **Linear / penalized selectors** (Ridge, LASSO, ElasticNet, LARS) -- these do
  the feature-selection job in guideline item 1. Each is wrapped in a Pipeline
  behind a StandardScaler, because the 100 numeric features span standard
  deviations from 0.19 to 15.8 and an unscaled penalty would effectively only
  shrink the small-scale columns.
* **Tree ensembles** (Random Forest, XGBoost) -- guideline item 2.

Everything is seeded from config.SEED.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import (
    ElasticNetCV,
    LarsCV,
    LassoCV,
    LassoLarsCV,
    RidgeCV,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .config import N_REPEATS, N_SPLITS, SEED

# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def cv() -> RepeatedKFold:
    """Repeated K-fold. With n=1,000 a single 5-fold is noisy, so we repeat."""
    return RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)


def kfold_cv():
    """Plain K-fold, for the inner loop of the *CV selectors (cheaper)."""
    from sklearn.model_selection import KFold

    return KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def regression_metrics(y_true, y_pred) -> dict:
    """RMSE / MAE / R^2 as a flat dict."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def cv_metrics(estimator, X, y, n_jobs: int = -1) -> dict:
    """Out-of-fold metrics via cross_val_predict over RepeatedKFold.

    Averaging predictions is not valid across repeats, so we score each repeat
    separately and report mean +/- sd.
    """
    from sklearn.model_selection import KFold
    from sklearn.base import clone

    rows = []
    for rep in range(N_REPEATS):
        splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + rep)
        oof = cross_val_predict(clone(estimator), X, y, cv=splitter, n_jobs=n_jobs)
        rows.append(regression_metrics(y, oof))
    df = pd.DataFrame(rows)
    out = {}
    for col in df.columns:
        out[f"CV_{col}_mean"] = float(df[col].mean())
        out[f"CV_{col}_sd"] = float(df[col].std(ddof=1))
    return out


# ---------------------------------------------------------------------------
# Penalized linear selectors (guideline item 1)
# ---------------------------------------------------------------------------

def _scaled(model) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def selector_zoo() -> dict[str, Pipeline]:
    """The four requested model-selection methods, each scaler-wrapped.

    LARS is represented twice on purpose: LarsCV is plain least-angle
    regression, LassoLarsCV is the LASSO variant of the LARS path. The second
    is what people usually mean by "feature selection with LARS", but showing
    both makes the comparison honest.
    """
    folds = kfold_cv()
    return {
        "Ridge": _scaled(
            RidgeCV(alphas=np.logspace(-3, 4, 100), cv=folds)
        ),
        "LASSO": _scaled(
            LassoCV(n_alphas=200, cv=folds, random_state=SEED, max_iter=50_000)
        ),
        "ElasticNet": _scaled(
            ElasticNetCV(
                l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0],
                n_alphas=100,
                cv=folds,
                random_state=SEED,
                max_iter=50_000,
            )
        ),
        "LARS": _scaled(LarsCV(cv=folds, max_n_alphas=1000)),
        "LassoLARS": _scaled(LassoLarsCV(cv=folds, max_n_alphas=1000)),
    }


def coefficients(fitted_pipeline: Pipeline, feature_names) -> pd.Series:
    """Standardized coefficients of a fitted selector pipeline."""
    coef = np.ravel(fitted_pipeline.named_steps["model"].coef_)
    return pd.Series(coef, index=list(feature_names), name="coef")


def selected_features(fitted_pipeline: Pipeline, feature_names, tol: float = 1e-8):
    """Features with a non-zero standardized coefficient.

    Ridge never zeroes anything out, so for Ridge this returns all 200 -- that
    is the expected, and pedagogically useful, result.
    """
    coef = coefficients(fitted_pipeline, feature_names)
    return list(coef.index[np.abs(coef.to_numpy()) > tol])


# ---------------------------------------------------------------------------
# Tree ensembles (guideline item 2)
# ---------------------------------------------------------------------------

def random_forest(**overrides) -> RandomForestRegressor:
    params = dict(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=SEED,
    )
    params.update(overrides)
    return RandomForestRegressor(**params)


def xgboost(**overrides) -> XGBRegressor:
    params = dict(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        min_child_weight=2,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
    )
    params.update(overrides)
    return XGBRegressor(**params)


RF_SEARCH_SPACE = {
    "n_estimators": [300, 500, 800],
    "max_depth": [None, 6, 10, 16],
    "max_features": ["sqrt", 0.1, 0.2, 0.3],
    "min_samples_leaf": [1, 2, 4, 8],
}

XGB_SEARCH_SPACE = {
    "n_estimators": [300, 600, 1000],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "max_depth": [2, 3, 4, 6],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.3, 0.6, 0.8, 1.0],
    "min_child_weight": [1, 2, 5],
    "reg_lambda": [0.1, 1.0, 5.0, 10.0],
}
