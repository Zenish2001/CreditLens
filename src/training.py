"""Tree-ensemble training, tuning and evaluation (guideline item 2).

For each target (PD, LGD) we train Random Forest and XGBoost on two feature
sets -- all 200 features, and the stability-selected subset from notebook 02 --
giving a 2x2x2 design. The head-to-head between the two feature sets is the
point: it tests whether the selection in notebook 02 threw away anything the
trees could have used, including nonlinear signal the linear selectors could
not see.

Hyperparameters are tuned by randomized search over K-fold CV on the training
split. The test split is scored exactly once, at the end.
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV

from .config import MODELS_DIR, RESULTS_DIR, SEED, TARGET_SHORT, TARGETS
from .data import load_split
from .modeling import (
    RF_SEARCH_SPACE,
    XGB_SEARCH_SPACE,
    cv_metrics,
    kfold_cv,
    random_forest,
    regression_metrics,
    xgboost,
)

FEATURE_SETS = ("full", "selected")
MODEL_NAMES = ("RandomForest", "XGBoost")


def load_selected_features() -> dict[str, list[str]]:
    path = RESULTS_DIR / "selected_features.json"
    if not path.exists():
        raise FileNotFoundError(
            "selected_features.json not found -- run notebook 02 first."
        )
    return json.loads(path.read_text())["features"]


def _base_model(name: str):
    return random_forest() if name == "RandomForest" else xgboost()


def _space(name: str):
    return RF_SEARCH_SPACE if name == "RandomForest" else XGB_SEARCH_SPACE


def tune(name: str, X, y, n_iter: int = 30, verbose: int = 0):
    """Randomized search over K-fold CV. Returns the fitted search object."""
    search = RandomizedSearchCV(
        estimator=_base_model(name),
        param_distributions=_space(name),
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=kfold_cv(),
        random_state=SEED,
        n_jobs=-1,
        verbose=verbose,
        refit=True,
    )
    search.fit(X, y)
    return search


def model_path(name: str, target: str, feature_set: str):
    return MODELS_DIR / f"{name}_{TARGET_SHORT[target]}_{feature_set}.joblib"


def run_experiment(n_iter: int = 30, save: bool = True) -> pd.DataFrame:
    """Full 2x2x2 grid: {PD, LGD} x {RF, XGB} x {full, selected}."""
    selected = load_selected_features()
    rows, fitted = [], {}

    for target in TARGETS:
        X_tr, X_te, y_tr, y_te = load_split(target)
        feature_sets = {"full": list(X_tr.columns), "selected": selected[target]}

        for fs_name, feats in feature_sets.items():
            Xtr, Xte = X_tr[feats], X_te[feats]

            for name in MODEL_NAMES:
                t0 = time.time()
                search = tune(name, Xtr, y_tr, n_iter=n_iter)
                best = search.best_estimator_
                elapsed = time.time() - t0

                row = {
                    "Target": TARGET_SHORT[target],
                    "Model": name,
                    "Features": fs_name,
                    "n_features": len(feats),
                    "fit_seconds": round(elapsed, 1),
                }
                row.update(cv_metrics(clone(best), Xtr, y_tr))
                test = regression_metrics(y_te, best.predict(Xte))
                row.update({f"Test_{k}": v for k, v in test.items()})
                row["best_params"] = json.dumps(search.best_params_)
                rows.append(row)

                key = (target, name, fs_name)
                fitted[key] = best
                if save:
                    joblib.dump(
                        {"model": best, "features": feats, "target": target},
                        model_path(name, target, fs_name),
                    )

    df = pd.DataFrame(rows)
    if save:
        df.to_csv(RESULTS_DIR / "tree_model_results.csv", index=False)
    return df, fitted


def load_model(name: str, target: str, feature_set: str = "selected"):
    return joblib.load(model_path(name, target, feature_set))


def importance_frame(model, feature_names) -> pd.Series:
    """Impurity / gain importance, normalized to sum to 1."""
    imp = np.asarray(model.feature_importances_, dtype=float)
    s = pd.Series(imp, index=list(feature_names))
    total = s.sum()
    return (s / total if total else s).sort_values(ascending=False)
