"""EDA computations, kept out of the notebook so the app can reuse them."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ALL_FEATURES, BINARY_FEATURES, NUMERIC_FEATURES, TARGETS
from .data import load_raw


def dataset_overview(df: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-fact summary used for the 'does the data match the spec' check."""
    facts = [
        ("Observations", f"{len(df):,}", "1,000"),
        ("Total columns", f"{df.shape[1]}", "202"),
        ("Numeric features", f"{len(NUMERIC_FEATURES)}", "100"),
        ("Binary features", f"{len(BINARY_FEATURES)}", "100"),
        ("Target variables", f"{len(TARGETS)}", "2"),
        ("Missing values", f"{int(df.isna().sum().sum())}", "0"),
        ("Duplicate rows", f"{int(df.duplicated().sum())}", "0"),
    ]
    out = pd.DataFrame(facts, columns=["Property", "Observed", "Spec"])
    out["Matches spec"] = np.where(out["Observed"] == out["Spec"], "yes", "CHECK")
    return out


def target_summary(df: pd.DataFrame) -> pd.DataFrame:
    s = df[TARGETS].describe().T
    s["skew"] = df[TARGETS].skew()
    s["kurtosis"] = df[TARGETS].kurtosis()
    return s.round(4)


def binary_integrity(df: pd.DataFrame) -> pd.DataFrame:
    """Confirm Feature_101-200 really are 0/1, and report their prevalence."""
    b = df[BINARY_FEATURES]
    is_binary = b.apply(lambda c: set(c.unique()).issubset({0, 1}))
    return pd.DataFrame(
        {
            "is_strictly_binary": is_binary,
            "prevalence_of_1": b.mean().round(4),
        }
    )


def scale_audit(df: pd.DataFrame) -> pd.DataFrame:
    """The numeric features' scale spread -- the argument for StandardScaler."""
    n = df[NUMERIC_FEATURES]
    out = pd.DataFrame({"mean": n.mean(), "std": n.std(), "min": n.min(), "max": n.max()})
    return out.sort_values("std")


def correlation_screen(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of every feature against both targets.

    This is only a univariate screen -- it cannot see interactions or the
    nonlinear logistic transforms the generator used. It is here to give the
    penalized-regression results something to be checked against, not to
    select features on its own.
    """
    rows = {}
    for t in TARGETS:
        rows[t] = df[ALL_FEATURES].corrwith(df[t])
    out = pd.DataFrame(rows)
    out.columns = [f"corr_{c}" for c in out.columns]
    out["kind"] = np.where(out.index.isin(NUMERIC_FEATURES), "numeric", "binary")
    out["abs_PD"] = out["corr_Default_Probability"].abs()
    out["abs_LGD"] = out["corr_Loss_Given_Default"].abs()
    return out


def top_correlates(screen: pd.DataFrame, target: str, k: int = 15) -> pd.DataFrame:
    key = "abs_PD" if target == "Default_Probability" else "abs_LGD"
    col = f"corr_{target}"
    return (
        screen.sort_values(key, ascending=False)
        .head(k)[[col, "kind"]]
        .rename(columns={col: "correlation"})
        .round(4)
    )


def multicollinearity_check(df: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    """Any feature pairs correlated above `threshold` (expected: none, by design)."""
    corr = df[ALL_FEATURES].corr().to_numpy()
    np.fill_diagonal(corr, 0.0)
    iu = np.triu_indices_from(corr, k=1)
    mask = np.abs(corr[iu]) > threshold
    if not mask.any():
        return pd.DataFrame(columns=["feature_a", "feature_b", "corr"])
    rows = [
        (ALL_FEATURES[i], ALL_FEATURES[j], float(corr[i, j]))
        for i, j in zip(iu[0][mask], iu[1][mask])
    ]
    return pd.DataFrame(rows, columns=["feature_a", "feature_b", "corr"])


def run_all() -> dict:
    df = load_raw()
    screen = correlation_screen(df)
    return {
        "df": df,
        "overview": dataset_overview(df),
        "targets": target_summary(df),
        "binary": binary_integrity(df),
        "scale": scale_audit(df),
        "screen": screen,
        "top_pd": top_correlates(screen, "Default_Probability"),
        "top_lgd": top_correlates(screen, "Loss_Given_Default"),
        "collinear": multicollinearity_check(df),
    }
