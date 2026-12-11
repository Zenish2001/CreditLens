"""Data loading and the single, canonical train/test split.

The split is computed from SEED alone, so calling `load_split()` from a
notebook or from the Streamlit app returns byte-identical partitions. The test
set is held out and is only touched for the final evaluation table.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ALL_FEATURES, DATA_FILE, SEED, TARGETS, TEST_SIZE


def load_raw() -> pd.DataFrame:
    """Load the synthetic credit-risk dataset exactly as shipped."""
    df = pd.read_csv(DATA_FILE)
    expected = TARGETS + ALL_FEATURES
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing[:5]}")
    return df[expected]


def load_split(target: str):
    """Return (X_train, X_test, y_train, y_test) for one target.

    Both targets share the same row partition, so a borrower in the test set is
    in the test set for PD and for LGD alike.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    df = load_raw()
    X = df[ALL_FEATURES]
    y = df[target]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)


def feature_matrix() -> pd.DataFrame:
    """All 200 features for all 1,000 rows (used for EDA and app defaults)."""
    return load_raw()[ALL_FEATURES]
