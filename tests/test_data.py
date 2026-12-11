"""The data contract every notebook and the app rely on."""
import numpy as np
import pytest

from src.config import ALL_FEATURES, BINARY_FEATURES, NUMERIC_FEATURES, TARGETS
from src.data import feature_matrix, load_raw, load_split


def test_dataset_matches_guideline_shape():
    df = load_raw()
    assert df.shape == (1000, 202)
    assert list(df.columns) == TARGETS + ALL_FEATURES


def test_feature_groups_are_disjoint_and_complete():
    assert len(NUMERIC_FEATURES) == 100
    assert len(BINARY_FEATURES) == 100
    assert set(NUMERIC_FEATURES).isdisjoint(BINARY_FEATURES)


def test_binary_features_are_zero_one():
    X = feature_matrix()[BINARY_FEATURES]
    assert set(np.unique(X.to_numpy())) <= {0, 1}


def test_targets_are_fractions():
    df = load_raw()
    for t in TARGETS:
        assert df[t].between(0, 1).all(), t
        assert df[t].notna().all(), t


def test_split_is_80_20_and_reproducible():
    a = load_split(TARGETS[0])
    b = load_split(TARGETS[0])
    assert len(a[0]) == 800 and len(a[1]) == 200
    assert a[1].index.equals(b[1].index)


def test_both_targets_share_one_partition():
    _, X_te_pd, _, _ = load_split("Default_Probability")
    _, X_te_lgd, _, _ = load_split("Loss_Given_Default")
    assert X_te_pd.index.equals(X_te_lgd.index)


def test_unknown_target_is_rejected():
    with pytest.raises(ValueError):
        load_split("Not_A_Target")
