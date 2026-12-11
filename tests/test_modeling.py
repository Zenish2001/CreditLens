"""Metric helpers and the feature-selection rules."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import RESULTS_DIR
from src.modeling import regression_metrics
from src.selection import final_feature_set


def test_regression_metrics_perfect_fit():
    m = regression_metrics([0.1, 0.5, 0.9], [0.1, 0.5, 0.9])
    assert m["RMSE"] == pytest.approx(0)
    assert m["MAE"] == pytest.approx(0)
    assert m["R2"] == pytest.approx(1)


def test_regression_metrics_known_values():
    m = regression_metrics([0, 0, 0, 0], [1, -1, 1, -1])
    assert m["RMSE"] == pytest.approx(1)
    assert m["MAE"] == pytest.approx(1)


def test_final_feature_set_threshold_is_inclusive_and_sorted_numerically():
    stab = pd.Series({"Feature_10": 0.95, "Feature_2": 0.80, "Feature_3": 0.79})
    assert final_feature_set(stab, threshold=0.8) == ["Feature_2", "Feature_10"]


def test_published_feature_sets():
    sel = json.loads((RESULTS_DIR / "selected_features.json").read_text())
    feats = sel["features"]
    assert sel["threshold"] == 0.8
    assert len(feats["Default_Probability"]) == 8
    assert len(feats["Loss_Given_Default"]) == 5
    # Headline finding: PD and LGD are driven by disjoint feature sets.
    assert set(feats["Default_Probability"]).isdisjoint(feats["Loss_Given_Default"])


def test_leaderboard_covers_full_design():
    lb = pd.read_csv(RESULTS_DIR / "final_leaderboard.csv")
    trees = lb[lb.Model.isin(["RandomForest", "XGBoost"])]
    assert len(trees) == 8  # 2 targets x 2 models x 2 feature sets
    assert np.isfinite(lb[["Test_RMSE", "Test_MAE", "Test_R2"]].to_numpy()).all()
