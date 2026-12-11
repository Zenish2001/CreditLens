"""The shipped models load and score the held-out split as reported."""
import pandas as pd
import pytest

from src.config import RESULTS_DIR, TARGET_SHORT, TARGETS
from src.data import load_split
from src.modeling import regression_metrics
from src.training import load_model


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", ["RandomForest", "XGBoost"])
def test_selected_model_reproduces_leaderboard(name, target):
    bundle = load_model(name, target, "selected")
    assert bundle["target"] == target
    _, X_te, _, y_te = load_split(target)
    pred = bundle["model"].predict(X_te[bundle["features"]])

    lb = pd.read_csv(RESULTS_DIR / "final_leaderboard.csv")
    row = lb[(lb.Target == TARGET_SHORT[target]) & (lb.Model == name)
             & (lb.Features == "selected")].iloc[0]
    got = regression_metrics(y_te, pred)
    assert got["RMSE"] == pytest.approx(row.Test_RMSE, rel=1e-4)
    assert got["R2"] == pytest.approx(row.Test_R2, rel=1e-3)
