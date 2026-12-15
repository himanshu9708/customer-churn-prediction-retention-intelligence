import numpy as np
import pandas as pd
import pytest

from src.evaluation.diagnostics import calibration_table, cost_scenarios, rank_models, scores
from src.evaluation.evaluate_models import threshold_table


def test_champion_uses_only_training_folds():
    rows = [
        {"model": "a", "cv_average_precision": .8, "cv_roc_auc_mean": .95, "pr_auc": 1},
        {"model": "b", "cv_average_precision": .9, "cv_roc_auc_mean": .85, "pr_auc": .5},
        {"model": "c", "cv_average_precision": .9, "cv_roc_auc_mean": .90, "pr_auc": .4},
    ]
    assert rank_models(rows).model.tolist() == ["c", "b", "a"]


def test_perfect_predictions():
    result = scores([0, 1, 0, 1], [0, 1, 0, 1])
    assert result["brier"] == 0
    assert result["calibration_error"] == 0
    assert result["lift_at_10pct"] == 2


def test_tied_predictions_have_no_lift():
    result = scores([1] * 10 + [0] * 10, [.5] * 20)
    assert result["lift_at_10pct"] == 1
    assert result["brier"] == .25


def test_cost_scenario_changes_threshold():
    table = cost_scenarios([1, 0, 0, 1], [.9, .8, .7, .6], [1, 5])
    assert table.threshold.tolist() == [.9, .6]
    assert table.misses.tolist() == [1, 0]
    with pytest.raises(ValueError):
        cost_scenarios([1, 0], [.9, .2], [0])


def test_calibration_uses_matching_positions():
    y = pd.Series([1, 0], index=[90, 71])
    table = calibration_table(y, [.95, .05])
    assert table.churn_rate.tolist() == [0, 1]


def test_threshold_includes_equal_probability():
    table = threshold_table([1, 0], np.array([.5, .3]))
    assert table.loc[table.threshold == .5, "recall"].item() == 1
