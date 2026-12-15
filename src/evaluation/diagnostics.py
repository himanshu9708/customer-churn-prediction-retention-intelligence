"""Probability quality and targeting metrics for binary churn predictions."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def calibration_table(y, probabilities):
    data = pd.DataFrame({"actual": np.asarray(y), "predicted": probabilities})
    bins = pd.cut(data.predicted, np.linspace(0, 1, 11), include_lowest=True)
    return data.groupby(bins, observed=True).agg(
        customers=("actual", "size"),
        mean_prediction=("predicted", "mean"),
        churn_rate=("actual", "mean"),
    ).reset_index(drop=True)


def scores(y, probabilities):
    y = np.asarray(y)
    p = np.asarray(probabilities)
    top = max(1, int(np.ceil(len(y) * 0.10)))
    cutoff = np.sort(p)[-top]
    # Share the remaining places proportionally among customers tied at the cutoff.
    above = p > cutoff
    expected_hits = y[above].sum() + (top - above.sum()) * y[p == cutoff].mean()
    table = calibration_table(y, p)
    gaps = (table.mean_prediction - table.churn_rate).abs()
    return {
        "accuracy": float(((p >= 0.5) == y).mean()),
        "roc_auc": roc_auc_score(y, p),
        "average_precision": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "calibration_error": float(np.average(gaps, weights=table.customers)),
        "lift_at_10pct": float(expected_hits / top / y.mean()),
        "extreme_fraction": float(((p <= 0.01) | (p >= 0.99)).mean()),
    }


def cost_scenarios(y, probabilities, miss_costs=(1, 2, 5)):
    """Compare one false-alarm unit with several illustrative missed-churn costs."""
    from sklearn.metrics import roc_curve

    y = np.asarray(y)
    fpr, tpr, thresholds = roc_curve(y, probabilities, drop_intermediate=False)
    false_alarms = np.rint(fpr * (y == 0).sum()).astype(int)
    misses = np.rint((1 - tpr) * (y == 1).sum()).astype(int)
    rows = []
    for weight in miss_costs:
        if weight <= 0 or not np.isfinite(weight):
            raise ValueError("Miss cost must be positive and finite")
        cost = false_alarms + weight * misses
        best = cost.argmin()
        rows.append({
            "miss_cost": weight,
            "false_alarm_cost": 1,
            "threshold": thresholds[best],
            "false_alarms": false_alarms[best],
            "misses": misses[best],
            "total_cost_units": cost[best],
        })
    return pd.DataFrame(rows)


def rank_models(results):
    return pd.DataFrame(results).sort_values(
        ["cv_average_precision", "cv_roc_auc_mean", "model"],
        ascending=[False, False, True],
    )
