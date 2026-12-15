"""Inspect existing artifacts without changing the model served by the API."""
import json

import joblib
import numpy as np
import pandas as pd
from src.models.train_models import split_data

from src.config.settings import CLEANED_PATH, FEATURES_PATH, MODEL_DIR, PROJECT_ROOT
from src.evaluation.diagnostics import calibration_table, scores
from src.features.build_features import engineer_features

OUTPUT = PROJECT_ROOT / "reports" / "model_audit"


def split_checks(customers, features, train, test):
    expected = engineer_features(customers)
    pd.testing.assert_frame_equal(
        expected.astype(object), features.astype(object), check_exact=False, rtol=1e-10
    )
    ids = customers.CustomerID
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Expected one record per customer")
    predictors = features.drop(columns="Churn")
    hashes = pd.util.hash_pandas_object(predictors, index=False)
    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "shared_ids": int(ids.iloc[test].isin(ids.iloc[train]).sum()),
        "test_rows_matching_train_features": int(hashes.iloc[test].isin(hashes.iloc[train]).sum()),
        "target_copies": [col for col in predictors if predictors[col].eq(features.Churn).all()],
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    customers = pd.read_csv(CLEANED_PATH)
    features = pd.read_csv(FEATURES_PATH)
    y = features.Churn
    X = features.drop(columns="Churn")
    train, test, _, _ = split_data(np.arange(len(y)), y)
    checks = split_checks(customers, features, train, test)
    (OUTPUT / "split.json").write_text(json.dumps(checks, indent=2))
    print(checks, flush=True)

    # Exploratory patterns observed in this snapshot, not eligibility rules.
    rules = {
        "age_above_50": X.Age > 50,
        "support_calls_above_5": X["Support Calls"] > 5,
        "payment_delay_above_20": X["Payment Delay"] > 20,
        "spend_below_500": X["Total Spend"] < 500,
        "monthly_contract": X["Contract Length"] == "Monthly",
    }
    any_rule = pd.DataFrame(rules).any(axis=1)
    rules["any_rule"] = any_rule
    rules["remaining"] = ~any_rule
    rows = []
    for name, mask in rules.items():
        rows.append({"rule": name, "customers": mask.sum(), "churned": y[mask].sum(),
                     "churn_rate": y[mask].mean()})
    pd.DataFrame(rows).to_csv(OUTPUT / "patterns.csv", index=False)
    blocks = pd.qcut(customers.index, 10, labels=False)
    y.groupby(blocks).agg(["size", "mean"]).to_csv(OUTPUT / "row_order.csv")

    results = []
    groups = []
    for name in ["xgboost", "logistic_regression", "random_forest"]:
        model = joblib.load(MODEL_DIR / f"{name}.joblib")
        for split, indices in [("train", train), ("test", test)]:
            p = model.predict_proba(X.iloc[indices])[:, 1]
            actual = y.iloc[indices]
            results.append({"model": name, "split": split, **scores(actual, p)})
        calibration_table(actual, p).to_csv(OUTPUT / f"{name}_calibration.csv", index=False)
        for column in ["Gender", "Contract Length", "Subscription Type"]:
            for value, subset in X.iloc[test].groupby(column):
                mask = actual.index.isin(subset.index)
                truth = actual.to_numpy()[mask]
                predicted = p[mask] >= 0.5
                groups.append({"model": name, "column": column, "group": value,
                               "count": len(truth), "churn_rate": truth.mean(),
                               "positives": int(truth.sum()),
                               "misses": int(((truth == 1) & ~predicted).sum()),
                               "false_alarms": int(((truth == 0) & predicted).sum())})
        print(results[-1], flush=True)
    pd.DataFrame(results).to_csv(OUTPUT / "scores.csv", index=False)
    pd.DataFrame(groups).to_csv(OUTPUT / "groups.csv", index=False)


if __name__ == "__main__":
    main()
