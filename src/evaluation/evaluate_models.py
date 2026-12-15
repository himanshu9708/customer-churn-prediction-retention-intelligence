"""Phase 8: model evaluation, threshold analysis, and explainability."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config.settings import MODEL_DIR, EVAL_DIR, PROJECT_ROOT
from src.evaluation.diagnostics import calibration_table, rank_models, scores
from src.models.train_models import load_data, split_data, RANDOM_STATE


def threshold_table(y_true, probabilities):
    rows = []
    for threshold in np.round(np.arange(0.10, 0.91, 0.05), 2):
        pred = (probabilities >= threshold).astype(int)
        rows.append({
            "threshold": round(float(threshold), 2),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "predicted_positive_rate": float(pred.mean()),
        })
    return pd.DataFrame(rows)


def evaluate_model(path, X_test, y_test):
    model = joblib.load(path)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    metrics = {
        "model": path.stem,
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
        "precision_at_0_50": precision_score(y_test, predictions, zero_division=0),
        "recall_at_0_50": recall_score(y_test, predictions, zero_division=0),
        "f1_at_0_50": f1_score(y_test, predictions, zero_division=0),
        "confusion_matrix_at_0_50": confusion_matrix(y_test, predictions).tolist(),
    }

    metrics.update(scores(y_test, probabilities))
    calibration_table(y_test, probabilities).to_csv(
        EVAL_DIR / f"{path.stem}_calibration.csv", index=False
    )
    threshold_table(y_test, probabilities).to_csv(
        EVAL_DIR / f"{path.stem}_thresholds.csv", index=False
    )

    with open(EVAL_DIR / f"{path.stem}_evaluation.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Permutation importance on a bounded test sample keeps evaluation practical.
    sample_size = min(10000, len(X_test))
    sample = X_test.sample(sample_size, random_state=RANDOM_STATE)
    y_sample = y_test.loc[sample.index]

    importance = permutation_importance(
        model,
        sample,
        y_sample,
        scoring="roc_auc",
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    names = sample.columns
    importance_df = pd.DataFrame({
        "feature": names,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    }).sort_values("importance_mean", ascending=False)

    importance_df.to_csv(
        EVAL_DIR / f"{path.stem}_permutation_importance.csv", index=False
    )

    return metrics


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    _, X_test, _, y_test = split_data(*load_data())
    training = pd.read_csv(PROJECT_ROOT / "docs/model_results/model_comparison.csv")
    if "cv_average_precision" in training:
        ranked = rank_models(training)
        champion = ranked.iloc[0]["model"]
    else:
        # Older reports do not have training-fold average precision.
        ranked = training
        champion = None
    model_paths = [MODEL_DIR / f"{name}.joblib" for name in ranked["model"]]

    results = []
    for path in model_paths:
        results.append(evaluate_model(path, X_test, y_test))

    comparison = pd.DataFrame(results)
    comparison.to_csv(EVAL_DIR / "evaluation_comparison.csv", index=False)

    if champion:
        (EVAL_DIR / "champion_model.txt").write_text(
            f"{champion}\nTraining CV: mean average precision, then mean ROC-AUC.\n",
            encoding="utf-8",
        )
        print(f"Champion candidate: {champion}")
    else:
        print("Legacy results. Keeping the existing champion until the next training run.")

    print(comparison.to_string(index=False))
    print(f"Reports written to: {EVAL_DIR}")


if __name__ == "__main__":
    main()
