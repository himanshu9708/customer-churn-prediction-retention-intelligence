# Phase 8 — Model Evaluation & Explainability

Run after Phase 7 training:

```bash
python -m src.evaluation.evaluate_models
```

The evaluator:

1. Recreates the same stratified 80/20 holdout using `random_state=42`.
2. Loads only trained model artifacts from `models/`.
3. Computes ROC-AUC and PR-AUC.
4. Evaluates precision, recall, and F1 at the default 0.50 threshold.
5. Generates a threshold table from 0.10 to 0.90.
6. Computes permutation importance on a bounded test sample.
7. Ranks candidates by mean training-fold average precision, then mean training-fold ROC-AUC. Older reports lacking these values keep their current champion.

The evaluator also reports Brier loss, weighted absolute calibration error in ten equal-width bins, lift in the top decile and the fraction of scores at or beyond 1% and 99%. Empty bins are omitted. Ties at the targeting cutoff share the remaining places proportionally.

## Threshold policy

The 0.50 threshold is a baseline. Test threshold tables are descriptive only. Use the training-fold cost scenarios to compare decisions. Retention campaigns have costs, so the final threshold should be selected using campaign capacity and the relative cost of false negatives versus false positives.

## Explainability

Permutation importance is model-agnostic and is used first. It measures how much predictive performance falls when a feature is shuffled. It should be interpreted as association with predictive performance, not causal importance.

SHAP can be added later if the selected model and environment support it.
