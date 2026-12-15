# Phase 7 — ML Model Development

## Objective

Train baseline and tree-based binary classifiers for customer churn prediction using the Phase 6 feature dataset.

## Models

1. Logistic Regression
2. Random Forest
3. XGBoost

## Evaluation design

- Stratified 80/20 train-test split.
- `random_state=42` for reproducibility.
- Five-fold stratified cross-validation on the training set.
- Preprocessing is inside a scikit-learn `Pipeline` and `ColumnTransformer`, so imputers, scaling, and one-hot encoding are fitted only on training folds.
- Rank by mean fold average precision, then mean fold ROC-AUC. Test scores do not influence the automated ranking.

## Metrics

Because churn prediction is a retention problem, accuracy is not sufficient. The comparison reports:

- ROC-AUC
- PR-AUC
- Recall
- Precision
- F1
- Accuracy
- Confusion matrix

PR-AUC and recall receive special attention because missing a genuinely at-risk customer can reduce the value of a retention program.

## Leakage controls

- `CustomerID` was removed in Phase 6.
- `Churn` is the target and is never included as a predictor.
- Test data is not used to fit preprocessing or models.
- Cross-validation is performed only on the training partition.

## Training

From the project root:

```bash
python -m src.models.train_models
```

The script writes model artifacts to `models/` and evaluation reports to `docs/model_results/`.


## Cost scenarios

Training writes one `*_cost_scenarios.csv` per model. Each training row gets a probability from a fold where it was excluded from fitting. For each candidate threshold, the cost is the number of false alarms plus the missed churn count multiplied by 1, 2 or 5. These ratios are examples. The highest threshold wins a tie. No threshold is deployed automatically.

## Repeatable diagnostics

Run these from the project root after generating the full model artifacts.

```bash
python -m src.evaluation.audit
python -m src.evaluation.stress_test
```

The audit rebuilds features to check alignment with the cleaned file and recreates the original stratified split. It assumes the saved models correspond to that dataset and seed. The stress test trains temporary XGBoost variants in memory. Both commands write aggregate results under `reports/model_audit/`. They leave saved models and API settings untouched.
