# Churn model audit

## Decision

Keep the current XGBoost model for demonstrations. Before using scores to allocate retention offers, verify when each field was recorded relative to the churn event. Use a separately collected cohort with a defined prediction date and follow-up window. The single supplied CSV has no observation dates. Row order is strongly associated with churn and cannot substitute for time.

## What explains the scores

Five conditions together cover 236,320 of 249,999 churners (94.53%). Every customer satisfying one or more of these conditions churned in this snapshot. The other 204,512 customers had a churn rate of 6.69%.

| Condition | Customers | Churn rate |
|---|---:|---:|
| More than five support calls | 118,513 | 100% |
| Spend below 500 | 115,796 | 100% |
| Monthly contract | 87,104 | 100% |
| Payment delay above 20 | 84,030 | 100% |
| Age above 50 | 81,654 | 100% |

Conditions overlap. They were identified after exploring the data. These associations cannot establish causality or prove leakage. In particular, age should not be used as an automatic outreach rule.

Removing these inputs and all their derivatives reduced XGBoost ROC-AUC from 0.9999998 to 0.6666. Five training-label shuffles yielded ROC-AUC from 0.490 to 0.545. The contrast shows strong dependence on the observed labels. The elevated lift in the shuffled runs also warrants caution about interpreting a single ranking statistic.

## Holdout diagnostics

The reconstructed split contains 352,665 training customers and 88,167 test customers. No customer ID or complete predictor row was shared across partitions. Rebuilding features reproduced the stored values. No individual predictor copied the target. These checks cannot rule out fields recorded after churn.

| Model | Train accuracy | Test accuracy | Test Brier loss | Test lift at 10% |
|---|---:|---:|---:|---:|
| XGBoost | 99.9957% | 99.9921% | 0.000086 | 1.763 |
| Random Forest | 99.9728% | 99.8526% | 0.002269 | 1.763 |
| Logistic Regression | 91.6209% | 91.4787% | 0.063892 | 1.763 |

XGBoost missed seven churners and made zero false alarms at 0.50. Three misses occurred among 25,551 female churners and four among 24,449 male churners. Sparse errors limit meaningful comparisons. Monthly customers have no negative examples, so false-positive rates for this group cannot be estimated.

XGBoost assigned 99.41% of test scores at or beyond 1% and 99%. Only 14 test customers fell outside the two outermost probability deciles. Aggregate calibration looks strong, but middle-range probabilities have little empirical support. No recalibration or threshold change was applied.

## How to read the files

- scores.csv and groups.csv describe the previously saved models. The original holdout had already influenced model selection, so it cannot be considered fresh evidence.
- split.json, patterns.csv and row_order.csv summarize overlap, exploratory rules and churn by consecutive tenths of file order.
- stress_test.csv compares reduced inputs and five shuffled training-label runs against the same test rows.
- model_comparison.csv and training_metadata.json describe an isolated retraining run. Selection uses training-fold average precision and then ROC-AUC.
- Cost scenario tables use pooled out-of-fold predictions. Each false alarm costs one illustrative unit. A missed churn costs one, two or five units. The optimized costs are in-sample for the threshold search. Actual campaign economics and customer outcomes remain unknown.

Reproduction commands are in docs/modeling.md. The audit and stress test use the current files in the project. Standard retraining writes its comparison and cost tables to docs/model_results.
