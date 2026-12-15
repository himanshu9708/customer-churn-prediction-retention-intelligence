# Customer snapshot checks

Run `python -m src.data.run_ingestion` to validate the raw CSV without retraining.
Check `reports/quality/latest.json` for the result, counts and UTC timestamp.
Each distinct file also gets a report named after its SHA-256 digest. Rechecking
the same bytes refreshes that report. These files record versions without
archiving the raw data. Keep source snapshots separately for reproducibility.

## Rules for this dataset

- Require the 12 fields in the data dictionary. Reject extra columns to avoid
  silently introducing a target proxy or identifier into training.
- Require finite, nonnegative numbers. Only Total Spend allows fractions.
  Churn must be 0 or 1 when supplied. Training requires both classes.
- Trim text and treat blank categories as missing. The current snapshot uses
  Female/Male, Basic/Standard/Premium and Monthly/Quarterly/Annual.
  Review the allowed labels in `src/data/validation.py` when the source changes.
- Exclude rows without a churn label. Require a customer ID for labeled rows.
  Keep one copy of an exact repeated record. Stop on conflicting records for
  the same customer because there is no timestamp to choose the latest one.
- Reject entirely missing predictors. Keep partial gaps through cleaning.
  The fitted model pipelines learn numeric medians and categorical modes
  on training data. CustomerID is excluded from model inputs.

## Running the pipeline

`python scripts/run_pipeline.py` rebuilds processed files, models and reports.
The first failed stage stops the run. Review `logs/pipeline.log` for stage
durations and failures. The console shows detailed errors. Earlier successful
outputs can remain on disk after a failure.

The supplied snapshot has 440,833 rows. One row lacks a label, leaving
440,832 eligible customers with no duplicate IDs.
