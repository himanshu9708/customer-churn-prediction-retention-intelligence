# Data

The training CSV stays local. Place your authorized copy at the path below or run `python scripts/demo_data.py` to generate 300 fictional rows for a demo.

`data/raw/customer_churn_dataset-training-master.csv`

Run `python scripts/run_pipeline.py` from the project root to create the cleaned and feature CSVs under `data/processed/`, train the models and generate retention reports.

## Current dataset snapshot

- Rows: 440,833
- Columns: 12
- Target column: `Churn`
- Columns:
- `CustomerID`
- `Age`
- `Gender`
- `Tenure`
- `Usage Frequency`
- `Support Calls`
- `Payment Delay`
- `Subscription Type`
- `Contract Length`
- `Total Spend`
- `Last Interaction`
- `Churn`

The raw file contains one missing value in each column, including the target. These issues will be handled explicitly in the data-cleaning phase rather than silently changed during initialization.
