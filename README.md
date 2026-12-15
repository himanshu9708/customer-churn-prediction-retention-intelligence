# Customer churn prediction and retention intelligence

Which customers might leave, and who should a retention team contact first? This project trains three classifiers on a customer snapshot, ranks customers by estimated churn risk and suggests outreach using simple business rules. FastAPI serves predictions. Streamlit lets you inspect the data, score new customers and download a priority list.

![Streamlit overview showing 440,832 customers, risk distribution and filters](docs/screenshots/overview.jpg)

## What the model learned

XGBoost made seven mistakes on the 88,167-row test split. That result deserves scrutiny. Every monthly subscriber in the supplied snapshot was labeled as churned. Four other conditions also perfectly identified churn within their respective groups. Together, these five conditions covered **94.53% of all churners**.

| Model | Test accuracy | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic regression | 91.48% | 96.35% | 88.32% | 0.967300 |
| Random forest | 99.85% | 99.99% | 99.75% | 0.999996 |
| XGBoost | 99.9921% | 100% | 99.986% | 0.999999776 |

Precision and recall use a 0.50 cutoff. See the [unrounded comparison](reports/model_audit/model_comparison.csv).

Removing support calls, total spend, payment delay, contract length, age and their derived features reduced XGBoost ROC-AUC to **0.667**. The [model audit](reports/model_audit/README.md) includes the feature removal experiment, shuffled-label checks and calibration results.

![Observed and predicted churn by contract length in the dashboard](docs/screenshots/analytics.jpg)

## Architecture

```mermaid
flowchart TD
    A[Raw CSV] --> B[Validate and clean]
    B --> C[Engineer features]
    C --> D[Stratified split]
    D --> E[Five-fold training and model selection]
    D --> F[Holdout evaluation]
    E --> F
    E --> G[Saved model]
    G --> H[FastAPI]
    G --> I[Streamlit]
    G --> J[Retention rules and scoring]
    J --> K[Priority CSV]
    K --> I
```

The raw file contains 440,833 rows. Cleaning removes one unlabeled row. Customer IDs stay out of the model. Each training fold fits its own imputation, scaling and category encoding. The selection rule compares mean average precision, breaking ties with mean ROC-AUC. The dashboard can score locally even when the API is offline.

## Run locally

Use Python 3.12. Run these commands from the project folder in a macOS or Linux terminal. On macOS, install OpenMP with `brew install libomp` if XGBoost reports a missing `libomp.dylib`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/setup_api_key.py
python -m pytest
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell. The shell checks below require Bash or a compatible shell.

**First run** — The original CSV is excluded from this version. For a demo, run `python scripts/demo_data.py` before training. This creates 300 fictional rows and will produce different results from the published audit. To reproduce the original results, place the [12-column CSV](docs/data_dictionary.md) at `data/raw/customer_churn_dataset-training-master.csv`. If the trained models and retention reports are already present, skip training to preserve them. A fresh checkout needs this step because generated models and customer-level outputs are ignored by Git.

```bash
python scripts/run_pipeline.py
```

This regenerates processed data, models, evaluation reports and retention scores. To check only the input file, use `python -m src.data.run_ingestion`. To test the full workflow on 300 fictional rows in a temporary folder, use `sh scripts/check_install.sh`.

Start the dashboard in the activated environment.

```bash
streamlit run dashboard/app.py --server.address 127.0.0.1
```

Open [Streamlit](http://127.0.0.1:8501). Try **Customer analytics** to compare contract types, **Batch prediction** to download a sample CSV and score up to 100 rows, or **Retention queue** to select a customer and inspect their SHAP explanation. The other views cover individual predictions, model comparisons and API monitoring.

For API access, activate the same environment in a second terminal.

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [API docs](http://127.0.0.1:8000/docs), choose **Authorize** and enter the value of `API_KEY` from the local `.env`. Keep this file private. The [API guide](docs/api/README.md) includes a Python request example, batch format, limits and errors.

## Run with Docker

Start Docker Desktop or Docker Engine with Compose v2. To check a second machine without installing Python or copying customer records, use the [isolated Docker check](docs/deployment/README.md).

```bash
sh scripts/check_install.sh docker
```

For the full application, put the CSV in the path above. If you have no local key, create a private `.env` file with `API_KEY=` followed by a long random value. The local setup script can also generate it. Run training on a fresh checkout or when model library versions differ. Training overwrites generated outputs.

```bash
docker compose build api
docker compose run --rm train
docker compose up -d --wait
docker compose exec -T dashboard python -m scripts.check_app
docker compose down
```

Leave out the final command while using the app. The URLs are the same as for local setup. Both services share one image and read generated files through read-only mounts. The training service writes its outputs into the project folder.

## Limitations

- This dataset has no observation dates or defined prediction horizon. The original holdout also influenced earlier model choices. Test on a separately collected, later cohort before using the scores for outreach.
- The overview includes training customers. Its counts describe the snapshot. They do not measure future accuracy or campaign impact.
- SHAP values explain model behavior in log-odds. Age and gender influence scores and merit review. Rule-based recommendations have no measured causal effect. SHAP currently requires XGBoost.
- This is a local portfolio application. Streamlit has no sign-in, and API limits and counters apply to one worker. Keep customer records private and use only trusted model files.

## Where to look

| Location | Purpose |
|---|---|
| [Pipeline](scripts/run_pipeline.py) | Execution order and logging |
| [Data checks](docs/cleaning_decisions.md) | Invalid records, duplicates and dataset fingerprints |
| [Modeling](docs/modeling.md) | Training, evaluation, cost scenarios and audit commands |
| [Explanations](src/explainability/shap_analysis.py) | Run `python -m src.explainability.shap_analysis` for a summary and waterfall chart |
| [Tests](docs/testing/README.md) | Local checks and automated workflow |
