# Reproducibility Guide

## 1. Environment

Use Python 3.12.

Create/activate your environment, then:

```bash
python -m pip install -r requirements.txt
python scripts/setup_api_key.py
```

## 2. Validate the repository

```bash
sh scripts/check_project.sh
pytest -q
```

## 3. Run the pipeline

From the project root:

```bash
python scripts/run_pipeline.py
```

The orchestrator calls the existing ingestion, cleaning, feature engineering, training, evaluation and retention modules in order.

## 4. Start the API

```bash
uvicorn api.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## 5. Start the dashboard

```bash
streamlit run dashboard/app.py
```

## 6. Docker

```bash
docker compose build api
docker compose up -d --wait
docker compose exec -T dashboard python -m scripts.check_app
```

## Reproducibility controls

- Random seed: `42`
- Stratified test split: `20%`
- Five-fold stratified cross-validation
- Model preprocessing is inside sklearn pipelines
- Model selection uses mean training-fold average precision and then mean training-fold ROC-AUC
- Risk thresholds are explicitly defined in the retention engine

## Important

The pipeline assumes the expected project data files and model dependencies are available. It does not download external data automatically.
