"""Project configuration for the customer churn project."""
from pathlib import Path
import os

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "customer_churn_dataset-training-master.csv"
CLEANED_PATH = DATA_DIR / "processed" / "customer_churn_cleaned.csv"
FEATURES_PATH = DATA_DIR / "processed" / "customer_churn_features.csv"
EVAL_DIR = PROJECT_ROOT / "docs" / "model_evaluation"
MODEL_DIR = PROJECT_ROOT / "models"

APP_NAME = os.getenv("APP_NAME", "Customer Churn Retention Intelligence")
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

API_KEY = os.getenv("API_KEY", "")
