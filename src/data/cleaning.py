"""Prepare labeled records without learning statistics from the holdout."""
import pandas as pd

from src.data.validation import CATEGORIES, REQUIRED_COLUMNS, get_validation_report, normalize_text


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    get_validation_report(df)
    cleaned = normalize_text(df)[REQUIRED_COLUMNS]
    for column in REQUIRED_COLUMNS:
        if column not in CATEGORIES:
            cleaned[column] = pd.to_numeric(cleaned[column])

    cleaned = cleaned.dropna(subset=["Churn"]).drop_duplicates().copy()
    cleaned["CustomerID"] = cleaned["CustomerID"].astype("Int64")
    cleaned["Churn"] = cleaned["Churn"].astype(int)
    # Feature imputation happens inside each fitted scikit-learn pipeline.
    return cleaned
