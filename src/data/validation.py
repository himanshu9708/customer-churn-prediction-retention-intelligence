"""Quality checks for the customer snapshot used for training."""
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "CustomerID", "Age", "Gender", "Tenure", "Usage Frequency",
    "Support Calls", "Payment Delay", "Subscription Type",
    "Contract Length", "Total Spend", "Last Interaction", "Churn",
]

CATEGORIES = {
    "Gender": ["Female", "Male"],
    "Subscription Type": ["Basic", "Standard", "Premium"],
    "Contract Length": ["Annual", "Monthly", "Quarterly"],
}


def normalize_text(df):
    data = df.copy()
    for column in CATEGORIES:
        if column in data:
            text = data[column].astype("string").str.strip()
            data[column] = text.replace("", pd.NA)
    return data


def inspect_data(df):
    data = normalize_text(df)
    missing = data.isna().sum()
    errors = []
    report = {
        "row_count": len(data),
        "column_count": len(data.columns),
        "missing_value_columns": {k: int(v) for k, v in missing.items() if v},
        "duplicate_rows": int(data.duplicated().sum()),
        "errors": errors,
        "status": "failed",
    }
    absent = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    extra = sorted(set(data.columns) - set(REQUIRED_COLUMNS))
    if absent:
        errors.append(f"Missing required columns: {absent}")
    if extra or data.columns.has_duplicates:
        errors.append(f"Unexpected or duplicate columns: {extra}")
    if data.empty:
        errors.append("No customer rows found")
    if errors:
        return report

    for column in REQUIRED_COLUMNS:
        values = data[column]
        if column in CATEGORIES:
            invalid = values.notna() & ~values.isin(CATEGORIES[column])
        else:
            numbers = pd.to_numeric(values, errors="coerce")
            invalid = values.notna() & (~np.isfinite(numbers) | (numbers < 0))
            if column != "Total Spend":
                invalid |= numbers.notna() & (numbers != numbers.round())
            if column == "Churn":
                invalid |= values.notna() & ~numbers.isin([0, 1])
            data[column] = numbers
        if invalid.any():
            errors.append(f"{column}: {int(invalid.sum())} invalid values")

    labeled = data.dropna(subset=["Churn"])
    report["churn_values"] = sorted(labeled["Churn"].drop_duplicates().tolist()) if not errors else []
    if labeled.empty:
        errors.append("No labeled customers available")
    else:
        if labeled["CustomerID"].isna().any():
            errors.append("Missing CustomerID on labeled rows")
        for column in REQUIRED_COLUMNS:
            if labeled[column].isna().all():
                errors.append(f"{column} is missing for all labeled customers")

    ids = labeled["CustomerID"].dropna()
    report["repeated_customer_ids"] = int(ids[ids.duplicated()].nunique())
    distinct = labeled.drop_duplicates()
    conflicts = distinct.loc[distinct["CustomerID"].duplicated(), "CustomerID"].nunique()
    report["conflicting_customer_ids"] = int(conflicts)
    if conflicts:
        errors.append(f"{conflicts} customer IDs have conflicting records")
    report["eligible_rows"] = len(distinct)
    if not errors:
        report["status"] = "passed"
    return report


def get_validation_report(df):
    report = inspect_data(df)
    if report["errors"]:
        raise ValueError("; ".join(report["errors"]))
    return report
