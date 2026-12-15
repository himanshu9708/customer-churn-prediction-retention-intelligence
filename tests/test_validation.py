import json
import subprocess

import pandas as pd
import pytest

from scripts import run_pipeline
from src.data.cleaning import clean_data
from src.data.quality import check_dataset
from src.data.validation import get_validation_report


@pytest.fixture
def customers():
    row = {
        "CustomerID": 1, "Age": 30, "Gender": "Female", "Tenure": 10,
        "Usage Frequency": 5, "Support Calls": 2, "Payment Delay": 0,
        "Subscription Type": "Basic", "Contract Length": "Monthly",
        "Total Spend": 100.75, "Last Interaction": 1, "Churn": 0,
    }
    return pd.DataFrame([row, dict(row, CustomerID=2, Churn=1)])


@pytest.mark.parametrize("column,value", [
    ("Churn", 2), ("Age", -1), ("Support Calls", 1.5),
    ("Total Spend", float("inf")), ("Payment Delay", "bad"),
    ("Contract Length", "Weekly"), ("CustomerID", None),
])
def test_invalid_values(customers, column, value):
    customers[column] = value
    with pytest.raises(ValueError, match=column):
        clean_data(customers)


def test_schema(customers):
    with pytest.raises(ValueError, match="Missing required"):
        get_validation_report(customers.drop(columns="Age"))
    with pytest.raises(ValueError, match="Unexpected"):
        get_validation_report(customers.assign(Outcome=1))


def test_duplicate_customers(customers):
    doubled = pd.concat([customers, customers])
    assert get_validation_report(doubled)["repeated_customer_ids"] == 2
    assert len(clean_data(doubled)) == 2
    customers.loc[1, "CustomerID"] = 1
    with pytest.raises(ValueError, match="conflicting"):
        clean_data(customers)


def test_missing_predictors_stay_missing(customers):
    customers.loc[0, "Gender"] = "  "
    customers.loc[1, "Age"] = None
    cleaned = clean_data(customers)
    assert pd.isna(cleaned.loc[0, "Gender"])
    assert pd.isna(cleaned.loc[1, "Age"])
    assert customers.loc[0, "Gender"] == "  "


def test_version_and_failed_report(customers, tmp_path):
    path = tmp_path / "raw.csv"
    customers.to_csv(path, index=False)
    version = check_dataset(path, tmp_path)["sha256"]
    assert check_dataset(path, tmp_path)["sha256"] == version
    customers.assign(Churn=1).to_csv(path, index=False)
    with pytest.raises(ValueError, match="both churn classes"):
        check_dataset(path, tmp_path)
    failed = json.loads((tmp_path / "latest.json").read_text())
    assert failed["status"] == "failed"
    assert failed["sha256"] != version
    assert (tmp_path / f"{version}.json").exists()


def test_failed_ingestion_stops_pipeline(monkeypatch, caplog):
    calls = []

    def fail(command, **kwargs):
        calls.append(command[-1])
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(run_pipeline.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        run_pipeline.main()
    assert calls == ["src.data.run_ingestion"]
    assert "Failed src.data.run_ingestion" in caplog.text
