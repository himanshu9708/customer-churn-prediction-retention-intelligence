import pandas as pd

from src.data import run_cleaning


def test_cleaning_saves_csv_in_new_folder(tmp_path, monkeypatch):
    row = {
        "CustomerID": 1, "Age": 30, "Gender": " Female ", "Tenure": 10,
        "Usage Frequency": 5, "Support Calls": 2, "Payment Delay": 0,
        "Subscription Type": "Basic", "Contract Length": "Monthly",
        "Total Spend": 100, "Last Interaction": 1, "Churn": 0,
    }
    raw = pd.DataFrame([row, row, dict(row, Churn=None)])
    output = tmp_path / "processed" / "cleaned.csv"
    monkeypatch.setattr(run_cleaning, "load_raw_data", lambda: raw)
    monkeypatch.setattr(run_cleaning, "CLEANED_PATH", output)
    run_cleaning.main()
    cleaned = pd.read_csv(output)
    assert len(cleaned) == 1
    assert cleaned.loc[0, "Gender"] == "Female"


def test_demo_data_never_overwrites_existing_csv(tmp_path):
    import pytest
    from scripts.demo_data import create_sample
    from src.data.quality import check_dataset

    create_sample(tmp_path)
    source = next(tmp_path.glob("*.csv"))
    before = source.read_bytes()
    assert check_dataset(source, tmp_path / "quality")["eligible_rows"] == 300
    with pytest.raises(FileExistsError):
        create_sample(tmp_path)
    assert source.read_bytes() == before
