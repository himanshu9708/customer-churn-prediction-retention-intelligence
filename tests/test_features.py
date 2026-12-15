import pandas as pd

from src.features.build_features import engineer_features


def test_zero_tenure_and_band_boundaries():
    data = pd.DataFrame([{
        "CustomerID": 10, "Tenure": 0, "Support Calls": 2,
        "Total Spend": 25, "Usage Frequency": 10, "Payment Delay": 14,
    }])
    features = engineer_features(data)
    assert "CustomerID" not in features
    assert features.loc[0, "spend_per_tenure"] == 25
    assert features.loc[0, "payment_delay_band"] == "8-14"
    assert features.loc[0, "usage_frequency_band"] == "6-10"
