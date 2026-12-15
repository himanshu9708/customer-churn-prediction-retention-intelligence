import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from api.routes import predictions
from src.explainability.shap_analysis import explain, waterfall_steps
from src.features.build_features import engineer_features
from src.models.train_models import build_preprocessor

customer = {
    "age": 30, "gender": "Female", "tenure": 10, "usage_frequency": 20,
    "support_calls": 7, "payment_delay": 15, "subscription_type": "Basic",
    "contract_length": "Annual", "total_spend": 100, "last_interaction": 1,
}


@pytest.fixture(scope="module")
def fitted():
    raw = pd.DataFrame([{
        "Age": 30, "Gender": "Female", "Tenure": 10, "Usage Frequency": 20,
        "Support Calls": 7, "Payment Delay": 15, "Subscription Type": "Basic",
        "Contract Length": term, "Total Spend": 100, "Last Interaction": 1,
    } for term in ["Annual", "Monthly"]] * 15)
    X = engineer_features(raw)
    model = Pipeline([
        ("preprocessor", build_preprocessor(X)),
        ("model", XGBClassifier(n_estimators=4, n_jobs=1, random_state=42)),
    ])
    model.fit(X, [0, 1] * 15)
    return model, X


def test_grouped_contributions(fitted):
    model, X = fitted
    baseline, values, probabilities = explain(model, X)
    assert set(values.columns) == set(X.columns)
    assert values.iloc[0]["Contract Length"] < 0 < values.iloc[1]["Contract Length"]
    np.testing.assert_allclose(baseline + values.sum(axis=1),
                               np.log(probabilities / (1 - probabilities)), atol=1e-5)


def test_waterfall_preserves_total():
    row = pd.Series({"Age": .2, "Support Calls": -2, "Tenure": -.3})
    steps = waterfall_steps(row, .5, limit=1)
    assert steps.index.tolist() == ["Support Calls", "Other features"]
    assert steps.end.iloc[-1] == pytest.approx(.5 + row.sum())


def test_explanation_matches_prediction(fitted, monkeypatch, api_client):
    monkeypatch.setattr(predictions, "get_model", lambda: ("xgboost", fitted[0]))
    result = api_client.post("/api/v1/explain", json=customer).json()
    prediction = api_client.post("/api/v1/predict", json=customer).json()
    assert result["churn_probability"] == pytest.approx(prediction["churn_probability"], abs=1e-6)
    assert "CustomerID" not in result["contributions_log_odds"]
    assert "Churn" not in result["contributions_log_odds"]


def test_other_champion(monkeypatch, api_client):
    monkeypatch.setattr(predictions, "get_model", lambda: ("random_forest", None))
    assert api_client.post("/api/v1/explain", json=customer).status_code == 503
