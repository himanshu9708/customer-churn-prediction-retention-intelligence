import numpy as np

from api.routes import predictions
from src.retention.retention_engine import intervention

customer = {
    "age": 30, "gender": "Female", "tenure": 10, "usage_frequency": 20,
    "support_calls": 7, "payment_delay": 15, "subscription_type": "Basic",
    "contract_length": "Annual", "total_spend": 100, "last_interaction": 1,
}


def test_missing_champion_returns_503(tmp_path, monkeypatch, api_client):
    monkeypatch.setattr(predictions, "EVAL_DIR", tmp_path)
    response = api_client.post("/api/v1/predict", json=customer)
    assert response.status_code == 503


def test_api_matches_batch_rules(monkeypatch, api_client):
    class TestModel:
        def predict_proba(self, features):
            assert features.loc[0, "spend_per_tenure"] == 10
            assert features.loc[0, "support_call_band"] == "6-8"
            return np.array([[0.2, 0.8]])

    monkeypatch.setattr(predictions, "get_model", lambda: ("test", TestModel()))
    response = api_client.post("/api/v1/predict", json=customer)
    assert response.status_code == 200
    result = response.json()
    batch = intervention({
        "Tenure": 10, "Support Calls": 7, "Payment Delay": 15,
        "Contract Length": "Annual", "Usage Frequency": 20,
    })
    assert result["risk_tier"] == "Critical"
    assert result["recommended_action"] == batch["recommended_action"]
    assert result["risk_reason"] == batch["risk_reason"]


def test_key_required(api_client):
    api_client.headers.pop("X-API-Key")
    for path in ["/api/v1/model/info", "/metrics"]:
        assert api_client.get(path).status_code == 401
    for path in ["/api/v1/predict", "/api/v1/explain", "/api/v1/predict/batch"]:
        assert api_client.post(path, json=customer).status_code == 401
    assert api_client.get("/health").status_code == 200
    response = api_client.get("/metrics", headers={"X-API-Key": "incorrect"})
    assert response.status_code == 401
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


def test_unconfigured_key_fails_closed(monkeypatch, api_client):
    from api import access

    monkeypatch.setattr(access, "API_KEY", "")
    assert api_client.get("/ready").status_code == 503
    assert api_client.get("/metrics").status_code == 503


def test_rate_limit(monkeypatch, api_client):
    from api import access

    monkeypatch.setattr(access, "LIMIT", 1)
    monkeypatch.setattr(access, "time", type("Clock", (), {"monotonic": lambda: 100}))
    assert api_client.get("/metrics").status_code == 200
    response = api_client.get("/metrics")
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "20"
    assert api_client.get("/health").status_code == 200


def test_batch_validation(api_client):
    for rows in [[], [customer] * 101, [customer, dict(customer, age=-2)]]:
        response = api_client.post("/api/v1/predict/batch", json={"customers": rows})
        assert response.status_code == 422


def test_invalid_input(api_client):
    for change in [dict(age=True), dict(Churn=1), dict(gender="private-input"),
                   dict(contract_length="Weekly"), dict(total_spend=-5)]:
        response = api_client.post("/api/v1/predict", json={**customer, **change})
        assert response.status_code == 422
        assert "private-input" not in response.text


def test_batch_order_and_metrics(monkeypatch, api_client):
    class Model:
        def predict_proba(self, features):
            assert features["Age"].tolist() == [30, 40]
            return np.array([[.9, .1], [.1, .9]])

    monkeypatch.setattr(predictions, "get_model", lambda: ("test", Model()))
    before = api_client.get("/metrics").json()["customers_scored"]
    rows = [customer, dict(customer, age=40)]
    response = api_client.post("/api/v1/predict/batch", json={"customers": rows})
    assert [item["risk_tier"] for item in response.json()] == ["Low", "Critical"]
    assert api_client.get("/metrics").json()["customers_scored"] == before + 2
    assert float(response.headers["X-Response-Time-Ms"]) >= 0


def test_safe_error_and_log(monkeypatch, api_client, caplog):
    def broken():
        raise RuntimeError("private failure details")

    monkeypatch.setattr(predictions, "get_model", broken)
    caplog.set_level("INFO", logger="uvicorn.error")
    response = api_client.post("/api/v1/predict", json=customer)
    assert response.status_code == 500
    assert response.headers["X-Request-ID"] in caplog.text
    for value in ["private failure details", "temporary-test-key", "Female"]:
        assert value not in response.text + caplog.text


def test_model_refresh(tmp_path, monkeypatch, api_client):
    import os

    class Model:
        feature_names_in_ = ["Age"]

        def predict_proba(self, features):
            return np.array([[.9, .1]])

    calls = []

    def load(path):
        calls.append(path)
        return Model()

    monkeypatch.setattr(predictions, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(predictions, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(predictions.joblib, "load", load)
    (tmp_path / "champion_model.txt").write_text("xgboost")
    path = tmp_path / "xgboost.joblib"
    assert api_client.get("/ready").status_code == 503
    path.touch()
    assert api_client.get("/ready").status_code == 200
    assert api_client.get("/api/v1/model/info").json()["model"] == "xgboost"
    assert len(calls) == 1
    os.utime(path, (1, 1))
    assert api_client.get("/ready").status_code == 200
    assert len(calls) == 2
