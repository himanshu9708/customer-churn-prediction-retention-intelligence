"""Check the trained model, API and dashboard locally or inside Compose."""
import os

import httpx
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app
from dashboard.scoring import SAMPLE
from src.config.settings import API_KEY, PROJECT_ROOT


def check_api(client):
    assert client.get("/ready").status_code == 200
    assert client.get("/api/v1/model/info").status_code == 401
    headers = {"X-API-Key": API_KEY}
    result = client.post("/api/v1/predict", json=SAMPLE, headers=headers)
    result.raise_for_status()
    batch = client.post("/api/v1/predict/batch", json={"customers": [SAMPLE]}, headers=headers)
    assert batch.json() == [result.json()]
    print("API readiness, authentication and scoring passed")


if __name__ == "__main__":
    if os.getenv("CHURN_API_HOST") == "api":
        with httpx.Client(base_url="http://api:8000", timeout=30) as client:
            check_api(client)
        httpx.get("http://localhost:8501/_stcore/health").raise_for_status()
    else:
        with TestClient(app) as client:
            check_api(client)

    dashboard = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not dashboard.exception and len(dashboard.metric) == 3
    dashboard.radio(key="page").set_value("Single prediction").run()
    dashboard.button[0].click().run()
    assert not dashboard.exception and len(dashboard.metric) == 2
    print("Dashboard overview and prediction passed")
