from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import scoring
from dashboard.scoring import SAMPLE, read_customers


def csv_bytes(rows):
    return pd.DataFrame(rows).to_csv(index=False).encode()


def test_template_and_order():
    rows = [SAMPLE, dict(SAMPLE, age=45)]
    customers = read_customers(BytesIO(csv_bytes(rows)))
    assert [item.model_dump() for item in customers] == rows


@pytest.mark.parametrize("rows", [
    [dict(SAMPLE, Churn=1)], [SAMPLE] * 101, [dict(SAMPLE, tenure=-1)],
    [dict(SAMPLE, gender="unknown")], [dict(SAMPLE, age=25.5)],
])
def test_bad_csv(rows):
    with pytest.raises(ValueError):
        read_customers(BytesIO(csv_bytes(rows)))


def test_batch_upload(monkeypatch):
    class Model:
        def predict_proba(self, features):
            return np.array([[.8, .2], [.1, .9]])

    monkeypatch.setattr(scoring, "get_model", lambda: ("demo", Model()))
    app = AppTest.from_string("from dashboard.scoring import scoring_page\nscoring_page(True)")
    app.run(timeout=20)
    content = csv_bytes([SAMPLE, dict(SAMPLE, age=40)])
    app.file_uploader[0].upload("input.csv", content, "text/csv").run(timeout=20)
    assert not app.exception
    assert app.dataframe[0].value.risk_tier.tolist() == ["Low", "Critical"]
    assert len(app.get("download_button")) == 2


def test_monitoring_with_api(monkeypatch, api_client):
    from api.routes import predictions
    from dashboard import operations

    monkeypatch.setattr(predictions, "get_model", lambda: ("xgboost", object()))
    monkeypatch.setattr(operations, "API_KEY", "temporary-test-key")
    monkeypatch.setattr(operations.httpx, "Client", lambda **kwargs: api_client)
    app = AppTest.from_string("from dashboard.operations import monitoring\nmonitoring()")
    app.run(timeout=20)
    assert not app.exception
    assert app.success[0].value == "API ready"
    assert len(app.metric) == 5


def test_monitoring_offline(monkeypatch):
    from dashboard import operations

    def offline(**kwargs):
        raise operations.httpx.ConnectError("offline")

    monkeypatch.setattr(operations.httpx, "Client", offline)
    app = AppTest.from_string("from dashboard.operations import monitoring\nmonitoring()")
    app.run(timeout=20)
    assert not app.exception
    assert "unavailable" in app.info[0].value
