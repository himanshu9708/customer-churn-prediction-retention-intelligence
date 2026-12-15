import pytest
from fastapi.testclient import TestClient
from api import access
from api.main import app


@pytest.fixture
def api_client(monkeypatch):
    monkeypatch.setattr(access, "API_KEY", "temporary-test-key")
    monkeypatch.setattr(access, "LIMIT", 60)
    access.counts.clear()
    return TestClient(app, headers={"X-API-Key": access.API_KEY})
