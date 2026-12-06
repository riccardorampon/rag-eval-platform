import time

from fastapi.testclient import TestClient

from rag_eval.api import app


def test_health_returns_503_fast_when_db_unreachable():
    start = time.monotonic()
    response = TestClient(app).get("/api/health")
    assert time.monotonic() - start < 5
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert isinstance(body["db"], str) and body["db"]
