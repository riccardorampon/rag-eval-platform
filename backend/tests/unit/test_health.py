import time

from fastapi.testclient import TestClient

from rag_eval.api import app


def test_health_returns_503_fast_when_db_unreachable():
    start = time.monotonic()
    response = TestClient(app).get("/api/health")
    assert time.monotonic() - start < 5
    assert response.status_code == 503
    db = response.json()["db"]
    assert isinstance(db, str) and db and db != "ok"


def test_health_schema_is_in_openapi():
    spec = TestClient(app).get("/openapi.json").json()
    responses = spec["paths"]["/api/health"]["get"]["responses"]
    assert responses["200"]["content"]["application/json"]["schema"] == {"$ref": "#/components/schemas/Health"}
    assert responses["503"]["content"]["application/json"]["schema"] == {"$ref": "#/components/schemas/Health"}
