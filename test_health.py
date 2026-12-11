"""Minimal health endpoint and startup smoke tests (Phase 1)."""

from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint_returns_ok() -> None:
    """Verify /health returns 200, expected keys, and educational disclaimer."""
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "GeneWeaver" in payload["service"]
    assert "gpu" in payload
    assert "cuda_available" in payload["gpu"]
    assert "educational" in payload["disclaimer"].lower()


def test_openapi_docs_available() -> None:
    """Verify FastAPI OpenAPI schema and Swagger UI endpoints respond."""
    with TestClient(app) as client:
        openapi_resp = client.get("/openapi.json")
        docs_resp = client.get("/docs")

    assert openapi_resp.status_code == 200
    assert docs_resp.status_code == 200
