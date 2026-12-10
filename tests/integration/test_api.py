from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from murdok_model_forge.api.app import create_app
from murdok_model_forge.core.config import ForgeSettings

pytestmark = pytest.mark.integration


@pytest.fixture
def client(tmp_path: Path, tiny_model_dir: Path):
    settings = ForgeSettings(
        storage_root=tmp_path / "storage",
        device="cpu",
        allow_network=False,
        job_workers=1,
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["storage_ready"] is True
    assert "cuda_available" in body["hardware"]


def test_import_and_dashboard(client: TestClient, tiny_model_dir: Path) -> None:
    response = client.post("/api/models/import", json={"path": str(tiny_model_dir), "name": "api-tiny"})
    assert response.status_code == 201, response.text
    model = response.json()
    assert model["state"] == "INSPECTED"
    listed = client.get("/api/models")
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    dashboard = client.get("/api/dashboard")
    assert dashboard.status_code == 200
    assert dashboard.json()["models"] == 1


def test_validation_error(client: TestClient) -> None:
    response = client.post("/api/models/import", json={"path": ""})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["fields"]
    assert "Traceback" not in response.text


def test_not_found(client: TestClient) -> None:
    response = client.get("/api/models/mdl_missing")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


def test_destructive_confirmation(client: TestClient, tiny_model_dir: Path) -> None:
    model = client.post(
        "/api/models/import", json={"path": str(tiny_model_dir), "name": "delete-me"}
    ).json()
    response = client.request(
        "DELETE", f"/api/models/{model['model_id']}", json={"confirm": False}
    )
    assert response.status_code == 409
    assert client.get(f"/api/models/{model['model_id']}").status_code == 200
    response = client.request(
        "DELETE", f"/api/models/{model['model_id']}", json={"confirm": True}
    )
    assert response.status_code == 200
    assert client.get(f"/api/models/{model['model_id']}").status_code == 404


def test_headers_and_cors(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in response.headers["content-security-policy"]
    preflight = client.options(
        "/api/models",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.status_code in (200, 204)
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_inference_validation_and_contract(client: TestClient, tiny_model_dir: Path) -> None:
    model = client.post(
        "/api/models/import", json={"path": str(tiny_model_dir), "name": "infer"}
    ).json()
    invalid = client.post(
        "/api/inference/generate",
        json={"model_id": model["model_id"], "prompt": ""},
    )
    assert invalid.status_code == 422
    result = client.post(
        "/api/inference/generate",
        json={"model_id": model["model_id"], "prompt": "The forge", "max_new_tokens": 3},
    )
    assert result.status_code == 200, result.text
    assert result.json()["generated_tokens"] == 3
    assert result.json()["latency_ms"] > 0
