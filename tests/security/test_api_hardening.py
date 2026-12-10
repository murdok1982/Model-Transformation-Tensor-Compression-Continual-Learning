from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from murdok_model_forge.api.app import create_app
from murdok_model_forge.core.config import ForgeSettings

pytestmark = pytest.mark.security


def test_headers_and_cors(tmp_path: Path) -> None:
    app = create_app(ForgeSettings(storage_root=tmp_path / "storage", device="cpu"))
    with TestClient(app) as client:
        response = client.get("/api/health")
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert "frame-ancestors 'self'" in response.headers["content-security-policy"]
        assert "access-control-allow-origin" not in response.headers

        allowed = client.options(
            "/api/models",
            headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
        )
        assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

        denied = client.options(
            "/api/models",
            headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "GET"},
        )
        assert denied.headers.get("access-control-allow-origin") != "https://evil.example.com"


def test_token_required(tmp_path: Path) -> None:
    app = create_app(
        ForgeSettings(
            storage_root=tmp_path / "storage",
            device="cpu",
            api_token="a" * 24,
        )
    )
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        unauthorized = client.get("/api/models")
        assert unauthorized.status_code == 401
        assert unauthorized.json()["error"]["code"] == "UNAUTHORIZED"
        authorized = client.get(
            "/api/models", headers={"Authorization": "Bearer " + "a" * 24}
        )
        assert authorized.status_code == 200
