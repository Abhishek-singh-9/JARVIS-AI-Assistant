"""
JARVIS — API Tests (Milestone 1)
==================================
Tests for the core FastAPI endpoints.
Run with:  pytest tests/test_api.py -v
"""

import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


class TestRootEndpoints:
    """Tests for the root and health check endpoints."""

    def test_root_returns_200(self):
        """Root endpoint should return HTTP 200."""
        response = client.get("/")
        assert response.status_code == 200

    def test_root_has_correct_keys(self):
        """Root response should contain expected keys."""
        response = client.get("/")
        data = response.json()
        assert "message" in data
        assert "docs" in data
        assert "health" in data
        assert "websocket" in data

    def test_root_message_contains_jarvis(self):
        """Root message should mention J.A.R.V.I.S."""
        response = client.get("/")
        assert "J.A.R.V.I.S" in response.json()["message"]

    def test_health_returns_200(self):
        """Health endpoint should return HTTP 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_has_status_field(self):
        """Health response must have a status field."""
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert data["status"] in ("online", "degraded")

    def test_health_has_subsystems(self):
        """Health response should report subsystem statuses."""
        response = client.get("/health")
        data = response.json()
        assert "subsystems" in data
        subsystems = data["subsystems"]
        assert "database" in subsystems
        assert "gemini_ai" in subsystems

    def test_health_database_online(self):
        """Database should be online when tests run."""
        response = client.get("/health")
        data = response.json()
        assert data["subsystems"]["database"] == "online"

    def test_health_has_version(self):
        """Health endpoint should return the app version."""
        response = client.get("/health")
        data = response.json()
        assert "version" in data

    def test_health_has_timestamp(self):
        """Health endpoint should include a UTC timestamp."""
        response = client.get("/health")
        data = response.json()
        assert "timestamp" in data
        assert data["timestamp"].endswith("Z")  # UTC format

    def test_docs_accessible(self):
        """Swagger UI docs should be accessible."""
        response = client.get("/docs")
        assert response.status_code == 200

    def test_openapi_schema_accessible(self):
        """OpenAPI JSON schema should be accessible."""
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        assert schema["info"]["title"] == "J.A.R.V.I.S API"
