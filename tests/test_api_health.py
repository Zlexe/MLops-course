"""Проверки эндпоинта /health."""
from __future__ import annotations


def test_health_returns_ok_with_loaded_model(client) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]