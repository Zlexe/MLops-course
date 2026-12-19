"""Общие фикстуры для тестов.

Тесты API используют реальную модель из models/churn_model.joblib,
поэтому перед запуском нужно выполнить: uv run python -m churn.train
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from churn.api.main import app

MODEL_PATH = Path("models/churn_model.joblib")

VALID_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


@pytest.fixture(scope="session", autouse=True)
def require_model() -> None:
    if not MODEL_PATH.exists():
        pytest.exit(
            f"Нет модели {MODEL_PATH}. Сначала выполните: uv run python -m churn.train",
            returncode=1,
        )


@pytest.fixture(scope="session")
def client() -> TestClient:
    # with-блок запускает lifespan, то есть загрузку модели, как при реальном старте
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_customer() -> dict:
    return dict(VALID_CUSTOMER)