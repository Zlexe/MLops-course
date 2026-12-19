"""Проверки эндпоинта /predict: успешный ответ, валидация и формат результата."""
from __future__ import annotations


def test_predict_returns_valid_response(client, valid_customer) -> None:
    response = client.post("/predict", json=valid_customer)

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in {"Yes", "No"}
    assert body["threshold"] == 0.5
    assert body["model_version"]


def test_predict_label_matches_threshold(client, valid_customer) -> None:
    body = client.post("/predict", json=valid_customer).json()

    expected = "Yes" if body["churn_probability"] >= body["threshold"] else "No"
    assert body["churn_prediction"] == expected


def test_predict_rejects_invalid_contract(client, valid_customer) -> None:
    valid_customer["Contract"] = "Maybe"

    response = client.post("/predict", json=valid_customer)

    assert response.status_code == 422


def test_predict_rejects_unknown_field(client, valid_customer) -> None:
    valid_customer["customerID"] = "7590-VHVEG"

    response = client.post("/predict", json=valid_customer)

    assert response.status_code == 422


def test_predict_rejects_missing_field(client, valid_customer) -> None:
    del valid_customer["tenure"]

    response = client.post("/predict", json=valid_customer)

    assert response.status_code == 422


def test_predict_rejects_negative_charges(client, valid_customer) -> None:
    valid_customer["MonthlyCharges"] = -1.0

    response = client.post("/predict", json=valid_customer)

    assert response.status_code == 422