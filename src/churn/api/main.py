"""HTTP-сервис инференса модели оттока клиентов.

Запуск из корня проекта:
    uv run uvicorn churn.api.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from churn.api.schemas import CustomerFeatures, HealthResponse, PredictionResponse
from churn.api.service import model_service

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Без модели сервис не стартует: так требует configs/inference.yaml (required: true)
    model_service.load()
    yield


app = FastAPI(
    title="Churn Prediction API",
    version="1.0.0",
    description="Предсказание вероятности оттока клиента телеком-оператора.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=model_service.is_loaded,
        model_version=model_service.version,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    try:
        result = model_service.predict(customer.model_dump())
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Ошибка инференса: {exc}") from exc
    return PredictionResponse(**result)