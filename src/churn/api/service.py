"""Загрузка модели и предсказание для HTTP-сервиса.

Модель загружается один раз при старте сервиса. Между запросами состояние не хранится.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from churn.features import prepare_inference_frame

DEFAULT_THRESHOLD = 0.5


class ModelService:
    def __init__(self) -> None:
        self._bundle: dict[str, Any] | None = None

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    @property
    def version(self) -> str | None:
        return self._bundle["version"] if self._bundle else None

    def load(self, model_path: str | Path | None = None) -> None:
        path = Path(model_path or os.getenv("MODEL_PATH", "models/churn_model.joblib"))
        if not path.exists():
            raise FileNotFoundError(
                f"Модель не найдена: {path}. Сначала выполните: uv run python -m churn.train"
            )
        self._bundle = joblib.load(path)

    def predict(self, record: dict[str, Any]) -> dict[str, Any]:
        if self._bundle is None:
            raise RuntimeError("Модель не загружена")

        X = prepare_inference_frame(record)
        X = X.reindex(columns=self._bundle["features"])

        proba = float(self._bundle["pipeline"].predict_proba(X)[:, 1][0])
        return {
            "churn_probability": round(proba, 4),
            "churn_prediction": "Yes" if proba >= DEFAULT_THRESHOLD else "No",
            "threshold": DEFAULT_THRESHOLD,
            "model_version": self._bundle["version"],
        }


model_service = ModelService()