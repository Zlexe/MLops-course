"""Препроцессинг датасета Telco Customer Churn.

Один и тот же код используется при обучении (train.py) и в HTTP-сервисе (api/service.py),
чтобы препроцессинг в продакшене совпадал с экспериментом.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def clean_raw(df: pd.DataFrame, fill_total_charges_zero: bool = True) -> pd.DataFrame:
    """Приводит данные к корректным типам.

    В CSV TotalCharges — строка, у 11 клиентов с tenure = 0 значение пустое.
    В API то же поле приходит как число. Значение сначала приводится к строке,
    поэтому функция работает и с CSV, и с JSON-запросом.
    """
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(
        out["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    if fill_total_charges_zero:
        out["TotalCharges"] = out["TotalCharges"].fillna(0.0)
    out["SeniorCitizen"] = out["SeniorCitizen"].astype(str)
    return out


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
    """Отделяет признаки от целевой переменной и удаляет идентификатор.

    Если колонки Churn нет (как при инференсе), возвращает y = None.
    """
    X = df.drop(columns=[c for c in (ID_COLUMN, TARGET_COLUMN) if c in df.columns])
    if TARGET_COLUMN not in df.columns:
        return X, None
    y = (df[TARGET_COLUMN] == "Yes").astype(int)
    return X, y


def build_preprocessor(X: pd.DataFrame, numeric_columns: list[str] | None = None) -> ColumnTransformer:
    """Строит трансформер: масштабирование числовых и one-hot для категориальных признаков."""
    numeric_columns = numeric_columns or NUMERIC_COLUMNS
    categorical_columns = [c for c in X.columns if c not in numeric_columns]

    numeric_pipeline = Pipeline([("scale", StandardScaler())])
    categorical_pipeline = Pipeline(
        [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def prepare_training_data(
    df: pd.DataFrame, preprocessing_cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.Series]:
    """Полный путь подготовки обучающих данных из DataFrame и секции preprocessing конфига."""
    cleaned = clean_raw(df, preprocessing_cfg.get("fill_total_charges_zero", True))
    X, y = split_features_target(cleaned)
    if y is None:
        raise ValueError(f"В данных нет целевой колонки {TARGET_COLUMN!r}")
    return X, y


def prepare_inference_frame(record: dict[str, Any]) -> pd.DataFrame:
    """Превращает один входной объект из API в DataFrame того же формата, что и при обучении."""
    df = pd.DataFrame([record])
    cleaned = clean_raw(df)
    X, _ = split_features_target(cleaned)
    return X