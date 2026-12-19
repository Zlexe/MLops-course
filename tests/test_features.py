"""Проверки препроцессинга: работают без модели и API."""
from __future__ import annotations

import pandas as pd
import pytest

from churn.features import (
    build_preprocessor,
    clean_raw,
    prepare_inference_frame,
    split_features_target,
)


def make_raw_frame() -> pd.DataFrame:
    """Минимальный DataFrame в формате исходного CSV, включая пустой TotalCharges."""
    return pd.DataFrame(
        {
            "customerID": ["0001", "0002", "0003"],
            "gender": ["Female", "Male", "Male"],
            "SeniorCitizen": [0, 1, 0],
            "tenure": [1, 34, 0],
            "MonthlyCharges": [29.85, 56.95, 20.0],
            "TotalCharges": ["29.85", " 1889.5 ", " "],
            "Churn": ["No", "Yes", "No"],
        }
    )


def test_clean_raw_fills_blank_total_charges_with_zero() -> None:
    cleaned = clean_raw(make_raw_frame())

    assert cleaned["TotalCharges"].tolist() == [29.85, 1889.5, 0.0]


def test_clean_raw_accepts_numeric_total_charges() -> None:
    # В API TotalCharges приходит числом, а не строкой: не должно быть ошибки
    df = pd.DataFrame({"TotalCharges": [29.85], "SeniorCitizen": [0]})

    cleaned = clean_raw(df)

    assert cleaned["TotalCharges"].iloc[0] == pytest.approx(29.85)


def test_clean_raw_converts_senior_citizen_to_string() -> None:
    cleaned = clean_raw(make_raw_frame())

    assert set(cleaned["SeniorCitizen"]) == {"0", "1"}


def test_clean_raw_does_not_modify_input() -> None:
    df = make_raw_frame()
    original = df.copy()

    clean_raw(df)

    pd.testing.assert_frame_equal(df, original)


def test_split_features_target_encodes_churn_and_drops_id() -> None:
    cleaned = clean_raw(make_raw_frame())

    X, y = split_features_target(cleaned)

    assert "customerID" not in X.columns
    assert "Churn" not in X.columns
    assert y.tolist() == [0, 1, 0]


def test_split_features_target_returns_none_without_target() -> None:
    cleaned = clean_raw(make_raw_frame().drop(columns=["Churn"]))

    X, y = split_features_target(cleaned)

    assert y is None
    assert "customerID" not in X.columns


def test_build_preprocessor_produces_numeric_matrix() -> None:
    cleaned = clean_raw(make_raw_frame())
    X, _ = split_features_target(cleaned)

    transformed = build_preprocessor(X).fit_transform(X)

    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > len(X.columns) - 1


def test_prepare_inference_frame_matches_training_columns() -> None:
    record = {
        "customerID": "7590-VHVEG",
        "gender": "Female",
        "SeniorCitizen": 0,
        "tenure": 1,
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85,
    }

    frame = prepare_inference_frame(record)

    assert list(frame.columns) == ["gender", "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    assert len(frame) == 1