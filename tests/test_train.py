"""Проверки функций обучения, которые не запускают полный эксперимент."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from churn.train import build_estimator, load_config, split_data, verify_sha256

SPLIT_CFG = {
    "test_size": 0.2,
    "val_size": 0.2,
    "stratify": True,
    "random_state": 42,
}


def make_xy(n: int = 200) -> tuple[pd.DataFrame, pd.Series]:
    X = pd.DataFrame({"feature": range(n)})
    y = pd.Series([0, 1] * (n // 2))
    return X, y


def test_split_data_sizes_are_consistent() -> None:
    X, y = make_xy(200)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, SPLIT_CFG)

    assert len(X_test) == 40
    assert len(X_val) + len(X_train) == 160
    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_test) == len(y_test)


def test_split_data_has_no_overlap() -> None:
    X, y = make_xy(200)

    X_train, X_val, X_test, *_ = split_data(X, y, SPLIT_CFG)

    train_ids = set(X_train["feature"])
    val_ids = set(X_val["feature"])
    test_ids = set(X_test["feature"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_split_data_is_reproducible() -> None:
    X, y = make_xy(200)

    first = split_data(X, y, SPLIT_CFG)
    second = split_data(X, y, SPLIT_CFG)

    assert first[0].equals(second[0])
    assert first[2].equals(second[2])


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [
        ("logistic_regression", LogisticRegression),
        ("random_forest", RandomForestClassifier),
        ("gradient_boosting", GradientBoostingClassifier),
    ],
)
def test_build_estimator_returns_expected_class(name: str, expected_type: type) -> None:
    estimator = build_estimator(name, {}, random_state=42)

    assert isinstance(estimator, expected_type)


def test_build_estimator_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="Неизвестная модель"):
        build_estimator("unknown_model", {}, random_state=42)


def test_verify_sha256_accepts_matching_file(tmp_path: Path) -> None:
    file_path = tmp_path / "data.csv"
    file_path.write_bytes(b"customerID,Churn\n1,No\n")
    expected = hashlib.sha256(file_path.read_bytes()).hexdigest()

    assert verify_sha256(file_path, expected) == expected


def test_verify_sha256_rejects_mismatch(tmp_path: Path) -> None:
    file_path = tmp_path / "data.csv"
    file_path.write_bytes(b"customerID,Churn\n1,No\n")

    with pytest.raises(ValueError, match="SHA256 не совпадает"):
        verify_sha256(file_path, "0" * 64)


def test_verify_sha256_rejects_empty_expected(tmp_path: Path) -> None:
    file_path = tmp_path / "data.csv"
    file_path.write_bytes(b"x")

    with pytest.raises(ValueError, match="не задан"):
        verify_sha256(file_path, "")


def test_verify_sha256_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        verify_sha256(tmp_path / "missing.csv", "0" * 64)


def test_load_config_reads_train_section() -> None:
    cfg = load_config(Path("configs/train.yaml"))

    assert cfg["data"]["target"] == "Churn"
    assert len(cfg["experiments"]) == 3