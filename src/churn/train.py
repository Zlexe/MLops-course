"""Обучение трёх экспериментов из configs/train.yaml с логированием в MLflow.

Запуск из корня проекта:
    uv run python -m churn.train
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from churn.features import build_preprocessor, prepare_training_data

CONFIG_PATH = Path("configs/train.yaml")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)["train"]


def verify_sha256(path: Path, expected: str) -> str:
    """Считает SHA256 файла и сверяет с значением из конфига.

    Если значение в конфиге пустое или не совпадает, обучение не запускается:
    так гарантируется, что эксперимент идёт на тех же данных, что указаны в документации.
    """
    if not path.exists():
        raise FileNotFoundError(f"Нет файла датасета: {path}. Запустите scripts/download_data.py")
    if not expected:
        raise ValueError("В configs/train.yaml не задан data.sha256")

    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()

    if actual != expected:
        raise ValueError(f"SHA256 не совпадает: ожидали {expected}, получили {actual}")
    return actual


def get_git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def split_data(
    X: pd.DataFrame, y: pd.Series, split_cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Единое разбиение для всех экспериментов: сначала test, затем validation из остатка."""
    stratify_all = y if split_cfg["stratify"] else None
    random_state = split_cfg["random_state"]

    X_rest, X_test, y_rest, y_test = train_test_split(
        X,
        y,
        test_size=split_cfg["test_size"],
        stratify=stratify_all,
        random_state=random_state,
    )

    stratify_rest = y_rest if split_cfg["stratify"] else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest,
        y_rest,
        test_size=split_cfg["val_size"],
        stratify=stratify_rest,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_estimator(model_name: str, params: dict[str, Any], random_state: int):
    if model_name == "logistic_regression":
        return LogisticRegression(random_state=random_state, **params)
    if model_name == "random_forest":
        return RandomForestClassifier(random_state=random_state, n_jobs=-1, **params)
    if model_name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=random_state, **params)
    raise ValueError(f"Неизвестная модель в конфиге: {model_name}")


def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Метрики по методике из конфига. Положительный класс — клиент ушёл (Churn = Yes = 1)."""
    proba = pipeline.predict_proba(X)[:, 1]
    pred = pipeline.predict(X)
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "f1_positive": float(f1_score(y, pred, pos_label=1)),
        "accuracy": float(accuracy_score(y, pred)),
    }


def run_experiment(
    exp: dict[str, Any],
    data: dict[str, Any],
    random_state: int,
    dataset_sha256: str,
    git_commit: str,
    dataset_version: str,
) -> dict[str, Any]:
    name = exp["name"]
    params = exp.get("params", {})

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags(
            {
                "git_commit": git_commit,
                "dataset_sha256": dataset_sha256,
                "dataset_version": dataset_version,
            }
        )
        mlflow.log_params({"model": exp["model"], **params})
        mlflow.log_dict(exp, "experiment.json")

        estimator = build_estimator(exp["model"], params, random_state)
        pipeline = Pipeline(
            [
                ("preprocess", build_preprocessor(data["X_train"])),
                ("model", estimator),
            ]
        )
        pipeline.fit(data["X_train"], data["y_train"])

        val_metrics = evaluate(pipeline, data["X_val"], data["y_val"])
        test_metrics = evaluate(pipeline, data["X_test"], data["y_test"])

        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        return {
            "name": name,
            "run_id": run.info.run_id,
            "pipeline": pipeline,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }


def main() -> None:
    cfg = load_config()
    data_cfg = cfg["data"]
    split_cfg = cfg["split"]
    eval_cfg = cfg["evaluation"]
    tracking_cfg = cfg["tracking"]
    artifacts_cfg = cfg["artifacts"]

    raw_path = Path(data_cfg["raw_path"])
    dataset_sha256 = verify_sha256(raw_path, data_cfg["sha256"])
    git_commit = get_git_commit()

    df = pd.read_csv(raw_path)
    X, y = prepare_training_data(df, cfg["preprocessing"])
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, split_cfg)

    data = {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }

    if tracking_cfg.get("tracking_uri"):
        mlflow.set_tracking_uri(tracking_cfg["tracking_uri"])
    mlflow.set_experiment(tracking_cfg["experiment_name"])

    results = [
        run_experiment(
            exp,
            data,
            random_state=split_cfg["random_state"],
            dataset_sha256=dataset_sha256,
            git_commit=git_commit,
            dataset_version=data_cfg["dataset_version"],
        )
        for exp in cfg["experiments"]
    ]

    # Выбор лучшей модели только по валидации, test в выборе не участвует
    best = max(results, key=lambda r: r["val_metrics"][eval_cfg["primary_metric"]])
    version = f"{best['name']}-{dataset_sha256[:8]}"

    model_dir = Path(artifacts_cfg["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{artifacts_cfg['model_name']}.joblib"
    joblib.dump(
        {
            "pipeline": best["pipeline"],
            "version": version,
            "experiment": best["name"],
            "features": list(X.columns),
        },
        model_path,
    )

    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_artifact(str(model_path))
        mlflow.set_tags({"best_model": "true", "model_version": version})

    print(f"\nЛучший эксперимент: {best['name']} (версия модели: {version})")
    print(f"Модель сохранена: {model_path}")
    print("\nРезультаты:")
    for r in results:
        print(
            f"  {r['name']:<20} val_roc_auc={r['val_metrics']['roc_auc']:.4f}  "
            f"test_roc_auc={r['test_metrics']['roc_auc']:.4f}  "
            f"test_f1={r['test_metrics']['f1_positive']:.4f}"
        )


if __name__ == "__main__":
    main()