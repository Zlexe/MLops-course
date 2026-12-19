# Churn Prediction: прогнозирование оттока клиентов

Учебный MLOps-проект: модель предсказывает вероятность оттока клиента телеком-оператора и отдаёт прогноз через HTTP-сервис. Проект покрывает обучение с трекингом экспериментов, тесты, контейнеризацию и документацию.

## Документация

- [DATASET_CARD.md](DATASET_CARD.md): источник данных, контрольная сумма, препроцессинг, ограничения
- [MODEL_CARD.md](MODEL_CARD.md): эксперименты, выбор модели, порог, ограничения
- [REPORT.md](REPORT.md): итоговые результаты для проверки

## Требования

- macOS или Linux
- Python 3.12 (зафиксирован в `.python-version`)
- [uv](https://docs.astral.sh/uv/) для управления окружением
- Docker Desktop (только для запуска в контейнере)

## Установка

```bash
git clone https://github.com/Zlexe/MLops-course.git churn-prediction
cd churn-prediction
uv sync --python 3.12
```

## Данные

Датасет `WA_Fn-UseC_-Telco-Customer-Churn.csv` в Git не хранится. Скачайте его с Kaggle (`blastchar/telco-customer-churn`) и положите в `data/raw/`:

```bash
mkdir -p data/raw
# скопируйте CSV в data/raw/
shasum -a 256 data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

Контрольная сумма должна совпасть с `sha256` в `configs/train.yaml`. Если не совпадает, обучение не запустится.

## Обучение

```bash
uv run python -m churn.train
```

Скрипт обучает три эксперимента из `configs/train.yaml`, логирует их в MLflow и сохраняет лучшую по валидационному ROC-AUC модель в `models/churn_model.joblib`.

Просмотр экспериментов:

```bash
uv run mlflow ui
```

Откройте http://127.0.0.1:5000.

## Тесты

```bash
uv run pytest
```

Тесты требуют обученную модель в `models/`. Порог покрытия — 70%.

## Запуск API

Локально:

```bash
uv run uvicorn churn.api.main:app --host 0.0.0.0 --port 8000
```

В контейнере:

```bash
docker build -t churn-api:1.0.0 .
docker run --rm -p 8000:8000 -v "$(pwd)/models:/models:ro" churn-api:1.0.0
```

Модель в образ не входит, она монтируется из папки `models/`.

## Эндпоинты

- `GET /health` — статус сервиса и версия модели
- `POST /predict` — вероятность оттока для одного клиента
- `GET /docs` — интерактивная документация (Swagger UI)

Пример запроса:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":1,"PhoneService":"No","MultipleLines":"No phone service","InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":29.85,"TotalCharges":29.85}'
```

Ответ содержит `churn_probability`, `churn_prediction`, `threshold` и `model_version`.

## Структура репозитория

```
configs/          настройки обучения и инференса
scripts/          загрузка данных
src/churn/        код: препроцессинг, обучение, API
  features.py     препроцессинг, общий для обучения и инференса
  train.py        эксперименты и логирование в MLflow
  api/            FastAPI-сервис: схемы, сервис инференса, эндпоинты
tests/            тесты препроцессинга, обучения и API
Dockerfile        сборка образа API
```

## Ветки и история

Изменения вносятся через ветки и merge request в `main`. Каждый MR описывает одну логическую часть работы.