# Базовый образ зафиксирован до патч-версии: та же версия Python, что и локально
FROM python:3.12.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    MODEL_PATH=/models/churn_model.joblib \
    PATH="/app/.venv/bin:$PATH"

# uv фиксируем версией, чтобы сборка была воспроизводимой
COPY --from=ghcr.io/astral-sh/uv:0.8.13 /uv /bin/uv

WORKDIR /app

# Сначала зависимости: слой кэшируется, пока не меняется pyproject.toml или uv.lock
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# Затем код и конфиги
COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-dev

# Модель в образ не кладём: её монтируем при запуске в /models
RUN useradd --create-home appuser && mkdir /models && chown appuser /models
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "churn.api.main:app", "--host", "0.0.0.0", "--port", "8000"]