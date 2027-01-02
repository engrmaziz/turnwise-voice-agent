# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm AS build
RUN pip install --no-cache-dir uv==0.12.5
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
# Dependencies first: they change far less often than the code.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra tts --extra asr --no-install-project
# Weights are part of the image and checked against models/lock.toml, so a
# container never waits for a download and never runs a file nobody hashed.
COPY scripts ./scripts
COPY models ./models
RUN .venv/bin/python scripts/download_models.py --group core

FROM python:3.11-slim-bookworm
WORKDIR /app
# Owned by root and read-only to the server. Only /data is writable.
COPY --from=build /app/.venv ./.venv
COPY --from=build /app/models ./models
COPY server ./server
COPY pipeline ./pipeline
COPY dialogue ./dialogue
COPY nlp ./nlp
COPY tools ./tools
COPY client ./client
COPY data/doctors.txt data/faq.md ./data/
RUN useradd --system --uid 10001 --home-dir /data --create-home turnwise
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TURNWISE_HTTP_HOST=0.0.0.0 \
    TURNWISE_LOG_JSON=true \
    TURNWISE_OTEL_ENABLED=false \
    TURNWISE_ASR_BACKEND=zipformer \
    TURNWISE_TTS_BACKEND=piper \
    TURNWISE_REQUIRE_MODELS=true \
    TURNWISE_CALENDAR_DB_PATH=/data/turnwise.sqlite
USER turnwise
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["python", "-m", "server"]
