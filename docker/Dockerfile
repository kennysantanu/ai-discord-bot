# syntax=docker/dockerfile:1
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY requirements-v2.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-compile -r requirements-v2.txt

COPY aibot/ ./aibot/
COPY modules/ ./modules/

RUN mkdir -p /app/data && chown -R appuser:appuser /app

USER appuser
VOLUME /app/data

CMD ["python", "-m", "aibot", "run", "bot"]
