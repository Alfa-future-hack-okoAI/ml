FROM python:3.12-slim@sha256:a0f57064cbdcd6285fa45f51237ab0b35ea8ebaed06a1f5973e89e19dfb86704
COPY --from=ghcr.io/astral-sh/uv:0.8.15@sha256:a5727064a0de127bdb7c9d3c1383f3a9ac307d9f2d8a391edc7896c54289ced0 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" STATE_DIR=/state
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY alfa_ml ./alfa_ml
COPY templates ./templates
COPY features ./features
COPY profiles ./profiles
COPY prompts ./prompts
COPY аналитика_md ./аналитика_md
COPY snapshot ./snapshot
RUN groupadd --gid 10001 ml && useradd --uid 10001 --gid ml --no-create-home ml \
    && mkdir -p /state && chown ml:ml /state
USER 10001:10001
EXPOSE 8090
CMD ["python", "-m", "alfa_ml.api"]
