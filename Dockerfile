FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.8.15 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUTF8=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY alfa_ml ./alfa_ml
COPY templates ./templates
COPY features ./features
COPY profiles ./profiles
COPY prompts ./prompts
COPY аналитика_md ./аналитика_md
COPY snapshot ./snapshot
EXPOSE 8090
CMD ["uv", "run", "--no-sync", "python", "-m", "alfa_ml.api"]
