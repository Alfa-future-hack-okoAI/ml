#!/usr/bin/env bash
# Тесты Business-Impact-Service без Poetry: зависимости из его pyproject.toml ставятся во временное окружение uv.
# Тесты с базой пропускаются (нужен TEST_DATABASE_URL на базу *_test); их и миграции гоняет CI BI.
#
# Запуск из корня ml:  bash tools/test_bi.sh [аргументы pytest]
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root/_team/Business-Impact-Service"
uv run --no-project -p 3.14 \
  --with "fastapi>=0.143.3,<0.144" --with uvicorn --with "pydantic>=2.14.1" --with pydantic-settings \
  --with "sqlalchemy[asyncio]>=2.1.4" --with asyncpg --with alembic --with "aio-pika>=10.1.1" \
  --with jsonschema --with "httpx>=0.28.1,<0.29" --with "PyJWT[crypto]" --with pytest \
  python -X utf8 -m pytest -q tests "$@"
