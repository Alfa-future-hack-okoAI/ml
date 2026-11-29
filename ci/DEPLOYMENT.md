# Публикация ML через Deployment

Бизнес-код `alfa_ml/`, шаблоны, признаки, профили, промпты и снапшот остаются исходными.
Изменения здесь относятся к сборке образа и CI/CD.

## Обычный релиз

1. Открыть PR в `main-final`. CI устанавливает зависимости строго из `uv.lock`, запускает существующие тесты без LLM и проверяет production-образ.
2. После merge в `main-final` публикуется приватный образ `ghcr.io/alfa-future-hack-okoai/ml-service` для linux/amd64, тег — SHA коммита.
3. GitHub App с доступом только к Deployment обновляет `images/ml.env` по digest. Это запускает автоматический серверный deploy.

Ручной workflow_dispatch и PR выполняют только проверки. Релиз публикуется из push в `main-final` (`.github/workflows/ci.yml`).
Для первого PR main и dev объединяются с сохранением обеих историй: исходная main была очищена под релиз и не имеет общего предка с dev. Force-push не нужен.

## Настройки GitHub

- Repository variable `DEPLOYMENT_APP_ID` — ID существующего приложения деплоя.
- Environment `release`, разрешающий только `main-final`; secret `DEPLOYMENT_APP_PRIVATE_KEY`.
- Пакету `ml-service` дать Deployment Read в Manage Actions access. Пакет остаётся приватным.
- Ключ LLM и серверные AMQP-пароли в Actions этого репозитория не требуются.

## Сервер

Конфигурация и Compose находятся в репозитории Deployment. ML использует `/state`
на постоянном volume и `/data` только для чтения. Код и CSV не монтируются с Mac.
Публичный префикс `/api/ml-service`, Swagger `/api/ml-service/docs` задаются
Gateway и параметром Uvicorn `--root-path`; файлы API не меняются.

Внутренний URL для BI: `http://ml:8090`. Один worker обслуживает HTTP и существующих
потребителей RabbitMQ в vhost news/account. Перед обновлением ML останавливается,
а Deployment сохраняет резервные копии SQLite. Штатный snapshot используется только
при первом запуске с пустым состоянием, как предусмотрено исходным ML.

Публичный ML API временно открыт без JWT и отдельного пароля по решению владельца стенда.

## Проверки локально

```bash
uv sync --frozen
python ci/prepare_test_data.py /tmp/ml-ci-data
DATA_DIR=/tmp/ml-ci-data COMPANY_NAMES_CSV=/tmp/ml-ci-data/companies_names.csv LLM_API_KEY= uv run --no-sync pytest -q
docker build --tag ml-service:check .
python ci/smoke_image.py ml-service:check
```

Синтетические CSV создаются только для CI. Production получает исходные CSV Account
и реальные снимки бизнес-контекста из RabbitMQ. Smoke-проверка использует собственный
временный Docker volume и удаляет его после завершения.
