# Интеграция с ML-сервисом

Всё, что нужно, чтобы подключить ML-сервис к Account-Service, News-Collector и фронтенду. Как сервис устроен внутри — [PIPELINE.md](PIPELINE.md); как считаются статусы и ранги — документ для финаналитика.

Ссылки на код ведут на ветку `main-final` этого репозитория; номера строк сверены 29.11.2026.

## Коротко

ML-сервис — один процесс на Python: HTTP API на порту **8090** и два потребителя RabbitMQ.

```mermaid
flowchart LR
    NC[News-Collector] -- "news.collected.v1<br/>брокер news" --> ML[ML-сервис :8090]
    ML -- "news.article.processed.v1" --> NCQ[(news.article.processed)]
    AS[Account-Service] -- "company.ai-preparation.requested.v1<br/>брокер account" --> ML
    ML -- "completed.v1 / failed.v1<br/>только result_id" --> AS
    FE[Фронтенд] -- "лента, аналитика, оценка карточки" --> BI[Business-Impact-Service]
    FE -- "чат, пересборка карточки" --> IN[Insight-Service]
    BI -- "HTTP" --> ML
    IN -- "HTTP" --> ML
```

1. **Новость.** News-Collector публикует новость → ML разбирает её один раз, без привязки к компании, и хранит у себя.
2. **Подготовка.** Пользователь выбрал компанию → фронтенд вызывает `POST /companies/{id}/ai-preparations` в Account-Service → Account шлёт в ML запрос с контекстом компании и ролью → ML отбирает новости, строит карточки, сохраняет результат и отвечает `completed` с `result_id`.
3. **Показ.** Фронтенд берёт статус подготовки из Account, ленту и карточки — из Business-Impact-Service, ответы чата — из Insight-Service. Business-Impact-Service забирает карточки из ML (`GET /v1/results/{result_id}`) и хранит у себя, Insight-Service передаёт вопросы чата в ML (`POST /v1/chat`). Подробно — [Как данные ML доходят до экрана](#как-данные-ml-доходят-до-экрана).

Swagger со всеми полями — `http://localhost:8090/docs`.

## Запуск

```bash
cp .env.example .env            # вписать LLM_API_KEY
uv sync && uv run python -X utf8 -m alfa_ml.api     # или: docker compose up -d --build
```

| Переменная | По умолчанию | Что задаёт |
|---|---|---|
| `LLM_API_KEY` | — | ключ команды к прокси моделей. Без ключа — режим replay: лента, сводка и карточки из `snapshot/`, новые разборы — по ключевым словам, карточки — правилами, чат — поиском по источникам |
| `AS_OF` | — | от какого момента считать окно ленты; в replay по умолчанию — последняя новость снапшота |
| `RABBITMQ_URL` | `amqp://news:news_local@localhost:25672/news` | брокер News-Collector |
| `ACCOUNT_RABBITMQ_URL` | `amqp://account:demo-account-rabbit-password@localhost:25674/account` | брокер Account-Service (другой vhost, другое соединение) |
| `RABBITMQ_ENABLED` / `ACCOUNT_RABBITMQ_ENABLED` | `1` | `0` — не подключаться к брокеру |
| `LLM_BUDGET_RUB_PER_DAY` | `300` | потолок расходов на LLM в сутки |
| `MIN_MATCH_SCORE` | `0.30` | порог связи новости с компанией |
| `RANK_TAU` | `1.25` | ранг 1–10 = округлить(10 × (1 − e^(−дробный ранг / τ))) |
| `CARD_DEADLINE_S` / `CHAT_DEADLINE_S` | `60` / `180` | срок сборки карточки и ответа чата, с |
| `LLM_TIMEOUT_CARD` / `_CHECK` / `_CHAT` / `_DEFAULT` | `30` / `15` / `120` / `60` | таймаут одной попытки вызова модели по роли, с |
| `REPARSE_EVERY_S` / `REPARSE_BATCH` | `300` / `20` | как часто и по сколько переразбирать новости, разобранные без модели |
| `DATA_DIR` | папка CSV организаторов | запасной источник данных о компании |

Полный список — [config.py](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/config.py), пример — [.env.example](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/.env.example). В Docker адреса брокеров задаются через `RABBITMQ_DOCKER_URL` и `ACCOUNT_RABBITMQ_DOCKER_URL` ([compose.yaml](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/compose.yaml)).

## Очереди

| Направление | Брокер | Exchange | Ключ | Очередь | Кто объявляет | Код |
|---|---|---|---|---|---|---|
| News-Collector → ML | news | `news.events` (topic) | `news.collected.v1` | `news.collected` | News-Collector | [consumer.py:60](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/consumer.py#L60) |
| ML → хранилище | news | `news.events` (topic) | `news.article.processed.v1` | `news.article.processed` | ML | [consumer.py:68](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/consumer.py#L68) |
| Account → ML | account | `account-service.ai` (direct) | `company.ai-preparation.requested.v1` | `ml-service.company-ai-preparations` | Account и ML, одинаково | [consumer.py:125](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/consumer.py#L125) |
| ML → Account | account | `account-service.ai` (direct) | `company.ai-preparation.completed.v1` / `.failed.v1` | `account-service.ai-results` | Account и ML, одинаково | [consumer.py:153](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/consumer.py#L153) |

Топология Account повторена один в один: quorum-очереди, DLX `account-service.ai.failed`, `x-delivery-limit=20`. Источник — [Account-Service/broker/topology.py](https://github.com/Alfa-future-hack-okoAI/Account-Service/blob/dev/src/modules/ai_preparations/infrastructure/broker/topology.py). Если аргументы разойдутся, RabbitMQ вернёт `PRECONDITION_FAILED`. Каждый брокер подключается своим циклом: обрыв одного не останавливает другой ([consumer.py:44](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/consumer.py#L44)).

## Account-Service: запрос подготовки и ответ

Контракт задаёт Account-Service: [README_RABBITMQ.md](https://github.com/Alfa-future-hack-okoAI/Account-Service/blob/dev/README_RABBITMQ.md). ML выполняет его так.

**Вход** — `company.ai-preparation.requested.v1`, модель [contracts.py:238](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/contracts.py#L238). Из `context` ML берёт профиль компании, `business_profile` и агрегаты `ml_context` ([data.py:101](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/data.py#L101)). Роль переводится в пресет по полю `aliases`, например «финансовый директор» → `CFO` ([store.py:288](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/store.py#L288), [profiles/](https://github.com/Alfa-future-hack-okoAI/ml/tree/dev/profiles)).

**Что делает ML** ([service.py:182](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/service.py#L182)):

1. Отбирает до `max_news` новостей за `lookback_hours` с баллом связи ≥ `MIN_MATCH_SCORE` (0,30), из сюжета — одну, самую связанную с компанией ([service.py:122](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/service.py#L122)). Новости, которые профиль роли всё равно скроет (ниже минимального уровня, скрытая тема), пропускает до построения карточки.
2. Считает смысловой ключ: компания, роль, `context_version`, правки пользователя, `selection`, набор новостей (`news_revision`), версия шаблонов, признаков, промптов и моделей (`pipeline_version`, [service.py:78](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/service.py#L78)). Есть результат с таким ключом → новый `completed` с прежним `result_id`, без LLM.
3. Иначе строит карточки и сохраняет результат.

**Выход** — строго по [finished.v1.schema.json](https://github.com/Alfa-future-hack-okoAI/Account-Service/blob/dev/contracts/company.ai-preparation.finished.v1.schema.json): лишних полей верхнего уровня нет ([service.py:92](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/service.py#L92)). AMQP-свойства: `type=CompanyAiPreparationCompleted|Failed`, `message_id=event_id`, `correlation_id=request_id`, `app_id=ml-service`, persistent, `mandatory=true`, publisher confirms.

```json
{"event_id": "1acc2774-ff1a-5bc9-ab9a-b3ee98df2a21", "event_type": "company.ai-preparation.completed", "version": 1,
 "occurred_at": "2026-10-23T18:23:39.6Z", "request_id": "316c4d7e-…", "company_id": "73639047-…",
 "role": "собственник бизнеса", "context_version": "sha256:6e61…",
 "result": {"result_id": "49ee50ab-1b38-4b65-9bb1-984af719bc8c", "news_revision": "n5:110ad5914b38e090",
            "pipeline_version": "ml-0.3+d71d9d617518", "generated_at": "2026-10-23T18:23:39.5Z"},
 "error": null}
```

| `error.code` | Когда | `retryable` |
|---|---|---|
| `EXCLUDED_COMPANY` | `ml_context.excluded_from_ml = true` (артефакт обезличивания) | нет |
| `BUDGET_EXHAUSTED` | новости есть, но дневной бюджет LLM кончился до первой карточки | да |
| `ML_INTERNAL_ERROR` | исключение в ML | да |

Нет подходящих новостей → это не ошибка: приходит `completed`, а в результате пустой список и `reason`.

**Надёжность.** ACK уходит только после того, как результат сохранён, а ответ опубликован с подтверждением. Если публикация не прошла, запрос возвращается в очередь. Повторная доставка того же `request_id` получает тот же ответ с тем же `event_id`: Account примет его как безопасный дубль. Одинаковый смысловой ключ не генерируется параллельно.

**Проверено.** Сквозной прогон на брокере из `compose.yaml` Account-Service: топологию объявил их код, ответ принят их моделью `AIPreparationFinished` и их проверками AMQP-свойств, дубль получил тот же `event_id`. В тестах ответ проверяется их JSON-схемой ([test_modular.py](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/tests/test_modular.py), копия схемы — [tests/contracts/](https://github.com/Alfa-future-hack-okoAI/ml/tree/dev/tests/contracts)).

Синхронный вариант того же — `POST /v1/prepare` с телом события. Он возвращает `{"event": <ответ>, "result": <как GET /v1/results>}`. Удобно для отладки без брокера.

### Как данные ML доходят до экрана

Фронтенд не обращается к ML. Оба репозитория интерфейса, [product](https://github.com/Alfa-future-hack-okoAI/product/tree/main-final) и [frontend](https://github.com/Alfa-future-hack-okoAI/frontend/tree/main-final), ходят в Business-Impact-Service (BI) и Insight-Service. На финальный стенд выкладывается `product`. Раздел «HTTP API ML» ниже описывает адреса самого ML: их вызывают BI и Insight.

| Что на экране | Куда обращается фронтенд | Где данные берёт BI или Insight | Готовый компонент в `product` |
|---|---|---|---|
| лента, `notice` и `sameEvent` новости | BI `GET /feed` | своё хранилище, наполняется из ML | [NewsFeedCard.tsx](https://github.com/Alfa-future-hack-okoAI/product/blob/main-final/frontend/src/components/news/NewsFeedCard.tsx), [SameEventSources.tsx](https://github.com/Alfa-future-hack-okoAI/product/blob/main-final/frontend/src/components/news/SameEventSources.tsx) |
| аналитика: карточки, `notice`, `sameEvent` | BI `GET /summary` | своё хранилище, наполняется из ML | [HighlightCard.tsx](https://github.com/Alfa-future-hack-okoAI/product/blob/main-final/frontend/src/components/analytics/HighlightCard.tsx) |
| вид утверждения (`kind`), источники, цепочка (`chain`) | BI `GET /summary` | то же | [ClaimList.tsx](https://github.com/Alfa-future-hack-okoAI/product/blob/main-final/frontend/src/components/analytics/ClaimList.tsx) |
| чат с историей (`history`) и блок «что изменилось» (`changes`) | Insight `POST /chat` | ML `POST /v1/chat` | [chatService.ts](https://github.com/Alfa-future-hack-okoAI/product/blob/main-final/frontend/src/services/chatService.ts), [CardChangesNotice.tsx](https://github.com/Alfa-future-hack-okoAI/product/blob/main-final/frontend/src/components/ai-chat/CardChangesNotice.tsx) |
| оценка карточки «полезно / не полезно» | BI `POST /cards/{card_id}/feedback`, тело `{useful, reason}` | ML `POST /v1/feedback` | — |
| оценка ответа чата | нет | в ML такой оценки нет | — |

Адреса BI начинаются с `/api/business-impact-service/v1`, адреса Insight — с `/api/insight-service/v1`. Таблица составлена по коду веток `main-final` 25.11.2026.

## HTTP API ML

Пути `/api/...` повторяют контракт бэкенда `front-api.md` (в git его нет) и типы фронтенда [src/types/news.ts](https://github.com/Alfa-future-hack-okoAI/frontend/blob/main/src/types/news.ts): параметры в camelCase. Пути `/v1/...` — те же данные с параметрами в snake_case.

Во всех запросах:

- `companyId` — UUID компании из Account-Service или её `external_id` (U_*). Подготовка по событию Account хранит карточки под UUID — их забирает BI и сверяет `company_id`, поэтому лента и сводка по UUID отдают только их. По U_* (сборка product) лента и сводка показывают ещё и снимок карточек под U_*; на одно событие — одна карточка, свежая ([store.py, `cards`](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/store.py#L257)). Чат, меню новости и пересборка сводят UUID к U_* ([api.py, `_cid`](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L72));
- `userId` — UUID пользователя (`requested_by`), по нему ищется его профиль показа `<userId>:<companyId>`;
- `role` — роль из Account, по ней выбирается пресет, если профиля ещё нет.

Если Account ещё не присылал контекст компании, ответ — 404 с объяснением ([api.py:59](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L59)).

| Метод и путь | Параметры | Ответ | Код | Пример |
|---|---|---|---|---|
| `GET /v1/results/{result_id}` | `userId` | карточки результата подготовки под профиль пользователя | [api.py:218](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L218) | [16_result.json](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/examples/16_result.json) |
| `GET /api/news/feed` | `companyId`, `period` (24h, 3d, 7d, 30d), `status` (all, high_risk, opportunity, unaccounted, not_analyzed), `sortBy` (rank, publishedAt), `userId`, `role`, `scope` (company, all), `collapse` (true — пересказы одного события в одном элементе) | лента новостей с меткой | [api.py:296](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L296), [service.py:789](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/service.py#L789) | [17_feed.json](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/examples/17_feed.json) |
| `GET /api/news/summary` | `companyId`, `period`, `userId`, `role` | счётчики и до 10 карточек | [api.py:302](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L302), [service.py:658](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/service.py#L658) | [08_summary_CFO.json](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/examples/08_summary_CFO.json) |
| `GET /api/news/summary/{summaryId}` | `summaryId` из ответа сводки | сохранённая сводка ровно в том виде, в каком её отдали: на неё можно сослаться в результате и показать её позже | [api.py:314](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L314) | — |
| `POST /api/ai/chat` | тело: `companyId`, `message`, `userId`, `role`, `contextFeedItemId`, `history` | ответ с цитатами или применённое изменение | [api.py:346](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L346), [service.py:1151](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/service.py#L1151) | [18_chat.json](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/examples/18_chat.json) |
| `POST /api/news/summary/regenerate` | тело: `companyId`, `period`, `role`, `userId` | достраивает до 5 карточек по самым связанным новостям периода (синхронно, до минуты) и возвращает сводку как `GET /api/news/summary`; модель недоступна — сводка из построенного | [api.py:319](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L319), [service.py:701](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/service.py#L701) | — |
| `POST /api/news/feed/actions` | тело: `companyId`, `userId`, `eventId`, `action` (hide, unhide, pin, unpin), `role` | меню новости: скрытая пропадает из ленты этого пользователя, отмеченная поднимается наверх (`pinned: true`) | [api.py, `front_feed_action`](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py) | — |
| `POST /api/news/feedback` | тело: `cardId`, `userId`, `useful`, `reason`, `role` | оценка карточки, как `POST /v1/feedback` | [api.py, `front_feedback`](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py) | — |
| `GET /v1/digest` | `company_id`, `role`, `user_id` | дайджест-вход: `risks` и `opportunities` — по одному предложению (`text`, может быть `null`) и до трёх карточек с тремя строками для чата; формат — [CHANGES.md](CHANGES.md) | [api.py:163](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L163) | — |
| `POST /v1/news` | тело: заголовок, текст, источник, дата, `company_ids` (не больше 10) | разбор новости и карточки для этих компаний сразу | [api.py:126](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L126) | — |
| `GET /v1/templates`, `POST /v1/templates` | `company_id`; POST — YAML | шаблоны: командные и этой компании; добавить или заменить (проверка схемы и имён) | [api.py:367](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L367) | — |
| `GET /v1/features`, `POST /v1/features` | `company_id`; POST — YAML | реестр признаков компании; добавить признак | [api.py:391](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L391) | — |
| `GET /v1/drafts/{draftId}`, `POST …/apply` | — | черновик шаблона или признака из чата; применить | [api.py:407](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L407) | — |
| `POST /v1/companies/{companyId}/overrides` | тело — операции `set_company_field`, `add_company_note`, `revert` | уточнение данных компании слоем поверх исходных | [api.py:432](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L432) | — |
| `GET /v1/cards/{cardId}` | — | полная карточка: утверждения, источники до строки, трассировка агента | [api.py:175](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L175) | [06_card.json](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/examples/06_card.json) |
| `GET /v1/cards/{cardId}/data` | — | все данные, по которым сделан вывод | [api.py:180](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L180) | [12_card_data_used.json](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/examples/12_card_data_used.json) |
| `GET /v1/cards/{cardId}/history` | — | прежние версии карточки | [api.py:186](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L186) | [14_card_versions.json](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/examples/14_card_versions.json) |
| `POST /v1/cards/{cardId}/rebuild` | тело: `{"instruction": "…"}` | новая версия карточки с уточнением и `changes` — что изменилось в выводах | [api.py:200](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L200) | — |
| `GET /v1/companies/{companyId}/context` | — | таблица признаков компании с формулами, сырые поля, история правок | [api.py:426](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L426) | [13_company_features.json](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/examples/13_company_features.json) |
| `GET /v1/profiles/{profileId}`, `PATCH` | профиль `<userId>:<companyId>`; PATCH — список операций | профиль показа и его версии | [api.py:356](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L356) | — |
| `GET /health` | — | статус, режим LLM (live или replay) и расход за сутки | [api.py:112](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L112) | — |
| `POST /v1/feedback` | тело: `cardId`, `userId`, `useful`, `reason` («не про мой бизнес», «уже знал», «неточный вывод», «непонятно», «нет действия» или свой текст), `role` (по умолчанию `CEO`) | оценка карточки пользователем; повтор заменяет прежнюю. В ответе `profile.feedbackWeights` — веса тем, пересчитанные по оценкам этого пользователя ([PIPELINE.md, раздел 5](PIPELINE.md#5-подача-под-профиль-профиль--событие)) | [api.py:96](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/api.py#L96) | — |
| `GET /v1/quality` | — | мониторинг: проверки карточек, позиция банка, время, расход по моделям, обратная связь, офлайн-оценки | [quality.py:54](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/quality.py#L54) | [QUALITY.md](QUALITY.md) |

### Лента: элемент

| Поле | Что значит |
|---|---|
| `id` | id новости (= `relatedFeedItemId` карточки, = `contextFeedItemId` для чата) |
| `status` / `statusLabel` / `level` | `statusLabel` — «Высокий риск» только при `level = high`, иначе «Риск»; `high_risk`, `opportunity` «Возможность», `unaccounted` «Не учтено» (карточка есть, ни одно правило не сработало), `not_analyzed` «Не анализировалась» (новость подходит компании, но карточку не строили) |
| `rank` | целое 1–10; `null` у `not_analyzed` |
| `rankRaw`, `position` | дробный ранг, по нему сортировка; место в ленте |
| `matchScore` | связь новости с компанией, 0–1; есть и у `not_analyzed` |
| `cardId` | карточка для `GET /v1/cards/{cardId}`; `null` у `not_analyzed` |
| `hiddenByProfile` | карточка есть, но профиль пользователя её скрыл |
| `type`, `source`, `url`, `publishedAt`, `importance` | тип (`news`), источник, ссылка, дата публикации, важность для бизнеса 1–5 |
| `parsedBy`, `notice` | **показать пользователю**: `parsedBy = rules` — модель была недоступна, новость разобрана по ключевым словам; `notice` — текст причины («Новость разобрана без модели: провайдер моделей недоступен…»). У обычной новости `llm` и `null` |
| `modality` | что за сообщение: `decision`, `data`, `plan`, `forecast` (прогноз), `rumor` (слух), `unknown` |
| `sourceLogo`, `imageUrl` | всегда `null`: ML их не знает |
| `storyId`, `sameEvent` | сюжет: другие публикации о том же событии (`id`, `title`, `source`, `url`, `publishedAt`, `cardId`, `sameEventWhy` — почему склеено). Элемент ленты — публикация с карточкой и самым высоким рангом |

Без `scope=all` лента содержит только новости, связанные с компанией.

### Сводка

**Версия сводки.** В ответе сводки есть `summaryId`, `cardVersions` (`{cardId: version}` — версии карточек, из которых она собрана) и `pipelineVersion`. `summaryId` — хэш содержимого без времени расчёта: та же сводка получает тот же id, а если изменилась хоть одна карточка или счётчик, id будет новым. Сводка сохраняется; `GET /api/news/summary/{summaryId}` отдаёт её без пересчёта.

### Карточка: элемент `highlights` (сводка и результат)

Поля как в `front-api.md` и `HighlightItem` фронтенда (`id`, `relatedFeedItemId`, `status`, `publishedAt`, `whatHappened`, `summary`, `affectedAreas`, `details.*`) плюс:

| Поле | Что значит |
|---|---|
| `rank`, `rankRaw`, `position`, `level`, `version` | ранг 1–10, дробный ранг, место, уровень (low, medium, high), версия карточки |
| `details.reasoningBasis.companyFeatures` | данные компании, на которые сослалась карточка, строками |
| `details.reasoningBasis.sourceCitations` | источники строками: «Альфа-Банк · ALFA-7M26 · с. 2, строки 94–95 · 2026-09-07» |
| `details.reasoningBasis.hypotheses` | гипотезы, не подтверждённые источником |
| `details.citations` | те же источники подробно: `quote` (дословная цитата), `page`, `lines`, `url`, `isBankAnalytics` |
| `details.claims` | каждое утверждение карточки по блокам (`what_happened`, `why_important`, `consequences`, `actions`, `bank_view`, `hypotheses`) со своими источниками: `text`, `kind` (`fact` — факт из новости, `bank` — позиция банка, `ai` — вывод модели, `hypothesis` — гипотеза), `sourceIds` (те же `id`, что в `details.citations`), `quote`, `verified` (цитата найдена дословно), `grounded` (вторая модель подтвердила; `null` — не проверялось), `chain` — у косвенного последствия звенья от события к компании `[{text, sourceIds}]`, последнее звено опирается на признак компании; пусто — последствие прямое |
| `sameEvent` (в сводке и результате подготовки) | другие публикации о том же событии, в тех же полях, что `sameEvent` ленты. В сводке это карточки сюжета, уступившие этой по рангу; в результате подготовки — пересказы, по которым карточку не строили |
| `dataUsed` | все входные данные вывода: признаки компании с формулами, значения из новости с цитатами, сработавшие правила с условиями |
| `blocksOrder` | в каком порядке показывать блоки для этой роли |
| `generatedBy`, `notice` | **показать над карточкой**: `generatedBy = rules` — карточка собрана без модели; `notice` — текст для пользователя: карточка без модели или выводы не проверены второй моделью (у утверждения `grounded = null`). У обычной карточки `llm` и `null` |
| `disclaimer` | обязательный дисклеймер |

Код — [service.py:592](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/service.py#L592).

### Чат

Запрос — как во front-api.md. `contextFeedItemId` — id новости из ленты: ML найдёт её карточку для этой компании. Ответ — `replyId`, `createdAt`, `content`, `citations` (с `label`, как метки `[B3]` в тексте, и `quote`), `trace` (`status`, `model`, `executedSteps`, `companyFactorsUsed`), `disclaimer`. Если сообщение что-то меняет, в ответе есть `profile`, `company`, `card` или `draft`.

**История разговора.** `history` — прежние реплики, старые первыми: `[{"role": "user" | "assistant", "content": "…"}]`, не больше 20 реплик, каждая до 4000 символов. Модель видит последние 6, каждую до 600 символов. Если `history` не передана, ML берёт сохранённую историю разговора для пары «профиль × компания» и открытой карточки. Передавать `history` нужно, когда фронтенд показывает свою ленту сообщений и пользователь может её очистить.

**Что изменилось после уточнения.** Если чат пересобрал карточку (пользователь попросил или уточнил данные компании при открытой карточке), в ответе есть `card` и `changes`, а в `content` — одна строка вида «Изменилось: оценка: …; выводов добавлено 1, убрано 1». Тот же `changes` возвращает `POST /v1/cards/{cardId}/rebuild` рядом с полями карточки:

```json
{"from_version": 1, "to_version": 2, "rebuilt": true,
 "status": {"was": "high_risk/medium", "now": "high_risk/high"},
 "channels": [{"template": "key_rate", "channel": "кредит", "was": "high_risk/medium", "now": "high_risk/high"}],
 "blocks": {"consequences": {"added": ["Платежи по кредиту вырастут на 2 млн ₽"], "removed": ["Платежи по кредиту вырастут"]}}}
```

`status` есть, только если оценка карточки изменилась. В `channels` и `blocks` перечислено только изменившееся. `was: null` значит, что канала раньше не было, `now: null` — что канал убран. `rebuilt: false` значит, что модель не ответила и карточка осталась прежней. Фронтенду: показать `added` как новые выводы, `removed` — зачёркнутыми.

Что чат умеет менять — [PIPELINE.md, раздел 6](PIPELINE.md#6-чат-вопросы-и-изменения-через-закрытый-список-операций). Черновик нового шаблона или признака применяется только после ответа пользователя «применить».

## Чего нет или что расходится

Фронтенд в ML напрямую не ходит: лента, карточки и сводка приходят от BI (`/api/business-impact-service/v1`),
чат — от Insight (`/api/insight-service/v1/chat`). Поле, которое ML отдаёт только в своём ответе, до фронтенда
дойдёт, только если его передаст BI или Insight.

Что значат поля карточки, о которых идёт речь ниже:
- `score` — насколько новость связана с компанией, от 0 до 1. Считается по правилам релевантности шаблона и не зависит от пользователя.
- `rank` — цифра от 1 до 10 в кружке на карточке ленты («Важность: N из 10»); по ней сортируется лента. Это `score`, умноженный
  на веса тем в профиле пользователя и по его оценкам, на 1,25 за тему фокуса и на 0,8 + 0,2 × уровень, поэтому у разных ролей
  одна карточка получает разный `rank` ([PIPELINE.md, раздел 5](PIPELINE.md#5-подача-под-профиль-профиль--событие)). `rankRaw` — то же число до перевода в шкалу 1–10.
- `status` — направление влияния: `high_risk` (риск), `opportunity` (возможность), `unaccounted` (правила не сработали),
  `not_analyzed` (карточки ещё нет). Ставит сработавшее правило шаблона с самым высоким уровнем.
- `level` — сила влияния: `low`, `medium` или `high`. Берётся из того же правила, что и `status`, входит в `rank` множителем
  0,8 + 0,2 × уровень и решает метку: «Высокий риск» — только при `high`. Передаётся в контракте ML → BI (`card.level`, обязательное поле); фронтенд получает его
  от BI в `card.level` — в элементе `/feed` и в `/cards` (`analyticsService.ts` уже кладёт его в `level`).
- `kind` утверждения — откуда оно: `fact` — из новости, `bank` — из отчёта Альфа-Банка, `ai` — вывод модели, `hypothesis` — гипотеза.
- Шаблон — описание типа событий (ставка, курс, сырьё, спрос, регулирование) с правилами `status` и `level`. Командные шаблоны лежат
  в репозитории ML, свои пользователь создаёт в чате.

| Что | Как сейчас | Кому решить |
|---|---|---|
| `GET /api/ai/digest` из `front-api.md` | в ML нет; в репозиториях фронтенда такого запроса тоже нет | не расходится |
| `rank` | 1–10; в [src/types/news.ts](https://github.com/Alfa-future-hack-okoAI/frontend/blob/main/src/types/news.ts) в комментарии «1–5» | фронтенд: исправить комментарий; если шкала в интерфейсе рассчитана на 1–5, растянуть её до 10 |
| `reasoningBasis.sourceCitations` | строки, как в типах фронтенда; подробности — в `details.citations` | не расходится |
| `type: alfa_analytics` в ленте | отчёты Альфа-Банка в ленту не попадают, только как источники внутри карточек | обсудить |
| Проверка доступа к данным компании | BI узнаёт у Account роль пользователя в компании и чужому отказывает ([access.py](https://github.com/Alfa-future-hack-okoAI/Business-Impact-Service/blob/main-final/src/modules/impacts/application/access.py)). Сам ML пользователя не проверяет. В `Deployment` 25.11.2026 путь `/api/ml-service/*` открыт снаружи: правка, которая его закрывает (`9c6aa59`), откачена 24.11 | Baben: вернуть `9c6aa59` при следующей выкладке |
| Роль в оценке карточки | BI не передаёт `role` в `POST /v1/feedback`, ML подставляет `CEO`. Веса тем пользователя с другой ролью могут записаться не в тот профиль; запуском не проверено | Baben: передавать `role` |
| «Ключевой триггер из новостей» в дайджесте чата | [aiService.ts](https://github.com/Alfa-future-hack-okoAI/product/blob/main-final/frontend/src/services/aiService.ts) берёт `highlights.slice(0, 3)`: три первые карточки по rank (score × вес профиля), а не по силе влияния. Заголовок в единственном числе, пунктов три. «Влияние на ваш бизнес» — `roleView.forYou[0].text`: вид утверждения не показывается, поэтому ML ставит «Гипотеза:» в текст, если в нём нет слов допущения | Baben: отбирать по статусу и уровню («Высокий риск», высокий уровень — первыми), заголовок — «Ключевые события»; рядом с текстом — значок вида, как в карточке |
| Метка «высокий риск» | `NewsFeedCard.tsx` и `HighlightCard.tsx` пишут «высокий риск» по `status == high_risk`. Этот статус ставит любое правило-риск, в том числе низкого уровня: метка стояла на 56% карточек | Baben: при `status == high_risk` писать «высокий риск», только если `card.level == 'high'`, иначе «риск» (значок `risk` во фронтенде уже есть). `level` в ответе BI уже есть, BI менять не нужно. (ML отдаёт и готовую метку `statusLabel`, но BI её не передаёт) |
| Черновик шаблона в чате (прогон 28.11) | ответ чата сам описывает черновик текстом: название, когда срабатывает, правила; ждёт «применить» или «отмена». Этого достаточно, фронтенду менять ничего не нужно. Структура черновика есть в поле `draft` ответа ML, но передаёт ли его Insight, не проверено, и фронтенд его не читает | при желании: Insight пробрасывает `draft`, Baben показывает его карточкой с кнопками «Применить» и «Отмена» |
| Лента после фильтра статуса | при фильтре по статусу в ленте остаются новости без карточки (`not_analyzed`) | Baben: при фильтре по статусу их не показывать |
| «Скрыть» в ленте | карточка только бледнеет и остаётся на месте; ML кладёт событие в `hidden_events` и в своей ленте его не отдаёт | Baben: убрать карточку из списка, «Вернуть» — в настройках |
| Форма профиля компании | «Выход из убытков» в списке дважды (`FLOW` и `Flow`); УСН принимается при выручке 1,09 млрд ₽ (лимит УСН меньше); выбранная цель на год после сохранения не показывается | Baben |
| Истёкшая сессия | пользователь молча выходит на экран входа, хотя `refresh_token` есть; причина не проверена | Baben: обновлять токен, при неудаче — сообщение |
| Мелочи интерфейса | картинки-заглушки у новостей; «Всего 1366» без пояснения, чего; низкое окно чата | Baben |
| Новое в ML | `GET /v1/templates?company_id=…` и `GET /v1/features?company_id=…` отдают командные шаблоны и свои для компании; в профиле пользователя новое поле `muted_topics` — слова, новости с которыми скрыты из ленты. Фронтенд эти данные сейчас не запрашивает | ничего, пока фронтенд не показывает список шаблонов или настройки профиля |
| Плашка карточки (фидбек экспертов) | ML кладёт в `roleView.brief` три коротких поля: `whatHappened` (что случилось), `action` (что сделать), `summary` (суть); любое может отсутствовать. Передаёт ли BI `roleView` целиком, не проверено | Baben: показывать плашку на карточке, длинную аналитику — сворачиваемой; порядок полей — на ваш выбор |
| Склейка дублей новостей | эвристика без LLM ([stories.py](https://github.com/Alfa-future-hack-okoAI/ml/blob/main-final/alfa_ml/stories.py)): общий шаблон + совпали ключевые поля его таблицы + 24 ч; при неполной таблице — извлечённое не противоречит и 12 ч. На 403 новостях 29.09–28.10 — 42 новости в 14 сюжетах; три пересказа решения ЦБ 23.10 не склеены | ничего |

## Проверить у себя

```bash
uv run python -X utf8 -m pytest -q tests     # 159 офлайн-тестов, в том числе ответ по JSON-схеме Account
curl "http://localhost:8090/api/news/feed?companyId=<uuid>&period=7d&role=финансовый директор"
```
