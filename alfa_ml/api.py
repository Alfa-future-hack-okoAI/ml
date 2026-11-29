"""HTTP API ML-сервиса. Запуск: uv run python -m alfa_ml.api  (Swagger — /docs)."""
import asyncio
import json
import logging
import os
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

import uvicorn
from fastapi import Body, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from alfa_ml import config, data, features, intake, llm, quality, service, store
from alfa_ml import templates as tpl
from alfa_ml.contracts import AiPreparationRequested, CollectedNews

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("alfa_ml.api")


@asynccontextmanager
async def lifespan(app):
    # Finish the rules migration before the API and queue consumers can read or rebuild cards.
    n = await asyncio.to_thread(service.refresh_rule_status)
    log.info("статусы карточек пересчитаны по правилам шаблонов: изменено %s", n)
    task = None
    if os.environ.get("RABBITMQ_ENABLED", "1") == "1":
        from alfa_ml import consumer
        task = asyncio.create_task(consumer.run())
    reparse = asyncio.create_task(_reparse_loop())
    yield
    reparse.cancel()
    if task:
        task.cancel()


async def _reparse_loop():
    """Новости, разобранные без модели, — заново моделью, когда она снова отвечает (service.reparse_pending)."""
    while True:
        await asyncio.sleep(config.REPARSE_EVERY_S)
        try:
            await asyncio.to_thread(service.reparse_pending)
        except Exception:
            log.exception("переразбор новостей без модели упал; следующий проход через %s с", config.REPARSE_EVERY_S)


app = FastAPI(title="Альфа Око — ML-сервис", version="0.3", lifespan=lifespan,
              description="Как подключиться — docs/INTEGRATION.md. Как устроено внутри — docs/PIPELINE.md")


@app.exception_handler(KeyError)
def _no_company(request: Request, e: KeyError):
    """Компании нет ни в контексте от Account-Service, ни в CSV организаторов."""
    return JSONResponse(status_code=404, content={"detail": f"Нет данных о компании {e}: Account-Service ещё не присылал "
                                                            "company.ai-preparation.requested по ней (POST /companies/{id}/ai-preparations)"})


@app.exception_handler(llm.LLMError)
def _no_model(request: Request, e: llm.LLMError):
    """Модель недоступна: нет ключа (replay после дедлайна), обрыв провайдера, кончился бюджет. Готовое — из кэша и БД."""
    return JSONResponse(status_code=503, content={"detail": f"Модель сейчас недоступна, новые разборы и ответы чата не строятся "
                                                            f"(режим {config.LLM_MODE}). Готовые карточки и лента работают. {e}"})


def _cid(company_id: str) -> str:
    """UUID компании из Account-Service → её U_*: под ним ML хранит карточки, профили и правки. U_* — как есть."""
    raw = store.company_raw(company_id)
    return (raw or {}).get("external_id") or company_id


def _profile(profile_id: str | None, role: str | None, company_id: str, user_id: str | None = None):
    """Профиль показа: у пользователя Account — «<userId>:<companyId>»."""
    preset = role or "CEO"
    key = profile_id or (f"{user_id}:{company_id}" if user_id else f"{company_id}:{preset}")
    return store.account_profile(key, role) if user_id and role else store.profile(key, preset)


FEEDBACK_REASONS = ("не про мой бизнес", "уже знал", "неточный вывод", "непонятно", "нет действия")


class FeedbackIn(BaseModel):
    cardId: str
    userId: str
    useful: bool
    reason: str | None = None     # для «не полезно»: одна из FEEDBACK_REASONS или свой текст
    role: str | None = None      # Account role, when supplied by BI


@app.post("/v1/feedback", summary="Оценка карточки пользователем: полезно / не полезно и причина (идёт в /v1/quality)",
          description="Причины для кнопок: " + "; ".join(FEEDBACK_REASONS) + ". Повторная оценка того же пользователя заменяет прежнюю.")
def feedback(f: FeedbackIn):
    if (card := store.card(f.cardId)) is None:
        raise HTTPException(404, f"карточки {f.cardId} нет")
    p = service.record_feedback(card, f.userId, f.useful, (f.reason or "")[:200] or None, f.role)
    # веса тем по оценкам — только в профиле этого пользователя (service.apply_feedback)
    return {"ok": True, "profile": {"id": p.profile_id, "version": p.version, "feedbackWeights": p.feedback_weights}}


@app.get("/v1/quality", summary="Мониторинг качества: проверки карточек, позиция банка, время, расход LLM, офлайн-оценка ленты",
         description="Что значит каждое поле и какие пороги — docs/QUALITY.md")
def quality_report():
    return quality.report()


@app.get("/health")
def health():
    return {"status": "ok", "llm_mode": config.LLM_MODE, "llm_spent_rub_24h": round(llm.spent_today(), 2), "templates": list(tpl.load_all())}


class ManualNews(BaseModel):
    title: str
    content: str
    url: str | None = None
    source: str = "manual"
    published_at: datetime | None = None
    company_ids: list[str] | None = Field(None, max_length=10)   # для каких компаний строить карточки (по умолчанию — демо-набор)


@app.post("/v1/news", summary="Загрузить любую новость вручную и сразу получить разбор и карточки")
def add_news(n: ManualNews):
    nid = uuid.uuid4().hex
    news = CollectedNews(id=nid, source=n.source, external_id=n.url or nid, title=n.title, content=n.content,
                         url=n.url, published_at=n.published_at or datetime.now(timezone.utc), content_status="full")
    news, reasons = intake.check_news(news)       # те же проверки, что у новости из очереди
    if reasons:
        raise HTTPException(422, "; ".join(reasons))
    res = service.handle_news(news, nid, n.company_ids)
    return {**res, "article": store.article(nid)}


@app.get("/v1/news/{news_id}", summary="Разобранная новость: шаблоны, таблицы с цитатами, предложения")
def get_news(news_id: str):
    return store.article(news_id) or _404()


@app.get("/v1/feed", summary="Лента новостей компании с меткой: высокий риск / возможность / не учтено / не анализировалась",
         description="scope=company (по умолчанию) — только новости, связанные с компанией (балл связи ≥ 0,35 или есть карточка); "
                     "scope=all — все разобранные новости за период. period: 24h, 3d, 7d, 30d. "
                     "include_hidden=true — вернуть скрытые пользователем новости с excluded=true для серого отображения. "
                     "status=not_analyzed — новость подходит компании, но карточку ещё не строили; cardId=null. "
                     "Полная карточка — GET /v1/cards/{cardId}.")
def feed(company_id: str, role: str | None = None, user_id: str | None = None, profile_id: str | None = None, period: str = "24h",
         scope: str = "company", status: str = "all", sort_by: str = "rank", collapse: bool = True,
         include_story: bool = False, include_hidden: bool = False):
    # без _cid: на UUID (BI) — только карточки этого UUID, на U_* (product) — и его UUID (store.cards)
    return service.feed(company_id, _profile(profile_id, role, company_id, user_id), period, scope, status, sort_by,
                        collapse, include_story, include_hidden)


@app.get("/v1/summary", summary="Сводка: счётчики и карточки «самое важное» (форма GET /api/news/summary)")
def summary(company_id: str, role: str | None = None, user_id: str | None = None, profile_id: str | None = None,
            period: str = "24h", include_period_totals: bool = False, prepare_role_views: bool = True):
    return service.summary(company_id, _profile(profile_id, role, company_id, user_id), period,
                           include_period_totals, prepare_role_views=prepare_role_views)


@app.get("/v1/digest", summary="Дайджест-вход: одно предложение о рисках, одно о возможностях, под каждым — id карточек")
def digest(company_id: str, role: str | None = None, user_id: str | None = None, profile_id: str | None = None):
    from alfa_ml import digest as dg
    p = _profile(profile_id, role, company_id, user_id)
    return dg.with_lines(dg.build(company_id, p), p)


@app.get("/v1/summary/{summary_id}", summary="Сохранённая сводка по summaryId: ровно то, что было показано")
def summary_by_id(summary_id: str):
    return store.summary(summary_id) or _404()


@app.get("/v1/cards/{card_id}", summary="Полная карточка: утверждения, источники до строки, каналы, трассировка")
def card(card_id: str):
    return store.card(card_id) or _404()


@app.get("/v1/cards/{card_id}/data", summary="Все данные, по которым сделаны выводы карточки: признаки компании, таблица новости, правила")
def card_data(card_id: str):
    c = store.card(card_id) or _404()
    return service.data_used(c)


@app.get("/v1/cards/{card_id}/history", summary="Прежние версии карточки")
def card_history(card_id: str):
    return store.card_history(card_id)


@app.post("/v1/cards/build", summary="Построить карточку для пары событие × компания")
def build(event_id: str = Body(...), company_id: str = Body(...)):
    from alfa_ml import pipeline
    a = store.article(event_id) or _404()
    c = pipeline.build_card(a, company_id, prev=store.card(f"card_{event_id}_{company_id}"))
    store.save_card(c, a.published_at)
    return c


@app.post("/v1/cards/{card_id}/rebuild", summary="Перестроить карточку с уточнением пользователя (новая версия, старая — в истории)")
def rebuild(card_id: str, instruction: str | None = Body(None, embed=True)):
    try:
        old = store.card(card_id)
        c = service.rebuild_card(card_id, instruction)
    except KeyError:
        _404()
    # поля карточки — как раньше; changes — что изменилось в выводах относительно прежней версии
    return {**c.model_dump(mode="json"), "changes": service.card_changes(old, c)}


@app.post("/v1/prepare", summary="То же, что событие company.ai-preparation.requested, синхронно: ответное событие + результат",
          description="event — ровно то, что ушло бы в company.ai-preparation.completed/failed; result — как GET /v1/results/{result_id}.")
def prepare(ev: AiPreparationRequested):
    body, res = service.prepare(ev)
    return {"event": body, "result": service.render_result(res, ev.requested_by) if res else None}


@app.get("/v1/results/{result_id}", summary="Результат подготовки по result_id из completed: карточки под профиль пользователя",
         description="Зафиксированные порядок, версии и профиль подготовки. По summaryId доступен снимок сводки. "
                     "userId используется для старых результатов, у которых профиль показа отдельно не сохранялся. "
                     "Доступ пользователя к компании проверяется на стороне BI и Account.")
def result(result_id: str, userId: str | None = None):
    res = store.result(result_id) or _404()
    return service.render_result(res, userId)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatIn(BaseModel):
    companyId: str
    message: str
    role: str = "CEO"
    userId: str | None = None
    profileId: str | None = None
    contextCardId: str | None = None
    contextFeedItemId: str | None = None   # id новости из ленты (как во front-api.md); карточка ищется по паре новость × компания
    # прежние реплики разговора, старые первыми; не передана — сервис берёт сохранённую историю «профиль × компания × карточка»
    history: list[ChatTurn] | None = Field(None, max_length=20)


# Ответ чата считается до минуты, а прокси по дороге (туннель демо-стенда) рвёт соединение раньше, и фронтенд
# повторяет тот же запрос. Повтор не запускает второй расчёт: он ждёт уже идущий, а готовый ответ отдаётся
# повторам ещё CHAT_KEEP секунд. Заодно изменение профиля из чата не применяется дважды.
# Готовый ответ отдаётся повтору, только пока в этом разговоре не было другой реплики: иначе второе «применить»
# (к новому черновику) и второй «какие у меня настройки?» получали старый ответ, а действие не выполнялось (прогон 28.11).
_chat_runs: dict[tuple, tuple[Future, float]] = {}
_chat_last: dict[tuple, tuple] = {}      # разговор → ключ его последнего запроса
_chat_lock = threading.Lock()
_chat_pool = ThreadPoolExecutor(max_workers=4)
CHAT_KEEP = 600


def _context_card(m: ChatIn, cid: str) -> str | None:
    """Карточка новости, о которой спрашивают. Подготовка Account хранит карточки под UUID компании, снимок — под U_*;
    BI отдаёт id новости как UUID с дефисами, а ML мог сохранить его без дефисов — пробуем все варианты."""
    if m.contextCardId:
        return m.contextCardId if store.card(m.contextCardId) else None
    if not m.contextFeedItemId:
        return None
    return next((c for n in service.event_keys(m.contextFeedItemId) for co in dict.fromkeys((m.companyId, cid))
                 if store.card(c := f"card_{n}_{co}")), None)


@app.post("/v1/chat", summary="Чат: вопрос с цитатами, изменение профиля, данных компании, карточки, шаблонов (форма POST /api/ai/chat)")
def chat(m: ChatIn):
    cid = m.companyId
    card_id = _context_card(m, cid)
    event_id = m.contextFeedItemId
    hist = [h.model_dump() for h in m.history] if m.history is not None else None
    conv = (m.profileId, m.role, cid, m.userId, card_id, event_id)
    key = conv + (m.message, json.dumps(hist, ensure_ascii=False))
    now = time.monotonic()
    with _chat_lock:
        for k in [k for k, (f, t) in _chat_runs.items() if f.done() and now - t > CHAT_KEEP]:
            del _chat_runs[k]
        if key in _chat_runs and _chat_runs[key][0].done() and _chat_last.get(conv) != key:
            del _chat_runs[key]           # между повтором и прежним ответом была другая реплика — это новый запрос
        _chat_last[conv] = key
        if key not in _chat_runs or (_chat_runs[key][0].done() and _chat_runs[key][0].exception()):
            role = m.role if "role" in m.model_fields_set else None
            p = _profile(m.profileId, role, cid, m.userId)
            _chat_runs[key] = (_chat_pool.submit(
                lambda: service.chat_front(service.chat(cid, p, m.message, card_id, hist, event_id=event_id)),
            ), now)
        fut = _chat_runs[key][0]
    try:
        return fut.result(timeout=config.CHAT_DEADLINE_S + 15)
    except FutureTimeout:   # ответ ещё готовится: повтор того же вопроса заберёт его, а не начнёт заново
        raise HTTPException(504, "Ответ ещё готовится — повторите запрос через минуту.")


# ── пути и параметры в форме front-api.md и репозитория frontend (camelCase) ──
@app.get("/api/news/feed", summary="= GET /v1/feed в форме front-api.md: companyId, period, status, sortBy")
def front_feed(companyId: str, period: str = "24h", status: str = "all", sortBy: str = "rank", role: str | None = None,
               userId: str | None = None, scope: str = "company", collapse: bool = True):
    return feed(companyId, role, userId, None, period, scope, status, sortBy, collapse)


@app.get("/api/news/summary", summary="= GET /v1/summary в форме front-api.md")
def front_summary(companyId: str, period: str = "24h", role: str | None = None, userId: str | None = None):
    return summary(companyId, role, userId, None, period)


class RegenerateIn(BaseModel):
    companyId: str
    period: str = "24h"
    role: str | None = None
    userId: str | None = None


@app.get("/api/news/summary/{summaryId}", summary="= GET /v1/summary/{summary_id}")
def front_summary_by_id(summaryId: str):
    return summary_by_id(summaryId)


@app.post("/api/news/summary/regenerate", summary="Достроить карточки по главным новостям периода и вернуть сводку (как GET /api/news/summary)")
def front_regenerate(m: RegenerateIn):
    cid = _cid(m.companyId)
    return service.regenerate(cid, _profile(None, m.role, cid, m.userId), m.period)


class FeedActionIn(BaseModel):
    companyId: str
    userId: str
    eventId: str                              # id новости из ленты
    action: Literal["hide", "unhide", "pin", "unpin"]
    role: str | None = None


@app.post("/api/news/feed/actions", summary="Меню новости в ленте: скрыть / вернуть / отметить как важное / снять отметку",
          description="Меняет профиль показа «<userId>:<companyId>» (как PATCH /v1/profiles); скрытая новость пропадает из ленты, "
                      "отмеченная — поднимается наверх.")
def front_feed_action(m: FeedActionIn):
    p, done = service.apply_ops(_profile(None, m.role, m.companyId, m.userId), [{"op": m.action, "event_id": m.eventId}])
    return {"profileVersion": p.version, "applied": done}


@app.post("/api/news/feedback", summary="= POST /v1/feedback: «полезно / не полезно» под карточкой")
def front_feedback(f: FeedbackIn):
    return feedback(f)


@app.post("/api/ai/chat", summary="= POST /v1/chat в форме front-api.md")
def front_chat(m: ChatIn):
    return chat(m)


@app.get("/v1/profiles/presets")
def presets():
    return store.presets()


@app.get("/v1/profiles/{profile_id}")
def get_profile(profile_id: str, role: str = "CEO"):
    return {"profile": store.profile(profile_id, role), "history": store.profile_history(profile_id)}


@app.patch("/v1/profiles/{profile_id}", summary="Изменить профиль операциями: weight/mute/unmute/focus/block_order/min_level/pin/hide")
def patch_profile(profile_id: str, ops: list[dict] = Body(...), role: str = "CEO"):
    p, done = service.apply_ops(store.profile(profile_id, role), ops)
    return {"profile": p, "applied": done}


@app.get("/v1/templates", summary="Шаблоны; с company_id — только командные и шаблоны этой компании")
def templates(company_id: str | None = None):
    return tpl.visible(store.company_keys(company_id)) if company_id else tpl.load_all()


def _author(author: str | None, token: str | None) -> str:
    """Кто пишет шаблон или признак по HTTP. «team» — только с верным X-Admin-Token (ML_ADMIN_TOKEN), иначе 403."""
    if author == "team":
        if config.ADMIN_TOKEN and token == config.ADMIN_TOKEN:
            return "team"
        raise HTTPException(403, "командные шаблоны и признаки меняются файлами в репозитории или с админ-токеном")
    return author if (author or "").startswith("user:") else f"user:{author or 'anonymous'}"


@app.post("/v1/templates", summary="Добавить или заменить шаблон (YAML). Проверяются схема, выражения и имена признаков")
def add_template(yaml_text: str = Body(..., media_type="text/plain"), author: str | None = None, company_id: str | None = None,
                 x_admin_token: str | None = Header(None)):
    who = _author(author, x_admin_token)
    try:
        return tpl.save(yaml_text, author=who, scope=[company_id] if company_id else None)
    except Exception as e:
        raise HTTPException(422, str(e))


@app.get("/v1/features", summary="Реестр признаков компании: имя, формула, исходные поля, кто добавил")
def feature_registry(company_id: str | None = None):
    feats = features.visible(store.company_keys(company_id)) if company_id else features.load_all()
    return {"features": feats, "raw_fields": sorted(data.RAW_FIELDS)}


@app.post("/v1/features", summary="Добавить признак (YAML). Проверяются формула и имена полей")
def add_feature(yaml_text: str = Body(..., media_type="text/plain"), author: str | None = None, company_id: str | None = None):
    who = _author(author, None)              # признаки команды — только файлами features/*.yaml
    try:
        ft = features.validate(yaml_text, data.RAW_FIELDS)
        return features.save(ft.model_copy(update={"author": who, "scope": [company_id] if company_id else ft.scope}))
    except Exception as e:
        raise HTTPException(422, str(e))


@app.get("/v1/drafts/{draft_id}", summary="Черновик шаблона или признака из чата")
def get_draft(draft_id: str):
    return store.draft(draft_id) or _404()


@app.post("/v1/drafts/{draft_id}/apply", summary="Подтвердить и применить черновик")
def apply_draft(draft_id: str):
    try:
        return service.apply_draft(draft_id)
    except Exception as e:
        raise HTTPException(422, str(e))


@app.get("/v1/companies/demo")
def demo():
    return [{"id": u, **{k: v for k, v in data.context(u)[0].items() if k not in ("buyers", "suppliers", "_src")}}
            for u in data.demo_companies()]


@app.get("/v1/companies/{company_id}/context",
         summary="Таблица признаков компании: значение, формула, исходные поля, происхождение; сырые поля; история правок")
def company(company_id: str):
    return service.company_view(company_id)


@app.post("/v1/companies/{company_id}/overrides",
          summary="Уточнить данные компании: set_company_field / add_company_note / revert. Исходные данные не меняются")
def company_overrides(company_id: str, ops: list[dict] = Body(...), by: str = "user"):
    by = by if by.startswith("user") else f"user:{by}"     # правка о компании всегда пользовательская, не «данные»
    return {"applied": service.apply_company_ops(company_id, ops, by), "company": service.company_view(company_id)}


def _404():
    raise HTTPException(404, "не найдено")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8090")))
