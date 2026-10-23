"""HTTP API ML-сервиса. Запуск: uv run python -m alfa_ml.api  (Swagger — /docs)."""
import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import uvicorn
from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel

from alfa_ml import data, features, llm, service, store
from alfa_ml import templates as tpl
from alfa_ml.contracts import AiPreparationRequested, CollectedNews

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app):
    task = None
    if os.environ.get("RABBITMQ_ENABLED", "1") == "1":
        from alfa_ml import consumer
        task = asyncio.create_task(consumer.run())
    yield
    if task:
        task.cancel()


app = FastAPI(title="Альфа Око — ML-сервис", version="0.1", lifespan=lifespan,
              description="Разбор новостей, карточки «профиль × событие», чат. Форматы — docs/PIPELINE.md")


def _profile(profile_id: str | None, role: str, company_id: str):
    return store.profile(profile_id or f"{company_id}:{role}", role)


@app.get("/health")
def health():
    return {"status": "ok", "llm_spent_rub_24h": round(llm.spent_today(), 2), "templates": list(tpl.load_all())}


class ManualNews(BaseModel):
    title: str
    content: str
    url: str | None = None
    source: str = "manual"
    published_at: datetime | None = None
    company_ids: list[str] | None = None   # для каких компаний строить карточки (по умолчанию — демо-набор)


@app.post("/v1/news", summary="Загрузить любую новость вручную и сразу получить разбор и карточки")
def add_news(n: ManualNews):
    nid = uuid.uuid4().hex
    news = CollectedNews(id=nid, source=n.source, external_id=n.url or nid, title=n.title, content=n.content,
                         url=n.url, published_at=n.published_at or datetime.now(timezone.utc), content_status="full")
    res = service.handle_news(news, nid, n.company_ids)
    return {**res, "article": store.article(nid)}


@app.get("/v1/news/{news_id}", summary="Разобранная новость: шаблоны, таблицы с цитатами, предложения")
def get_news(news_id: str):
    return store.article(news_id) or _404()


@app.get("/v1/feed", summary="Лента новостей компании с меткой: высокий риск / возможность / не учтено / не анализировалась",
         description="scope=company (по умолчанию) — только новости, связанные с компанией (балл связи ≥ 0,35 или есть карточка); "
                     "scope=all — все разобранные новости за период. period: 24h, 3d, 7d, 30d. "
                     "status=not_analyzed — новость подходит компании, но карточку ещё не строили; cardId=null. "
                     "Полная карточка — GET /v1/cards/{cardId}.")
def feed(company_id: str, role: str = "CEO", profile_id: str | None = None, period: str = "24h", scope: str = "company"):
    return service.feed(company_id, _profile(profile_id, role, company_id), period, scope)


@app.get("/v1/summary", summary="Сводка: счётчики и карточки «самое важное» (форма GET /api/news/summary)")
def summary(company_id: str, role: str = "CEO", profile_id: str | None = None, period: str = "24h"):
    return service.summary(company_id, _profile(profile_id, role, company_id), period)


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
        return service.rebuild_card(card_id, instruction)
    except KeyError:
        _404()


@app.post("/v1/prepare", summary="То же, что событие company.ai-preparation.requested: карточки под компанию и роль")
def prepare(ev: AiPreparationRequested):
    return service.prepare(ev)


class ChatIn(BaseModel):
    companyId: str
    message: str
    role: str = "CEO"
    profileId: str | None = None
    contextCardId: str | None = None


@app.post("/v1/chat", summary="Чат: вопрос с цитатами или изменение настроек профиля (форма POST /api/ai/chat)")
def chat(m: ChatIn):
    return service.chat(m.companyId, _profile(m.profileId, m.role, m.companyId), m.message, m.contextCardId)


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


@app.get("/v1/templates")
def templates():
    return tpl.load_all()


@app.post("/v1/templates", summary="Добавить или заменить шаблон (YAML). Проверяются схема, выражения и имена признаков")
def add_template(yaml_text: str = Body(..., media_type="text/plain"), author: str | None = None, company_id: str | None = None):
    try:
        return tpl.save(yaml_text, author=author, scope=[company_id] if company_id else None)
    except Exception as e:
        raise HTTPException(422, str(e))


@app.get("/v1/features", summary="Реестр признаков компании: имя, формула, исходные поля, кто добавил")
def feature_registry():
    return {"features": features.load_all(), "raw_fields": sorted(data.RAW_FIELDS)}


@app.post("/v1/features", summary="Добавить признак (YAML). Проверяются формула и имена полей")
def add_feature(yaml_text: str = Body(..., media_type="text/plain"), author: str = "user", company_id: str | None = None):
    try:
        ft = features.validate(yaml_text, data.RAW_FIELDS)
        return features.save(ft.model_copy(update={"author": author, "scope": [company_id] if company_id else ft.scope}))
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
    return {"applied": service.apply_company_ops(company_id, ops, by), "company": service.company_view(company_id)}


def _404():
    raise HTTPException(404, "не найдено")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8090")))
