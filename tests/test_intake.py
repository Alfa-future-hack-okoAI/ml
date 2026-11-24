"""Проверка входящих новостей (alfa_ml/intake.py) и её место в очереди и POST /v1/news. Офлайн, без LLM."""
import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

from alfa_ml import consumer, intake, pipeline, service, store
from alfa_ml.contracts import CollectedNews

NOW = datetime(2026, 11, 24, 12, tzinfo=timezone.utc)


def _news(**kw):
    base = dict(id="n-in", source="interfax", external_id="n-in", title="Банк России сохранил ключевую ставку",
                content="Совет директоров Банка России сохранил ключевую ставку на уровне 14% годовых.",
                url="https://www.interfax.ru/x", published_at=NOW)
    return CollectedNews(**{**base, **kw})


def test_good_news_is_accepted_and_normalized():
    n, reasons = intake.check_news(_news(title="  Банк России сохранил ставку  ", published_at=datetime(2026, 11, 24, 9),
                                         content="x" * (intake.MAX_CONTENT + 10), url="javascript:alert(1)"), NOW)
    assert reasons == []
    assert n.title == "Банк России сохранил ставку" and n.published_at.tzinfo is not None
    assert len(n.content) == intake.MAX_CONTENT and n.url is None


def test_bad_news_is_rejected_with_reason():
    assert "нет заголовка" in intake.check_news(_news(title="   "), NOW)[1]
    assert any("из будущего" in r for r in intake.check_news(_news(published_at=NOW + timedelta(days=3)), NOW)[1])
    assert any("нет текста" in r for r in intake.check_news(_news(title="ЦБ", content=None), NOW)[1])
    assert intake.check_news(_news(published_at=NOW + timedelta(hours=5)), NOW)[1] == []   # сдвиг часов — не отказ
    assert intake.check_event("news.deleted", 1) and intake.check_event("news.collected", 2)


class _Msg:
    def __init__(self, body: bytes, message_id: str = "m-1"):
        self.body, self.message_id = body, message_id

    @asynccontextmanager
    async def process(self, requeue=False):
        yield


class _Exchange:
    def __init__(self):
        self.sent = []

    async def publish(self, message, routing_key):
        self.sent.append(json.loads(message.body))


def _event(news: CollectedNews, event_id: str) -> bytes:
    return json.dumps({"event_id": event_id, "event_type": "news.collected", "version": 1,
                       "news": json.loads(news.model_dump_json())}).encode()


def test_queue_records_broken_and_rejected_messages():
    asyncio.run(consumer._news(_Msg(b"{not json", "m-broken"), _Exchange()))
    asyncio.run(consumer._news(_Msg(_event(_news(id="n-empty", title=" "), "e-empty")), _Exchange()))
    stats = store.intake_stats(1)
    reasons = " ".join(r["reason"] for r in stats["top_rejected"])
    assert stats["by_status"].get("rejected", 0) >= 2 and "битое сообщение" in reasons and "нет заголовка" in reasons


def test_duplicate_news_does_not_call_model_twice(monkeypatch):
    a = pipeline.rules_article(_news(id="n-dup"), reason="x").model_copy(update={"parsed_by": "llm"})
    store.save_article(a)
    monkeypatch.setattr(service, "handle_news", lambda *a, **k: (_ for _ in ()).throw(AssertionError("повторный разбор")))
    ex = _Exchange()
    asyncio.run(consumer._news(_Msg(_event(_news(id="n-dup"), "e-dup-2")), ex))
    assert ex.sent and ex.sent[0]["article"]["news_id"] == "n-dup"


def test_manual_news_is_checked_before_model():
    from fastapi.testclient import TestClient

    from alfa_ml.api import app
    c = TestClient(app)
    r = c.post("/v1/news", json={"title": "ЦБ", "content": ""})
    assert r.status_code == 422 and "нет текста" in r.json()["detail"]
    r = c.post("/v1/news", json={"title": "Банк России сохранил ставку", "content": "Текст новости о ставке.",
                                 "company_ids": [f"U_{i}" for i in range(11)]})
    assert r.status_code == 422
