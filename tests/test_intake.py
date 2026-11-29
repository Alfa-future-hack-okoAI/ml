"""Проверка входящих новостей (alfa_ml/intake.py) и её место в очереди и POST /v1/news. Офлайн, без LLM."""
import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

from pamqp.commands import Basic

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
        self.acked, self.requeued = False, False

    @asynccontextmanager
    async def process(self, requeue=False, ignore_processed=False):
        yield
        if not (ignore_processed and self.requeued):
            self.acked = True

    async def nack(self, *, requeue):
        self.requeued = requeue


class _Exchange:
    def __init__(self):
        self.sent = []

    async def publish(self, message, routing_key, *, mandatory):
        assert mandatory
        self.sent.append(json.loads(message.body))
        return Basic.Ack()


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
    event_id = "e-dup-2"
    store.mark(event_id, "n-dup", "duplicate", "новость уже разобрана")
    ex = _Exchange()
    asyncio.run(consumer._news(_Msg(_event(_news(id="n-dup"), event_id)), ex))
    assert ex.sent and ex.sent[0]["article"]["news_id"] == "n-dup"
    assert store.seen(event_id)


def test_processed_news_is_requeued_until_confirmed_without_rebuilding(monkeypatch):
    news = _news(id="n-publish")
    event_id = "e-publish"
    raw = _event(news, event_id)
    builds, publications = [], []

    def handle(news, event_id):
        builds.append(event_id)
        store.save_article(pipeline.rules_article(news, reason="fixture"))
        return {"cards": ["card-built-once"]}

    async def skip_delay(*_):
        pass

    class Exchange:
        async def publish(self, message, routing_key, *, mandatory):
            assert mandatory
            publications.append(message.body)
            confirmations = [ConnectionError("publisher unavailable"), None, Basic.Ack()]
            result = confirmations[len(publications) - 1]
            if isinstance(result, Exception):
                raise result
            return result

    monkeypatch.setattr(service, "handle_news", handle)
    monkeypatch.setattr(consumer.asyncio, "sleep", skip_delay)
    exchange = Exchange()

    for _ in range(2):
        message = _Msg(raw)
        asyncio.run(consumer._news(message, exchange))
        assert message.requeued and not message.acked
        assert store.pending_news_publication(event_id) is not None
        assert not store.seen(event_id)

    message = _Msg(raw)
    asyncio.run(consumer._news(message, exchange))
    assert message.acked and not message.requeued and store.seen(event_id)
    assert store.pending_news_publication(event_id) is None
    assert builds == [event_id]
    assert publications == [publications[0]] * 3
    assert json.loads(publications[0])["cards"] == ["card-built-once"]

    redelivery = _Msg(raw)
    asyncio.run(consumer._news(redelivery, exchange))
    assert redelivery.acked and len(publications) == 3


def test_manual_news_is_checked_before_model():
    from fastapi.testclient import TestClient

    from alfa_ml.api import app
    c = TestClient(app)
    r = c.post("/v1/news", json={"title": "ЦБ", "content": ""})
    assert r.status_code == 422 and "нет текста" in r.json()["detail"]
    r = c.post("/v1/news", json={"title": "Банк России сохранил ставку", "content": "Текст новости о ставке.",
                                 "company_ids": [f"U_{i}" for i in range(11)]})
    assert r.status_code == 422


def test_transient_processing_error_requeues_news(monkeypatch):
    """Временный сбой обработки: сообщение возвращается в очередь, а не подтверждается без результата."""
    calls = []

    def flaky(news, event_id):
        calls.append(event_id)
        if len(calls) == 1:
            raise RuntimeError("database is locked")
        store.save_article(pipeline.rules_article(news, reason="fixture"))
        return {"cards": []}

    async def skip_delay(*_):
        pass

    monkeypatch.setattr(service, "handle_news", flaky)
    monkeypatch.setattr(consumer.asyncio, "sleep", skip_delay)
    raw, ex = _event(_news(id="n-flaky"), "e-flaky"), _Exchange()
    first = _Msg(raw)
    asyncio.run(consumer._news(first, ex))
    assert first.requeued and not first.acked and not ex.sent and not store.seen("e-flaky")
    second = _Msg(raw)
    asyncio.run(consumer._news(second, ex))
    assert second.acked and ex.sent[0]["article"]["news_id"] == "n-flaky" and store.seen("e-flaky")


def test_persistent_processing_error_stops_after_limit(monkeypatch):
    async def skip_delay(*_):
        pass

    monkeypatch.setattr(service, "handle_news", lambda *a, **k: (_ for _ in ()).throw(ValueError("битые данные")))
    monkeypatch.setattr(consumer.asyncio, "sleep", skip_delay)
    raw = _event(_news(id="n-poison"), "e-poison")
    msgs = [_Msg(raw) for _ in range(consumer.NEWS_MAX_ATTEMPTS)]
    for m in msgs:
        asyncio.run(consumer._news(m, _Exchange()))
    assert all(m.requeued for m in msgs[:-1]) and msgs[-1].acked and not msgs[-1].requeued
