"""Проверка входящих новостей (alfa_ml/intake.py) и её место в очереди и POST /v1/news. Офлайн, без LLM."""
import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

from pamqp.commands import Basic

from alfa_ml import config, consumer, intake, pipeline, service, store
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
        self.acked, self.requeued, self.ack_calls = False, False, 0

    @asynccontextmanager
    async def process(self, requeue=False, ignore_processed=False):
        yield
        if not (ignore_processed and self.requeued):
            self.acked = True

    async def nack(self, *, requeue):
        self.requeued = requeue

    async def ack(self):
        self.ack_calls += 1
        self.acked = True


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


def test_transient_processing_retries_after_five_failures_and_eventually_publishes(monkeypatch):
    """Больше пяти временных сбоев передаются в durable retry queue, затем BI получает результат."""
    calls = []
    retries = []

    async def skip_delay(*_):
        pass

    def flaky(news, event_id):
        calls.append(event_id)
        if len(calls) <= 5:
            raise RuntimeError("database is locked")
        store.save_article(pipeline.rules_article(news, reason="fixture"))
        return {"cards": ["card-after-retries"]}

    class RetryExchange:
        async def publish(self, message, routing_key, *, mandatory):
            retries.append((message, routing_key, mandatory))
            return Basic.Ack()

    monkeypatch.setattr(service, "handle_news", flaky)
    monkeypatch.setattr(consumer.asyncio, "sleep", skip_delay)
    raw, ex = _event(_news(id="n-flaky"), "e-flaky"), _Exchange()
    retry = RetryExchange()
    messages = [_Msg(raw) for _ in range(6)]

    async def process_retries():
        for message in messages:
            await consumer._news(message, ex, retry_exchange=retry)

    asyncio.run(process_retries())
    assert all(message.acked and not message.requeued for message in messages[:5])
    assert messages[-1].acked and not messages[-1].requeued
    assert len(retries) == 5
    assert all(key == config.RABBITMQ_RETRY_KEY and mandatory for _, key, mandatory in retries)
    assert all(message.delivery_mode == consumer.aio_pika.DeliveryMode.PERSISTENT for message, _, _ in retries)
    assert all(json.loads(message.body) == json.loads(raw) for message, _, _ in retries)
    assert len(calls) == 6 and len(ex.sent) == 1 and store.seen("e-flaky")
    assert ex.sent[0]["article"]["news_id"] == "n-flaky"
    assert ex.sent[0]["cards"] == ["card-after-retries"]


def test_same_event_retry_after_partial_save_reprocesses_and_keeps_cards(monkeypatch):
    from alfa_ml.contracts import Card

    news, event_id = _news(id="n-partial"), "e-partial"
    raw, ex = _event(news, event_id), _Exchange()
    card_id = "card-partial-co"
    card = Card(card_id=card_id, event_id=news.id, company_id="co-partial", status="high_risk", level="medium",
                score=0.7, what_happened=[], why_important=[], consequences=[], actions=[], bank_view=[],
                channels=[], factors=[], sources={}, disclaimer="", trace=[], created_at=NOW)
    calls = 0

    def fail_after_partial_work(incoming, received_event_id):
        nonlocal calls
        calls += 1
        if calls == 1:
            store.save_article(pipeline.rules_article(incoming, reason="fixture").model_copy(update={"parsed_by": "llm"}))
            store.save_card(card, NOW)
            raise RuntimeError("temporary failure after article and card writes")
        assert store.card(card_id) is not None
        return {"cards": [card_id]}

    async def skip_delay(*_):
        pass

    monkeypatch.setattr(service, "handle_news", fail_after_partial_work)
    monkeypatch.setattr(consumer.asyncio, "sleep", skip_delay)
    first, second = _Msg(raw), _Msg(raw)
    asyncio.run(consumer._news(first, ex))
    assert first.requeued and not first.acked and not ex.sent
    asyncio.run(consumer._news(second, ex))
    assert calls == 2 and second.acked and store.seen(event_id)
    assert ex.sent[0]["cards"] == [card_id]


def test_redelivery_after_crash_marker_reprocesses_same_event(monkeypatch):
    news, event_id = _news(id="n-crash"), "e-crash"
    raw, ex = _event(news, event_id), _Exchange()
    store.save_article(pipeline.rules_article(news, reason="saved before crash").model_copy(update={"parsed_by": "llm"}))
    store.mark(event_id, news.id, "processing")
    calls = []

    def resume(incoming, received_event_id):
        calls.append(received_event_id)
        return {"cards": ["card-resumed"]}

    monkeypatch.setattr(service, "handle_news", resume)
    message = _Msg(raw)
    asyncio.run(consumer._news(message, ex))
    assert calls == [event_id] and message.acked
    assert ex.sent[0]["cards"] == ["card-resumed"]


def test_processing_error_remains_requeueable_after_five_failures(monkeypatch):
    async def skip_delay(*_):
        pass

    monkeypatch.setattr(service, "handle_news", lambda *a, **k: (_ for _ in ()).throw(ValueError("неразобранная ошибка")))
    monkeypatch.setattr(consumer.asyncio, "sleep", skip_delay)
    event_id = "e-persistent"
    raw = _event(_news(id="n-persistent"), event_id)
    ex = _Exchange()
    msgs = [_Msg(raw) for _ in range(7)]
    for message in msgs:
        asyncio.run(consumer._news(message, ex))
    assert all(m.requeued and not m.acked for m in msgs)
    assert not ex.sent and not store.seen(event_id)


def test_retry_handoff_failure_nacks_original_without_ack(monkeypatch):
    async def skip_delay(*_):
        pass

    class BrokenExchange:
        async def publish(self, *args, **kwargs):
            raise ConnectionError("retry queue unavailable")

    monkeypatch.setattr(service, "handle_news", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("temporary")))
    monkeypatch.setattr(consumer.asyncio, "sleep", skip_delay)
    message = _Msg(_event(_news(id="n-handoff"), "e-handoff"))
    asyncio.run(consumer._news(message, _Exchange(), retry_exchange=BrokenExchange()))
    assert message.requeued and not message.acked
