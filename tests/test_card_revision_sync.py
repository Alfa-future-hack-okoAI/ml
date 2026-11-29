"""Card revision refresh, ranking cutoff, and transactional BI publication outbox."""
import asyncio
import json
import uuid
from datetime import datetime, timezone

import pytest
from pamqp.commands import Basic

from alfa_ml import config, consumer, digest, service, store
from alfa_ml.contracts import Card, Claim, EventValue, Factor, Match, ProcessedArticle, Profile, TemplateHit

NOW = datetime(2026, 11, 29, 12, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def fresh_card_outbox():
    with store._lock, store._db:
        store._db.execute("delete from card_update_outbox")
        store._db.execute("delete from store_markers where key='card_update_outbox_seeded_v1'")


def _card(card_id: str, *, version: int = 1, score: float = 0.8, company_id: str = "co-sync",
          event_id: str | None = None, context_version: str | None = "ctx", channels=None, factors=None,
          event_table=None):
    event_id = event_id or f"event-{card_id}"
    return Card(card_id=card_id, version=version, event_id=event_id, company_id=company_id,
                context_version=context_version, status="high_risk", level="medium", score=score,
                what_happened=[Claim(text="Новость", kind="fact", source_ids=[])], why_important=[],
                consequences=[], actions=[], bank_view=[], channels=channels or [], factors=factors or [],
                sources={}, event_table=event_table or [], disclaimer="", trace=[], created_at=NOW)


def test_card_outbox_coalesces_same_version_and_bootstraps_current_v2_once(monkeypatch):
    card = _card("outbox-seed", version=2)
    store.save_card(card, NOW)
    with store._lock, store._db:
        store._db.execute("delete from card_update_outbox where card_id=?", (card.card_id,))
        store._enqueue_card_update(card)
        store._enqueue_card_update(card)
    pending = [row for row in store.pending_card_updates() if row[0] == card.card_id]
    assert len(pending) == 1
    body = json.loads(pending[0][2])
    assert body["event_type"] == "ml.card.updated" and body["version"] == 1 and body["card"] == card.model_dump(mode="json")
    assert body["event_id"] == str(uuid.uuid5(uuid.NAMESPACE_URL, f"ml.card.updated.v1:{card.card_id}:2"))

    store.ack_card_update(card.card_id, card.version)
    # Simulate a pre-outbox DB: on startup, current v2+ card state is replayed even with no rule changes.
    with store._lock, store._db:
        store._db.execute("delete from store_markers where key='card_update_outbox_seeded_v1'")
    monkeypatch.setattr(store, "all_cards", lambda: [])
    assert service.refresh_rule_status() == 0
    seeded = [row for row in store.pending_card_updates() if row[0] == card.card_id]
    assert len(seeded) == 1 and seeded[0][1] == 2
    store.ack_card_update(card.card_id, 2)
    assert store.seed_card_update_outbox() == 0
    assert not [row for row in store.pending_card_updates() if row[0] == card.card_id]


def test_failed_card_publish_keeps_outbox_row():
    card = _card("outbox-failed", version=2)
    store.save_card(card, NOW)
    before = [row for row in store.pending_card_updates() if row[0] == card.card_id]

    class BrokenExchange:
        async def publish(self, *args, **kwargs):
            raise ConnectionError("publisher unavailable")

    sent, failed = asyncio.run(consumer._publish_card_update_batch(BrokenExchange()))
    after = [row for row in store.pending_card_updates() if row[0] == card.card_id]
    assert (sent, failed) == (0, True) and after == before


def test_ack_of_old_card_version_does_not_delete_concurrent_new_version():
    card = _card("outbox-race", version=1)
    store.save_card(card, NOW)
    published = []

    class UpdatingExchange:
        async def publish(self, message, routing_key, *, mandatory):
            published.append((json.loads(message.body), routing_key, mandatory))
            newer = card.model_copy(update={"version": 2, "score": 0.9})
            store.save_card(newer, NOW)
            return Basic.Ack()

    sent, failed = asyncio.run(consumer._publish_card_update_batch(UpdatingExchange()))
    pending = [row for row in store.pending_card_updates() if row[0] == card.card_id]
    assert (sent, failed) == (1, False)
    assert published[0][1:] == (config.RABBITMQ_CARD_UPDATE_KEY, True)
    assert pending and pending[0][1] == 2


def test_refresh_recomputes_unmarked_active_card_score_and_rank_cutoff(monkeypatch):
    event_id, company_id = "event-unmarked-low", "co-unmarked-low"
    article = ProcessedArticle(news_id=event_id, event_id=event_id, title="Событие", url=None, source="test",
                               summary="Событие", importance=3, published_at=NOW,
                               templates=[TemplateHit(template_id="key_rate", template_version=1, confidence=1.0)])
    card = _card("card-unmarked-low", version=1, score=0.95, company_id=company_id,
                 event_id=event_id, channels=[], factors=[Factor(name="stale", weight=0.95, why="old")])
    store.save_article(article)
    store.save_card(card, NOW)
    company = {"company_id": company_id, "okved_section": "G", "_src": {}}
    monkeypatch.setattr(service.data, "context", lambda _: (company, {}, []))
    monkeypatch.setattr(service.data, "context_version", lambda _: "ctx")
    monkeypatch.setattr(service.pl, "channels", lambda *args: [])
    monkeypatch.setattr(service.pl, "match", lambda a, uid, c: Match(event_id=a.event_id, company_id=uid,
                                                                       score=0.9, factors=[]))
    monkeypatch.setattr(service.pl.reliability, "tier", lambda *args: {"title": "test", "weight": 1.0})

    assert service.refresh_rule_status() == 1
    revised = store.card(card.card_id)
    assert revised.version == 2 and revised.score == 0 and revised.factors == []
    assert revised.status == "high_risk"  # no stale channel marker means the current rule status is preserved
    assert store.card_history(card.card_id) == [card]
    assert store.card(card.card_id) is not None  # direct card access and historical version remain available

    p = Profile(profile_id="u:low", role="CEO", title="Руководитель", pinned_events=[event_id])
    assert service.feed_views(company_id, p, 24) == []
    summary = service.summary(company_id, p, "24h", prepare_role_views=False)
    assert summary["counters"]["highRisks"] == 0 and summary["highlights"] == []

    company_feed = service.feed(company_id, p, "24h", scope="company", collapse=False)
    all_feed = service.feed(company_id, p, "24h", scope="all", collapse=False)
    assert company_feed == []
    assert len(all_feed) == 1 and all_feed[0]["cardId"] is None and all_feed[0]["rank"] is None
    assert all_feed[0]["pinned"] is True  # pins may order, but cannot make the card rankable

    monkeypatch.setattr(digest.pl, "ask", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no model calls")))
    digest_result = digest.build(company_id, p)
    assert digest_result["risks"]["cards"] == [] and digest_result["opportunities"]["cards"] == []


def test_refresh_recomputes_team_score_and_preserves_applicable_custom_weight(monkeypatch):
    from alfa_ml.templates import Boost, Template

    custom = Template(id="u_custom", title="User", description="User test", author="user", scope=["co-custom"],
                      relevance=[Boost(when="c.has_credit", weight=0.5, why="есть кредит", uses=["has_credit"])])
    monkeypatch.setattr(service.tpl, "load_all", lambda: {"u_custom": custom})
    company = {"company_id": "co-custom", "has_credit": True, "okved_section": "G", "buyers": {}, "suppliers": {},
               "_src": {"has_credit": "company:co-custom:has_credit"}}
    card = _card("card-custom-weight", company_id="co-custom", factors=[
        Factor(name="u_custom: есть кредит", weight=0.2, source_ids=["company:co-custom:has_credit"], why="есть кредит")
    ], event_table=[EventValue(template_id="u_custom", name="unused", value="saved")])
    article = ProcessedArticle(news_id=card.event_id, event_id=card.event_id, title="test", url=None, source="test",
                               summary="test", importance=5, published_at=NOW)
    team = Factor(name="team factor", weight=0.1, why="team")
    monkeypatch.setattr(service.pl, "match", lambda *args: Match(
        event_id=card.event_id, company_id=card.company_id, score=0.1, factors=[team]))
    monkeypatch.setattr(service.pl.reliability, "tier", lambda *args: {"title": "test", "weight": 1.0})

    matched = service._refresh_match(card, article, company)
    assert [(f.name, f.weight) for f in matched.factors] == [("team factor", 0.1), ("u_custom: есть кредит", 0.2)]
    assert matched.score == 0.345  # (0.1 team + stored 0.2 user) × (0.4 + 0.15 × importance 5)
