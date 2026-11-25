"""Оценка карточки меняет вес её темы в профиле пользователя — ограниченно и без накопления (замечание жюри 1)."""
import uuid
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from alfa_ml import api, service, store
from alfa_ml.contracts import Card, Channel

COMPANY = "U_feedback"


@pytest.fixture(autouse=True)
def _own_votes_only():
    """Оценки этих тестов убираются: test_feedback_counts_in_quality_report считает все оценки в базе."""
    yield
    with store._lock:
        store._db.execute("delete from feedback where card_id like ?", (f"%_{COMPANY}",))
        store._db.commit()


def _card(template="key_rate"):
    c = Card(card_id=f"card_{uuid.uuid4().hex}_{COMPANY}", event_id=uuid.uuid4().hex, company_id=COMPANY,
             status="high_risk", level="medium", score=0.6, what_happened=[], why_important=[], consequences=[],
             actions=[], bank_view=[], factors=[], sources={}, company_features=[], disclaimer="", trace=[],
             channels=[Channel(template_id=template, channel="кредит", status="high_risk", level="medium", because="")],
             created_at=datetime.now(timezone.utc))
    store.save_card(c, c.created_at)
    return c


def _vote(card, user, useful, reason=None):
    r = TestClient(api.app).post("/v1/feedback", json={"cardId": card.card_id, "userId": user, "useful": useful,
                                                        "reason": reason})
    assert r.status_code == 200
    return r.json()["profile"]["feedbackWeights"]


def test_off_topic_lowers_weight_without_accumulating():
    user, c = f"u{uuid.uuid4().hex}", _card()
    assert _vote(c, user, False, service.OFF_TOPIC) == {"key_rate": 0.8}
    assert _vote(c, user, False, service.OFF_TOPIC) == {"key_rate": 0.8}     # та же карточка — та же оценка
    for _ in range(4):
        w = _vote(_card(), user, False, service.OFF_TOPIC)
    assert w == {"key_rate": service.FEEDBACK_MIN}                          # не ниже 0,5: тема не пропадает
    p = store.profile(f"{user}:{COMPANY}")
    assert service.view(c, p).rank < service.view(c, store.profile(f"other:{COMPANY}")).rank


def test_useful_raises_and_quality_reasons_do_not_touch_weights():
    user, c = f"u{uuid.uuid4().hex}", _card("fx_trade")
    assert _vote(c, user, False, "неточный вывод") == {}                    # о качестве карточки, не о теме
    assert _vote(c, user, True) == {"fx_trade": 1.1}                         # переоценка заменила прежнюю
    other = f"u{uuid.uuid4().hex}"
    assert _vote(_card("fx_trade"), other, False, service.OFF_TOPIC) == {"fx_trade": 0.8}
    assert store.profile(f"{user}:{COMPANY}").feedback_weights == {"fx_trade": 1.1}   # у каждого свой профиль


def test_first_finance_vote_uses_account_preset_for_both_company_keys():
    user = f"u{uuid.uuid4().hex}"
    canonical_company = str(uuid.uuid4())
    store.save_company(canonical_company, COMPANY, "test", {})
    card = _card()
    client = TestClient(api.app)
    vote = client.post("/v1/feedback", json={
        "cardId": card.card_id, "userId": user, "useful": True, "role": "финансовый директор",
    })
    assert vote.status_code == 200
    assert vote.json()["profile"]["feedbackWeights"] == {"key_rate": 1.1}
    for company in (COMPANY, canonical_company):
        profile = store.profile(f"{user}:{company}")
        assert profile.role == "CFO"
        assert profile.channel_weights["key_rate"] == 1.5
        assert profile.feedback_weights == {"key_rate": 1.1}


def test_existing_profile_repairs_role_and_preserves_preferences_and_votes():
    user, card = f"u{uuid.uuid4().hex}", _card()
    key = f"{user}:{COMPANY}"
    assert _vote(card, user, True) == {"key_rate": 1.1}
    wrong = store.profile(key)
    assert wrong.role == "CEO"
    edited, _ = service.apply_ops(wrong, [
        {"op": "weight", "template": "key_rate", "value": 2.25},
        {"op": "mute", "template": "regulation"},
        {"op": "focus", "topic": "казначейство"},
        {"op": "hide", "event_id": card.event_id},
        {"op": "min_level", "value": "high"},
        {"op": "block_order", "blocks": ["actions"]},
    ])
    repaired = store.account_profile(key, "CFO")
    assert repaired.role == "CFO" and repaired.version == edited.version + 1
    assert repaired.channel_weights == {"key_rate": 2.25, "fx_trade": 1.3, "regulation": 1.2}
    assert repaired.feedback_weights == {"key_rate": 1.1}
    assert repaired.muted_templates == ["regulation"] and repaired.focus_topics == ["казначейство"]
    assert repaired.hidden_events == [card.event_id] and repaired.min_level == "high"
    assert repaired.block_order == edited.block_order
    assert store.account_profile(key, "финансовый директор").version == repaired.version
    assert store.user_feedback(user) == [(card.card_id, True, None)]
