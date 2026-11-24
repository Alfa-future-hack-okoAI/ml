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
