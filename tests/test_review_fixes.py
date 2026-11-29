"""Дефекты из ревью 29.11: каждый тест воспроизводит сценарий, в котором дефект проявлялся."""
from datetime import datetime, timedelta, timezone

from alfa_ml import store


def test_older_account_event_does_not_overwrite_company_context():
    t = datetime(2026, 11, 29, 10, tzinfo=timezone.utc)
    assert store.save_company("co-order", "U_1", "v2", {"name": "новый"}, t)
    assert not store.save_company("co-order", "U_1", "v1", {"name": "старый"}, t - timedelta(minutes=5))
    raw = store.company_raw("co-order")
    assert raw["name"] == "новый" and raw["_context_version"] == "v2"
    assert store.save_company("co-order", "U_1", "v3", {"name": "свежий"}, t + timedelta(minutes=5))
    assert store.company_raw("co-order")["_context_version"] == "v3"


def _card(event, company, score=0.7, version=1, **kw):
    from alfa_ml.contracts import Card
    return Card(card_id=f"card_{event}_{company}", event_id=event, company_id=company, version=version,
                status="high_risk", level="medium", score=score, what_happened=[], why_important=[],
                consequences=[], actions=[], bank_view=[], channels=[], factors=[], sources={},
                disclaimer="", trace=[], created_at=datetime.now(timezone.utc), **kw)


def test_parallel_rebuilds_get_distinct_versions():
    now = datetime.now(timezone.utc)
    store.save_card(_card("ver", "co-ver"), now)
    first, second = _card("ver", "co-ver", score=0.5, version=2), _card("ver", "co-ver", score=0.9, version=2)
    store.save_card(first, now)
    store.save_card(second, now)                  # прочитала ту же v1, что и первая
    assert (first.version, second.version) == (2, 3)
    assert store.card("card_ver_co-ver").version == 3
    assert [c.version for c in store.card_history("card_ver_co-ver")][-2:] == [1, 2]
