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
