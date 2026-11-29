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


def test_window_boundary_respects_timezone_of_direct_upload():
    """00:00+03:00 — это 21:00 UTC: в окно, начавшееся в 22:00 UTC, новость не входит."""
    from alfa_ml import pipeline
    from alfa_ml.contracts import CollectedNews
    news = CollectedNews(id="n-tz", source="test", external_id="n-tz", title="Новость", content="Текст новости.",
                         published_at=datetime(2026, 11, 29, 0, tzinfo=timezone(timedelta(hours=3))))
    store.save_article(pipeline.rules_article(news, reason="fixture").model_copy(update={"importance": 5}))
    as_of = datetime(2026, 11, 29, 22, tzinfo=timezone.utc)
    ids = {a.news_id for a in store.articles(24, 1, as_of=as_of)}
    assert "n-tz" not in ids
    assert "n-tz" in {a.news_id for a in store.articles(25, 1, as_of=as_of)}
    assert store.article_counts({"day": 24}, as_of, historical=True)["day"] == len(ids)


def _rate_article(nid, table):
    from alfa_ml.contracts import ProcessedArticle, TableValue, TemplateHit
    return ProcessedArticle(news_id=nid, event_id=nid, title="Ставка 16,5%", url=None, source="interfax.ru",
                            summary="Ставка", importance=4, published_at=datetime(2026, 10, 23, tzinfo=timezone.utc),
                            templates=[TemplateHit(template_id="key_rate", template_version=4, confidence=1.0,
                                                   table=[TableValue(name=k, value=v) for k, v in table.items()])])


def test_unknown_rate_direction_is_not_hold():
    from alfa_ml import pipeline
    hold = "key_rate: Ставка не меняется"
    names = lambda t: {f.name for f in pipeline.match(_rate_article("r", t), "x", {"name": "x", "has_credit": True, "has_leasing": False, "has_deposit": False, "okved_section": "G", "okved_name": "Торговля"}).factors}
    assert hold not in names({"rate_new": 16.5, "direction": "unknown", "signal": "unknown"})
    assert hold in names({"rate_new": 16.5, "direction": "hold", "signal": "neutral"})
    assert hold in names({"rate_new": 16.5, "rate_change_pp": 0, "direction": "unknown"})
