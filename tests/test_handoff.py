"""Передача результата дальше (замечание жюри 5): связи «утверждение → источник» и склейка пересказов одного
события сохраняются в ответах сводки и подготовки."""
import uuid
from datetime import datetime, timedelta, timezone

from alfa_ml import service, store
from alfa_ml.contracts import Card, Claim, ProcessedArticle, Sentence, TableValue, TemplateHit

T0 = datetime(2026, 10, 23, 10, tzinfo=timezone.utc)


def _card(event_id, **kw):
    base = dict(card_id=f"card_{event_id}_X", event_id=event_id, company_id="X", status="high_risk", level="medium",
                score=0.6, what_happened=[], why_important=[], consequences=[], actions=[], bank_view=[], channels=[],
                factors=[], sources={}, company_features=[], disclaimer="", trace=[], created_at=T0)
    return Card(**{**base, **kw})


def _art(nid, title, hours):
    rate = [TableValue(name=k, value=v) for k, v in {"rate_new": 14, "rate_change_pp": 0, "direction": "hold"}.items()]
    a = ProcessedArticle(news_id=nid, event_id=nid, title=title, url=None, published_at=T0 + timedelta(hours=hours),
                         source="interfax" if hours == 0 else "rbc", summary=title, importance=4, entities=["Банк России"],
                         templates=[TemplateHit(template_id="key_rate", template_version=1, confidence=0.9, table=rate)])
    store.save_article(a)
    return a


def test_claims_keep_their_sources():
    src = Sentence(id="news:n1:s1", kind="news", doc="ЦБ сохранил ставку", text="Банк России сохранил ставку 14%.")
    c = _card("n1", what_happened=[Claim(text="ЦБ сохранил ставку 14%", kind="fact", source_ids=[src.id],
                                         quote=src.text, verified=True, grounded=True)],
              sources={src.id: src})
    h = service.highlight(service.ProfileView(profile_id="p", profile_version=1, rank=1, card=c, blocks=[]))
    claim = h["details"]["claims"]["what_happened"][0]
    assert claim["sourceIds"] == [src.id] and claim["quote"] == src.text and claim["kind"] == "fact"
    assert {x["id"] for x in h["details"]["citations"]} == {src.id}          # те же id, что у утверждения
    assert set(h["details"]["claims"]) == set(service.CLAIM_BLOCKS) and h["sameEvent"] == []


def test_summary_keeps_retellings_of_the_same_event():
    """Сводка показывает одну карточку на событие; пересказ другого СМИ — в sameEvent оставленной карточки."""
    a = _art(f"a{uuid.uuid4().hex}", "Банк России сохранил ключевую ставку на уровне 14%", 0)
    b = _art(f"b{uuid.uuid4().hex}", "ЦБ сохранил ставку 14%", 2)
    p = store.profile(f"handoff-{uuid.uuid4().hex}")
    views = [service.view(_card(a.event_id, score=0.9), p), service.view(_card(b.event_id, score=0.5), p)]
    kept, same = service._one_per_story(views)
    assert [v.card.event_id for v in kept] == [a.event_id]
    dup = same[a.event_id][0]
    assert dup["id"] == b.event_id and dup["cardId"] == f"card_{b.event_id}_X" and dup["source"] == "rbc"


def test_result_attaches_skipped_retelling_to_its_card():
    a = _art(f"a{uuid.uuid4().hex}", "Банк России сохранил ключевую ставку на уровне 14%", 0)
    b = _art(f"b{uuid.uuid4().hex}", "ЦБ сохранил ставку 14%", 2)
    c = _card(a.event_id)
    store.save_card(c, a.published_at)
    res = {"result_id": "r", "company_id": "X", "role": "CEO", "context_version": None, "news_revision": "n",
           "pipeline_version": "v", "generated_at": T0.isoformat(), "reason": None, "selection": {},
           "card_ids": [c.card_id], "card_versions": {c.card_id: 1},
           "skipped": [{"event_id": b.event_id, "score": 0.5, "same_as": a.event_id, "reason": "то же событие"}]}
    h = service.render_result(res)["highlights"][0]
    assert [d["id"] for d in h["sameEvent"]] == [b.event_id] and h["sameEvent"][0]["cardId"] is None


def test_summary_is_pinned_by_id(monkeypatch):
    """Сводку можно получить повторно ровно такой, какой её показали; изменилась карточка — новый summaryId."""
    from fastapi.testclient import TestClient

    from alfa_ml import api, data

    timestamps = iter((T0, T0 + timedelta(days=1), T0 + timedelta(days=2)))

    class SummaryDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            current = next(timestamps, None)
            if current is None:
                return datetime.now(tz)
            return current.astimezone(tz) if tz else current.replace(tzinfo=None)

    monkeypatch.setattr(service, "datetime", SummaryDateTime)
    monkeypatch.setattr(store, "clock", lambda: T0)

    uid, p = data.demo_companies()[0], store.profile(f"pin-{uuid.uuid4().hex}")
    a = _art(f"a{uuid.uuid4().hex}", "Банк России сохранил ключевую ставку на уровне 14%", 0)
    card = _card(a.event_id)
    monkeypatch.setattr(service, "feed_views", lambda *k: [service.view(card, p)])
    first, again = service.summary(uid, p, prepare_role_views=False), service.summary(uid, p, prepare_role_views=False)
    assert first["summaryId"] == again["summaryId"] and first["cardVersions"] == {card.card_id: 1}
    assert first["calculatedAt"] == again["calculatedAt"] == T0.isoformat()
    assert store.summary(first["summaryId"]) == first == store.summary(again["summaryId"])
    card = card.model_copy(update={"version": 2})
    changed = service.summary(uid, p, prepare_role_views=False)
    assert changed["summaryId"] != first["summaryId"]
    assert changed["calculatedAt"] == (T0 + timedelta(days=2)).isoformat()
    assert store.summary(changed["summaryId"]) == changed
    c = TestClient(api.app)
    assert c.get(f"/api/news/summary/{first['summaryId']}").json() == first
    assert c.get("/api/news/summary/нет-такой").status_code == 404


def test_processed_event_carries_story(monkeypatch):
    """Исходящее news.article.processed: пересказ ссылается на первую новость события, одиночная новость — story = None."""
    a = _art(f"a{uuid.uuid4().hex}", "Банк России сохранил ключевую ставку на уровне 14%", 0)
    b = _art(f"b{uuid.uuid4().hex}", "ЦБ сохранил ставку 14%", 2)
    far = _art(f"c{uuid.uuid4().hex}", "ЦБ сохранил ставку 14%: итоги месяца", 30)     # другой день — другое событие
    monkeypatch.setattr(store, "articles", lambda *k, **kw: [a, b, far])
    s = service.story_of(b)
    assert s["story_id"] == a.news_id and s["same_event"] == [a.event_id] and s["why"]
    assert service.story_of(a)["same_event"] == [b.event_id]
    assert service.story_of(far) is None


def test_prepared_result_freezes_profile_order_cards_and_summary():
    from fastapi.testclient import TestClient

    from alfa_ml import api, data
    from alfa_ml.contracts import AiPreparationRequested

    company_id = data.demo_companies()[0]
    user_id = str(uuid.uuid4())
    preparation = AiPreparationRequested(event_id=str(uuid.uuid4()), request_id=str(uuid.uuid4()),
                                         company_id=company_id, requested_by=user_id, role="CFO", context={})
    first = _art(f"a{uuid.uuid4().hex}", "Первая новость", 0)
    second = _art(f"b{uuid.uuid4().hex}", "Вторая новость", 2)
    a, b = _card(first.event_id, score=0.9), _card(second.event_id, score=0.5)
    for card in (a, b):
        store.save_card(card, T0)
    profile = store.account_profile(f"{user_id}:{company_id}", "CFO")
    event, _ = service._save_preparation_result(
        preparation, str(uuid.uuid4()), None, "test", "version", [b, a], [], None, profile=profile)
    result_id = event["result"]["result_id"]
    client = TestClient(api.app)
    uri = f"/v1/results/{result_id}"
    before = client.get(uri, params={"userId": user_id}).json()
    assert [item["id"] for item in before["highlights"]] == [a.card_id, b.card_id]
    assert before["profile"] == {"id": profile.profile_id, "preset": "CFO", "version": 1}
    assert before["cardVersions"] == {a.card_id: 1, b.card_id: 1}
    summary_uri = "/v1/summary/" + before["summaryId"]
    saved_summary = client.get(summary_uri).json()
    assert saved_summary["highlights"] == before["highlights"]
    assert saved_summary["resultId"] == result_id

    service.apply_ops(profile, [{"op": "hide", "event_id": first.event_id}])
    store.save_card(b.model_copy(update={"version": 2, "score": 1}), T0)
    assert service.view(a, store.profile(profile.profile_id)) is None
    assert client.get(uri, params={"userId": user_id}).json() == before
    assert client.get(uri).json() == before
    assert client.get(summary_uri).json() == saved_summary


def test_legacy_result_uses_historical_profile_and_keeps_first_reconstruction(monkeypatch):
    import json

    from alfa_ml import data

    company = data.demo_companies()[0]
    user = str(uuid.uuid4())
    profile = store.profile(f"{user}:{company}", "CEO")
    article = _art(f"x{uuid.uuid4().hex}", "Новость из сохранённого отчёта", 0)
    card = _card(article.event_id)
    store.save_card(card, T0)
    with monkeypatch.context() as patch:
        patch.setattr(store, "_now", lambda: T0.isoformat())
        store.save_profile(profile)
    old = {"result_id": str(uuid.uuid4()), "company_id": company, "role": "CFO",
           "context_version": None, "news_revision": "old", "pipeline_version": "old",
           "generated_at": (T0 + timedelta(minutes=1)).isoformat(), "reason": None,
           "selection": {}, "card_ids": [card.card_id], "card_versions": {card.card_id: 1}}
    with store._lock, store._db:
        store._db.execute("insert into results values (?,?,?,?)",
                          (old["result_id"], "legacy", json.dumps(old), T0.isoformat()))
    repaired = store.account_profile(profile.profile_id, "CFO")
    service.apply_ops(repaired, [{"op": "hide", "event_id": article.event_id}])
    first_read = service.render_result(old, user)
    assert [item["id"] for item in first_read["highlights"]] == [card.card_id]
    assert first_read["profile"] == {"id": profile.profile_id, "version": 1, "preset": "CEO"}
    store.save_card(card.model_copy(update={"version": 2}), T0)
    assert service.render_result(old, user) == first_read
    assert store.summary(first_read["summaryId"])["cardVersions"] == {card.card_id: 1}
