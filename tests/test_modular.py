"""Модульность и прозрачность: реестр признаков, контекст из Account-Service, правки пользователя,
проверка шаблонов и признаков, карточки по запросу (без LLM и RabbitMQ)."""
import asyncio
import json
import uuid
from datetime import datetime, timezone

import pytest

from alfa_ml import config, consumer, data, features, pipeline, service, store
from alfa_ml import templates as tpl
from alfa_ml.contracts import AiPreparationRequested, ProcessedArticle, TableValue, TemplateHit

EVENT = json.loads((config.ROOT / "examples" / "10_ai_preparation_requested.json").read_text(encoding="utf-8"))
UID = EVENT["company_id"]
EXT = EVENT["context"]["company"]["external_id"]   # U_*: под ним лежит снимок карточек и спрашивает сборка product


def test_zero_budget_disables_local_spending_check(monkeypatch):
    monkeypatch.setattr(service.llm, "spent_today", lambda: 301)
    monkeypatch.setattr(service, "BUDGET_RUB", 300)
    assert not service._budget_left()
    monkeypatch.setattr(service, "BUDGET_RUB", 0)
    assert service._budget_left()


def test_daily_consumer_uses_a_separate_parallel_pool(monkeypatch):
    calls = {}

    async def capture(name, setup, *, prefetch_count=1):
        calls[name] = prefetch_count
        if name == "account-daily":
            assert setup.keywords["executor"]._max_workers == 8

    monkeypatch.setattr(config, "ACCOUNT_RABBITMQ_ENABLED", True)
    monkeypatch.setattr(config, "ACCOUNT_DAILY_CONCURRENCY", 8)
    monkeypatch.setattr(consumer, "_loop", capture)
    asyncio.run(consumer.run())
    assert calls == {"news": 1, "account": 1, "account-daily": 8}


def test_daily_story_grouping_reuses_unchanged_news_window(monkeypatch):
    calls = []
    monkeypatch.setattr(store, "articles", lambda *args, **kwargs: [])
    monkeypatch.setattr(service.stories, "group", lambda articles: calls.append(articles) or {})
    slot = datetime(2031, 1, 1, tzinfo=timezone.utc)
    first = service._daily_corpus(168, slot, 10, ())
    assert service._daily_corpus(168, slot, 10, ()) is first
    assert len(calls) == 1
    assert service._daily_corpus(168, slot, 11, ()) is not first
    assert len(calls) == 2


def test_csv_features_have_formula_and_source():
    uid = data.demo_companies()[0]
    f, src, rows = data.context(uid)
    row = next(r for r in rows if r.name == "has_leasing")
    assert row.formula == "bool(r.cl_product_lea_mark)" and row.origin == "data"
    assert f["has_leasing"] == (row.value is True)
    assert f"company:{uid}:okved_code" in src and f["okved_section"] == "G"


def test_event_context_becomes_same_features():
    raw = data.raw_from_event(EVENT["context"])
    f, src, rows = features.compute(raw, UID)
    assert f["okved_section"] == "G" and f["region"] == "Калининградская область"
    assert f["revenue"] == pytest.approx(7013488.0) and f["company_name"].startswith("СтройСнаб")
    assert f["suppliers"]["total_rub"] == pytest.approx(45006000.0) and f["supplier_concentration"] is True
    assert f["buyers"]["count"] == 0 and all(r.origin == "account" for r in rows)


def test_user_override_is_a_layer_with_its_own_source_and_revert():
    store.save_company(UID, "U_218989", "v1", data.raw_from_event(EVENT["context"]))
    done = service.apply_company_ops(UID, [{"op": "set_company_field", "field": "tax_regime", "value": "УСН"},
                                           {"op": "set_company_field", "field": "buyers", "value": {}},   # не редактируется
                                           {"op": "add_company_note", "text": "Основной покупатель — федеральные сети"}], by="test")
    assert len(done) == 2
    f, src, rows = data.context(UID)
    assert f["tax_regime"] == "УСН" and f"user:{UID}:tax_regime" in src
    assert "федеральные сети" in src[f"user:{UID}:user_notes"].text
    assert next(r for r in rows if r.name == "tax_regime").origin == "user"
    v = next(o for o in store.override_history(UID) if o["name"] == "tax_regime")["version"]
    service.apply_company_ops(UID, [{"op": "revert", "version": v}], by="test")
    assert data.context(UID)[0]["tax_regime"] is None


def test_template_with_unknown_feature_rejected():
    bad = ("id: t1\ntitle: x\ndescription: x\ntable: [{name: price, type: number, description: x}]\n"
           "rules:\n  - {when: 'c.has_kredit and t.price > 1', status: high_risk, level: low, channel: x, because: x}\n")
    with pytest.raises(ValueError, match="has_kredit"):
        tpl.validate(bad)
    with pytest.raises(ValueError, match="t.cost"):
        tpl.validate(bad.replace("c.has_kredit and t.price", "c.has_credit and t.cost"))


def test_feature_validation_and_user_scope():
    with pytest.raises(ValueError, match="r.revenu"):
        features.validate("name: big\ntitle: x\nexpr: r.revenu > 1\n", data.RAW_FIELDS)
    ft = features.validate("name: big_supplier_flow\ntitle: Платежи поставщикам > 10 млн\ntype: bool\n"
                           "expr: num(f.suppliers.total_rub) > 1e7\nfrom: [payments]\n", data.RAW_FIELDS)
    features.save(ft.model_copy(update={"author": "user:test", "scope": [UID]}))
    assert config.USER_FEATURES_FILE.exists()
    assert data.context(UID)[0]["big_supplier_flow"] is True
    assert "big_supplier_flow" not in data.context(data.demo_companies()[0])[0]     # чужой компании не касается
    with pytest.raises(ValueError):
        features.save(features.Feature(name="has_credit", title="x", expr="True", author="user:test"))   # командный


def test_clean_text_removes_internal_aliases():
    assert pipeline.clean_text("может поддержать выручку (N11), но [B2, C3] осторожно") == "может поддержать выручку, но осторожно"
    assert pipeline.clean_text("B2B-продажи растут") == "B2B-продажи растут"


def test_role_alias_maps_to_preset():
    assert store.preset_for("финансовый директор").role == "CFO"
    assert store.preset_for("другие руководители").role == "TOP_MANAGER"
    assert store.preset_for("непонятно кто").role == "CEO"


FINISHED_SCHEMA = json.loads((config.ROOT / "tests" / "contracts" / "company.ai-preparation.finished.v1.schema.json").read_text(encoding="utf-8"))
REQ_ML = json.loads((config.ROOT / "tests" / "contracts" / "company.ai-preparation.requested.with-ml-context.v1.json").read_text(encoding="utf-8"))


def test_prepare_answers_by_account_contract(monkeypatch):
    """Ответ — строго по JSON-схеме Account-Service; повтор запроса — тот же ответ; кэш по смысловому ключу."""
    from copy import deepcopy
    import jsonschema
    request = deepcopy(EVENT)
    uid = str(uuid.uuid4())
    external_id = f"U_{uuid.uuid4().int % 1_000_000}"
    request.update(company_id=uid, event_id=str(uuid.uuid4()), request_id=str(uuid.uuid4()),
                   occurred_at=datetime.now(timezone.utc).isoformat())
    request["context"]["company"]["external_id"] = external_id
    a = ProcessedArticle(news_id="n-prep", event_id="n-prep", title="Налог для оптовой торговли", url=None,
                         published_at=datetime.now(timezone.utc), source="test", summary="s", importance=4,
                         okved_sections=["G"],
                         templates=[TemplateHit(template_id="regulation", template_version=1, confidence=1.0,
                                                table=[TableValue(name="burden", value="more", source_ids=["news:n-prep:s1"]),
                                                       TableValue(name="sectors", value="все отрасли", source_ids=["news:n-prep:s1"])])])
    store.save_article(a)
    built = []

    def fake_build(art, uid, instruction=None, prev=None):
        c = pipeline.Card(card_id=f"card_{art.event_id}_{uid}", event_id=art.event_id, company_id=uid, status="high_risk",
                          level="medium", score=0.6, what_happened=[], why_important=[], consequences=[], actions=[],
                          bank_view=[], channels=pipeline.channels(art, uid, data.context(uid)[0]), factors=[], sources={},
                          company_features=data.context(uid)[2], disclaimer="", trace=[], created_at=datetime.now(timezone.utc),
                          context_version=data.context_version(uid), version=prev.version + 1 if prev else 1)
        built.append(c.card_id)
        return c
    monkeypatch.setattr(pipeline, "build_card", fake_build)
    body, res = service.prepare(AiPreparationRequested(**request))
    jsonschema.validate(body, FINISHED_SCHEMA)
    assert body["event_type"] == "company.ai-preparation.completed" and body["request_id"] == request["request_id"]
    assert body["company_id"] == uid                                 # Account получает свой UUID
    assert res["card_ids"] == [f"card_n-prep_{uid}"] and res["company_id"] == uid   # BI сверяет company_id с UUID
    shown = service.render_result(res, request["requested_by"])
    assert shown["profile"]["preset"] == "CFO" and 1 <= shown["highlights"][0]["rank"] <= 10
    used = shown["highlights"][0]["dataUsed"]
    assert any(r["name"] == "okved_section" and r["value"] == "G" for r in used["companyFeatures"]) and used["rules"][0]["when"]
    again, _ = service.prepare(AiPreparationRequested(**request))         # повторная доставка того же запроса
    assert again == body and len(built) == 1
    ev2 = {**request, "event_id": str(uuid.uuid4()), "request_id": str(uuid.uuid4())}
    body2, _ = service.prepare(AiPreparationRequested(**ev2))          # новый запрос, тот же смысл — тот же result_id
    assert body2["result"]["result_id"] == body["result"]["result_id"] and body2["event_id"] != body["event_id"]
    service.apply_company_ops(uid, [{"op": "set_company_field", "field": "seasonality", "value": "Summer/Spring_Peak"}], by="test")
    ev3 = {**request, "event_id": str(uuid.uuid4()), "request_id": str(uuid.uuid4())}
    body3, _ = service.prepare(AiPreparationRequested(**ev3))          # пользователь уточнил данные — новый результат
    assert body3["result"]["result_id"] != body["result"]["result_id"] and len(built) == 2
    assert service.render_result(res, request["requested_by"])["highlights"][0]["version"] == 1
    assert "пик весной и летом" in data.context(uid)[1][f"user:{uid}:seasonality"].text   # код → подпись
    # BI: по UUID — только карточки UUID; product: по U_* — и карточка подготовки этого UUID
    assert {c.company_id for c in store.cards(uid, 24 * 30)} == {uid}
    assert f"card_n-prep_{uid}" in {c.card_id for c in store.cards(external_id, 24 * 30)}


def test_ml_context_and_excluded_company():
    import jsonschema
    raw = data.raw_from_event(REQ_ML["context"])
    f = features.compute(raw, REQ_ML["company_id"])[0]
    # is_large — по собственной выручке (> 15 млрд ₽), не по группе: у этой компании 1,6 млн ₽ при группе 36,9 млрд
    assert f["is_large"] is False and f["revenue"] == pytest.approx(1580841.0) and f["group_revenue"] == pytest.approx(36887964257.0)
    assert f["buyers"]["total_rub"] == pytest.approx(3985000.0) and f["buyer_concentration"] is True
    ex = json.loads(json.dumps(REQ_ML))
    ex["context"]["ml_context"]["excluded_from_ml"] = True
    ex["request_id"] = ex["event_id"] = str(uuid.uuid4())
    body, res = service.prepare(AiPreparationRequested(**ex))
    jsonschema.validate(body, FINISHED_SCHEMA)
    assert res is None and body["error"]["code"] == "EXCLUDED_COMPANY"


def test_scheduled_preparation_drains_more_than_five_and_keeps_existing_cards(monkeypatch, request):
    import jsonschema
    import sqlite3
    from copy import deepcopy
    from types import SimpleNamespace

    db = sqlite3.connect(":memory:")
    store._db.backup(db)
    monkeypatch.setattr(store, "_db", db)
    request.addfinalizer(db.close)
    now = datetime(2030, 1, 2, 3, tzinfo=timezone.utc)
    company = str(uuid.uuid4())
    original = deepcopy(EVENT["context"])
    original["company"]["external_id"] = "U_919192"
    accepted = []
    for index in range(103):
        article = _art(f"daily-{index:03}", f"Тестовая новость {index}", 0, "key_rate", {"rate_new": index})
        store.save_article(article.model_copy(update={"published_at": now}))
        accepted.append(article.event_id)
    future = _art("daily-future", "Дата позже утреннего запуска", 0, "key_rate", {})
    store.save_article(future.model_copy(update={"published_at": datetime(2030, 1, 2, 4, tzinfo=timezone.utc)}))

    def card_for(article_id, company_id, *, version=1):
        return pipeline.Card(card_id=f"card_{article_id}_{company_id}", event_id=article_id, company_id=company_id,
                             status="high_risk", level="medium", score=0.7, what_happened=[], why_important=[],
                             consequences=[], actions=[], bank_view=[], channels=[], factors=[], sources={},
                             disclaimer="", trace=[], created_at=now, version=version,
                             context_version=EVENT["context_version"])

    native = card_for(accepted[0], company, version=4)
    legacy = card_for(accepted[1], original["company"]["external_id"], version=3)
    store.save_card(native, now)
    store.save_card(legacy, now)
    monkeypatch.setattr(config, "LLM_MODE", "live")
    monkeypatch.setattr(pipeline, "match", lambda *args: SimpleNamespace(score=0.9))
    monkeypatch.setattr(service.stories, "group", lambda articles: {
        accepted[2]: {"story_id": accepted[1]},
        accepted[1]: {"story_id": accepted[1]},
    })
    built = []

    def build(article, uid):
        built.append(article.event_id)
        return card_for(article.event_id, uid)

    monkeypatch.setattr(pipeline, "build_card", build)
    refresh_id = str(uuid.uuid4())
    refresh = AiPreparationRequested(**{**EVENT, "company_id": company, "context": original,
        "event_id": refresh_id, "request_id": refresh_id,
        "selection": {"scheduled_for": now, "refresh_only": True}})
    refresh_body, refresh_result = service.prepare(refresh)
    jsonschema.validate(refresh_body, FINISHED_SCHEMA)
    assert refresh_result["card_ids"] == []
    assert service.render_result(refresh_result)["generated_card_count"] == 0
    assert service.prepare(refresh)[0] == refresh_body
    assert built == []

    for batch in range(21):
        request_id = str(uuid.uuid4())
        request = AiPreparationRequested(**{**EVENT, "company_id": company, "context": original,
            "event_id": request_id, "request_id": request_id,
            "selection": {"lookback_hours": 168, "max_news": 5, "scheduled_for": now}})
        body, result = service.prepare(request)
        jsonschema.validate(body, FINISHED_SCHEMA)
        assert len(result["card_ids"]) == (5 if batch < 20 else 0)
        assert body["result"]["remaining_news"] == max(0, 95 - batch * 5)
        assert service.prepare(request)[0] == body
    assert built == accepted[3:]
    assert store.card(native.card_id) == native
    assert store.card(legacy.card_id) == legacy


def test_company_cards_keep_snapshot_order_when_scores_tie():
    company = str(uuid.uuid4())
    now = store.clock()
    events = ["tie-z", "tie-a"]
    for event in events:
        card = pipeline.Card(card_id=f"card_{event}_{company}", event_id=event, company_id=company,
                             status="high_risk", level="medium", score=0.7, what_happened=[], why_important=[],
                             consequences=[], actions=[], bank_view=[], channels=[], factors=[], sources={},
                             disclaimer="", trace=[], created_at=now)
        store.save_card(card, now)
    assert [card.event_id for card in store.cards(company)] == events


def test_feed_labels_company_news():
    uid = data.demo_companies()[0]
    a = ProcessedArticle(news_id="n-feed", event_id="n-feed", title="Ставка сохранена", url=None,
                         published_at=datetime.now(timezone.utc), source="test", summary="s", importance=4,
                         templates=[TemplateHit(template_id="fx_trade", template_version=1, confidence=1.0,
                                                table=[TableValue(name="rub_move", value="weaker")])])
    far = a.model_copy(update={"news_id": "n-far", "event_id": "n-far", "templates": []})
    store.save_article(a); store.save_article(far)
    p = store.profile("t:feed", "CFO")
    items = {x["id"]: x for x in service.feed(uid, p, "24h")}
    assert items["n-feed"]["status"] == "not_analyzed" and items["n-feed"]["statusLabel"] == "Не анализировалась"
    assert "n-far" not in items and "n-far" in {x["id"] for x in service.feed(uid, p, "24h", scope="all")}
    assert {x["status"] for x in service.feed(uid, p, "24h", status="not_analyzed")} == {"not_analyzed"}
    assert service.feed(uid, p, "24h", status="high_risk") == [] or all(
        x["status"] == "high_risk" for x in service.feed(uid, p, "24h", status="high_risk"))


def test_replay_without_key_answers_from_cache_and_falls_back_to_rules(monkeypatch):
    """После дедлайна ключ отключат: готовое — из кэша, новый вызов модели — LLMError, а чат отвечает поиском
    по источникам с пометкой, а не 503."""
    from fastapi.testclient import TestClient

    from alfa_ml import llm
    from alfa_ml.api import app

    monkeypatch.setattr(config, "LLM_MODE", "replay")
    monkeypatch.setitem(config.REASONING, "chat", "on")
    k = llm._key(config.MODELS["chat"] + "+r", "s", "u")
    llm._db.execute("insert or replace into cache values (?,?,?,?,?)", (k, "m", '{"ok": 1}', 0, 0))
    assert llm.ask_json("chat", "s", "u")[0] == {"ok": 1}
    with pytest.raises(llm.LLMError):
        llm.ask_json("chat", "s", "другой вопрос")
    r = TestClient(app).post("/api/ai/chat", json={"companyId": data.demo_companies()[0], "message": "Что говорит банк о ставке?"})
    assert r.status_code == 200 and r.json()["generated_by"] == "rules" and "Модель сейчас недоступна" in r.json()["content"]
    assert r.json()["citations"] and all(x["isBankAnalytics"] for x in r.json()["citations"])


def _art(nid, title, hours, template, table, entities=("Банк России",)):
    t0 = datetime(2026, 10, 23, 10, tzinfo=timezone.utc)
    from datetime import timedelta
    return ProcessedArticle(news_id=nid, event_id=nid, title=title, url=None, published_at=t0 + timedelta(hours=hours),
                            source="interfax", summary=title, importance=4, entities=list(entities),
                            templates=[TemplateHit(template_id=template, template_version=1, confidence=0.9,
                                                   table=[TableValue(name=k, value=v) for k, v in table.items()])])


def test_stories_merge_same_event_by_template_table_not_by_topic():
    from alfa_ml import stories
    rate = {"rate_new": 14, "rate_change_pp": 0, "direction": "hold", "signal": "tighter"}
    arts = [
        _art("a", "Банк России сохранил ключевую ставку на уровне 14%", 0, "key_rate", rate),
        _art("b", "ЦБ сохранил ставку 14% и ужесточил сигнал", 2, "key_rate", {**rate, "signal": "neutral"}),
        _art("c", "ЦБ сохранил ставку 14%: реакция рынка", 30, "key_rate", rate),             # другой день
        _art("d", "ЦБ отметил риски инфляции", 1, "key_rate", {**rate, "rate_new": None}),   # уровень не указан
        _art("e", "Аэропорт Казани приостановил работу", 0, "generic", {"effect": "negative"}, ()),
        _art("f", "Аэропорт Пскова приостановил работу", 1, "generic", {"effect": "negative"}, ()),
        _art("g", "Аэропорт Пскова приостановил работу", 1, "generic", {"effect": "negative"}, ()),
    ]
    g = stories.group(arts)
    assert g["a"]["story_id"] == g["b"]["story_id"] == "a" and "rate_new=14.0" in g["b"]["why"]
    assert "c" not in g and "d" not in g and "e" not in g
    assert g["g"]["story_id"] == "f" and "почти тот же текст" in g["g"]["why"]


def test_stories_merge_retelling_with_incomplete_table():
    """Пересказ решения ЦБ без уровня ставки — то же событие, если извлечённое не противоречит и публикации рядом."""
    from alfa_ml import stories
    rate = {"rate_new": 16.5, "rate_change_pp": -0.5, "direction": "down"}
    arts = [
        _art("a", "Банк России снизил ключевую ставку до 16,5% годовых", 0, "key_rate", rate),
        _art("b", "Банк России снизил ключевую ставку и обновил прогноз", 3, "key_rate", {**rate, "rate_new": None}),
        _art("c", "Банк России повысил ключевую ставку и обновил прогноз", 3, "key_rate",
             {**rate, "rate_new": None, "direction": "up"}),                                     # противоречит
        _art("d", "Банк России снизил ключевую ставку: обзор недели", 20, "key_rate", {**rate, "rate_new": None}),  # > 12 ч
    ]
    g = stories.group(arts)
    assert g["b"]["story_id"] == "a" and "таблица неполная" in g["b"]["why"]
    assert "c" not in g and "d" not in g


def test_stories_do_not_merge_near_duplicate_text_with_conflicting_partial_keys():
    from alfa_ml import stories

    a = _art("a", "Банк России снизил ключевую ставку до 16,5%", 0, "key_rate",
             {"rate_new": 16.5, "rate_change_pp": None, "direction": "down"})
    b = _art("b", "Банк России снизил ключевую ставку до 16,5%", 1, "key_rate",
             {"rate_new": 16.5, "rate_change_pp": None, "direction": "up"})

    assert stories.same_event(a, b) is None
    assert stories.group([a, b]) == {}


def test_stories_do_not_merge_opposite_price_moves_through_incomplete_table():
    from alfa_ml import stories

    arts = [
        _art("partial", "Нефть Brent изменилась в цене на биржевых торгах", 0,
             "commodities", {"commodity": "нефть"}, ("Brent",)),
        _art("up", "Котировки нефти Brent выросли на биржевых торгах после новостей о поставках", 1,
             "commodities", {"commodity": "нефть", "price_move": "up"}, ("Brent",)),
        _art("down", "Нефть Brent подешевела на биржевых торгах из-за снижения спроса", 2,
             "commodities", {"commodity": "нефть", "price_move": "down"}, ("Brent",)),
    ]
    assert stories.same_event(arts[0], arts[1])
    assert stories.same_event(arts[0], arts[2])
    grouped = stories.group(arts)
    assert grouped["up"]["story_id"] == "partial"
    assert "down" not in grouped


def test_feedback_counts_in_quality_report():
    from fastapi.testclient import TestClient

    from alfa_ml.api import app
    from alfa_ml.contracts import Card
    c = TestClient(app)
    assert c.post("/v1/feedback", json={"cardId": "нет", "userId": "u", "useful": True}).status_code == 404
    card = Card(card_id="card_fb", event_id="e", company_id=UID, status="high_risk", level="low", score=0.5,
                what_happened=[], why_important=[], consequences=[], actions=[], bank_view=[], channels=[], factors=[],
                sources={}, disclaimer="d", trace=[], created_at=datetime.now(timezone.utc))
    store.save_card(card, None)
    for u, useful, why in (("u1", True, None), ("u2", False, "уже знал"), ("u2", False, "не про мой бизнес")):
        assert c.post("/v1/feedback", json={"cardId": "card_fb", "userId": u, "useful": useful, "reason": why}).json()["ok"]
    fb = c.get("/v1/quality").json()["feedback_30d"]
    assert fb["votes"] == 2 and fb["useful_share"] == 0.5 and fb["not_useful_reasons"] == {"не про мой бизнес": 1}


def test_concentration_needs_payment_coverage():
    """Платежи через банк по 0,1% выручки ничего не говорят о зависимости от покупателя: признак — «нет данных»."""
    r = data.raw(data.demo_companies()[0])
    thin = {**r, "revenue_company": 1e11, "buyers": {"total_rub": 9.5e7, "count": 4, "top1_share": 0.75, "known_share": 0, "sections": {}}}
    f = features.compute(thin, "U_thin", [])[0]
    assert f["buyers_coverage"] < 0.01 and f["buyer_concentration"] is None
    f = features.compute({**thin, "revenue_company": 1e9}, "U_thick", [])[0]
    assert f["buyer_concentration"] is True



def test_rules_card_without_llm(monkeypatch):
    """Модель недоступна: карточка собирается правилами — факты и позиция банка дословно, generated_by=rules."""
    from alfa_ml import llm
    from alfa_ml.contracts import CollectedNews

    def no_model(*a, **k):
        raise llm.LLMError("нет ключа")
    monkeypatch.setattr(pipeline, "ask", no_model)
    news = CollectedNews(id="rules-1", source="manual", external_id="rules-1", title="ЦБ повысил ключевую ставку до 16%",
                         content="Банк России повысил ключевую ставку до 16% годовых. Регулятор указал на рост инфляции.",
                         published_at=datetime.now(timezone.utc))
    a = pipeline.process_article(news)
    assert "key_rate" in [h.template_id for h in a.templates] and a.importance == 3
    card = pipeline.build_card(a, data.demo_companies()[0])
    assert card.generated_by == "rules" and card.what_happened and all(c.verified for c in card.what_happened + card.bank_view)
    assert card.consequences and card.actions and any(t.step == "rules_card" for t in card.trace)
    assert all(source in card.sources for factor in card.factors for source in factor.source_ids)


def test_regenerate_without_model_returns_summary(monkeypatch):
    """Кнопка «отчёт за период»: модель недоступна (replay без кэша) — не 500, а сводка из уже построенного."""
    from fastapi.testclient import TestClient

    from alfa_ml.api import app

    monkeypatch.setattr(config, "LLM_MODE", "replay")
    r = TestClient(app).post("/api/news/summary/regenerate", json={"companyId": data.demo_companies()[0], "period": "24h"})
    assert r.status_code == 200 and {"counters", "highlights", "company"} <= set(r.json())


@pytest.mark.parametrize("slow_first_pass", [True, False])
def test_refinement_keeps_first_card_when_recheck_cannot_finish(monkeypatch, slow_first_pass):
    from alfa_ml import llm
    from alfa_ml.contracts import CollectedNews

    now = 0.0
    drafted = 0
    checked = 0
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: now)

    def fake_ask(name, **context):
        nonlocal now, drafted, checked
        assert context["deadline"] <= pipeline.CARD_GENERATION_SECONDS
        if name == "card":
            drafted += 1
            source = context["news"][0]
            draft = {"what_happened": [{"text": f"Черновик {drafted}", "kind": "fact", "quote": source.text,
                                        "source_ids": [source.id]}]}
            if drafted == 1:
                draft["why_important"] = [{"text": "Вывод без источника", "kind": "ai"}]
            return draft, {"model": "test-draft", "cached": False}
        if name == "check":
            checked += 1
            if checked == 2:
                raise llm.LLMError("провайдер проверки не ответил")
            if slow_first_pass:
                now = 100.0
            return {"verdicts": [{"i": 0, "grounded": True}]}, {"model": "test-check"}
        assert name == "bank_query"
        return {}, {}

    monkeypatch.setattr(pipeline, "ask", fake_ask)
    article = pipeline.rules_article(CollectedNews(
        id="refinement-news", source="manual", external_id="refinement-news", title="ЦБ повысил ставку",
        content="Банк России повысил ключевую ставку до 16% годовых.", published_at=datetime.now(timezone.utc),
    ))
    card = pipeline.build_card(article, data.demo_companies()[0])
    assert card.what_happened[0].text == "Черновик 1"
    assert drafted == checked == (1 if slow_first_pass else 2)


def test_expired_generation_budget_never_calls_provider(monkeypatch):
    import time
    from alfa_ml import llm

    monkeypatch.setattr(config, "LLM_MODE", "live")
    monkeypatch.setattr(llm._client.chat.completions, "create", lambda **kwargs: pytest.fail("Provider called"))
    with pytest.raises(llm.LLMError, match="время на генерацию истекло"):
        llm.ask_json("card", "test", "expired-budget", deadline=time.monotonic() - 1)


def test_chat_routes_and_answers_within_the_same_deadline(monkeypatch):
    from alfa_ml import llm

    now = 100.0
    deadlines = []

    def ask(name, *, deadline, **context):
        nonlocal now
        deadlines.append(deadline)
        if name == "chat_router":
            now = deadline
            return {"class": "question"}, {}
        assert name == "chat_answer" and deadline == now
        raise llm.LLMError("время на генерацию истекло")

    monkeypatch.setattr(service.time, "monotonic", lambda: now)
    monkeypatch.setattr(pipeline, "ask", ask)
    uid = data.demo_companies()[0]
    answer = service.chat(uid, store.profile("chat-deadline"), "Что будет со ставкой?")
    assert deadlines == [100.0 + service.CHAT_GENERATION_SECONDS] * 2
    assert answer["generated_by"] == "rules"


def test_low_reasoning_is_sent_and_cached_separately(monkeypatch):
    from types import SimpleNamespace
    from alfa_ml import llm

    options = []

    def complete(*, extra_body, **kwargs):
        options.append(extra_body)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok":true}'))],
                               usage=SimpleNamespace(cost=0, total_tokens=3))

    monkeypatch.setattr(config, "LLM_MODE", "live")
    monkeypatch.setattr(llm._client.chat.completions, "create", complete)
    monkeypatch.setitem(config.REASONING, "card", "low")
    llm.ask_json("card", "test", "test-reasoning-cache")
    assert llm.ask_json("card", "test", "test-reasoning-cache")[1]["cached"]
    monkeypatch.setitem(config.REASONING, "card", "off")
    llm.ask_json("card", "test", "test-reasoning-cache")
    assert options == [{"reasoning": {"effort": "low"}}, {"reasoning": {"enabled": False}}]


@pytest.mark.parametrize("mode", ["replay", "live"])
def test_keeps_existing_analysis_when_auto_preparation_uses_rules(monkeypatch, mode):
    from datetime import timedelta
    from alfa_ml.contracts import Card

    monkeypatch.setattr(config, "LLM_MODE", mode)
    now = store.clock()
    company_id, external_id = str(uuid.uuid4()), "U_919191" if mode == "replay" else "U_919192"
    store.save_company(company_id, external_id, None, {})
    archived = Card(card_id=f"{mode}-test-llm", event_id="same-news", company_id=external_id,
                    status="high_risk", level="high", score=0.8, what_happened=[], why_important=[],
                    consequences=[], actions=[], bank_view=[], channels=[], factors=[], sources={},
                    disclaimer="", trace=[], created_at=now - timedelta(minutes=1))
    fallback = archived.model_copy(update={"card_id": f"{mode}-test-rules", "company_id": company_id,
                                          "generated_by": "rules", "created_at": now})
    store.save_card(archived, now)
    store.save_card(fallback, now)
    assert [card.card_id for card in store.cards(external_id)] == [archived.card_id]
    assert [card.card_id for card in store.cards(company_id)] == [fallback.card_id]
    updated = fallback.model_copy(update={"generated_by": "llm", "version": 2})
    store.save_card(updated, now)
    assert store.cards(external_id) == [updated]


def test_new_live_preparation_retries_card_created_when_model_was_unavailable(monkeypatch):
    from alfa_ml import roles

    article = _art("retry-preparation", "Банк России сохранил ставку", 0, "key_rate", {"rate_new": 14.0})
    request = AiPreparationRequested(**{**EVENT, "company_id": str(uuid.uuid4()), "request_id": str(uuid.uuid4())})
    monkeypatch.setattr(service, "_pick", lambda *args: ([(None, article)], []))
    monkeypatch.setattr(roles, "get", lambda *args: {})
    drafts = []

    def build(art, uid, instruction, prev):
        card = pipeline.Card(card_id=f"card_{art.event_id}_{uid}", event_id=art.event_id, company_id=uid,
                             status="high_risk", level="medium", score=0.6, what_happened=[], why_important=[],
                             consequences=[], actions=[], bank_view=[], channels=[], factors=[], sources={},
                             disclaimer="", trace=[], created_at=datetime.now(timezone.utc),
                             context_version=data.context_version(uid), version=prev.version + 1 if prev else 1,
                             generated_by="llm" if prev else "rules")
        drafts.append(card)
        return card

    monkeypatch.setattr(pipeline, "build_card", build)
    monkeypatch.setattr(config, "LLM_MODE", "live")
    first, initial_result = service.prepare(request)
    assert service.prepare(request)[0] == first and len(drafts) == 1
    second, new_result = service.prepare(request.model_copy(update={"request_id": str(uuid.uuid4())}))
    assert second["result"]["result_id"] != first["result"]["result_id"]
    assert [card.generated_by for card in drafts] == ["rules", "llm"]
    assert service.render_result(initial_result)["highlights"][0]["version"] == 1
    assert service.render_result(new_result)["highlights"][0]["version"] == 2


def test_feed_actions_hide_and_pin(monkeypatch):
    """Меню новости: «скрыть» убирает её из ленты пользователя, «вернуть» — возвращает; у другого пользователя без изменений."""
    from fastapi.testclient import TestClient

    from alfa_ml.api import app

    c = TestClient(app)
    uid = data.demo_companies()[0]
    article = _art("n-hide", "Банк России сохранил ключевую ставку", 0, "key_rate", {"rate_new": 14.0})
    monkeypatch.setattr(config, "AS_OF", article.published_at.isoformat())
    store.save_article(article)
    ids = lambda user: [x["id"] for x in c.get("/api/news/feed", params={"companyId": uid, "userId": user, "period": "30d",
                                                                          "scope": "all", "collapse": False}).json()]
    assert "n-hide" in ids("u1")
    r = c.post("/api/news/feed/actions", json={"companyId": uid, "userId": "u1", "eventId": "n-hide", "action": "hide"})
    assert r.status_code == 200 and r.json()["applied"]
    assert "n-hide" not in ids("u1") and "n-hide" in ids("u2")
    c.post("/api/news/feed/actions", json={"companyId": uid, "userId": "u1", "eventId": "n-hide", "action": "unhide"})
    assert "n-hide" in ids("u1")


def test_v1_feed_can_return_explicitly_hidden_news_without_rank_or_collapse(monkeypatch):
    """Opt-in feed exposes server-side exclusions as separate, unranked rows for grey rendering."""
    from alfa_ml import api

    uid = UID
    store.save_company(uid, "U_test-gray-feed", "test", data.raw_from_event(EVENT["context"]))
    visible = _art("n-gray-visible", "Банк России сохранил ключевую ставку", 0, "key_rate", {"rate_new": 14.0})
    hidden_low = _art("n-gray-low", visible.title, 1, "key_rate", {"rate_new": 14.0})
    hidden_no_card = _art("n-gray-no-card", "Отдельная новость без карточки", 2, "key_rate", {"rate_new": 14.0})
    hidden_old = _art("n-gray-old", "Старая скрытая новость", -(31 * 24), "key_rate", {"rate_new": 14.0})
    for article in (visible, hidden_low, hidden_no_card, hidden_old):
        store.save_article(article)

    def save_card(article, *, status, score):
        card = pipeline.Card(card_id=f"card_{article.event_id}_{uid}", event_id=article.event_id, company_id=uid,
                             status=status, level="medium", score=score, what_happened=[], why_important=[],
                             consequences=[], actions=[], bank_view=[], channels=[], factors=[], sources={},
                             disclaimer="", trace=[], created_at=article.published_at)
        store.save_card(card, article.published_at)

    save_card(visible, status="opportunity", score=0.8)
    save_card(hidden_low, status="high_risk", score=config.MIN_MATCH_SCORE - 0.01)
    monkeypatch.setattr(config, "AS_OF", "2026-10-23T12:00:00+00:00")
    match_calls = []

    def low_match(article, company_id, company=None):
        match_calls.append(article.event_id)
        return pipeline.Match(event_id=article.event_id, company_id=company_id, score=0.0, factors=[])

    monkeypatch.setattr(service.pl, "match", low_match)
    for event_id in (hidden_low.event_id, hidden_no_card.event_id, hidden_old.event_id):
        response = api.front_feed_action(api.FeedActionIn(companyId=uid, userId="u1", eventId=event_id, action="hide"))
        assert response["applied"]

    params = {"company_id": uid, "user_id": "u1", "period": "30d", "scope": "company"}
    ordinary = api.feed(**params)
    ordinary_by_id = {item["id"]: item for item in ordinary}
    assert set(ordinary_by_id) == {visible.event_id}
    assert "excluded" not in ordinary_by_id[visible.event_id]

    opt_in = api.feed(**params, include_hidden=True)
    by_id = {item["id"]: item for item in opt_in}
    assert set(by_id) == {visible.event_id, hidden_low.event_id, hidden_no_card.event_id}
    assert by_id[visible.event_id]["excluded"] is False
    assert by_id[hidden_low.event_id]["excluded"] is True
    assert by_id[hidden_low.event_id]["hiddenByProfile"] is True
    assert by_id[hidden_low.event_id]["status"] == "high_risk"
    assert by_id[hidden_low.event_id]["cardId"] == f"card_{hidden_low.event_id}_{uid}"
    assert by_id[hidden_low.event_id]["rank"] is None and by_id[hidden_low.event_id]["rankRaw"] == 0.0
    assert by_id[hidden_no_card.event_id]["excluded"] is True
    assert by_id[hidden_no_card.event_id]["cardId"] is None
    assert by_id[hidden_no_card.event_id]["status"] == "not_analyzed"
    assert by_id[hidden_no_card.event_id]["rank"] is None and by_id[hidden_no_card.event_id]["rankRaw"] == 0.0
    assert hidden_no_card.event_id not in match_calls
    assert by_id[visible.event_id]["storyId"] is not None
    assert by_id[visible.event_id]["storyId"] == by_id[hidden_low.event_id]["storyId"]
    assert all(item["id"] != hidden_low.event_id for item in by_id[visible.event_id]["sameEvent"])
    assert hidden_old.event_id not in by_id

    status_filtered = api.feed(**params, include_hidden=True, status="high_risk")
    assert [item["id"] for item in status_filtered] == [hidden_low.event_id]
    other_user = api.feed(**{**params, "user_id": "u2"}, include_hidden=True)
    assert all(item["excluded"] is False for item in other_user)
    assert not {hidden_low.event_id, hidden_no_card.event_id} & {item["id"] for item in other_user}

    feed_params = {param["name"]: param for param in api.app.openapi()["paths"]["/v1/feed"]["get"]["parameters"]}
    assert feed_params["include_hidden"]["schema"] == {"type": "boolean", "default": False, "title": "Include Hidden"}


def test_rebuild_without_model_keeps_model_card(monkeypatch):
    """После дедлайна пересборка (вход, «отчёт за период», смена контекста) не заменяет карточку модели карточкой
    правил; с новым уточнением пользователя — заменяет, потому что прежняя карточка ему уже не отвечает."""
    from alfa_ml import llm
    from alfa_ml.contracts import CollectedNews

    def no_model(*a, **k):
        raise llm.LLMError("нет ключа")
    monkeypatch.setattr(pipeline, "ask", no_model)
    news = CollectedNews(id="keep-1", source="manual", external_id="keep-1", title="ЦБ повысил ключевую ставку до 16%",
                         content="Банк России повысил ключевую ставку до 16% годовых. Регулятор указал на рост инфляции.",
                         published_at=datetime.now(timezone.utc))
    a = pipeline.process_article(news)
    uid = data.demo_companies()[0]
    llm_card = pipeline.build_card(a, uid).model_copy(update={"generated_by": "llm", "version": 4})
    assert pipeline.build_card(a, uid, prev=llm_card) is llm_card
    again = pipeline.build_card(a, uid, instruction="подробнее про кредит", prev=llm_card)
    assert again.generated_by == "rules" and again.version == 5


def test_replay_window_ends_at_latest_card(monkeypatch):
    """В replay окно ленты считается от самой свежей новости с карточкой, а не от последней собранной новости."""
    monkeypatch.setattr(config, "LLM_MODE", "replay")
    monkeypatch.setattr(config, "AS_OF", "")
    with store._lock:
        latest_card = store._db.execute("select max(published_at) from cards").fetchone()[0]
    store.save_article(_art("fresh-no-card", "Новость без карточки", 24 * 30, "key_rate", {"rate_new": 14.0}))
    if latest_card:
        assert store.clock() == datetime.fromisoformat(latest_card)


def test_role_view_drops_invented_numbers_and_foreign_sources(monkeypatch):
    """Надстройка роли: утверждение с числом, которого нет в карточке, или без источника карточки — не показывается."""
    from alfa_ml import roles
    from alfa_ml.contracts import Card, Claim, Sentence

    src = Sentence(id="news:x:s1", kind="news", doc="interfax", text="Банк России сохранил ставку 14%.")
    card = Card(card_id="card_rv", event_id="e", company_id=UID, status="high_risk", level="low", score=0.5,
                what_happened=[Claim(text="ЦБ сохранил ставку 14%", kind="fact", source_ids=["news:x:s1"])],
                why_important=[], consequences=[], actions=[], bank_view=[], channels=[], factors=[],
                sources={src.id: src}, company_features=[], disclaimer="", trace=[], created_at=datetime.now(timezone.utc))
    p = store.profile("u:rv", "TREASURER")
    monkeypatch.setattr(pipeline, "ask", lambda *a, **k: ({
        "for_you": [{"text": "Ставка 14% держит стоимость вашего долга", "source_ids": ["news:x:s1"]},
                    {"text": "Ставка вырастет до 16%", "source_ids": ["news:x:s1"]},
                    {"text": "Курс рубля важен", "source_ids": ["alfa:чужой"]}],
        "actions": [{"text": "Проверьте график платежей", "source_ids": ["news:x:s1"]}]}, {"model": "m"}))
    v = roles.build(card, p)
    assert [x["text"] for x in v["forYou"]] == ["Ставка 14% держит стоимость вашего долга"] and len(v["actions"]) == 1
    assert roles.get(card, p) == v and roles.get(card.model_copy(update={"version": 2}), p) is None



def test_old_role_view_gets_brief_in_background(monkeypatch):
    """Надстройка, построенная до плашки (нет ключа brief), получает плашку при следующей подготовке; надстройка
    роли заново не строится, а неудачная плашка (None) не запрашивается повторно."""
    from alfa_ml import roles
    from alfa_ml.contracts import Card, Claim, Sentence

    src = Sentence(id="news:y:s1", kind="news", doc="interfax", text="Банк России сохранил ставку 14%.")
    card = Card(card_id="card_brief_old", event_id="e", company_id=UID, status="high_risk", level="low", score=0.5,
                what_happened=[Claim(text="ЦБ сохранил ставку 14%", kind="fact", source_ids=["news:y:s1"])],
                why_important=[], consequences=[], actions=[], bank_view=[], channels=[], factors=[],
                sources={src.id: src}, company_features=[], disclaimer="", trace=[], created_at=datetime.now(timezone.utc))
    p = store.profile("u:brief", "TREASURER")
    old = {"role": p.role, "title": p.title, "forYou": [{"text": "Долг не подешевеет", "kind": "ai", "source_ids": ["news:y:s1"]}],
           "actions": [{"text": "Проверьте график платежей", "kind": "ai", "source_ids": ["news:y:s1"]}]}
    store.save_role_view(card.card_id, card.version, p.role, old)
    calls = []

    def ask(name, **k):
        calls.append(name)
        return {"whatHappened": "ЦБ сохранил ставку", "action": "Проверьте дату пересмотра ставки"}, {"model": "m"}
    monkeypatch.setattr(pipeline, "ask", ask)
    monkeypatch.setattr(config, "LLM_MODE", "live")
    started = []
    monkeypatch.setattr(roles.threading, "Thread", lambda target, daemon: started.append(target) or type("T", (), {"start": lambda self: None})())
    roles.prepare_async([card], p)
    started.pop()()
    assert calls == ["card_brief"]
    v = roles.get(card, p)
    assert v["brief"]["action"] == "Проверьте дату пересмотра ставки" and v["forYou"] == old["forYou"]
    store.save_role_view(card.card_id, card.version, p.role, {**old, "brief": None})
    roles.prepare_async([card], p)
    assert not started and calls == ["card_brief"]

def test_chat_retry_waits_for_running_answer(monkeypatch):
    """Туннель рвёт соединение раньше, чем готов ответ, и фронтенд повторяет запрос: повтор ждёт идущий расчёт,
    а не запускает второй."""
    import threading
    import time

    from fastapi.testclient import TestClient

    from alfa_ml import api

    calls = []

    def slow_chat(company_id, p, message, card_id=None, history=None, *, event_id=None):
        calls.append(message)
        time.sleep(0.5)
        return {"content": "ответ", "trace": []}

    monkeypatch.setattr(api.service, "chat", slow_chat)
    monkeypatch.setattr(api, "_chat_runs", {})
    c, body = TestClient(api.app), {"companyId": data.demo_companies()[0], "message": "вопрос для повтора"}
    first = threading.Thread(target=lambda: c.post("/api/ai/chat", json=body))
    first.start()
    time.sleep(0.1)
    r = c.post("/api/ai/chat", json=body)
    first.join()
    assert r.status_code == 200 and r.json()["content"] == "ответ" and calls == ["вопрос для повтора"]


def test_chat_same_message_after_other_turn_is_new(monkeypatch):
    """Прогон 28.11: второе «применить» к новому черновику получало ответ на первое, черновик не сохранялся."""
    from fastapi.testclient import TestClient

    from alfa_ml import api

    calls = []
    monkeypatch.setattr(api.service, "chat", lambda cid, p, message, *a, **k: calls.append(message) or {"content": message, "trace": []})
    monkeypatch.setattr(api, "_chat_runs", {})
    monkeypatch.setattr(api, "_chat_last", {})
    c, cid = TestClient(api.app), data.demo_companies()[0]
    for msg in ("применить", "применить", "сделай шаблон", "применить"):
        assert c.post("/api/ai/chat", json={"companyId": cid, "message": msg}).status_code == 200
    assert calls == ["применить", "сделай шаблон", "применить"]       # сразу повтор — тот же ответ, после реплики — заново


def test_chat_finds_card_of_prepared_news():
    """Вопрос по новости из ленты BI: id новости с дефисами, карточка подготовки — под UUID компании и id без дефисов."""
    from alfa_ml import api

    nid = uuid.uuid4()
    card = pipeline.Card(card_id=f"card_{nid.hex}_{UID}", event_id=nid.hex, company_id=UID, status="high_risk", level="medium",
                         score=0.6, what_happened=[], why_important=[], consequences=[], actions=[], bank_view=[], channels=[],
                         factors=[], sources={}, company_features=[], disclaimer="", trace=[], created_at=datetime.now(timezone.utc))
    store.save_card(card, datetime.now(timezone.utc))
    m = api.ChatIn(companyId=UID, message="что это значит", contextFeedItemId=str(nid))
    assert api._context_card(m, EXT) == card.card_id
    assert api._context_card(api.ChatIn(companyId=UID, message="x", contextFeedItemId="нет такой"), EXT) is None


def test_stories_do_not_merge_two_empty_tables():
    """Две сводки Росстата с пустой таблицей demand — разные события, хоть участник и слова общие."""
    from alfa_ml import stories
    empty = {"demand_move": "unknown", "inflation_move": "unknown"}
    arts = [_art("ind", "Росстат: промышленное производство в октябре выросло на 2%", 0, "demand", empty, ("Росстат",)),
            _art("ret", "Росстат: оборот розницы в октябре вырос на 3%", 1, "demand", empty, ("Росстат",))]
    assert stories.group(arts) == {}
    filled = {"demand_move": "up", "inflation_move": "unknown"}
    arts[1] = _art("ret", "Росстат: промышленное производство в октябре выросло", 1, "demand", filled, ("Росстат",))
    arts[0] = _art("ind", "Росстат: промышленное производство в октябре выросло на 2%", 0, "demand",
                   {"demand_move": "up", "inflation_move": None}, ("Росстат",))
    assert stories.group(arts)["ret"]["story_id"] == "ind"


def test_stories_do_not_merge_different_demand_topics_on_shared_enum_and_boilerplate():
    from alfa_ml import stories

    boilerplate = "По итогам отчетного периода ведомство представило статистические данные о динамике показателей " * 12
    partial = {"demand_move": "up", "inflation_move": "unknown"}
    industrial = _art("ind", "Росстат: промышленное производство выросло в октябре", 0,
                      "demand", partial, ("Росстат",)).model_copy(update={"summary": boilerplate})
    retail = _art("ret", "Росстат: оборот розницы вырос в октябре", 1,
                  "demand", partial, ("Росстат",)).model_copy(update={"summary": boilerplate})

    assert stories.group([industrial, retail]) == {}


def test_stories_do_not_merge_different_topics_on_near_identical_boilerplate(monkeypatch):
    from alfa_ml import stories

    industrial = _art("ind", "Росстат: промышленное производство выросло в октябре", 0,
                      "generic", {"effect": "unknown"}, ("Росстат",)).model_copy(update={"summary": "Общие сведения."})
    retail = _art("ret", "Росстат: оборот розницы вырос в октябре", 1,
                  "generic", {"effect": "unknown"}, ("Росстат",)).model_copy(update={"summary": "Общие сведения."})
    base_words = stories._words
    boilerplate_words = {f"общий{i}" for i in range(100)}
    monkeypatch.setattr(stories, "_words", lambda article: base_words(article) | boilerplate_words)

    assert stories.group([industrial, retail]) == {}


def test_stories_without_story_key_need_the_same_specific_subject():
    from alfa_ml import stories

    kazan = _art("kazan", "Аэропорт Казани приостановил работу", 0, "generic", {"effect": "negative"}, ())
    pskov = _art("pskov", "Аэропорт Пскова приостановил работу", 1, "generic", {"effect": "negative"}, ())

    assert stories.group([kazan, pskov]) == {}


def test_stories_merge_reposts_with_template_without_story_key():
    from datetime import timedelta
    from alfa_ml import stories

    boilerplate = "По итогам отчетного периода ведомство представило статистические данные о динамике показателей " * 12
    original = _art("orig", "Росстат: промышленное производство выросло в октябре", 0,
                    "generic", {}, ("Росстат",)).model_copy(update={"summary": boilerplate})
    repost = original.model_copy(update={"news_id": "repost", "event_id": "repost",
                                         "published_at": original.published_at + timedelta(hours=1)})
    unrelated = _art("retail", "Росстат: оборот розницы вырос в октябре", 1,
                     "generic", {}, ("Росстат",)).model_copy(update={"summary": boilerplate})

    assert stories.same_event(original, repost)
    assert stories.group([original, repost])["repost"]["story_id"] == "orig"
    assert stories.same_event(original, unrelated) is None
    assert stories.group([original, unrelated]) == {}
