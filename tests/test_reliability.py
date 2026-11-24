"""Исправления после онлайн-этапа (22.11): источник и модальность, ранг, переразбор без модели, срок вызова,
шаблоны пользователя только для своей компании. Офлайн, без LLM: uv run --with pytest pytest -q tests"""
import time
from datetime import datetime, timezone

import pytest

from alfa_ml import config, llm, pipeline, reliability, service, stories
from alfa_ml import templates as tpl
from alfa_ml.contracts import CollectedNews, ProcessedArticle, TableValue, TemplateHit

from tests.test_core import COMPANY, _article


def test_source_tier_by_domain_and_name():
    assert reliability.tier("interfax", None)["tier"] == "agency"
    assert reliability.tier(None, "https://www.sport-interfax.ru/x")["tier"] == "agency"
    assert reliability.tier(None, "https://t.me/channel/1")["tier"] == "social"
    assert reliability.tier("неизвестный", "https://example.org")["tier"] == "other"


def test_weak_source_lowers_match_score():
    table = [TableValue(name="direction", value="hold")]
    strong = pipeline.match(_article(table).model_copy(update={"source": "interfax"}), "U_1", COMPANY).score
    weak = pipeline.match(_article(table).model_copy(update={"source": "t.me"}), "U_1", COMPANY).score
    assert weak == pytest.approx(strong * 0.6, abs=0.01)


def test_forecast_lowers_channel_level():
    def level(modality):
        a = _article([TableValue(name="trade_barrier", value=True)], tid="fx_trade", countries=["КИТАЙ"], modality=modality)
        return next(c for c in pipeline.channels(a, "U_1", COMPANY) if c.channel == "Торговля со страной-партнёром")
    assert level("decision").level == "high"
    c = level("forecast")
    assert c.level == "medium" and "high → medium" in c.because


def test_forecast_not_merged_with_decision():
    now = datetime.now(timezone.utc)
    def art(nid, modality):
        return ProcessedArticle(news_id=nid, event_id=nid, title="ЦБ снизил ключевую ставку до 14%", url=None,
                                published_at=now, source="interfax", summary="ЦБ снизил ключевую ставку до 14%",
                                importance=5, entities=["Банк России"], modality=modality,
                                templates=[TemplateHit(template_id="key_rate", template_version=1, confidence=1.0,
                                                       table=[TableValue(name="direction", value="cut")])])
    decision = art("a", "decision")
    forecast = art("b", "forecast")
    assert stories.same_event(decision, forecast) is None
    assert stories.group([decision, forecast]) == {}
    assert stories.group([decision, forecast, art("c", "decision")]) == {
        "a": {"story_id": "a", "why": None},
        "c": {"story_id": "a", "why": stories.same_event(decision, art("c", "decision"))},
    }


def test_rank_scale_has_room_at_top():
    assert service.points(0.0) == 1
    assert service.points(0.86) == 5          # медиана базы
    assert service.points(2.59) == 9          # 99-й процентиль
    assert service.points(10 + 0.5) == 10     # закреплённая
    ranks = [service.points(r / 10) for r in range(0, 40)]
    assert ranks == sorted(ranks)


def test_deadline_stops_llm_call_before_network(monkeypatch):
    monkeypatch.setattr(config, "LLM_MODE", "live")
    monkeypatch.setattr(llm, "spent_today", lambda: 0.0)
    called = []
    monkeypatch.setattr(llm._client, "with_options", lambda **k: called.append(k))
    tok = llm.op_deadline.set(time.monotonic() + 1)
    try:
        with pytest.raises(llm.LLMError, match="время на генерацию истекло"):
            llm.ask_json("card", "sys", f"user {time.time()}")
    finally:
        llm.op_deadline.reset(tok)
    assert not called
    assert llm.human_reason(llm.LLMError("x: время на генерацию истекло")) == "модель не ответила вовремя"


def test_rules_article_tells_user_and_gets_reparsed(monkeypatch):
    news = CollectedNews(id="n-down", source="interfax", external_id="n-down", title="ЦБ сохранил ключевую ставку",
                         content="Банк России сохранил ключевую ставку на уровне 14%.", published_at=datetime.now(timezone.utc))
    def down(name, **k):
        raise llm.LLMError("deepseek: APIConnectionError: Connection error")
    monkeypatch.setattr(pipeline, "ask", down)
    a = pipeline.process_article(news)
    assert a.parsed_by == "rules" and "провайдер моделей недоступен" in a.parse_note

    saved = []
    monkeypatch.setattr(config, "LLM_MODE", "live")
    monkeypatch.setattr(service, "_budget_left", lambda: True)
    monkeypatch.setattr(service.store, "articles_parsed_by_rules", lambda limit=None: [] if saved else [a])
    monkeypatch.setattr(service.store, "save_article", saved.append)
    monkeypatch.setattr(pipeline, "ask", lambda name, **k: ({"importance": 2}, {}))   # модель вернулась
    assert service.reparse_pending() == {"reparsed": 1, "left": 0}
    assert saved[0].parsed_by == "llm" and saved[0].news_id == a.news_id


def test_reparse_waits_while_model_is_down(monkeypatch):
    a = pipeline.rules_article(CollectedNews(id="n2", source="t", external_id="n2", title="t", content="текст"), reason="x")
    monkeypatch.setattr(config, "LLM_MODE", "live")
    monkeypatch.setattr(service, "_budget_left", lambda: True)
    monkeypatch.setattr(service.store, "articles_parsed_by_rules", lambda limit=None: [a])
    monkeypatch.setattr(service.store, "save_article", lambda b: pytest.fail("сохранять нечего"))
    monkeypatch.setattr(pipeline, "ask", lambda name, **k: (_ for _ in ()).throw(llm.LLMError("down")))
    assert service.reparse_pending()["reparsed"] == 0


def test_user_template_only_for_its_company(monkeypatch):
    team = tpl.load_all()
    user = tpl.Template(id="u_steel", title="Сталь", description="Новости о стали", keywords=["сталь"],
                        table=[tpl.Field(name="up", type="bool", description="цены растут")], author="user", scope=["U_1"])
    monkeypatch.setattr(tpl, "load_all", lambda: {**team, "u_steel": user})
    assert "u_steel" not in {t.id for t in tpl.team_templates()}

    prompts = []
    def ask(name, templates=(), **k):
        prompts.append([t.id for t in templates])
        return {"templates": [{"id": "u_steel", "confidence": 0.8, "table": []}]}, {}
    monkeypatch.setattr(pipeline, "ask", ask)
    a = _article([], sentences=[pipeline.Sentence(id="news:n1:s1", kind="news", doc="n1", text="Сталь дорожает")])
    assert [h.template_id for h in pipeline.with_user_templates(a, COMPANY).templates] == ["key_rate", "u_steel"]
    assert prompts == [["u_steel"]]                      # отдельный вызов, только шаблон пользователя
    other = {**COMPANY, "company_id": "U_2"}
    assert pipeline.with_user_templates(a, other).templates == a.templates
    assert len(prompts) == 1


def test_unchecked_claims_get_notice():
    """Проверяющая модель не ответила — у выводов grounded = None; над карточкой об этом сказано, а не молчание."""
    from alfa_ml import store
    from alfa_ml.contracts import Card
    row = store._db.execute("select json from cards where json_extract(json, '$.generated_by')='llm' limit 1").fetchone()
    if row is None:
        pytest.skip("в базе нет карточек")
    c = Card.model_validate_json(row[0])
    from alfa_ml.contracts import Claim
    c = c.model_copy(update={"what_happened": [Claim(text="Банк России сохранил ставку", kind="ai", source_ids=["news:x:s1"])]})
    blocks = ("what_happened", "why_important", "consequences", "bank_view")
    def with_grounded(g):
        return c.model_copy(update={b: [x.model_copy(update={"grounded": g}) for x in getattr(c, b)] for b in blocks})
    assert service.card_notice(with_grounded(True)) is None
    assert "не проверены второй моделью" in service.card_notice(with_grounded(None))
    assert service.card_notice(c.model_copy(update={"generated_by": "rules"})) == service.RULES_NOTICE
