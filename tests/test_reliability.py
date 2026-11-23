"""Исправления после онлайн-этапа (22.11): источник и модальность, ранг, переразбор без модели, срок вызова,
шаблоны пользователя только для своей компании. Офлайн, без LLM: uv run --with pytest pytest -q tests"""
import time
from datetime import datetime, timezone

import pytest

from alfa_ml import config, llm, pipeline, service
from alfa_ml import templates as tpl
from alfa_ml.contracts import CollectedNews, ProcessedArticle, TableValue, TemplateHit

from tests.test_core import COMPANY, _article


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
