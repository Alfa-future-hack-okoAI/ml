"""Чат помнит разговор и показывает, какие выводы карточки изменились после уточнения (замечание жюри 6)."""
import uuid
from datetime import datetime, timezone

from alfa_ml import data, pipeline, service, store
from alfa_ml.contracts import Card, Channel, Claim


def _card(**kw):
    base = dict(card_id=f"card_{uuid.uuid4().hex}_X", event_id="e", company_id="X", status="high_risk", level="medium",
                score=0.6, what_happened=[], why_important=[], consequences=[], actions=[], bank_view=[], channels=[],
                factors=[], sources={}, company_features=[], disclaimer="", trace=[], created_at=datetime.now(timezone.utc))
    return Card(**{**base, **kw})


def test_history_is_saved_and_passed_to_prompts(monkeypatch):
    """Второй вопрос того же пользователя по той же компании видит первый вопрос и ответ."""
    seen = []

    def ask(name, *, deadline=None, history=None, **context):
        seen.append((name, history))
        if name == "chat_router":
            return {"class": "question"}, {}
        return {"answer": "Ставка сохранена.", "claims": []}, {"model": "m"}

    monkeypatch.setattr(pipeline, "ask", ask)
    uid, p = data.demo_companies()[0], store.profile(f"hist-{uuid.uuid4().hex}")
    service.chat(uid, p, "Что с ключевой ставкой?")
    service.chat(uid, p, "А что это значит для нас?")
    second = [h for n, h in seen[2:]]
    assert all(h and h[0] == {"role": "user", "content": "Что с ключевой ставкой?"} for h in second)
    assert seen[0][1] == []                                   # первый вопрос — без истории
    other = store.profile(f"hist-{uuid.uuid4().hex}")          # другой профиль — свой разговор
    seen.clear()
    service.chat(uid, other, "Вопрос")
    assert seen[0][1] == []


def test_history_from_request_wins_and_is_trimmed(monkeypatch):
    seen = []

    def ask(name, *, deadline=None, history=None, **context):
        seen.append(history)
        return ({"class": "question"} if name == "chat_router" else {"answer": "ok", "claims": []}), {"model": "m"}

    monkeypatch.setattr(pipeline, "ask", ask)
    hist = [{"role": "user", "content": "х" * 5000}] + [{"role": "assistant", "content": str(i)} for i in range(10)]
    service.chat(data.demo_companies()[0], store.profile(f"hist-{uuid.uuid4().hex}"), "дальше", history=hist)
    assert len(seen[0]) == service.HISTORY_TURNS and seen[0][-1]["content"] == "9"
    assert all(len(h["content"]) <= service.HISTORY_CHARS for h in seen[0])


def test_card_changes_lists_changed_conclusions():
    ch = lambda st, lv: Channel(template_id="key_rate", channel="кредит", status=st, level=lv, because="")
    old = _card(consequences=[Claim(text="Платежи по кредиту вырастут", kind="ai", source_ids=[])],
                channels=[ch("high_risk", "medium")])
    new = old.model_copy(update={"version": 2, "level": "high",
                                 "consequences": [Claim(text="Платежи по кредиту вырастут на 2 млн ₽", kind="ai", source_ids=[])],
                                 "channels": [ch("high_risk", "high")]})
    d = service.card_changes(old, new)
    assert d["from_version"] == 1 and d["to_version"] == 2
    assert d["blocks"]["consequences"] == {"added": ["Платежи по кредиту вырастут на 2 млн ₽"],
                                           "removed": ["Платежи по кредиту вырастут"]}
    assert d["channels"] == [{"template": "key_rate", "channel": "кредит", "was": "high_risk/medium", "now": "high_risk/high"}]
    assert d["status"] == {"was": "high_risk/medium", "now": "high_risk/high"}
    text = service.changes_text(d)
    assert "уровень средний → " in text and "выводов добавлено 1, убрано 1" in text
    assert service.changes_text(service.card_changes(old, old.model_copy(update={"version": 2}))) == "Выводы не изменились."
    # модель не ответила — build_card вернул ту же версию: не пишем «пересобрана»
    assert service.card_changes(old, old)["rebuilt"] is False
    assert service.changes_text(service.card_changes(old, old)).startswith("Пересобрать не удалось")


def test_rebuild_endpoint_returns_card_and_changes(monkeypatch):
    from fastapi.testclient import TestClient

    from alfa_ml import api

    old = _card()
    store.save_card(old, datetime.now(timezone.utc))
    new = old.model_copy(update={"version": 2, "what_happened": [Claim(text="Новый вывод", kind="ai", source_ids=[])]})
    monkeypatch.setattr(service, "rebuild_card", lambda cid, instr, **k: new)
    r = TestClient(api.app).post(f"/v1/cards/{old.card_id}/rebuild", json={"instruction": "подробнее"})
    assert r.status_code == 200
    body = r.json()
    assert body["card_id"] == old.card_id and body["version"] == 2          # поля карточки — как раньше
    assert body["changes"]["blocks"]["what_happened"]["added"] == ["Новый вывод"]


def test_article_without_card_is_sent_to_model_and_separates_cache_by_event(monkeypatch):
    from fastapi.testclient import TestClient

    from alfa_ml import api
    from alfa_ml.contracts import ProcessedArticle, Sentence

    news_ids = [uuid.uuid4(), uuid.uuid4()]
    for index, identifier in enumerate(news_ids):
        url = f"https://example.test/news/{index}"
        store.save_article(ProcessedArticle(
            news_id=identifier.hex, event_id=identifier.hex, source="demo", summary="Содержание",
            title=f"Новость {index}", url=url, published_at=datetime.now(timezone.utc), importance=4,
            sentences=[Sentence(id=f"news:{identifier.hex}:s1", kind="news", doc=f"Новость {index}",
                                text=f"Подробности публикации {index}")],
        ))
    selected = []

    def ask(name, **kwargs):
        if name == "chat_router":
            return {"class": "question"}, {}
        selected.append((kwargs["selected_news"], kwargs["history"]))
        assert kwargs["sources"][0].text.startswith("Подробности публикации")
        return {"answer": "Ответ.", "claims": []}, {"model": "fixture"}

    monkeypatch.setattr(pipeline, "ask", ask)
    monkeypatch.setattr(service.sources, "search_alfa", lambda *args, **kwargs: [])
    client = TestClient(api.app)
    history = [{"role": "user", "content": "Предыдущий вопрос"}]
    for index, identifier in enumerate(news_ids):
        result = client.post("/v1/chat", json={
            "companyId": data.demo_companies()[0], "userId": str(news_ids[0]), "message": "Что произошло?",
            "history": history, "contextFeedItemId": str(identifier),
        })
        assert result.status_code == 200
        response = result.json()
        assert response["citations"][0]["url"] == f"https://example.test/news/{index}"
        assert response["citations"][0]["quote"] == f"Подробности публикации {index}"
        assert "Выбранная публикация [N1]" in response["content"]
    assert selected == [("Новость 0", history), ("Новость 1", history)]


def test_article_without_card_works_without_model_and_handles_unknown_news(monkeypatch):
    from fastapi.testclient import TestClient

    from alfa_ml import api, llm
    from alfa_ml.contracts import ProcessedArticle

    event = str(uuid.uuid4())
    store.save_article(ProcessedArticle(
        news_id=event, event_id=event, title="Архивная публикация", source="demo",
        url="https://example.test/archive", published_at=None, summary="Содержание архивной новости", importance=3,
    ))
    def unavailable(*args, **kwargs):
        raise llm.LLMError("offline")
    monkeypatch.setattr(pipeline, "ask", unavailable)
    monkeypatch.setattr(service.sources, "search_alfa", lambda *args, **kwargs: [])
    client = TestClient(api.app)
    request = {"companyId": data.demo_companies()[0], "message": "Что произошло?", "contextFeedItemId": event}
    response = client.post("/v1/chat", json=request).json()
    assert response["generated_by"] == "rules"
    assert response["citations"][0]["url"] == "https://example.test/archive"
    assert "Содержание архивной новости" in response["content"]
    response = client.post("/v1/chat", json={**request, "contextFeedItemId": str(uuid.uuid4())}).json()
    assert "Выбранная публикация пока недоступна" in response["content"]
    assert response["citations"] == []
