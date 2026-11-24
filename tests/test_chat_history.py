"""Чат помнит разговор и показывает, какие выводы карточки изменились после уточнения (замечание жюри 6)."""
import uuid

from alfa_ml import data, pipeline, service, store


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
