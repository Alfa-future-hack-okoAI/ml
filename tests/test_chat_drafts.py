"""Черновик шаблона: «отмена» отменяет, «ок» на другой вопрос его не применяет, настройки видны (прогон сайта 28.11)."""
from alfa_ml import config, data, pipeline, service, store, templates as tpl


def _yaml(tid: str, title: str) -> str:
    text = (config.TEMPLATES_DIR / "key_rate.yaml").read_text(encoding="utf-8")
    return text.replace("id: key_rate", f"id: {tid}", 1).replace("title: Ключевая ставка и стоимость денег", f"title: {title}", 1)


def _fake(monkeypatch, routes: list[str], tid: str, title: str):
    """Роутер отвечает классами по очереди; просьба об изменении — черновик шаблона."""
    routes = list(routes)

    def ask(name, **k):
        if name == "chat_router":
            return {"class": routes.pop(0)}, {}
        if name == "chat_change":
            return {"ops": [{"op": "add_template", "request": k["message"]}]}, {}
        if name == "draft_template":
            return {"yaml": _yaml(tid, title), "explanation": ""}, {}
        if name == "chat_answer":
            return {"answer": "Ставка не менялась.", "claims": []}, {"model": "m"}
        raise AssertionError(name)
    monkeypatch.setattr(pipeline, "ask", ask)


def test_cancel_with_negation_rejects_draft(monkeypatch):
    _fake(monkeypatch, ["change", "confirm"], "test_cancel_tpl", "Тест отмены")
    uid, p = data.demo_companies()[0], store.profile("drafts-cancel")
    first = service.chat(uid, p, "сделай шаблон про отмену")
    assert "Тест отмены" in first["content"] and "применить" in first["content"]
    out = service.chat(uid, p, "отмена, не надо")          # роутер ошибся и сказал confirm — код видит отказ
    assert out["content"].startswith("Отменено") and "test_cancel_tpl" not in tpl.load_all()
    assert store.pending_draft(p.profile_id) is None


def test_ok_after_another_question_does_not_apply_stale_draft(monkeypatch):
    _fake(monkeypatch, ["change", "question", "confirm", "confirm"], "test_stale_tpl", "Тест старого черновика")
    uid, p = data.demo_companies()[0], store.profile("drafts-stale")
    service.chat(uid, p, "сделай шаблон про старый черновик")
    service.chat(uid, p, "что со ставкой?")
    out = service.chat(uid, p, "ок")
    assert "test_stale_tpl" not in tpl.load_all() and "ждёт подтверждения" in out["content"]
    out = service.chat(uid, p, "применить")                 # после повторного показа — применяется
    assert out.get("applied") and "test_stale_tpl" in tpl.load_all()


def test_new_draft_supersedes_previous(monkeypatch):
    _fake(monkeypatch, ["change"], "test_first_tpl", "Первый")
    uid, p = data.demo_companies()[0], store.profile("drafts-supersede")
    service.chat(uid, p, "шаблон раз")
    first = store.pending_draft(p.profile_id)
    _fake(monkeypatch, ["change"], "test_second_tpl", "Второй")
    service.chat(uid, p, "шаблон два")
    assert store.draft(first["draft_id"])["status"] == "superseded"
    assert "Второй" in store.pending_draft(p.profile_id)["yaml"]


def test_settings_and_help_are_answered_without_model(monkeypatch):
    calls = []

    def ask(name, **k):
        calls.append(name)
        return {"class": "settings" if len(calls) == 1 else "help"}, {}
    monkeypatch.setattr(pipeline, "ask", ask)
    uid = data.demo_companies()[0]
    p = store.profile("drafts-settings")
    p = service.apply_ops(p, [{"op": "mute", "template": "key_rate"}, {"op": "min_level", "value": "high"}])[0]
    text = service.chat(uid, p, "какие у меня настройки?")["content"]
    assert "Скрытые темы: «Ключевая ставка" in text and "только карточки высокого уровня" in text
    assert "что ты умеешь" not in text and "шаблон" in service.chat(uid, p, "что ты умеешь?")["content"]
    assert calls == ["chat_router", "chat_router"]
