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
    assert "test_stale_tpl" not in tpl.load_all() and "подтверждения всё ещё ждёт черновик шаблона «Тест" in out["content"]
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


def _change(monkeypatch, routes, ops, yaml_text=None, seen=None):
    routes = list(routes)

    def ask(name, **k):
        if name == "chat_router":
            return {"class": routes.pop(0)}, {}
        if name == "chat_change":
            if seen is not None:
                seen["own"] = {t.id for t in k["own_templates"]}
            return {"ops": ops}, {}
        if name == "draft_template":
            if seen is not None:
                seen["current"] = k.get("current")
            return {"yaml": yaml_text, "explanation": ""}, {}
        raise AssertionError(name)
    monkeypatch.setattr(pipeline, "ask", ask)


def test_own_template_is_edited_in_place_and_deleted(monkeypatch):
    uid, p = data.demo_companies()[0], store.profile("drafts-edit")
    tpl.save(_yaml("test_edit_tpl", "До правки"), author=f"user:{p.profile_id}", scope=[uid])
    seen = {}
    # модель сменила id — правка всё равно остаётся тем же шаблоном
    _change(monkeypatch, ["change", "confirm"], [{"op": "edit_template", "template": "test_edit_tpl", "request": "переименуй"}],
            _yaml("renamed_by_model", "После правки"), seen)
    out = service.chat(uid, p, "переименуй мой шаблон")
    assert "test_edit_tpl" in seen["own"] and "До правки" in seen["current"] and "изменённый шаблон «После правки»" in out["content"]
    out = service.chat(uid, p, "применить")
    t = tpl.load_all()["test_edit_tpl"]
    assert t.title == "После правки" and t.version >= 2 and "renamed_by_model" not in tpl.load_all()
    _change(monkeypatch, ["change", "confirm"], [{"op": "delete_template", "template": "test_edit_tpl"}])
    out = service.chat(uid, p, "удали мой шаблон")
    assert "удалить шаблон «После правки»" in out["content"] and "test_edit_tpl" in tpl.load_all()
    out = service.chat(uid, p, "применить")
    assert out["content"].startswith("Готово: шаблон «После правки» удалён") and "test_edit_tpl" not in tpl.load_all()


def test_team_template_cannot_be_deleted_or_edited(monkeypatch):
    uid, p = data.demo_companies()[0], store.profile("drafts-team")
    _change(monkeypatch, ["change", "change"], [{"op": "delete_template", "template": "key_rate"}])
    out = service.chat(uid, p, "удали шаблон про ставку")
    assert out["content"].startswith("Не сделано") and store.pending_draft(p.profile_id) is None
    _change(monkeypatch, ["change"], [{"op": "edit_template", "template": "key_rate", "request": "x"}])
    assert service.chat(uid, p, "поменяй шаблон про ставку")["content"].startswith("Не сделано")
    assert "key_rate" in tpl.load_all()


def test_own_feature_is_deleted_unless_a_template_uses_it():
    import pytest
    from alfa_ml import features
    uid = data.demo_companies()[0]
    features.save(features.Feature(name="test_del_feat", title="Удаляемый", expr="1", text="{{ value }}",
                                   author="user:x", scope=[uid]))
    features.save(features.Feature(name="test_used_feat", title="Нужный", expr="f.test_del_feat + 1", text="{{ value }}",
                                   author="user:x", scope=[uid]))
    d = service.make_delete_draft("feature", "test_del_feat", "Удаляемый", uid, "x")
    with pytest.raises(ValueError, match="«Нужный»"):
        service.apply_draft(d["draft_id"])
    d = service.make_delete_draft("feature", "test_used_feat", "Нужный", uid, "x")
    assert service.apply_draft(d["draft_id"])["applied"] == "delete_feature"
    assert "test_used_feat" not in features.names() and "test_del_feat" in features.names()
