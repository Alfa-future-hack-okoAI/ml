"""Свои шаблоны и признаки одной компании не видны и не перезаписываются из другой (прогон сайта 28.11)."""
import pytest

from alfa_ml import config, data, features, pipeline, service, store, templates as tpl


def _yaml(tid: str, title: str) -> str:
    text = (config.TEMPLATES_DIR / "key_rate.yaml").read_text(encoding="utf-8")
    return text.replace("id: key_rate", f"id: {tid}", 1).replace("title: Ключевая ставка и стоимость денег", f"title: {title}", 1)


def test_same_template_id_in_other_company_gets_new_id(monkeypatch):
    a, b = data.demo_companies()[:2]
    tpl.save(_yaml("tenant_tpl", "Шаблон A"), author="user:a", scope=[a])
    with pytest.raises(ValueError, match="другой компании"):
        tpl.save(_yaml("tenant_tpl", "Шаблон B"), author="user:b", scope=[b])
    monkeypatch.setattr(pipeline, "ask", lambda name, **k: ({"yaml": _yaml("tenant_tpl", "Шаблон B")}, {}))
    d = service.make_draft("template", "шаблон", b, "b")
    assert d["status"] == "pending" and "id: tenant_tpl_2" in d["yaml"]
    service.apply_draft(d["draft_id"])
    assert tpl.load_all()["tenant_tpl"].title == "Шаблон A" and tpl.load_all()["tenant_tpl_2"].scope == [b]


def test_other_company_template_is_not_visible(monkeypatch):
    a, b = data.demo_companies()[:2]
    tpl.save(_yaml("tenant_hidden", "Чужой шаблон"), author="user:a", scope=[a])
    seen = {}

    def ask(name, **k):
        if name == "chat_router":
            return {"class": "preference"}, {}
        seen["templates"] = {t.id for t in k["templates"]}
        return {"ops": [{"op": "mute", "template": "tenant_hidden"}]}, {}
    monkeypatch.setattr(pipeline, "ask", ask)
    out = service.chat(b, store.profile("tenant-b"), "скрой чужой шаблон")
    assert "tenant_hidden" not in seen["templates"] and "key_rate" in seen["templates"]
    assert "среди ваших тем нет" in out["content"]
    assert "tenant_hidden" not in tpl.visible(store.company_keys(b)) and "tenant_hidden" in tpl.visible(store.company_keys(a))


def test_feature_of_other_company_is_not_overwritten():
    a, b = data.demo_companies()[:2]
    ft = features.Feature(name="tenant_feat", title="Признак", expr="1", text="{{ value }}", author="user:a", scope=[a])
    features.save(ft)
    with pytest.raises(ValueError, match="другой компании"):
        features.save(ft.model_copy(update={"author": "user:b", "scope": [b]}))
    assert "tenant_feat" not in {f.name for f in features.visible(store.company_keys(b))}
