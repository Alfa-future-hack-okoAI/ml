from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from alfa_ml import config, llm, pipeline, roles, store
from alfa_ml.contracts import Card, Claim, Profile, Sentence


@pytest.fixture
def saved_brief(monkeypatch):
    source = Sentence(id="news:retry:s1", kind="news", doc="test", text="Ставка сохранена на уровне 14%.")
    card = Card(card_id="retry_" + uuid4().hex, event_id="e", company_id="CI_WHOLESALE",
                status="high_risk", level="low", score=0.5,
                what_happened=[Claim(text="Ставка 14%", kind="fact", source_ids=[source.id])],
                why_important=[], consequences=[], actions=[], bank_view=[], channels=[], factors=[],
                sources={source.id: source}, company_features=[], disclaimer="", trace=[],
                created_at=datetime.now(timezone.utc))
    profile = Profile(profile_id="review:" + uuid4().hex, role="CFO", title="Финансовый директор")
    view = {"role": profile.role, "title": profile.title,
            "forYou": [{"text": "Долг не подешевеет", "source_ids": [source.id]}], "actions": [],
            "brief": {"whatHappened": "Ставка сохранена", "summary": "Долг не подешевеет",
                      "action": "Проверьте договор"}}
    store.save_role_view(card.card_id, card.version, profile.role, view)
    monkeypatch.setattr(config, "LLM_MODE", "live")
    pending = []

    class Thread:
        def __init__(self, target, daemon):
            pending.append(target)

        def start(self):
            pass

    monkeypatch.setattr(roles.threading, "Thread", Thread)
    return card, profile, view, pending


def test_failed_upgrade_preserves_brief_and_retries_after_saved_cooldown(saved_brief, monkeypatch):
    card, profile, old, pending = saved_brief
    snapshot = deepcopy(old)
    calls = []

    def unavailable(name, **kwargs):
        calls.append(name)
        raise llm.LLMError("provider unavailable")

    monkeypatch.setattr(pipeline, "ask", unavailable)
    roles.prepare_async([card], profile)
    # A concurrent refresh must not schedule the same work twice.
    roles.prepare_async([card], profile)
    assert len(pending) == 1
    pending.pop()()
    failed = roles.get(card, profile)
    assert failed["brief"] == snapshot["brief"]
    assert failed["forYou"] == snapshot["forYou"]
    assert failed["brief_retry_after"] > roles.time.time()
    roles.prepare_async([card], profile)
    assert not pending and calls == ["card_brief"]

    monkeypatch.setattr(roles.time, "time", lambda: failed["brief_retry_after"] + 1)

    def available(name, **kwargs):
        calls.append(name)
        return {"insight": "Стоимость долга компании пока не снизится"}, {}

    monkeypatch.setattr(pipeline, "ask", available)
    roles.prepare_async([card], profile)
    pending.pop()()
    recovered = roles.get(card, profile)
    assert recovered["brief"] == {**snapshot["brief"], "insight": "Стоимость долга компании пока не снизится"}
    assert "brief_retry_after" not in recovered
    assert recovered["brief_version"] == roles.BRIEF_VERSION
    roles.prepare_async([card], profile)
    assert not pending and calls == ["card_brief", "card_brief"]
    assert old == snapshot


@pytest.mark.parametrize("insight", ["", "Компания заплатит 999 рублей"])
def test_missing_or_rejected_insight_does_not_regenerate_on_every_refresh(saved_brief, monkeypatch, insight):
    card, profile, old, pending = saved_brief
    calls = []

    def answer(name, **kwargs):
        calls.append(name)
        return {"insight": insight, "whatHappened": "Ставка сохранена"}, {}

    monkeypatch.setattr(pipeline, "ask", answer)
    roles.prepare_async([card], profile)
    pending.pop()()
    for _ in range(3):
        roles.prepare_async([card], profile)
    assert not pending and calls == ["card_brief"]
    assert roles.get(card, profile)["brief"] == old["brief"]


def test_new_role_view_can_retry_its_failed_brief_without_rebuilding_the_role(saved_brief, monkeypatch):
    card, profile, old, pending = saved_brief
    card = card.model_copy(update={"card_id": "new_" + uuid4().hex})
    calls = []

    def answer(name, **kwargs):
        calls.append(name)
        if name == "role_view":
            return {"for_you": old["forYou"], "actions": []}, {"model": "test"}
        raise llm.LLMError("provider unavailable")

    monkeypatch.setattr(pipeline, "ask", answer)
    roles.prepare_async([card], profile)
    pending.pop()()
    failed = roles.get(card, profile)
    assert failed["brief"] is None
    assert failed["forYou"]
    roles.prepare_async([card], profile)
    assert not pending
    monkeypatch.setattr(roles.time, "time", lambda: failed["brief_retry_after"] + 1)

    def brief_answer(name, **kwargs):
        calls.append(name)
        assert name == "card_brief"
        return {"insight": "Кредит компании пока останется дорогим"}, {}

    monkeypatch.setattr(pipeline, "ask", brief_answer)
    roles.prepare_async([card], profile)
    pending.pop()()
    assert roles.get(card, profile)["brief"]["insight"]
    assert calls == ["role_view", "card_brief", "card_brief"]
