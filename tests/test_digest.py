"""Дайджест-вход: отбор карточек, кеш, проверка чисел, возможности прошлых недель. Модель подменена."""
from alfa_ml import digest, store
from alfa_ml.contracts import Card, Claim, Profile, ProfileView


def _view(i, status, level, rank, text="Ставка 14% держит кредит дорогим"):
    c = Card.model_construct(card_id=f"c{i}", version=1, event_id=f"e{i}", status=status, level=level, channels=[],
                             what_happened=[Claim.model_construct(text=text, kind="fact", source_ids=[])],
                             why_important=[], consequences=[], actions=[], bank_view=[], sources={})
    return ProfileView.model_construct(card=c, rank=rank)


def _setup(monkeypatch, week, older=None, answer=None):
    calls = []
    monkeypatch.setattr(digest.service, "feed_views",
                        lambda cid, p, hours: week if hours == digest.WEEK_HOURS else week + (older or []))
    monkeypatch.setattr(digest.service, "_one_per_story", lambda vs: (vs, {}))
    monkeypatch.setattr(digest.store, "article", lambda e: None)
    monkeypatch.setattr(digest.roles, "get", lambda c, p: None)
    saved = {}
    monkeypatch.setattr(digest.store, "digest", saved.get)
    monkeypatch.setattr(digest.store, "save_digest", saved.__setitem__)

    def ask(name, **ctx):
        calls.append(ctx)
        return (answer(ctx) if callable(answer) else answer or {"risks": "Дорогой кредит", "opportunities": "Нет"}), {"model": "m"}
    monkeypatch.setattr(digest.pl, "ask", ask)
    return calls


P = Profile(profile_id="u:dg", role="CFO", title="Финансовый директор")


def test_strongest_by_level_then_rank_and_cached(monkeypatch):
    week = [_view(1, "high_risk", "low", 9), _view(2, "high_risk", "high", 1), _view(3, "opportunity", "medium", 5),
            _view(4, "high_risk", "medium", 3), _view(5, "high_risk", "medium", 7)]
    calls = _setup(monkeypatch, week)
    d = digest.build("U", P)
    ids = lambda side: [c["cardId"] for c in d[side]["cards"]]
    assert ids("risks") == ["c2", "c5", "c4"] and ids("opportunities") == ["c3"]
    assert d["risks"]["cards"][0]["statusLabel"] == "Высокий риск" and d["risks"]["cards"][1]["statusLabel"] == "Риск"
    assert d["risks"]["text"] == "Дорогой кредит" and not d["opportunities"]["fromEarlierWeeks"]
    assert digest.build("U", P) == d and len(calls) == 1          # тот же набор карточек — без нового вызова


def test_invented_number_is_retried_then_dropped(monkeypatch):
    calls = _setup(monkeypatch, [_view(1, "high_risk", "high", 1)],
                   answer={"risks": "Ставка 16% ударит по кредиту", "opportunities": "Заметных возможностей не найдено."})
    d = digest.build("U", P)
    assert len(calls) == 2 and "16" in calls[1]["error"]
    assert d["risks"]["text"] is None and d["opportunities"]["text"].startswith("Заметных")


def test_no_opportunities_this_week_uses_earlier_ones(monkeypatch):
    calls = _setup(monkeypatch, [_view(1, "high_risk", "high", 1)], older=[_view(9, "opportunity", "medium", 2)])
    d = digest.build("U", P)
    assert [c["cardId"] for c in d["opportunities"]["cards"]] == ["c9"] and d["opportunities"]["fromEarlierWeeks"]
    assert [c["id"] for c in calls[0]["earlier"]] == ["c9"] and calls[0]["opportunities"] == []


def test_no_cards_no_model_call(monkeypatch):
    calls = _setup(monkeypatch, [])
    d = digest.build("U", P)
    assert not calls and d["risks"]["text"].startswith("За неделю") and d["opportunities"]["cards"] == []


def test_digest_endpoint(monkeypatch):
    from fastapi.testclient import TestClient
    from alfa_ml import api, data
    monkeypatch.setattr(digest, "build", lambda cid, p: {"risks": {"text": "r", "cards": []}, "company": cid})
    r = TestClient(api.app).get("/v1/digest", params={"company_id": data.demo_companies()[0], "role": "CFO"})
    assert r.status_code == 200 and r.json()["risks"]["text"] == "r"


def test_concurrent_builds_call_model_once(monkeypatch):
    import threading
    import time
    week = [_view(1, "high_risk", "high", 1)]

    def slow(ctx):
        time.sleep(0.3)
        return {"risks": "Дорогой кредит", "opportunities": "Нет"}
    calls = _setup(monkeypatch, week, answer=slow)
    results = []
    threads = [threading.Thread(target=lambda: results.append(digest.build("U", P))) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(calls) == 1 and results[0] == results[1]


def test_cached_returns_only_ready_digest(monkeypatch):
    calls = _setup(monkeypatch, [_view(1, "high_risk", "high", 1)])
    assert digest.cached("U", P) is None and not calls
    d = digest.build("U", P)
    assert digest.cached("U", P) == d and len(calls) == 1


def test_cards_get_three_lines_from_the_role_brief_or_the_card(monkeypatch):
    with_brief, plain = _view(1, "high_risk", "high", 1).card, _view(2, "opportunity", "low", 1).card
    plain.actions = [type(plain.what_happened[0]).model_construct(text="Проверить договор", kind="ai", source_ids=[])]
    views = {"c1": {"forYou": [{"text": "Кредит дорожает"}], "actions": [{"text": "Длинное действие"}],
                    "brief": {"whatHappened": "ЦБ сохранил ставку", "action": "Проверьте дату пересмотра"}}}
    monkeypatch.setattr(digest.store, "card", {"c1": with_brief, "c2": plain}.get)
    monkeypatch.setattr(digest.roles, "get", lambda c, p: views.get(c.card_id))
    out = digest.with_lines({"risks": {"text": "r", "cards": [{"cardId": "c1"}, {"cardId": "gone"}]},
                             "opportunities": {"text": None, "cards": [{"cardId": "c2"}]}}, P)
    first, gone = out["risks"]["cards"]
    assert first == {"cardId": "c1", "revision": 1, "insight": "", "whatHappened": "ЦБ сохранил ставку",
                     "forCompany": "Кредит дорожает", "check": "Проверьте дату пересмотра"}
    assert gone == {"cardId": "gone"}
    assert out["opportunities"]["cards"][0]["check"] == "Проверить договор"
    assert out["opportunities"]["cards"][0]["whatHappened"] == "Ставка 14% держит кредит дорогим"
    assert digest.with_lines(None, P) is None
