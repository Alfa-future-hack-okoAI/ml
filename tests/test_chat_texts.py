"""Ответы чата — по-русски, без внутренних id и имён операций; «Готово» — только про сделанное (прогон сайта 28.11)."""
import re

from alfa_ml import config, data, pipeline, service, store
from alfa_ml.contracts import Profile

INTERNAL = re.compile(r"\b(high|medium|low|weight|mute|unmute|focus|block_order|min_level|add_company_note|"
                      r"set_company_field|key_rate|Версия профиля)\b")


def test_failure_is_not_reported_as_done():
    text = service.result_text([], ["черновик шаблона не прошёл проверку"], "модель ошиблась")
    assert not text.startswith("Готово") and text.startswith("Не сделано")
    assert service.result_text(["тема скрыта"], ["вторая тема не найдена"]).count("Не сделано") == 1
    assert "настройки" in service.result_text([], [])          # пустой ответ — подсказка, что можно сделать


def test_profile_ops_are_described_in_russian(monkeypatch):
    monkeypatch.setattr(service.store, "save_profile", lambda p: p)
    p = Profile(profile_id="p", role="CFO", title="x")
    skipped = []
    q, done = service.apply_ops(p, [{"op": "min_level", "value": "high"}, {"op": "weight", "template": "key_rate", "value": 3},
                                    {"op": "mute", "template": "crypto"}, {"op": "unmute", "template": "key_rate"},
                                    {"op": "weight", "template": "key_rate", "value": "много"}], skipped)
    text = service.result_text(done, skipped)
    assert "только карточки высокого уровня" in text and "Ключевая ставка" in text
    assert "«crypto» среди ваших тем нет" in text and "не была скрыта" in text and "не понял" in text
    assert not INTERNAL.search(text), text


def test_draft_is_shown_before_confirmation():
    d = {"preview": {"title": "Санкции на ПО", "description": "Ограничения на зарубежное ПО",
                     "rules": [{"status": "high_risk", "level": "medium", "channel": "Зависимость от импорта",
                                "because": "Компания использует зарубежное ПО"}]}}
    text = service.draft_text(d)
    assert "Санкции на ПО" in text and "Зависимость от импорта" in text and "средний уровень" in text
    assert "применить" in text and "отмена" in text


def test_validator_error_is_explained_without_internals():
    e = "uses: признака «restriction_type» нет в реестре features/*.yaml"
    assert "features" not in service.draft_error_text(e) and "restriction_type" not in service.draft_error_text(e)


def test_locked_scalar_field_becomes_note_not_silently_dropped():
    uid = data.demo_companies()[0]
    skipped = []
    done = service.apply_company_ops(uid, [{"op": "set_company_field", "field": "group_revenue", "value": "600 млн ₽"}],
                                     by="test", skipped=skipped)
    assert len(done) == 1 and "сохранено как уточнение" in done[0] and not skipped
    assert any("600 млн" in str(o.get("value")) for o in store.overrides(uid) if o["name"] == "user_notes")


def test_template_source_is_labelled_by_title():
    from alfa_ml.contracts import Channel
    ch = Channel(template_id="key_rate", channel="Кредит", status="high_risk", level="medium", because="b",
                 source_ids=["template:key_rate:0"])
    [s] = pipeline._template_sentence(ch)
    assert s.doc.startswith("Шаблон «Ключевая ставка") and "key_rate" not in s.doc


def test_old_value_is_formatted():
    uid = data.demo_companies()[0]
    done = service.apply_company_ops(uid, [{"op": "set_company_field", "field": "revenue", "value": 6e8}], by="test")
    assert ".0," not in done[0] and "₽" in done[0]


def test_topic_word_can_be_muted_and_focus_removed(monkeypatch):
    from alfa_ml.contracts import Card, Claim
    monkeypatch.setattr(service.store, "save_profile", lambda p: p)
    p = Profile(profile_id="p", role="CFO", title="x", focus_topics=["ставка"])
    q, done = service.apply_ops(p, [{"op": "mute_topic", "topic": "Крипт"}, {"op": "unfocus", "topic": "Ставка"}])
    assert q.muted_topics == ["Крипт"] and q.focus_topics == [] and len(done) == 2
    card = Card.model_construct(event_id="e", status="opportunity", level="high", score=1.0, channels=[], event_table=[], factors=[],
                                what_happened=[Claim.model_construct(text="Биржа запустила криптовалютные фьючерсы")],
                                why_important=[], consequences=[])
    assert service.view(card, q) is None
    assert service.view(card, p.model_copy(update={"focus_topics": []})) is not None


def test_high_risk_label_and_filter_follow_level():
    """Прогон 28.11: «Высокий риск» стоял на 56% карточек, в том числе низкого уровня. Метка «Высокий риск» —
    только при высоком уровне, и фильтр «только высокий» её пропускает, а риск среднего уровня — нет."""
    from alfa_ml.contracts import Card
    p = Profile(profile_id="p", role="CFO", title="x", min_level="high")
    mk = lambda status, level: Card.model_construct(event_id="e", status=status, level=level, score=1.0, channels=[],
                                                   event_table=[], factors=[], what_happened=[], why_important=[],
                                                   consequences=[])
    assert service.view(mk("high_risk", "high"), p) is not None
    assert service.view(mk("high_risk", "medium"), p) is None
    assert service.status_label("high_risk", "high") == "Высокий риск"
    assert service.status_label("high_risk", "medium") == service.status_label("high_risk", "low") == "Риск"
    assert service.status_label("opportunity", "low") == "Возможность"


def test_key_rate_hold_is_low_risk_and_fuel_needs_price_up():
    """Пауза ЦБ — риск низкого уровня, а не среднего; маржа топливной торговли — только при росте цены и не о СПГ."""
    from alfa_ml import templates as tpl
    t = tpl.load_all()
    ev = lambda tid, company, table: [(r.status, r.level) for r in t[tid].rules
                                      if tpl.evaluate(r.when, company, table, {k: tpl.evaluate(e, company, table, {}, {})
                                                                               for k, e in t[tid].calculations.items()}, {})]
    credit = {"has_credit": True, "has_leasing": True, "has_deposit": False, "okved_section": "G"}
    assert ev("key_rate", credit, {"direction": "hold", "signal": "neutral"}) == [("high_risk", "low")]
    assert ("high_risk", "medium") in ev("key_rate", credit, {"direction": "up", "signal": "tighter"})
    fuel = {"okved_section": "G", "okved_name": "Торговля оптовая топливом", "suppliers": {}}
    assert ev("commodities", fuel, {"commodity": "нефть", "price_move": "up"}) == [("high_risk", "medium")]
    assert ev("commodities", fuel, {"commodity": "нефть", "price_move": "unknown"}) == []
    assert ev("commodities", fuel, {"commodity": "сжиженный газ", "price_move": "up"}) == []


def _old_rule_card(card_id):
    from datetime import datetime, timezone
    from alfa_ml.contracts import Card, Channel
    old = Channel(template_id="key_rate", channel="Стоимость заёмных средств", status="high_risk", level="high", because="b",
                  source_ids=["template:key_rate@v1:rule:0"])
    other = Channel(template_id="fx_trade", channel="Импорт", status="opportunity", level="low", because="b",
                    source_ids=["template:fx_trade@v3:rule:1"])
    channels = [old, other]
    return Card(card_id=card_id, event_id=card_id, company_id="U", status="high_risk", level="high", score=1,
                what_happened=[], why_important=[], consequences=[], actions=[], bank_view=[], factors=[], trace=[],
                channels=channels, sources={s.id: s for ch in channels for s in pipeline._template_sentence(ch)},
                disclaimer="", created_at=datetime.now(timezone.utc))


def test_old_cards_get_status_of_new_rule_version(monkeypatch):
    from alfa_ml.contracts import Channel, ProcessedArticle, TemplateHit

    card = _old_rule_card("migration-status")
    service.store.save_card(card, card.created_at)
    service.store.save_role_view(card.card_id, card.version, "CEO", {"forYou": []})
    fresh = Channel(template_id="key_rate", channel="Стоимость заёмных средств", status="high_risk", level="medium",
                    because="b", source_ids=[f"template:key_rate@v{service.tpl.load_all()['key_rate'].version}:rule:1"])
    monkeypatch.setattr(service.store, "all_cards", lambda: [service.store.card(card.card_id)])
    article = ProcessedArticle(news_id=card.event_id, event_id=card.event_id, title="test", url=None,
                               published_at=card.created_at, source="test", summary="test", importance=1,
                               templates=[TemplateHit(template_id="key_rate", template_version=1, confidence=1.0)])
    monkeypatch.setattr(service.store, "article", lambda e: article)
    monkeypatch.setattr(service.data, "context", lambda cid: ({}, {}, []))
    monkeypatch.setattr(service.data, "context_version", lambda cid: None)
    monkeypatch.setattr(service.pl, "channels", lambda a, cid, c: [fresh])
    from alfa_ml.contracts import Factor, Match
    monkeypatch.setattr(service.pl.reliability, "tier", lambda *a: {"title": "test", "weight": 1.0})
    monkeypatch.setattr(service.pl, "match", lambda a, cid, c: Match(
        event_id=card.event_id, company_id=cid, score=0.12,
        factors=[Factor(name="test", weight=0.218, why="test")]))
    assert service.refresh_rule_status() == 1
    c = service.store.card(card.card_id)
    assert c.score == 0.12 and [(f.name, f.weight) for f in c.factors] == [("test", 0.218)]
    assert service.store._db.execute("select score from cards where card_id=?", (card.card_id,)).fetchone()[0] == 0.12
    assert (c.status, c.level) == ("high_risk", "medium") and [ch.template_id for ch in c.channels] == ["fx_trade", "key_rate"]
    assert set(c.sources) == card.sources.keys() | set(fresh.source_ids)
    assert c.version == card.version + 1
    assert service.store.card_history(card.card_id) == [card]
    assert service.store.role_view(card.card_id, c.version, "CEO") == {"forYou": []}
    assert service.refresh_rule_status() == 0


def test_rule_migration_does_not_overwrite_a_rebuilt_card():
    card = _old_rule_card("migration-conflict")
    service.store.save_card(card, card.created_at)
    rebuilt = card.model_copy(update={"version": card.version + 1, "instruction": "новое уточнение"})
    service.store.save_card(rebuilt, card.created_at)
    assert not service.store.update_card_rules(card, card.model_copy(update={"level": "medium"}))
    assert service.store.card(card.card_id) == rebuilt


def test_question_without_card_gets_cards_on_its_topic(monkeypatch):
    from alfa_ml.contracts import Card, Claim
    mk = lambda i, text: Card.model_construct(card_id=i, what_happened=[Claim.model_construct(text=text)], why_important=[],
                                              consequences=[], actions=[], channels=[], sources={})
    cards = [mk("rate", "ЦБ сохранил ключевую ставку"), mk("fx", "Рубль укрепился к доллару"),
             mk("oil", "Нефть подешевела"), mk("tax", "Госдума приняла поправки в Налоговый кодекс: НДС вырастет")]
    monkeypatch.setattr(service.store, "cards", lambda company_id, hours: cards)
    got = [c.card_id for c in service.cards_for_question("u", "Что с налоговыми поправками?")]
    assert got[0] == "tax" and got[1:] == ["rate", "fx"]


def test_chat_answer_prompt_knows_today():
    p = pipeline.prompts()["chat_answer"]
    text = pipeline._env.from_string(p["user"]).render(message="что на этой неделе?", sources=[], history=None,
                                                         selected_news=None, today=service.today_text())
    assert f"СЕГОДНЯ: {service.today_text()}" in text


def test_role_view_keeps_hypothesis_mark():
    from alfa_ml import roles
    from alfa_ml.contracts import Card, Claim, Sentence
    s = lambda i: Sentence(id=i, kind="news", doc="n", text="t")
    card = Card.model_construct(what_happened=[Claim(text="факт", kind="fact", source_ids=["n1"])], why_important=[],
                                consequences=[], actions=[], bank_view=[],
                                hypotheses=[Claim(text="может вырасти спрос", kind="hypothesis", source_ids=["n2"])],
                                sources={"n1": s("n1"), "n2": s("n2")})
    out = roles._clean([{"text": "Спрос на ваши услуги вырастет", "source_ids": ["n2"]},
                        {"text": "Ставка по долгу не снизится", "source_ids": ["n1"]},
                        {"text": "Выручка может вырасти", "kind": "hypothesis", "source_ids": ["n1"]}], card, set())
    assert [c.kind for c in out] == ["hypothesis", "ai"]          # не больше двух, как и раньше
    assert out[0].text == "Гипотеза: спрос на ваши услуги вырастет"
    hedged = roles._clean([{"text": "Спрос может вырасти", "source_ids": ["n2"]}], card, set())
    assert hedged[0].kind == "hypothesis" and hedged[0].text == "Спрос может вырасти"


def test_unknown_buyer_industries_are_stated():
    from alfa_ml import features
    ft = next(f for f in features.load_all() if f.name == "buyers")
    v = {"total_rub": 3e8, "count": 40, "top1_share": 0.4, "known_share": 0.25, "sections": {"K": 0.2, "G": 0.05}}
    text = features._env.from_string(ft.text).render(v=v, r={"revenue_company": 1e9})
    assert "Для 75,0% суммы отрасль плательщика неизвестна" in text and "сказать нельзя" in text
    v["known_share"] = 0.8
    assert "неизвестна" not in features._env.from_string(ft.text).render(v=v, r={"revenue_company": 1e9})


def test_unmute_topic_matches_other_word_form(monkeypatch):
    monkeypatch.setattr(service.store, "save_profile", lambda p: p)
    p = Profile(profile_id="p", role="CFO", title="x", muted_topics=["крипт"])
    q, done = service.apply_ops(p, [{"op": "unmute_topic", "topic": "криптовалюта"}])
    assert q.muted_topics == [] and len(done) == 1
    q, done = service.apply_ops(p, [{"op": "unmute_topic", "topic": "кр"}])
    assert q.muted_topics == ["крипт"] and not done
