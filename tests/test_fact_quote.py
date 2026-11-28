"""Факт, пересказ которого вторая модель не подтвердила, показывается своей дословной цитатой; факт без цитаты убирается."""
from datetime import datetime, timezone

from alfa_ml import data, llm, pipeline
from alfa_ml.contracts import Claim, CollectedNews


def test_quote_as_fact():
    c = Claim(text="24 ноября ЦБ опубликовал проект", kind="fact", source_ids=["n"], quote="ЦБ опубликовал проект",
              verified=True, grounded=False)
    assert pipeline.quote_as_fact(c) and c.text == "ЦБ опубликовал проект" and c.grounded is True
    assert not pipeline.quote_as_fact(Claim(text="x", kind="fact", source_ids=["n"], grounded=False))


def test_card_shows_quote_instead_of_wrong_paraphrase(monkeypatch):
    def no_model(*a, **k):
        raise llm.LLMError("нет ключа")
    monkeypatch.setattr(pipeline, "ask", no_model)
    news = CollectedNews(id="fq-1", source="manual", external_id="fq-1", title="ЦБ опубликовал проект ОНДКП",
                         content="Банк России опубликовал проект основных направлений денежно-кредитной политики.",
                         published_at=datetime.now(timezone.utc))
    a = pipeline.process_article(news)
    uid = data.demo_companies()[0]

    def ask(name, **ctx):
        if name == "card":
            n = ctx["news"][0]
            wrong = {"text": "24 ноября ЦБ опубликовал проект", "kind": "fact", "source_ids": [n.id], "quote": n.text}
            return {"what_happened": [wrong], "why_important": [], "consequences": [], "actions": [],
                    "bank_view": []}, {"model": "m", "cached": False}
        if name == "check":
            return {"verdicts": [{"i": i, "grounded": False, "reason": "дата не та"} for i in range(len(ctx["claims"]))]}, {"model": "m2"}
        return {"query": "ставка"}, {"model": "m"}

    monkeypatch.setattr(pipeline, "ask", ask)
    card = pipeline.build_card(a, uid)
    [f] = card.what_happened
    assert f.kind == "fact" and f.text == a.sentences[0].text and "24 ноября" not in f.text


def test_unconfirmed_bank_view_becomes_hypothesis():
    from types import SimpleNamespace
    ok = Claim(text="банк ждёт 14%", kind="bank", source_ids=["alfa:x"], quote="ждём 14%", verified=True, grounded=True)
    bad = Claim(text="банк ждёт снижения", kind="bank", source_ids=["alfa:x"], quote="ждём 14%", verified=True, grounded=False)
    card = SimpleNamespace(what_happened=[], why_important=[], consequences=[], actions=[], bank_view=[ok, bad], hypotheses=[])
    assert pipeline.fix_unconfirmed_facts(card)["bank"] == 1
    assert card.bank_view == [ok] and card.hypotheses == [bad] and bad.kind == "hypothesis" and bad.quote is None
