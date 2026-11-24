"""Косвенные последствия цепочкой (замечание жюри 3.1): каждое звено со своим источником, последнее — признак компании.
Разорванная цепочка — не вывод, а гипотеза."""
from datetime import datetime, timezone

from alfa_ml import data, llm, pipeline
from alfa_ml.contracts import ChainLink, Claim, CollectedNews


def _claim(*links):
    return Claim(text="вывод", kind="ai", source_ids=[], chain=[ChainLink(text=t, source_ids=ids) for t, ids in links])


def test_chain_problem():
    ok = _claim(("ставка не снижается", ["news:n:s1"]), ("у компании кредит", ["company:U_1:has_credit"]))
    assert pipeline.chain_problem(ok) is None
    assert pipeline.chain_problem(_claim(("одно звено", ["news:n:s1"]))) == "в цепочке одно звено — это не цепочка"
    assert "нет источника" in pipeline.chain_problem(_claim(("а", ["news:n:s1"]), ("б", [])))
    assert "признак компании" in pipeline.chain_problem(_claim(("а", ["news:n:s1"]), ("б", ["alfa:d:p1:s1"])))
    assert pipeline.chain_problem(Claim(text="прямое", kind="ai", source_ids=["news:n:s1"])) is None


def test_card_keeps_sound_chain_and_demotes_broken(monkeypatch):
    def no_model(*a, **k):
        raise llm.LLMError("нет ключа")
    monkeypatch.setattr(pipeline, "ask", no_model)
    news = CollectedNews(id="chain-1", source="manual", external_id="chain-1", title="ЦБ сохранил ключевую ставку 16%",
                         content="Банк России сохранил ключевую ставку на уровне 16% годовых. Регулятор указал на рост инфляции.",
                         published_at=datetime.now(timezone.utc))
    a = pipeline.process_article(news)
    uid = data.demo_companies()[0]

    def ask(name, **ctx):
        if name == "card":
            n, c = ctx["news"][0].id, ctx["company"][0].id
            good = {"text": "Обслуживание долга не подешевеет", "kind": "ai", "source_ids": [],
                    "chain": [{"text": "ЦБ сохранил ставку 16%", "source_ids": [n]},
                              {"text": "у компании есть кредитные продукты", "source_ids": [c]}]}
            broken = {"text": "Покупатели сократят заказы", "kind": "ai", "source_ids": [n],
                      "chain": [{"text": "ставка высокая", "source_ids": [n]}, {"text": "покупатели экономят", "source_ids": ["нет-такого"]}]}
            fact = {"text": "ЦБ сохранил ставку", "kind": "fact", "source_ids": [n], "quote": ctx["news"][0].text}
            return {"what_happened": [fact], "why_important": [], "consequences": [good, broken], "actions": [],
                    "bank_view": []}, {"model": "m", "cached": False}
        if name == "check":
            return {"verdicts": [{"i": i, "grounded": True} for i in range(len(ctx["claims"]))]}, {"model": "m2"}
        return {"query": "ставка"}, {"model": "m"}

    monkeypatch.setattr(pipeline, "ask", ask)
    card = pipeline.build_card(a, uid)
    [kept] = card.consequences
    assert kept.text == "Обслуживание долга не подешевеет" and len(kept.chain) == 2
    assert kept.chain[-1].source_ids[0].startswith("company:")
    assert set(kept.source_ids) == {i for link in kept.chain for i in link.source_ids}   # звенья — источники вывода
    assert all(i in card.sources for i in kept.source_ids)
    [h] = card.hypotheses
    assert h.text == "Покупатели сократят заказы" and h.chain[-1].source_ids == []
    assert any("цепочка" in x for t in card.trace if t.step == "check_quotes" for x in (t.detail.get("issues") or []))
