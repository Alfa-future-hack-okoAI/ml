"""«Позже вышло»: итог события из более поздней новости того же шаблона и предмета; служебные слова в тексте карточки."""
from datetime import datetime, timedelta, timezone

from alfa_ml import pipeline as pl
from alfa_ml import store
from alfa_ml.contracts import ProcessedArticle, Sentence, TableValue, TemplateHit

T0 = datetime(2026, 10, 14, 9, tzinfo=timezone.utc)


def _art(nid, title, at, commodity, move="up", importance=4, modality="data"):
    sents = [Sentence(id=f"news:{nid}:s{i}", kind="news", doc=title, text=t)
             for i, t in enumerate([title, "Москва.", f"Подробности: {title.lower()} — по данным биржевых торгов за неделю."])]
    return ProcessedArticle(news_id=nid, event_id=nid, title=title, url=None, published_at=at, source="interfax.ru",
                            summary=title, importance=importance, modality=modality, sentences=sents,
                            templates=[TemplateHit(template_id="commodities", template_version=5, confidence=0.9,
                                                   table=[TableValue(name="commodity", value=commodity),
                                                          TableValue(name="price_move", value=move)])])


def test_later_news_takes_same_commodity_and_skips_other(monkeypatch):
    a = _art("a", "Котировки пшеницы на бирже растут", T0, "пшеница")
    same = _art("b", "Пшеница подорожала до максимума года", T0 + timedelta(days=5), "пшеница")
    other = _art("c", "Нефть Brent подорожала до $90", T0 + timedelta(days=6), "нефть")
    early = _art("d", "Пшеница дешевела в сентябре", T0 - timedelta(days=5), "пшеница", move="down")
    monkeypatch.setattr(store, "articles", lambda **kw: [a, same, other, early])
    got = [x.news_id for x, _ in pl.later_candidates(a, T0 + timedelta(days=10))]
    assert got == ["b"]                       # не другое сырьё и не новость раньше исходной
    later = pl.later_news(a, T0 + timedelta(days=10))
    assert [s.text for s in later][0] == same.title and all(s.text != "Москва." for s in later)


def test_jargon_is_caught():
    assert pl.JARGON.search("канал high_risk с уровнем medium")
    assert pl.JARGON.search("по шаблону T1")
    assert not pl.JARGON.search("Рост ставки повышает стоимость кредита")


def _demand(nid, title, at, entities=()):
    sents = [Sentence(id=f"news:{nid}:s{i}", kind="news", doc=title, text=t)
             for i, t in enumerate([title, f"Подробности: {title.lower()} — по итогам месяца, отраслевые данные."])]
    return ProcessedArticle(news_id=nid, event_id=nid, title=title, url=None, published_at=at, source="interfax.ru",
                            summary=title, importance=4, modality="data", sentences=sents, entities=list(entities),
                            templates=[TemplateHit(template_id="demand", template_version=1, confidence=0.9,
                                                   table=[TableValue(name="demand_move", value="up"),
                                                          TableValue(name="inflation_move", value="unknown")])])


def test_later_news_needs_common_subject_not_just_template(monkeypatch):
    hotels = _demand("h", "Загрузка гостиниц Сочи выросла", T0)
    cars = _demand("e", "Продажи электромобилей выросли", T0 + timedelta(days=3))
    resort = _demand("r", "Турпоток в Сочи вырос, гостиницы заполнены", T0 + timedelta(days=4))
    monkeypatch.setattr(store, "articles", lambda **kw: [hotels, cars, resort])
    got = [x.news_id for x, _ in pl.later_candidates(hotels, T0 + timedelta(days=10))]
    assert got == ["r"]


def test_later_news_keeps_shared_participant(monkeypatch):
    a = _demand("p1", "Банк России отметил рост деловой активности", T0, entities=["Банк России"])
    b = _demand("p2", "ЦБ: потребительская активность ускорилась", T0 + timedelta(days=5), entities=["Банк России"])
    monkeypatch.setattr(store, "articles", lambda **kw: [a, b])
    assert [x.news_id for x, _ in pl.later_candidates(a, T0 + timedelta(days=10))] == ["p2"]


def test_later_news_needs_a_shared_topic_beyond_actor_and_boilerplate(monkeypatch):
    boilerplate = "По итогам отчетного периода ведомство представило статистические данные о динамике показателей " * 6
    industrial = _demand("ind", "Росстат: промышленное производство выросло в октябре", T0, ["Росстат"])
    retail = _demand("ret", "Росстат: оборот розницы вырос в октябре", T0 + timedelta(days=3), ["Росстат"])
    industrial.summary = boilerplate
    retail.summary = boilerplate
    relevant = _demand("ind2", "Росстат: промышленное производство ускорило рост", T0 + timedelta(days=5), ["Росстат"])

    monkeypatch.setattr(store, "articles", lambda **kw: [industrial, retail, relevant])
    got = [x.news_id for x, _ in pl.later_candidates(industrial, T0 + timedelta(days=10))]
    assert "ret" not in got
    assert "ind2" in got
