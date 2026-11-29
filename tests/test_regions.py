from datetime import datetime, timezone

from alfa_ml import regions
from alfa_ml.contracts import ProcessedArticle, Sentence


def _art(regs, sents):
    return ProcessedArticle(news_id="n", event_id="e", title="Заголовок", url=None, source="interfax.ru", summary="Резюме",
                            importance=3, regions=regs, published_at=datetime(2026, 10, 23, tzinfo=timezone.utc),
                            sentences=[Sentence(id=f"news:n:s{i}", kind="news", doc="Заголовок", text=t) for i, t in enumerate(sents)])


def test_keys():
    assert regions.key("Башкортостан (Республика)") == regions.key("Башкирия") == "башкортостан"
    assert regions.key("Ханты-Мансийский автономный округ - Югра") == regions.key("ХМАО") == "ханты-мансийский"
    assert regions.key("Чувашская Республика-Чувашия") == "чувашская"
    assert regions.key("г. Уфа") == regions.key("Уфа") == "уфа"
    assert regions.key("Москва") != regions.key("Московская область")


def test_dateline_moscow_is_not_a_region():
    c = {"region": "Москва", "city": "г. Москва"}
    assert not regions.hit(_art(["Москва"], ["Москва.", "К 07:01 по Москве индекс МосБиржи вырос."]), c)
    assert regions.hit(_art(["Москва"], ["Москва.", "Власти Москвы снизили ставку аренды."]), c)


def test_city_of_company_matches():
    assert regions.hit(_art(["Сочи"], ["В Сочи открыли порт."]), {"region": "Краснодарский край", "city": "г. Сочи"})


def test_dateline_of_any_city_is_not_a_region():
    c = {"region": "Башкортостан (Республика)", "city": "г. Уфа"}
    assert not regions.hit(_art(["Уфа"], ["Уфа.", "Минфин разместил ОФЗ на 50 млрд рублей."]), c)
    assert regions.hit(_art(["Уфа"], ["Уфа.", "В Уфе открыли новый завод."]), c)
    assert regions.hit(_art(["Башкортостан"], ["Власти республики снизили налог."]), c)   # регион выведен по смыслу


def test_dateline_variants_do_not_match_city(monkeypatch):
    monkeypatch.setattr(regions, "city_region", lambda: {"уфа": "башкортостан"})
    company = {"region": "Башкортостан (Республика)", "city": "г. Уфа"}
    assert regions.key("УФА.") == regions.key("г. Уфа") == "уфа"
    for line in ("УФА.", "г. Уфа.", "г. Уфа", "УФА, 29 ноября. /ТАСС/",
                 "УФА, 29 ноября - РИА Новости.", "УФА, 29 ноября, РИА Новости."):
        assert not regions.hit(_art(["Уфа"], [line, "Минфин разместил ОФЗ на 50 млрд рублей."]), company)


def test_dateline_does_not_match_model_derived_parent_but_keeps_explicit_region(monkeypatch):
    monkeypatch.setattr(regions, "city_region", lambda: {"уфа": "башкортостан"})
    company = {"region": "Башкортостан (Республика)", "city": "г. Уфа"}
    assert not regions.hit(_art(["Башкортостан"], ["г. Уфа.", "Минфин разместил ОФЗ на 50 млрд рублей."]), company)
    assert regions.hit(_art(["Башкортостан"], ["г. Уфа.", "Власти Башкортостана снизили налог."]), company)
    assert regions.hit(_art(["Уфа"], ["УФА, 29 ноября. /ТАСС/", "В Уфе открыли новый завод."]), company)


def test_later_standalone_region_mentions_are_not_datelines(monkeypatch):
    monkeypatch.setattr(regions, "city_region", lambda: {"уфа": "башкортостан"})
    company = {"region": "Башкортостан (Республика)", "city": "г. Уфа"}
    assert regions.hit(_art(["Уфа"], ["Минфин разместил ОФЗ.", "Уфа."]), company)
    assert regions.hit(_art(["Башкортостан"], ["Минфин разместил ОФЗ.", "Башкортостан."]), company)


def test_dateline_city_does_not_match_inside_an_unrelated_word(monkeypatch):
    monkeypatch.setattr(regions, "city_region", lambda: {"уфа": "башкортостан"})
    company = {"region": "Башкортостан (Республика)", "city": "г. Уфа"}
    article = _art(["Уфа", "Башкортостан"], ["УФА.", "Производство суфле расширили."])

    assert not regions.hit(article, company)
