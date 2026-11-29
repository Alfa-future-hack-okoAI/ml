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
