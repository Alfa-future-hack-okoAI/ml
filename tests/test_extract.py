"""Число в таблице шаблона должно стоять в своей цитате: посчитанное в уме не проходит (tools/eval_extract.py)."""
from alfa_ml import pipeline


def test_number_must_be_in_quote():
    assert pipeline.number_in_quote(14, "сохранил ключевую ставку на уровне 14,0%")
    assert pipeline.number_in_quote(0.47, "подорожали на 0,47%")
    assert pipeline.number_in_quote(0, "ставку сохранили")                                   # «без изменений»
    assert pipeline.number_in_quote(-0.25, "ставка снижена на 25 базисных пунктов")          # б.п. → п.п.
    assert not pipeline.number_in_quote(0.083, "на 10,1 коп. ниже уровня закрытия")          # процент посчитан в уме
    assert not pipeline.number_in_quote(80, "почти в 1,8 раза")
    assert not pipeline.number_in_quote(5, None)
