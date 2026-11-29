"""Совпадение региона новости с регионом компании — без LLM.

Модель пишет в regions новости и регионы, и города («Уфа», «Подмосковье», «ХМАО»), а у компании регион записан по
справочнику («Башкортостан (Республика)») и отдельно город («г. Уфа»). Точное сравнение строк не находило ни одной
новости для 17 компаний из 84 (held-out 29.11). Теперь сравниваются ключи: регион без «область», «край», «республика»,
город без «г.», плюс город новости переводится в регион по самой таблице компаний (где зарегистрированы компании
с этим городом), так что новость об Уфе касается и компаний Башкортостана.

Строка места выпуска («Москва.» отдельным предложением у Интерфакса) и время «по Москве» регионом не считаются:
из 153 новостей с регионом «Москва» 127 получили его только так, и правило «новость о регионе компании» срабатывало
у каждой московской компании почти на любую новость.
"""
import re
from collections import Counter
from functools import lru_cache

from alfa_ml.contracts import ProcessedArticle

_DROP = re.compile(r"\([^)]*\)|\b(?:г|гор)\.\s*|\b(?:республика|область|край|автономный|округ|народная)\b", re.I)
# Другие названия того же региона в новостях → ключ региона в справочнике компаний
_ALIAS = {"петербург": "санкт-петербург", "питер": "санкт-петербург", "подмосковье": "московская",
          "хмао": "ханты-мансийский", "югра": "ханты-мансийский", "якутия": "саха", "чувашия": "чувашская",
          "башкирия": "башкортостан", "удмуртия": "удмуртская", "кабардино-балкария": "кабардино-балкарская",
          "северная осетия": "северная осетия-алания", "днр": "донецкая", "лнр": "луганская",
          "янао": "ямало-ненецкий", "ямал": "ямало-ненецкий", "кузбасс": "кемеровская", "чукотка": "чукотский",
          "камчатка": "камчатский", "сахалин": "сахалинская", "приморье": "приморский", "ставрополье": "ставропольский",
          "кубань": "краснодарский", "татарстан": "татарстан", "мордовия": "мордовия"}
_DATELINE = re.compile(r"^[А-ЯЁ][а-яё\-]+(?:[ -][А-ЯЁа-яё\-]+)?\.$")    # «Москва.», «Санкт-Петербург.»


def key(name: str | None) -> str | None:
    """«Свердловская область» → «свердловская», «г. Уфа» → «уфа», «Ханты-Мансийский АО - Югра» → «ханты-мансийский»."""
    if not name:
        return None
    s = _DROP.sub(" ", name.lower().replace("ё", "е"))
    s = re.split(r"\s+-\s+|\s*—\s*", s)[0]            # «… округ - Югра»
    s = re.sub(r"-чувашия$", "", re.sub(r"\s+", " ", s).strip(" -")).strip(" -")
    return _ALIAS.get(s, s) or None


@lru_cache(maxsize=1)
def city_region() -> dict[str, str]:
    """Ключ города → ключ региона: в каком регионе зарегистрировано больше всего компаний с этим городом.
    Нет таблицы компаний — пусто, сравниваются только сами ключи."""
    try:
        from alfa_ml import data
        d = data.companies()[["CITY", "REGION"]].dropna()
    except Exception:
        return {}
    votes: dict[str, Counter] = {}
    for city, region in d.itertuples(index=False):
        if str(city).lower().startswith("г."):
            votes.setdefault(key(city), Counter())[key(region)] += 1
    return {c: v.most_common(1)[0][0] for c, v in votes.items() if c}


def _stem(name: str) -> str:
    """Первые 5 букв; у коротких названий — без последней буквы, чтобы «Уфа» находилась и в «в Уфе»."""
    n = name.lower().replace("ё", "е").strip()
    return n[:5] if len(n) > 5 else n[:-1] if len(n) > 3 else n[:2] if len(n) == 3 else n


def _mentioned(name: str, a: ProcessedArticle) -> bool:
    """Регион назван в тексте новости, а не только в строке места выпуска или во времени «по Москве»."""
    stem = _stem(name)
    texts = [a.title, a.summary] + [s.text for s in a.sentences if not _DATELINE.match(s.text.strip())]
    body = re.sub(r"по москв\w*|мск\b", " ", " ".join(texts).lower().replace("ё", "е"))
    return stem in body


def _dateline_only(name: str, a: ProcessedArticle) -> bool:
    """Город назван только строкой места выпуска («Уфа.» в начале новости на другую тему). Регион, которого нет
    ни в тексте, ни в строке выпуска (модель вывела его по смыслу), остаётся."""
    stem = _stem(name)
    lines = [s.text.strip().lower().replace("ё", "е") for s in a.sentences if _DATELINE.match(s.text.strip())]
    return any(stem in line for line in lines) and not _mentioned(name, a)


def news_keys(a: ProcessedArticle) -> set[str]:
    """Ключи регионов новости вместе с регионами её городов."""
    out = set()
    cmap = city_region()
    for r in a.regions:
        k = key(r)
        if not k or (k in ("москва", "санкт-петербург") and not _mentioned(r, a)) or _dateline_only(r, a):
            continue
        out.add(k)
        if k in cmap:
            out.add(cmap[k])
    return out


def company_keys(c: dict) -> set[str]:
    return {k for k in (key(c.get("region")), key(c.get("city"))) if k}


def hit(a: ProcessedArticle, c: dict) -> bool:
    return bool(news_keys(a) & company_keys(c))
