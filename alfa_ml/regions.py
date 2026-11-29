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
_MONTHS = "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря"
_PROVIDER = r"(?:ТАСС|ИНТЕРФАКС|РИА(?:\s+НОВОСТИ)?|РБК|INTERFAX|REUTERS)"
_PROVIDER_SUFFIX = rf"(?:/{_PROVIDER}/\.?|[,–—-]\s*{_PROVIDER}\.?|{_PROVIDER}\.?)"
_PLACE = r"(?P<place>[а-яё][а-яё-]*(?:\s+[а-яё][а-яё-]*)?)"
_DATELINE_FULL = re.compile(
    rf"^\s*(?:г(?:ород)?\.?\s+)?{_PLACE}(?:\s*\.\s*(?:{_PROVIDER_SUFFIX})?|"
    rf"\s*,\s*(?:\d{{1,2}}\s+(?:{_MONTHS})(?:\s+\d{{4}})?|\d{{1,2}}[./-]\d{{1,2}}(?:[./-]\d{{2,4}})?)"
    rf"\.?\s*(?:{_PROVIDER_SUFFIX})?)?\s*$", re.I)
_DATELINE_PREFIX = re.compile(
    rf"^\s*(?:г(?:ород)?\.?\s+)?{_PLACE}(?:\s*\.\s*(?:{_PROVIDER_SUFFIX})?|"
    rf"\s*,\s*(?:\d{{1,2}}\s+(?:{_MONTHS})(?:\s+\d{{4}})?|\d{{1,2}}[./-]\d{{1,2}}(?:[./-]\d{{2,4}})?)"
    rf"\.?\s*(?:{_PROVIDER_SUFFIX})?)\s*", re.I)


def key(name: str | None) -> str | None:
    """«Свердловская область» → «свердловская», «г. Уфа» → «уфа», «Ханты-Мансийский АО - Югра» → «ханты-мансийский»."""
    if not name:
        return None
    s = _DROP.sub(" ", name.lower().replace("ё", "е")).strip(" .,;:!?")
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


def _region_variants(name: str) -> set[str]:
    """Основное название и распространённые алиасы одного региона."""
    k = key(name)
    if not k:
        return set()
    return {name, k, *(alias for alias, canonical in _ALIAS.items() if canonical == k)}


def _dateline_city(text: str) -> str | None:
    text = text.strip().replace("ё", "е")
    match = _DATELINE_FULL.match(text)
    if not match:
        return None
    place = match.group("place")
    has_location_marker = bool(re.search(r"\.|,\s*(?:\d{1,2}\s+(?:" + _MONTHS + r")|\d{1,2}[./-]\d{1,2})", text, re.I))
    has_city_prefix = bool(re.match(r"^г(?:ород)?\.?\s+", text, re.I))
    has_provider = bool(re.search(_PROVIDER, text, re.I))
    if " " in place and place != place.upper() and not (has_provider or has_city_prefix or re.search(r",\s*\d", text)):
        return None
    return key(place) if has_location_marker or has_city_prefix else None


def _dateline_prefix(text: str):
    match = _DATELINE_PREFIX.match(text.strip().replace("ё", "е"))
    if not match:
        return None
    place = match.group("place")
    if " " in place and place != place.upper() and not re.match(r"^г(?:ород)?\.?\s+", text, re.I):
        if not re.search(r",\s*\d", text) and not re.search(_PROVIDER, text, re.I):
            return None
    return match


def _strip_initial_dateline(text: str) -> tuple[str, str | None]:
    text = text.strip()
    if city := _dateline_city(text):
        return "", city
    match = _dateline_prefix(text)
    if match:
        return text[match.end():].strip(), key(match.group("place"))
    return text, None


def _article_context(a: ProcessedArticle) -> tuple[str, set[str]]:
    """Cleaned article text plus places found only in its leading dateline/prefix."""
    texts = [a.title, a.summary]
    sentences = [s.text.strip() for s in a.sentences]
    title_key = re.sub(r"[^а-яёa-z0-9]+", "", a.title.lower().replace("ё", "е"))
    while sentences and re.sub(r"[^а-яёa-z0-9]+", "", sentences[0].lower().replace("ё", "е")) == title_key:
        sentences.pop(0)                                       # splitter repeats the headline as the first sentence
    if sentences:
        texts.append(sentences[0])                             # only the first body sentence can be a dateline
        texts.extend(sentences[1:])
    body, places = [], set()
    for i, text in enumerate(texts):
        # title and summary are leading fields; among sentences only the first body sentence is eligible.
        if i <= 2:
            cleaned, place = _strip_initial_dateline(text)
        else:
            cleaned, place = text, None
        if place:
            places.add(place)
        body.append(cleaned)
    content = " ".join(body).lower().replace("ё", "е")
    content = re.sub(r"по москв\w*|мск\b", " ", content)
    return content, places


def _mentioned(name: str, body: str) -> bool:
    """Регион назван в тексте новости, а не только в строке места выпуска или во времени «по Москве»."""
    return any(re.search(rf"(?<![а-яёa-z0-9]){re.escape(_stem(variant))}", body) for variant in _region_variants(name))


def _dateline_only(name: str, places: set[str], mentioned: bool) -> bool:
    """Город назван только начальной строкой выпуска; позднее отдельное упоминание остаётся явным."""
    variants = {key(v) for v in _region_variants(name)}
    return bool(variants & places) and not mentioned


def _parent_from_dateline(name: str, places: set[str], cmap: dict[str, str], mentioned: bool) -> bool:
    """Не считаем родительский регион, который модель вывела только из города в строке выпуска."""
    k = key(name)
    if not k or mentioned:
        return False
    return any(cmap.get(city) == k for city in places)


def news_keys(a: ProcessedArticle) -> set[str]:
    """Ключи регионов новости вместе с регионами её городов."""
    out = set()
    cmap = city_region()
    body, dateline_places = _article_context(a)
    for r in a.regions:
        k = key(r)
        mentioned = bool(k and _mentioned(r, body))
        if (not k or (k in ("москва", "санкт-петербург") and not mentioned)
                or _dateline_only(r, dateline_places, mentioned)
                or _parent_from_dateline(r, dateline_places, cmap, mentioned)):
            continue
        out.add(k)
        if k in cmap:
            out.add(cmap[k])
    return out


def company_keys(c: dict) -> set[str]:
    return {k for k in (key(c.get("region")), key(c.get("city"))) if k}


def hit(a: ProcessedArticle, c: dict) -> bool:
    return bool(news_keys(a) & company_keys(c))
