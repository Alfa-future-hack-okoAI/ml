"""Хранилище источников: текст режется на предложения со стабильными ID, по ID проверяются цитаты."""
import re
import threading
from datetime import datetime
from functools import lru_cache

import snowballstemmer
from rank_bm25 import BM25Okapi
from razdel import sentenize, tokenize

from alfa_ml import config
from alfa_ml.contracts import Sentence

_NORM = str.maketrans({"–": "-", "—": "-", "«": '"', "»": '"', "ё": "е", " ": " "})


def norm(text: str) -> str:
    """Нормализация для сравнения цитат: переносы слов, тире, кавычки, пробелы, регистр."""
    # Дефисы убираем с обеих сторон сравнения: перенос «ре-\nлиза» и «пресс-релиз» сравниваются одинаково.
    text = re.sub(r"-\s*\n\s*", "", text.translate(_NORM)).replace("-", "")
    return re.sub(r"\s+", " ", text).strip().lower()


def split(doc_prefix: str, kind: str, doc: str, text: str, **meta) -> list[Sentence]:
    """Режет текст на предложения; для многострочного текста считает номера строк."""
    out = []
    line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
    for n, s in enumerate(sentenize(text), start=1):
        body = s.text.strip()
        if len(body) < 3:
            continue
        line_start = sum(1 for p in line_starts if p <= s.start)
        line_end = sum(1 for p in line_starts if p <= s.stop - 1)
        out.append(Sentence(id=f"{doc_prefix}:s{n}", kind=kind, doc=doc, text=re.sub(r"\s+", " ", body),
                            char_start=s.start, char_end=s.stop, line_start=line_start, line_end=line_end, **meta))
    return out


# ── аналитика Альфа-Банка: дословный слой Tesseract (pNN.txt) ────────────────
_DISCLAIMER_RE = re.compile(r"Альфа-Банк, 20\d\d г\. Все права защищены.*", re.S)


_MONTHS = {m: i for i, m in enumerate(["января", "февраля", "марта", "апреля", "мая", "июня", "июля",
                                       "августа", "сентября", "октября", "ноября", "декабря"], start=1)}


_EN_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _doc_date(first_page: str, doc: str) -> datetime | None:
    """Дата отчёта. Порядок: дата в имени файла (14092026), месяц по-английски в имени (15Apr2021, Gold_digest_August26),
    первая дата на первой странице не позже сегодняшней. Раньше дата страницы шла первой — и «Бонд Бриф» от 14.09.2026
    получал 17.09.2031: так на странице записан срок погашения ОФЗ-26218."""
    m = re.search(r"(\d{2})(\d{2})(20\d\d)", doc)
    if m:
        return datetime(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    m = re.search(r"(\d{1,2})?(" + "|".join(_EN_MONTHS) + r")[a-z]*_?(\d{2,4})", doc.lower())
    if m:
        year = int(m.group(3)) + (2000 if len(m.group(3)) == 2 else 0)
        return datetime(year, _EN_MONTHS[m.group(2)], int(m.group(1) or 1))
    for m in re.finditer(r"(\d{1,2}) (" + "|".join(_MONTHS) + r") (20\d\d)", first_page):
        d = datetime(int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1)))
        if d <= datetime.now():
            return d
    m = re.search(r"(20\d\d)", doc)
    return datetime(int(m.group(1)), 1, 1) if m else None


_LAT2CYR = str.maketrans("ABCEHKMOPTXaceopxy", "АВСЕНКМОРТХасеорху")
_LOOKALIKE = re.compile(r"\b[ABCEHKMOPTXaceopxy]{1,3}\b")


def fix_lookalikes(text: str) -> str:
    """Tesseract rus+eng местами пишет русские «не», «на», «в» латиницей («He», «Ha», «B»).
    Токен только из латинских букв-двойников переводим в кириллицу, если вокруг кириллица."""
    def repl(m):
        around = text[max(0, m.start() - 12):m.end() + 12]
        return m.group(0).translate(_LAT2CYR) if len(re.findall("[а-яё]", around, re.I)) > 6 else m.group(0)
    return _LOOKALIKE.sub(repl, text)


@lru_cache(maxsize=1)
def alfa_sentences() -> tuple[Sentence, ...]:
    out = []
    for folder in sorted(p for p in config.ANALYTICS_DIR.iterdir() if p.is_dir()):
        pages = sorted(folder.glob("p*.txt"))
        if not pages:
            continue
        date = _doc_date(pages[0].read_text(encoding="utf-8"), folder.name)
        for txt in pages:
            # 1-я строка файла — служебный комментарий; номера строк в Sentence считаются от 2-й строки файла
            body = fix_lookalikes(_DISCLAIMER_RE.sub("", txt.read_text(encoding="utf-8").split("\n", 1)[1]))
            out += split(f"alfa:{folder.name}:p{int(txt.stem[1:])}", "alfa", folder.name, body,
                         page=int(txt.stem[1:]), published_at=date)
    return tuple(out)


_local = threading.local()   # стеммер snowball хранит состояние в объекте: один на поток, иначе IndexError под нагрузкой


def terms(text: str) -> list[str]:
    """Слова → основы: без стемминга BM25 не сопоставит «ставке» и «ставки» (нужный отчёт не находился)."""
    if not hasattr(_local, "stem"):
        _local.stem = snowballstemmer.stemmer("russian")
    return _local.stem.stemWords([t.text.lower().replace("ё", "е") for t in tokenize(text) if t.text.isalnum()])


@lru_cache(maxsize=1)
def _alfa_index():
    sents = alfa_sentences()
    return BM25Okapi([terms(s.text) for s in sents]), sents


def search_alfa(query: str, k: int = 6, now: datetime | None = None) -> list[Sentence]:
    """Поиск по аналитике банка: BM25 по словам × свежесть отчёта (полгода — вес падает вдвое).

    Свежесть важна: июльский отчёт ждёт ставку 13,5%, сентябрьский пересмотрел прогноз до 14%.
    """
    bm25, sents = _alfa_index()
    now = now or datetime.now()
    scores = bm25.get_scores(terms(query))
    def score(i):
        d = sents[i].published_at
        age = (now - d).days if d else 3650
        return scores[i] * 0.5 ** (max(age, 0) / 180)
    best = sorted(range(len(sents)), key=lambda i: -score(i))[:k]
    return [sents[i] for i in best if scores[i] > 0]


# ── проверка цитат кодом ────────────────────────────────────────────────────
def quote_found(quote: str | None, source_ids: list[str], store: dict[str, Sentence]) -> bool:
    """Цитата — подстрока текста процитированных предложений (после нормализации)."""
    if not quote or not source_ids:
        return False
    hay = norm(" ".join(store[i].text for i in source_ids if i in store))
    q = norm(quote).strip(' ."')
    return bool(q) and q in hay


def with_next(sents: list[Sentence]) -> list[Sentence]:
    """К найденному предложению отчёта банка — следующее с той же страницы. Делитель предложений режет мысль:
    «Если раньше мы ориентировались на 13,5%…» | «…теперь мы ожидаем её сохранения на 14,0%» (Policy_Rate_11Sep, с. 1)."""
    all_ = alfa_sentences()
    pos = {s.id: i for i, s in enumerate(all_)}
    out, seen = [], set()
    for s in sents:
        i = pos.get(s.id)
        nxt = all_[i + 1] if i is not None and i + 1 < len(all_) else None
        for t in (s, nxt) if nxt and nxt.doc == s.doc and nxt.page == s.page else (s,):
            if t.id not in seen:
                seen.add(t.id)
                out.append(t)
    return out


TOPIC_STEMS = {"ставк", "инфляц", "курс", "рубл", "ввп", "доходн", "дефицит", "потреблен", "нефт", "золот"}
SUPERSEDE_DAYS = 20


def drop_superseded(sents: list[Sentence]) -> tuple[list[Sentence], list[str]]:
    """Убрать предложения отчёта, если на ту же тему (ставка, инфляция, курс…) есть отчёт банка свежее
    на SUPERSEDE_DAYS дней и больше: банк пересматривает прогнозы, и июльские 13,5% рядом с сентябрьскими 14%
    читаются как текущая позиция. Возвращает (оставшиеся, причины — для трассы)."""
    def topics(s):
        return {t for w in terms(s.text) for t in TOPIC_STEMS if w.startswith(t)}
    old_docs, why = set(), []
    for s in sents:
        newer = next((n for n in sents if n.doc != s.doc and n.published_at and s.published_at
                      and (n.published_at - s.published_at).days >= SUPERSEDE_DAYS and topics(s) & topics(n)), None)
        if newer:
            old_docs.add(s.doc)
            why.append(f"{s.doc} ({s.published_at:%d.%m.%Y}) — есть свежее: {newer.doc} ({newer.published_at:%d.%m.%Y}), "
                       f"тема {', '.join(sorted(topics(s) & topics(newer)))}")
    keep = [s for s in sents if s.doc not in old_docs]   # соседние предложения вытесненного отчёта — тот же тезис
    return (keep, sorted(set(why))) if len(keep) >= 2 else (sents, [])


def readable(text: str) -> bool:
    """Связный текст, а не подписи осей графика из OCR («20.04 wo © [=>] 26.01 09.02»): букв не меньше 75% символов."""
    t = text.replace(" ", "")
    head = t[:30]   # подписи осей обычно в начале фрагмента, а дальше идёт связный текст
    return bool(t) and sum(ch.isalpha() for ch in t) / len(t) >= 0.75 and sum(ch.isalpha() for ch in head) / len(head) >= 0.6
