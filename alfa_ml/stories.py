"""Склейка пересказов одного события в сюжет — без LLM, по уже извлечённой таблице шаблона.

Одно событие = общий главный шаблон новости + совпали ключевые поля его таблицы (story_key в YAML шаблона:
у ставки — «14 %, без изменения, сохранена») + публикации не дальше STORY_WINDOW_H друг от друга + общих слов
не меньше MIN_WORDS + есть общий участник, если сущности извлечены у обеих. Заполненные ключевые поля всех новостей
сюжета должны быть согласованы. У шаблона без story_key сюжет — только похожий текст (TEXT_ONLY).
Решение объяснимо: why у пары — какие поля совпали и сходство текста.
"""
import re
from collections import Counter
from datetime import datetime, timedelta
from typing import NamedTuple

from alfa_ml import templates as tpl
from alfa_ml.contracts import ProcessedArticle

STORY_WINDOW_H = 24   # 72 ч склеивали утренние биржевые сводки разных дней и прогноз аналитиков с самим решением ЦБ
MIN_WORDS = 0.12      # коэффициент Жаккара по основам слов: страховка от совпадения таблиц у разных событий
TEXT_ONLY = 0.6       # для шаблонов без story_key
SAME_TEXT = 0.85      # почти дословная перепечатка — одно событие при любом шаблоне таблицы
# Неполная таблица: одно ключевое поле не извлечено («Банк России обновил прогноз» — без уровня ставки). Раньше такая
# новость не склеивалась ни с чем, и одно заседание ЦБ 23.10 давало несколько «событий» важности 5 (held-out 29.11).
# Теперь — одно событие, если извлечённые поля не противоречат, есть общий участник, общих слов не меньше MIN_WORDS
# и публикации не дальше PARTIAL_WINDOW_H (сводки рынка соседних дней — разные события).
PARTIAL_WINDOW_H = 12
RARE_SHARE = 0.01     # «редкое» слово — встречается не больше чем в 1% новостей корпуса (и не больше чем в двух при малом)
_AGENCIES = {"interfax.ru", "интерфакс", "тасс", "риа новости", "рбк", "reuters", "bloomberg"}   # источник, а не участник
_STOP = set("и в во на по с со к ко о об от до из за для не что как это его ее их при а но или же ли то бы".split())


def _words(a: ProcessedArticle) -> set[str]:
    """Основы слов заголовка и резюме: первые 5 букв — грубый стемминг, которого хватает для пересказов."""
    return {w[:5] for w in re.findall(r"[а-яёa-z0-9]+(?:[.,][0-9]+)?", f"{a.title} {a.summary}".lower())
            if w not in _STOP and len(w) > 2}


def _norm(v):
    if v is None or v in ("", "unknown", "none"):
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return round(float(v), 2)
    return str(v).strip().lower()


def partial_key(a: ProcessedArticle) -> tuple | None:
    """Ключевые поля главного шаблона как есть, с None на месте неизвлечённых; None — у шаблона нет story_key."""
    if not a.templates:
        return None
    hit = max(a.templates, key=lambda h: h.confidence)
    t = tpl.load_all().get(hit.template_id)
    if not t or not t.story_key:
        return None
    table = {v.name: _norm(v.value) for v in hit.table}
    return tuple(table.get(k) for k in t.story_key)


def signature(a: ProcessedArticle) -> tuple[str, tuple | None] | None:
    """(главный шаблон, значения ключевых полей) или None, если у новости нет шаблона."""
    if not a.templates:
        return None
    hit = max(a.templates, key=lambda h: h.confidence)
    t = tpl.load_all().get(hit.template_id)
    if not t or not t.story_key:
        return hit.template_id, None
    table = {v.name: _norm(v.value) for v in hit.table}
    vals = tuple(table.get(k) for k in t.story_key)
    return hit.template_id, (vals if all(v is not None for v in vals) else ())


class _StoryTerms(NamedTuple):
    signature: tuple[str, tuple | None] | None
    words: set[str]
    entities: set[str]
    modality: str
    partial: tuple | None
    at: datetime | None


def _terms(article: ProcessedArticle) -> _StoryTerms:
    return _StoryTerms(signature(article), _words(article),
                       {e.strip().lower() for e in article.entities} - _AGENCIES, article.modality, partial_key(article),
                       article.published_at)


def _compatible_keys(a: tuple, b: tuple) -> bool:
    return all(x is None or y is None or x == y for x, y in zip(a, b))


def _compare(a: _StoryTerms, b: _StoryTerms, df: Counter | None) -> str | None:
    if a.modality != b.modality and (a.modality in ("forecast", "rumor") or b.modality in ("forecast", "rumor")):
        return None
    sa, sb = a.signature, b.signature
    if not sa or not sb or sa[0] != sb[0]:
        return None
    ea, eb = a.entities, b.entities
    if ea and eb and not ea & eb:                      # у событий нет ни одного общего участника
        return None
    wa, wb = a.words, b.words
    shared = wa & wb
    j = len(shared) / max(1, len(wa) + len(wb) - len(shared))
    if j >= SAME_TEXT:
        return f"шаблон {sa[0]}, почти тот же текст ({j:.0%})"
    if sa[1] is None:                                  # у шаблона нет ключевых полей — только почти тот же текст
        # «Аэропорт Казани приостановил работу» и «Аэропорт Пскова приостановил работу» совпадают на 60%:
        # нужен общий редкий токен — обычно название города, компании, закона
        if j >= TEXT_ONLY:
            rare = {w for w in shared if df is None or df[w] <= max(2, int(RARE_SHARE * df["#docs"]))}
            if rare:
                return f"шаблон {sa[0]}, текст совпадает на {j:.0%}, общее редкое: {', '.join(sorted(rare)[:3])}"
        return None
    if ((sa[1] == () or sb[1] == ()) and a.partial and b.partial and ea & eb and j >= MIN_WORDS
            and a.at and b.at and abs(a.at - b.at) <= timedelta(hours=PARTIAL_WINDOW_H)
            and _compatible_keys(a.partial, b.partial)
            # Хотя бы одно поле извлечено у каждой: две сводки Росстата (промышленность, розница) с пустой таблицей
            # склеивались по общему участнику и похожим словам — «не противоречит» у пустых таблиц ничего не значит.
            and any(v is not None for v in a.partial) and any(v is not None for v in b.partial)):
        filled = [f"{k}={x if x is not None else y}" for k, x, y in zip(tpl.load_all()[sa[0]].story_key, a.partial, b.partial)
                  if (x if x is not None else y) is not None]
        return (f"шаблон {sa[0]}: таблица неполная, извлечённое не противоречит ({', '.join(filled) or 'полей нет'}); "
                f"общий участник {sorted(ea & eb)[0]}; общих слов {j:.0%}")
    if sa[1] and sa[1] == sb[1] and j >= MIN_WORDS:
        keys = tpl.load_all()[sa[0]].story_key
        return f"шаблон {sa[0]}: " + ", ".join(f"{k}={v}" for k, v in zip(keys, sa[1])) + f"; общих слов {j:.0%}"
    return None


def same_event(a: ProcessedArticle, b: ProcessedArticle, df: Counter | None = None) -> str | None:
    """Почему a и b — одно событие, или None. df — в скольких новостях корпуса встречается основа слова
    (df["#docs"] — сколько всего новостей)."""
    if not (a.published_at and b.published_at) or abs(a.published_at - b.published_at) > timedelta(hours=STORY_WINDOW_H):
        return None
    return _compare(_terms(a), _terms(b), df)


def group(arts: list[ProcessedArticle]) -> dict[str, dict]:
    """news_id → {"story_id", "why"}. story_id — самая ранняя новость сюжета; одиночки в словарь не попадают."""
    arts = sorted((a for a in arts if a.published_at), key=lambda a: a.published_at)
    order = {a.news_id: i for i, a in enumerate(arts)}
    by_id = {a.news_id: a for a in arts}
    parent = {a.news_id: a.news_id for a in arts}
    why = {}
    terms = {a.news_id: _terms(a) for a in arts}
    group_keys = {nid: term.partial for nid, term in terms.items()}
    by_template: dict[str, list[ProcessedArticle]] = {}
    for a in arts:
        if key := terms[a.news_id].signature:
            by_template.setdefault(key[0], []).append(a)
    df = Counter(w for a in arts for w in terms[a.news_id].words)
    df["#docs"] = len(arts)
    window = timedelta(hours=STORY_WINDOW_H)

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for candidates in by_template.values():
        for i, a in enumerate(candidates):
            for j in range(i + 1, len(candidates)):
                b = candidates[j]
                if b.published_at - a.published_at > window:
                    break
                ra, rb = root(a.news_id), root(b.news_id)
                if ra == rb or not (reason := _compare(terms[a.news_id], terms[b.news_id], df)):
                    continue
                # Сверяем и с первой публикацией: иначе цепочка похожих новостей склеит разные события.
                if ra != a.news_id and (b.published_at - by_id[ra].published_at > window
                                        or not _compare(terms[ra], terms[b.news_id], df)):
                    continue
                first, other = sorted((ra, rb), key=order.get)
                first_key, other_key = group_keys[first], group_keys[other]
                if first_key is not None and other_key is not None:
                    # Первая публикация может быть неполной, поэтому сверяем всё, что известно о двух сюжетах.
                    if not _compatible_keys(first_key, other_key):
                        continue
                    group_keys[first] = tuple(x if x is not None else y for x, y in zip(first_key, other_key))
                parent[other] = first
                why.setdefault(b.news_id, reason)
    roots = {root(x) for x in why}
    return {a.news_id: {"story_id": root(a.news_id), "why": why.get(a.news_id)}
            for a in arts if root(a.news_id) != a.news_id or a.news_id in roots}
