"""Склейка пересказов одного события в сюжет — без LLM, по уже извлечённой таблице шаблона.

Одно событие = общий главный шаблон новости + совпали ключевые поля его таблицы (story_key в YAML шаблона:
у ставки — «14 %, без изменения, сохранена») + публикации не дальше STORY_WINDOW_H друг от друга + общих слов
не меньше MIN_WORDS + есть общий участник, если сущности извлечены у обеих. Пустое ключевое поле («не указано») не совпадает ни с чем. У шаблона без story_key сюжет —
только почти одинаковый текст (TEXT_ONLY). Решение объяснимо: why у пары — какие поля совпали и сходство текста.
"""
import re
from collections import Counter
from datetime import timedelta

from alfa_ml import templates as tpl
from alfa_ml.contracts import ProcessedArticle

STORY_WINDOW_H = 24   # 72 ч склеивали утренние биржевые сводки разных дней и прогноз аналитиков с самим решением ЦБ
MIN_WORDS = 0.12      # коэффициент Жаккара по основам слов: страховка от совпадения таблиц у разных событий
TEXT_ONLY = 0.6       # для шаблонов без story_key
SAME_TEXT = 0.85      # почти дословная перепечатка — одно событие при любом шаблоне таблицы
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


def same_event(a: ProcessedArticle, b: ProcessedArticle, df: Counter | None = None) -> str | None:
    """Почему a и b — одно событие, или None. df — в скольких новостях корпуса встречается основа слова
    (df["#docs"] — сколько всего новостей)."""
    if not (a.published_at and b.published_at) or abs(a.published_at - b.published_at) > timedelta(hours=STORY_WINDOW_H):
        return None
    # прогноз и слух не склеиваются с решением или данными: «ЦБ может снизить ставку» и «ЦБ снизил ставку» — разные события
    if ({a.modality, b.modality} & {"forecast", "rumor"}) and a.modality != b.modality:
        return None
    sa, sb = signature(a), signature(b)
    if not sa or not sb or sa[0] != sb[0]:
        return None
    ea, eb = ({e.strip().lower() for e in x.entities} - _AGENCIES for x in (a, b))
    if ea and eb and not ea & eb:                      # у событий нет ни одного общего участника
        return None
    wa, wb = _words(a), _words(b)
    j = len(wa & wb) / max(1, len(wa | wb))
    if j >= SAME_TEXT:
        return f"шаблон {sa[0]}, почти тот же текст ({j:.0%})"
    rare = {w for w in wa & wb if df is None or df[w] <= max(2, int(RARE_SHARE * df["#docs"]))}
    if sa[1] is None:                                  # у шаблона нет ключевых полей — только почти тот же текст
        # «Аэропорт Казани приостановил работу» и «Аэропорт Пскова приостановил работу» совпадают на 60%:
        # нужен общий редкий токен — обычно название города, компании, закона
        if j >= TEXT_ONLY and rare:
            return f"шаблон {sa[0]}, текст совпадает на {j:.0%}, общее редкое: {', '.join(sorted(rare)[:3])}"
        return None
    if sa[1] and sa[1] == sb[1] and j >= MIN_WORDS:
        keys = tpl.load_all()[sa[0]].story_key
        return f"шаблон {sa[0]}: " + ", ".join(f"{k}={v}" for k, v in zip(keys, sa[1])) + f"; общих слов {j:.0%}"
    return None


def group(arts: list[ProcessedArticle]) -> dict[str, dict]:
    """news_id → {"story_id", "why"}. story_id — самая ранняя новость сюжета; одиночки в словарь не попадают."""
    arts = sorted((a for a in arts if a.published_at), key=lambda a: a.published_at)
    order = {a.news_id: i for i, a in enumerate(arts)}
    by_id = {a.news_id: a for a in arts}
    parent = {a.news_id: a.news_id for a in arts}
    why = {}
    df = Counter(w for a in arts for w in _words(a))
    df["#docs"] = len(arts)

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(arts):
        for b in arts[i + 1:]:
            if b.published_at - a.published_at > timedelta(hours=STORY_WINDOW_H):
                break
            ra, rb = root(a.news_id), root(b.news_id)
            # и с соседом, и с первой новостью сюжета: иначе цепочка «решение ЦБ → рубль → итоги торгов» склеивает всё
            if ra != rb and (r := same_event(a, b, df)) and (ra == a.news_id or same_event(by_id[ra], b, df)):
                first, other = sorted((ra, rb), key=order.get)
                parent[other] = first                    # корень сюжета — самая ранняя новость
                why.setdefault(b.news_id, r)
    roots = {root(x) for x in why}
    return {a.news_id: {"story_id": root(a.news_id), "why": why.get(a.news_id)}
            for a in arts if root(a.news_id) != a.news_id or a.news_id in roots}
