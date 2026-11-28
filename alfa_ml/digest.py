"""Дайджест — точка входа предпринимателя: одно предложение о рисках, одно о возможностях, под каждым — карточки.

Пишет сильная модель (роль brief, как плашку карточки) по уже проверенным карточкам компании за неделю.
Число, которого нет в карточках, — выдумано: тогда одна попытка исправить, затем предложение не показывается.
Если возможностей за неделю нет, модель получает возможности прошлых трёх недель с датами и пишет,
актуальны ли они ещё. Ответ хранится по набору карточек: пока он не изменился, модель не вызывается повторно."""
import hashlib
import json
import logging
import threading
from datetime import datetime, timezone

from alfa_ml import llm, pipeline as pl, roles, service, store
from alfa_ml.contracts import Card, Profile

log = logging.getLogger("alfa_ml.digest")

WEEK_HOURS, EARLIER_HOURS = 168, 720
PER_SIDE = 3
LEVELS = {"low": 1, "medium": 2, "high": 3}
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _pick(views, status: str) -> list:
    """Сильнейшие по уровню, затем по рангу пользователя; одна карточка на событие (как в сводке)."""
    vs = [v for v in views if v.card.status == status]
    return sorted(vs, key=lambda v: (-LEVELS.get(v.card.level, 1), -v.rank))[:PER_SIDE]


def _material(c: Card, p: Profile) -> dict:
    a = store.article(c.event_id)
    rv = roles.get(c, p) or {}
    brief = rv.get("brief") or {}
    first = lambda blk: next((x.text for x in getattr(c, blk)), "")
    return {"id": c.card_id, "level": c.level, "title": a.title if a else "",
            "date": f"{a.published_at:%d.%m.%Y}" if a and a.published_at else "",
            "what": brief.get("whatHappened") or first("what_happened"),
            "impact": brief.get("summary") or first("consequences") or first("why_important"),
            "action": brief.get("action") or first("actions"),
            "channels": "; ".join(f"{ch.channel}: {ch.because}" for ch in c.channels if ch.status == c.status)}


def _ref(c: Card) -> dict:
    """Карточка под предложением: чем её открыть (новость), что показать (заголовок, метка)."""
    a = store.article(c.event_id)
    return {"cardId": c.card_id, "newsId": a.news_id if a else None, "title": a.title if a else "",
            "publishedAt": a.published_at.isoformat() if a and a.published_at else None,
            "status": c.status, "level": c.level, "statusLabel": service.status_label(c.status, c.level)}


def _lines(c: Card, p: Profile) -> dict:
    """Три короткие строки карточки для дайджеста в чате: что изменилось, что это для компании, что проверить.
    Из плашки роли (brief) и надстройки роли; их нет — первые утверждения карточки. Модель здесь не вызывается."""
    rv = roles.get(c, p) or {}
    brief = rv.get("brief") or {}
    first = lambda blk: next((x.text for x in getattr(c, blk)), "")
    head = lambda xs: next((x.get("text") for x in xs or [] if isinstance(x, dict) and x.get("text")), "")
    return {"revision": c.version,
            "insight": brief.get("insight", ""),
            "whatHappened": brief.get("whatHappened") or first("what_happened"),
            "forCompany": head(rv.get("forYou")) or brief.get("summary") or first("why_important"),
            "check": brief.get("action") or head(rv.get("actions")) or first("actions")}


def with_lines(out: dict | None, p: Profile) -> dict | None:
    """Ответ с тремя строками у каждой карточки. Считается при выдаче, а не хранится: плашки роли досчитываются
    позже самого дайджеста, и сохранённый ответ подхватывает их без нового вызова модели."""
    if not out:
        return out
    out = {**out}
    for side in ("risks", "opportunities"):
        if not isinstance(out.get(side), dict):
            continue
        part = {**out[side]}
        part["cards"] = [{**ref, **_lines(c, p)} if (c := store.card(ref["cardId"])) else ref for ref in part["cards"]]
        out[side] = part
    return out


def _key(p: Profile, company_id: str, cards: list[Card]) -> str:
    raw = json.dumps([p.profile_id, p.version, company_id, sorted((c.card_id, c.version) for c in cards)])
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def _select(company_id: str, p: Profile):
    week, _ = service._one_per_story(service.feed_views(company_id, p, WEEK_HOURS))
    risks, opps = _pick(week, "high_risk"), _pick(week, "opportunity")
    earlier = []
    if not opps:
        ids = {v.card.card_id for v in week}
        older, _ = service._one_per_story(service.feed_views(company_id, p, EARLIER_HOURS))
        earlier = _pick([v for v in older if v.card.card_id not in ids], "opportunity")
    cards = [v.card for v in risks + opps + earlier]
    return risks, opps, earlier, cards, _key(p, company_id, cards)


def cached(company_id: str, p: Profile) -> dict | None:
    """Готовый дайджест для текущего набора карточек, без вызова модели; None — ещё не посчитан."""
    return store.digest(_select(company_id, p)[4])


def build(company_id: str, p: Profile) -> dict:
    risks, opps, earlier, cards, key = _select(company_id, p)
    if cached := store.digest(key):
        return cached
    # фоновый прогрев (warm) и запрос BI могут прийти одновременно: модель считает один раз, второй ждёт
    with _locks_guard:
        lock = _locks.setdefault(key, threading.Lock())
    with lock:
        if cached := store.digest(key):
            return cached
        return _generate(key, p, company_id, risks, opps, earlier, cards)


def warm(company_id: str, p: Profile):
    """Посчитать дайджест заранее, в фоне: BI ждёт ML недолго, а первый вызов модели длиннее (summary)."""
    def run():
        try:
            build(company_id, p)
        except Exception:
            log.exception("фоновый дайджест %s не построен", company_id)
    threading.Thread(target=run, daemon=True, name=f"digest-{company_id}").start()


def _generate(key, p, company_id, risks, opps, earlier, cards) -> dict:
    out = {"risks": {"text": None, "cards": [_ref(v.card) for v in risks]},
           "opportunities": {"text": None, "cards": [_ref(v.card) for v in opps or earlier],
                             "fromEarlierWeeks": bool(earlier)},
           "generatedAt": datetime.now(timezone.utc).isoformat(), "model": None}
    if not cards:
        out["risks"]["text"] = "За неделю событий, которые заметно влияют на компанию, не найдено."
        store.save_digest(key, out)
        return out
    ctx = {"today": service.today_text(), "role": p.title,
           "risks": [_material(v.card, p) for v in risks], "opportunities": [_material(v.card, p) for v in opps],
           "earlier": [_material(v.card, p) for v in earlier]}
    # числа карточек и источников, а также даты, которые модель получает сама
    allowed = set().union(*(roles._allowed_numbers(c) for c in cards),
                          *(roles._numbers(m["date"] + " " + ctx["today"]) for k in ("risks", "opportunities", "earlier")
                            for m in ctx[k]))
    error = None
    for _ in (1, 2):
        try:
            res, meta = pl.ask("digest", error=error, **ctx)
        except llm.LLMError as e:
            log.info("дайджест %s не построен: %s", company_id, str(e)[:120])
            return out                     # без модели — без текста; не кешируем, следующий запрос попробует снова
        texts = {k: str(res.get(k) or "").strip() or None for k in ("risks", "opportunities")}
        bad = {k: t for k, t in texts.items() if t and not roles._numbers(t) <= allowed}
        if not bad:
            break
        error = ("В тексте есть числа, которых нет в карточках: "
                 + ", ".join(sorted(set().union(*(roles._numbers(t) - allowed for t in bad.values()))))
                 + ". Убери их или возьми числа из карточек.")
    for k, t in bad.items():
        log.warning("дайджест %s: предложение «%s» не показано — числа не из карточек: %s", company_id, t,
                    sorted(roles._numbers(t) - allowed))
    for k, t in texts.items():
        out[k]["text"] = None if k in bad else t
    out["model"] = meta.get("model")
    store.save_digest(key, out)
    return out
