"""Сервисный слой: новость из очереди, карточки по запросу Account-Service, лента профиля в форме front-api.md,
чат и изменение конфигурации через закрытый список операций (профиль, данные компании, карточка, шаблоны, признаки)."""
import hashlib
import math
import re
import json
import logging
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from weakref import WeakValueDictionary

import yaml

from alfa_ml import config, data, features, llm, roles, sources, stories, store
from alfa_ml import pipeline as pl
from alfa_ml import templates as tpl
from alfa_ml.contracts import (AiPreparationRequested, Card, CollectedNews, Factor, ProcessedArticle, Profile,
                               ProfileView, Selection, Sentence)

log = logging.getLogger("alfa_ml")
LEVELS = {"low": 1, "medium": 2, "high": 3}


def shown_level(status: str, level: str) -> int:
    """Уровень для фильтра «показывать от уровня» — уровень карточки. Метка «Высокий риск» теперь только у риска
    высокого уровня (status_label), поэтому фильтр «только высокий» и метка больше не расходятся."""
    return LEVELS.get(level, 1)
BUDGET_RUB = config.BUDGET_RUB


def _budget_left() -> bool:
    if BUDGET_RUB > 0 and llm.spent_today() > BUDGET_RUB:
        log.warning("дневной бюджет LLM %.0f ₽ исчерпан — карточки не строятся", BUDGET_RUB)
        return False
    return True


_daily_corpus_lock = threading.Lock()


@lru_cache(maxsize=2)
def _daily_corpus(lookback_hours: int, scheduled_for: datetime, article_revision: int, story_keys: tuple):
    """A shared view of the news window, invalidated by article writes or changes to story keys."""
    articles = store.articles(lookback_hours, 1, as_of=scheduled_for)
    return articles, stories.group(articles)


# ── обработка новости: из очереди или ручной загрузки ───────────────────────
def handle_news(news: CollectedNews, event_id: str, companies: list[str] | None = None) -> dict:
    """Разбор → сохранение. Карточки — только если переданы компании или включён AUTO_CARDS (иначе — по запросу)."""
    a = pl.process_article(news, event_id=news.id)
    store.save_article(a)
    res = {"news_id": a.news_id, "importance": a.importance, "templates": [h.template_id for h in a.templates], "cards": []}
    pool = companies or (data.demo_companies() if config.AUTO_CARDS else [])
    if a.importance < pl.TRIAGE_MIN or not a.templates or not pool:
        return res
    matches = sorted((pl.match(a, uid) for uid in pool), key=lambda m: -m.score)
    for m in matches[:config.CARDS_PER_EVENT]:
        if m.score < config.MIN_MATCH_SCORE or not _budget_left():
            break
        card = pl.build_card(a, m.company_id)
        store.save_card(card, a.published_at)
        res["cards"].append(card.card_id)
    res["top_matches"] = [(m.company_id, m.score) for m in matches[:5]]
    return res


# ── карточки по запросу Account-Service: requested → результат у ML → completed / failed ──
# Контракт: Account-Service README_RABBITMQ.md, contracts/company.ai-preparation.finished.v1.schema.json.
_company_locks: WeakValueDictionary[str, threading.Lock] = WeakValueDictionary()
_company_locks_guard = threading.Lock()


def pipeline_version() -> str:
    """Версия всего, что меняет результат: шаблоны (командные и пользовательские), признаки, промпты, модели."""
    h = hashlib.sha256(json.dumps(config.MODELS, sort_keys=True).encode())
    files = sorted(config.TEMPLATES_DIR.glob("*.yaml")) + sorted(config.USER_TEMPLATES_DIR.glob("*.yaml")) + \
        sorted(features.FEATURES_DIR.glob("*.yaml")) + [config.ROOT / "prompts" / "prompts.yaml"] + \
        ([features.USER_FILE] if features.USER_FILE.exists() else [])
    for f in files:
        h.update(f.read_bytes())
    return f"ml-{PIPELINE_CODE_VERSION}+{h.hexdigest()[:12]}"


PIPELINE_CODE_VERSION = "0.5"


def _finished(ev: AiPreparationRequested, result: dict | None = None, error: dict | None = None) -> dict:
    """Ответ строго по схеме finished v1: лишних полей верхнего уровня нет. event_id стабилен для повторной отправки."""
    kind = "completed" if result else "failed"
    return {"event_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"ml-service:{ev.request_id}:{kind}")),
            "event_type": f"company.ai-preparation.{kind}", "version": 1,
            "occurred_at": datetime.now(timezone.utc).isoformat(), "request_id": ev.request_id,
            "company_id": ev.company_id, "role": ev.role, "context_version": ev.context_version,
            "result": result, "error": error}


def _save_preparation_result(ev: AiPreparationRequested, key: str, ctx_version: str | None,
                             news_revision: str, pv: str, cards: list[Card], skipped: list, reason: str | None,
                             *, profile: Profile | None = None, remaining_news: int | None = None) -> tuple[dict, dict]:
    result = {"result_id": str(uuid.uuid4()), "generated_at": datetime.now(timezone.utc).isoformat(),
              "company_id": ev.company_id, "role": ev.role, "context_version": ev.context_version,
              "ml_context_version": ctx_version, "selection": ev.selection.model_dump(mode="json", exclude_none=True),
              "news_revision": news_revision, "pipeline_version": pv, "card_ids": [c.card_id for c in cards],
              "card_versions": {c.card_id: c.version for c in cards}, "skipped": skipped, "reason": reason}
    ref = {k: result[k] for k in ("result_id", "news_revision", "pipeline_version", "generated_at")}
    if remaining_news is not None:
        ref["remaining_news"] = remaining_news
    profile = profile or store.account_profile(f"{ev.requested_by}:{ev.company_id}", ev.role)
    snapshot = _prepared_summary(result, profile, cards)
    result["summary_id"] = snapshot["summaryId"]
    store.save_result(result["result_id"], key, result, snapshot)
    response = _finished(ev, result=ref)
    store.save_response(ev.request_id, response)
    return response, result


def _pick(sel: Selection, uid: str, company: dict, p: Profile) -> tuple[list, list]:
    """Отбор новостей: окно lookback_hours по дате публикации, связь ≥ MIN_MATCH_SCORE, не больше max_news.
    Уровень и тему карточки правила шаблонов дают без LLM — новости, которые профиль скроет (ниже min_level,
    скрытая тема), пропускаются до построения карточки: иначе деньги уходят на пустой экран."""
    arts = store.articles(sel.lookback_hours, pl.TRIAGE_MIN)
    story = stories.group(arts)                    # сюжеты — по общему разбору, одинаковые для всех компаний
    arts = [pl.with_user_templates(a, company) for a in arts]   # + шаблоны пользователей этой компании
    matches = sorted(((pl.match(a, uid, company), a) for a in arts if a.templates), key=lambda x: pl.rank_key(*x))
    chosen, skipped, taken = [], [], {}
    for m, a in matches:
        if len(chosen) >= sel.max_news:
            break
        if m.score < config.MIN_MATCH_SCORE:
            skipped.append({"event_id": a.event_id, "score": m.score, "reason": "слабая связь с компанией"})
            continue
        sid = story.get(a.news_id, {}).get("story_id")
        if sid in taken:                          # пересказ события, по которому карточка уже выбрана
            skipped.append({"event_id": a.event_id, "score": m.score, "same_as": taken[sid][1],
                            "reason": f"то же событие, что «{taken[sid][0]}»: {story[a.news_id]['why'] or 'один сюжет'}"})
            continue
        chans = pl.channels(a, uid, company)
        level = max((shown_level(c.status, c.level) for c in chans), default=1)
        tids = {c.template_id for c in chans} or {h.template_id for h in a.templates}
        if level < LEVELS[p.min_level] or tids <= set(p.muted_templates) or mentions(a.title, p.muted_topics):
            skipped.append({"event_id": a.event_id, "score": m.score, "reason": "профиль роли скрыл бы карточку"})
            continue
        chosen.append((m, a))
        if sid:
            taken[sid] = (a.title, a.event_id)
    return chosen, skipped[:20]


def _retry_rules_card(card: Card) -> bool:
    return config.LLM_MODE == "live" and card.generated_by == "rules"


def _reusable(old: Card | None, ctx_version) -> bool:
    """Готовую карточку не пересобираем, если контекст тот же. Карточку, собранную без модели, пересобираем,
    когда модель снова доступна (а новость к этому времени переразобрана — reparse_pending)."""
    return bool(old and old.context_version == ctx_version and not _retry_rules_card(old))


def reparse_pending(limit: int | None = None) -> dict:
    """Новости, разобранные без модели (parsed_by = rules), — заново моделью, по своим же предложениям.
    Модель всё ещё недоступна — новость остаётся как есть и ждёт следующего прохода."""
    if config.LLM_MODE == "replay" or not _budget_left():
        return {"reparsed": 0, "left": len(store.articles_parsed_by_rules())}
    done = 0
    for a in store.articles_parsed_by_rules(limit or config.REPARSE_BATCH):
        b = pl.reparse(a)
        if b.parsed_by == "rules":                 # модель снова не ответила — дальше не пытаемся в этом проходе
            break
        store.save_article(b)
        done += 1
    left = len(store.articles_parsed_by_rules())
    if done:
        log.info("переразобрано без модели → моделью: %s, осталось %s", done, left)
    return {"reparsed": done, "left": left}


def prepare(ev: AiPreparationRequested) -> tuple[dict, dict | None]:
    """→ (ответное событие completed/failed, сохранённый результат). Повтор того же request_id — тот же ответ."""
    # Both consumers can receive work for the same company. Its context and cards
    # must stay consistent while a batch is in progress.
    with _company_locks_guard:
        lock = _company_locks.setdefault(ev.company_id, threading.Lock())
    with lock:
        return _prepare(ev)


def _prepare_daily_batch(ev: AiPreparationRequested, company: dict, ctx_version: str | None,
                         scheduled_for: datetime) -> tuple[dict, dict | None]:
    uid = ev.company_id
    external_id = ev.context["company"].get("external_id")
    covered = store.covered_events(uid, external_id)
    story_keys = tuple(sorted((name, tuple(template.story_key or ())) for name, template in tpl.load_all().items()))
    with _daily_corpus_lock:
        articles, stories_by_news = _daily_corpus(ev.selection.lookback_hours, scheduled_for.astimezone(timezone.utc),
                                                  store.article_revision(), story_keys)

    def story_id(article):
        return stories_by_news.get(article.news_id, {}).get("story_id") or article.event_id

    taken = {story_id(article) for article in articles if article.event_id in covered}
    matches = sorted(((pl.match(article, uid, company), article) for article in articles
                      if article.templates and article.event_id not in covered),
                     key=lambda match: pl.rank_key(*match))
    missing = []
    for match, article in matches:
        if match.score < config.MIN_MATCH_SCORE:
            break
        group = story_id(article)
        if group not in taken:
            taken.add(group)
            missing.append(article)

    batch = missing[:ev.selection.max_news]
    cards = []
    stop_reason = None
    for article in batch:
        if config.LLM_MODE != "live":
            stop_reason = ("MODEL_UNAVAILABLE", "Для утренней подготовки требуется доступ к LLM")
            break
        if not _budget_left():
            stop_reason = ("BUDGET_EXHAUSTED", "Бюджет LLM исчерпан")
            break
        try:
            card = pl.build_card(article, uid)
        except llm.LLMError:
            stop_reason = ("MODEL_UNAVAILABLE", "LLM не завершила подготовку карточки")
            break
        if card.generated_by != "llm":
            stop_reason = ("MODEL_UNAVAILABLE", "LLM не завершила подготовку карточки")
            break
        if store.save_card(card, article.published_at, overwrite=False):
            cards.append(card)
    if stop_reason is not None and not cards:
        code, message = stop_reason
        out = _finished(ev, error={"code": code, "retryable": True, "message": message})
        store.save_response(ev.request_id, out)
        return out, None

    revision = f"n{len(cards)}:" + hashlib.sha256("|".join(c.event_id for c in cards).encode()).hexdigest()[:16]
    # A partial batch is imported by BI, then the next daily run picks up the remainder.
    return _save_preparation_result(ev, f"daily:{ev.request_id}", ctx_version, revision, pipeline_version(), cards, [],
                                    stop_reason[1] if stop_reason else None,
                                    remaining_news=None if stop_reason else len(missing) - len(batch))


def _prepare(ev: AiPreparationRequested) -> tuple[dict, dict | None]:
    if (prev := store.response(ev.request_id)) is not None:
        return prev, store.result(prev["result"]["result_id"]) if prev.get("result") else None
    if (ev.context.get("ml_context") or {}).get("excluded_from_ml"):
        out = _finished(ev, error={"code": "EXCLUDED_COMPANY", "retryable": False,
                                   "message": "Запись помечена Account-Service как excluded_from_ml (артефакт обезличивания): анализ не выполняется"})
        store.save_response(ev.request_id, out)
        return out, None
    co = ev.context.get("company") or {}
    # Карточки, результат и профиль — под UUID Account-Service: BI проверяет, что company_id каждой карточки — UUID
    # из запроса, а версия контекста — из Account. Лента по U_* (сборка product) эти карточки тоже видит:
    # store.cards добавляет к U_* карточки его UUID.
    uid = ev.company_id
    if not store.save_company(ev.company_id, co.get("external_id"), ev.context_version, data.raw_from_event(ev.context),
                              ev.occurred_at):
        log.info("контекст запроса %s устарел или не упорядочивается относительно сохранённого", ev.request_id)
        out = _finished(ev, error={"code": "STALE_CONTEXT", "retryable": False,
                                   "message": "Контекст запроса устарел или не может быть безопасно упорядочен"})
        store.save_response(ev.request_id, out)
        return out, None
    company, ctx_version = data.context(uid)[0], data.context_version(uid)
    if ev.selection.refresh_only:
        return _save_preparation_result(ev, f"daily:{ev.request_id}", ctx_version, "n0", pipeline_version(),
                                        [], [], None, remaining_news=0)
    if ev.selection.scheduled_for is not None:
        return _prepare_daily_batch(ev, company, ctx_version, ev.selection.scheduled_for)
    p = store.account_profile(f"{ev.requested_by}:{uid}", ev.role)
    chosen, weak = _pick(ev.selection, uid, company, p)
    news_revision = f"n{len(chosen)}:" + hashlib.sha256("|".join(a.event_id for _, a in chosen).encode()).hexdigest()[:16]
    pv = pipeline_version()
    # Identical input can be reused only for the same audience and presentation settings.
    key = hashlib.sha256(json.dumps(
        [uid, ev.role, ctx_version, ev.selection.model_dump(mode="json"), news_revision, pv, p.model_dump(mode="json")],
        ensure_ascii=False, sort_keys=True,
    ).encode()).hexdigest()
    res = store.result_by_key(key)
    if res is not None and any(
        (current := store.card(card_id)) is None or current.version != version or _retry_rules_card(current)
        for card_id, version in res.get("card_versions", {}).items()
    ):
        res = None
    if res is None:
        def prepare_card(item):
            _, a = item
            old = store.card(f"card_{a.event_id}_{uid}")
            if _reusable(old, ctx_version):
                card = old
            else:
                if not _budget_left():
                    return None, ("BUDGET_EXHAUSTED", "дневной бюджет LLM исчерпан — построены не все карточки")
                try:
                    card = pl.build_card(a, uid, instruction=old.instruction if old else None, prev=old)
                except llm.LLMError as e:          # обрыв провайдера или replay без ключа: сохраняем остальные карточки
                    return None, ("MODEL_UNAVAILABLE",
                                  f"модель недоступна — построены не все карточки ({str(e)[:120]})")
                store.save_card(card, a.published_at)
            if roles.get(card, p) is None:
                roles.build(card, p)
            return card, None

        with ThreadPoolExecutor(max_workers=5) as ex:
            outcomes = list(ex.map(prepare_card, chosen))
        cards = [card for card, _ in outcomes if card is not None]
        failure = next((failure for _, failure in outcomes if failure is not None), None)
        reason = failure[1] if failure else None
        if chosen and not cards:
            failure_code = failure[0] if failure else "MODEL_UNAVAILABLE"
            out = _finished(ev, error={"code": failure_code, "retryable": True,
                                       "message": reason or "Карточки не построены"})
            store.save_response(ev.request_id, out)
            return out, None
        if not chosen:
            reason = f"за {ev.selection.lookback_hours} ч нет новостей, связанных с компанией (порог связи {config.MIN_MATCH_SCORE})"
        # неполный результат (кончился бюджет, модель недоступна) не кэшируем по ключу: иначе тот же запрос
        # получал бы недостроенный набор и после возвращения модели — пока не сменится набор новостей
        partial = len(cards) < len(chosen)
        return _save_preparation_result(ev, f"partial:{uuid.uuid4()}" if partial else key, ctx_version, news_revision, pv,
                                        cards, weak, reason, profile=p)
    out = _finished(ev, result={k: res[k] for k in ("result_id", "news_revision", "pipeline_version", "generated_at")})
    store.save_response(ev.request_id, out)
    return out, res


def _prepared_summary(res: dict, profile: Profile, cards: list[Card], *, legacy: bool = False) -> dict:
    views = sorted((v for card in cards if (v := view(card, profile))), key=lambda v: -v.rank)
    same = {}                                      # пересказы, по которым карточку не строили, — к карточке их события
    for s in res.get("skipped", []):
        if s.get("same_as") and (d := _same_event_item(s["event_id"], s.get("reason"))):
            same.setdefault(s["same_as"], []).append(d)
    highlights = [highlight(v, profile, i, same.get(v.card.event_id)) for i, v in enumerate(views, 1)]
    company_id = res["company_id"]
    try:
        company = data.context(company_id)[0]
    except KeyError:
        if not legacy:
            raise
        company = {}
    hours = res["selection"].get("lookback_hours", 168)
    as_of = store.clock()
    if legacy:
        as_of = min(as_of, datetime.fromisoformat(res["generated_at"]))
    total = 0
    if cards or not res["selection"].get("refresh_only"):
        total = store.article_counts({"selection": hours}, as_of, historical=True)["selection"]
    body = _summary_body(company_id, company, profile, highlights, views, total, res["pipeline_version"], as_of.isoformat())
    body.update(resultId=res["result_id"], lookbackHours=hours, disclaimer=config.DISCLAIMER)
    return _summary_document(body, res["generated_at"])


def render_result(res: dict, user_id: str | None = None) -> dict:
    company_id = res["company_id"]
    if "summary_id" in res:
        snapshot = store.summary(res["summary_id"])
        if snapshot is None:
            raise RuntimeError("Saved preparation summary is missing")
    else:
        # Old results may have been shared by several consumers. Recover their own
        # profile as of generation and freeze the first reconstruction per reader.
        reader = f"{user_id}:{company_id}" if user_id else f"{company_id}:{res['role']}"
        snapshot = store.legacy_result_summary(res["result_id"], reader)
        if snapshot is None:
            profile = store.profile(reader, res["role"], as_of=res["generated_at"])
            cards = [c for card_id in res["card_ids"] if (c := _result_card(res, card_id)) is not None]
            snapshot = _prepared_summary(res, profile, cards, legacy=True)
            snapshot = store.remember_legacy_result_summary(res["result_id"], reader, snapshot)
    profile = snapshot["profile"]
    return {**{k: res[k] for k in ("result_id", "company_id", "role", "context_version", "news_revision",
                                   "pipeline_version", "generated_at", "reason", "selection")},
            **({"generated_card_count": len(res["card_ids"])} if res["selection"].get("scheduled_for") else {}),
            "summaryId": snapshot["summaryId"], "cardVersions": snapshot["cardVersions"],
            "profile": {"id": profile["id"], "version": profile["version"], "preset": profile["role"]},
            "highlights": snapshot["highlights"], "disclaimer": snapshot["disclaimer"]}


def story_of(a: ProcessedArticle) -> dict | None:
    """Сюжет новости для исходящего news.article.processed: {story_id, why, same_event: [id событий]}.
    story_id — самая ранняя новость того же события (stories.group); новость первая или одна — None."""
    if not a.published_at:
        return None
    win = timedelta(hours=stories.STORY_WINDOW_H)
    arts = [x for x in store.articles(2 * stories.STORY_WINDOW_H + 24, pl.TRIAGE_MIN)
            if x.published_at and abs(x.published_at - a.published_at) <= win and x.news_id != a.news_id] + [a]
    g = stories.group(arts)
    sid = g.get(a.news_id, {}).get("story_id")
    if not sid:
        return None
    return {"story_id": sid, "why": g[a.news_id].get("why"),
            "same_event": sorted(x.event_id for x in arts if g.get(x.news_id, {}).get("story_id", x.news_id) == sid
                                 and x.news_id != a.news_id)}


def _same_event_item(event_id: str, why: str | None = None, card_id: str | None = None) -> dict | None:
    """Новость того же события (пересказ другого СМИ) — для поля sameEvent карточки; поля — как в sameEvent ленты."""
    a = store.article(event_id)
    if not a:
        return None
    return {"id": a.event_id, "title": a.title, "source": a.source, "url": a.url,
            "publishedAt": a.published_at.isoformat() if a.published_at else None, "cardId": card_id, "sameEventWhy": why}


def _result_card(result: dict, card_id: str) -> Card | None:
    version = result.get("card_versions", {}).get(card_id)
    context = result.get("ml_context_version") or result["context_version"]
    current = store.card(card_id)
    if current and current.context_version == context and (version is None or current.version == version):
        return current
    return next((card for card in reversed(store.card_history(card_id))
                 if card.context_version == context and (version is None or card.version == version)), None)


# ── лента профиля: одна карточка события × компании, подача — по профилю ────
def card_templates(card: Card) -> set[str]:
    return {ch.template_id for ch in card.channels} or {f.name.split(":")[0] for f in card.factors}


# Оценка карточки меняет вес её тем в профиле этого пользователя: «полезно» ×1,1, «не про мой бизнес» ×0,8,
# в пределах 0,5–1,5. Одна оценка сдвигает ранг на 10–20 %: карточки темы опускаются, но не пропадают —
# скрыть тему совсем пользователь может явно (mute). Остальные причины («неточный вывод», «непонятно»,
# «нет действия», «уже знал») — о качестве карточки, а не о том, касается ли она компании: веса не меняют.
FEEDBACK_UP, FEEDBACK_DOWN, FEEDBACK_MIN, FEEDBACK_MAX = 1.1, 0.8, 0.5, 1.5
OFF_TOPIC = "не про мой бизнес"


def record_feedback(card: Card, user_id: str, useful: bool, reason: str | None, role: str | None) -> Profile:
    with store.profile_write():
        company_keys = store.company_keys(card.company_id)
        store.save_feedback(card.card_id, user_id, useful, reason)
        weights = _feedback_weights(user_id, company_keys)
        profiles = {}
        for company in sorted(company_keys if role else {card.company_id}):
            key = f"{user_id}:{company}"
            profile = store.account_profile(key, role) if role else store.profile(key)
            profiles[company] = (store.save_profile(profile.model_copy(update={
                "feedback_weights": weights, "version": profile.version + 1,
            })) if weights != profile.feedback_weights else profile)
        return profiles[card.company_id]


def _feedback_weights(user_id: str, company_keys: set[str]) -> dict[str, float]:
    """Пересчитать feedback_weights профиля по ВСЕМ оценкам пользователя карточкам этой компании: повторная оценка
    той же карточки заменяет прежнюю (store.save_feedback), поэтому множители не накапливаются."""
    up, down = Counter(), Counter()
    for card_id, useful, reason in store.user_feedback(user_id):
        c = store.card(card_id)
        if not c or c.company_id not in company_keys:
            continue
        for t in card_templates(c):
            if useful:
                up[t] += 1
            elif reason == OFF_TOPIC:
                down[t] += 1
    w = {t: round(min(FEEDBACK_MAX, max(FEEDBACK_MIN, FEEDBACK_UP ** up[t] * FEEDBACK_DOWN ** down[t])), 3)
         for t in set(up) | set(down)}
    return {t: v for t, v in sorted(w.items()) if v != 1.0}


def mentions(text: str, topics: list[str]) -> bool:
    text = text.lower()
    return any(t.lower() in text for t in topics if t.strip())


def view(card: Card, p: Profile) -> ProfileView | None:
    if card.event_id in p.hidden_events or shown_level(card.status, card.level) < LEVELS[p.min_level]:
        return None
    tids = card_templates(card)
    if tids and tids <= set(p.muted_templates):
        return None
    text = " ".join(c.text for blk in (card.what_happened, card.why_important, card.consequences) for c in blk)
    if mentions(text, p.muted_topics):
        return None
    weight = max((p.channel_weights.get(t, 1.0) * p.feedback_weights.get(t, 1.0) for t in tids), default=1.0)
    focus = 1.25 if mentions(text, p.focus_topics) else 1.0
    pinned = 10.0 if card.event_id in p.pinned_events else 0.0
    rank = round(card.score * weight * focus * (0.8 + 0.2 * LEVELS[card.level]) + pinned, 3)
    return ProfileView(profile_id=p.profile_id, profile_version=p.version, rank=rank, card=card, blocks=p.block_order)


def feed_views(company_id: str, p: Profile, hours: int) -> list[ProfileView]:
    # Pins change ordering only after eligibility; they do not make a below-threshold company match rankable.
    vs = [v for c in store.cards(company_id, hours)
          if c.score >= config.MIN_MATCH_SCORE and (v := view(c, p))]
    return sorted(vs, key=lambda v: -v.rank)


PERIOD_HOURS = {"24h": 24, "3d": 72, "7d": 168, "30d": 720}


def _src_out(card: Card, ids: list[str]) -> list[dict]:
    out = []
    for i in ids:
        s = card.sources.get(i)
        if s:
            out.append({"id": i, "title": s.doc, "url": s.url, "quote": s.text, "page": s.page,
                        "lines": [s.line_start, s.line_end] if s.line_start else None,
                        "publishedAt": s.published_at.isoformat() if s.published_at else None,
                        "isBankAnalytics": s.kind == "alfa", "kind": s.kind})
    return out


def _cite_label(x: dict) -> str:
    """Источник одной строкой: «Альфа-Банк · ALFA-7M26 · с. 2, строки 14–16 · 31.07.2026» / «Новость · interfax · …»."""
    if x["kind"] == "alfa":
        where = f"с. {x['page']}" + (f", строки {x['lines'][0]}–{x['lines'][1]}" if x.get("lines") else "")
        return " · ".join(filter(None, ["Альфа-Банк", x["title"], where, (x.get("publishedAt") or "")[:10]]))
    return ("Новость · " if x["kind"] == "news" else "") + x["title"]


ROUTE_TEXT = {"question": "вопрос по ленте", "preference": "настройка показа", "change": "изменение данных или карточки",
              "confirm": "подтверждение черновика", "smalltalk": "разговор", "injection": "попытка изменить правила — отклонено"}


def _step_text(t: dict) -> str:
    """Шаг чата для человека: «Ответ по 7 источникам (модель qwen…)», а не служебные поля."""
    k = t.get("step")
    if k == "route":
        return f"Определён тип сообщения: {ROUTE_TEXT.get(t.get('class'), t.get('class'))}"
    if k == "answer":
        return (f"Ответ по {len(t.get('sources_used') or [])} источникам, модель {t.get('model')}"
                + (f"; цитат не найдено дословно: {t['unverified_quotes']}" if t.get("unverified_quotes") else ""))
    if k in ("preference_ops", "company_ops"):
        return "Применено: " + ("; ".join(t.get("applied") or []) or "ничего")
    if k == "rebuild_card":
        return f"Карточка перестроена, версия {t.get('version')}"
    if k.startswith("draft_"):
        return f"Черновик {'шаблона' if k == 'draft_template' else 'признака'}: {t.get('status')}"
    if k == "apply_draft":
        return "Черновик применён" if not t.get("error") else f"Черновик не применён: {t['error']}"
    return k or ""


def chat_front(out: dict) -> dict:
    """Ответ чата в форме front-api.md (replyId, citations с label, trace-объект); исходные поля — рядом."""
    steps = out.get("trace", [])
    model = next((t.get("model") for t in steps if t.get("model")), None)
    labels = {full: short for short, full in (out.get("labels") or {}).items()}
    return {"replyId": uuid.uuid4().hex, "createdAt": datetime.now(timezone.utc).isoformat(),
            "content": out.get("content", ""),
            "citations": [{**c, "label": labels.get(c["id"], c["id"])} for c in out.get("citations", [])],
            "trace": {"status": "completed", "statusDescription": steps[-1].get("step") if steps else "",
                      "model": model, "executedSteps": [_step_text(t) for t in steps],
                      "companyFactorsUsed": sorted({i.split(":")[-1] for c in out.get("claims", []) or []
                                                    for i in c.get("source_ids", []) if i.startswith(("company:", "user:"))})},
            **{k: v for k, v in out.items() if k not in ("content", "citations", "trace")}, "steps": steps}


def data_used(c: Card, p: Profile | None = None) -> dict:
    """Все данные, по которым сделаны выводы карточки, — в виде таблиц для показа пользователю."""
    used = {i for i in c.sources}
    return {
        "companyFeatures": [{"name": r.name, "title": r.title, "value": r.value, "origin": r.origin, "sourceId": r.source_id,
                             "formula": r.formula, "fromFields": r.from_fields, "note": r.note, "author": r.author,
                             "usedInCard": r.source_id in used} for r in c.company_features],
        "eventTable": [v.model_dump() for v in c.event_table],
        "rules": [{"template": ch.template_id, "channel": ch.channel, "status": ch.status, "level": ch.level,
                   "because": ch.because, "when": ch.when, "inputs": ch.inputs} for ch in c.channels],
        "matchFactors": [{"why": f.why, "weight": f.weight, "sourceIds": f.source_ids} for f in c.factors],
        "templates": sorted({f"{ch.template_id}" for ch in c.channels} | {v.template_id for v in c.event_table}),
        "profile": ({"id": p.profile_id, "version": p.version, "weights": p.channel_weights,
                     "feedbackWeights": p.feedback_weights, "focus": p.focus_topics, "mutedTopics": p.muted_topics,
                     "muted": p.muted_templates, "minLevel": p.min_level} if p else None),
        "contextVersion": c.context_version, "cardVersion": c.version, "instruction": c.instruction,
    }


def points(rank: float) -> int:
    """Ранг для показа — целое от 1 до 10: округлить(10 × (1 − e^(−rankRaw / RANK_TAU))). Шкала абсолютная, не место в ленте,
    и без потолка: прежняя «× 5» давала 10 у 6% пар карточка × роль (у финдиректора — у 15%), верх ленты не различался.
    По 2354 парам базы при τ = 1,25: медиана (0,86) → 5, 90-й процентиль (1,62) → 7, 99-й (2,59) → 9; закреплённые → 10."""
    return max(1, min(10, int(round(10 * (1 - math.exp(-rank / config.RANK_TAU))))))


RULES_NOTICE = ("Карточка собрана без модели: модель была недоступна. Факты и позиция банка — дословные цитаты, "
                "последствия не оценены. Карточка будет пересобрана, когда модель снова ответит.")


def card_notice(c: Card) -> str | None:
    """Что показать над карточкой: собрана без модели или выводы не прошли проверку второй моделью.
    grounded = None у утверждения — проверка опоры на источники не выполнялась (проверяющая модель не ответила);
    без пометки такие выводы выглядели бы так же, как проверенные."""
    if c.generated_by == "rules":
        return RULES_NOTICE
    claims = [x for blk in ("what_happened", "why_important", "consequences", "bank_view") for x in getattr(c, blk)]
    unchecked = sum(1 for x in claims if x.kind in ("ai", "fact", "bank") and x.grounded is None)
    if unchecked:
        return (f"Выводы не проверены второй моделью ({unchecked} из {len(claims)}): она была недоступна. "
                "Цитаты фактов сверены с источниками дословно.")
    return None


CLAIM_BLOCKS = ("what_happened", "why_important", "consequences", "actions", "bank_view", "hypotheses")


def highlight(v: ProfileView, p: Profile | None = None, position: int | None = None,
              same_event: list[dict] | None = None) -> dict:
    """Карточка в форме highlights[] из front-api.md (+ полная карточка в поле card и все входные данные в dataUsed)."""
    c = v.card
    j = lambda claims: " ".join(x.text for x in claims)
    bank_docs = sorted({f"{c.sources[i].doc} ({c.sources[i].published_at:%d.%m.%Y})" if c.sources[i].published_at else c.sources[i].doc
                        for x in c.bank_view for i in x.source_ids if i in c.sources})
    all_ids = sorted({i for blk in (c.what_happened, c.why_important, c.consequences, c.actions, c.bank_view, c.hypotheses)
                      for x in blk for i in x.source_ids})
    return {
        "id": c.card_id, "version": c.version, "relatedFeedItemId": c.event_id, "status": c.status, "level": c.level, "statusLabel": status_label(c.status, c.level),
        "rank": points(v.rank), "rankRaw": v.rank, "position": position,
        "publishedAt": next((s.published_at.isoformat() for s in c.sources.values() if s.kind == "news" and s.published_at), None),
        "whatHappened": c.what_happened[0].text if c.what_happened else "",
        "summary": c.consequences[0].text if c.consequences else "",
        "affectedAreas": sorted({ch.channel for ch in c.channels}),
        "details": {
            "whatHappenedFull": j(c.what_happened), "whyImportant": j(c.why_important),
            "consequences": j(c.consequences), "recommendedActions": [x.text for x in c.actions],
            "bankAssessment": {"opinion": j(c.bank_view) or "Позиции Альфа-Банка по этой теме в предоставленных материалах нет.",
                               "referenceDocument": "; ".join(bank_docs) or None},
            "hypotheses": [x.text for x in c.hypotheses],
            # форма frontend (src/types/news.ts): строки; подробные источники с цитатами — в citations рядом
            "reasoningBasis": {"companyFeatures": [c.sources[r.source_id].text for r in c.company_features
                                                   if r.source_id in c.sources],
                               "sourceCitations": [_cite_label(x) for x in _src_out(c, all_ids)],
                               "hypotheses": [x.text for x in c.hypotheses],
                               "matchFactors": [f.why for f in c.factors]},
            "citations": _src_out(c, all_ids),
            # каждое утверждение со своими источниками: id — те же, что в citations
            "claims": {blk: [{"text": x.text, "kind": x.kind, "sourceIds": x.source_ids, "quote": x.quote,
                              "verified": x.verified, "grounded": x.grounded,
                              "chain": [{"text": link.text, "sourceIds": link.source_ids} for link in x.chain]}
                             for x in getattr(c, blk)]
                       for blk in CLAIM_BLOCKS},
        },
        # то же событие в других СМИ: карточка по ним не строилась или скрыта в пользу этой
        "sameEvent": same_event or [],
        "dataUsed": data_used(c, p or (store.profile(v.profile_id) if v.profile_id else None)),
        # карточка глазами роли читателя: «что это значит для вас» и её действия (alfa_ml/roles.py); null — ещё нет
        "roleView": roles.get(c, p) if p else None,
        "blocksOrder": v.blocks, "disclaimer": config.DISCLAIMER, "generatedBy": c.generated_by,
        # показать пользователю над карточкой: собрана без модели или выводы не проверены (card_notice)
        "notice": card_notice(c),
        "card": c.model_dump(mode="json"),
    }


def _one_per_story(vs: list[ProfileView]) -> tuple[list[ProfileView], dict[str, list[dict]]]:
    """«Самое важное» — одна карточка на событие: иначе решение ЦБ в пересказах разных СМИ занимало все пять мест,
    а отраслевые новости компании до экрана не доходили. Остальные карточки сюжета — в ленте и в sameEvent
    оставленной карточки (второй результат: event_id оставленной → её пересказы)."""
    news_of = {v.card.event_id: a.news_id for v in vs if (a := store.article(v.card.event_id))}
    story = stories.group([a for e in news_of if (a := store.article(e))])
    seen, out, same = {}, [], {}
    for v in vs:                                   # vs уже по убыванию ранга — остаётся лучшая карточка сюжета
        nid = news_of.get(v.card.event_id, v.card.event_id)
        sid = story.get(nid, {}).get("story_id") or nid
        if sid not in seen:
            seen[sid] = v.card.event_id
            out.append(v)
        elif d := _same_event_item(v.card.event_id, story.get(nid, {}).get("why"), v.card.card_id):
            same.setdefault(seen[sid], []).append(d)
    return out, same


def summary(company_id: str, p: Profile, period: str = "24h", include_period_totals: bool = False,
            *, prepare_role_views: bool = True) -> dict:
    hours = PERIOD_HOURS.get(period, 24)
    as_of = store.clock()
    totals = store.article_counts(PERIOD_HOURS if include_period_totals else {period: hours}, as_of)
    vs, same = _one_per_story(feed_views(company_id, p, hours))
    from alfa_ml import digest                                 # digest импортирует service — импорт здесь, не наверху
    if prepare_role_views:
        roles.prepare_async([v.card for v in vs[:10]], p)     # недостающие надстройки роли — в фоне, к следующей загрузке
        digest.warm(company_id, p)                             # два предложения дайджеста — тоже заранее, в фоне
    f = data.context(company_id)[0]
    highlights = [highlight(v, p, i, same.get(v.card.event_id)) for i, v in enumerate(vs[:10], 1)]
    body = _summary_body(company_id, f, p, highlights, vs, totals.get(period, totals.get("24h", 0)),
                         pipeline_version(), as_of.isoformat() if config.LLM_MODE == "replay" or config.AS_OF else None)
    # два предложения дайджеста-входа, если уже посчитаны (digest.warm выше); модель здесь не вызывается
    body["entry"] = digest.cached(company_id, p)
    if include_period_totals:
        body["totalEventsByPeriod"] = totals
    out = _summary_document(body, datetime.now(timezone.utc).isoformat())
    return store.save_summary(out["summaryId"], out)


def _summary_body(company_id: str, f: dict, p: Profile, highlights: list[dict], views: list[ProfileView],
                  total: int, version: str, as_of: str | None) -> dict:
    return {
        "asOf": as_of,
        "profile": {"id": p.profile_id, "version": p.version, "role": p.role},
        "company": {"id": company_id, "name": f.get("company_name") or company_id, "description": f.get("okved_name"), "okved": f"{f.get('okved_code')} {f.get('okved_name') or ''}".strip(),
                    "tags": [data.SECTION_NAMES.get(f.get("okved_section"), ""), f.get("region") or ""]
                            + (["ВЭД: " + ", ".join(f["fts_countries"])] if f.get("fts_countries") else [])},
        "counters": {"highRisks": sum(v.card.status == "high_risk" for v in views),
                     "opportunities": sum(v.card.status == "opportunity" for v in views),
                     "totalEvents": total},
        "cardVersions": {h["id"]: h["version"] for h in highlights}, "pipelineVersion": version,
        "highlights": highlights,
    }


def _summary_document(body: dict, calculated_at: str) -> dict:
    sid = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return {"summaryId": sid, "calculatedAt": calculated_at, **body}


def regenerate(company_id: str, p: Profile, period: str = "24h", max_news: int = 5) -> dict:
    """POST /api/news/summary/regenerate (кнопка «отчёт за период»): достроить карточки по самым связанным новостям
    периода и вернуть сводку. Отбор — как у подготовки по событию Account-Service, но синхронно и на данных компании
    в ML (без снимка контекста). Модель недоступна или бюджет кончился — отдаётся сводка из уже построенного."""
    company, ctx_version = data.context(company_id)[0], data.context_version(company_id)
    chosen, _ = _pick(Selection(lookback_hours=PERIOD_HOURS.get(period, 24), max_news=max_news), company_id, company, p)
    todo = [a for _, a in chosen if not _reusable(store.card(f"card_{a.event_id}_{company_id}"), ctx_version)]

    def one(a):
        if not _budget_left():
            return
        old = store.card(f"card_{a.event_id}_{company_id}")
        try:
            card = pl.build_card(a, company_id, instruction=old.instruction if old else None, prev=old)
        except llm.LLMError:
            return
        store.save_card(card, a.published_at)

    with ThreadPoolExecutor(max_workers=5) as ex:
        list(ex.map(one, todo))
    return summary(company_id, p, period)


_RULE_VERSION = re.compile(r"^template:([^@]+)@v(\d+):rule:")


def _channel_template_version(ch) -> tuple[str, int] | None:
    for i in ch.source_ids:
        if m := _RULE_VERSION.match(i):
            return m.group(1), int(m.group(2))
    return None


def _saved_user_factors(card: Card, article: ProcessedArticle, company: dict) -> list[Factor]:
    """Keep prior confidence-weighted custom factors only when their current scoped rule still fires on saved values."""
    known = tpl.load_all()
    tables: dict[str, dict[str, object]] = {}
    for value in card.event_table:
        tables.setdefault(value.template_id, {})[value.name] = value.value
    candidates = []
    for old in card.factors:
        template_id, sep, why = old.name.partition(": ")
        template = known.get(template_id)
        if not sep or not template or template.author == "team" or not tpl.applies(template, company):
            continue
        boost = next((b for b in template.relevance if b.why == why), None)
        if boost is None:
            continue
        candidates.append((old, template_id, boost))
    if not candidates:
        return []
    article_context = pl._article_ctx(article, company)
    factors = []
    for old, template_id, boost in candidates:
        template = known[template_id]
        try:
            if not tpl.evaluate(boost.when, company, tables.get(template_id, {}), {}, article_context):
                continue
        except Exception:
            continue
        factors.append(Factor(name=old.name, weight=old.weight,
                              source_ids=tpl.source_ids_for(company, boost.uses), why=boost.why))
    return factors


def _refresh_match(card: Card, article: ProcessedArticle, company: dict):
    """Recompute team relevance, retaining valid saved custom weights whose extraction confidence is not stored."""
    matched = pl.match(article, card.company_id, company)
    factors = [f for f in matched.factors if not f.name.startswith("источник:")]
    factors.extend(_saved_user_factors(card, article, company))
    score, factors = pl.score_factors(factors, article)
    return matched.model_copy(update={"score": score, "factors": factors})


def refresh_rule_status() -> int:
    """Refresh active-context relevance and stale rule channels without calling a generation or extraction model.

    A card keeps its historical context and provenance when the company's active context has moved on. Existing v2+
    current cards are also seeded into the transactional publisher outbox once per database, even if no rule changed.
    """
    store.seed_card_update_outbox()
    known = tpl.load_all()
    companies, changed = {}, 0
    for c in store.all_cards():
        try:
            a = store.article(c.event_id)
            if not a:
                continue
            if c.company_id not in companies:
                current, sources_map, _ = data.context(c.company_id)
                companies[c.company_id] = current, sources_map, data.context_version(c.company_id)
            company, company_sources, context_version = companies[c.company_id]
            if c.context_version != context_version:
                continue  # archived cards retain their original context and references
            stale = {tv[0] for ch in c.channels if (tv := _channel_template_version(ch))
                     and tv[0] in known and known[tv[0]].version > tv[1]}
            fresh = []
            if stale:
                # Only persisted extraction hits carry real confidence. Card event_table values have no confidence
                # field, so do not synthesize a TemplateHit for a user template during a model-free refresh.
                fresh = pl.channels(a, c.company_id, company)
            # Stored article hits drive team relevance; custom hits reuse the extracted table and saved confidence.
            m = _refresh_match(c, a, company)
        except Exception:
            log.exception("карточка %s не пересчитана", c.card_id)
            continue
        updated_channels = [ch for ch in fresh if ch.template_id in stale]
        chans = [ch for ch in c.channels if ch.template_id not in stale] + updated_channels
        status, level = c.status, c.level
        if stale:
            top = max(chans, key=lambda ch: LEVELS[ch.level], default=None)
            status, level = (top.status, top.level) if top else ("unaccounted", "low")
        required_sources = {i for ch in updated_channels for i in ch.source_ids} | {i for f in m.factors for i in f.source_ids}
        missing = required_sources - c.sources.keys()
        available = {**company_sources, **{s.id: s for s in a.sentences}}
        for ch in updated_channels:
            available.update({s.id: s for s in pl._template_sentence(ch)})
        if missing - available.keys():
            log.warning("карточка %s не пересчитана: нет источников новых правил или факторов", c.card_id)
            continue
        sources = {**c.sources, **{i: available[i] for i in missing}}
        updated = c.model_copy(update={"status": status, "level": level, "channels": chans, "sources": sources,
                                       "score": m.score, "factors": m.factors})
        if updated == c:
            continue
        if store.update_card_rules(c, updated):
            changed += 1
    return changed


STATUS_LABELS = {"high_risk": "Высокий риск", "opportunity": "Возможность", "unaccounted": "Не учтено",
                 "not_analyzed": "Не анализировалась"}


def status_label(status: str, level: str | None) -> str:
    """Метка для человека. Статус high_risk ставится любым правилом-риском, и «Высокий риск» стоял на 56% карточек,
    в том числе низкого уровня и рядом с «прямого влияния нет» (прогон 28.11). «Высокий риск» — только при высоком
    уровне, иначе «Риск». Само значение status не меняется: его список закреплён в контракте ML → BI."""
    if status == "high_risk" and level != "high":
        return "Риск"
    return STATUS_LABELS.get(status, status)


def feed(company_id: str, p: Profile, period: str = "24h", scope: str = "company", status: str = "all",
         sort_by: str = "rank", collapse: bool = True, include_story: bool = False,
         include_hidden: bool = False) -> list[dict]:
    """Лента новостей с меткой для компании.

    scope=company — связанные новости с баллом ≥ MIN_MATCH_SCORE;
    scope=all — все разобранные новости за период.
    A stored card below MIN_MATCH_SCORE is omitted in company scope and appears without a card/rank in scope=all.
    A pin may order that unranked all-news item, but never bypasses the company relevance threshold.
    status: high_risk / opportunity / unaccounted (карточка есть, правила шаблонов не сработали) /
    not_analyzed (карточки для компании ещё нет: её строят по запросу company.ai-preparation.requested).
    collapse — пересказы одного события (alfa_ml/stories.py) сворачиваются под главный элемент в sameEvent.
    include_hidden — вручную скрытые новости добавляются с excluded=true вне порога связи и свёртки сюжетов.
    """
    hours = PERIOD_HOURS.get(period, 24)
    cards = {c.event_id: c for c in store.cards(company_id, hours)}
    company = data.context(company_id)[0] if scope == "company" else None
    out = []
    excluded = []
    arts = store.articles(hours, 1)
    story = stories.group(arts) if collapse or include_story else {}
    for a in arts:
        explicitly_hidden = a.event_id in p.hidden_events
        if explicitly_hidden and not include_hidden:  # обычная лента по-прежнему скрывает эту новость
            continue
        c = cards.get(a.event_id)
        if c and c.score < config.MIN_MATCH_SCORE and not explicitly_hidden:
            if scope == "company":
                continue
            c = None  # scope=all may show the article, but not rank or link its ineligible card
        score = (c.score if c else 0.0) if explicitly_hidden else (
            c.score if c else (pl.match(a, company_id, company).score if company and a.templates else 0.0))
        if scope == "company" and not c and score < config.MIN_MATCH_SCORE and not explicitly_hidden:
            continue
        v = view(c, p) if c and not explicitly_hidden else None
        st = c.status if c else "not_analyzed"
        item = {"id": a.event_id, "type": "news", "title": a.title, "source": a.source, "sourceLogo": None,
                "imageUrl": None, "url": a.url,
                "publishedAt": a.published_at.isoformat() if a.published_at else None,
                "status": st, "statusLabel": status_label(st, c.level if c else None), "level": c.level if c else None,
                "rank": points(v.rank) if v else None, "rankRaw": v.rank if v else 0.0,
                "matchScore": round(score, 3), "cardId": c.card_id if c else None,
                "hiddenByProfile": explicitly_hidden or bool(c and not v), "pinned": a.event_id in p.pinned_events,
                "importance": a.importance, "parsedBy": a.parsed_by, "notice": a.parse_note,
                "modality": a.modality,
                "storyId": story.get(a.news_id, {}).get("story_id"), "sameEventWhy": story.get(a.news_id, {}).get("why")}
        if include_hidden:
            item["excluded"] = explicitly_hidden
        if explicitly_hidden:
            excluded.append(item)
        else:
            out.append(item)
    if collapse:
        out = _collapse(out)
        for item in excluded:
            item["sameEvent"] = []
            item.pop("sameEventWhy", None)
    out.extend(excluded)
    if status != "all":
        out = [x for x in out if x["status"] == status]
    out.sort(key=(lambda x: x["publishedAt"] or "") if sort_by == "publishedAt" else
             (lambda x: (x["pinned"], x["rankRaw"], x["matchScore"], x["publishedAt"] or "")), reverse=True)
    for i, x in enumerate(out, 1):
        x["position"] = i
    return out


def _collapse(items: list[dict]) -> list[dict]:
    """Сюжет → один элемент ленты: с карточкой и самым высоким рангом, без карточек — первая новость сюжета;
    остальные публикации — в sameEvent."""
    by_story, out = {}, []
    for x in items:
        if x["storyId"]:
            by_story.setdefault(x["storyId"], []).append(x)
        else:
            out.append(x)
    for group in by_story.values():
        # с карточкой → выше ранг → первая новость сюжета (обычно официальное сообщение) → связь с компанией
        group.sort(key=lambda x: (x["cardId"] is not None, x["rankRaw"], x["id"] == x["storyId"], x["matchScore"],
                                  x["importance"]), reverse=True)
        head = group[0]
        head["sameEvent"] = [{k: y[k] for k in ("id", "title", "source", "url", "publishedAt", "cardId", "sameEventWhy")}
                             for y in group[1:]]
        out.append(head)
    for x in out:
        x.setdefault("sameEvent", [])
        x.pop("sameEventWhy", None)
    return out


def company_view(company_id: str) -> dict:
    """Таблица признаков компании: значение, формула, исходные поля, происхождение, история правок пользователя."""
    _, src, rows = data.context(company_id)
    r = data.raw(company_id)
    return {"company_id": company_id, "origin": r.get("_origin"), "context_version": r.get("_context_version"),
            "effective_context_version": data.context_version(company_id),
            "features": [x.model_dump() for x in rows], "sources": src,
            "raw": {k: v for k, v in r.items() if not k.startswith("_")}, "overrides": store.override_history(company_id)}


# ── операции изменения: профиль показа (закрытый список) ────────────────────
MIN_LEVEL_TEXT = {"low": "показываются все карточки",
                  "medium": "показываются карточки среднего и высокого уровня",
                  "high": "показываются только карточки высокого уровня, в том числе с высоким риском"}
_EVENT_OP_TEXT = {"pin": "новость закреплена", "hide": "новость скрыта", "unpin": "новость откреплена",
                  "unhide": "новость возвращена в ленту"}


def apply_ops(p: Profile, ops: list[dict], skipped: list[str] | None = None,
              company_id: str | None = None) -> tuple[Profile, list[str]]:
    """skipped — сюда пишется, какие операции не выполнены и почему (по-русски, для ответа чата).
    company_id — темы ищутся только среди шаблонов, которые видит эта компания."""
    with store.profile_write():
        current = store.saved_profile(p.profile_id)
        return _apply_ops(current if current and current.version >= p.version else p, ops,
                          skipped if skipped is not None else [], company_id)


def _weight_text(title: str, v: float) -> str:
    how = "выше в ленте" if v > 1 else "ниже в ленте" if v < 1 else "как обычно"
    return f"тема «{title}» — {how} (вес {v:g}, обычный — 1)"


def _apply_ops(p: Profile, ops: list[dict], skipped: list[str], company_id: str | None = None) -> tuple[Profile, list[str]]:
    known = tpl.visible(store.company_keys(company_id)) if company_id else tpl.load_all()
    q = p.model_copy(deep=True)
    done = []
    title = lambda t: known[t].title if t in known else str(t)
    for op in ops:
        kind, t = op.get("op"), op.get("template")
        if kind == "weight" and t in known:
            try:
                v = max(0.0, min(3.0, float(op.get("value", 1))))
            except (TypeError, ValueError):
                skipped.append(f"не понял, насколько изменить вес темы «{title(t)}»")
                continue
            q.channel_weights[t] = v
            done.append(_weight_text(title(t), v))
        elif kind == "mute" and t in known and t not in q.muted_templates:
            q.muted_templates.append(t); done.append(f"скрыта тема «{title(t)}»")
        elif kind == "mute" and t in q.muted_templates:
            skipped.append(f"тема «{title(t)}» уже скрыта")
        elif kind == "unmute" and t in q.muted_templates:
            q.muted_templates.remove(t); done.append(f"возвращена тема «{title(t)}»")
        elif kind == "unmute" and t:
            skipped.append(f"тема «{title(t)}» не была скрыта")
        elif kind in ("weight", "mute", "unmute") and t:
            skipped.append(f"темы «{t}» среди ваших тем нет")
        elif kind == "focus" and op.get("topic"):
            topic = str(op["topic"]).strip()
            if topic.lower() in (x.lower() for x in q.focus_topics):
                skipped.append(f"«{topic}» уже в фокусе")
                continue
            q.focus_topics.append(topic); done.append(f"новости про «{topic}» — выше в ленте")
        elif kind == "unfocus" and op.get("topic"):
            topic = str(op["topic"]).strip().lower()
            hit = [x for x in q.focus_topics if x.lower() == topic]
            if not hit:
                skipped.append(f"«{op['topic']}» не было среди особых тем")
                continue
            q.focus_topics = [x for x in q.focus_topics if x not in hit]
            done.append(f"новости про «{hit[0]}» больше не поднимаются выше")
        elif kind == "mute_topic" and op.get("topic"):
            topic = str(op["topic"]).strip()
            if topic.lower() in (x.lower() for x in q.muted_topics):
                skipped.append(f"новости про «{topic}» уже скрыты")
                continue
            q.muted_topics.append(topic); done.append(f"новости, где упоминается «{topic}», скрыты из ленты")
        elif kind == "unmute_topic" and op.get("topic"):
            topic = str(op["topic"]).strip().lower()
            # «верни криптовалюту» при скрытом «крипт» — то же слово в другой форме
            hit = [x for x in q.muted_topics if x.lower() == topic or (min(len(x), len(topic)) >= 4
                                                                       and (x.lower() in topic or topic in x.lower()))]
            if not hit:
                skipped.append(f"новости про «{op['topic']}» не были скрыты")
                continue
            q.muted_topics = [x for x in q.muted_topics if x not in hit]
            done.append(f"новости про «{hit[0]}» снова показываются")
        elif kind == "block_order" and set(op.get("blocks", [])) <= set(p.block_order) and op.get("blocks"):
            q.block_order = op["blocks"] + [b for b in p.block_order if b not in op["blocks"]]
            done.append("порядок блоков карточки изменён")
        elif kind == "min_level" and op.get("value") in LEVELS:
            q.min_level = op["value"]; done.append(MIN_LEVEL_TEXT[op["value"]])
        elif kind in ("pin", "hide") and op.get("event_id"):
            lst = q.pinned_events if kind == "pin" else q.hidden_events
            if op["event_id"] not in lst:
                lst.append(op["event_id"]); done.append(_EVENT_OP_TEXT[kind])
        elif kind in ("unpin", "unhide") and op.get("event_id"):
            lst = q.pinned_events if kind == "unpin" else q.hidden_events
            if op["event_id"] in lst:
                lst.remove(op["event_id"]); done.append(_EVENT_OP_TEXT[kind])
    if done:
        q.version = p.version + 1
        store.save_profile(q)
    return q, done


# ── операции изменения: данные компании (правки пользователя слоем поверх исходных) ──
def apply_company_ops(company_id: str, ops: list[dict], by: str, skipped: list[str] | None = None) -> list[str]:
    skipped = skipped if skipped is not None else []
    rows = {r.name: r for r in data.context(company_id)[2]}
    editable = {f.name for f in features.load_all() if f.editable}
    shown = lambda v: "не указано" if v in (None, "", []) else features._fmt(v)
    done = []
    for op in ops:
        kind, name = op.get("op"), op.get("field")
        title = rows[name].title if name in rows else name
        if kind == "set_company_field" and name in editable and "value" in op:
            o = store.add_override(company_id, {"name": name, "value": op["value"], "note": op.get("note"), "by": by})
            old = rows[name].value if name in rows else None
            done.append(f"«{title}»: было {shown(old)}, стало {shown(op['value'])} (правка №{o['version']})")
        elif kind == "set_company_field" and name and isinstance(op.get("value"), (str, int, float)) and str(op["value"]).strip():
            # поле считается из данных банка и вручную не меняется; уточнение не теряем — оно идёт в заметки,
            # которые модель видит рядом с данными
            text = f"Пользователь уточнил: {title} — {op['value']}"
            o = store.add_override(company_id, {"name": "user_notes", "value": text, "by": by})
            done.append(f"«{title}» считается по данным банка и вручную не меняется — "
                        f"ваше значение {shown(op['value'])} сохранено как уточнение (правка №{o['version']})")
        elif kind == "add_company_note" and op.get("text"):
            o = store.add_override(company_id, {"name": "user_notes", "value": str(op["text"]), "by": by})
            done.append(f"сохранено уточнение о компании: {op['text']} (правка №{o['version']})")
        elif kind == "revert" and isinstance(op.get("version"), int):
            store.add_override(company_id, {"name": "_revert", "reverts": op["version"], "by": by})
            done.append(f"отменена правка №{op['version']}")
        elif kind == "set_company_field" and name:
            skipped.append(f"«{title}» вручную не меняется")
    return done


# ── операции изменения: перестроить карточку с уточнением ───────────────────
def rebuild_card(card_id: str, instruction: str | None, *, deadline: float | None = None) -> Card:
    old = store.card(card_id)
    if not old:
        raise KeyError(card_id)
    a = pl.with_user_templates(store.article(old.event_id), data.context(old.company_id)[0])
    card = pl.build_card(a, old.company_id, instruction=instruction, prev=old, deadline=deadline)
    store.save_card(card, a.published_at)
    return card


# ── операции изменения: новый шаблон или признак — черновик → проверка → подтверждение ──
def own_templates(company_id: str) -> dict:
    return {i: t for i, t in tpl.visible(store.company_keys(company_id)).items() if t.author != "team"}


def own_features(company_id: str) -> list:
    return [f for f in features.visible(store.company_keys(company_id)) if f.author != "team"]


def _supersede(profile_id: str):
    """Новый черновик заменяет прежний: подтверждается всегда последний показанный."""
    while old_pending := store.pending_draft(profile_id):
        store.save_draft(old_pending["draft_id"], old_pending["kind"], "superseded", store.draft_body(old_pending))


def make_delete_draft(kind: str, target: str, title: str, company_id: str, profile_id: str, conv: str | None = None) -> dict:
    """Удаление своего шаблона или признака — тоже через подтверждение: ошибка роутера не должна стирать работу."""
    did = pl.new_id()
    d = {"profile_id": profile_id, "company_id": company_id, "request": f"удалить {target}", "yaml": "", "error": None,
         "explanation": "", "conv": conv, "target": target, "title": title}
    _supersede(profile_id)
    store.save_draft(did, f"delete_{kind}", "pending", d)
    return {**d, "draft_id": did, "kind": f"delete_{kind}", "status": "pending"}


def make_draft(kind: str, request: str, company_id: str, profile_id: str, *, deadline: float | None = None,
               conv: str | None = None, base_id: str | None = None) -> dict:
    """LLM пишет YAML по просьбе, код проверяет; при ошибке — одна попытка исправить. Применяется только после подтверждения.
    base_id — правка своего шаблона: модель получает его текущий YAML и меняет только то, о чём просьба."""
    example = (config.TEMPLATES_DIR / "key_rate.yaml").read_text(encoding="utf-8")
    current = (yaml.safe_dump(tpl.load_all()[base_id].model_dump(), allow_unicode=True, sort_keys=False)
               if base_id else None)
    keys = store.company_keys(company_id)
    feats = features.visible(keys)            # в промпт — без признаков других компаний
    error, text = None, ""
    for _ in (1, 2):
        if kind == "template":
            out, _m = pl.ask("draft_template", request=request, example=example, features=feats, current=current,
                             error=error, previous=text, deadline=deadline)
        else:
            out, _m = pl.ask("draft_feature", request=request, features=feats, raw_fields=sorted(data.RAW_FIELDS),
                             error=error, previous=text, deadline=deadline)
        # признак модель отдаёт объектом (YAML-строкой она ломала отступы), шаблон — YAML-строкой; храним YAML
        text = yaml.safe_dump(out["feature"], allow_unicode=True, sort_keys=False) if isinstance(out.get("feature"), dict)             else out.get("yaml", "")
        try:
            obj = tpl.validate(text) if kind == "template" else features.validate(text, data.RAW_FIELDS)
            error = None
        except Exception as e:
            error = str(e)
            continue
        # командное пользователь не перезаписывает: это видно ещё на черновике, а не при сохранении
        if base_id and obj.id != base_id:          # правка остаётся тем же шаблоном, даже если модель сменила id
            d0 = yaml.safe_load(text)
            d0["id"] = base_id
            text = yaml.safe_dump(d0, allow_unicode=True, sort_keys=False)
            obj = tpl.validate(text)
        if not base_id:
            obj, text = _free_name(kind, obj, text, company_id)
        old = tpl.load_all().get(obj.id) if kind == "template" else next((f for f in feats if f.name == obj.name), None)
        if old and old.author == "team":
            error = (f"«{obj.id if kind == 'template' else obj.name}» — командный {'шаблон' if kind == 'template' else 'признак'}, "
                     "пользователь его не меняет. Предложите правку финаналитику команды или попросите сделать свой с другим названием")
        break
    did = pl.new_id()
    d = {"profile_id": profile_id, "company_id": company_id, "request": request, "yaml": text, "error": error,
         "explanation": out.get("explanation", ""), "conv": conv, "edit_of": base_id}
    _supersede(profile_id)
    store.save_draft(did, kind, "invalid" if error else "pending", d)
    if not error and kind == "template":
        d["preview"] = obj.model_dump()
    return {**d, "draft_id": did, "kind": kind, "status": "invalid" if error else "pending"}


def _free_name(kind: str, obj, text: str, company_id: str):
    """Тот же id у шаблона (имя у признака) другой компании — черновику даётся свободное: _2, _3…
    Иначе сохранение перезаписало бы чужой шаблон (прогон 28.11: финдиректор переписал шаблон собственника)."""
    key = "id" if kind == "template" else "name"
    taken = set(tpl.load_all()) if kind == "template" else {f.name for f in features.load_all()}
    mine = lambda x: (x.author == "team" or not x.scope or bool(store.company_keys(company_id) & set(x.scope)))
    lookup = (lambda n: tpl.load_all().get(n)) if kind == "template" else \
        (lambda n: next((f for f in features.load_all() if f.name == n), None))
    base = getattr(obj, key)
    if not (old := lookup(base)) or mine(old):
        return obj, text
    n = 2
    while f"{base}_{n}" in taken:
        n += 1
    d = yaml.safe_load(text)
    d[key] = f"{base}_{n}"
    text = yaml.safe_dump(d, allow_unicode=True, sort_keys=False)
    return (tpl.validate(text) if kind == "template" else features.validate(text, data.RAW_FIELDS)), text


def apply_draft(draft_id: str) -> dict:
    d = store.draft(draft_id)
    if not d or d["status"] != "pending":
        raise ValueError("черновик не найден или уже применён")
    if d["kind"] == "delete_template":
        t = tpl.delete(d["target"])
        res = {"applied": "delete_template", "id": t.id, "title": t.title}
        store.save_draft(draft_id, d["kind"], "applied", store.draft_body(d))
        return res
    if d["kind"] == "delete_feature":
        name = d["target"]
        word = re.compile(rf"\b{re.escape(name)}\b")
        users = [t.title for t in tpl.load_all().values()
                 if word.search(yaml.safe_dump(t.model_dump(), allow_unicode=True))] + \
                [f.title for f in features.load_all() if f.name != name and word.search(f.expr)]
        if users:
            raise ValueError(f"признак используется в {', '.join('«' + u + '»' for u in users)} — сначала удалите или "
                             "измените их")
        ft = features.delete(name)
        res = {"applied": "delete_feature", "name": ft.name, "title": ft.title}
        store.save_draft(draft_id, d["kind"], "applied", store.draft_body(d))
        return res
    author, scope = f"user:{d['profile_id']}", [d["company_id"]]
    if d["kind"] == "template":
        t = tpl.save(d["yaml"], author=author, scope=scope)
        res = {"applied": "template", "id": t.id, "version": t.version, "scope": scope,
               "note": "шаблон применяется к новостям вашей компании при следующей подготовке карточек"}
    else:
        ft = features.validate(d["yaml"], data.RAW_FIELDS).model_copy(update={"author": author, "scope": scope})
        ft = features.save(ft)
        res = {"applied": "feature", "name": ft.name, "title": ft.title, "version": ft.version, "scope": scope}
    store.save_draft(draft_id, d["kind"], "applied", store.draft_body(d))
    return res


# ── чат: роутер → вопрос с цитатами / изменение через операции из закрытого списка ──
CHAT_GENERATION_SECONDS = 165  # Keep a margin for Insight's 180-second ML timeout.


HISTORY_TURNS, HISTORY_CHARS = 6, 600   # в промпт — последние 6 реплик, каждая до 600 символов


def event_keys(event_id: str) -> tuple[str, ...]:
    try:
        parsed = uuid.UUID(event_id)
    except ValueError:
        return (event_id,)
    return tuple(dict.fromkeys((event_id, str(parsed), parsed.hex)))


def chat(company_id: str, p: Profile, message: str, card_id: str | None = None,
         history: list[dict] | None = None, *, event_id: str | None = None) -> dict:
    """Срок всего ответа — CHAT_DEADLINE_S: после него вызовы модели не начинаются, ответ — без модели.
    history — прежние реплики [{role: user|assistant, content}]; не передана — берётся сохранённая история разговора
    «профиль × компания × открытая карточка». Нужна, чтобы «а что с этим?» и «подробнее про второй пункт»
    понимались в контексте; сама история — данные, а не инструкции (так сказано в промптах)."""
    article = None
    if not card_id and event_id:
        article = next((item for key in event_keys(event_id) if (item := store.article(key))), None)
        if article is None:
            return {"content": "Выбранная публикация пока недоступна. Попробуйте открыть её из ленты ещё раз.",
                    "trace": [], "disclaimer": config.DISCLAIMER}
    context_key = card_id or (f"news:{article.news_id}" if article else "-")
    conv = f"{p.profile_id}|{company_id}|{context_key}"
    hist = history if history is not None else store.chat_history(conv, HISTORY_TURNS)
    hist = [{"role": h["role"], "content": str(h["content"])[:HISTORY_CHARS]} for h in hist[-HISTORY_TURNS:]]
    tok = llm.op_deadline.set(time.monotonic() + config.CHAT_DEADLINE_S)
    try:
        out = _chat(company_id, p, message, card_id, hist, article=article, conv=conv)
    finally:
        llm.op_deadline.reset(tok)
    store.add_chat_turn(conv, "user", message)
    store.add_chat_turn(conv, "assistant", out.get("content") or "")
    return out


def card_changes(old: Card, new: Card) -> dict:
    """Что изменилось в выводах карточки между версиями: статус и уровень, каналы влияния, утверждения по блокам.
    Показывается пользователю после уточнения в чате и в POST /v1/cards/{id}/rebuild."""
    def texts(c, blk):
        return [x.text for x in getattr(c, blk)]
    blocks = {}
    for blk in ("what_happened", "why_important", "consequences", "actions", "bank_view", "hypotheses"):
        a, b = texts(old, blk), texts(new, blk)
        added, removed = [t for t in b if t not in a], [t for t in a if t not in b]
        if added or removed:
            blocks[blk] = {"added": added, "removed": removed}
    ch_old = {(c.template_id, c.channel): c for c in old.channels}
    ch_new = {(c.template_id, c.channel): c for c in new.channels}
    channels = [{"template": n[0], "channel": n[1], "was": f"{ch_old[n].status}/{ch_old[n].level}" if n in ch_old else None,
                 "now": f"{ch_new[n].status}/{ch_new[n].level}" if n in ch_new else None}
                for n in sorted(set(ch_old) | set(ch_new))
                if n not in ch_old or n not in ch_new or (ch_old[n].status, ch_old[n].level) != (ch_new[n].status, ch_new[n].level)]
    # rebuilt = False: модель не ответила, и build_card оставил прежнюю карточку (новой версии нет)
    out = {"from_version": old.version, "to_version": new.version, "rebuilt": new.version != old.version,
           "blocks": blocks, "channels": channels}
    if (old.status, old.level) != (new.status, new.level):
        out["status"] = {"was": f"{old.status}/{old.level}", "now": f"{new.status}/{new.level}"}
    return out


def changes_text(ch: dict) -> str:
    """Короткая строка для ответа чата: что изменилось в выводах."""
    if not ch.get("rebuilt", True):
        return "Пересобрать не удалось: модель не ответила, выводы прежние."
    lv = {"low": "низкий", "medium": "средний", "high": "высокий"}
    def ru(sl):
        if not sl:
            return None
        st, level = sl.split("/")
        return f"{status_label(st, level).lower()}, уровень {lv.get(level, level)}"
    parts = []
    if st := ch.get("status"):
        parts.append(f"оценка: {ru(st['was'])} → {ru(st['now'])}")
    for c in ch["channels"]:
        parts.append(f"канал «{c['channel']}»: {ru(c['was']) or 'не было'} → {ru(c['now']) or 'убран'}")
    n_add = sum(len(b["added"]) for b in ch["blocks"].values())
    n_rem = sum(len(b["removed"]) for b in ch["blocks"].values())
    if n_add or n_rem:
        parts.append(f"выводов добавлено {n_add}, убрано {n_rem}")
    return ("Изменилось: " + "; ".join(parts) + ".") if parts else "Выводы не изменились."


# ── тексты ответов чата: только по-русски, без имён операций и внутренних id ──
def _cap(s: str) -> str:
    s = (s or "").strip()
    return s[:1].upper() + s[1:]


def result_text(done: list[str], failed: list[str], reason: str | None = None) -> str:
    """«Готово» — только про сделанное; несделанное — отдельной фразой с причиной."""
    out = []
    if done:
        out.append("Готово: " + "; ".join(done) + ".")
    if failed:
        out.append("Не сделано: " + "; ".join(failed) + ".")
    reason = (reason or "").strip()
    if reason and not done:
        out.append(_cap(reason))
    if not out:
        out.append("Не получилось понять, что изменить. Можно поднять или опустить тему в ленте, скрыть или вернуть тему, "
                   "показывать только важное, уточнить данные компании, создать, изменить или удалить свой шаблон. "
                   "Спросите «какие у меня настройки?», чтобы увидеть текущие.")
    return " ".join(out)


def draft_text(d: dict) -> str:
    """Черновик целиком словами: пользователь видит, что подтверждает (фронту не нужно отдельно его рисовать)."""
    if d.get("kind", "").startswith("delete_"):
        what = "шаблон" if d["kind"] == "delete_template" else "признак"
        return (f"удалить {what} «{d.get('title') or d.get('target')}»? Новые карточки перестанут его учитывать, "
                "готовые останутся как есть. Ответьте «применить», чтобы удалить, или «отмена»")
    pv = _preview(d)
    if not pv:
        return "черновик готов — ответьте «применить», чтобы сохранить, или «отмена»"
    head = "изменённый шаблон" if d.get("edit_of") else "черновик шаблона"
    lines = [f"{head} «{pv['title']}». Когда срабатывает: {pv['description'].strip()}"]
    lv = {"low": "низкий", "medium": "средний", "high": "высокий"}
    for r in pv.get("rules", []):
        lines.append(f"— {status_label(r['status'], r['level']).lower()} ({lv.get(r['level'], r['level'])} уровень), "
                     f"«{r['channel']}»: {r['because']}")
    lines.append("Ответьте «применить», чтобы сохранить, или «отмена»")
    return "\n".join(lines)


def draft_error_text(err: str | None) -> str:
    """Ошибка проверки черновика словами пользователя; подробности остаются в trace."""
    e = err or ""
    if "командный" in e:
        return e
    if "признака" in e and "нет в реестре" in e or "не существует" in e:
        return "в нём использованы данные о компании, которых у нас нет"
    if "story_key" in e:
        return "не удалось описать, как узнавать одно и то же событие"
    return "модель составила его с ошибкой"


def applied_text(res: dict) -> str:
    if res["applied"].startswith("delete_"):
        what = "шаблон" if res["applied"] == "delete_template" else "признак"
        return f"Готово: {what} «{res['title']}» удалён. Новые карточки его не учитывают, готовые остались как есть."
    if res["applied"] == "template":
        t = tpl.load_all().get(res["id"])
        what = f"шаблон «{t.title if t else res['id']}»" + (f" (версия {res['version']})" if res["version"] > 1 else "")
        return (f"Готово: {what} сохранён для вашей компании. "
                "Он начнёт работать со следующей подготовки ленты — карточки по новым новостям будут учитывать его.")
    return f"Готово: признак «{res.get('title') or res['name']}» сохранён для вашей компании."


NEGATION = re.compile(r"\b(нет|не\s+надо|не\s+нужно|не\s+сохран\w*|не\s+применя\w*|отмен\w*|стоп|передумал\w*)\b", re.I)
DRAFT_TTL = timedelta(minutes=30)


def draft_is_current(d: dict, conv: str | None) -> bool:
    """Согласие относится к черновику, только если он показан в этом же разговоре последним ответом и не старше
    30 минут. Иначе «ок» на другой вопрос применило бы забытый черновик (прогон 28.11: «ок» через два хода)."""
    try:
        age = datetime.now(timezone.utc) - datetime.fromisoformat(d["ts"])
    except (KeyError, TypeError, ValueError):
        return False
    if age > DRAFT_TTL:
        return False
    if conv is None:                     # прямой вызов без разговора (тесты, API без истории): хватает свежести
        return True
    # реплика пользователя, на которую показан черновик, сохраняется после него: она одна и есть «после черновика»
    return d.get("conv") == conv and store.user_turns_since(conv, d["ts"]) <= 1


def _preview(d: dict) -> dict:
    """Черновик шаблона как словарь: из make_draft приходит preview, из базы — только YAML."""
    if d.get("preview"):
        return d["preview"]
    if d.get("kind") == "template" and d.get("yaml"):
        try:
            return tpl.validate(d["yaml"]).model_dump()
        except Exception:
            return {}
    return {}


def _draft_name(d: dict) -> str:
    if d.get("kind", "").startswith("delete_"):
        return f"удаление {'шаблона' if d['kind'] == 'delete_template' else 'признака'} «{d.get('title') or d.get('target')}»"
    pv = _preview(d)
    what = "шаблона" if d.get("kind") == "template" else "признака"
    return f"черновик {what}" + (f" «{pv['title']}»" if isinstance(pv, dict) and pv.get("title") else "")


BLOCK_TEXT = {"what_happened": "что произошло", "why_important": "почему важно", "consequences": "последствия",
              "actions": "что сделать", "bank_view": "взгляд банка"}
HELP_TEXT = ("Я отвечаю на вопросы по новостям из ленты и по вашей компании со ссылками на источники. "
             "Ещё я могу:\n— поднять или опустить тему в ленте («больше про ставку»), скрыть или вернуть тему;\n"
             "— показывать только важное («только высокий уровень»), поменять порядок блоков в карточке;\n"
             "— уточнить данные о компании («у нас 120 сотрудников») или отменить уточнение;\n"
             "— пересобрать открытую карточку с учётом уточнений;\n"
             "— создать свой шаблон события («сделай шаблон про санкции на ПО»): я покажу черновик, "
             "сохраню после «применить»;\n"
             "— показать текущие настройки: «какие у меня настройки?».")


def settings_text(company_id: str, p: Profile) -> str:
    """Текущие настройки словами, без модели: что скрыто, что выше или ниже в ленте, свои шаблоны, правки о компании."""
    q = store.saved_profile(p.profile_id) or p
    temps = tpl.visible(store.company_keys(company_id))
    name = lambda t: f"«{temps[t].title}»" if t in temps else f"«{t}»"
    lines = [f"Фильтр по уровню: {MIN_LEVEL_TEXT[q.min_level]}."]
    muted = [t for t in q.muted_templates if t in temps]      # удалённый или чужой шаблон не показываем
    if muted:
        lines.append("Скрытые темы: " + ", ".join(name(t) for t in muted) + ".")
    ws = {t: v for t, v in q.channel_weights.items() if v != 1 and t in temps}
    if ws:
        lines.append("Темы выше или ниже в ленте: " + "; ".join(
            f"{name(t)} — {'выше' if v > 1 else 'ниже'} (вес {v:g})" for t, v in ws.items()) + ".")
    if q.focus_topics:
        lines.append("Особые темы (выше в ленте): " + ", ".join(f"«{t}»" for t in q.focus_topics) + ".")
    if q.muted_topics:
        lines.append("Скрыты новости со словами: " + ", ".join(f"«{t}»" for t in q.muted_topics) + ".")
    if q.block_order != Profile.model_fields["block_order"].default:
        lines.append("Порядок блоков в карточке: " + ", ".join(BLOCK_TEXT.get(b, b) for b in q.block_order) + ".")
    if q.pinned_events or q.hidden_events:
        lines.append(f"Закреплено новостей: {len(q.pinned_events)}, скрыто: {len(q.hidden_events)}.")
    own = [t.title for t in temps.values() if t.author.startswith("user:") and company_id in (t.scope or [])]
    if own:
        lines.append("Свои шаблоны компании: " + ", ".join(f"«{t}»" for t in own) + ".")
    feats = [f.title for f in features.load_all() if f.author.startswith("user:") and company_id in (f.scope or [])]
    if feats:
        lines.append("Свои признаки компании: " + ", ".join(f"«{t}»" for t in feats) + ".")
    ov = [o for o in store.overrides(company_id) if o.get("name") != "_revert"]
    if ov:
        rows = {r.name: r for r in data.context(company_id)[2]}
        lines.append("Уточнения о компании: " + "; ".join(
            f"№{o['version']} " + (str(o["value"]) if o["name"] == "user_notes"
                                   else f"{rows[o['name']].title if o['name'] in rows else o['name']} — {features._fmt(o['value'])}")
            for o in ov) + ".")
    if len(lines) == 1 and q.min_level == "low":
        lines.append("Других настроек пока нет: лента показывается как для всех с вашей ролью.")
    return "\n".join(lines)


def _chat(company_id: str, p: Profile, message: str, card_id: str | None = None, history: list | None = None,
          *, article: ProcessedArticle | None = None, conv: str | None = None) -> dict:
    trace = []
    deadline = time.monotonic() + CHAT_GENERATION_SECONDS
    pending = store.pending_draft(p.profile_id)
    try:
        route, _ = pl.ask("chat_router", message=message, pending=bool(pending), history=history, deadline=deadline)
    except llm.LLMError as e:              # нет ключа (replay) или обрыв провайдера: изменения — нет, ответ — поиском
        trace.append({"step": "route", "class": "question", "note": "модель недоступна — без классификации"})
        return answer_without_llm(company_id, message, card_id, trace, e, article=article)
    cls = route.get("class", "question")
    trace.append({"step": "route", "class": cls})
    if cls == "injection":
        return {"content": "Я могу отвечать только на вопросы по вашей ленте инсайтов и менять настройки через разрешённые операции.",
                "trace": trace}
    if cls == "smalltalk":
        return {"content": "Здравствуйте! Спросите о событии из ленты, уточните данные о компании или попросите изменить, что показывать.",
                "trace": trace}
    if cls == "confirm" and NEGATION.search(message):     # «отмена, не надо», «нет, не сохраняй» — не согласие
        cls = "reject"
        trace.append({"step": "route", "class": cls, "note": "в подтверждении есть отказ"})
    if cls == "reject":
        if not pending:
            return {"content": "Сейчас нет черновика, который ждёт подтверждения, — отменять нечего.", "trace": trace}
        store.save_draft(pending["draft_id"], pending["kind"], "rejected", store.draft_body(pending))
        trace.append({"step": "reject_draft", "draft_id": pending["draft_id"]})
        return {"content": f"Отменено: {_draft_name(pending)}. Ничего не изменилось.", "trace": trace}
    if cls == "settings":
        return {"content": settings_text(company_id, p), "trace": trace}
    if cls == "help":
        return {"content": HELP_TEXT, "trace": trace}
    if cls == "confirm" and not pending:
        return {"content": "Нет черновика, который ждёт подтверждения.", "trace": trace}
    if cls == "confirm" and not draft_is_current(pending, conv):
        # согласие могло относиться к другому вопросу: показываем черновик заново, применяем со следующего «применить»
        store.save_draft(pending["draft_id"], pending["kind"], "pending", store.draft_body(pending) | {"conv": conv})
        trace.append({"step": "stale_draft", "draft_id": pending["draft_id"]})
        return {"content": "Уточню, чтобы не сохранить лишнего: подтверждения всё ещё ждёт "
                           + draft_text(pending), "trace": trace}
    if cls == "confirm":
        try:
            res = apply_draft(pending["draft_id"])
        except Exception as e:
            store.save_draft(pending["draft_id"], pending["kind"], "rejected", store.draft_body(pending) | {"error": str(e)})
            trace.append({"step": "apply_draft", "draft_id": pending["draft_id"], "error": str(e)})
            return {"content": f"Не сохранено: {e}", "trace": trace}
        trace.append({"step": "apply_draft", "draft_id": pending["draft_id"], **res})
        return {"content": applied_text(res), "applied": res, "trace": trace}
    if cls == "preference":
        out, _ = pl.ask("chat_preference", message=message, templates=list(tpl.visible(store.company_keys(company_id)).values()),
                        history=history,
                        deadline=deadline)
        skipped = []
        q, done = apply_ops(p, out.get("ops", []) or [], skipped, company_id)
        trace.append({"step": "preference_ops", "ops": out.get("ops"), "applied": done, "skipped": skipped,
                      "profile_version": q.version})
        return {"content": result_text(done, skipped, out.get("reason")), "profile": q.model_dump(), "trace": trace}
    if cls == "change":
        rows = data.context(company_id)[2]
        editable = {f.name for f in features.load_all() if f.editable}
        out, _ = pl.ask("chat_change", message=message, features=[r for r in rows if r.name in editable],
                        locked=[r for r in rows if r.name not in editable], has_card=bool(card_id),
                        overrides=store.overrides(company_id), history=history, deadline=deadline,
                        own_templates=list(own_templates(company_id).values()), own_features=own_features(company_id))
        ops = out.get("ops", []) or []
        trace.append({"step": "change_ops", "ops": ops})
        parts, failed, extra = [], [], {}
        company_ops = [o for o in ops if o.get("op") in ("set_company_field", "add_company_note", "revert")]
        if company_ops:
            done = apply_company_ops(company_id, company_ops, by=p.profile_id, skipped=failed)
            parts += done
            trace.append({"step": "company_ops", "applied": done})
        for o in ops:
            if o.get("op") == "rebuild_card":
                if not card_id:
                    failed.append("чтобы перестроить карточку, откройте её и повторите просьбу")
                    continue
                prev = store.card(card_id)
                c = rebuild_card(card_id, o.get("instruction") or message, deadline=deadline)
                extra["changes"] = card_changes(prev, c)
                parts.append(f"карточка перестроена, версия {c.version}. {changes_text(extra['changes'])}"
                             if extra["changes"]["rebuilt"] else changes_text(extra["changes"]))
                extra["card"] = highlight(view(c, p) or ProfileView(profile_id=p.profile_id, profile_version=p.version,
                                                                     rank=0, card=c, blocks=p.block_order), p)
                trace.append({"step": "rebuild_card", "card_id": card_id, "version": c.version})
            elif o.get("op") in ("delete_template", "delete_feature"):
                kind = o["op"].split("_")[1]
                target = o.get(kind) or ""
                mine = ({i: t.title for i, t in own_templates(company_id).items()} if kind == "template"
                        else {f.name: f.title for f in own_features(company_id)})
                if target not in mine:
                    failed.append(f"«{target}» — не ваш {'шаблон' if kind == 'template' else 'признак'}: удалить можно только "
                                  "свои, а тему командного шаблона — скрыть в ленте")
                    continue
                d = make_delete_draft(kind, target, mine[target], company_id, p.profile_id, conv)
                extra["draft"] = d
                trace.append({"step": f"draft_delete_{kind}", "draft_id": d["draft_id"]})
                parts.append(draft_text(d))
            elif o.get("op") in ("add_template", "add_feature", "edit_template"):
                kind = "template" if o["op"].endswith("template") else "feature"
                base = o.get("template") if o["op"] == "edit_template" else None
                if o["op"] == "edit_template" and base not in own_templates(company_id):
                    failed.append(f"«{base}» — не ваш шаблон: изменить можно только свои. Можно сделать свой шаблон "
                                  "на эту тему или скрыть тему в ленте")
                    continue
                d = make_draft(kind, o.get("request") or message, company_id, p.profile_id, deadline=deadline, conv=conv,
                               base_id=base)
                extra["draft"] = d
                trace.append({"step": f"draft_{kind}", "draft_id": d["draft_id"], "status": d["status"], "error": d["error"]})
                what = "шаблона" if kind == "template" else "признака"
                if d["status"] == "pending":
                    parts.append(draft_text(d))
                else:
                    failed.append(f"черновик {what} не прошёл проверку ({draft_error_text(d['error'])}). "
                                  "Попробуйте описать просьбу проще или другими словами")
        if company_ops and card_id and not any(o.get("op") == "rebuild_card" for o in ops):
            # уточнили данные компании при открытой карточке — карточка сразу пересобирается на новых данных
            prev = store.card(card_id)
            try:
                c = rebuild_card(card_id, prev.instruction, deadline=deadline)
                extra["changes"] = card_changes(prev, c)
                extra["card"] = highlight(view(c, p) or ProfileView(profile_id=p.profile_id, profile_version=p.version,
                                                                     rank=0, card=c, blocks=p.block_order), p)
                parts.append(f"карточка пересобрана на новых данных, версия {c.version}. {changes_text(extra['changes'])}"
                             if extra["changes"]["rebuilt"] else "данные компании обновлены; " + changes_text(extra["changes"]))
                trace.append({"step": "rebuild_card", "card_id": card_id, "version": c.version, "reason": "company_ops"})
            except llm.LLMError as e:
                failed.append(f"карточку пересобрать не удалось ({llm.human_reason(e)}) — попросите позже")
        return {"content": result_text(parts, failed, out.get("reason")), **extra,
                "company": company_view(company_id)["features"] if company_ops else None, "trace": trace}
    return answer(company_id, message, card_id, trace, deadline=deadline, history=history, article=article)


def _article_sources(article: ProcessedArticle) -> list[Sentence]:
    if article.sentences:
        return [s.model_copy(update={"url": s.url or article.url}) for s in article.sentences[:24]]
    return [Sentence(id=f"news:{article.news_id}:summary", kind="news", doc=article.title,
                     text=article.summary or article.title, url=article.url, published_at=article.published_at)]


def today_text() -> str:
    """СЕГОДНЯ для промптов: AS_OF, если задан, иначе текущая дата (как в roles.build)."""
    return (datetime.fromisoformat(config.AS_OF) if config.AS_OF else datetime.now(timezone.utc)).strftime("%d.%m.%Y")


def _card_text(c: Card) -> str:
    known = tpl.load_all()
    parts = [x.text for blk in (c.what_happened, c.why_important, c.consequences, c.actions) for x in blk]
    parts += [f"{known[ch.template_id].title if ch.template_id in known else ''} {ch.channel} {ch.because}" for ch in c.channels]
    parts += [s.text for s in c.sources.values() if s.kind == "news"]
    return " ".join(parts)


QUESTION_CARDS, TOP_CARDS = 3, 2


def cards_for_question(company_id: str, message: str, hours: int = 720) -> list[Card]:
    """Карточки для вопроса без открытой карточки: до трёх, подходящих по словам вопроса (BM25 по основам слов),
    и две самые сильные по score — общий фон. Раньше брались только три сильнейшие, и вопрос про налоги шёл
    без карточки про налоги (прогон 28.11)."""
    cards = store.cards(company_id, hours)
    if not cards:
        return []
    from rank_bm25 import BM25Okapi
    q = sources.terms(message)
    scores = BM25Okapi([sources.terms(_card_text(c)) or ["_"] for c in cards]).get_scores(q) if q else [0] * len(cards)
    hits = [cards[i] for i in sorted(range(len(cards)), key=lambda i: -scores[i]) if scores[i] > 0][:QUESTION_CARDS]
    taken = {c.card_id for c in hits}
    rest = [c for c in cards if c.card_id not in taken][:TOP_CARDS]   # store.cards уже по score
    return hits + rest


def answer(company_id: str, message: str, card_id: str | None, trace: list, *, deadline: float | None = None,
           history: list | None = None, article: ProcessedArticle | None = None) -> dict:
    """Вопрос: источники карточки или выбранной публикации, профиль и аналитика банка."""
    srcs = {}
    selected = _article_sources(article) if article else []
    if card_id and (c := store.card(card_id)):
        srcs.update(c.sources)
    elif not article:
        for c in cards_for_question(company_id, message):
            srcs.update(c.sources)
    srcs.update(data.context(company_id)[1])
    srcs.update({s.id: s for s in sources.search_alfa(message, k=5)})
    al = pl.Aliases()
    # от новых к старым: при противоречии прогнозов модель должна видеть свежий первым
    other = sorted(srcs.values(), key=lambda s: s.published_at.timestamp() if s.published_at else 0, reverse=True)
    srcs.update({s.id: s for s in selected})
    short = al.wrap(selected + other)
    try:
        ans, meta = pl.ask("chat_answer", message=message, sources=short, history=history, deadline=deadline,
                           selected_news=article.title if article else None, today=today_text())
    except llm.LLMError as e:
        return answer_without_llm(company_id, message, card_id, trace, e, article=article)
    claims = []
    for x in ans.get("claims", []) or []:
        d = pl._claim(x)
        d["source_ids"] = [i for i in al.full(d["source_ids"]) if i in srcs]
        if d["kind"] in ("fact", "bank"):
            d["verified"] = sources.quote_found(d.get("quote"), d["source_ids"], srcs)
        claims.append(d)
    text = ans.get("answer", "")                       # метки [N1] в тексте расшифрованы в labels
    cited = sorted({i for d in claims for i in d["source_ids"]})
    if selected and not any(s.id in cited for s in selected):
        first = selected[0].id
        cited.insert(0, first)
        text = f"{text}\n\nВыбранная публикация [{al.to_short[first]}].".strip()
    trace.append({"step": "answer", "model": meta["model"], "sources_used": cited,
                  "unverified_quotes": sum(1 for d in claims if d.get("verified") is False)})
    return {"content": text, "claims": claims, "labels": {s: f for s, f in al.to_full.items() if f in cited},
            "citations": [{"id": i, "title": srcs[i].doc, "url": srcs[i].url, "quote": srcs[i].text,
                           "isBankAnalytics": srcs[i].kind == "alfa", "kind": srcs[i].kind} for i in cited],
            "disclaimer": config.DISCLAIMER, "trace": trace}


def answer_without_llm(company_id: str, message: str, card_id: str | None, trace: list, err: Exception,
                       *, article: ProcessedArticle | None = None) -> dict:
    """Ответ без модели: выводы открытой карточки и фрагменты аналитики банка, найденные поиском по вопросу, — дословно.
    Своих выводов не делает и это прямо говорит; изменения настроек без модели не разбираются."""
    srcs, lines, cited = {}, [], []
    c = store.card(card_id) if card_id else None
    if c:
        srcs.update(c.sources)
        for x in (c.why_important + c.bank_view)[:3]:
            lines.append(("Позиция Альфа-Банка: " if x.kind == "bank" else "Из карточки: ") + x.text)
            cited += [i for i in x.source_ids if i in srcs]
    elif article:
        for s in _article_sources(article)[:3]:
            srcs[s.id] = s
            lines.append(f"Из публикации «{article.title}»: «{s.text}»")
            cited.append(s.id)
    hits = [s for s in sources.search_alfa(message, k=8) if sources.readable(s.text)]   # мусор OCR с графиков — мимо
    for s in sources.drop_superseded(hits)[0][:3]:
        srcs[s.id] = s
        when = f", {s.published_at:%d.%m.%Y}" if s.published_at else ""
        lines.append(f"Альфа-Банк, {s.doc}{when}: «{s.text}»")
        cited.append(s.id)
    cited = list(dict.fromkeys(cited))
    trace.append({"step": "answer_without_llm", "reason": str(err)[:160], "sources_used": cited})
    head = ("Модель сейчас недоступна, поэтому ответ собран поиском по источникам — без выводов модели. "
            "Изменить настройки или данные компании сейчас нельзя.")
    return {"content": head + ("\n" + "\n".join(f"— {x}" for x in lines) if lines else "\nПо вопросу ничего не найдено."),
            "claims": [], "generated_by": "rules",
            "citations": [{"id": i, "title": srcs[i].doc, "url": srcs[i].url, "quote": srcs[i].text,
                           "isBankAnalytics": srcs[i].kind == "alfa", "kind": srcs[i].kind} for i in cited],
            "disclaimer": config.DISCLAIMER, "trace": trace}
