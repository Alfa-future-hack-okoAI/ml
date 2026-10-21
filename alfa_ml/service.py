"""Сервисный слой: обработка события из очереди, лента профиля, ответы в форме front-api.md, чат."""
import logging
from datetime import datetime, timezone

from alfa_ml import config, data, llm, sources, store
from alfa_ml import pipeline as pl
from alfa_ml import templates as tpl
from alfa_ml.contracts import Card, CollectedNews, Profile, ProfileView

log = logging.getLogger("alfa_ml")
LEVELS = {"low": 1, "medium": 2, "high": 3}
BUDGET_RUB = float(__import__("os").environ.get("LLM_BUDGET_RUB_PER_DAY", "300"))


# ── обработка новости: из очереди или ручной загрузки ───────────────────────
def handle_news(news: CollectedNews, event_id: str, companies: list[str] | None = None) -> dict:
    """Разбор → сохранение → сопоставление со всеми компаниями → карточки для топ-N. Возвращает сводку для лога."""
    a = pl.process_article(news, event_id=news.id)
    store.save_article(a)
    if a.importance < pl.TRIAGE_MIN or not a.templates:
        return {"news_id": a.news_id, "importance": a.importance, "cards": []}
    pool = companies or data.demo_companies()
    matches = sorted((pl.match(a, uid) for uid in pool), key=lambda m: -m.score)
    built = []
    for m in matches[:config.CARDS_PER_EVENT]:
        if m.score < config.MIN_MATCH_SCORE:
            break
        if llm.spent_today() > BUDGET_RUB:
            log.warning("дневной бюджет LLM %.0f ₽ исчерпан — карточки не строятся", BUDGET_RUB)
            break
        card = pl.build_card(a, m.company_id)
        store.save_card(card, a.published_at)
        built.append(card.card_id)
    return {"news_id": a.news_id, "importance": a.importance, "templates": [h.template_id for h in a.templates],
            "top_matches": [(m.company_id, m.score) for m in matches[:5]], "cards": built}


# ── лента профиля: одна карточка события × компании, подача — по профилю ────
def view(card: Card, p: Profile) -> ProfileView | None:
    if card.event_id in p.hidden_events or LEVELS[card.level] < LEVELS[p.min_level]:
        return None
    tids = {ch.template_id for ch in card.channels} or {f.name.split(":")[0] for f in card.factors}
    if tids and tids <= set(p.muted_templates):
        return None
    weight = max((p.channel_weights.get(t, 1.0) for t in tids), default=1.0)
    text = " ".join(c.text for blk in (card.what_happened, card.why_important, card.consequences) for c in blk).lower()
    focus = 1.25 if any(t.lower() in text for t in p.focus_topics) else 1.0
    pinned = 10.0 if card.event_id in p.pinned_events else 0.0
    rank = round(card.score * weight * focus * (0.8 + 0.2 * LEVELS[card.level]) + pinned, 3)
    return ProfileView(profile_id=p.profile_id, profile_version=p.version, rank=rank, card=card, blocks=p.block_order)


def feed_views(company_id: str, p: Profile, hours: int) -> list[ProfileView]:
    vs = [v for c in store.cards(company_id, hours) if (v := view(c, p))]
    return sorted(vs, key=lambda v: -v.rank)


PERIOD_HOURS = {"24h": 24, "3d": 72, "7d": 168}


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


def highlight(v: ProfileView) -> dict:
    """Карточка в форме highlights[] из front-api.md (+ полная карточка в поле card)."""
    c = v.card
    j = lambda claims: " ".join(x.text for x in claims)
    bank_docs = sorted({f"{c.sources[i].doc} ({c.sources[i].published_at:%d.%m.%Y})" if c.sources[i].published_at else c.sources[i].doc
                        for x in c.bank_view for i in x.source_ids if i in c.sources})
    all_ids = sorted({i for blk in (c.what_happened, c.why_important, c.consequences, c.actions, c.bank_view, c.hypotheses)
                      for x in blk for i in x.source_ids})
    return {
        "id": c.card_id, "relatedFeedItemId": c.event_id, "status": c.status, "level": c.level, "rank": v.rank,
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
            "reasoningBasis": {"companyFeatures": [f.why for f in c.factors], "sourceCitations": _src_out(c, all_ids)},
        },
        "blocksOrder": v.blocks, "disclaimer": c.disclaimer, "card": c.model_dump(mode="json"),
    }


def summary(company_id: str, p: Profile, period: str = "24h") -> dict:
    hours = PERIOD_HOURS.get(period, 24)
    vs = feed_views(company_id, p, hours)
    f, _ = data.context(company_id)
    return {
        "calculatedAt": datetime.now(timezone.utc).isoformat(),
        "profile": {"id": p.profile_id, "version": p.version, "role": p.role},
        "company": {"id": company_id, "okved": f"{f['okved_code']} {f['okved_name']}",
                    "tags": [data.SECTION_NAMES.get(f["okved_section"], ""), f["region"]] + (["ВЭД: " + ", ".join(f["fts_countries"])] if f["fts_countries"] else [])},
        "counters": {"highRisks": sum(v.card.status == "high_risk" for v in vs),
                     "opportunities": sum(v.card.status == "opportunity" for v in vs),
                     "totalEvents": len(store.articles(hours, 1))},
        "highlights": [highlight(v) for v in vs[:10]],
    }


def feed(company_id: str, p: Profile, period: str = "24h") -> list[dict]:
    hours = PERIOD_HOURS.get(period, 24)
    by_event = {v.card.event_id: v for v in feed_views(company_id, p, hours)}
    out = []
    for a in store.articles(hours, 1):
        v = by_event.get(a.event_id)
        out.append({"id": a.event_id, "type": "news", "title": a.title, "source": a.source, "url": a.url,
                    "publishedAt": a.published_at.isoformat() if a.published_at else None,
                    "status": v.card.status if v else "unaccounted", "rank": v.rank if v else 0.0,
                    "cardId": v.card.card_id if v else None, "importance": a.importance})
    return sorted(out, key=lambda x: (x["rank"], x["publishedAt"] or ""), reverse=True)


# ── чат: роутер → вопрос с цитатами / изменение профиля операциями из закрытого списка ──
def apply_ops(p: Profile, ops: list[dict]) -> tuple[Profile, list[str]]:
    known = tpl.load_all()
    q = p.model_copy(deep=True)
    done = []
    for op in ops:
        kind, t = op.get("op"), op.get("template")
        if kind == "weight" and t in known:
            q.channel_weights[t] = max(0.0, min(3.0, float(op.get("value", 1))))
            done.append(f"вес «{known[t].title}» = {q.channel_weights[t]}")
        elif kind == "mute" and t in known and t not in q.muted_templates:
            q.muted_templates.append(t); done.append(f"скрыта тема «{known[t].title}»")
        elif kind == "unmute" and t in q.muted_templates:
            q.muted_templates.remove(t); done.append(f"возвращена тема «{known[t].title}»")
        elif kind == "focus" and op.get("topic"):
            q.focus_topics.append(str(op["topic"])); done.append(f"фокус на «{op['topic']}»")
        elif kind == "block_order" and set(op.get("blocks", [])) <= set(p.block_order) and op.get("blocks"):
            q.block_order = op["blocks"] + [b for b in p.block_order if b not in op["blocks"]]; done.append("порядок блоков изменён")
        elif kind == "min_level" and op.get("value") in LEVELS:
            q.min_level = op["value"]; done.append(f"минимальный уровень — {op['value']}")
        elif kind in ("pin", "hide") and op.get("event_id"):
            (q.pinned_events if kind == "pin" else q.hidden_events).append(op["event_id"]); done.append(f"{kind} {op['event_id']}")
    if done:
        q.version = p.version + 1
        store.save_profile(q)
    return q, done


def chat(company_id: str, p: Profile, message: str, card_id: str | None = None) -> dict:
    trace = []
    route, _ = pl.ask("chat_router", message=message)
    cls = route.get("class", "question")
    trace.append({"step": "route", "class": cls})
    if cls == "injection":
        return {"content": "Я могу отвечать только на вопросы по вашей ленте инсайтов и менять настройки показа.", "trace": trace}
    if cls == "smalltalk":
        return {"content": "Здравствуйте! Спросите о событии из ленты или попросите изменить, что показывать.", "trace": trace}
    if cls == "preference":
        out, _ = pl.ask("chat_preference", message=message, templates=list(tpl.load_all().values()))
        q, done = apply_ops(p, out.get("ops", []) or [])
        trace.append({"step": "preference_ops", "ops": out.get("ops"), "applied": done, "profile_version": q.version})
        text = ("Готово: " + "; ".join(done) + f". Версия профиля {q.version}.") if done else \
               f"Не получилось перевести просьбу в настройку: {out.get('reason', '')}"
        return {"content": text, "profile": q.model_dump(), "trace": trace}
    # вопрос: источники — карточка (если открыта) + профиль компании + поиск по аналитике банка
    srcs = {}
    if card_id and (c := store.card(card_id)):
        srcs.update(c.sources)
    else:
        for c in store.cards(company_id, 168)[:3]:
            srcs.update(c.sources)
    srcs.update(data.context(company_id)[1])
    srcs.update({s.id: s for s in sources.search_alfa(message, k=5)})
    al = pl.Aliases()
    # от новых к старым: при противоречии прогнозов модель должна видеть свежий первым
    short = al.wrap(sorted(srcs.values(), key=lambda s: s.published_at.timestamp() if s.published_at else 0, reverse=True))
    ans, meta = pl.ask("chat_answer", message=message, sources=short)
    claims = []
    for x in ans.get("claims", []) or []:
        d = pl._claim(x)
        d["source_ids"] = [i for i in al.full(d["source_ids"]) if i in srcs]
        if d["kind"] in ("fact", "bank"):
            d["verified"] = sources.quote_found(d.get("quote"), d["source_ids"], srcs)
        claims.append(d)
    text = ans.get("answer", "")                       # метки [N1] в тексте расшифрованы в labels
    cited = sorted({i for d in claims for i in d["source_ids"]})
    trace.append({"step": "answer", "model": meta["model"], "sources_used": cited,
                  "unverified_quotes": sum(1 for d in claims if d.get("verified") is False)})
    return {"content": text, "claims": claims, "labels": {s: f for s, f in al.to_full.items() if f in cited},
            "citations": [{"id": i, "title": srcs[i].doc, "url": srcs[i].url, "quote": srcs[i].text,
                           "isBankAnalytics": srcs[i].kind == "alfa"} for i in cited],
            "disclaimer": config.DISCLAIMER, "trace": trace}
