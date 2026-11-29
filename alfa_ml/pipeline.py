"""Конвейер: новость → разбор → сопоставление с компаниями → карточка (агент с проверками)."""
import re
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache

import yaml
from jinja2 import Environment, StrictUndefined

from alfa_ml import config, data, llm, regions, reliability, sources
from alfa_ml import templates as tpl
from alfa_ml.expr import sector_hit
from alfa_ml.contracts import (Card, Channel, Claim, CollectedNews, EventValue, Factor, Match, ProcessedArticle,
                               Sentence, TableValue, TemplateHit, TraceStep)
from alfa_ml.expr import FUNCS, refs

_env = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
LEVELS = {"low": 1, "medium": 2, "high": 3}


@lru_cache(maxsize=1)
def prompts() -> dict:
    return yaml.safe_load((config.ROOT / "prompts" / "prompts.yaml").read_text(encoding="utf-8"))


def ask(name: str, *, deadline: float | None = None, **ctx) -> tuple[dict, dict]:
    """limits в prompts.yaml — поле → максимум знаков (место на экране). Не влезло — один переспрос с ошибкой,
    не влезло и после него — обрезка по слову: длина гарантирована."""
    p = prompts()[name]
    limits = p.get("limits") or {}
    system = p["system"] + "".join(f"\nПоле {k} — не длиннее {n} знаков с пробелами." for k, n in limits.items())
    user = _env.from_string(p["user"]).render(**ctx)
    out, meta = llm.ask_json(p["role"], system, user, deadline=deadline)
    over = _over_limits(out, limits)
    if over:
        try:
            out2, meta = llm.ask_json(p["role"], system, user + "\nИСПРАВЬ длину, смысл сохрани: " + "; ".join(
                f"{k} — {m} знаков при лимите {n}" for k, m, n in over), deadline=deadline)
            out = out2 if isinstance(out2, dict) else out
        except llm.LLMError:
            pass
        _cut_to_limits(out, limits)
    return out, meta


def _limit_slots(out, path: str):
    """Пути вида «risks», «for_you[].text»: (контейнер, ключ) для каждого найденного значения."""
    head, _, rest = path.partition(".")
    key = head.removesuffix("[]")
    if not isinstance(out, dict) or key not in out:
        return
    if head.endswith("[]"):
        for x in out[key] if isinstance(out[key], list) else []:
            yield from _limit_slots(x, rest)
    elif rest:
        yield from _limit_slots(out[key], rest)
    elif isinstance(out[key], str):
        yield out, key


def _over_limits(out, limits: dict) -> list[tuple[str, int, int]]:
    return [(k, len(c[f]), n) for k, n in limits.items() for c, f in _limit_slots(out, k) if len(c[f]) > n]


def _cut_to_limits(out, limits: dict):
    for k, n in limits.items():
        for c, f in _limit_slots(out, k):
            if len(c[f]) > n:
                c[f] = c[f][:n - 1].rsplit(" ", 1)[0].rstrip(" ,;:—-") + "…"


class Trace:
    def __init__(self):
        self.steps: list[TraceStep] = []

    def add(self, step, t0, summary="", status="ok", **detail):
        self.steps.append(TraceStep(step=step, status=status, summary=summary, detail=detail,
                                    duration_ms=int((time.time() - t0) * 1000)))


# ── 1. разбор новости ───────────────────────────────────────────────────────
TRIAGE_MIN = 3   # ниже — новость не идёт в полный разбор (бюджет: дешёвая модель по заголовку)


MODALITIES = ("decision", "data", "plan", "forecast", "rumor", "unknown")


def _sentences(news: CollectedNews):
    text = news.content or news.rss_description or ""
    return sources.split(f"news:{news.id}", "news", news.title, f"{news.title}.\n{text}",
                         url=news.url, published_at=news.published_at)[:60]   # ~60 предложений хватает, дальше — хвосты статей


def process_article(news: CollectedNews, event_id: str | None = None, sents: list[Sentence] | None = None) -> ProcessedArticle:
    """sents — уже нарезанные предложения (переразбор новости, сохранённой без модели: ID предложений не меняются).
    В общий разбор идут только командные шаблоны: шаблон пользователя извлекается отдельно, для его компании
    (with_user_templates)."""
    sents = sents or _sentences(news)
    text = news.content or news.rss_description or " ".join(s.text for s in sents[1:])
    try:
        tri, _ = ask("triage", title=news.title, lead=(news.rss_description or text)[:400])
        imp = max(1, min(5, int(tri.get("importance", 1))))
    except llm.LLMError as e:
        return rules_article(news, event_id, sents, reason=llm.human_reason(e))
    except (ValueError, TypeError):   # кривой JSON («importance»: «высокая») — как отказ модели, а не потеря новости
        return rules_article(news, event_id, sents, reason="модель вернула ответ не той формы")
    if imp < TRIAGE_MIN:
        return ProcessedArticle(news_id=news.id, event_id=event_id or news.id, title=news.title, url=news.url,
                                published_at=news.published_at, source=news.source, summary=news.title,
                                importance=imp)
    store = {s.id: s for s in sents}
    try:
        out, _meta = ask("process_article", sentences=sents, templates=tpl.team_templates())
        return _parsed_article(news, event_id, out, sents, store)
    except llm.LLMError as e:
        return rules_article(news, event_id, sents, reason=llm.human_reason(e))
    except (ValueError, TypeError, AttributeError):   # ответ не той формы
        return rules_article(news, event_id, sents, reason="модель вернула ответ не той формы")


_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def number_in_quote(value, quote: str | None) -> bool:
    """Число таблицы должно стоять в своей цитате: модель считала проценты в уме («−3,75 коп.» → −0,0308 %,
    «на 10,1 коп.» → 0,083 % вместо 0,84 %; tools/eval_extract.py, 24.11). Допустимы 0 («ставку сохранили»)
    и базисные пункты в процентных пунктах («на 25 б.п.» → −0,25)."""
    v = abs(float(value))
    if v == 0:
        return True
    nums = [float(n.replace(",", ".")) for n in _NUM.findall((quote or "").replace(" ", "").replace(" ", ""))]
    return any(abs(v - n) < 1e-9 or abs(v * 100 - n) < 1e-9 for n in nums)


def _hits(out: dict, store: dict, known: dict) -> list[TemplateHit]:
    hits = []
    for h in out.get("templates", []) or []:
        t = known.get(h.get("id"))
        if not t:
            continue
        enums = {f.name: f.values for f in t.table if f.type == "enum" and f.values}
        numbers = {f.name for f in t.table if f.type == "number"}
        table = []
        for v in h.get("table", []) or []:
            ids = [i for i in v.get("source_ids", []) or [] if i in store]
            ok = sources.quote_found(v.get("quote"), ids, store)
            val = v.get("value") if ok else None
            if v.get("name") in enums and val not in enums[v["name"]]:
                val = None    # «mixed» вне списка значений: правила его не ждут, а story_key склеивал бы по нему
            if v.get("name") in numbers and val is not None and (
                    isinstance(val, bool) or not isinstance(val, (int, float)) or not number_in_quote(val, v.get("quote"))):
                val = None    # число, которого нет в цитате, — посчитано в уме
            # значение без найденной цитаты в таблицу не берём: правила не должны срабатывать на выдумке
            table.append(TableValue(name=v.get("name", ""), value=val,
                                    source_ids=ids if ok else [], quote=v.get("quote") if ok else None))
        hits.append(TemplateHit(template_id=t.id, template_version=t.version,
                                confidence=max(0.0, min(1.0, float(h.get("confidence", 0.5)))), table=table))
    return hits


# Поля-толкования, на которых срабатывают правила, — только их сверяет вторая модель. Замер на 66 размеченных
# новостях (tools/eval_extract.py --check-table, 24.11): на этих полях поймано 11 неверных значений, зря обнулено 2;
# на остальных (страны, отрасли, числа, ставка, effect) проверка обнуляла верного больше, чем ловила неверного (28 против 11).
TABLE_CHECK_FIELDS = {"signal", "demand_move", "burden"}


def check_tables(hits: list[TemplateHit], *, deadline: float | None = None) -> tuple[list[TemplateHit], list[dict]]:
    """Вторая модель сверяет каждое непустое значение таблицы с его цитатой: цитата настоящая (это проверил код),
    но модель разбора её толкует («цены производителей выросли» → «спрос растёт»; tools/eval_extract.py, 24.11).
    Не подтверждено — значение становится пустым, правило по нему молчит. Модель не ответила — таблица как есть.
    Возвращает таблицы и список отклонённых значений с причиной."""
    known = tpl.load_all()
    items = []
    for h in hits:
        desc = {f.name: f.description for f in known[h.template_id].table} if h.template_id in known else {}
        for v in h.table:
            if v.name in TABLE_CHECK_FIELDS and v.value not in (None, "unknown", "none") and v.quote:
                items.append((v, {"template": h.template_id, "name": v.name, "description": desc.get(v.name, ""),
                                  "value": v.value, "quote": v.quote}))
    if not items:
        return hits, []
    try:
        out, _ = ask("check_table", values=[d for _, d in items], deadline=deadline)
    except llm.LLMError:
        return hits, []
    rejected = []
    for x in out.get("verdicts", []) or []:
        i = x.get("i") if isinstance(x, dict) else None
        if isinstance(i, int) and 0 <= i < len(items) and x.get("ok") is False:
            v, d = items[i]
            rejected.append({**d, "reason": str(x.get("reason", ""))[:200]})
            v.value, v.source_ids, v.quote = None, [], None
    return hits, rejected


def _parsed_article(news, event_id, out: dict, sents, store) -> ProcessedArticle:
    hits = _hits(out, store, {t.id: t for t in tpl.team_templates()})
    hits, _rejected = check_tables(hits)
    mod = out.get("modality") if out.get("modality") in MODALITIES else "unknown"
    return ProcessedArticle(
        news_id=news.id, event_id=event_id or news.id, title=news.title, url=news.url,
        published_at=news.published_at, source=news.source, summary=out.get("summary", news.title),
        importance=max(1, min(5, int(out.get("importance", 1)))),
        okved_sections=[s for s in out.get("okved_sections", []) if s in data.SECTION_NAMES],
        regions=out.get("regions", []) or [], countries=[c.upper() for c in out.get("countries", []) or []],
        entities=out.get("entities", []) or [], templates=hits, sentences=sents, modality=mod)


def rules_article(news: CollectedNews, event_id: str | None = None, sents: list[Sentence] | None = None,
                  reason: str | None = None) -> ProcessedArticle:
    """Разбор без модели: шаблоны — по ключевым словам из их YAML, таблица пустая (значения без цитаты не берём),
    поэтому сработают только правила, которые смотрят на признаки компании. Важность 3 — новость дошла до разбора.
    parsed_by = rules: такую новость переразбирает service.reparse_pending, когда модель снова отвечает."""
    sents = sents or _sentences(news)
    low = f"{news.title} {news.content or news.rss_description or ' '.join(s.text for s in sents)}".lower()
    hits = [TemplateHit(template_id=t.id, template_version=t.version,
                        confidence=min(1.0, 0.3 + 0.1 * sum(k.lower() in low for k in t.keywords)),
                        table=[TableValue(name=f.name, value=None) for f in t.table])
            for t in tpl.team_templates() if any(k.lower() in low for k in t.keywords)]
    return ProcessedArticle(news_id=news.id, event_id=event_id or news.id, title=news.title, url=news.url,
                            published_at=news.published_at, source=news.source, summary=news.title,
                            importance=3, templates=hits, sentences=sents, parsed_by="rules",
                            parse_note=f"Новость разобрана без модели: {reason or 'модель недоступна'}. "
                                       "Значения из текста (ставка, курс, направление) не извлечены; "
                                       "новость будет переразобрана, когда модель снова ответит.")


def reparse(a: ProcessedArticle) -> ProcessedArticle:
    """Переразбор новости, сохранённой без модели, по её же предложениям: ID предложений и ссылки на них не меняются."""
    news = CollectedNews(id=a.news_id, source=a.source, external_id=a.url or a.news_id, title=a.title, url=a.url,
                         published_at=a.published_at)
    return process_article(news, a.event_id, sents=a.sentences)


def with_user_templates(a: ProcessedArticle, company: dict) -> ProcessedArticle:
    """Шаблоны пользователей этой компании извлекаются отдельным вызовом и только для неё: в общий разбор
    (и в промпт всех новостей) они не попадают. Новость-кандидат — та, где есть ключевое слово шаблона.
    Ответ модели кэшируется (llm_cache), повторный запрос бесплатен. Модель недоступна — новость без них."""
    own = [t for t in tpl.load_all().values() if t.author != "team" and tpl.applies(t, company)]
    if not own or a.parsed_by == "rules" or not a.sentences:
        return a
    low = " ".join(s.text for s in a.sentences).lower()
    todo = [t for t in own if any(k.lower() in low for k in t.keywords)]
    if not todo:
        return a
    store = {s.id: s for s in a.sentences}
    try:
        out, _ = ask("process_article", sentences=a.sentences, templates=todo)
        extra = _hits(out, store, {t.id: t for t in todo})
    except (llm.LLMError, ValueError, TypeError, AttributeError):
        return a
    have = {h.template_id for h in a.templates}
    return a.model_copy(update={"templates": a.templates + [h for h in extra if h.template_id not in have]})


# ── 2. сопоставление с компанией (детерминированно, по шаблонам) ────────────
def _article_ctx(a: ProcessedArticle, c: dict) -> dict:
    share = FUNCS["share"]
    cp = max(share(c.get("buyers"), a.okved_sections), share(c.get("suppliers"), a.okved_sections))
    return {"okved_hit": c["okved_section"] in a.okved_sections, "okved_n": len(a.okved_sections), "region_hit": regions.hit(a, c),
            "counterparty_hit": cp, "countries": a.countries, "importance": a.importance, "modality": a.modality}


def _table(hit: TemplateHit) -> dict:
    return {v.name: v.value for v in hit.table}


# Ниже этой уверенности шаблон — побочная тема новости («ЦБ сохранил ставку» одной фразой в новости о курсе рубля):
# правила без признаков компании (uses: []) — «ставка влияет на всех» — не срабатывают. Held-out 29.11: такая новость
# дала 42 ложные карточки у компаний без ВЭД и кредитов.
SIDE_MENTION = 0.7


def _no_event(hit: TemplateHit) -> bool:
    """Тема шаблона узнана, а событие не извлечено: все поля таблицы пусты или «unknown». Тогда правила шаблона,
    которые смотрят только на профиль компании («ставка влияет на всех», «есть зарплатный проект»), срабатывали
    на любой новости темы — Северный морской путь, Россельхознадзор, субсидии авиаперелётов (held-out 29.11:
    17 из 39 ложных карточек). Запасной шаблон generic не пропускается: его связь — разделы ОКВЭД самой новости."""
    return hit.template_id != "generic" and all(v.value in (None, "", "unknown") for v in hit.table)


def rank_key(m: Match, a: ProcessedArticle) -> tuple:
    """Порядок новостей для компании: балл связи, при равном балле — важность, затем свежесть. Раньше равные баллы
    (у большинства компаний 2–4 в первой десятке, held-out 29.11) расставлялись по event_id, то есть случайно."""
    return -m.score, -a.importance, -(a.published_at.timestamp() if a.published_at else 0), a.event_id


def match(a: ProcessedArticle, uid: str, company: dict | None = None) -> Match:
    c = company or data.context(uid)[0]
    actx = _article_ctx(a, c)
    factors = []
    known = tpl.load_all()
    for hit in a.templates:
        t = known.get(hit.template_id)
        if not t or not tpl.applies(t, c) or _no_event(hit):
            continue
        for b in t.relevance:
            try:
                if not b.uses and hit.confidence < SIDE_MENTION:
                    continue        # правило «касается всех» — только когда новость в основном об этом
                if tpl.evaluate(b.when, c, _table(hit), {}, actx):
                    factors.append(Factor(name=f"{t.id}: {b.why}", weight=round(b.weight * hit.confidence, 3),
                                          source_ids=tpl.source_ids_for(c, b.uses), why=b.why))
            except Exception:
                continue
    raw = sum(f.weight for f in factors)
    tr = reliability.tier(a.source, a.url)       # надёжность источника (reliability.yaml) — множитель, виден фактором
    if factors and tr["weight"] != 1:
        factors.append(Factor(name=f"источник: {tr['title']}", weight=0.0,
                              why=f"Источник новости — {tr['title'].lower()}: балл связи × {tr['weight']:g}"))
    score = round(min(1.0, raw) * (0.4 + 0.15 * a.importance) * tr["weight"], 3)   # важность новости 1–5 масштабирует связь
    return Match(event_id=a.event_id, company_id=uid, score=score, factors=factors)


def channels(a: ProcessedArticle, uid: str, company: dict) -> list[Channel]:
    actx = _article_ctx(a, company)
    out = []
    known = tpl.load_all()
    for hit in a.templates:
        t = known.get(hit.template_id)
        if not t or not tpl.applies(t, company) or _no_event(hit):
            continue
        table = _table(hit)
        calc = {}
        for name, expr in t.calculations.items():
            try:
                calc[name] = tpl.evaluate(expr, company, table, calc, actx)
            except Exception:
                calc[name] = None
        table_ids = [i for v in hit.table for i in v.source_ids]
        for n, r in enumerate(t.rules):
            try:
                fired = tpl.evaluate(r.when, company, table, calc, actx)
            except Exception:
                fired = False
            if fired:
                names = {"c": company, "t": table, "x": calc, "a": actx}
                inputs = {f"{v}.{k}": _plain(names[v].get(k)) for v, k in sorted(refs(r.when)) if v in names}
                level = reliability.shift_level(r.level, a.modality)     # прогноз и слух — на ступень ниже
                because = r.because if level == r.level else                     f"{r.because} (это {reliability.modality(a.modality)['title'].lower()}, а не решение: уровень {r.level} → {level})"
                out.append(Channel(template_id=t.id, channel=r.channel, status=r.status, level=level,
                                   because=because, when=r.when, inputs=inputs,
                                   source_ids=tpl.source_ids_for(company, r.uses) + table_ids + [f"template:{t.id}@v{t.version}:rule:{n}"]))
    return out


# ── 3. агент карточки: план → инструменты → черновик → проверки → ≤1 доработка ──
def _plain(v):
    return dict(v) if isinstance(v, dict) else v


def _template_sentence(ch: Channel) -> list[Sentence]:
    out = []
    vals = ", ".join(f"{k} = {v}" for k, v in ch.inputs.items())
    for i in ch.source_ids:
        if i.startswith("template:"):
            t = tpl.load_all().get(ch.template_id)
            out.append(Sentence(id=i, kind="template", doc=f"Шаблон «{t.title if t else ch.template_id}»",
                                text=f"Правило «{ch.channel}»: {ch.because}. Условие «{ch.when}» выполнено: {vals}."))
    return out


_ALIAS_IN_TEXT = re.compile(r"\s*[\[(](?:[NCBTPXU]\d+(?:\s*[,;]\s*)?)+[\])]")


def clean_text(text: str) -> str:
    """Убрать из текста карточки внутренние метки источников «(N11)», «[B2, C3]»: ссылки лежат в source_ids."""
    return _ALIAS_IN_TEXT.sub("", text or "").strip()


class Aliases:
    """Короткие ID источников для промпта (N1, C2, B3, T1): модели искажают длинные UUID в ID,
    и ссылка теряется. В карточку попадают полные ID."""
    PREFIX = {"news": "N", "company": "C", "user": "U", "alfa": "B", "template": "T", "profile": "P", "calc": "X"}

    def __init__(self):
        self.to_full, self.to_short, self._n = {}, {}, {}

    def wrap(self, sents: list[Sentence]) -> list[Sentence]:
        out = []
        for s in sents:
            if s.id not in self.to_short:
                p = self.PREFIX[s.kind]
                self._n[p] = self._n.get(p, 0) + 1
                short = f"{p}{self._n[p]}"
                self.to_short[s.id], self.to_full[short] = short, s.id
            out.append(s.model_copy(update={"id": self.to_short[s.id]}))
        return out

    def full(self, ids) -> list[str]:
        ids = ids if isinstance(ids, list) else [ids]
        return [self.to_full.get(str(i).strip("[] "), str(i)) for i in ids]


CARD_GENERATION_SECONDS = 165  # Insight waits up to 180 seconds for ML.
BANK_QUERY_SECONDS = 15


def build_card(a: ProcessedArticle, uid: str, instruction: str | None = None, prev: Card | None = None,
               *, deadline: float | None = None) -> Card:
    """instruction — уточнение пользователя из чата («подробнее про импорт из Китая»); prev — прежняя версия карточки.
    Срок карточки — меньшее из CARD_GENERATION_SECONDS (потолок ожидания Insight) и config.CARD_DEADLINE_S (p95 × 1,5):
    после него вызовы модели не начинаются, карточка собирается из того, что есть. Срок выше по стеку (чат,
    llm.op_deadline) llm.ask_json тоже учитывает."""
    tr = Trace()
    card_deadline = time.monotonic() + min(CARD_GENERATION_SECONDS, config.CARD_DEADLINE_S)
    deadline = card_deadline if deadline is None else min(deadline, card_deadline)
    t0 = time.time()
    company, company_src, rows = data.context(uid)
    m = match(a, uid, company)
    chans = channels(a, uid, company)
    tr.add("plan", t0, f"шаблоны: {[h.template_id for h in a.templates]}; каналов сработало: {len(chans)}"
           + (f"; уточнение пользователя: {instruction}" if instruction else ""),
           templates=[h.template_id for h in a.templates], channels=[c.channel for c in chans],
           factors=[f.name for f in m.factors], instruction=instruction,
           company_features=len(rows), overrides=[r.name for r in rows if r.origin == "user"])

    # инструмент: аналитика банка; если пусто — агент переформулирует запрос (адаптация)
    t0 = time.time()
    known = tpl.load_all()
    query = " ".join(known[h.template_id].bank_query for h in a.templates if h.template_id in known).strip() or a.summary
    bank = sources.search_alfa(query, k=6)
    status = "ok"
    if len(bank) < 2:
        try:
            new_q, _ = ask("bank_query", summary=a.summary, query=query,
                           deadline=min(deadline, time.monotonic() + BANK_QUERY_SECONDS))
            bank = sources.search_alfa(new_q.get("query", a.summary), k=6)
            status, query = "revised", f"{query} → {new_q.get('query')}"
        except llm.LLMError:                  # модель недоступна — остаётся то, что нашёл первый поиск
            status = "skipped"
    tr.add("search_bank_analytics", t0, f"запрос: {query}; найдено {len(bank)}", status=status,
           found=[s.id for s in bank])
    bank = _fresh_bank(bank, tr)

    today_dt = datetime.fromisoformat(config.AS_OF) if config.AS_OF else datetime.now(timezone.utc)
    t0 = time.time()
    later = later_news(a, today_dt)
    tr.add("later_news", t0, f"позже вышло: {len({s.doc for s in later})} новостей", found=[s.id for s in later])
    store: dict[str, Sentence] = {s.id: s for s in a.sentences}
    store.update({s.id: s for s in later})
    store.update(company_src)
    store.update({s.id: s for s in bank})
    for ch in chans:
        store.update({s.id: s for s in _template_sentence(ch)})

    guidance = " ".join(known[h.template_id].card_guidance for h in a.templates if h.template_id in known)
    al = Aliases()
    p_news, p_company, p_bank = al.wrap(a.sentences[:25]), al.wrap(list(company_src.values())), al.wrap(bank)
    p_later = al.wrap(later)
    p_chans = []
    for ch in chans:
        al.wrap([store[i] for i in ch.source_ids if i in store])
        p_chans.append(ch.model_copy(update={"source_ids": [al.to_short.get(i, i) for i in ch.source_ids]}))
    feedback: list[str] = []
    best = None
    first_attempt_started = time.monotonic()
    for attempt in (1, 2):
        if attempt == 2:
            now = time.monotonic()
            if deadline - now < now - first_attempt_started:
                tr.add("replan", time.time(), "не хватит времени на повторную генерацию и проверку", status="skipped")
                break
            p_news, p_bank = _replan(a, best[0], bank, store, al, p_news, p_bank, query, tr, deadline)
        t0 = time.time()
        try:
            # дата нужна модели, чтобы прогноз банка о прошедшем событии («пауза 23 октября») не звучал как текущий
            today = today_dt.strftime("%d.%m.%Y")
            draft, meta = ask("card", today=today, news=p_news, later=p_later, company=p_company, channels=p_chans,
                              bank=p_bank, guidance=guidance, feedback=feedback, instruction=instruction,
                              deadline=deadline)
        except llm.LLMError as e:
            if best is not None:              # первая попытка есть — оставляем её
                tr.add("draft_card", t0, f"попытка {attempt}: модель недоступна — остаётся попытка 1", status="error",
                       error=str(e)[:200])
                break
            if (prev is not None and prev.generated_by == "llm" and instruction == prev.instruction
                    and (uid.startswith("U_") or prev.context_version == data.context_version(uid))):
                # Пересборка без нового уточнения (смена контекста, «отчёт за период», вход пользователя): карточка
                # модели лучше карточки правил — остаётся она. Иначе после дедлайна каждый клик портил бы демо.
                return prev
            tr.add("draft_card", t0, "модель недоступна — карточка собрана правилами шаблонов", status="error",
                   error=str(e)[:200])
            return _rules_card(a, uid, m, chans, bank, store, rows, prev, instruction, tr)
        blocks = {}
        for k in ("what_happened", "why_important", "consequences", "actions", "bank_view"):
            blocks[k] = []
            for x in draft.get(k, []) or []:
                try:     # одно утверждение не той формы (text: null, список вместо строки) не роняет всю карточку
                    d = _claim(x)
                    d["source_ids"] = al.full(d["source_ids"])
                    for link in d["chain"]:
                        link["source_ids"] = al.full(link["source_ids"])
                        link["text"] = clean_text(link["text"])
                    d["text"] = clean_text(d["text"])
                    blocks[k].append(Claim(**d))
                except (ValueError, TypeError, AttributeError):
                    continue
        tr.add("draft_card", t0, f"попытка {attempt}", model=meta["model"], cached=meta["cached"])

        # проверка 1 — кодом: дословность цитат, существование источников
        t0 = time.time()
        feedback = []
        for k, claims in blocks.items():
            for cl in claims:
                cl.source_ids = [i for i in cl.source_ids if i in store]
                for link in cl.chain:
                    link.source_ids = [i for i in link.source_ids if i in store]
                # источники звеньев — и источники вывода: так они попадают в карточку и в citations
                cl.source_ids = list(dict.fromkeys(cl.source_ids + [i for link in cl.chain for i in link.source_ids]))
                if why := chain_problem(cl):
                    feedback.append(f"«{cl.text[:80]}»: цепочка — {why}")
                if m_ := JARGON.search(" ".join([cl.text] + [link.text for link in cl.chain])):
                    feedback.append(f"«{cl.text[:80]}»: служебное или английское слово «{m_.group(0)}» — перепиши по-русски")
                if cl.kind in ("fact", "bank"):
                    cl.verified = sources.quote_found(cl.quote, cl.source_ids, store)
                    if not cl.verified:
                        feedback.append(f"«{cl.text[:80]}»: цитата не найдена дословно в {[al.to_short.get(i, i) for i in cl.source_ids]}")
                    if cl.kind == "bank" and not all(i.startswith("alfa:") for i in cl.source_ids):
                        feedback.append(f"«{cl.text[:80]}»: kind=bank допустим только со ссылкой на аналитику Альфа-Банка")
                        cl.verified = False
                elif not cl.source_ids:
                    feedback.append(f"«{cl.text[:80]}»: у вывода нет источников")
        tr.add("check_quotes", t0, f"замечаний: {len(feedback)}", status="ok" if not feedback else "revised",
               issues=list(feedback))   # копия: дальше в feedback дописывает проверка опоры

        # проверка 2 — LLM другой модели: подтверждают ли источники утверждения
        t0, n_quote = time.time(), len(feedback)
        flat = [c for k in blocks for c in blocks[k]]
        try:
            used = sorted({i for c in flat for i in c.source_ids})
            short = lambda ids: [al.to_short.get(i, i) for i in ids]
            short_claims = [c.model_copy(update={"source_ids": short(c.source_ids),
                                                 "chain": [link.model_copy(update={"source_ids": short(link.source_ids)})
                                                           for link in c.chain]}) for c in flat]
            verdict, meta = ask("check", sources=al.wrap([store[i] for i in used]), claims=short_claims,
                                deadline=deadline)
            for v in verdict.get("verdicts", []):
                i = v.get("i")
                if isinstance(i, int) and 0 <= i < len(flat):
                    flat[i].grounded = bool(v.get("grounded"))
                    if not flat[i].grounded:
                        feedback.append(f"«{flat[i].text[:80]}»: не подтверждается источниками — {v.get('reason', '')}")
            tr.add("check_grounding", t0, f"не подтверждено: {sum(1 for c in flat if c.grounded is False)}",
                   status="ok" if all(c.grounded is not False for c in flat) else "revised", model=meta["model"],
                   issues=feedback[n_quote:])
        except llm.LLMError as e:
            if best is not None:
                tr.add("check_grounding", t0, "проверка повторной версии недоступна — остаётся первый вариант",
                       status="error", error=str(e))
                break
            tr.add("check_grounding", t0, "проверка недоступна — карточка пропущена без неё", status="error", error=str(e))
        # доработка может выйти хуже исходника — оставляем версию с меньшим числом замечаний
        if best is None or len(feedback) < best[1]:
            best = (blocks, len(feedback))
        if not feedback:
            break
    blocks = best[0]
    tr.add("select_version", time.time(), f"выбрана версия с {best[1]} замечаниями")

    # непроверенное не показываем как факт: цитата не нашлась дословно → это уже не факт, а вывод модели
    # (метка AI, цитата убирается); без источников — отбрасываем; неподтверждённые выводы — в гипотезы
    hyp = []
    for k in blocks:
        kept = []
        for c in blocks[k]:
            if c.kind == "fact" and c.grounded is False:
                if k != "what_happened":        # «факт» в «Почему важно» — вывод о компании: не подтверждён → гипотеза
                    c.kind, c.quote = "ai", None
                elif not quote_as_fact(c):
                    continue
            if c.kind in ("fact", "bank") and not c.verified:
                if not c.source_ids:
                    continue
                c.kind, c.quote = "ai", None
            elif c.kind == "bank" and c.grounded is False:   # цитата есть, но пересказ из неё не следует
                c.kind, c.quote = "ai", None
            if c.kind == "ai" and k != "actions" and (c.grounded is False or chain_problem(c)):
                c.kind = "hypothesis"           # не подтверждено проверкой или цепочка рвётся — это предположение
                hyp.append(c)
                continue
            kept.append(c)
        blocks[k] = kept
    used = {i for k in blocks for c in blocks[k] for i in c.source_ids} | {i for c in hyp for i in c.source_ids}
    used |= {i for ch in chans for i in ch.source_ids} | {i for f in m.factors for i in f.source_ids}
    top = max(chans, key=lambda c: LEVELS[c.level], default=None)
    event_table = [EventValue(template_id=h.template_id, name=v.name, value=v.value, quote=v.quote, source_ids=v.source_ids)
                   for h in a.templates for v in h.table]
    return Card(card_id=f"card_{a.event_id}_{uid}", version=(prev.version + 1) if prev else 1,
                event_id=a.event_id, company_id=uid, context_version=data.context_version(uid), instruction=instruction,
                status=top.status if top else "unaccounted", level=top.level if top else "low", score=m.score,
                **blocks, hypotheses=hyp, channels=chans, factors=m.factors,
                sources={i: store[i] for i in sorted(used) if i in store}, company_features=rows, event_table=event_table,
                disclaimer=config.DISCLAIMER, trace=tr.steps, created_at=datetime.now(timezone.utc))


def quote_as_fact(c: Claim) -> bool:
    """Факт, пересказ которого вторая модель не подтвердила («24 ноября ЦБ опубликовал…» при новости от 31.08):
    вместо пересказа показывается его цитата — код нашёл её в источнике дословно, она верна. Нет цитаты — False, факт убрать."""
    if not (c.quote and c.verified):
        return False
    c.text, c.grounded = c.quote, True
    return True


def fix_unconfirmed_facts(card: Card) -> dict:
    """То же правило для готовой карточки (tools/fix_stored_facts.py): факты с grounded = False — цитатой в «Что
    произошло», гипотезой в остальных блоках; позиция банка с неподтверждённым пересказом — гипотезой, как в build_card.
    Меняет card на месте, возвращает счётчики."""
    n = {"quoted": 0, "dropped": 0, "demoted": 0, "bank": 0}
    for b in ("what_happened", "why_important", "consequences", "actions", "bank_view"):
        kept = []
        for x in getattr(card, b):
            if x.kind == "fact" and x.grounded is False:
                if b == "what_happened":
                    ok = quote_as_fact(x)
                    n["quoted" if ok else "dropped"] += 1
                    if not ok:
                        continue
                elif b == "actions":
                    x.kind, x.quote = "ai", None
                else:
                    x.kind, x.quote = "hypothesis", None
                    card.hypotheses.append(x)
                    n["demoted"] += 1
                    continue
            elif x.kind == "bank" and x.grounded is False:
                x.quote = None
                n["bank"] += 1
                if b == "actions":
                    x.kind = "ai"
                else:
                    x.kind = "hypothesis"
                    card.hypotheses.append(x)
                    continue
            kept.append(x)
        setattr(card, b, kept)
    return n


LATER_NEWS_DAYS, LATER_NEWS_MAX = 90, 3
LATER_RARE_SHARE, LATER_MIN_RARE = 0.01, 2   # «редкое» слово — не больше чем в 1% новостей за окно
# метки правил и английские слова, которые модель переносила в текст карточки («high_risk с уровнем medium»,
# «канал влияния T1», «не signaled») — 10 карточек из 50 (разметка бизнес-аналитика, 28.11)
JARGON = re.compile(r"high_risk|unaccounted|opportunity|\b(?:medium|low|high)\b|template:|\bT\d\b|signal\w*|по шаблону",
                    re.IGNORECASE)


def _entities(a: ProcessedArticle) -> set[str]:
    from alfa_ml import stories
    return {e.strip().lower() for e in a.entities} - stories._AGENCIES


def later_candidates(a: ProcessedArticle, today: datetime) -> list[tuple[ProcessedArticle, list[str]]]:
    """Поздние новости о том же, что новость a, и общие редкие слова с ней — по ним видно, почему новость взята.

    Шаблон поздней новости — главный у неё и есть среди шаблонов a: новость о деловой активности со вторым шаблоном
    «ставка» получает решение ЦБ, а новость о СПГ не получает заявление ЦБ, у которого «сырьё» второстепенное.
    Шаблон без ключевых полей сюжета (story_key: регулирование, общий) объединяет разнородные события — там нужен
    ещё хотя бы LATER_MIN_RARE общих редких основ слов (stories._words): иначе пошлины ЕАЭС, лицензия Лукойла
    и ипотека застройщиков получали думские налоговые поправки. У шаблона с story_key текстовые ключевые поля — это
    предмет («какое сырьё»): заполнены у обеих — должны совпасть по основе слова (новость о СПГ не получает «Brent
    подорожал»); числа и перечисления — исход, они могут различаться. Пересказ того же события не берётся."""
    from alfa_ml import store as db
    from alfa_ml import stories
    if a.published_at is None:
        return []
    known, mine_t = tpl.load_all(), {h.template_id for h in a.templates}
    pool = db.articles(since_hours=24 * LATER_NEWS_DAYS, min_importance=1, as_of=today)
    df = Counter(w for x in pool for w in stories._words(x))
    rare_max = max(2, int(LATER_RARE_SHARE * len(pool)))
    mine = {w for w in stories._words(a) if df[w] <= rare_max}
    mine_entities = _entities(a)
    out = []
    for x in pool:
        if (x.event_id == a.event_id or not x.published_at or x.published_at <= a.published_at or x.importance < 4
                or not (x.modality in ("decision", "data") or (x.modality == "unknown" and x.importance == 5))
                or not (sig := stories.signature(x)) or sig[0] not in mine_t or stories.same_event(a, x)):
            continue                                   # unknown — новости, разобранные до поля modality
        shared = sorted(mine & stories._words(x))
        if not (t := known.get(sig[0])):
            continue
        if t.story_key:
            mine_tab = next((_table(h) for h in a.templates if h.template_id == t.id), {})
            x_tab = next((_table(h) for h in x.templates if h.template_id == t.id), {})
            text_keys = [c.name for c in t.table if c.name in t.story_key and c.type == "text"]
            both = [k for k in text_keys if mine_tab.get(k) and x_tab.get(k)]
            if any(not sector_hit(mine_tab[k], x_tab[k]) for k in both):
                continue
            # Совпадения шаблона мало: у demand нет текстовых ключей, и к карточке о гостиницах приходила новость
            # о продажах электромобилей. Нужен общий предмет, общий участник или LATER_MIN_RARE общих редких слов.
            if not both and not (mine_entities & _entities(x)) and len(shared) < LATER_MIN_RARE:
                continue
        elif len(shared) < LATER_MIN_RARE:
            continue
        out.append((x, shared))
    return sorted(out, key=lambda p: -p[0].published_at.timestamp())[:LATER_NEWS_MAX]


def later_news(a: ProcessedArticle, today: datetime) -> list[Sentence]:
    """Чем закончилось то, о чём говорит новость: решения и данные о том же (later_candidates), вышедшие после неё
    и не позже СЕГОДНЯ (новость 14.10 о деловой активности + решение ЦБ 23.10). Без этого модель по правилу 9 писала
    «итог заседания в материалах не отражён — проверьте решение ЦБ» в 21 карточке из 50 (разметка бизнес-аналитика, 28.11).
    Из каждой — заголовок и первое содержательное предложение (не «Москва.», не «Добрый день!»); цитируются как
    обычная новость."""
    picked = []
    for x, _ in later_candidates(a, today):
        body = next((s for s in x.sentences[1:] if len(s.text) >= 60), None)
        picked += [s.model_copy(update={"published_at": x.published_at}) for s in (x.sentences[:1] + [body]) if s]
    return picked


def _fresh_bank(bank: list[Sentence], tr: Trace) -> list[Sentence]:
    """Соседнее предложение к каждому найденному и вытеснение устаревших позиций банка — с записью в трассу."""
    t0 = time.time()
    bank = sources.with_next(bank)
    bank, why = sources.drop_superseded(bank)
    tr.add("bank_freshness", t0, ("убраны устаревшие позиции: " + "; ".join(why)) if why else "устаревших позиций нет",
           status="revised" if why else "ok", kept=[s.id for s in bank])
    return bank


def _replan(a, blocks, bank, store, al, p_news, p_bank, query, tr, deadline):
    """Перед второй попыткой агент смотрит, ЧЕГО не хватило в первой, и меняет входы, а не только просит переписать:
    позиция банка не подтвердилась — новый поиск по аналитике другим запросом; мало подтверждённых фактов —
    весь текст новости вместо первых 25 предложений. Решение и причина — в трассе."""
    t0 = time.time()
    flat = [c for k in blocks for c in blocks[k]]
    bank_ok = any(c.kind == "bank" and c.verified and c.grounded is not False for c in blocks.get("bank_view", []))
    facts_ok = sum(1 for c in flat if c.kind == "fact" and c.verified and c.grounded is not False)
    reasons = []
    if bank and not bank_ok:
        try:
            new_q, _ = ask("bank_query", summary=a.summary, query=query,
                           deadline=min(deadline, time.monotonic() + BANK_QUERY_SECONDS))
        except llm.LLMError:                  # без модели нового запроса не сформулировать — вторая попытка на тех же входах
            new_q = None
        if new_q:
            extra = [s for s in sources.with_next(sources.search_alfa(new_q.get("query", a.summary), k=6)) if s.id not in store]
            if extra:
                store.update({s.id: s for s in extra})
                p_bank = p_bank + al.wrap(extra)
            reasons.append(f"позиция банка не подтвердилась — новый поиск «{new_q.get('query')}»: +{len(extra)} фрагментов")
    if facts_ok < 2 and len(a.sentences) > len(p_news):
        p_news = al.wrap(a.sentences[:60])
        reasons.append(f"подтверждённых фактов {facts_ok} — в черновик весь текст новости ({len(p_news)} предложений)")
    tr.add("replan", t0, "; ".join(reasons) if reasons else "входы не меняются: замечания только к формулировкам",
           status="revised" if reasons else "ok")
    return p_news, p_bank


STATUS_WORD = {"high_risk": "Риск", "opportunity": "Возможность", "unaccounted": "Влияние не определено"}


def _rules_card(a, uid, m, chans, bank, store, rows, prev, instruction, tr) -> Card:
    """Карточка без LLM (нет ключа, обрыв провайдера): факты — предложения новости дословно, связь с компанией —
    объяснения сработавших правил шаблонов, позиция банка — найденные фрагменты отчётов дословно. Ничего не
    сочиняется, поэтому и выводов меньше; generated_by = rules и шаг rules_card в трассе это показывают."""
    t0 = time.time()
    news = [s for s in a.sentences if s.text.strip(" .") != a.title.strip(" .")][:2] or a.sentences[:1]
    fact = [Claim(text=s.text, kind="fact", source_ids=[s.id], quote=s.text, verified=True) for s in news]
    why, cons, acts = [], [], []
    for ch in chans:
        ids = [i for i in ch.source_ids if i in store]
        why.append(Claim(text=f"{ch.channel}: {ch.because}", kind="ai", source_ids=ids))
        cons.append(Claim(text=f"{STATUS_WORD.get(ch.status, ch.status)} ({ch.level}): {ch.channel}", kind="ai",
                          source_ids=ids))
        acts.append(Claim(text=f"Оценить, как «{ch.channel}» отразится на показателях компании; при необходимости — "
                               "обсудить с менеджером Альфа-Банка", kind="ai", source_ids=ids))
    if not why:
        why = [Claim(text=f.why, kind="ai", source_ids=f.source_ids) for f in m.factors[:3]]
    if not cons:      # правила шаблонов смотрят на значения из новости, а без модели таблица пуста
        cons = [Claim(text="Без модели влияние на компанию не оценено: правила шаблонов не сработали, потому что значения "
                           "из новости (уровень ставки, направление, курс) извлекает модель.", kind="ai", source_ids=[])]
        acts = [Claim(text="Обсудить событие с менеджером Альфа-Банка или открыть карточку повторно, когда модель станет "
                           "доступна.", kind="ai", source_ids=[])]
    bank_view = [Claim(text=s.text, kind="bank", source_ids=[s.id], quote=s.text, verified=True) for s in bank[:2]]
    top = max(chans, key=lambda c: LEVELS[c.level], default=None)
    used = {i for c in fact + why + bank_view for i in c.source_ids} | {i for ch in chans for i in ch.source_ids}
    used.update(i for factor in m.factors for i in factor.source_ids)
    tr.add("rules_card", t0, f"без LLM: фактов {len(fact)}, каналов {len(chans)}, фрагментов банка {len(bank_view)}")
    return Card(card_id=f"card_{a.event_id}_{uid}", version=(prev.version + 1) if prev else 1, event_id=a.event_id,
                company_id=uid, context_version=data.context_version(uid), instruction=instruction,
                status=top.status if top else "unaccounted", level=top.level if top else "low", score=m.score,
                what_happened=fact, why_important=why, consequences=cons, actions=acts[:3], bank_view=bank_view,
                channels=chans, factors=m.factors, sources={i: store[i] for i in sorted(used) if i in store},
                company_features=rows,
                event_table=[EventValue(template_id=h.template_id, name=v.name, value=v.value, quote=v.quote,
                                        source_ids=v.source_ids) for h in a.templates for v in h.table],
                disclaimer=config.DISCLAIMER, trace=tr.steps, created_at=datetime.now(timezone.utc), generated_by="rules")


def _claim(x) -> dict:
    if isinstance(x, str):
        return {"text": x, "kind": "ai", "source_ids": []}
    kind = x.get("kind") if x.get("kind") in ("fact", "bank", "ai", "hypothesis") else "ai"
    ids = x.get("source_ids") or []
    chain = []
    for link in x.get("chain") or []:
        if isinstance(link, dict) and link.get("text"):
            li = link.get("source_ids") or []
            chain.append({"text": str(link["text"]), "source_ids": li if isinstance(li, list) else [li]})
    return {"text": x.get("text", ""), "kind": kind, "source_ids": ids if isinstance(ids, list) else [ids],
            "quote": x.get("quote"), "chain": chain}


def chain_problem(c: Claim) -> str | None:
    """Цепочка косвенного последствия держится, только если у каждого звена есть источник (после того, как код
    выбросил несуществующие id), а последнее звено опирается на признак компании (company:/user:). Иначе — что не так."""
    if not c.chain:
        return None
    if len(c.chain) < 2:
        return "в цепочке одно звено — это не цепочка"
    if bad := [i for i, link in enumerate(c.chain, 1) if not link.source_ids]:
        return f"у звеньев {bad} нет источника"
    if not any(i.startswith(("company:", "user:")) for i in c.chain[-1].source_ids):
        return "последнее звено не опирается на признак компании"
    return None


def new_id() -> str:
    return uuid.uuid4().hex[:12]
