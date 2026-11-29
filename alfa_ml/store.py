"""Состояние сервиса в SQLite: события, новости, карточки (с версиями), профили (с версиями),
контекст компаний из Account-Service, правки пользователя о компании, черновики шаблонов и признаков."""
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone

import yaml

from alfa_ml import config
from alfa_ml.contracts import Card, ProcessedArticle, Profile

_db = sqlite3.connect(config.STATE_DIR / "ml.sqlite", check_same_thread=False)
_db.executescript("""
create table if not exists events (event_id text primary key, news_id text, status text, error text, ts text);
create table if not exists pending_news_publications (
    event_id text primary key, body text not null, status text not null
);
create table if not exists articles (news_id text primary key, importance int, published_at text, json text);
create table if not exists cards (card_id text primary key, event_id text, company_id text, score real,
                                  status text, published_at text, json text);
create index if not exists cards_by_company_event on cards (company_id, event_id);
create table if not exists profiles (profile_id text, version int, json text, ts text, primary key (profile_id, version));
create table if not exists card_history (card_id text, version int, json text, ts text, primary key (card_id, version));
create table if not exists companies (company_id text primary key, external_id text, context_version text, json text, ts text);
create table if not exists overrides (company_id text, version int, json text, ts text, primary key (company_id, version));
create table if not exists drafts (draft_id text primary key, kind text, status text, json text, ts text);
create table if not exists results (result_id text primary key, key text, json text, ts text);
create index if not exists results_key on results (key);
create table if not exists responses (request_id text primary key, json text, ts text);
create table if not exists role_views (card_id text, version int, role text, json text, ts text,
                                        primary key (card_id, version, role));
create table if not exists feedback (card_id text, user_id text, useful int, reason text, ts text, primary key (card_id, user_id));
create table if not exists summaries (summary_id text primary key, json text, ts text);
create table if not exists legacy_result_summaries (
    result_id text, reader text, summary_id text not null, primary key (result_id, reader)
);
create table if not exists chat_turns (conv text, ts text, role text, content text);
create table if not exists digests (key text primary key, json text, ts text);
create table if not exists news_attempts (event_id text primary key, n int not null);
create table if not exists card_update_outbox (
    card_id text primary key, version int not null, event_id text not null unique, body text not null, ts text not null
);
create table if not exists store_markers (key text primary key, value text not null);
create index if not exists chat_turns_conv on chat_turns (conv, ts);
""")
try:   # момент события Account, с которым пришёл контекст: старое событие не перезаписывает новый контекст
    _db.execute("alter table companies add column occurred_at text")
except sqlite3.OperationalError:
    pass
_lock = threading.RLock()
_article_revision = 0


def _normalize_dates():
    """Строки дат, записанные до приведения к UTC (прямая загрузка с «+03:00», без микросекунд), — в utc_iso."""
    for table, key in (("articles", "news_id"), ("cards", "card_id")):
        rows = _db.execute(f"select {key}, published_at from {table} "
                           "where published_at is not null and published_at not like '____-__-__T__:__:__.______+00:00'").fetchall()
        for k, v in rows:
            try:
                fixed = utc_iso(datetime.fromisoformat(v))
            except ValueError:
                continue
            _db.execute(f"update {table} set published_at=? where {key}=?", (fixed, k))
    _db.commit()


def utc_iso(dt: datetime) -> str:
    """Время для колонок SQLite: в UTC и одной длины, чтобы сравнение строк совпадало со сравнением моментов
    («00:00+03:00» иначе оказывалось позже «22:00+00:00» предыдущего дня). Время без пояса считается UTC."""
    dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return dt.isoformat(timespec="microseconds")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")   # одна длина строки: сравнение строк = сравнение времени


_normalize_dates()


def clock() -> datetime:
    """От какого момента считать окно ленты («за 24 часа», «за неделю»). В replay — от самой свежей новости, по которой
    есть карточка: после дедлайна карточки моделью не строятся, а News-Collector продолжает приносить новости —
    окно от последней новости или от текущей даты ушло бы туда, где карточек нет. AS_OF задаёт момент явно."""
    if config.AS_OF:
        return datetime.fromisoformat(config.AS_OF)
    if config.LLM_MODE == "replay":
        with _lock:
            row = _db.execute("select max(published_at) from cards").fetchone()
        if row and row[0]:
            return datetime.fromisoformat(row[0])
    return datetime.now(timezone.utc)


def seen(event_id: str) -> bool:
    # Старый обработчик отмечал duplicate с причиной до подтверждения RabbitMQ.
    with _lock:
        return _db.execute("select 1 from events where event_id=? and (status='done' or (status='duplicate' and error is null))",
                           (event_id,)).fetchone() is not None


def event_status(event_id: str) -> str | None:
    with _lock:
        row = _db.execute("select status from events where event_id=?", (event_id,)).fetchone()
    return row[0] if row else None


def mark(event_id: str, news_id: str, status: str, error: str | None = None):
    with _lock:
        _db.execute("insert or replace into events values (?,?,?,?,?)", (event_id, news_id, status, error, _now()))
        _db.commit()


def news_attempt(event_id: str) -> int:
    """Номер неудачной попытки обработать новость (1, 2, …): после временного сбоя она возвращается в очередь."""
    with _lock, _db:
        _db.execute("insert into news_attempts values (?, 1) on conflict(event_id) do update set n=n+1", (event_id,))
        return _db.execute("select n from news_attempts where event_id=?", (event_id,)).fetchone()[0]


def news_attempt_count(event_id: str) -> int:
    """Число уже завершившихся неудач обработки новости для этого события."""
    with _lock:
        row = _db.execute("select n from news_attempts where event_id=?", (event_id,)).fetchone()
    return row[0] if row else 0


def pending_news_publication(event_id: str) -> tuple[str, str] | None:
    with _lock:
        return _db.execute("select body, status from pending_news_publications where event_id=?", (event_id,)).fetchone()


def save_news_publication(event_id: str, body: str, status: str):
    with _lock, _db:
        _db.execute("insert into pending_news_publications values (?,?,?)", (event_id, body, status))


def finish_news_publication(event_id: str, news_id: str, status: str):
    with _lock, _db:
        _db.execute("insert or replace into events values (?,?,?,?,?)", (event_id, news_id, status, None, _now()))
        _db.execute("delete from pending_news_publications where event_id=?", (event_id,))


def save_summary(summary_id: str, body: dict):
    """Сохранить снимок и вернуть канонический документ для его неизменяемого ID."""
    with _lock, _db:
        _db.execute("insert or ignore into summaries values (?,?,?)", (summary_id, json.dumps(body, ensure_ascii=False), _now()))
        row = _db.execute("select json from summaries where summary_id=?", (summary_id,)).fetchone()
        if row is None:
            raise RuntimeError(f"Summary {summary_id} was not stored")
        return json.loads(row[0])


def summary(summary_id: str) -> dict | None:
    with _lock:
        row = _db.execute("select json from summaries where summary_id=?", (summary_id,)).fetchone()
    return json.loads(row[0]) if row else None


def add_chat_turn(conv: str, role: str, content: str):
    with _lock:
        _db.execute("insert into chat_turns values (?,?,?,?)", (conv, _now(), role, content))
        _db.commit()


def user_turns_since(conv: str, ts: str) -> int:
    """Сколько сообщений пользователя в разговоре сохранено в момент ts или позже (часы Windows тикают раз в ~15 мс)."""
    with _lock:
        return _db.execute("select count(*) from chat_turns where conv=? and role='user' and ts>=?", (conv, ts)).fetchone()[0]


def chat_history(conv: str, n: int = 6) -> list[dict]:
    """Последние n реплик разговора, старые первыми."""
    with _lock:
        rows = _db.execute("select role, content from chat_turns where conv=? order by ts desc, rowid desc limit ?",
                           (conv, n)).fetchall()
    return [{"role": r, "content": c} for r, c in reversed(rows)]


def intake_stats(days: int = 7) -> dict:
    """Входящие события за days дней: сколько разобрано, отклонено (и почему), повторов, ошибок обработки."""
    since = utc_iso(datetime.now(timezone.utc) - timedelta(days=days))
    with _lock:
        by_status = dict(_db.execute("select status, count(*) from events where ts>=? group by status", (since,)).fetchall())
        reasons = _db.execute("select error, count(*) from events where ts>=? and status='rejected' group by error "
                              "order by count(*) desc limit 5", (since,)).fetchall()
    return {"days": days, "by_status": by_status, "top_rejected": [{"reason": r, "count": n} for r, n in reasons]}


def save_article(a: ProcessedArticle):
    global _article_revision
    with _lock:
        _db.execute("insert or replace into articles values (?,?,?,?)",
                    (a.news_id, a.importance, utc_iso(a.published_at) if a.published_at else _now(), a.model_dump_json()))
        _db.commit()
        _article_revision += 1


def article_revision() -> int:
    with _lock:
        return _article_revision


def article(news_id: str) -> ProcessedArticle | None:
    with _lock:
        row = _db.execute("select json from articles where news_id=?", (news_id,)).fetchone()
    return ProcessedArticle.model_validate_json(row[0]) if row else None


def articles(since_hours: int = 72, min_importance: int = 3,
             *, as_of: datetime | None = None) -> list[ProcessedArticle]:
    since = utc_iso((as_of or clock()) - timedelta(hours=since_hours))
    query = "select json from articles where published_at>=? and importance>=?"
    params = [since, min_importance]
    if as_of is not None:
        query += " and published_at<=?"
        params.append(utc_iso(as_of))
    with _lock:
        rows = _db.execute(query + " order by published_at desc", params).fetchall()
    return [ProcessedArticle.model_validate_json(r[0]) for r in rows]


def article_counts(windows: dict[str, int], as_of: datetime, *, historical: bool = False) -> dict[str, int]:
    query = "select count(*) from articles where published_at>=? and importance>=1"
    cutoff = (utc_iso(as_of),) if historical else ()
    if cutoff:
        query += " and published_at<=?"
    with _lock:
        return {
            period: _db.execute(query, (utc_iso(as_of - timedelta(hours=hours)), *cutoff)).fetchone()[0]
            for period, hours in windows.items()
        }


def articles_parsed_by_rules(limit: int | None = None) -> list[ProcessedArticle]:
    """Новости, разобранные без модели (модель была недоступна), — свежие первыми: их переразбирает service.reparse_pending."""
    with _lock:
        rows = _db.execute("select json from articles where json_extract(json, '$.parsed_by')='rules' "
                           "order by published_at desc" + (f" limit {int(limit)}" if limit else "")).fetchall()
    return [ProcessedArticle.model_validate_json(r[0]) for r in rows]


def save_card(c: Card, published_at: datetime | None, *, overwrite: bool = True) -> bool:
    with _lock, _db:
        old = _db.execute("select json from cards where card_id=?", (c.card_id,)).fetchone()
        if old and not overwrite:
            return False
        if old:                                   # прежняя версия уходит в историю, не теряется
            o = Card.model_validate_json(old[0])
            _db.execute("insert or replace into card_history values (?,?,?,?)", (o.card_id, o.version, old[0], _now()))
            # Две параллельные пересборки читают одну версию и обе считают себя следующей. Номер назначается здесь,
            # под блокировкой: вторая запись получает следующий номер, а не тот же с другими выводами.
            if c.version <= o.version:
                c.version = o.version + 1
        _db.execute("insert or replace into cards values (?,?,?,?,?,?,?)",
                    (c.card_id, c.event_id, c.company_id, c.score, c.status,
                     utc_iso(published_at or c.created_at), c.model_dump_json()))
        _enqueue_card_update(c)
        return True


def covered_events(company_id: str, external_id: str | None) -> set[str]:
    with _lock:
        rows = _db.execute("select event_id from cards where company_id in (?, ?)",
                           (company_id, external_id)).fetchall()
    return {event_id for (event_id,) in rows}


def card(card_id: str) -> Card | None:
    with _lock:
        row = _db.execute("select json from cards where card_id=?", (card_id,)).fetchone()
    return Card.model_validate_json(row[0]) if row else None


def digest(key: str) -> dict | None:
    with _lock:
        row = _db.execute("select json from digests where key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def save_digest(key: str, d: dict):
    with _lock:
        _db.execute("insert or replace into digests values (?,?,?)", (key, json.dumps(d, ensure_ascii=False), _now()))
        _db.commit()


def update_card_rules(previous: Card, updated: Card) -> bool:
    """Сохраняет пересчёт новой версией только если исходная карточка всё ещё актуальна."""
    with _lock, _db:
        row = _db.execute("select json from cards where card_id=?", (previous.card_id,)).fetchone()
        if row is None or Card.model_validate_json(row[0]) != previous:
            return False
        updated = updated.model_copy(update={"version": previous.version + 1})
        written = _db.execute("update cards set status=?, score=?, json=? where card_id=? and json=?",
                              (updated.status, updated.score, updated.model_dump_json(), previous.card_id, row[0]))
        if not written.rowcount:
            return False
        _enqueue_card_update(updated)
        _db.execute("insert or replace into card_history values (?,?,?,?)",
                    (previous.card_id, previous.version, row[0], _now()))
        # The generated text stayed the same. Reuse cached role views and keep the old versions readable.
        _db.execute("insert or ignore into role_views select card_id, ?, role, json, ts from role_views "
                    "where card_id=? and version=?", (updated.version, previous.card_id, previous.version))
        return True


def _enqueue_card_update(card: Card):
    """Coalesce to the newest card version; caller owns the SQLite transaction."""
    event_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"ml.card.updated.v1:{card.card_id}:{card.version}"))
    body = json.dumps({"event_id": event_id, "event_type": "ml.card.updated", "version": 1,
                       "card": card.model_dump(mode="json")}, ensure_ascii=False, separators=(",", ":"))
    old = _db.execute("select version, body from card_update_outbox where card_id=?", (card.card_id,)).fetchone()
    if old:
        if card.version < old[0]:
            return
        if card.version == old[0]:
            if body != old[1]:
                raise RuntimeError(f"card {card.card_id} changed without a version bump")
            return
    _db.execute("insert into card_update_outbox (card_id, version, event_id, body, ts) values (?,?,?,?,?) "
                "on conflict(card_id) do update set version=excluded.version, event_id=excluded.event_id, "
                "body=excluded.body, ts=excluded.ts",
                (card.card_id, card.version, event_id, body, _now()))


def pending_card_updates(limit: int = 20) -> list[tuple[str, int, str]]:
    with _lock:
        return _db.execute("select card_id, version, body from card_update_outbox order by ts, card_id limit ?",
                           (max(1, int(limit)),)).fetchall()


def ack_card_update(card_id: str, version: int) -> bool:
    """Delete only the version confirmed by RabbitMQ; a newer concurrent update remains queued."""
    with _lock, _db:
        cur = _db.execute("delete from card_update_outbox where card_id=? and version=?", (card_id, version))
        return cur.rowcount > 0


def seed_card_update_outbox() -> int:
    """Once per database, publish current v2+ cards so BI can repair drift from pre-outbox updates."""
    marker = "card_update_outbox_seeded_v1"
    with _lock, _db:
        if _db.execute("select 1 from store_markers where key=?", (marker,)).fetchone():
            return 0
        rows = _db.execute("select json from cards").fetchall()
        cards = [Card.model_validate_json(row[0]) for row in rows]
        for card in cards:
            if card.version >= 2:
                _enqueue_card_update(card)
        _db.execute("insert into store_markers values (?,?)", (marker, _now()))
        return sum(card.version >= 2 for card in cards)


def all_cards() -> list[Card]:
    with _lock:
        rows = _db.execute("select json from cards").fetchall()
    return [Card.model_validate_json(r[0]) for r in rows]


def cards(company_id: str, since_hours: int = 72) -> list[Card]:
    """Карточки компании за окно. По UUID Account — только его карточки (их забирает BI, сверяя company_id).
    По U_* — ещё и карточки подготовки под UUID; на одно событие — свежая карточка модели, если она есть."""
    since = utc_iso(clock() - timedelta(hours=since_hours))
    with _lock:
        ids = [company_id] + [r[0] for r in _db.execute(
            "select distinct company_id from companies where external_id=? and company_id<>?", (company_id, company_id))]
        rows = _db.execute(f"select json from cards where company_id in ({','.join('?' * len(ids))}) and published_at>=? "
                           "order by score desc, rowid", (*ids, since)).fetchall()
    out = {}
    for c in (Card.model_validate_json(r[0]) for r in rows):
        previous = out.get(c.event_id)
        if previous is None or _feed_card_order(c) > _feed_card_order(previous):
            out[c.event_id] = c
    return sorted(out.values(), key=lambda c: -c.score)


def _feed_card_order(card: Card) -> tuple[bool, datetime]:
    # A provider outage can also produce a rules card while ML is in live mode.
    return card.generated_by == "llm", card.created_at


# ── профили: пресеты ролей из profiles/*.yaml + правки пользователя версиями ──
def presets() -> dict[str, Profile]:
    out = {}
    for f in sorted(config.PROFILES_DIR.glob("*.yaml")):
        p = Profile(**yaml.safe_load(f.read_text(encoding="utf-8")))
        out[p.role] = p
    return out


def _find_preset(available: dict[str, Profile], role: str) -> Profile | None:
    key = role.strip().lower()
    return next((p for name, p in available.items()
                 if name.lower() == key or any(alias.lower() == key for alias in p.aliases)), None)


def preset_for(role: str) -> Profile:
    """Роль Account («финансовый директор») → пресет (CFO). Неизвестная роль — CEO."""
    available = presets()
    return _find_preset(available, role) or available["CEO"]


def saved_profile(profile_id: str, *, as_of: str | None = None) -> Profile | None:
    condition, params = "profile_id=?", [profile_id]
    if as_of is not None:
        condition += " AND ts<=?"
        params.append(as_of)
    with _lock:
        row = _db.execute(f"select json from profiles where {condition} order by version desc limit 1", params).fetchone()
    return Profile.model_validate_json(row[0]) if row else None


def profile(profile_id: str, role: str = "CEO", *, as_of: str | None = None) -> Profile:
    return saved_profile(profile_id, as_of=as_of) or preset_for(role).model_copy(
        update={"profile_id": profile_id, "version": 1})


def profile_write():
    """Serialize profile changes and feedback, including their read-modify-write steps."""
    return _lock


def account_profile(profile_id: str, role: str) -> Profile:
    """Use Account's role and preserve settings when a stored profile used another preset."""
    available = presets()
    target = _find_preset(available, role)
    with _lock:
        current = saved_profile(profile_id)
        if current is None:
            return (target or available["CEO"]).model_copy(update={"profile_id": profile_id, "version": 1})
        if target is None or current.role == target.role:
            return current

        # Starting with the old preset, identify edits even when a later edit reset a field.
        history = []
        for (raw,) in _db.execute("SELECT json FROM profiles WHERE profile_id=? ORDER BY version DESC", (profile_id,)):
            previous = Profile.model_validate_json(raw)
            if previous.role != current.role:
                break
            history.append(previous)
        baseline = available.get(current.role)
        if baseline is not None:
            history.append(baseline)
        editable = ("focus_topics", "muted_topics", "muted_templates", "pinned_events", "hidden_events", "block_order", "min_level")
        edited = set(editable) if baseline is None else {
            field for recent, older in zip(history, history[1:])
            for field in editable if getattr(recent, field) != getattr(older, field)
        }
        weights = target.channel_weights.copy()
        override_keys = set(current.channel_weights) if baseline is None else {
            key for recent, older in zip(history, history[1:])
            for key in recent.channel_weights.keys() | older.channel_weights.keys()
            if recent.channel_weights.get(key) != older.channel_weights.get(key)
        }
        for key in override_keys:
            if key in current.channel_weights:
                weights[key] = current.channel_weights[key]
            else:
                weights.pop(key, None)
        repaired = target.model_copy(deep=True, update={
            "profile_id": profile_id, "version": current.version + 1,
            "channel_weights": weights, "feedback_weights": current.feedback_weights,
            **{field: getattr(current, field) for field in edited},
        })
        return save_profile(repaired)


def save_profile(p: Profile) -> Profile:
    with _lock:
        _db.execute("insert into profiles values (?,?,?,?)", (p.profile_id, p.version, p.model_dump_json(), _now()))
        _db.commit()
    return p


def profile_history(profile_id: str) -> list[dict]:
    with _lock:
        rows = _db.execute("select version, ts, json from profiles where profile_id=? order by version", (profile_id,)).fetchall()
    return [{"version": v, "ts": ts, "profile": json.loads(j)} for v, ts, j in rows]


def card_history(card_id: str) -> list[Card]:
    with _lock:
        rows = _db.execute("select json from card_history where card_id=? order by version", (card_id,)).fetchall()
    return [Card.model_validate_json(r[0]) for r in rows]


# ── компании: сырые поля из события Account-Service (последний context) ───────
def save_company(company_id: str, external_id: str | None, context_version: str | None, raw: dict,
                 occurred_at: datetime | None = None) -> bool:
    """Сохранить контекст Account без отката порядка событий. Вернуть, можно ли безопасно его использовать.

    Событие без occurred_at может создать первую запись, но не меняет уже версионированный контекст и не стирает
    известную метку порядка. Для старых строк, где миграция добавила NULL в occurred_at, исходный ts служит только
    консервативной границей: новый снимок принимается, лишь если его событие позже времени прежней записи. ts не
    выдаётся за время события и не переносится в occurred_at; до первой подходящей новой записи точный порядок старого
    контекста восстановить нельзя.
    """
    at = utc_iso(occurred_at) if occurred_at else None
    payload = json.dumps(raw, ensure_ascii=False, sort_keys=True, default=str)
    with _lock, _db:
        old = _db.execute("select context_version, json, ts, occurred_at from companies where company_id=?",
                          (company_id,)).fetchone()
        if old:
            old_version, old_json, old_ts, old_at = old
            same_snapshot = json.loads(old_json) == json.loads(payload)
            same_context = old_version == context_version and same_snapshot

            if at is None:
                # An unordered duplicate is harmless; keep the original timestamp and snapshot intact.
                if same_context:
                    return True
                if old_version is not None or old_at is not None:
                    return False
            elif old_at is not None:
                # Equal timestamps cannot order distinct Account snapshots. Keep the first snapshot at that instant.
                if at < old_at or (at == old_at and not same_context):
                    return False
                if at <= old_at:
                    return True
            elif same_snapshot:
                # An old same-context request is safe to serve but must not lower the conservative write-time boundary.
                try:
                    recorded_at = utc_iso(datetime.fromisoformat(old_ts)) if old_ts else None
                except ValueError:
                    recorded_at = None
                if same_context and (recorded_at is None or at <= recorded_at):
                    return True
                if recorded_at is None or at <= recorded_at:
                    return False
            else:
                # Legacy rows predate the occurred_at column. Their original ML write ts is only a conservative
                # ordering boundary, not an event timestamp, and is never copied into occurred_at.
                try:
                    recorded_at = utc_iso(datetime.fromisoformat(old_ts)) if old_ts else None
                except ValueError:
                    recorded_at = None
                if recorded_at is None or at <= recorded_at:
                    return False

        _db.execute(
            "insert into companies (company_id, external_id, context_version, json, ts, occurred_at) values (?,?,?,?,?,?) "
            "on conflict(company_id) do update set external_id=excluded.external_id, "
            "context_version=excluded.context_version, json=excluded.json, ts=excluded.ts, occurred_at=excluded.occurred_at",
            (company_id, external_id, context_version, payload, _now(), at))
        return True


def company_keys(company_id: str) -> set[str]:
    with _lock:
        row = _db.execute(
            "select company_id, external_id from companies where company_id=? or external_id=? "
            "order by company_id=? desc, ts desc limit 1", (company_id, company_id, company_id),
        ).fetchone()
    return {key for key in row if key} if row else {company_id}


def company_raw(company_id: str) -> dict | None:
    with _lock:
        row = _db.execute("select json, context_version from companies where company_id=? or external_id=? order by ts desc limit 1",
                          (company_id, company_id)).fetchone()
    return {**json.loads(row[0]), "_context_version": row[1]} if row else None


# ── правки пользователя о компании: только добавляются, каждая — новая версия ──
def add_override(company_id: str, o: dict) -> dict:
    with _lock:
        v = (_db.execute("select max(version) from overrides where company_id=?", (company_id,)).fetchone()[0] or 0) + 1
        o = {**o, "version": v, "ts": _now()}
        _db.execute("insert into overrides values (?,?,?,?)", (company_id, v, json.dumps(o, ensure_ascii=False), o["ts"]))
        _db.commit()
    return o


def overrides(company_id: str) -> list[dict]:
    """Действующие правки: «отменённые» (op=revert) убираются вместе с отменяемой."""
    with _lock:
        rows = _db.execute("select json from overrides where company_id=? order by version", (company_id,)).fetchall()
    out = [json.loads(r[0]) for r in rows]
    reverted = {o["reverts"] for o in out if o.get("reverts")}
    return [o for o in out if not o.get("reverts") and o["version"] not in reverted]


def override_history(company_id: str) -> list[dict]:
    with _lock:
        rows = _db.execute("select json from overrides where company_id=? order by version", (company_id,)).fetchall()
    return [json.loads(r[0]) for r in rows]


# ── черновики шаблонов и признаков: пользователь видит и подтверждает до применения ──
def save_draft(draft_id: str, kind: str, status: str, d: dict):
    with _lock:
        _db.execute("insert or replace into drafts values (?,?,?,?,?)",
                    (draft_id, kind, status, json.dumps(d, ensure_ascii=False, default=str), _now()))
        _db.commit()


def draft(draft_id: str) -> dict | None:
    with _lock:
        row = _db.execute("select json, status, kind, ts from drafts where draft_id=?", (draft_id,)).fetchone()
    return {**json.loads(row[0]), "status": row[1], "kind": row[2], "ts": row[3], "draft_id": draft_id} if row else None


def draft_body(d: dict) -> dict:
    """Черновик без полей, которые хранятся колонками таблицы, — для повторного save_draft."""
    return {k: v for k, v in d.items() if k not in ("status", "kind", "draft_id", "ts")}


def pending_draft(profile_id: str) -> dict | None:
    with _lock:
        rows = _db.execute("select draft_id from drafts where status='pending' order by ts desc").fetchall()
    for (i,) in rows:
        d = draft(i)
        if d and d.get("profile_id") == profile_id:
            return d
    return None


# ── результаты подготовки по запросу Account-Service и отправленные ответы ────
def save_result(result_id: str, key: str, res: dict, snapshot: dict):
    with _lock, _db:
        _db.execute("insert into summaries values (?,?,?)",
                    (snapshot["summaryId"], json.dumps(snapshot, ensure_ascii=False), _now()))
        _db.execute("insert into results values (?,?,?,?)",
                    (result_id, key, json.dumps(res, ensure_ascii=False), _now()))


def legacy_result_summary(result_id: str, reader: str) -> dict | None:
    with _lock:
        row = _db.execute(
            "select s.json from legacy_result_summaries r join summaries s on s.summary_id=r.summary_id "
            "where r.result_id=? and r.reader=?", (result_id, reader),
        ).fetchone()
    return json.loads(row[0]) if row else None


def remember_legacy_result_summary(result_id: str, reader: str, snapshot: dict) -> dict:
    with _lock, _db:
        if (existing := legacy_result_summary(result_id, reader)) is not None:
            return existing
        _db.execute("insert or ignore into summaries values (?,?,?)",
                    (snapshot["summaryId"], json.dumps(snapshot, ensure_ascii=False), _now()))
        _db.execute("insert into legacy_result_summaries values (?,?,?)",
                    (result_id, reader, snapshot["summaryId"]))
        return snapshot


def result(result_id: str) -> dict | None:
    with _lock:
        row = _db.execute("select json from results where result_id=?", (result_id,)).fetchone()
    return json.loads(row[0]) if row else None


def result_by_key(key: str) -> dict | None:
    with _lock:
        row = _db.execute("select json from results where key=? order by ts desc limit 1", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def save_response(request_id: str, body: dict):
    """Ответ на request_id фиксируется один раз: повторная доставка запроса получает тот же ответ (тот же event_id)."""
    with _lock:
        _db.execute("insert or ignore into responses values (?,?,?)", (request_id, json.dumps(body, ensure_ascii=False), _now()))
        _db.commit()


def response(request_id: str) -> dict | None:
    with _lock:
        row = _db.execute("select json from responses where request_id=?", (request_id,)).fetchone()
    return json.loads(row[0]) if row else None


# ── карточка глазами роли (alfa_ml/roles.py) ──
def save_role_view(card_id: str, version: int, role: str, view: dict):
    with _lock:
        _db.execute("insert or replace into role_views values (?,?,?,?,?)",
                    (card_id, version, role, json.dumps(view, ensure_ascii=False), _now()))
        _db.commit()


def role_view(card_id: str, version: int, role: str) -> dict | None:
    with _lock:
        row = _db.execute("select json from role_views where card_id=? and version=? and role=?",
                          (card_id, version, role)).fetchone()
    return json.loads(row[0]) if row else None


# ── обратная связь по карточкам: «полезно / не полезно» с причиной (мониторинг качества, docs/QUALITY.md) ──
def save_feedback(card_id: str, user_id: str, useful: bool, reason: str | None):
    """Одна оценка на пару карточка × пользователь: повторная — заменяет прежнюю."""
    with _lock:
        _db.execute("insert or replace into feedback values (?,?,?,?,?)", (card_id, user_id, int(useful), reason, _now()))
        _db.commit()


def user_feedback(user_id: str) -> list[tuple[str, bool, str | None]]:
    """Все оценки пользователя: (card_id, полезно, причина)."""
    with _lock:
        rows = _db.execute("select card_id, useful, reason from feedback where user_id=?", (user_id,)).fetchall()
    return [(c, bool(u), r) for c, u, r in rows]


def feedback_stats(since_hours: int = 24 * 30) -> dict:
    since = utc_iso(datetime.now(timezone.utc) - timedelta(hours=since_hours))
    with _lock:
        rows = _db.execute("select useful, reason from feedback where ts>=?", (since,)).fetchall()
    bad = [r for u, r in rows if not u]
    return {"votes": len(rows), "useful_share": round(sum(u for u, _ in rows) / len(rows), 3) if rows else None,
            "not_useful_reasons": {r: bad.count(r) for r in sorted(set(bad), key=lambda x: (x is None, x or ""))}}
