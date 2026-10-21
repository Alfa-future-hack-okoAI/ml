"""Состояние сервиса в SQLite: обработанные события, новости, карточки, профили с историей версий."""
import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

import yaml

from alfa_ml import config
from alfa_ml.contracts import Card, ProcessedArticle, Profile

_db = sqlite3.connect(config.STATE_DIR / "ml.sqlite", check_same_thread=False)
_db.executescript("""
create table if not exists events (event_id text primary key, news_id text, status text, error text, ts text);
create table if not exists articles (news_id text primary key, importance int, published_at text, json text);
create table if not exists cards (card_id text primary key, event_id text, company_id text, score real,
                                  status text, published_at text, json text);
create table if not exists profiles (profile_id text, version int, json text, ts text, primary key (profile_id, version));
""")
_lock = threading.Lock()


def _now():
    return datetime.now(timezone.utc).isoformat()


def seen(event_id: str) -> bool:
    with _lock:
        return _db.execute("select 1 from events where event_id=? and status='done'", (event_id,)).fetchone() is not None


def mark(event_id: str, news_id: str, status: str, error: str | None = None):
    with _lock:
        _db.execute("insert or replace into events values (?,?,?,?,?)", (event_id, news_id, status, error, _now()))
        _db.commit()


def save_article(a: ProcessedArticle):
    with _lock:
        _db.execute("insert or replace into articles values (?,?,?,?)",
                    (a.news_id, a.importance, a.published_at.isoformat() if a.published_at else _now(), a.model_dump_json()))
        _db.commit()


def article(news_id: str) -> ProcessedArticle | None:
    with _lock:
        row = _db.execute("select json from articles where news_id=?", (news_id,)).fetchone()
    return ProcessedArticle.model_validate_json(row[0]) if row else None


def articles(since_hours: int = 72, min_importance: int = 3) -> list[ProcessedArticle]:
    since = (datetime.now(timezone.utc) - timedelta(hours=since_hours)).isoformat()
    with _lock:
        rows = _db.execute("select json from articles where published_at>=? and importance>=? order by published_at desc",
                           (since, min_importance)).fetchall()
    return [ProcessedArticle.model_validate_json(r[0]) for r in rows]


def save_card(c: Card, published_at: datetime | None):
    with _lock:
        _db.execute("insert or replace into cards values (?,?,?,?,?,?,?)",
                    (c.card_id, c.event_id, c.company_id, c.score, c.status,
                     (published_at or c.created_at).isoformat(), c.model_dump_json()))
        _db.commit()


def card(card_id: str) -> Card | None:
    with _lock:
        row = _db.execute("select json from cards where card_id=?", (card_id,)).fetchone()
    return Card.model_validate_json(row[0]) if row else None


def cards(company_id: str, since_hours: int = 72) -> list[Card]:
    since = (datetime.now(timezone.utc) - timedelta(hours=since_hours)).isoformat()
    with _lock:
        rows = _db.execute("select json from cards where company_id=? and published_at>=? order by score desc",
                           (company_id, since)).fetchall()
    return [Card.model_validate_json(r[0]) for r in rows]


# ── профили: пресеты ролей из profiles/*.yaml + правки пользователя версиями ──
def presets() -> dict[str, Profile]:
    out = {}
    for f in sorted(config.PROFILES_DIR.glob("*.yaml")):
        p = Profile(**yaml.safe_load(f.read_text(encoding="utf-8")))
        out[p.role] = p
    return out


def profile(profile_id: str, role: str = "CEO") -> Profile:
    with _lock:
        row = _db.execute("select json from profiles where profile_id=? order by version desc limit 1", (profile_id,)).fetchone()
    if row:
        return Profile.model_validate_json(row[0])
    base = presets().get(role) or presets()["CEO"]
    return base.model_copy(update={"profile_id": profile_id, "version": 1})


def save_profile(p: Profile) -> Profile:
    with _lock:
        _db.execute("insert into profiles values (?,?,?,?)", (p.profile_id, p.version, p.model_dump_json(), _now()))
        _db.commit()
    return p


def profile_history(profile_id: str) -> list[dict]:
    with _lock:
        rows = _db.execute("select version, ts, json from profiles where profile_id=? order by version", (profile_id,)).fetchall()
    return [{"version": v, "ts": ts, "profile": json.loads(j)} for v, ts, j in rows]
