"""Проверка входящей новости до разбора: из очереди News-Collector и из POST /v1/news.

Отклоняется то, что разбирать нельзя или бессмысленно: нет заголовка или источника, нет текста, дата публикации
из будущего, событие не того типа или версии. Отклонённое записывается в events со статусом rejected и причиной
(store.mark) и видно в /v1/quality → intake. Остальное нормализуется: пробелы по краям, дата без часового пояса —
UTC, слишком длинный текст обрезается (в разбор всё равно идут первые 60 предложений), ссылка не http(s) убирается.
"""
from datetime import datetime, timedelta, timezone

from alfa_ml.contracts import CollectedNews

MAX_TITLE = 500
MAX_CONTENT = 100_000          # ~60 страниц; разбор берёт первые 60 предложений (pipeline._sentences)
MIN_TEXT = 20                  # заголовок «ЦБ» без текста разобрать нельзя
FUTURE_SLACK = timedelta(hours=24)   # часы источника и сервера расходятся, часовые пояса путают — сутки запаса
EVENT_TYPE, EVENT_VERSION = "news.collected", 1


def check_event(event_type: str, version: int) -> list[str]:
    out = []
    if event_type != EVENT_TYPE:
        out.append(f"тип события {event_type!r}, ожидается {EVENT_TYPE!r}")
    if version != EVENT_VERSION:
        out.append(f"версия события {version}, поддерживается {EVENT_VERSION}")
    return out


def check_news(n: CollectedNews, now: datetime | None = None) -> tuple[CollectedNews, list[str]]:
    """→ (нормализованная новость, причины отказа). Пустой список причин — новость принимается."""
    now = now or datetime.now(timezone.utc)
    title = (n.title or "").strip()
    content = (n.content or "").strip() or None
    rss = (n.rss_description or "").strip() or None
    pub = n.published_at
    if pub is not None and pub.tzinfo is None:
        pub = pub.replace(tzinfo=timezone.utc)
    reasons = []
    if not title:
        reasons.append("нет заголовка")
    if not (n.source or "").strip():
        reasons.append("нет источника")
    if len(f"{title} {content or rss or ''}".strip()) < MIN_TEXT:
        reasons.append(f"нет текста: заголовок и текст короче {MIN_TEXT} символов")
    if pub is not None and pub > now + FUTURE_SLACK:
        reasons.append(f"дата публикации из будущего: {pub.isoformat()}")
    url = n.url if (n.url or "").startswith(("http://", "https://")) else None
    fixed = n.model_copy(update={"title": title[:MAX_TITLE], "content": content[:MAX_CONTENT] if content else None,
                                 "rss_description": rss[:MAX_CONTENT] if rss else None, "published_at": pub, "url": url})
    return fixed, reasons
