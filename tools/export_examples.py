"""Выгружает в examples/ настоящие данные каждого этапа конвейера из состояния сервиса.

uv run python -X utf8 -m tools.export_examples [card_id]
"""
import json
import sys
from pathlib import Path

from alfa_ml import config, data, pipeline, service, store

OUT = config.ROOT / "examples"
OUT.mkdir(exist_ok=True)


def dump(name, obj):
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(mode="json")
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("→", name)


def main(card_id=None):
    import sqlite3
    db = sqlite3.connect(config.STATE_DIR / "ml.sqlite")
    card_id = card_id or db.execute("select card_id from cards order by score desc limit 1").fetchone()[0]
    card = store.card(card_id)
    a = store.article(card.event_id)
    news = next(s for s in a.sentences if s.kind == "news")
    dump("01_news_collected.json", {"event_id": "…из RabbitMQ…", "event_type": "news.collected", "version": 1,
                                     "news": {"id": a.news_id, "source": a.source, "title": a.title, "url": a.url,
                                              "published_at": a.published_at, "content": " ".join(s.text for s in a.sentences[1:6]) + " …"}})
    short = a.model_dump(mode="json")
    short["sentences"] = short["sentences"][:6] + [f"… всего {len(a.sentences)} предложений"]
    dump("02_processed_article.json", short)
    f, src, _ = data.context(card.company_id)
    dump("03_company_context.json", {"features": f, "sources": {k: v.model_dump(mode="json") for k, v in src.items()}})
    dump("04_match.json", pipeline.match(a, card.company_id))
    dump("05_channels.json", pipeline.channels(a, card.company_id, f))
    dump("06_card.json", card)
    for role in ("CFO", "CHIEF_ACCOUNTANT"):
        p = store.profile(f"example:{role}", role)
        v = service.view(card, p)
        dump(f"07_highlight_{role}.json", service.highlight(v) | {"card": "… см. 06_card.json"} if v else {"hidden_by_profile": True})
    dump("08_summary_CFO.json", {**service.summary(card.company_id, store.profile("example:CFO", "CFO"), "7d"),
                                 "highlights": "… список элементов как в 07_highlight_CFO.json"})


if __name__ == "__main__":
    main(*sys.argv[1:])
