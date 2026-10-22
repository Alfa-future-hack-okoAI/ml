"""Выгрузка ленты демо-компаний под все пресеты ролей в один JSON для статической демо-страницы.

Запуск: uv run python -X utf8 -m tools.export_demo <out.json>
"""
import json
import sys
from pathlib import Path

from alfa_ml import config, data, service, store

HOURS = 24 * 30
PRODUCTS = {"has_rko": "РКО", "has_credit": "кредит", "has_leasing": "лизинг", "has_deposit": "депозит",
            "has_guarantee": "гарантии", "has_payroll": "зарплатный проект", "has_factoring": "факторинг"}


def main(out: Path):
    presets = store.presets()
    cards, companies = {}, []
    prepared = [r[0] for r in store._db.execute("select company_id from companies").fetchall()]
    for uid in prepared + data.demo_companies():
        f, _, rows = data.context(uid)
        feeds = {}
        for role, p in presets.items():
            vs = service.feed_views(uid, p, HOURS)
            feeds[role] = [{"id": v.card.card_id, "rank": v.rank} for v in vs]
            for v in vs:
                h = service.highlight(v, p)
                h.pop("card", None)
                h["company"] = uid
                h["template"] = sorted({ch.template_id for ch in v.card.channels})
                h["trace"] = [t.model_dump(mode="json") for t in v.card.trace]
                cards[v.card.card_id] = h
        companies.append({"id": uid, "name": f.get("company_name"), "okved": f"{f['okved_code']} {f['okved_name']}", "region": f["region"],
                          "features": [r.model_dump() for r in rows], "overrides": store.override_history(uid),
                          "revenue": f.get("revenue"), "fts": f["fts_countries"],
                          "products": [n for k, n in PRODUCTS.items() if f.get(k)],
                          "feeds": feeds})
    roles = [{"id": r, "title": p.title, "weights": p.channel_weights, "focus": p.focus_topics,
              "blocks": p.block_order, "min_level": p.min_level} for r, p in presets.items()]
    chat = json.loads((config.ROOT / "examples" / "09_chat_question.json").read_text(encoding="utf-8"))
    out.write_text(json.dumps({"companies": companies, "roles": roles, "cards": cards, "chat": chat},
                              ensure_ascii=False), encoding="utf-8")
    print(len(cards), "карточек,", out.stat().st_size // 1024, "КБ")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
