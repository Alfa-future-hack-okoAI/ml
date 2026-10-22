"""Примеры новых этапов из базы сервиса: ответ на запрос карточек, данные карточки, таблица признаков компании,
правки пользователя, черновики. Запуск: uv run python -X utf8 -m tools.export_examples_v2 <company_id> <profile_id>"""
import json
import sys

from alfa_ml import config, features, service, store

OUT = config.ROOT / "examples"


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(name)


def main(company_id: str, profile_id: str):
    p = store.profile(profile_id)
    cards = sorted(store.cards(company_id, 24 * 30), key=lambda c: -c.version)
    views = sorted((v for c in cards if (v := service.view(c, p))), key=lambda v: -v.rank)
    hl = [service.highlight(v, p) for v in views]
    for h in hl:
        h["card"] = "… полная карточка: GET /v1/cards/{id}"
    dump("11_ai_preparation_completed.json", {"event_type": "company.ai-preparation.completed", "version": 1,
                                              "request_id": "…из запроса…", "company_id": company_id,
                                              "profile": {"id": p.profile_id, "version": p.version, "preset": p.role},
                                              "cards": hl[:1] + [f"… ещё {len(hl) - 1} карточек"], "skipped": [], "reason": None})
    top = views[0].card
    dump("12_card_data_used.json", service.data_used(top, p))
    cv = service.company_view(company_id)
    cv["sources"] = {k: v.model_dump(mode="json") for k, v in cv["sources"].items()}
    dump("13_company_features.json", cv)
    hist = store.card_history(top.card_id)
    dump("14_card_versions.json", [{"version": c.version, "instruction": c.instruction, "context_version": c.context_version,
                                    "why_important": [x.text for x in c.why_important]} for c in hist + [top]])
    dump("15_user_feature.json", [f.model_dump() for f in features.load_all() if f.author != "team"])


if __name__ == "__main__":
    main(*sys.argv[1:])
