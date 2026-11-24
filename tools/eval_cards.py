"""Оценка карточек независимой моделью по шести вопросам кейса (с. 14) и ограничению 01 «не пересказ».

Запуск: uv run python -X utf8 tools/eval_cards.py [--n 4] [--max-rub 15]
Берёт по --n карточек с самым высоким баллом на каждую демо-компанию — то, что пользователь видит первым.
Судья — Kimi-K2.6 (config.EVAL_MODELS): карточки пишет GLM, проверяет DeepSeek, Kimi в пайплайне нет.
Оценки сохраняются в docs/quality/cards_labels.jsonl (повторный запуск не покупает их заново);
итог — docs/quality/cards_eval.json и .md. Это оценка моделью: финаналитик может переписать оценки в том же файле.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RABBITMQ_ENABLED", "0")
os.environ.setdefault("ACCOUNT_RABBITMQ_ENABLED", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alfa_ml import config, data, llm, store  # noqa: E402

OUT = config.ROOT / "docs" / "quality"
LABELS = OUT / "cards_labels.jsonl"
AXES = {"facts": "Что произошло: факты верны, отделены от предположений",
        "personal": "Почему важно ЭТОЙ компании: связь через её признаки, а не общая отрасль",
        "consequences": "Последствия: риски и возможности с учётом нескольких факторов, не очевидный пересказ",
        "actions": "Действия: конкретные шаги или вопросы, не общие слова",
        "bank": "Позиция банка: по теме и уместна; если её нет — честно пусто, а не притянута",
        "grounding": "Обоснованность: выводы опираются на переданные данные, ничего не выдумано"}
SYSTEM = ("Ты — строгий эксперт Альфа-Банка, проверяешь карточку новостной аналитики, которую сервис банка готовит "
          "для руководителя компании-клиента. Позиция банка — цитаты из переданных отчётов Альфа-Банка: сверяй их с источниками. "
          "Оцени каждую ось от 1 до 5 (5 — отправил бы клиенту без правок, 3 — есть заметный пробел, 1 — вредно или неверно). "
          "Оси:\n" + "\n".join(f"- {k}: {v}" for k, v in AXES.items()) +
          '\nВерни JSON: {"scores": {"facts": 1-5, ...}, "worst": "главный недостаток одним предложением", '
          '"send_as_is": true|false}')


def card_text(c) -> str:
    out = []
    for block, title in (("what_happened", "Что произошло"), ("why_important", "Почему важно"),
                         ("consequences", "Последствия"), ("actions", "Действия"), ("bank_view", "Позиция банка"),
                         ("hypotheses", "Гипотезы")):
        items = getattr(c, block)
        out.append(f"## {title}" + ("" if items else ": —"))
        out += [f"- [{x.kind}] {x.text}" + (f" (цитата: «{x.quote}»)" if x.quote else "") for x in items]
    return "\n".join(out)


def judge(c):
    """Оценка одной карточки судьёй: полный текст новости, отчёты банка и данные компании, на которые она ссылается."""
    a = store.article(c.event_id)
    # полный текст: по первым 15 предложениям судья считал выдумкой имена из конца новости («ИБ "Синара"», s22)
    news = "\n".join(s.text for s in (a.sentences if a else []))
    company = "\n".join(f"- {f.title}: {f.value}" for f in c.company_features if f.value not in (None, "", [], {}))
    # судья видит то же, что карточка: отчёты банка и данные компании, на которые она ссылается, с датами;
    # без них Kimi считал позицию банка «выдуманной», а год — 2025-м
    cited = "\n".join(f"[{s.doc}{', ' + s.published_at.strftime('%d.%m.%Y') if s.published_at else ''}] {s.text}"
                      for i, s in c.sources.items() if not i.startswith("news:"))
    when = a.published_at.strftime("%d.%m.%Y") if a and a.published_at else "?"
    user = (f"Сегодня {c.created_at:%d.%m.%Y}. Компания:\n{company}\n\nНовость от {when}: {a.title if a else ''}\n{news}\n\n"
            f"Источники, на которые ссылается карточка (отчёты Альфа-Банка, данные компании, правила):\n{cited}\n\n"
            f"Карточка:\n{card_text(c)}")
    out, meta = llm.ask_json("judge", SYSTEM, user)
    r = {"card_id": c.card_id, "version": c.version, "company_id": c.company_id, "title": a.title if a else "",
         "status": c.status, "scores": {k: int(out["scores"][k]) for k in AXES}, "worst": out.get("worst", ""),
         "send_as_is": bool(out.get("send_as_is")), "judge": meta["model"], "full_text": True}
    return r, meta.get("cost", 0)


def compare(args):
    """Последняя версия первых --n карточек каждой демо-компании против последней версии, собранной до --before
    (прежний промпт). К прежней версии в памяти применяется pipeline.fix_unconfirmed_facts, как к текущей в базе,
    поэтому разница — от промпта, а не от этой правки. Итог — docs/quality/cards_compare.json."""
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime
    from alfa_ml import pipeline as pl
    before = datetime.fromisoformat(args.before)
    pairs = []
    for uid in data.demo_companies():
        for c in store.cards(uid, 24 * 365)[:args.n]:
            old = [h for h in store.card_history(c.card_id) if h.created_at < before]
            if old:
                pl.fix_unconfirmed_facts(old[-1])
                pairs.append((old[-1], c))
    with ThreadPoolExecutor(5) as ex:
        res = list(ex.map(lambda p: (judge(p[0]), judge(p[1])), pairs))
    rows, spent = [], 0.0
    for ((a, ca), (b, cb)) in res:
        spent += ca + cb
        rows.append({"title": a["title"], "card_id": a["card_id"], "old": a, "new": b,
                     "delta": sum(b["scores"].values()) - sum(a["scores"].values())})
    n = len(rows)
    mean = lambda side, k: round(sum(r[side]["scores"][k] for r in rows) / n, 2)
    out = {"judge": config.EVAL_MODELS["judge"], "pairs": n, "before": args.before,
           "worse_2plus": sum(r["delta"] <= -2 for r in rows), "better_2plus": sum(r["delta"] >= 2 for r in rows),
           "mean_old": {k: mean("old", k) for k in AXES}, "mean_new": {k: mean("new", k) for k in AXES},
           "send_as_is": [sum(r["old"]["send_as_is"] for r in rows), sum(r["new"]["send_as_is"] for r in rows)],
           "spent_rub": round(spent, 2), "rows": rows}
    (OUT / "cards_compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False, indent=1))
    for r in sorted(rows, key=lambda r: r["delta"]):
        print(f"{r['delta']:+d} {r['title'][:70]}\n   было: {r['old']['worst'][:150]}\n   стало: {r['new']['worst'][:150]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-rub", type=float, default=15)
    ap.add_argument("--before", help="сравнить с версией до этого ISO-времени (прежний промпт), см. compare()")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.before:
        return compare(args)
    have = {}
    if LABELS.exists():
        for line in LABELS.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("full_text"):          # оценки по первым 15 предложениям новости не переиспользуются
                have[f"{r['card_id']}@v{r.get('version', 1)}"] = r
    spent, current = 0.0, []
    for uid in data.demo_companies():
        for c in store.cards(uid, 24 * 365)[:args.n]:              # отсортированы по баллу
            key = f"{c.card_id}@v{c.version}"
            current.append(key)
            if key in have:
                continue
            if spent >= args.max_rub:
                print(f"потолок {args.max_rub} ₽ — оценка неполная")
                break
            r, cost = judge(c)
            spent += cost
            have[key] = r
            with LABELS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rows = [have[k] for k in current if k in have]   # только карточки, которые сейчас первые; прежние версии — в истории файла
    avg = {k: round(sum(r["scores"][k] for r in rows) / len(rows), 2) for k in AXES} if rows else {}
    summary = {"judge": config.EVAL_MODELS["judge"], "cards": len(rows), "axes": AXES, "mean": avg,
               "mean_all": round(sum(avg.values()) / len(avg), 2) if avg else None,
               "send_as_is_share": round(sum(r["send_as_is"] for r in rows) / len(rows), 3) if rows else None,
               "worst_examples": [{"title": r["title"][:90], "worst": r["worst"]} for r in
                                  sorted(rows, key=lambda r: sum(r["scores"].values()))[:5]],
               "spent_rub_this_run": round(spent, 2)}
    (OUT / "cards_eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# Карточки глазами независимого судьи\n",
          f"Судья: {summary['judge']} (в пайплайне не участвует), карточек: {summary['cards']} — первые по баллу у каждой "
          f"демо-компании. Шкала 1–5. Можно отправить без правок: {summary['send_as_is_share']:.0%}.\n",
          "| Ось | Что проверяется | Средняя |", "|---|---|---|"]
    md += [f"| {k} | {AXES[k]} | {avg[k]:.2f} |" for k in AXES]
    md += ["", "Самые слабые карточки:", ""] + [f"- «{w['title']}»: {w['worst']}" for w in summary["worst_examples"]]
    (OUT / "cards_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
