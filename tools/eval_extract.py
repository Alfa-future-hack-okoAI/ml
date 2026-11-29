"""Точность разбора новости: шаблоны, значения таблиц, значимость — против независимой модели.

Зачем: жюри просило подтвердить качество извлечения на данных. Разбор новости (pipeline.process_article) выбирает
шаблоны, заполняет их таблицы значениями из текста и ставит значимость 1–5; от этого зависят правила карточки
и отбор. Скрипт проверяет каждый шаг:
- шаблон: подходит ли новости каждый найденный шаблон и какие подходящие пропущены;
- значение: верно ли каждое значение таблицы по тексту новости (неверно — какое верное);
- цитата значения: найдена ли дословно в тексте (это проверяет код, без модели);
- значимость: новости ниже порога полного разбора (TRIAGE_MIN) тоже размечаются — так видно, что отсеяно зря.

Разметка — Kimi-K2.6 (config.EVAL_MODELS), в пайплайне она не участвует. Разметка моделью, а не людьми.
Размеченные новости сохраняются в docs/quality/extract_labels.jsonl и повторно не покупаются.

Запуск:   uv run python -X utf8 tools/eval_extract.py [--per-template 8] [--low 10] [--max-rub 40] [--workers 4]
Без ключа (или --no-label) — только отчёт по уже размеченным. Итог — docs/quality/extract_eval.md и .json.
"""
import argparse
import json
import os
import random
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("RABBITMQ_ENABLED", "0")
os.environ.setdefault("ACCOUNT_RABBITMQ_ENABLED", "0")
os.environ.setdefault("AS_OF", "2026-10-24T05:00:00+00:00")   # окно новостей фиксировано, как в eval_ranking.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alfa_ml import config, llm, store  # noqa: E402
from alfa_ml import pipeline as pl  # noqa: E402
from alfa_ml import templates as tpl  # noqa: E402

OUT = config.ROOT / "docs" / "quality"
LABELS = OUT / "extract_labels.jsonl"
MAX_TEXT = 6000

SYSTEM = """Ты — проверяющий аналитик. Тебе дают новость, список тематических шаблонов с полями таблиц и разбор новости,
который сделала другая система. Проверь разбор строго по тексту новости, ничего не додумывай.
1. Для каждого найденного шаблона: подходит ли он новости (applies). Для каждого поля его таблицы: верно ли значение
   по тексту (ok). Если значения в тексте нет, верный ответ — null; если в тексте есть, а система поставила null — ok=false.
   При ok=false укажи correct — верное значение в том же формате (число, строка из списка values, true/false или null).
2. missed: id шаблонов из списка, которые подходят новости, но не найдены (generic — запасной, его не называй).
3. importance: значимость новости для бизнеса российских компаний вообще, 1–5
   (1 — не про бизнес; 3 — заметно для части отраслей; 5 — меняет условия для большинства компаний).
Верни JSON: {"templates": {"<id>": {"applies": true|false, "values": {"<поле>": {"ok": true|false, "correct": ...}}}},
"missed": ["<id>"], "importance": 1-5, "why": "одно предложение — главное замечание к разбору"}"""


def article_text(a) -> str:
    text = " ".join(s.text for s in a.sentences) or a.summary
    return text[:MAX_TEXT]


def templates_text() -> str:
    out = []
    for t in tpl.load_all().values():
        if t.author != "team":
            continue
        fields = "; ".join(f"{f.name} ({f.type}{': ' + '/'.join(f.values) if f.values else ''}) — {f.description}"
                           for f in t.table)
        out.append(f"- {t.id}: {t.title}. {' '.join(t.description.split())} Поля: {fields or 'нет'}")
    return "\n".join(out)


def parse_text(a) -> str:
    hits = [{"template": h.template_id, "table": {v.name: v.value for v in h.table}} for h in a.templates]
    return json.dumps({"templates": hits, "importance": a.importance}, ensure_ascii=False)


def quote_found(v, a) -> bool | None:
    if not v.quote:
        return None
    norm = lambda s: " ".join(s.lower().replace("ё", "е").split())
    return norm(v.quote) in norm(" ".join(s.text for s in a.sentences))


def same_value(ours, correct) -> bool:
    """Судья иногда ставит ok=false и называет верным то же значение (True и True, «Иран» и ["Иран"])."""
    def norm(x):
        if isinstance(x, list):
            return sorted(norm(i) for i in x)
        if isinstance(x, str):
            parts = [t.strip().lower().replace("ё", "е") for t in x.split(",") if t.strip()]
            return sorted(parts) if len(parts) > 1 else (parts[0] if parts else None)
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            return round(float(x), 3)
        return x
    return correct is not None and norm(ours) == norm(correct)


def pick(args, rnd):
    full = [a for a in store.articles(24 * args.days, pl.TRIAGE_MIN) if a.parsed_by == "llm"]
    by_t = defaultdict(list)
    for a in full:
        for h in a.templates or [None]:
            by_t[h.template_id if h else "-"].append(a)
    chosen = {}
    for t, arts in sorted(by_t.items()):
        for a in rnd.sample(arts, min(args.per_template, len(arts))):
            chosen[a.news_id] = a
    low = [a for a in store.articles(24 * args.days, 1) if a.importance < pl.TRIAGE_MIN]
    for a in rnd.sample(low, min(args.low, len(low))):
        chosen[a.news_id] = a
    return list(chosen.values())


def label_all(todo, have, args):
    lock, spent = threading.Lock(), [0.0]
    head = "Шаблоны:\n" + templates_text()

    def one(a):
        with lock:
            if spent[0] >= args.max_rub:
                return
        user = (f"{head}\n\nНовость ({a.source}, {a.published_at:%d.%m.%Y}): {a.title}\n{article_text(a)}\n\n"
                f"Разбор системы: {parse_text(a)}")
        try:
            out, meta = llm.ask_json("judge", SYSTEM, user)
            r = {"news_id": a.news_id, "title": a.title, "out": out, "labeler": meta["model"]}
        except (llm.LLMError, KeyError, ValueError, TypeError) as e:
            print("не размечена:", a.title[:60], "—", str(e)[:80], flush=True)
            return
        with lock:
            spent[0] += meta.get("cost", 0)
            have[a.news_id] = r
            with LABELS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if len(have) % 10 == 0:
                print(f"размечено {len(have)}, потрачено {spent[0]:.1f} ₽", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, todo))
    return spent[0]


def share(a, b):
    return round(a / b, 3) if b else None


def report(arts, have, spent):
    t_hits = t_ok = v_all = v_ok = v_null_wrong = v_invented = 0
    missed, wrong_t, wrong_v, quotes = Counter(), Counter(), [], Counter()
    per_t = defaultdict(lambda: {"hits": 0, "applies": 0, "values": 0, "values_ok": 0})
    imp_pairs, low_missed = [], []
    full = [a for a in arts if a.importance >= pl.TRIAGE_MIN and a.news_id in have]
    for a in arts:
        lab = have.get(a.news_id)
        if not lab:
            continue
        o = lab["out"]
        imp = o.get("importance")
        if isinstance(imp, (int, float)):
            imp_pairs.append((a.importance, int(imp)))
            if a.importance < pl.TRIAGE_MIN <= imp:
                low_missed.append({"title": a.title, "ours": a.importance, "judge": int(imp), "why": o.get("why", "")})
        if a.importance < pl.TRIAGE_MIN:
            continue
        for m in o.get("missed") or []:
            if m != "generic" and m in tpl.load_all() and m not in {h.template_id for h in a.templates}:
                missed[m] += 1
        for h in a.templates:
            j = (o.get("templates") or {}).get(h.template_id) or {}
            t_hits += 1
            per_t[h.template_id]["hits"] += 1
            if j.get("applies") is not False:
                t_ok += 1
                per_t[h.template_id]["applies"] += 1
            else:
                wrong_t[h.template_id] += 1
                continue                    # значения неподходящего шаблона не оцениваем
            for v in h.table:
                jv = (j.get("values") or {}).get(v.name)
                if not isinstance(jv, dict) or "ok" not in jv:
                    continue
                v_all += 1
                per_t[h.template_id]["values"] += 1
                quotes[quote_found(v, a)] += 1
                if jv["ok"] or same_value(v.value, jv.get("correct")):   # судья сам назвал верным наше значение
                    v_ok += 1
                    per_t[h.template_id]["values_ok"] += 1
                else:
                    v_null_wrong += v.value is None
                    v_invented += v.value is not None and jv.get("correct") is None
                    wrong_v.append({"title": a.title, "template": h.template_id, "field": v.name, "ours": v.value,
                                    "correct": jv.get("correct"), "quote": v.quote})
    n_full = len(full)
    summary = {
        "labeler": config.EVAL_MODELS["judge"], "labels_by": "модель (не люди); в пайплайне не участвует",
        "articles": len([a for a in arts if a.news_id in have]), "fully_parsed": n_full,
        "below_triage": len([a for a in arts if a.news_id in have and a.importance < pl.TRIAGE_MIN]),
        "template_precision": share(t_ok, t_hits), "template_hits": t_hits,
        "missed_templates": dict(missed.most_common()), "articles_with_missed": sum(
            1 for a in full if any(m in tpl.load_all() and m != "generic" and m not in {h.template_id for h in a.templates}
                                   for m in have[a.news_id]["out"].get("missed") or [])),
        "value_accuracy": share(v_ok, v_all), "values": v_all, "values_wrong_null": v_null_wrong,
        "values_invented": v_invented,
        "quotes": {"found_verbatim": quotes[True], "not_found": quotes[False], "no_quote": quotes[None]},
        "importance_exact": share(sum(1 for x, y in imp_pairs if x == y), len(imp_pairs)),
        "importance_within_1": share(sum(1 for x, y in imp_pairs if abs(x - y) <= 1), len(imp_pairs)),
        "triage_missed": len(low_missed),
        "per_template": {t: {**v, "precision": share(v["applies"], v["hits"]), "value_accuracy": share(v["values_ok"], v["values"])}
                         for t, v in sorted(per_t.items())},
        "spent_rub_this_run": round(spent, 2),
    }
    (OUT / "extract_eval.json").write_text(json.dumps({**summary, "wrong_templates": dict(wrong_t), "wrong_values": wrong_v,
                                                       "triage_missed_items": low_missed}, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    s = summary
    L = ["# Точность разбора новости\n",
         f"Разметка: {s['labeler']} ({s['labels_by']}). Новостей: {s['articles']}: {s['fully_parsed']} прошли полный разбор, "
         f"{s['below_triage']} отсеяны до него (значимость ниже {pl.TRIAGE_MIN}). "
         "Пересчёт без модели: `uv run python -X utf8 tools/eval_extract.py --no-label`.\n",
         "| Шаг разбора | Что измерено | Значение |", "|---|---|---|",
         f"| Шаблоны | доля найденных шаблонов, которые подходят новости | {s['template_precision']} из {s['template_hits']} |",
         f"| Шаблоны | новостей, где пропущен подходящий шаблон | {s['articles_with_missed']} из {s['fully_parsed']} |",
         f"| Значения | доля верных значений таблиц по тексту | {s['value_accuracy']} из {s['values']} |",
         f"| Значения | неверно пусто (в тексте есть) / придумано (в тексте нет) | {s['values_wrong_null']} / {s['values_invented']} |",
         f"| Цитаты | цитата значения найдена дословно / не найдена / без цитаты | {s['quotes']['found_verbatim']} / {s['quotes']['not_found']} / {s['quotes']['no_quote']} |",
         f"| Значимость | совпала точно / в пределах 1 | {s['importance_exact']} / {s['importance_within_1']} |",
         f"| Отсев | отсеяно до разбора, а судья ставит ≥ {pl.TRIAGE_MIN} | {s['triage_missed']} из {s['below_triage']} |",
         "", "## По шаблонам\n", "| Шаблон | Найден | Подходит | Значений | Верных |", "|---|---|---|---|---|"]
    L += [f"| {t} | {v['hits']} | {v['applies']} | {v['values']} | {v['values_ok']} |" for t, v in s["per_template"].items()]
    if missed:
        L += ["", "Пропущенные шаблоны (сколько раз): " + ", ".join(f"{t} — {n}" for t, n in missed.most_common()) + "."]
    L += ["", f"## Неверные значения ({len(wrong_v)})\n", "| Новость | Шаблон.поле | У нас | Верно |", "|---|---|---|---|"]
    L += [f"| {w['title'][:80]} | {w['template']}.{w['field']} | {w['ours']} | {w['correct']} |" for w in wrong_v[:40]]
    if low_missed:
        L += ["", f"## Отсеяны до разбора, а судья считает значимыми ({len(low_missed)})\n", "| Новость | У нас | Судья | Почему |",
              "|---|---|---|---|"]
        L += [f"| {x['title'][:80]} | {x['ours']} | {x['judge']} | {x['why'][:140]} |" for x in low_missed]
    (OUT / "extract_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:14]))


def eval_check_table(arts, have, workers):
    """Сколько неверных значений ловит pipeline.check_tables и сколько верных обнуляет зря — по разметке судьи."""
    full = [a for a in arts if a.news_id in have and a.importance >= pl.TRIAGE_MIN]

    def one(a):
        hits = [h.model_copy(deep=True) for h in a.templates]
        _, rej = pl.check_tables(hits)
        return a, {(r["template"], r["name"]) for r in rej}, rej

    rows, caught, broken = [], [], []
    with ThreadPoolExecutor(workers) as ex:
        for a, rej, detail in ex.map(one, full):
            j = have[a.news_id]["out"].get("templates") or {}
            for h in a.templates:
                jt = j.get(h.template_id) or {}
                if jt.get("applies") is False:
                    continue
                for v in h.table:
                    jv = (jt.get("values") or {}).get(v.name)
                    if v.value is None or not isinstance(jv, dict) or "ok" not in jv:
                        continue
                    good = bool(jv["ok"]) or same_value(v.value, jv.get("correct"))
                    r = (h.template_id, v.name) in rej
                    rows.append((good, r))
                    item = {"title": a.title, "field": f"{h.template_id}.{v.name}", "value": v.value,
                            "reason": next((d["reason"] for d in detail if (d["template"], d["name"]) == (h.template_id, v.name)), None)}
                    if r and not good:
                        caught.append(item)
                    elif r and good:
                        broken.append(item)
    bad_n = sum(1 for g, _ in rows if not g)
    good_n = sum(1 for g, _ in rows if g)
    res = {"values_checked": len(rows), "wrong_by_judge": bad_n, "caught": len(caught), "correct_by_judge": good_n,
           "broken": len(broken), "caught_items": caught, "broken_items": broken}
    (OUT / "extract_check_table.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"непустых значений: {len(rows)}; неверных по судье: {bad_n}, поймано {len(caught)}; "
          f"верных по судье: {good_n}, обнулено зря {len(broken)}")
    for x in broken:
        print("  зря:", x["field"], x["value"], "|", (x["reason"] or "")[:100], "|", x["title"][:50])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-template", type=int, default=8)
    ap.add_argument("--low", type=int, default=10)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--max-rub", type=float, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="смок-тест: разметить только первые N")
    ap.add_argument("--no-label", action="store_true")
    ap.add_argument("--check-table", action="store_true", help="замерить pipeline.check_tables на размеченных новостях")
    args = ap.parse_args()
    have = {}
    if LABELS.exists():
        for line in LABELS.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            have[r["news_id"]] = r
    arts = pick(args, random.Random(20261124))
    if args.check_table:
        return eval_check_table(arts, have, args.workers)
    todo = [a for a in arts if a.news_id not in have][: args.limit or None]
    print(f"новостей в выборке: {len(arts)}, без разметки: {len(todo)}", flush=True)
    spent = 0.0 if args.no_label or config.LLM_MODE == "replay" else label_all(todo, have, args)
    report(arts, have, spent)


if __name__ == "__main__":
    main()
