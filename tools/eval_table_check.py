"""Сколько верных значений обнуляет проверка таблиц (pipeline.check_tables) и сколько неверных ловит.

Разметка: судья (Kimi, config.EVAL_MODELS["judge"]; в пайплайне не участвует) по полному тексту новости решает,
верно ли значение полей TABLE_CHECK_FIELDS. Разметка лежит в docs/quality/table_check_labels.jsonl; если файла нет,
берётся выборка из --base (таблицы до проверки): 38 новостей, где проверка что-то обнулила, и 12, где нет,
10 вызовов судьи по 5 новостей (~6 ₽).
Замер: check_tables на исходных таблицах этих новостей (вызов проверяющей модели на новость), итог —
docs/quality/table_check_eval.json.
Запуск: uv run python -X utf8 tools/eval_table_check.py --base state/backup/ml_before_rebuild_24-11.sqlite
"""
import argparse
import json
import os
import random
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("RABBITMQ_ENABLED", "0")
os.environ.setdefault("ACCOUNT_RABBITMQ_ENABLED", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alfa_ml import config, llm  # noqa: E402
from alfa_ml import pipeline as pl  # noqa: E402
from alfa_ml import templates as tpl  # noqa: E402
from alfa_ml.contracts import ProcessedArticle  # noqa: E402

OUT = config.ROOT / "docs" / "quality"
LABELS = OUT / "table_check_labels.jsonl"
SYSTEM = """Ты проверяешь разбор новостей, сделанный другой системой. Для каждого значения поля скажи, верно ли оно
по тексту новости (ok). Верно — если текст прямо это утверждает; толкование, домысел или утверждение о другом
предмете — неверно. Верни JSON {"verdicts":[{"i":<номер>,"ok":true|false,"why":"коротко"}]}."""


def values(a: dict):
    return [(h["template_id"], v["name"], v["value"]) for h in a["templates"] for v in h["table"]
            if v["name"] in pl.TABLE_CHECK_FIELDS and v.get("value") not in (None, "unknown", "none") and v.get("quote")]


def label(base: dict, current: dict, workers: int):
    known = tpl.load_all()

    def desc(t, f):
        fld = next((x for x in known[t].table if x.name == f), None) if t in known else None
        return f"{fld.description} (значения: {'/'.join(fld.values)})" if fld and fld.values else (fld.description if fld else "")

    def nulled(nid, t, f):
        b = current.get(nid)
        return b is not None and any(h["template_id"] == t and v["name"] == f and v.get("value") is None
                                     for h in b["templates"] for v in h["table"])

    with_vals = [n for n, a in base.items() if values(a)]
    rej = [n for n in with_vals if any(nulled(n, t, f) for t, f, _ in values(base[n]))]
    kept = [n for n in with_vals if n not in rej]
    rnd = random.Random(7)
    sample = rnd.sample(rej, min(38, len(rej))) + rnd.sample(kept, min(12, len(kept)))
    rnd.shuffle(sample)

    def one(batch):
        rows, parts = [], []
        for k, nid in enumerate(batch, 1):
            a = base[nid]
            parts.append(f"### Новость {k}: {a['title']}\n" + " ".join(s["text"] for s in a["sentences"])[:2500])
            for t, f, val in values(a):
                rows.append({"news_id": nid, "template": t, "field": f, "value": val})
                parts.append(f"[{len(rows) - 1}] новость {k}, шаблон {t}, поле {f} — {desc(t, f)}; значение: {val}")
        out, meta = llm.ask_json("judge", SYSTEM, "\n\n".join(parts))
        v = {d["i"]: d for d in out.get("verdicts", []) if isinstance(d, dict) and "i" in d}
        for i, r in enumerate(rows):
            r["ok"], r["why"], r["labeler"] = v.get(i, {}).get("ok"), v.get(i, {}).get("why"), meta["model"]
        return rows

    with ThreadPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(one, [sample[i:i + 5] for i in range(0, len(sample), 5)]) for r in rs]
    LABELS.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="копия ml.sqlite с таблицами до проверки")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    load = lambda p: {n: json.loads(j) for n, j in sqlite3.connect(p).execute("select news_id, json from articles")}
    base = load(args.base)
    rows = ([json.loads(x) for x in LABELS.open(encoding="utf-8")] if LABELS.exists()
            else label(base, load(config.STATE_DIR / "ml.sqlite"), args.workers))
    ok = {(r["news_id"], r["template"], r["field"]): r["ok"] for r in rows if r.get("ok") is not None}

    def one(nid):
        _, rej = pl.check_tables(ProcessedArticle.model_validate(base[nid]).templates)
        return nid, {(r["template"], r["name"]) for r in rej}

    caught = bad = wasted = good = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for nid, rej in ex.map(one, sorted({k[0] for k in ok})):
            for (n, t, f), right in ok.items():
                if n == nid:
                    hit = (t, f) in rej
                    good, wasted = good + right, wasted + (right and hit)
                    bad, caught = bad + (not right), caught + (not right and hit)
    res = {"labeled": len(ok), "wrong_by_judge": bad, "caught": caught, "correct_by_judge": good, "nulled_correct": wasted,
           "labeler": config.EVAL_MODELS["judge"], "checker": "роль check (config)"}
    (OUT / "table_check_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"неверных по судье {bad}: поймано {caught}; верных {good}: обнулено зря {wasted}")


if __name__ == "__main__":
    main()
