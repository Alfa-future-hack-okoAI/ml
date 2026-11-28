"""Офлайн-оценка отбора новостей: наш балл связи против двух простых вариантов, на разметке независимой моделью.

Запуск: uv run python -X utf8 tools/eval_ranking.py [--max-rub 40] [--days 7]
Пул пар «компания × новость»: для каждой демо-компании — первые 10 по каждому из трёх способов + 5 случайных.
Разметку делает Kimi-K2.6 (config.EVAL_MODELS), которая в пайплайне не участвует: 2 — прямо касается этой компании
через её признаки, 1 — косвенно или через всю отрасль, 0 — не касается. Разметка сохраняется в
docs/quality/ranking_labels.jsonl и при повторном запуске не покупается заново.
Это разметка моделью, а не людьми: финаналитик может переписать метки в том же файле, метрики пересчитаются.
Итог — docs/quality/ranking_eval.json (его отдаёт GET /v1/quality) и docs/quality/ranking_eval.md.
"""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("RABBITMQ_ENABLED", "0")
os.environ.setdefault("ACCOUNT_RABBITMQ_ENABLED", "0")
os.environ.setdefault("AS_OF", "2026-10-24T05:00:00+00:00")   # окно новостей фиксировано: пул тот же в любой день и без ключа
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alfa_ml import config, data, llm, stories, store  # noqa: E402
from alfa_ml import pipeline as pl  # noqa: E402

OUT = config.ROOT / "docs" / "quality"
LABELS = OUT / "ranking_labels.jsonl"
K = 5
SYSTEM = """Ты — финансовый аналитик банка. Оцени, насколько новость важна для руководителя конкретной компании.
2 — событие прямо меняет деньги или работу ЭТОЙ компании через её признаки (отрасль, кредиты, ВЭД, контрагенты, регион).
1 — касается косвенно: через всю экономику или смежную отрасль, без явной связи с признаками компании.
0 — не касается бизнеса этой компании.
Не завышай: общая макроновость для компании без кредита и ВЭД — обычно 1, а не 2.
Верни JSON: {"label": 0|1|2, "why": "одно предложение"}"""


def profile_text(uid: str) -> str:
    rows = data.context(uid)[2]
    return "\n".join(f"- {r.title}: {r.value}" for r in rows if r.value not in (None, "", [], {}))


def methods(arts, uid, company):
    """Три способа упорядочить одни и те же новости для компании."""
    ours = sorted(arts, key=lambda a: pl.rank_key(pl.match(a, uid, company), a))
    okved = sorted(arts, key=lambda a: (company["okved_section"] not in a.okved_sections, -a.importance,
                                        -(a.published_at.timestamp() if a.published_at else 0)))
    fresh = sorted(arts, key=lambda a: (-a.importance, -(a.published_at.timestamp() if a.published_at else 0)))
    return {"наш балл связи (pipeline.match)": ours, "совпала отрасль ОКВЭД, затем важность": okved,
            "важность и свежесть, без компании": fresh}


def ndcg(labels: list[int], k: int) -> float:
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(labels[:k]))
    ideal = sorted(labels, reverse=True)
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal[:k]))
    return dcg / idcg if idcg else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rub", type=float, default=40)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--labels", help="метки эксперта (docs/quality/expert/labels_*.jsonl): модель не вызывается, "
                                     "отчёт — ranking_eval_<labeler>.md")
    ap.add_argument("--labeler", default="expert", help="подпись разметчика в отчёте и имени файла")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    labels_file = Path(args.labels) if args.labels else LABELS
    have = {}
    if labels_file.exists():
        for line in labels_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            have[(r["company_id"], r["news_id"])] = r
    arts_all = [a for a in store.articles(24 * args.days, pl.TRIAGE_MIN) if a.templates]
    heads = stories.group(arts_all)              # пересказы одного события в пул не берём: одно событие — одна пара
    arts = [a for a in arts_all if heads.get(a.news_id, {}).get("story_id", a.news_id) == a.news_id]
    rnd = random.Random(20261024)
    spent, results = 0.0, {}
    for uid in data.demo_companies():
        company = data.context(uid)[0]
        ms = methods(arts, uid, company)
        pool = {a.news_id: a for m in ms.values() for a in m[:10]}
        pool.update({a.news_id: a for a in rnd.sample(arts, min(5, len(arts)))})
        prof = profile_text(uid)
        for nid, a in pool.items():
            if (uid, nid) in have or args.labels:     # метки эксперта не докупаются у модели
                continue
            if spent >= args.max_rub:
                print(f"потолок {args.max_rub} ₽ достигнут — разметка неполная")
                break
            user = f"Компания:\n{prof}\n\nНовость ({a.published_at:%d.%m.%Y}): {a.title}\n{a.summary}"
            try:
                out, meta = llm.ask_json("judge", SYSTEM, user)
            except llm.LLMError as e:              # без ключа (replay): считаем по уже размеченным парам
                print("не размечена:", uid, a.title[:60], "—", str(e)[:80])
                continue
            spent += meta.get("cost", 0)
            r = {"company_id": uid, "news_id": nid, "title": a.title, "label": int(out["label"]), "why": out.get("why", ""),
                 "labeler": meta["model"]}
            have[(uid, nid)] = r
            with LABELS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for name, order in ms.items():
            labs = [have[(uid, a.news_id)]["label"] for a in order if (uid, a.news_id) in have]
            res = results.setdefault(name, {"p_at_5": [], "p_at_5_strict": [], "ndcg_at_10": []})
            top = labs[:K]
            res["p_at_5"].append(sum(1 for x in top if x >= 1) / K)
            res["p_at_5_strict"].append(sum(1 for x in top if x == 2) / K)
            res["ndcg_at_10"].append(ndcg(labs, 10))
    labeled = [r for r in have.values() if r["company_id"] in data.demo_companies()]
    summary = {
        "labeler": args.labeler if args.labels else config.EVAL_MODELS["judge"],
        "labels_by": "эксперт" if args.labels else "модель (не люди); в пайплайне не участвует",
        "companies": len(data.demo_companies()), "pairs": len(labeled), "news_window_days": args.days,
        "label_share": {str(g): round(sum(1 for r in labeled if r["label"] == g) / max(1, len(labeled)), 3) for g in (0, 1, 2)},
        "metrics": {name: {k: round(sum(v) / len(v), 3) for k, v in m.items()} for name, m in results.items()},
        # 5 компаний — мало для среднего: по каждой компании видно, везде ли способ лучше
        "ndcg_at_10_by_company": {name: dict(zip(data.demo_companies(), (round(x, 3) for x in m["ndcg_at_10"])))
                                  for name, m in results.items()},
        "spent_rub_this_run": round(spent, 2),
    }
    stem = f"ranking_eval_{args.labeler}" if args.labels else "ranking_eval"
    (OUT / f"{stem}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# Отбор новостей: наш балл против простых вариантов\n",
             f"Разметка: {summary['labeler']} ({summary['labels_by']}), {summary['pairs']} пар, "
             f"{summary['companies']} компании, новости за {args.days} дн. Доли меток 0/1/2: "
             + " / ".join(f"{summary['label_share'][g]:.0%}" for g in "012") + ".\n",
             "| Способ | P@5 (метка ≥ 1) | P@5 (метка 2) | nDCG@10 |", "|---|---|---|---|"]
    lines += [f"| {n} | {m['p_at_5']:.2f} | {m['p_at_5_strict']:.2f} | {m['ndcg_at_10']:.2f} |" for n, m in summary["metrics"].items()]
    comps = data.demo_companies()
    lines += ["", "nDCG@10 по компаниям (5 компаний — мало для вывода о среднем; смотрите, везде ли разница в одну сторону):", "",
              "| Способ | " + " | ".join(comps) + " |", "|---" * (len(comps) + 1) + "|"]
    lines += [f"| {n} | " + " | ".join(f"{v[c]:.2f}" for c in comps) + " |" for n, v in summary["ndcg_at_10_by_company"].items()]
    (OUT / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
