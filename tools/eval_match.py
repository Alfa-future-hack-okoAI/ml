"""Применимость новости к компании: где балл связи (pipeline.match) ошибается.

Зачем: жюри просило точнее проверять, касается ли новость компании. Скрипт набирает положительные и отрицательные
пары «компания × новость», размечает их независимой моделью и показывает ошибки порога MIN_MATCH_SCORE
и каждого правила relevance в шаблонах: на каких парах правило срабатывает, а новость компании не касается.

Пул на компанию: лучшие --top по нашему баллу, --border пограничных (балл от 0,2 до порога) и --rand случайных.
Разметка — та же модель и та же инструкция, что в tools/eval_ranking.py (0 — не касается, 1 — косвенно, 2 — прямо),
в тот же файл docs/quality/ranking_labels.jsonl: размеченная пара повторно не покупается.
Компании по умолчанию — компании шести проверочных пользователей финала, которые есть в CSV организаторов.

Запуск:   uv run python -X utf8 tools/eval_match.py [--max-rub 100] [--days 7] [--workers 4] [--companies U_1,U_2]
Без ключа (или --no-label) — только отчёт по уже размеченным парам; так его пересчитывают после правки шаблонов.
Отчёт — по всем размеченным парам выбранных компаний. Итог — docs/quality/match_eval.md и match_eval.json.

--split train|test: обычное случайное разбиение размеченных пар 70/30 (split_of). Правила шаблонов подбираются только
по train; test считается один раз после заморозки правил, и на слайд идут его числа. С --split компании — все
из файла меток, если --companies не задан явно.
"""
import hashlib
import argparse
import json
import os
import random
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("RABBITMQ_ENABLED", "0")
os.environ.setdefault("ACCOUNT_RABBITMQ_ENABLED", "0")
os.environ.setdefault("AS_OF", "2026-10-24T05:00:00+00:00")   # окно новостей фиксировано, как в eval_ranking.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alfa_ml import config, data, llm, stories, store  # noqa: E402
from alfa_ml import pipeline as pl  # noqa: E402
from tools.eval_ranking import LABELS, OUT, SYSTEM, profile_text  # noqa: E402

# компании пользователей F_93095, F_11036, F_7823, F_64980, F_12800, F_45687 (Account-Service fixtures/generated/
# user_company_roles.csv); U_129448, U_193720, U_24164 в CSV организаторов нет — их данные только в Account
FINAL_COMPANIES = ["U_119157", "U_131546", "U_186149", "U_240744", "U_85503", "U_210720", "U_211261", "U_75600",
                   "U_90104", "U_158882", "U_22880", "U_22998", "U_155922", "U_33625", "U_24323", "U_258632",
                   "U_9030", "U_79909", "U_79924"]


TEST_SHARE = 0.3


def split_of(company_id: str, news_id: str) -> str:
    """train или test. По хешу пары, а не по порядку строк: часть пары не меняется, когда метки дописываются,
    и у разметки аналитика пары попадают в те же части."""
    h = int(hashlib.sha1(f"{company_id}|{news_id}".encode()).hexdigest()[:8], 16)
    return "test" if h % 1000 < TEST_SHARE * 1000 else "train"


def load_labels(path: Path = LABELS) -> dict:
    have = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            have[(r["company_id"], r["news_id"])] = r
    return have


def pool_for(uid, company, arts, args, rnd):
    scored = sorted(((pl.match(a, uid, company).score, a) for a in arts), key=lambda x: (-x[0], x[1].news_id))
    top = [a for s, a in scored[:args.top]]
    border = [a for s, a in scored if 0.2 <= s < config.MIN_MATCH_SCORE]
    rest = [a for s, a in scored[args.top:]]
    pick = top + rnd.sample(border, min(args.border, len(border))) + rnd.sample(rest, min(args.rand, len(rest)))
    return {a.news_id: a for a in pick}


def label_all(todo, have, args):
    lock, spent = threading.Lock(), [0.0]

    def one(item):
        uid, a, prof = item
        with lock:
            if spent[0] >= args.max_rub:
                return
        user = f"Компания:\n{prof}\n\nНовость ({a.published_at:%d.%m.%Y}): {a.title}\n{a.summary}"
        try:
            out, meta = llm.ask_json("judge", SYSTEM, user)
            r = {"company_id": uid, "news_id": a.news_id, "title": a.title, "label": int(out["label"]),
                 "why": out.get("why", ""), "labeler": meta["model"]}
        except (llm.LLMError, KeyError, ValueError, TypeError) as e:
            print("не размечена:", uid, a.title[:60], "—", str(e)[:80], flush=True)
            return
        with lock:
            spent[0] += meta.get("cost", 0)
            have[(uid, a.news_id)] = r
            with LABELS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n = len([1 for k in have if k[0] in args.companies])
            if n % 20 == 0:
                print(f"размечено {n}, потрачено {spent[0]:.1f} ₽", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, todo))
    return spent[0]


def report(rows, args, spent):
    thr = config.MIN_MATCH_SCORE
    n = len(rows)
    conf = {f"label_{g}": {"pass": sum(1 for r in rows if r["label"] == g and r["score"] >= thr),
                           "below": sum(1 for r in rows if r["label"] == g and r["score"] < thr)} for g in (0, 1, 2)}
    sweep = []
    for t in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6):
        passed = [r for r in rows if r["score"] >= t]
        rel = [r for r in rows if r["label"] >= 1]
        sweep.append({"threshold": t, "passed": len(passed),
                      "precision": round(sum(1 for r in passed if r["label"] >= 1) / len(passed), 3) if passed else None,
                      "recall": round(sum(1 for r in passed if r["label"] >= 1) / len(rel), 3) if rel else None,
                      "direct_recall": round(sum(1 for r in passed if r["label"] == 2) / max(1, sum(1 for r in rows if r["label"] == 2)), 3)})
    fac = defaultdict(list)
    for r in rows:
        for f in r["factors"]:
            fac[f].append(r["label"])
    factors = sorted(({"factor": f, "fired": len(v), "label_0": v.count(0), "label_1": v.count(1), "label_2": v.count(2)}
                      for f, v in fac.items()), key=lambda x: (-x["label_0"] / x["fired"], -x["fired"]))
    fp = sorted((r for r in rows if r["label"] == 0 and r["score"] >= thr), key=lambda r: -r["score"])
    fn = [r for r in rows if r["label"] == 2 and r["score"] < thr]
    summary = {"labeler": args.labeler if args.labels else config.EVAL_MODELS["judge"],
               "labels_by": "эксперт" if args.labels else "модель (не люди); в пайплайне не участвует",
               "companies": len({r["company_id"] for r in rows}), "pairs": n, "threshold": thr,
               "okved_sections": sorted({r["c_okved"] for r in rows}), "confusion": conf, "threshold_sweep": sweep,
               "factors": factors, "spent_rub_this_run": round(spent, 2)}
    tag = args.tag
    (OUT / f"{tag}.json").write_text(json.dumps({**summary, "false_positives": fp, "false_negatives": fn},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["# Применимость новости к компании: где ошибается балл связи\n",
         f"Разметка: {summary['labeler']} ({summary['labels_by']}): 0 — не касается, 1 — косвенно, 2 — прямо. "
         f"{n} пар, {summary['companies']} компаний, разделы ОКВЭД {', '.join(summary['okved_sections'])}. "
         f"Порог связи {thr}. Пересчёт без модели: `uv run python -X utf8 tools/eval_match.py --no-label`.\n",
         "## Сколько пар проходит порог\n", "| Метка | Проходит порог | Ниже порога |", "|---|---|---|"]
    L += [f"| {g} | {conf[f'label_{g}']['pass']} | {conf[f'label_{g}']['below']} |" for g in (0, 1, 2)]
    L += ["", "## Порог: точность и полнота\n",
          "Точность — доля касающихся (метка ≥ 1) среди прошедших порог; полнота — доля прошедших среди касающихся; "
          "«прямые» — доля прошедших среди пар с меткой 2.\n",
          "| Порог | Проходит | Точность | Полнота | Прямые |", "|---|---|---|---|---|"]
    L += [f"| {s['threshold']} | {s['passed']} | {s['precision']} | {s['recall']} | {s['direct_recall']} |" for s in sweep]
    L += ["", "## Правила связи: где срабатывают на неотносящихся новостях\n",
          "| Правило (шаблон: почему) | Сработало | Метка 0 | Метка 1 | Метка 2 |", "|---|---|---|---|---|"]
    L += [f"| {f['factor']} | {f['fired']} | {f['label_0']} | {f['label_1']} | {f['label_2']} |" for f in factors]
    L += ["", f"## Ложные срабатывания: прошли порог, а метка 0 ({len(fp)})\n", "| Компания | Балл | Новость | Почему не касается | Правила |",
          "|---|---|---|---|---|"]
    L += [f"| {r['company_id']} ({r['c_okved']}) | {r['score']} | {r['title'][:90]} | {r['why'][:160]} | "
          f"{'; '.join(r['factors'])[:160]} |" for r in fp[:40]]
    L += ["", f"## Пропуски: метка 2, а балл ниже порога ({len(fn)})\n", "| Компания | Балл | Новость | Почему касается |", "|---|---|---|---|"]
    L += [f"| {r['company_id']} ({r['c_okved']}) | {r['score']} | {r['title'][:90]} | {r['why'][:160]} |" for r in fn]
    (OUT / f"{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rub", type=float, default=100)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--border", type=int, default=4)
    ap.add_argument("--rand", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--companies", default=None)
    ap.add_argument("--split", choices=["train", "test"], help="только пары этой части (split_of)")
    ap.add_argument("--tag", default="match_eval")
    ap.add_argument("--no-label", action="store_true")
    ap.add_argument("--labels", help="метки эксперта (docs/quality/expert/labels_*.jsonl): без модели, "
                                     "отчёт — <tag>_<labeler>.md")
    ap.add_argument("--labeler", default="expert", help="подпись разметчика в отчёте и имени файла")
    args = ap.parse_args()
    if args.labels:
        args.no_label, args.tag = True, f"{args.tag}_{args.labeler}"
    have = load_labels(Path(args.labels)) if args.labels else load_labels()
    if args.split:
        args.no_label, args.tag = True, f"{args.tag}_{args.split}"
        have = {k: v for k, v in have.items() if split_of(*k) == args.split}
    args.companies = ([c for c in args.companies.split(",") if c] if args.companies else
                      sorted({k[0] for k in have}) if args.split else FINAL_COMPANIES)
    arts_all = [a for a in store.articles(24 * args.days, pl.TRIAGE_MIN) if a.templates]
    heads = stories.group(arts_all)              # одно событие — одна пара, пересказы не берём
    arts = [a for a in arts_all if heads.get(a.news_id, {}).get("story_id", a.news_id) == a.news_id]
    rnd = random.Random(20261124)
    todo, pools, ctx = [], {}, {}
    for uid in args.companies:
        company = ctx[uid] = data.context(uid)[0]
        pools[uid] = pool_for(uid, company, arts, args, rnd)
        prof = profile_text(uid)
        todo += [(uid, a, prof) for nid, a in pools[uid].items() if (uid, nid) not in have]
    print(f"пар в пуле: {sum(len(p) for p in pools.values())}, без разметки: {len(todo)}", flush=True)
    spent = 0.0 if args.no_label or config.LLM_MODE == "replay" else label_all(todo, have, args)
    # отчёт — по ВСЕМ размеченным парам этих компаний, а не по текущему пулу: пул зависит от весов, и после правки
    # шаблона «до» и «после» считались бы на разных парах
    rows = []
    for (uid, nid), lab in have.items():
        if uid not in ctx or (a := store.article(nid)) is None or not a.templates:
            continue
        m = pl.match(a, uid, ctx[uid])
        rows.append({**lab, "score": m.score, "importance": a.importance, "c_okved": ctx[uid].get("okved_section"),
                     "a_okved": a.okved_sections, "templates": [h.template_id for h in a.templates],
                     "factors": [f.name for f in m.factors if f.weight > 0]})
    report(rows, args, spent)


if __name__ == "__main__":
    main()
