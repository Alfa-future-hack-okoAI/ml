"""Отбор новостей на отложенных по времени данных: новости после окна, на котором подбирались правила.

Зачем: tools/eval_ranking.py считает P@5 и nDCG на новостях до AS_OF 24.10 05:00, а на парах из этого окна
подбирались правила шаблонов (разметка docs/quality/expert/labels_expert1_claude.jsonl, train-часть). Здесь —
новости с 24.10 05:00 по 28.10 и четыре способа отбора:
  наш балл (pipeline.match), версия отборочного этапа (коммит d4f3783, баллы — tools/qual_scores.py),
  «совпала отрасль ОКВЭД, затем важность», «важность и свежесть, без компании».
Компании: 24 из разметки эксперта и --extra случайных из базы (зерно фиксировано; список —
docs/quality/heldout/companies.json, при повторном запуске дополняется, а не меняется).
Пул — первые 10 новостей каждого способа для каждой компании (пулинг, как в TREC). Неразмеченная пара пула
(после правки правил, если её не доразметили) считается нерелевантной; их число — в отчёте.
Сюжет (stories.group) — одна позиция с меткой первой публикации; наш способ ставит его по самому сильному для
компании пересказу (pl.rank_key), как service._pick. Метка относится к событию, поэтому новых пар это не требует.
Окно 24.10–28.10 отложенным осталось только для правил 28.11: по его ложным карточкам 29.11 правила правились снова.
K выбраны по экрану: 3 — строки карточек в дайджесте чата, 4 — карточки виджета на главной,
10 — «Самое важное» на странице аналитики (nDCG@10, MRR@10). Кривая P@K для K = 1…10 — в json.

P@K имеет смысл, только если у компании есть хотя бы K релевантных новостей: иначе даже идеальный отбор
не наберёт 1,0. Поэтому главный срез — компании, у которых в пуле не меньше --min-rel (4) новостей с меткой ≥ 1
(отбор компаний по объединённому пулу всех способов — одинаково для всех способов). Для всех компаний
отчёт даёт метрики без этого потолка: R-precision (точность в первых R, где R — число релевантных у компании),
Hit Rate@K (есть ли в первых K хоть одна релевантная), MRR@10 и nDCG@10.
Эти метрики ранжируют весь поток, а продукт показывает только карточки с баллом ≥ MIN_MATCH_SCORE: поэтому
отдельно — точность показанных карточек из первых трёх и заполнение трёх мест (покрытие).

Разметка — Kimi-K2.6 с промптом eval_ranking.SYSTEM (тот же судья и промпт, что у прежних меток; в разборе
новостей и карточках не участвует), по вызову на пару, параллельно. Метки дописываются в
docs/quality/ranking_labels.jsonl и повторно не покупаются.
Срез «без train-пар» убирает пары train-части разметки эксперта, на которых подбирались правила.
Доверительные интервалы — бутстреп по компаниям (единица расчёта — лента одной компании).

--window old — обратная проверка на месяце до окна (29.09 – 24.10 05:00): правила раунда 29.11 подбирались на новом
окне и этих новостей не видели, но ранние версии правил подбирались на разметке эксперта отсюда — поэтому добавлены
срезы «без пар разметки эксперта» и «только случайные компании». Итог — heldout_eval_old.json и .md.
Точность и полнота показанных: показ — первые 10 с баллом ≥ MIN_MATCH_SCORE; полнота — показанные релевантные /
min(10, релевантные компании в пуле) —
полнота с потолком (R_cap@10, как в BEIR): показ ограничен 10 карточками, и при 15 релевантных в пуле
простая полнота не поднялась бы выше 0,67 даже у идеального отбора; среднее по компаниям.
--reserve-rub — сколько рублей дневного лимита на шлюзе (GET /key/info, tools/llm_budget.py) не трогать: разметка
сверяется с сервером каждые 25 вызовов и останавливается, дойдя до резерва.

Запуск:
  uv run python -X utf8 tools/eval_heldout.py --extra 40 --plan   # выбрать компании, посчитать пул, без модели
  uv run python -X utf8 tools/eval_heldout.py [--window old] [--extra 60] [--workers 48] [--max-rub 150]
  ... --max-rub 0 — только пересчитать отчёт по имеющимся меткам, без модели
Баллы версии отборочного этапа досчитываются сами (tools/qual_scores.py), если компаний в них нет.
Итог — docs/quality/heldout_eval.json и .md.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

os.environ.setdefault("RABBITMQ_ENABLED", "0")
os.environ.setdefault("ACCOUNT_RABBITMQ_ENABLED", "0")
os.environ["AS_OF"] = "2026-10-29T00:00:00+00:00"   # конец отложенного окна: в базе нет новостей позже 28.10
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ranking as er  # noqa: E402
from eval_match import split_of  # noqa: E402
from alfa_ml import config, data, llm, stories, store  # noqa: E402
from alfa_ml import pipeline as pl  # noqa: E402
from llm_budget import remaining as server_remaining  # noqa: E402

CUT = datetime.fromisoformat("2026-10-24T05:00:00+00:00")   # AS_OF прежней оценки: новости до него видел подбор правил
OUT = config.ROOT / "docs" / "quality"
EXPERT = OUT / "expert" / "labels_expert1_claude.jsonl"
QUAL = OUT / "heldout" / "qual_scores.json"
CHOSEN = OUT / "heldout" / "companies.json"
POOL_K, BOOT = 10, 2000
QUAL_MIN_MATCH = 0.35   # порог показа версии отборочного этапа (config.py d4f3783); наш порог — config.MIN_MATCH_SCORE
NAMES = {"ours": "наш балл связи (финал)", "qual": "версия отборочного этапа (d4f3783)",
         "okved": "совпала отрасль ОКВЭД, затем важность", "fresh": "важность и свежесть, без компании"}


def p_at(labs, k, strict=False):
    return sum(1 for x in labs[:k] if (x == 2 if strict else x >= 1)) / k


def r_prec(labs, r):
    return sum(1 for x in labs[:r] if x >= 1) / r if r else 0.0


def mrr(labs, k=10):
    return next((1 / (i + 1) for i, x in enumerate(labs[:k]) if x >= 1), 0.0)


def boot(per_company: dict, fn, rnd) -> tuple[float, float, float]:
    comps = list(per_company)
    point = sum(fn(per_company[c]) for c in comps) / len(comps)
    xs = sorted(sum(fn(per_company[c]) for c in s) / len(s) for s in
                ([rnd.choice(comps) for _ in comps] for _ in range(BOOT)))
    return round(point, 3), round(xs[int(BOOT * .025)], 3), round(xs[int(BOOT * .975)], 3)


def choose_companies(extra: int) -> list[str]:
    expert = sorted({json.loads(x)["company_id"] for x in EXPERT.read_text(encoding="utf-8").splitlines()})
    chosen = json.loads(CHOSEN.read_text(encoding="utf-8")) if CHOSEN.exists() else {"expert": expert, "extra": []}
    if len(chosen["extra"]) < extra:
        base = sorted(set(data.companies().index) - set(expert))
        order = random.Random(20261129).sample(base, len(base))     # одна и та же очередь: дополнение, а не новая выборка
        chosen["extra"] = order[:extra]
        CHOSEN.parent.mkdir(parents=True, exist_ok=True)
        CHOSEN.write_text(json.dumps(chosen, ensure_ascii=False, indent=1), encoding="utf-8")
    return chosen["expert"] + chosen["extra"][:extra] if extra else chosen["expert"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", type=int, default=0, help="сколько случайных компаний базы добавить к 24 эксперта")
    ap.add_argument("--min-rel", type=int, default=4, help="главный срез: компании с ≥ стольких релевантных в пуле")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--max-rub", type=float, default=150)
    ap.add_argument("--window", choices=("new", "old"), default="new", help="new — 24.10–28.10; old — 29.09–24.10")
    ap.add_argument("--reserve-rub", type=float, default=100, help="остаток лимита на шлюзе, который не тратить")
    ap.add_argument("--plan", action="store_true", help="только выбрать компании и посчитать, сколько пар разметить")
    args = ap.parse_args()
    companies = choose_companies(args.extra)
    qual = json.loads(QUAL.read_text(encoding="utf-8")) if QUAL.exists() else {}
    if not {k.split("|")[0] for k in qual} >= set(companies):
        subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).with_name("qual_scores.py"))], check=True)
        qual = json.loads(QUAL.read_text(encoding="utf-8"))
    expert = [json.loads(x) for x in EXPERT.read_text(encoding="utf-8").splitlines()]
    train = {(r["company_id"], r["news_id"]) for r in expert if split_of(r["company_id"], r["news_id"]) == "train"}
    arts_all = [a for a in store.articles(24 * 30, pl.TRIAGE_MIN) if a.templates]
    heads = stories.group(arts_all)      # пересказы одного события в пул не берём
    arts = [a for a in arts_all if heads.get(a.news_id, {}).get("story_id", a.news_id) == a.news_id
            and a.published_at and (a.published_at >= CUT) == (args.window == "new")]
    sfx = "" if args.window == "new" else "_old"
    head_ids = {a.news_id for a in arts}
    orders, ctx, shown = {}, {}, {}
    for uid in companies:
        company = data.context(uid)[0]
        ms = er.methods(arts, uid, company)
        # Продукт берёт из сюжета самый сильный для компании пересказ (service._pick), а метка относится к событию:
        # сюжет ранжируется по лучшему члену, метку получает его первая публикация (новых пар разметки не нужно)
        best = {}
        for a in arts_all:
            h = heads.get(a.news_id, {}).get("story_id", a.news_id)
            if h in head_ids:
                m = pl.match(a, uid, company)
                if h not in best or pl.rank_key(m, a) < pl.rank_key(*best[h]):
                    best[h] = (m, a)
        ours_score = {h: best[h][0].score for h in head_ids}
        # продукт показывает карточку, только если балл связи ≥ MIN_MATCH_SCORE (сейчас 0,30); у d4f3783 — свой порог 0,35;
        # простые способы порога не имеют и показывают первые K всегда
        shown[uid] = {"ours": sum(v >= config.MIN_MATCH_SCORE for v in ours_score.values()),
                      "qual": sum(qual.get(f"{uid}|{a.news_id}", 0) >= QUAL_MIN_MATCH for a in arts),
                      "okved": len(arts), "fresh": len(arts)}
        orders[uid] = {"ours": sorted(arts, key=lambda a: pl.rank_key(*best[a.news_id])),
                       "qual": sorted(arts, key=lambda a: -qual.get(f"{uid}|{a.news_id}", 0)),
                       "okved": ms[next(n for n in ms if n.startswith("совпала"))],
                       "fresh": ms[next(n for n in ms if n.startswith("важность"))]}
        ctx[uid] = er.profile_text(uid)
    have = {}
    if er.LABELS.exists():
        for x in er.LABELS.read_text(encoding="utf-8").splitlines():
            r = json.loads(x)
            have[(r["company_id"], r["news_id"])] = r
    todo = {(uid, a.news_id): a for uid in companies for o in orders[uid].values() for a in o[:POOL_K]
            if (uid, a.news_id) not in have}
    left = server_remaining()
    print(f"новостей в окне {len(arts)}, компаний {len(companies)}, разметить {len(todo)}; "
          f"остаток лимита на шлюзе {left:.0f} ₽, резерв {args.reserve_rub:.0f} ₽", flush=True)
    if args.plan:
        return
    stop = [left - args.reserve_rub < 5]
    lock, spent, done = threading.Lock(), [0.0], [0]

    def label(key):
        uid, nid = key
        a = todo[key]
        check = False
        if spent[0] >= args.max_rub or stop[0]:
            return
        user = f"Компания:\n{ctx[uid]}\n\nНовость ({a.published_at:%d.%m.%Y}): {a.title}\n{a.summary}"
        try:
            out, meta = llm.ask_json("judge", er.SYSTEM, user)
            r = {"company_id": uid, "news_id": nid, "title": a.title, "label": int(out["label"]),
                 "why": out.get("why", ""), "labeler": meta["model"]}
        except Exception as e:
            print("не размечена:", uid, a.title[:60], "—", str(e)[:100], flush=True)
            return
        with lock:
            spent[0] += meta.get("cost", 0)
            have[key] = r
            with er.LABELS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            done[0] += 1
            check = done[0] % 25 == 0
            if done[0] % 50 == 0:
                print(f"размечено {done[0]}/{len(todo)}, {spent[0]:.1f} ₽", flush=True)
        if check:
            try:
                rest = server_remaining()
            except Exception as e:      # шлюз не ответил — считаем по своему счёту от начального остатка
                print("остаток на шлюзе не получен:", str(e)[:80], flush=True)
                rest = left - spent[0]
            if rest - args.reserve_rub < 5:      # запас 5 ₽ на вызовы, уже отправленные параллельно
                stop[0] = True
                print(f"стоп: остаток на шлюзе {rest:.1f} ₽, резерв {args.reserve_rub:.0f} ₽", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(label, list(todo)))
    missing = sum(1 for k in todo if k not in have)
    rnd = random.Random(20261129)
    pool = {uid: {(uid, a.news_id) for o in orders[uid].values() for a in o[:POOL_K]} for uid in companies}
    n_rel = {uid: sum(1 for p in pool[uid] if p in have and have[p]["label"] >= 1) for uid in companies}
    rich = [u for u in companies if n_rel[u] >= args.min_rel]
    expert_all = {(r["company_id"], r["news_id"]) for r in expert}
    expert_companies = {r["company_id"] for r in expert}
    report = {"window": f"{CUT:%d.%m.%Y %H:%M} – 28.10.2026" if args.window == "new" else f"29.09.2026 – {CUT:%d.%m.%Y %H:%M}", "news": len(arts), "companies": len(companies),
              "companies_expert": 24, "companies_random": len(companies) - 24,
              "labeler": config.EVAL_MODELS["judge"], "prompt": "tools/eval_ranking.py SYSTEM",
              "relevant_in_pool_by_company": dict(sorted(n_rel.items(), key=lambda t: -t[1])),
              "labeled_now": done[0], "unlabeled_in_pool": missing, "spent_rub": round(spent[0], 2), "variants": {}}
    variants = ((f"компании с ≥{args.min_rel} релевантными в пуле", rich, set()),
                (f"компании с ≥{args.min_rel} релевантными, без train-пар разметки", rich, train),
                ("все компании", companies, set()))
    if args.window == "old":
        variants += (("все компании, без пар разметки эксперта", companies, expert_all),
                     ("только случайные компании (не из разметки эксперта)", [u for u in companies if u not in expert_companies], set()))
    for variant, comps, drop in variants:
        per = {m: {} for m in NAMES}
        pairs = set()
        for uid in comps:
            for m, order in orders[uid].items():
                per[m][uid] = [have[(uid, a.news_id)]["label"] for a in order
                               if (uid, a.news_id) in have and (uid, a.news_id) not in drop]
            pairs |= {p for p in pool[uid] if p not in drop}
        rel = {uid: sum(1 for p in pool[uid] if p not in drop and p in have and have[p]["label"] >= 1) for uid in comps}
        labs_all = [have[p]["label"] for p in pairs if p in have]
        v = {"companies": len(comps), "pairs": len(pairs),
             "label_share": {g: round(labs_all.count(g) / max(1, len(labs_all)), 3) for g in (0, 1, 2)},
             "ceiling": {f"P@{k}": round(sum(min(k, rel[u]) / k for u in comps) / len(comps), 3) for k in (3, 4)},
             "metrics": {}, "diff_vs_ours": {}}
        for m in NAMES:
            vis = {u: (per[m][u], shown[u][m]) for u in comps}
            seen = {u: t for u, t in vis.items() if t[1] > 0}
            v["metrics"][m] = {
                "shown P@3": boot(seen, lambda t: p_at(t[0], min(3, t[1])), rnd),
                "coverage@3": boot(vis, lambda t: min(3, t[1]) / 3, rnd),
                "no cards": round(sum(t[1] == 0 for t in vis.values()) / len(vis), 3),
                "P@3": boot(per[m], lambda l: p_at(l, 3), rnd), "P@4": boot(per[m], lambda l: p_at(l, 4), rnd),
                "HR@3": boot(per[m], lambda l: float(p_at(l, 3) > 0), rnd),
                "R-prec": boot({u: (per[m][u], rel[u]) for u in comps}, lambda t: r_prec(*t), rnd),
                "MRR@10": boot(per[m], mrr, rnd),
                "nDCG@10": boot(per[m], lambda l: er.ndcg(l, 10), rnd),
                "P@3 strict": boot(per[m], lambda l: p_at(l, 3, True), rnd),
                "shown precision@10": boot(seen, lambda t: p_at(t[0], min(10, t[1])), rnd),
                "shown recall@10": boot({u: (per[m][u], shown[u][m], rel[u]) for u in comps if rel[u]},
                                        lambda t: sum(x >= 1 for x in t[0][:min(10, t[1])]) / min(10, t[2]), rnd),
                "P@K curve": [round(sum(p_at(per[m][c], k) for c in comps) / len(comps), 3) for k in range(1, 11)]}
        for m in ("qual", "okved", "fresh"):
            paired = {c: (per["ours"][c], per[m][c]) for c in comps}
            v["diff_vs_ours"][m] = {
                "P@3": boot(paired, lambda t: p_at(t[0], 3) - p_at(t[1], 3), rnd),
                "P@4": boot(paired, lambda t: p_at(t[0], 4) - p_at(t[1], 4), rnd),
                "nDCG@10": boot(paired, lambda t: er.ndcg(t[0], 10) - er.ndcg(t[1], 10), rnd)}
        report["variants"][variant] = v
    (OUT / f"heldout_eval{sfx}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    fmt = lambda t: f"{t[0]:.2f} [{t[1]:.2f}–{t[2]:.2f}]"
    caveat = ("Окно 24–28.10 — не отложенное: по его ложным карточкам 29.11 подбирались правила (docs/CHANGES.md). "
              "Отложенная проверка — heldout_eval_old.md. " if args.window == "new" else
              "Правила раунда 29.11 подбирались на окне 24–28.10 и этих новостей не видели. ")
    gap = (f"Неразмеченных пар в пуле {missing}: они считаются нерелевантными, то есть числа — нижняя граница. "
           if missing else "Все пары пула размечены. ")
    lines = ["# Отбор новостей: окно " + ("24–28.10" if args.window == "new" else "29.09–24.10 (отложенная проверка)") + "\n",
             f"Новости {report['window']} ({report['news']} событий), {report['companies']} компаний "
             f"({report['companies_expert']} из разметки эксперта, {report['companies_random']} случайных из базы). "
             f"Разметка — {report['labeler']}, промпт {report['prompt']}. В скобках — 95% бутстреп по компаниям.\n",
             caveat + gap + "Сюжет из нескольких пересказов — одна позиция: наш способ ставит его по сильнейшему "
             "для компании пересказу, как продукт; метка — у первой публикации.\n"]
    for variant, v in report["variants"].items():
        lines += [f"## {variant}: {v['companies']} компаний, {v['pairs']} пар, доли меток 0/1/2: "
                  + " / ".join(f"{v['label_share'][g]:.0%}" for g in (0, 1, 2))
                  + f"; потолок P@3 {v['ceiling']['P@3']:.2f}, P@4 {v['ceiling']['P@4']:.2f}", "",
                  "| Способ | P@3 | P@4 | HR@3 | R-precision | MRR@10 | nDCG@10 |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {NAMES[m]} | " + " | ".join(fmt(x[k]) for k in ("P@3", "P@4", "HR@3", "R-prec", "MRR@10", "nDCG@10")) + " |"
                  for m, x in v["metrics"].items()]
        lines += ["", "Что видит человек: продукт не показывает карточки с баллом связи ниже "
                  f"{config.MIN_MATCH_SCORE}. Точность — по показанным из первых трёх (компании без карточек — вне среднего), "
                  "заполнение — сколько из трёх мест занято:", "",
                  "| Способ | точность показанных (до 3) | заполнение трёх мест | компаний без карточек | точность показанных (до 10) | полнота показанных (до 10) |", "|---|---|---|---|---|---|"]
        lines += [f"| {NAMES[m]} | {fmt(x['shown P@3'])} | {fmt(x['coverage@3'])} | {x['no cards']:.0%} | {fmt(x['shown precision@10'])} | {fmt(x['shown recall@10'])} |"
                  for m, x in v["metrics"].items()]
        lines += ["", "Разница «наш балл минус способ»:", "", "| Способ | ΔP@3 | ΔP@4 | ΔnDCG@10 |", "|---|---|---|---|"]
        lines += [f"| {NAMES[m]} | {fmt(x['P@3'])} | {fmt(x['P@4'])} | {fmt(x['nDCG@10'])} |" for m, x in v["diff_vs_ours"].items()]
        lines += ["", "P@K, K = 1…10:", "", "| Способ | " + " | ".join(map(str, range(1, 11))) + " |", "|---" * 11 + "|"]
        lines += [f"| {NAMES[m]} | " + " | ".join(f"{p:.2f}" for p in x["P@K curve"]) + " |" for m, x in v["metrics"].items()]
        lines.append("")
    (OUT / f"heldout_eval{sfx}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"размечено сейчас {done[0]}, не размечено {missing}, потрачено {spent[0]:.1f} ₽")


if __name__ == "__main__":
    main()
