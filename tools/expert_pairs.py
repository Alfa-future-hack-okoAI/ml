"""Разметка пар «компания × новость» экспертами: выгрузка набора и страница разметки для человека.

Зачем: офлайн-метрики отбора (tools/eval_ranking.py) и применимости (tools/eval_match.py) считались по меткам модели
Kimi. Для финальных метрик пары размечают эксперты. Набор — все пары, уже размеченные судьёй
(docs/quality/ranking_labels.jsonl), плюс текущий пул отбора (как в eval_ranking.py, окно новостей до AS_OF).
Метки судьи в набор не попадают: эксперт размечает вслепую.

Запуск:
  uv run python -X utf8 tools/expert_pairs.py export           # docs/quality/expert/pairs.json — все пары и профили
  uv run python -X utf8 tools/expert_pairs.py page --half       # docs/quality/expert/label_pairs.html — половина пар
Страница открывается в браузере без сервера: метки сохраняются в браузере, кнопка «Скачать» отдаёт
labels_<имя>.jsonl; его кладут в docs/quality/expert/.
Половина: весь пул отбора (без него не посчитать P@5 и nDCG) и случайные пары применимости поровну по компаниям.
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("RABBITMQ_ENABLED", "0")
os.environ.setdefault("ACCOUNT_RABBITMQ_ENABLED", "0")
os.environ.setdefault("AS_OF", "2026-10-24T05:00:00+00:00")   # то же окно пула, что в eval_ranking.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ranking as er  # noqa: E402
from alfa_ml import config, data, store, stories, pipeline as pl  # noqa: E402

OUT = config.ROOT / "docs" / "quality" / "expert"
PAIRS = OUT / "pairs.json"
SCALE = ("2 — событие прямо меняет деньги или работу ЭТОЙ компании через её признаки (отрасль, кредиты, ВЭД, "
         "контрагенты, регион). 1 — касается косвенно: через всю экономику или смежную отрасль, без явной связи "
         "с признаками компании. 0 — не касается бизнеса этой компании. Общая макроновость для компании без кредита "
         "и ВЭД — обычно 1, а не 2.")


def ranking_pool() -> set[tuple[str, str]]:
    arts_all = [a for a in store.articles(24 * 7, pl.TRIAGE_MIN) if a.templates]
    heads = stories.group(arts_all)
    arts = [a for a in arts_all if heads.get(a.news_id, {}).get("story_id", a.news_id) == a.news_id]
    rnd = random.Random(20261024)
    pool = set()
    for uid in data.demo_companies():
        ms = er.methods(arts, uid, data.context(uid)[0])
        ids = {a.news_id for m in ms.values() for a in m[:10]} | {a.news_id for a in rnd.sample(arts, min(5, len(arts)))}
        pool |= {(uid, n) for n in ids}
    return pool


def export():
    judged = {(r["company_id"], r["news_id"]) for r in map(json.loads, er.LABELS.read_text(encoding="utf-8").splitlines())}
    pool = ranking_pool()
    pairs, profiles, missing = [], {}, 0
    for uid, nid in sorted(judged | pool):
        a = store.article(nid)
        if a is None:
            missing += 1
            continue
        if uid not in profiles:
            profiles[uid] = er.profile_text(uid)
        pairs.append({"company_id": uid, "news_id": nid, "in_ranking_pool": (uid, nid) in pool,
                      "date": f"{a.published_at:%d.%m.%Y}" if a.published_at else "", "title": a.title,
                      "summary": a.summary})
    OUT.mkdir(parents=True, exist_ok=True)
    PAIRS.write_text(json.dumps({"scale": SCALE, "profiles": profiles, "pairs": pairs}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    print(f"пар {len(pairs)} (пул отбора {sum(p['in_ranking_pool'] for p in pairs)}), компаний {len(profiles)}, "
          f"нет новости в базе: {missing}")


def half(pairs: list[dict]) -> list[dict]:
    pool = [p for p in pairs if p["in_ranking_pool"]]
    rest = [p for p in pairs if not p["in_ranking_pool"]]
    need = len(pairs) // 2 - len(pool)
    by = {}
    for p in rest:
        by.setdefault(p["company_id"], []).append(p)
    rnd = random.Random(20261128)
    for v in by.values():
        rnd.shuffle(v)
    picked, i = [], 0
    while len(picked) < need and any(i < len(v) for v in by.values()):     # по одной паре с компании по кругу
        picked += [v[i] for v in by.values() if i < len(v)][:need - len(picked)]
        i += 1
    return pool + picked


def page(only_half: bool):
    d = json.loads(PAIRS.read_text(encoding="utf-8"))
    pairs = half(d["pairs"]) if only_half else d["pairs"]
    random.Random(7).shuffle(pairs)                 # порядок не выдаёт, из какого способа отбора пара
    profiles = {p["company_id"]: d["profiles"][p["company_id"]] for p in pairs}
    payload = json.dumps({"scale": d["scale"], "profiles": profiles,
                          "pairs": [{k: p[k] for k in ("company_id", "news_id", "date", "title", "summary")} for p in pairs]},
                         ensure_ascii=False).replace("</", "<\\/")
    html = (Path(__file__).with_name("expert_pairs_page.html").read_text(encoding="utf-8")
            .replace("/*DATA*/null", payload))
    out = OUT / "label_pairs.html"
    out.write_text(html, encoding="utf-8")
    print(f"страница: {out} — пар {len(pairs)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "page"])
    ap.add_argument("--half", action="store_true")
    args = ap.parse_args()
    export() if args.cmd == "export" else page(args.half)


if __name__ == "__main__":
    main()
