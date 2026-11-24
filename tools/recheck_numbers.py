"""Применить проверку чисел (pipeline.number_in_quote) к уже разобранным новостям в state/ml.sqlite.

Зачем: проверка встроена в разбор 24.11; новости, разобранные раньше, держат посчитанные в уме проценты
(«на 10,1 коп.» → 0,083 %). Число, которого нет в своей цитате, становится пустым — как при новом разборе.
Запуск: uv run python -X utf8 tools/recheck_numbers.py [--dry-run]. Повторный запуск ничего не меняет.
С --llm-table — ещё и проверка второй моделью полей-толкований (pipeline.check_tables, поля TABLE_CHECK_FIELDS):
один вызов проверяющей модели на новость, где такие поля заполнены, в --workers потоков.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("RABBITMQ_ENABLED", "0")
os.environ.setdefault("ACCOUNT_RABBITMQ_ENABLED", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alfa_ml import store  # noqa: E402
from alfa_ml import pipeline as pl  # noqa: E402
from alfa_ml import templates as tpl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--llm-table", action="store_true")
ap.add_argument("--workers", type=int, default=4)
args = ap.parse_args()
known = tpl.load_all()
changed = 0
for a in store.articles(24 * 365 * 5, 1):
    dirty = False
    for h in a.templates:
        numbers = {f.name for f in known[h.template_id].table if f.type == "number"} if h.template_id in known else set()
        for v in h.table:
            if v.name in numbers and isinstance(v.value, (int, float)) and not isinstance(v.value, bool) \
                    and not pl.number_in_quote(v.value, v.quote):
                print(f"{a.title[:60]} | {h.template_id}.{v.name} = {v.value} | {(v.quote or '')[:60]}")
                v.value, dirty = None, True
    if dirty:
        changed += 1
        if not args.dry_run:
            store.save_article(a)
print("новостей изменено:", changed, "(dry-run)" if args.dry_run else "")

if args.llm_table:
    todo = [a for a in store.articles(24 * 365 * 5, 1) if a.parsed_by == "llm" and any(
        v.name in pl.TABLE_CHECK_FIELDS and v.value not in (None, "unknown", "none") and v.quote
        for h in a.templates for v in h.table)]
    print("к проверке второй моделью:", len(todo), flush=True)

    def one(a):
        _, rej = pl.check_tables(a.templates)
        if rej and not args.dry_run:
            store.save_article(a)
        return a, rej

    n = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for a, rej in ex.map(one, todo):
            n += bool(rej)
            for r in rej:
                print(f"{a.title[:60]} | {r['template']}.{r['name']} = {r['value']} | {r['reason'][:90]}", flush=True)
    print("новостей изменено проверкой таблиц:", n)
