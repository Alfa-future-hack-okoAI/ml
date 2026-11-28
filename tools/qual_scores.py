"""Балл связи версии отборочного этапа (коммит d4f3783, 26.10 15:43 — последний до дедлайна 18:00) на нынешних
разобранных новостях: для сравнения «финал против отбора» в tools/eval_heldout.py.

Берутся старые pipeline.match и шаблоны этого коммита; разбор новостей (таблицы шаблонов) — нынешний из базы,
потому что повторный разбор старыми промптами стоил бы сотен вызовов модели. То есть сравниваются правила отбора.
Старый код работает на копии базы (state/qual_d4f3783/state), рабочая база не трогается.

Запуск: uv run python -X utf8 tools/qual_scores.py
Итог — docs/quality/heldout/qual_scores.json: {"компания|новость": балл} для компаний из docs/quality/heldout/companies.json
(его пишет eval_heldout.py), а без него — для компаний разметки эксперта.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "d4f3783"
WT = ROOT / "state" / f"qual_{COMMIT}"
OUT = ROOT / "docs" / "quality" / "heldout" / "qual_scores.json"
CHILD = r'''
import json, os, sys
from alfa_ml import data, store, pipeline as pl
companies, out = json.loads(sys.argv[1]), {}
arts = [a for a in store.articles(24 * 30, 0) if a.templates]
for uid in companies:
    c = data.context(uid)[0]
    for a in arts:
        out[f"{uid}|{a.news_id}"] = pl.match(a, uid, c).score
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"))
print("пар", len(out))
'''


def main():
    if not (WT / "code").exists():
        subprocess.run(["git", "worktree", "add", "--detach", str(WT / "code"), COMMIT], cwd=ROOT, check=True)
    (WT / "state").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "state" / "ml.sqlite", WT / "state" / "ml.sqlite")
    chosen = OUT.parent / "companies.json"     # выбор компаний eval_heldout.py: эксперта + случайные из базы
    if chosen.exists():
        companies = sorted({c for v in json.loads(chosen.read_text(encoding="utf-8")).values() for c in v})
    else:
        expert = ROOT / "docs" / "quality" / "expert" / "labels_expert1_claude.jsonl"
        companies = sorted({json.loads(x)["company_id"] for x in expert.read_text(encoding="utf-8").splitlines()})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    env = {**__import__("os").environ, "RABBITMQ_ENABLED": "0", "ACCOUNT_RABBITMQ_ENABLED": "0",
           "STATE_DIR": str(WT / "state"), "DATA_DIR": str(ROOT / "От организаторов данные для участников"),
           "AS_OF": "2026-10-29T00:00:00+00:00", "LLM_API_KEY": "", "PYTHONIOENCODING": "utf-8"}
    subprocess.run([sys.executable, "-X", "utf8", "-c", CHILD, json.dumps(companies), str(OUT)],
                   cwd=WT / "code", env=env, check=True)


if __name__ == "__main__":
    main()
