"""Снапшот для проверки без ключа: карточки, разборы новостей и ответы моделей, полученные вживую.

Запуск: uv run python -X utf8 tools/export_snapshot.py
Пишет snapshot/ml.sqlite.gz и snapshot/llm_cache.sqlite.gz. Сервис без state/ разворачивает их при старте (config.py).
Черновики, профили показа и ответы Account в снапшот не идут: проверяющий начинает с пресетов ролей.
"""
import gzip
import shutil
import sqlite3
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE, OUT = ROOT / "state", ROOT / "snapshot"
DROP = ("profiles", "drafts", "results", "responses")   # правки о компании и версии карточек остаются: на них ссылаются карточки

OUT.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    for name in ("ml.sqlite", "llm_cache.sqlite"):
        copy = Path(tmp) / name
        src, dst = sqlite3.connect(STATE / name), sqlite3.connect(copy)
        src.backup(dst)                                   # согласованная копия, даже если сервис запущен
        src.close()
        if name == "ml.sqlite":
            for t in DROP:
                dst.execute(f"delete from {t}")
            dst.commit()
        dst.execute("vacuum")
        print(name, {t: dst.execute(f"select count(*) from {t}").fetchone()[0]
                     for (t,) in dst.execute("select name from sqlite_master where type='table'")})
        dst.close()
        with open(copy, "rb") as f, gzip.open(OUT / f"{name}.gz", "wb", compresslevel=9) as g:
            shutil.copyfileobj(f, g)
        print(" ->", OUT / f"{name}.gz", (OUT / f"{name}.gz").stat().st_size // 1000, "КБ")
