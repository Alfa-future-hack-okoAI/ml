"""Надёжность источника и модальность события по reliability.yaml (правит финаналитик).

Уровень источника умножает балл связи новости с компанией; модальность (прогноз, слух) сдвигает уровень канала влияния.
"""
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import yaml


FILE = Path(__file__).with_name("reliability.yaml")
LEVELS = ["low", "medium", "high"]


@lru_cache(maxsize=1)
def load() -> dict:
    return yaml.safe_load(FILE.read_text(encoding="utf-8")) if FILE.exists() else {"source_tiers": [], "modality": {}}


def tier(source: str | None, url: str | None) -> dict:
    """{tier, title, weight} для источника новости; не нашёлся — default_tier (или вес 1, если файла нет)."""
    d = load()
    host = urlparse(url or "").netloc.lower()
    src = (source or "").lower()
    for t in d.get("source_tiers", []):
        for m in t.get("match", []):
            m = m.lower()
            if src == m or host == m or host.endswith("." + m) or host.endswith("-" + m):
                return t
    default = d.get("default_tier")
    return next((t for t in d.get("source_tiers", []) if t["tier"] == default),
                {"tier": "unknown", "title": "Не задан", "weight": 1.0})


def modality(name: str) -> dict:
    return load().get("modality", {}).get(name) or {"title": name, "level_shift": 0}


def shift_level(level: str, name: str) -> str:
    i = LEVELS.index(level) + int(modality(name).get("level_shift", 0))
    return LEVELS[max(0, min(len(LEVELS) - 1, i))]
