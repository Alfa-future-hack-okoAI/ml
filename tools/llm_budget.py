"""Остаток лимита LLM на шлюзе организаторов (LiteLLM, GET /key/info) — по данным сервера, а не локального кэша.

Запуск: uv run python -X utf8 tools/llm_budget.py
Печатает потрачено/лимит/остаток и время сброса; ключ берётся из .env и не печатается.
"""
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def key_info() -> dict:
    env = dict(l.split("=", 1) for l in (ROOT / ".env").read_text(encoding="utf-8").splitlines() if "=" in l and not l.startswith("#"))
    root = env["LLM_BASE_URL"].strip().rstrip("/").rsplit("/v1", 1)[0]
    req = urllib.request.Request(root + "/key/info", headers={"Authorization": f"Bearer {env['LLM_API_KEY'].strip()}"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())["info"]


def remaining() -> float:
    i = key_info()
    return (i.get("max_budget") or 0) - (i.get("spend") or 0)


if __name__ == "__main__":
    i = key_info()
    out = {k: i.get(k) for k in ("spend", "max_budget", "soft_budget", "budget_duration", "budget_reset_at", "total_spend", "rpm_limit", "tpm_limit", "max_parallel_requests")}
    out["remaining"] = round((i.get("max_budget") or 0) - (i.get("spend") or 0), 2) if i.get("max_budget") else None
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
