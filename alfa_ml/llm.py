"""Вызов разрешённых LLM: модель по роли шага, JSON-ответ, кэш на диске, повторы, журнал расхода."""
import hashlib
import json
import sqlite3
import threading
import time

from openai import OpenAI

from alfa_ml import config

# с пустым ключом OpenAI() падает при создании; в replay клиент не вызывается (ask_json отвечает из кэша или отказом)
_client = OpenAI(api_key=config.LLM_API_KEY or "replay", base_url=config.LLM_BASE_URL, timeout=180, max_retries=0)
_db = sqlite3.connect(config.STATE_DIR / "llm_cache.sqlite", check_same_thread=False)
_db.execute("create table if not exists cache (k text primary key, model text, response text, cost real, ts real)")
_lock = threading.Lock()


class LLMError(RuntimeError):
    pass


def _key(model: str, system: str, user: str) -> str:
    return hashlib.sha256(f"{model}\n{system}\n{user}".encode()).hexdigest()


def _parse_json(text: str) -> dict:
    """Модели иногда оборачивают JSON в ```json …``` или добавляют текст вокруг."""
    start = text.find("{")
    if start < 0:
        raise LLMError(f"в ответе нет JSON: {text[:200]}")
    return json.JSONDecoder().raw_decode(text[start:])[0]   # первый объект: Kimi иногда пишет два JSON подряд


def ask_json(role: str, system: str, user: str, *, retries: int = 3) -> tuple[dict, dict]:
    """Возвращает (JSON-ответ, метаданные вызова для трассировки)."""
    model = config.MODELS.get(role) or config.EVAL_MODELS[role]
    reasoning = config.REASONING.get(role, False)
    k = _key(model + ("+r" if reasoning else ""), system, user)
    with _lock:
        row = _db.execute("select response, cost from cache where k=?", (k,)).fetchone()
    if row:
        return json.loads(row[0]), {"model": model, "cached": True, "cost": 0.0}
    if config.LLM_MODE == "replay":
        raise LLMError("ключа к моделям нет: режим replay, доступны только ответы из снапшота")
    last = None
    for attempt in range(1, retries + 1):
        try:
            t = time.time()
            r = _client.chat.completions.create(
                model=model, temperature=0,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                extra_body={} if reasoning else {"reasoning": {"enabled": False}},
            )
            text = r.choices[0].message.content or ""
            data = _parse_json(text)
            cost = float(getattr(r.usage, "cost", 0) or 0)
            with _lock:
                _db.execute("insert or replace into cache values (?,?,?,?,?)",
                            (k, model, json.dumps(data, ensure_ascii=False), cost, time.time()))
                _db.commit()
            return data, {"model": model, "cached": False, "cost": cost,
                          "tokens": r.usage.total_tokens, "sec": round(time.time() - t, 1)}
        except Exception as e:  # сеть, обрыв прокси, кривой JSON — повторяем
            last = e
            if "Budget has been exceeded" in str(e):
                break
            time.sleep(3 * attempt)
    raise LLMError(f"{model}: {type(last).__name__}: {str(last)[:300]}")


def spent_today() -> float:
    with _lock:
        row = _db.execute("select coalesce(sum(cost),0) from cache where ts > ?", (time.time() - 86400,)).fetchone()
    return row[0]


def spend_by_model() -> dict:
    """Ответов в кэше и рублей по моделям за всё время (кэш хранит и цену каждого живого вызова)."""
    with _lock:
        rows = _db.execute("select model, count(*), coalesce(sum(cost),0) from cache group by model").fetchall()
    return {m: {"calls": n, "rub": round(c, 2), "rub_per_call": round(c / n, 3) if n else None} for m, n, c in rows}
