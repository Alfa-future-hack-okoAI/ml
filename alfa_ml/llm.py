"""Вызов разрешённых LLM: модель по роли шага, JSON-ответ, кэш на диске, повторы, журнал расхода."""
import contextvars
import hashlib
import json
import sqlite3
import threading
import time

from openai import OpenAI

from alfa_ml import config

# с пустым ключом OpenAI() падает при создании; в replay клиент не вызывается (ask_json отвечает из кэша или отказом)
REQUEST_TIMEOUT_SECONDS = 180
REASONING_OPTIONS = {
    "off": ("", {"reasoning": {"enabled": False}}),
    "on": ("+r", {}),
    "low": ("+r:low", {"reasoning": {"effort": "low"}}),
}
_client = OpenAI(api_key=config.LLM_API_KEY or "replay", base_url=config.LLM_BASE_URL,
                 timeout=REQUEST_TIMEOUT_SECONDS, max_retries=0)
_db = sqlite3.connect(config.STATE_DIR / "llm_cache.sqlite", check_same_thread=False)
_db.execute("create table if not exists cache (k text primary key, model text, response text, cost real, ts real)")
_lock = threading.Lock()


class LLMError(RuntimeError):
    pass


# Срок всей операции (карточка, ответ чата): ставит вызывающий код, ask_json не начинает попытку после него
# и укорачивает таймаут попытки до остатка. Без срока провайдер, который тормозит, держал карточку до ~9,5 мин.
op_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar("llm_deadline", default=None)


def human_reason(e: Exception) -> str:
    """Причина отказа модели для пользователя — без стектрейса и адресов."""
    s = str(e)
    if "бюджет" in s or "Budget" in s:
        return "исчерпан дневной бюджет на модели"
    if "replay" in s:
        return "ключа к моделям нет (режим без модели)"
    if "истекло" in s or "Timeout" in s or "timed out" in s:
        return "модель не ответила вовремя"
    if "JSON" in s:
        return "модель вернула ответ не той формы"
    return "провайдер моделей недоступен"


def _key(model: str, system: str, user: str) -> str:
    return hashlib.sha256(f"{model}\n{system}\n{user}".encode()).hexdigest()


def _parse_json(text: str) -> dict:
    """Модели иногда оборачивают JSON в ```json …``` или добавляют текст вокруг."""
    start = text.find("{")
    if start < 0:
        raise LLMError(f"в ответе нет JSON: {text[:200]}")
    return json.JSONDecoder().raw_decode(text[start:])[0]   # первый объект: Kimi иногда пишет два JSON подряд


def ask_json(role: str, system: str, user: str, *, retries: int = 3,
             deadline: float | None = None) -> tuple[dict, dict]:
    """Возвращает (JSON-ответ, метаданные вызова для трассировки)."""
    model = config.MODELS.get(role) or config.EVAL_MODELS[role]
    cache_suffix, request_options = REASONING_OPTIONS.get(config.REASONING.get(role, "off"), REASONING_OPTIONS["off"])
    k = _key(model + cache_suffix, system, user)
    with _lock:
        row = _db.execute("select response, cost from cache where k=?", (k,)).fetchone()
    if row:
        return json.loads(row[0]), {"model": model, "cached": True, "cost": 0.0}
    if config.LLM_MODE == "replay":
        raise LLMError("ключа к моделям нет: режим replay, доступны только ответы из снапшота")
    if config.BUDGET_RUB > 0 and spent_today() > config.BUDGET_RUB:   # 0 — без потолка ML; чат и POST /v1/news открыты наружу: без этой проверки они тратили без потолка
        raise LLMError(f"дневной бюджет LLM {config.BUDGET_RUB:.0f} ₽ исчерпан")
    last = None
    # срок операции: явный параметр (подготовка Account-Service) или op_deadline (карточка, чат) — какой раньше
    end = min((d for d in (deadline, op_deadline.get()) if d is not None), default=None)
    for attempt in range(1, retries + 1):
        left = (end - time.monotonic()) if end else None
        if left is not None and left < 3:
            raise LLMError(f"{model}: время на генерацию истекло" + (f" ({type(last).__name__})" if last else ""))
        timeout = min(REQUEST_TIMEOUT_SECONDS, config.LLM_TIMEOUTS.get(role, config.LLM_TIMEOUTS["default"]), left or 10**6)
        try:
            t = time.time()
            r = _client.chat.completions.create(
                model=model, temperature=0, timeout=timeout,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                extra_body=request_options,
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
            if attempt == retries or "Budget has been exceeded" in str(e):
                break
            delay = 3 * attempt
            if end is not None and time.monotonic() + delay >= end:
                break
            time.sleep(delay)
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
