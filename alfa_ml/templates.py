"""Шаблоны — схемы решения задачи, без кода: когда применять → какую таблицу заполнить →
какие расчёты → какие правила решают → как ранжировать. Лежат в templates/*.yaml.

В выражениях доступны: c — признаки компании (data.context), t — таблица из новости,
x — результаты расчётов, a — разбор новости; функции share(), any_in(), num().
"""
from functools import lru_cache
from typing import Literal

import yaml
from pydantic import BaseModel
from simpleeval import EvalWithCompoundTypes

from alfa_ml import config


class Field(BaseModel):
    name: str
    type: Literal["number", "text", "enum", "bool"] = "text"
    values: list[str] = []
    description: str


class Rule(BaseModel):
    when: str
    status: Literal["high_risk", "opportunity", "unaccounted"]
    level: Literal["low", "medium", "high"]
    channel: str
    because: str
    uses: list[str] = []          # признаки компании, на которые опирается правило (для ссылок)


class Boost(BaseModel):
    when: str
    weight: float
    why: str
    uses: list[str] = []


class Template(BaseModel):
    id: str
    version: int = 1
    title: str
    description: str              # для классификатора: какие новости подходят
    keywords: list[str] = []
    table: list[Field] = []
    calculations: dict[str, str] = {}
    rules: list[Rule] = []
    relevance: list[Boost] = []
    bank_query: str = ""
    card_guidance: str = ""
    author: str = "team"


class _Obj(dict):
    """Доступ c.has_credit вместо c['has_credit']; отсутствующее поле — None, а не ошибка."""
    def __getattr__(self, k):
        v = self.get(k)
        return _Obj(v) if isinstance(v, dict) else v


def _share(side: dict, sections) -> float:
    secs = side.get("sections", {}) if side else {}
    return round(sum(v for k, v in secs.items() if k in sections), 3)


FUNCS = {"share": _share, "any_in": lambda a, b: bool(set(a or []) & set(b or [])),
         "num": lambda v, default=0: float(v) if isinstance(v, (int, float)) else default,
         "abs": abs, "min": min, "max": max, "round": round, "len": len}


def evaluate(expr: str, company: dict, table: dict, calc: dict, article: dict):
    ev = EvalWithCompoundTypes(names={"c": _Obj(company), "t": _Obj(table), "x": _Obj(calc), "a": _Obj(article),
                                      "True": True, "False": False, "None": None}, functions=FUNCS)
    return ev.eval(expr)


# Какое предложение профиля компании подтверждает признак (для source_ids правил).
FIELD_SOURCE = {"has_credit": "products", "has_leasing": "products", "has_deposit": "products",
                "has_guarantee": "products", "has_factoring": "products", "has_payroll": "products",
                "has_rko": "products", "has_foreign_trade": "fts", "fts_countries": "fts",
                "okved_section": "okved", "okved_code": "okved", "region": "region", "revenue": "revenue",
                "group_revenue": "revenue", "is_large": "revenue", "buyers": "buyers", "suppliers": "suppliers",
                "buyer_concentration": "buyers", "supplier_concentration": "suppliers"}


def source_ids_for(uid: str, uses: list[str]) -> list[str]:
    return sorted({f"company:{uid}:{FIELD_SOURCE[u]}" for u in uses if u in FIELD_SOURCE})


@lru_cache(maxsize=1)
def load_all() -> dict[str, Template]:
    out = {}
    for f in sorted(config.TEMPLATES_DIR.glob("*.yaml")):
        t = Template(**yaml.safe_load(f.read_text(encoding="utf-8")))
        out[t.id] = t
    return out


def validate(text: str) -> Template:
    """Проверка шаблона перед сохранением (в т.ч. присланного пользователем): схема + выражения разбираются."""
    t = Template(**yaml.safe_load(text))
    dummy = {"buyers": {}, "suppliers": {}}
    for expr in [r.when for r in t.rules] + [b.when for b in t.relevance] + list(t.calculations.values()):
        try:
            evaluate(expr, dummy, {}, {}, {})
        except (SyntaxError, NameError) as e:
            raise ValueError(f"выражение «{expr}»: {e}")
        except Exception:
            pass   # на пустых данных выражение может упасть по типам — синтаксис при этом верный
    return t


def save(text: str) -> Template:
    t = validate(text)
    (config.TEMPLATES_DIR / f"{t.id}.yaml").write_text(text, encoding="utf-8")
    load_all.cache_clear()
    return t
