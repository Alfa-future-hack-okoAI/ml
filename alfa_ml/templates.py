"""Шаблоны — схемы решения задачи, без кода: когда применять → какую таблицу заполнить →
какие расчёты → какие правила решают → как ранжировать. Лежат в templates/*.yaml.

В выражениях доступны: c — признаки компании (features/*.yaml), t — таблица из новости,
x — результаты расчётов, a — связь новости с компанией; функции — alfa_ml/expr.py FUNCS.
Каждое имя c./t./x./a. в выражении проверяется при сохранении: опечатка не пройдёт молча.
"""
from functools import lru_cache
from typing import Literal

import yaml
from pydantic import BaseModel
from alfa_ml import config
from alfa_ml import expr as expr_mod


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
    story_key: list[str] = []     # поля таблицы, совпадение которых значит «то же событие» (alfa_ml/stories.py)
    author: str = "team"
    scope: list[str] = []         # пусто — для всех компаний; иначе только для перечисленных company_id


def evaluate(expr: str, company: dict, table: dict, calc: dict, article: dict):
    return expr_mod.evaluate(expr, c=company, t=table, x=calc, a=article)


ARTICLE_FIELDS = {"okved_hit", "okved_n", "region_hit", "counterparty_hit", "countries", "importance", "modality"}   # pipeline._article_ctx


def source_ids_for(company: dict, uses: list[str]) -> list[str]:
    """Предложение-источник каждого признака, на который опирается правило (правка пользователя — user:...)."""
    src = company.get("_src", {})
    return sorted({src.get(u, f"company:{company.get('company_id')}:{u}") for u in uses})


def applies(t: "Template", company: dict) -> bool:
    return not t.scope or company.get("company_id") in t.scope


@lru_cache(maxsize=1)
def load_all() -> dict[str, Template]:
    """Командные шаблоны (templates/) и пользовательские (state/user_templates/); id не пересекаются — это проверяет save()."""
    out = {}
    for f in sorted(config.TEMPLATES_DIR.glob("*.yaml")) + sorted(config.USER_TEMPLATES_DIR.glob("*.yaml")):
        t = Template(**yaml.safe_load(f.read_text(encoding="utf-8")))
        out[t.id] = t
    return out


def visible(keys: set[str]) -> dict[str, Template]:
    """Шаблоны, которые видит компания (keys — её id в разных сервисах): командные и свои, без шаблонов других компаний."""
    return {i: t for i, t in load_all().items() if not t.scope or keys & set(t.scope)}


def owned_by_other(old: "Template | None", scope: list[str] | None) -> bool:
    return bool(old and old.author != "team" and old.scope and scope is not None and not set(old.scope) & set(scope))


def delete(tid: str) -> Template:
    """Удалить шаблон пользователя: файл уходит в _history (…@vN.deleted.yaml), его можно вернуть руками."""
    t = load_all().get(tid)
    src = config.USER_TEMPLATES_DIR / f"{tid}.yaml"
    if not t or t.author == "team" or not src.exists():
        raise ValueError(f"шаблона «{tid}» нет среди шаблонов пользователей")
    hist = config.USER_TEMPLATES_DIR / "_history"
    hist.mkdir(exist_ok=True)
    src.replace(hist / f"{tid}@v{t.version}.deleted.yaml")
    load_all.cache_clear()
    return t


def team_templates() -> list[Template]:
    """Шаблоны команды — только они идут в общий разбор каждой новости (pipeline.process_article)."""
    return [t for t in load_all().values() if t.author == "team"]


def validate(text: str) -> Template:
    """Проверка шаблона перед сохранением (в т.ч. присланного пользователем): схема, выражения разбираются,
    все имена c./t./x./a. существуют."""
    from alfa_ml import features
    t = Template(**yaml.safe_load(text))
    known = {"c": features.names() | {"company_id"}, "t": {f.name for f in t.table}, "x": set(t.calculations),
             "a": ARTICLE_FIELDS}
    exprs = [r.when for r in t.rules] + [b.when for b in t.relevance] + list(t.calculations.values())
    for e in exprs:
        for var, attr in expr_mod.refs(e):
            if var in known and attr not in known[var]:
                raise ValueError(f"выражение «{e}»: {var}.{attr} не существует; доступны: {', '.join(sorted(known[var]))}")
        try:
            evaluate(e, {"buyers": {}, "suppliers": {}}, {}, {}, {})
        except (SyntaxError, NameError, *expr_mod.FORBIDDEN) as err:   # open(), __import__, 9**9**9 — запрещены песочницей
            raise ValueError(f"выражение «{e}»: {err}")
        except Exception:
            pass   # на пустых данных выражение может упасть по типам — синтаксис при этом верный
    if bad := [k for k in t.story_key if k not in known["t"]]:
        raise ValueError(f"story_key: полей {', '.join(bad)} нет в таблице шаблона")
    for u in {u for r in t.rules for u in r.uses} | {u for b in t.relevance for u in b.uses}:
        if u not in known["c"]:
            raise ValueError(f"uses: признака «{u}» нет в реестре features/*.yaml")
    return t


def save(text: str, author: str, scope: list[str] | None = None) -> Template:
    """Сохранить шаблон новой версией; прежняя версия — в templates/_history/.
    Автора задаёт вызывающий код, а не поле author в присланном YAML: «team» — только с админ-токеном (api.py)."""
    t = validate(text)
    old = load_all().get(t.id)
    if old and old.author == "team" and author != "team":
        raise ValueError(f"шаблон «{t.id}» принадлежит команде; выберите другой id")
    if owned_by_other(old, scope):           # тот же id у другой компании: не перезаписываем чужой шаблон
        raise ValueError(f"шаблон «{t.id}» уже есть у другой компании; выберите другой id")
    t = t.model_copy(update={"version": max(t.version, old.version + 1) if old else t.version, "author": author,
                             **({"scope": scope} if scope is not None else {})})
    if t.author != "team" and not t.scope:   # без scope шаблон пользователя срабатывал бы для всех компаний
        raise ValueError("шаблон пользователя действует только для его компании: укажите company_id")
    folder = config.TEMPLATES_DIR if t.author == "team" else config.USER_TEMPLATES_DIR
    if old:
        hist = folder / "_history"
        hist.mkdir(exist_ok=True)
        src = folder / f"{t.id}.yaml"
        if src.exists():
            (hist / f"{t.id}@v{old.version}.yaml").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    config.write_atomic(folder / f"{t.id}.yaml", yaml.safe_dump(t.model_dump(), allow_unicode=True, sort_keys=False))
    load_all.cache_clear()
    return t
