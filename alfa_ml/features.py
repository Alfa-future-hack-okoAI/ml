"""Признаки компании — таблица метрик в features/*.yaml: формула над сырыми полями → значение → предложение-источник.

Порядок: сырые поля (data.raw_*) → признаки по реестру, по порядку файла → правки пользователя поверх.
Каждый признак получает предложение-источник (company:<uid>:<name> или user:<uid>:<name> для правки),
на которое ссылаются правила шаблонов и карточка, и строку FeatureValue, которую видит пользователь.
"""
import re
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal

import yaml
from jinja2.sandbox import SandboxedEnvironment
from pydantic import BaseModel

from alfa_ml import config
from alfa_ml.contracts import FeatureValue, Sentence
from alfa_ml.expr import FORBIDDEN, SECTION_NAMES, evaluate, refs

FEATURES_DIR = config.ROOT / "features"          # командные признаки
USER_FILE = config.USER_FEATURES_FILE              # добавленные пользователями (через чат или API) — не в git
NAME = re.compile(r"^[a-z_][a-z0-9_]*$")
ORIGIN_DOC = {"data": "данные организаторов (CSV)", "account": "Account-Service", "user": "со слов пользователя"}


class Feature(BaseModel):
    name: str
    title: str
    type: Literal["bool", "number", "text", "list", "object"] = "text"
    expr: str
    from_: list[str] = []
    text: str = ""
    editable: bool = True
    prompt: bool = True
    labels: dict[str, str] = {}   # код → подпись для человека и модели (USN → «упрощённая (УСН)»)
    scope: list[str] = []         # пусто — для всех компаний; иначе только для перечисленных company_id
    author: str = "team"
    version: int = 1

    def __init__(self, **kw):
        if "from" in kw:
            kw["from_"] = kw.pop("from")
        super().__init__(**kw)


def rub(x) -> str:
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return "нет данных"
    # десятичная запятая: «60,4 млрд ₽»; модель переписывала «60.4» в карточки как есть
    return (f"{x / 1e9:.1f} млрд ₽".replace(".", ",") if x >= 1e9 else f"{x / 1e6:.0f} млн ₽" if x >= 1e6
            else f"{x:,.0f} ₽".replace(",", " "))


def pct(x) -> str:
    """0.364 → «36,4%»: модель переписывала доли как есть, и в карточке стояло «доля 0,364»."""
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return "нет данных"
    return f"{x * 100:.1f}%".replace(".", ",")


# Песочница: поле text приходит и от пользователя (POST /v1/features, чат). Обычный Environment исполнял
# «{{ cycler.__init__.__globals__.os… }}» — произвольный код на сервере.
_env = SandboxedEnvironment()
_env.globals.update(rub=rub, pct=pct, section_name=lambda s: SECTION_NAMES.get(s, "?"),
                    # {'C': 0.46, 'G': 0.21} → «C обрабатывающие производства 46%, G торговля 21%»: модель видит, что раздел — широкая группа
                    sections=lambda d: ", ".join(f"{k} {SECTION_NAMES.get(k, '?')} {v:.0%}" for k, v in
                                                 sorted((d or {}).items(), key=lambda kv: -kv[1])) or "нет данных")


def _fmt(v) -> str:
    if v is None or v == [] or v == "":
        return "нет данных"
    if isinstance(v, bool):
        return "да" if v else "нет"
    if isinstance(v, list):
        return ", ".join(map(str, v))
    if isinstance(v, float):
        return rub(v) if v >= 1e5 else f"{v:g}"
    return str(v)


@lru_cache(maxsize=1)
def load_all() -> list[Feature]:
    out, seen = [], set()
    files = sorted(FEATURES_DIR.glob("*.yaml")) + ([USER_FILE] if USER_FILE.exists() else [])   # пользовательские — последними
    for f in files:
        for d in yaml.safe_load(f.read_text(encoding="utf-8")) or []:
            ft = Feature(**d)
            if ft.name in seen:
                out = [x for x in out if x.name != ft.name]     # более поздний файл переопределяет признак
            seen.add(ft.name)
            out.append(ft)
    return out


def visible(keys: set[str]) -> list[Feature]:
    """Признаки, которые видит компания: командные и свои, без признаков других компаний."""
    return [f for f in load_all() if not f.scope or keys & set(f.scope)]


def names() -> set[str]:
    return {f.name for f in load_all()}


def compute(raw: dict, uid: str, overrides: list[dict] | None = None) -> tuple[dict, dict[str, Sentence], list[FeatureValue]]:
    """→ (признаки для правил, предложения-источники, строки таблицы для показа)."""
    over = {}
    for o in overrides or []:                     # правки идут по версиям: последняя побеждает
        if o["name"] == "user_notes":
            notes = over.setdefault("user_notes", {**o, "value": []})
            notes["value"] = notes["value"] + [o["value"]]
        else:
            over[o["name"]] = o
    origin = raw.get("_origin", "data")
    f, src, rows = {"company_id": uid}, {}, []
    for ft in load_all():
        if ft.scope and uid not in ft.scope and raw.get("external_id") not in ft.scope:
            continue
        try:
            v = evaluate(ft.expr, r=raw, f=f)
        except Exception:
            v = None
        o = over.get(ft.name)
        if o is not None:
            v = o["value"]
        v = dict(v) if isinstance(v, dict) else v           # Obj → обычный dict, чтобы значение сериализовалось
        f[ft.name] = v
        org = "user" if o is not None else origin
        sid = f"{'user' if o is not None else 'company'}:{uid}:{ft.name}"
        shown = ft.labels.get(v, v) if isinstance(v, str) else v
        try:
            text = _env.from_string(ft.text).render(v=shown, r=raw) if ft.text and v not in (None, [], "") else f"{ft.title}: {_fmt(shown)}"
        except Exception:
            text = f"{ft.title}: {_fmt(v)}"
        if o is not None:
            ts = str(o.get("ts", ""))[:10]
            text += f" (со слов пользователя{', ' + '.'.join(reversed(ts.split('-'))) if ts else ''})"
        rows.append(FeatureValue(name=ft.name, title=ft.title, value=v, origin=org, source_id=sid, formula=ft.expr,
                                 from_fields=ft.from_, note=o.get("note") if o else None, author=ft.author))
        if ft.prompt and v not in (None, [], ""):   # пустые признаки модели не показываем — только в таблице для пользователя
            src[sid] = Sentence(id=sid, kind="user" if o is not None else "company",
                                doc=f"Профиль компании {raw.get('name') or uid} — {ORIGIN_DOC[org]}", text=text + ".")
    f["_src"] = {r.name: r.source_id for r in rows}
    return f, src, rows


# ── добавление признака (пользователем или командой): проверка → запись в features/user.yaml с версией ──
def validate(text: str, raw_fields: set[str]) -> Feature:
    d = yaml.safe_load(text)
    d = d[0] if isinstance(d, list) else d
    ft = Feature(**d)
    if not NAME.match(ft.name):
        raise ValueError(f"имя признака «{ft.name}»: только латиница, цифры и _")
    known = [x.name for x in load_all() if x.name != ft.name]
    for var, attr in refs(ft.expr):
        if var == "r" and attr not in raw_fields:
            raise ValueError(f"сырого поля r.{attr} нет; доступны: {', '.join(sorted(raw_fields))}")
        if var == "f" and attr not in known:
            raise ValueError(f"признака f.{attr} нет в реестре")
        if var not in ("r", "f"):
            raise ValueError(f"в формуле признака доступны только r. и f., а не {var}.")
    try:
        evaluate(ft.expr, r={}, f={})
    except (SyntaxError, NameError, *FORBIDDEN) as e:   # open(), __import__, 9**9**9 — запрещено песочницей
        raise ValueError(f"формула «{ft.expr}»: {e}")
    except Exception:
        pass
    if ft.text:
        try:
            _env.from_string(ft.text)
        except Exception as e:
            raise ValueError(f"текст признака не разбирается: {e}")
    return ft


def save(ft: Feature) -> Feature:
    path = USER_FILE
    items = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else []
    items = items or []
    old = next((x for x in load_all() if x.name == ft.name), None)
    if ft.author == "team":    # командные признаки — только файлами features/*.yaml в репозитории, через ревью
        raise ValueError("командный признак нельзя добавить через API: только файлом в features/")
    if not ft.scope:           # без scope признак пользователя попал бы в контекст и промпты всех компаний
        raise ValueError("признак пользователя действует только для его компании: укажите company_id")
    if old and old.author == "team":
        raise ValueError(f"признак «{ft.name}» задан командой; выберите другое имя")
    if old and old.scope and not set(old.scope) & set(ft.scope):
        raise ValueError(f"признак «{ft.name}» уже есть у другой компании; выберите другое имя")
    ft = ft.model_copy(update={"version": (old.version + 1) if old else 1})
    hist = config.STATE_DIR / "user_features_history"
    hist.mkdir(exist_ok=True)
    if old:
        (hist / f"{old.name}@v{old.version}.yaml").write_text(yaml.safe_dump([_dump(old)], allow_unicode=True), encoding="utf-8")
    items = [x for x in items if x.get("name") != ft.name] + [_dump(ft)]
    config.write_atomic(path, yaml.safe_dump(items, allow_unicode=True, sort_keys=False))
    load_all.cache_clear()
    return ft


def delete(name: str) -> Feature:
    """Удалить признак пользователя; копия — в state/user_features_history (…@vN.deleted.yaml)."""
    items = (yaml.safe_load(USER_FILE.read_text(encoding="utf-8")) if USER_FILE.exists() else None) or []
    old = next((x for x in load_all() if x.name == name), None)
    if not old or old.author == "team" or not any(x.get("name") == name for x in items):
        raise ValueError(f"признака «{name}» нет среди признаков пользователей")
    hist = config.STATE_DIR / "user_features_history"
    hist.mkdir(exist_ok=True)
    (hist / f"{name}@v{old.version}.deleted.yaml").write_text(yaml.safe_dump([_dump(old)], allow_unicode=True), encoding="utf-8")
    config.write_atomic(USER_FILE, yaml.safe_dump([x for x in items if x.get("name") != name], allow_unicode=True, sort_keys=False))
    load_all.cache_clear()
    return old


def _dump(ft: Feature) -> dict:
    d = ft.model_dump(exclude_defaults=False)
    d["from"] = d.pop("from_")
    return d


def now() -> str:
    return datetime.now(timezone.utc).isoformat()
