"""Выражения в YAML (признаки компании, правила шаблонов): безопасный разбор simpleeval и функции, доступные в них.

Переменные: r — сырые поля компании, f — уже посчитанные признаки (в features/*.yaml);
c — признаки компании, t — таблица из новости, x — расчёты шаблона, a — связь новости с компанией (в templates/*.yaml).
"""
import re

from simpleeval import (EvalWithCompoundTypes, FeatureNotAvailable, FunctionNotDefined, IterableTooLong, NameNotDefined,
                        NumberTooHigh)

# Что песочница запрещает всегда, а не из-за пустых данных: при проверке шаблона или признака это отказ.
FORBIDDEN = (FunctionNotDefined, FeatureNotAvailable, NumberTooHigh, IterableTooLong, NameNotDefined)

# Раздел ОКВЭД (буква) по первым двум цифрам кода.
_SECTIONS = [(1, 3, "A"), (5, 9, "B"), (10, 33, "C"), (35, 35, "D"), (36, 39, "E"), (41, 43, "F"),
             (45, 47, "G"), (49, 53, "H"), (55, 56, "I"), (58, 63, "J"), (64, 66, "K"), (68, 68, "L"),
             (69, 75, "M"), (77, 82, "N"), (84, 84, "O"), (85, 85, "P"), (86, 88, "Q"), (90, 93, "R"),
             (94, 96, "S"), (97, 98, "T"), (99, 99, "U")]
SECTION_NAMES = {"A": "сельское хозяйство", "B": "добыча", "C": "обрабатывающие производства", "D": "энергетика",
                 "E": "водоснабжение и отходы", "F": "строительство", "G": "торговля", "H": "транспорт и логистика",
                 "I": "гостиницы и общепит", "J": "IT и связь", "K": "финансы", "L": "недвижимость",
                 "M": "профессиональные услуги", "N": "административные услуги", "O": "госуправление",
                 "P": "образование", "Q": "здравоохранение", "R": "культура и спорт", "S": "прочие услуги",
                 "T": "домохозяйства", "U": "экстерриториальные организации"}


def okved_section(code) -> str | None:
    try:
        two = int(str(code).split(".")[0][:2])
    except ValueError:
        return None
    return next((s for lo, hi, s in _SECTIONS if lo <= two <= hi), None)


class Obj(dict):
    """Доступ c.has_credit вместо c['has_credit']; отсутствующее поле — None, а не ошибка."""
    def __getattr__(self, k):
        if k.startswith("__"):          # служебные атрибуты (pydantic, copy, pickle) — как у обычного dict
            raise AttributeError(k)
        v = self.get(k)
        return Obj(v) if isinstance(v, dict) else v


def _share(side: dict, sections) -> float:
    secs = side.get("sections", {}) if side else {}
    return round(sum(v for k, v in secs.items() if k in sections), 3)


# Общие слова названий ОКВЭД: по ним «отрасль совпала» не считается («торговля» есть и у топлива, и у автомобилей)
_GENERIC = {"торго", "оптов", "розни", "деяте", "услуг", "прочи", "облас", "связа", "включ", "други", "подоб",
            "групп", "собст", "управ", "самоо", "полны", "числе", "основ", "видов", "сфере", "отрас", "секто",
            "финан",   # «финансовый сектор» в мере для банков и ПАО ≠ «финансовая аренда (лизинг)» (held-out 29.11)
            "рынок", "рынка", "компа", "предп", "бизне", "произ"}
_BROAD = re.compile(r"все\w* отрасл|всех отрасл|вся экономик|всей экономик|экономика в целом|"
                    r"все\w* компани|всех компаний|бизнес в целом|весь бизнес|все\w* налогоплательщик|всех налогоплательщик", re.I)


def _stems(text) -> set[str]:
    return {w[:5] for w in re.findall(r"[а-яё]{5,}", str(text or "").lower())} - _GENERIC


def sector_hit(text, okved_name) -> bool:
    """Названная в новости отрасль совпала с ОКВЭД компании по началу слова: «топливный рынок» — «торговля моторным
    топливом». Общие слова («торговля», «деятельность», «услуги») не считаются."""
    return bool(_stems(text) & _stems(okved_name))


def broad_sectors(text) -> bool:
    """Новость о всей экономике: названы «все отрасли», «экономика в целом». Пустое поле — не «все отрасли», а «модель
    не извлекла»: раньше оно считалось всей экономикой, и мера без таблицы касалась любой компании (held-out 29.11)."""
    return bool(_BROAD.search(str(text or "")))


FUNCS = {"share": _share, "sector_hit": sector_hit, "broad_sectors": broad_sectors, "any_in": lambda a, b: bool(set(a or []) & set(b or [])),
         "num": lambda v, default=0: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else default,
         "okved_section": okved_section, "bool": bool, "abs": abs, "min": min, "max": max, "round": round, "len": len}


def evaluate(expr: str, **names):
    ev = EvalWithCompoundTypes(names={**{k: Obj(v) if isinstance(v, dict) else v for k, v in names.items()},
                                      "True": True, "False": False, "None": None}, functions=FUNCS)
    return ev.eval(expr)


_REF = re.compile(r"\b([a-z])\.([a-z_][a-z0-9_]*)")


def refs(expr: str) -> set[tuple[str, str]]:
    """Какие поля читает выражение: {("c", "has_credit"), ("t", "direction")}. Для проверки и показа входов."""
    return set(_REF.findall(expr))
