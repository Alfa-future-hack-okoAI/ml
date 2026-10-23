"""Данные о компаниях: сырые поля из двух источников и контекст компании по реестру признаков.

Источники сырых полей (одни и те же имена — колонки df_Uid_data_hack.csv строчными буквами):
- context из события Account-Service company.ai-preparation.requested — основной, сохраняется в store;
- CSV организаторов — запасной, для компаний, по которым события ещё не было (демо, тесты).
Чистка ловушек данных (DATA.md, вебинар) делается здесь, до признаков.
"""
from functools import lru_cache

import pandas as pd

from alfa_ml import config, features, store
from alfa_ml.contracts import FeatureValue, Sentence
from alfa_ml.expr import SECTION_NAMES, okved_section  # noqa: F401 — SECTION_NAMES нужен другим модулям

JUNK_ID = "U_428697"          # артефакт обезличивания: 12 разных компаний под одним ID (вебинар, вопрос 17)
REVENUE_STUB = 1000           # заглушка «нет данных» (вебинар, вопрос 15)

PROFILE_FIELDS = ["org_type", "okfs_name", "company_age_years_gradation", "eco_mark_label", "mainokved_code",
                  "mainokved_name", "negativemark", "amount_workers_fns_gradation", "amount_workers_spark_gradation",
                  "cl_type", "cl_product_rko_mark", "cl_product_gar_mark", "cl_product_loa_mark", "cl_product_lea_mark",
                  "cl_product_dep_mark", "cl_product_zpp_mark", "fts_flag", "fts_country_name", "factoring_mark",
                  "revenue_company", "group_id", "city", "region", "global_sector"]
BUSINESS_FIELDS = ["sales_model", "primary_sales_channel", "tax_regime", "key_vulnerability", "seasonality", "ceo_goal"]
DERIVED_FIELDS = ["name", "external_id", "fts_countries", "group_revenue", "group_size", "buyers", "suppliers",
                  "is_large", "group_revenue_complete", "excluded_from_ml"]   # последние три — из ml_context Account-Service
RAW_FIELDS = set(PROFILE_FIELDS + BUSINESS_FIELDS + DERIVED_FIELDS)   # что доступно формулам признаков как r.<поле>
BOOL_FIELDS = {f for f in PROFILE_FIELDS if f.endswith("_mark") or f in ("fts_flag", "negativemark")}


def _countries(v) -> list[str]:
    if isinstance(v, list):
        return [str(c).strip().upper() for c in v if str(c).strip()]
    return [c.strip().upper() for c in str(v or "").split(",") if c.strip()]


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(x) else x


# ── CSV организаторов ───────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def companies() -> pd.DataFrame:
    d = pd.read_csv(config.DATA_DIR / "df_Uid_data_hack.csv", sep=";")
    d = d[d.SYNTHETIC_U != JUNK_ID].copy()
    d.loc[d.REVENUE_COMPANY <= REVENUE_STUB, "REVENUE_COMPANY"] = pd.NA
    d["OKVED_SECTION"] = d.MAINOKVED_CODE.map(okved_section)
    d["GROUP_REVENUE"] = d.groupby("GROUP_ID").REVENUE_COMPANY.transform("sum")
    d["GROUP_SIZE"] = d.groupby("GROUP_ID").SYNTHETIC_U.transform("count")
    return d.set_index("SYNTHETIC_U")


@lru_cache(maxsize=1)
def names() -> dict[str, str]:
    """Синтетические названия компаний от команды (companies_names.csv); нет файла — без названий."""
    p = config.COMPANY_NAMES_CSV
    return dict(pd.read_csv(p).values) if p.exists() else {}


@lru_cache(maxsize=1)
def payments() -> pd.DataFrame:
    p = pd.read_csv(config.DATA_DIR / "df_Uid_payment_hack.csv", sep=";")
    p = p[(p.PAYER != p.BENEFICIARY) & (p.PAYER != JUNK_ID) & (p.BENEFICIARY != JUNK_ID)]   # переводы себе — 82% объёма (вебинар 21)
    return p.groupby(["PAYER", "BENEFICIARY"], as_index=False)[["PAY_AMT", "PAY_CNT"]].sum()


def _side(amounts: pd.Series, sections: pd.Series) -> dict:
    """amounts — суммы по контрагентам; sections — раздел ОКВЭД контрагента (NaN — неизвестен)."""
    total = float(amounts.sum())
    if not total:
        return {"total_rub": 0, "count": 0, "top1_share": None, "known_share": 0, "sections": {}}
    known = sections.notna()
    sec = (amounts[known].groupby(sections[known]).sum() / total).round(3).sort_values(ascending=False)
    return {"total_rub": total, "count": int(len(amounts)), "top1_share": round(float(amounts.max() / total), 3),
            "known_share": round(float(amounts[known].sum() / total), 3),
            "sections": {k: float(v) for k, v in sec.head(5).items()}}


@lru_cache(maxsize=4096)
def raw_from_csv(uid: str) -> dict:
    r = companies().loc[uid]
    raw = {k.lower(): (None if pd.isna(v) else v) for k, v in r.items() if k.lower() in PROFILE_FIELDS}
    for k in BOOL_FIELDS:
        raw[k] = raw.get(k) == 1
    raw.update(_origin="data", external_id=uid, name=names().get(uid), fts_countries=_countries(raw.get("fts_country_name")),
               revenue_company=_num(raw.get("revenue_company")), group_revenue=_num(r.GROUP_REVENUE),
               group_size=int(r.GROUP_SIZE))
    p, sec = payments(), companies().OKVED_SECTION
    # тип связи из платежа не следует (вебинар 23) — только факт денег
    for side, me, other in (("buyers", "BENEFICIARY", "PAYER"), ("suppliers", "PAYER", "BENEFICIARY")):
        rows = p[p[me] == uid].set_index(other).PAY_AMT
        raw[side] = _side(rows, pd.Series(rows.index.map(sec), index=rows.index))
    return raw


# ── context из Account-Service ──────────────────────────────────────────────
def raw_from_event(ctx: dict) -> dict:
    co = ctx.get("company") or {}
    prof, biz = co.get("profile") or {}, co.get("business_profile") or {}
    raw = {k: prof.get(k) for k in PROFILE_FIELDS} | {k: biz.get(k) for k in BUSINESS_FIELDS}
    for k in BOOL_FIELDS:
        raw[k] = bool(raw.get(k))
    rev = _num(raw.get("revenue_company"))
    raw.update(_origin="account", external_id=co.get("external_id"), name=co.get("name"),
               fts_countries=_countries(raw.get("fts_country_name")),
               revenue_company=None if rev is not None and rev <= REVENUE_STUB else rev, group_revenue=None, group_size=None)
    mc = ctx.get("ml_context")
    if mc:   # агрегаты Account-Service по всей платёжной сети и группе (docs/ML_CONTEXT.md) — точнее, чем топ-10 ниже
        raw.update(revenue_company=_num(mc.get("revenue")), group_revenue=_num(mc.get("group_revenue")),
                   group_size=mc.get("group_size"), is_large=mc.get("is_large"),
                   group_revenue_complete=mc.get("group_revenue_complete"), excluded_from_ml=mc.get("excluded_from_ml"))
        for side in ("buyers", "suppliers"):
            d = mc.get(side) or {}
            secs = {k: _num(v) for k, v in (d.get("sections") or {}).items()}
            raw[side] = {"total_rub": _num(d.get("total_amount")) or 0, "count": d.get("count") or 0,
                         "top1_share": _num(d.get("top1_share")), "known_share": _num(d.get("known_share")) or 0,
                         "sections": dict(sorted(secs.items(), key=lambda kv: -(kv[1] or 0)))}
        return raw
    cps = ctx.get("top_counterparties") or []
    sec = pd.Series([okved_section(c.get("mainokved_code")) if c.get("mainokved_code") else None for c in cps], dtype=object)
    for side, key in (("buyers", "incoming_amount"), ("suppliers", "outgoing_amount")):
        amt = pd.Series([_num(c.get(key)) or 0.0 for c in cps], dtype=float)
        raw[side] = _side(amt[amt > 0], sec[amt > 0])
    return raw


# ── контекст компании: признаки + источники + таблица для показа ───────────
def raw(uid: str) -> dict:
    return store.company_raw(uid) or raw_from_csv(uid)


def context_version(uid: str) -> str | None:
    """Версия контекста Account-Service + номер последней правки пользователя: карточка на другой версии устарела."""
    base = raw(uid).get("_context_version")
    ov = store.override_history(uid)
    return f"{base}|u{ov[-1]['version']}" if ov else base


def context(uid: str) -> tuple[dict, dict[str, Sentence], list[FeatureValue]]:
    """Признаки компании для правил, предложения-источники для цитирования и таблица признаков для пользователя."""
    r = raw(uid)
    return features.compute(r, uid, store.overrides(uid))


def demo_companies(n: int = 5) -> list[str]:
    """Действующие клиенты крупного бизнеса, по одной на раздел ОКВЭД — чтобы демо было разнообразным."""
    if config.DEMO_COMPANIES:
        return config.DEMO_COMPANIES
    d = companies()
    big = d[(d.GROUP_REVENUE > 15e9) & (d.CL_TYPE == "CLIENT") & d.REVENUE_COMPANY.notna()]
    big = big.sort_values("REVENUE_COMPANY", ascending=False)
    picked, seen = [], set()
    for uid, r in big.iterrows():
        key = (r.OKVED_SECTION, r.CL_PRODUCT_LOA_MARK == 1, r.FTS_FLAG == 1)
        if key not in seen:
            seen.add(key)
            picked.append(uid)
        if len(picked) == n:
            break
    return picked
