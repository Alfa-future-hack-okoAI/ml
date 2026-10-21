"""Данные о компаниях: загрузка, чистка ловушек (DATA.md, вебинар) и контекст компании."""
from functools import lru_cache

import pandas as pd

from alfa_ml import config
from alfa_ml.contracts import Sentence

JUNK_ID = "U_428697"          # артефакт обезличивания: 12 разных компаний под одним ID (вебинар, вопрос 17)
REVENUE_STUB = 1000           # заглушка «нет данных» (вебинар, вопрос 15)
LARGE = 15e9                  # крупный бизнес — выручка группы > 15 млрд ₽ (кейс с. 4, вебинар 16)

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

PRODUCTS = {"CL_PRODUCT_RKO_MARK": "has_rko", "CL_PRODUCT_GAR_MARK": "has_guarantee",
            "CL_PRODUCT_LOA_MARK": "has_credit", "CL_PRODUCT_LEA_MARK": "has_leasing",
            "CL_PRODUCT_DEP_MARK": "has_deposit", "CL_PRODUCT_ZPP_MARK": "has_payroll",
            "FACTORING_MARK": "has_factoring", "FTS_FLAG": "has_foreign_trade"}


def okved_section(code) -> str | None:
    try:
        two = int(str(code).split(".")[0][:2])
    except ValueError:
        return None
    return next((s for lo, hi, s in _SECTIONS if lo <= two <= hi), None)


@lru_cache(maxsize=1)
def companies() -> pd.DataFrame:
    d = pd.read_csv(config.DATA_DIR / "df_Uid_data_hack.csv", sep=";")
    d = d[d.SYNTHETIC_U != JUNK_ID].copy()
    d.loc[d.REVENUE_COMPANY <= REVENUE_STUB, "REVENUE_COMPANY"] = pd.NA
    d["OKVED_SECTION"] = d.MAINOKVED_CODE.map(okved_section)
    d["GROUP_REVENUE"] = d.groupby("GROUP_ID").REVENUE_COMPANY.transform("sum")
    d["FTS_COUNTRIES"] = d.FTS_COUNTRY_NAME.fillna("").map(lambda s: [c.strip() for c in s.split(",") if c.strip()])
    return d.set_index("SYNTHETIC_U")


@lru_cache(maxsize=1)
def payments() -> pd.DataFrame:
    p = pd.read_csv(config.DATA_DIR / "df_Uid_payment_hack.csv", sep=";")
    p = p[(p.PAYER != p.BENEFICIARY) & (p.PAYER != JUNK_ID) & (p.BENEFICIARY != JUNK_ID)]   # переводы себе — 82% объёма (вебинар 21)
    return p.groupby(["PAYER", "BENEFICIARY"], as_index=False)[["PAY_AMT", "PAY_CNT"]].sum()


def _counterparties(uid: str) -> dict:
    """Концентрация и отрасли контрагентов. Тип связи из платежа не следует (вебинар 23) — только факт денег."""
    p, d = payments(), companies()
    out = {}
    for side, me, other in (("buyers", "BENEFICIARY", "PAYER"), ("suppliers", "PAYER", "BENEFICIARY")):
        rows = p[p[me] == uid]
        total = rows.PAY_AMT.sum()
        if not total:
            out[side] = {"total_rub": 0, "count": 0, "top1_share": None, "known_share": 0, "sections": {}}
            continue
        known = rows[rows[other].isin(d.index)].copy()
        known["sec"] = known[other].map(d.OKVED_SECTION)
        sec = (known.groupby("sec").PAY_AMT.sum() / total).round(3).sort_values(ascending=False)
        out[side] = {"total_rub": float(total), "count": int(len(rows)),
                     "top1_share": round(float(rows.PAY_AMT.max() / total), 3),
                     "known_share": round(float(known.PAY_AMT.sum() / total), 3),
                     "sections": {k: float(v) for k, v in sec.head(5).items()}}
    return out


def _fmt_rub(x) -> str:
    if x is None or pd.isna(x):
        return "нет данных"
    return f"{x / 1e9:.1f} млрд ₽" if x >= 1e9 else f"{x / 1e6:.0f} млн ₽"


@lru_cache(maxsize=1024)
def context(uid: str) -> tuple[dict, dict[str, Sentence]]:
    """Признаки компании для шаблонов и ранжирования + предложения-источники для цитирования."""
    r = companies().loc[uid]
    cp = _counterparties(uid)
    f = {
        "company_id": uid, "okved_code": str(r.MAINOKVED_CODE), "okved_name": r.MAINOKVED_NAME,
        "okved_section": r.OKVED_SECTION, "region": r.REGION, "city": r.CITY,
        "revenue": None if pd.isna(r.REVENUE_COMPANY) else float(r.REVENUE_COMPANY),
        "group_id": r.GROUP_ID, "group_revenue": float(r.GROUP_REVENUE or 0),
        "group_size": int((companies().GROUP_ID == r.GROUP_ID).sum()),
        "is_large": float(r.GROUP_REVENUE or 0) > LARGE, "client_type": r.CL_TYPE,
        "workers": r.AMOUNT_WORKERS_FNS_GRADATION, "age": r.COMPANY_AGE_YEARS_GRADATION,
        "stage": r.ECO_MARK_LABEL if isinstance(r.ECO_MARK_LABEL, str) else None,
        "ownership": r.OKFS_NAME, "fts_countries": r.FTS_COUNTRIES,
        "buyers": cp["buyers"], "suppliers": cp["suppliers"],
    }
    for col, name in PRODUCTS.items():
        f[name] = bool(r[col] == 1)
    f["buyer_concentration"] = (cp["buyers"]["top1_share"] or 0) >= 0.4
    f["supplier_concentration"] = (cp["suppliers"]["top1_share"] or 0) >= 0.4

    s = lambda field, text: Sentence(id=f"company:{uid}:{field}", kind="company", doc=f"Профиль компании {uid}", text=text)
    src = [
        s("okved", f"Основной ОКВЭД {f['okved_code']} — {f['okved_name']} (раздел {f['okved_section']}: {SECTION_NAMES.get(f['okved_section'], '?')})."),
        s("region", f"Регион регистрации: {f['region']}, {f['city']}."),
        s("revenue", f"Выручка компании за 2025 год: {_fmt_rub(f['revenue'])}; выручка группы {f['group_id']} ({f['group_size']} юрлиц): {_fmt_rub(f['group_revenue'])}."),
        s("products", "Продукты банка: " + (", ".join(k for k in PRODUCTS.values() if f[k]) or "нет") + "."),
        s("fts", f"Внешнеэкономическая деятельность: {', '.join(f['fts_countries']) or 'нет данных ФТС'}."),
        s("buyers", f"Поступления от контрагентов с 1 января: {_fmt_rub(cp['buyers']['total_rub'])} от {cp['buyers']['count']} плательщиков; "
                    f"доля крупнейшего — {cp['buyers']['top1_share']}; отрасль известна для доли {cp['buyers']['known_share']} суммы; "
                    f"разделы ОКВЭД плательщиков: {cp['buyers']['sections']}."),
        s("suppliers", f"Платежи контрагентам с 1 января: {_fmt_rub(cp['suppliers']['total_rub'])} {cp['suppliers']['count']} получателям; "
                       f"доля крупнейшего — {cp['suppliers']['top1_share']}; отрасль известна для доли {cp['suppliers']['known_share']} суммы; "
                       f"разделы ОКВЭД получателей: {cp['suppliers']['sections']}."),
    ]
    return f, {x.id: x for x in src}


def demo_companies(n: int = 5) -> list[str]:
    """Действующие клиенты крупного бизнеса, по одной на раздел ОКВЭД — чтобы демо было разнообразным."""
    if config.DEMO_COMPANIES:
        return config.DEMO_COMPANIES
    d = companies()
    big = d[(d.GROUP_REVENUE > LARGE) & (d.CL_TYPE == "CLIENT") & d.REVENUE_COMPANY.notna()]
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
