"""Минимальные синтетические CSV для существующих офлайн-тестов ML.

Реальные CSV организаторов и секреты не нужны runner. Production использует
исходные серверные файлы, а не этот набор.
"""
import csv
from pathlib import Path
import sys


def prepare(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    fields = ("SYNTHETIC_U ORG_TYPE OKFS_NAME COMPANY_AGE_YEARS_GRADATION ECO_MARK_LABEL "
              "MAINOKVED_CODE MAINOKVED_NAME NEGATIVEMARK AMOUNT_WORKERS_FNS_GRADATION "
              "AMOUNT_WORKERS_SPARK_GRADATION CL_TYPE CL_PRODUCT_RKO_MARK CL_PRODUCT_GAR_MARK "
              "CL_PRODUCT_LOA_MARK CL_PRODUCT_LEA_MARK CL_PRODUCT_DEP_MARK CL_PRODUCT_ZPP_MARK "
              "FTS_FLAG FTS_COUNTRY_NAME FACTORING_MARK REVENUE_COMPANY GROUP_ID CITY REGION").split()
    rows = []
    for uid, okved, revenue in (("CI_WHOLESALE", "46.90.1", 30_000_000_000),
                                ("CI_CONSTRUCTION", "41.20", 20_000_000_000)):
        row = dict.fromkeys(fields, "")
        row.update(SYNTHETIC_U=uid, MAINOKVED_CODE=okved, MAINOKVED_NAME="Тестовая отрасль",
                   CL_TYPE="CLIENT", REVENUE_COMPANY=revenue, GROUP_ID="group_" + uid,
                   REGION="Москва", CITY="Москва", FTS_COUNTRY_NAME="КИТАЙ")
        for key in fields:
            if key.endswith("_MARK") or key in ("NEGATIVEMARK", "FTS_FLAG"):
                row[key] = 1
        rows.append(row)
    with (root / "df_Uid_data_hack.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    with (root / "df_Uid_payment_hack.csv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["PAYER", "BENEFICIARY", "PAY_AMT", "PAY_CNT"])
        writer.writerow(["CI_WHOLESALE", "CI_CONSTRUCTION", 1_000_000, 2])
        writer.writerow(["CI_CONSTRUCTION", "CI_WHOLESALE", 2_000_000, 3])
    with (root / "companies_names.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["external_id", "name"])
        writer.writerows((r["SYNTHETIC_U"], "Тестовая компания " + r["SYNTHETIC_U"]) for r in rows)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
