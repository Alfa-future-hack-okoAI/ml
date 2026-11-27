"""Repair unsupported claims in existing ML and BI payloads during maintenance."""

import argparse
import asyncio
import json
import os
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3

CLAIM_BLOCKS = ("what_happened", "why_important", "consequences", "actions", "bank_view", "hypotheses")
SQLITE_TABLES = {
    "cards": ("card_id",),
    "card_history": ("card_id", "version"),
    "summaries": ("summary_id",),
}
BI_TABLES = {
    "analysis_feed_items": ("request_id", "news_id"),
    "analysis_results": ("request_id",),
    "card_revisions": ("card_id", "revision"),
    "company_presentations": ("request_id",),
}
BAD_CLAIM_PATH = '$.** ? (@.grounded == false && (@.kind == "fact" || @.kind == "bank"))'
NO_BANK_OPINION = "Позиции Альфа-Банка по этой теме в предоставленных материалах нет."


def repair_claim_blocks(blocks, counts):
    changed = False
    for block in CLAIM_BLOCKS:
        claims = blocks.get(block)
        if not isinstance(claims, list):
            continue
        for claim in claims[:]:
            if not isinstance(claim, dict) or claim.get("grounded") is not False:
                continue
            kind = claim.get("kind")
            if kind not in ("fact", "bank"):
                continue
            changed = True
            if kind == "fact" and block == "what_happened":
                if claim.get("verified") is True and claim.get("quote"):
                    claim["text"], claim["grounded"] = claim["quote"], True
                    counts["quoted"] += 1
                else:
                    claims.remove(claim)
                    counts["removed_without_verified_quote"] += 1
            elif block == "actions":
                claim["kind"], claim["quote"] = "ai", None
                counts["relabeled_action"] += 1
            else:
                claim["kind"], claim["quote"] = "hypothesis", None
                if block != "hypotheses":
                    claims.remove(claim)
                    blocks.setdefault("hypotheses", []).append(claim)
                counts["moved_to_hypotheses"] += 1
    return changed


def refresh_highlight(highlight, claims):
    def texts(block):
        return [claim["text"] for claim in claims.get(block, [])]

    details = highlight["details"]
    for field, block in {
        "whatHappenedFull": "what_happened",
        "whyImportant": "why_important",
        "consequences": "consequences",
    }.items():
        if field in details:
            details[field] = " ".join(texts(block))
    for field, block in {"recommendedActions": "actions", "hypotheses": "hypotheses"}.items():
        if field in details:
            details[field] = texts(block)
    basis = details.get("reasoningBasis")
    if isinstance(basis, dict) and "hypotheses" in basis:
        basis["hypotheses"] = texts("hypotheses")
    bank = details.get("bankAssessment")
    if isinstance(bank, dict):
        opinion = " ".join(texts("bank_view"))
        bank["opinion"] = opinion or NO_BANK_OPINION
        if not opinion:
            bank["referenceDocument"] = None
    for field, block in {"whatHappened": "what_happened", "summary": "consequences"}.items():
        if field in highlight:
            highlight[field] = next(iter(texts(block)), "")


def repair_document(document, counts):
    if isinstance(document, list):
        changed = [repair_document(item, counts) for item in document]
        return any(changed)
    if not isinstance(document, dict):
        return False
    changed = {key for key, value in document.items() if repair_document(value, counts)}
    repaired = repair_claim_blocks(document, counts)
    details = document.get("details")
    if isinstance(details, dict) and isinstance(document.get("relatedFeedItemId"), str):
        claims = details.get("claims")
        if "details" in changed and isinstance(claims, dict):
            refresh_highlight(document, claims)
        elif "card" in changed and not isinstance(claims, dict):
            refresh_highlight(document, document["card"])
    return repaired or bool(changed)


def repair_sqlite(database, apply):
    uri = database.resolve().as_uri() + ("?mode=rw" if apply else "?mode=ro")
    counts, rows = Counter(), {}
    with closing(sqlite3.connect(uri, uri=True)) as db, db:
        if apply:
            db.execute("BEGIN IMMEDIATE")
        existing = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table, keys in SQLITE_TABLES.items():
            if table not in existing:
                if table != "summaries":
                    raise ValueError(f"Missing ML table: {table}")
                continue
            rows[table] = 0
            entries = db.execute(f"SELECT {', '.join(keys)}, json FROM {table}").fetchall()
            for *identity, raw in entries:
                payload = json.loads(raw)
                if not repair_document(payload, counts):
                    continue
                rows[table] += 1
                if apply:
                    where = " AND ".join(f"{key}=?" for key in keys)
                    db.execute(f"UPDATE {table} SET json=? WHERE {where}",
                               (json.dumps(payload, ensure_ascii=False), *identity))
    return rows, dict(counts)


async def repair_bi(apply):
    import asyncpg
    from src.modules.impacts.domain.canonical import canonical_hash

    dsn = os.environ["DB_URL"].replace("postgresql+asyncpg:", "postgresql:", 1)
    db = await asyncpg.connect(dsn, timeout=15)
    counts, rows = Counter(), {}
    try:
        async with db.transaction(readonly=not apply):
            if apply:
                await db.execute("SET LOCAL lock_timeout = '8s'")
                tables = ", ".join(f"public.{table}" for table in BI_TABLES)
                await db.execute(f"LOCK TABLE {tables} IN SHARE ROW EXCLUSIVE MODE")
            for table, keys in BI_TABLES.items():
                rows[table] = 0
                entries = await db.fetch(
                    f"SELECT {', '.join(keys)}, payload FROM public.{table} "
                    "WHERE jsonb_path_exists(payload, $1::jsonpath)", BAD_CLAIM_PATH,
                )
                for entry in entries:
                    payload = json.loads(entry["payload"])
                    if not repair_document(payload, counts):
                        continue
                    rows[table] += 1
                    if not apply:
                        continue
                    args = [json.dumps(payload, ensure_ascii=False)]
                    update = "payload=$1::jsonb"
                    if table in ("card_revisions", "analysis_results"):
                        hash_payload = payload if table == "card_revisions" else {
                            key: value for key, value in payload.items() if key not in ("event_id", "occurred_at")
                        }
                        args.append(canonical_hash(hash_payload))
                        update += ", content_hash=$2"
                    where = " AND ".join(f"{key}=${index}" for index, key in enumerate(keys, len(args) + 1))
                    args.extend(entry[key] for key in keys)
                    await db.execute(f"UPDATE public.{table} SET {update} WHERE {where}", *args)
    finally:
        await db.close()
    return rows, dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sqlite", type=Path)
    source.add_argument("--bi", action="store_true", help="Use DB_URL and the deployed BI Python environment")
    parser.add_argument("--apply", action="store_true", help="Write changes after backing up the database")
    args = parser.parse_args()
    if args.bi:
        rows, claims = asyncio.run(repair_bi(args.apply))
    else:
        rows, claims = repair_sqlite(args.sqlite, args.apply)
    print(json.dumps({"mode": "apply" if args.apply else "preview", "rows": rows, "claims": claims}))


if __name__ == "__main__":
    main()
