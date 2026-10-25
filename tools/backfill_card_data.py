"""Дозаполнить данные вывода у карточек, построенных до того, как карточка начала их хранить. Без LLM.

Запуск: uv run python -X utf8 tools/backfill_card_data.py
- event_table — из разбора новости (он не менялся);
- условия и входы правил (channels[].when, inputs) — пересчётом тех же правил, только если набор сработавших
  каналов совпал с сохранённым;
- company_features — по ТЕКУЩЕМУ контексту компании: на момент построения он мог отличаться, поэтому в трассу
  карточки пишется шаг backfill_data с датой и этой оговоркой. Текст карточки не меняется;
- даты отчётов банка в источниках — по исправленному sources._doc_date (у «Бонд Бриф» стояло 17.09.2031).
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RABBITMQ_ENABLED", "0")
os.environ.setdefault("ACCOUNT_RABBITMQ_ENABLED", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alfa_ml import data, sources, store  # noqa: E402
from alfa_ml import pipeline as pl  # noqa: E402
from alfa_ml.contracts import EventValue  # noqa: E402

DATES = {s.doc: s.published_at for s in sources.alfa_sentences()}
done = skipped_channels = dates_fixed = 0
for c in store.all_cards():
    upd = {}
    fixed = {i: s.model_copy(update={"published_at": DATES[s.doc]}) for i, s in c.sources.items()
             if s.kind == "alfa" and s.doc in DATES and s.published_at != DATES[s.doc]}
    if fixed:
        upd["sources"] = {**c.sources, **fixed}
        dates_fixed += 1
    a = store.article(c.event_id)
    if c.company_features and c.event_table or not a:
        if fixed:
            with store._lock:
                store._db.execute("update cards set json=? where card_id=?", (c.model_copy(update=upd).model_dump_json(), c.card_id))
                store._db.commit()
        continue
    company, _, rows = data.context(c.company_id)
    if not c.event_table:
        upd["event_table"] = [EventValue(template_id=h.template_id, name=v.name, value=v.value, quote=v.quote,
                                         source_ids=v.source_ids) for h in a.templates for v in h.table]
    if not c.company_features:
        upd["company_features"] = rows
    fresh = pl.channels(a, c.company_id, company)
    if [(x.template_id, x.channel) for x in fresh] == [(x.template_id, x.channel) for x in c.channels]:
        upd["channels"] = [old.model_copy(update={"when": new.when, "inputs": new.inputs}) if not old.when else old
                           for old, new in zip(c.channels, fresh)]
    else:
        skipped_channels += 1
    tr = pl.Trace()
    tr.steps = list(c.trace)
    tr.add("backfill_data", time.time(), "данные вывода дозаполнены 24.10.2026 без LLM; признаки компании — по текущему "
           "контексту, на момент построения карточки он мог отличаться", fields=sorted(upd))
    upd["trace"] = tr.steps
    with store._lock:                                   # та же версия карточки: в историю не уходит, текст не меняется
        store._db.execute("update cards set json=? where card_id=?", (c.model_copy(update=upd).model_dump_json(), c.card_id))
        store._db.commit()
    done += 1
print("дозаполнено карточек:", done, "| каналы не совпали (условия не восстановлены):", skipped_channels,
      "| исправлены даты отчётов:", dates_fixed)
