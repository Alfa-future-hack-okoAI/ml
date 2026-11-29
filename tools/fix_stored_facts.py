"""Применить pipeline.fix_unconfirmed_facts к сохранённым карточкам state/ml.sqlite без вызовов моделей.

Зачем: до 24.11 факт, пересказ которого вторая модель не подтвердила (grounded = False), оставался в карточке фактом
(«24 ноября ЦБ опубликовал…» при новости от 31.08). Теперь в «Что произошло» вместо пересказа показывается дословная
цитата, факт без цитаты убирается; в остальных блоках такой «факт» — вывод о компании, он уходит в гипотезы.
Изменённая карточка сохраняется новой версией, прежняя остаётся в истории.
Запуск: uv run python -X utf8 tools/fix_stored_facts.py [--dry-run]. Повторный запуск ничего не меняет.
"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("RABBITMQ_ENABLED", "0")
os.environ.setdefault("ACCOUNT_RABBITMQ_ENABLED", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alfa_ml import store  # noqa: E402
from alfa_ml import pipeline as pl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()
total, cards, changed = Counter(), 0, 0
for c in store.all_cards():
    cards += 1
    n = pl.fix_unconfirmed_facts(c)
    total.update(n)
    if any(n.values()):
        changed += 1
        if not args.dry_run:
            a = store.article(c.event_id)
            c.version += 1
            store.save_card(c, a.published_at if a else None)
print(f"карточек {cards}, изменено {changed}: пересказ заменён цитатой {total['quoted']}, "
      f"убрано без цитаты {total['dropped']}, в гипотезы {total['demoted']}, позиций банка в гипотезы {total['bank']}", "(dry-run)" if args.dry_run else "")
