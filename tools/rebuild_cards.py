"""Пересобрать карточки, которые опирались на признак, изменившийся в реестре (прежняя версия уходит в историю карточки).

Запуск: uv run python -X utf8 tools/rebuild_cards.py --contains "одного покупател" --contains "одного поставщик" [--max-rub 20]
        uv run python -X utf8 tools/rebuild_cards.py --top 20 [--max-rub 60]   # лучшие 20 карточек каждой компании
Берёт карточки демо-компаний, в факторах, каналах или выводах которых встречается одна из подстрок (или --top N
лучших по баллу связи), и пересобирает их на текущих признаках, шаблонах и промптах. Параллельно в 3 потока,
с потолком расходов. Модель не ответила — карточка остаётся прежней (build_card с prev).
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

os.environ.setdefault("RABBITMQ_ENABLED", "0")
os.environ.setdefault("ACCOUNT_RABBITMQ_ENABLED", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alfa_ml import data, llm, store  # noqa: E402
from alfa_ml import pipeline as pl  # noqa: E402


def text_of(c) -> str:
    return " ".join([f.name for f in c.factors] + [ch.channel for ch in c.channels] +
                    [x.text for b in ("why_important", "consequences", "actions") for x in getattr(c, b)]).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contains", action="append", default=[])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--top", type=int, default=0, help="лучшие N карточек каждой компании по баллу связи")
    ap.add_argument("--max-rub", type=float, default=20)
    ap.add_argument("--company", action="append", help="только эти компании (по умолчанию — все демо)")
    ap.add_argument("--older-than", help="ISO-время: карточки, построенные позже, не трогать (продолжение прерванного прогона)")
    args = ap.parse_args()
    demo = set(args.company or data.demo_companies())
    since = datetime.fromisoformat(args.older_than) if args.older_than else None
    cards = [c for c in store.all_cards() if c.company_id in demo and store.article(c.event_id)]
    if args.top:
        by = {}
        for c in sorted(cards, key=lambda c: -c.score):
            by.setdefault(c.company_id, []).append(c)
        cards = [c for v in by.values() for c in v[:args.top]]
    else:
        cards = [c for c in cards if any(s.lower() in text_of(c) for s in args.contains)]
    todo = [c for c in cards if not (since and c.created_at >= since)]
    start = llm.spent_today()
    print("к пересборке:", len(todo))

    def one(old):
        if llm.spent_today() - start >= args.max_rub:
            return "потолок"
        a = store.article(old.event_id)
        try:
            new = pl.build_card(a, old.company_id, instruction=old.instruction, prev=old)
        except llm.LLMError as e:
            return f"ошибка {e}"
        store.save_card(new, a.published_at)
        print(f"{new.generated_by} v{new.version} {old.card_id[-30:]}", flush=True)
        return "ok" if new.version != old.version else "прежняя (модель не ответила)"

    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(one, todo))
    print({r: res.count(r) for r in set(res)}, "потрачено", round(llm.spent_today() - start, 2), "₽")


if __name__ == "__main__":
    main()
