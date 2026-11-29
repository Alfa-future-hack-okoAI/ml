"""Показатели качества по уже построенным карточкам — без LLM, из базы (критерий 08: мониторинг).

Что считается и зачем — docs/QUALITY.md. Офлайн-оценка ранжирования на разметке — tools/eval_ranking.py,
её последний результат лежит в docs/quality/ranking_eval.json и отдаётся здесь же.
"""
import json
from collections import Counter

from alfa_ml import config, llm, store
from alfa_ml.contracts import Card

BLOCKS = ("what_happened", "why_important", "consequences", "actions", "bank_view", "hypotheses")
EVAL_FILE = config.ROOT / "docs" / "quality" / "ranking_eval.json"


def _pct(part, whole):
    return round(part / whole, 3) if whole else None


def _quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def health(cards: list[Card]) -> dict:
    claims = [c for card in cards for b in BLOCKS for c in getattr(card, b)]
    sourced = [c for c in claims if c.kind in ("fact", "bank")]
    secs = [sum(t.duration_ms for t in card.trace) / 1000 for card in cards]
    # только вторая попытка черновика: статус revised есть и у bank_freshness (вытеснен отчёт банка) — это не доработка,
    # с ним показатель был 0,90 вместо 0,79
    revised = sum(1 for card in cards if any(t.step == "draft_card" and "попытка 2" in t.summary for t in card.trace))
    return {
        "cards": len(cards),
        "status": dict(Counter(c.status for c in cards)),
        "level": dict(Counter(c.level for c in cards)),
        "claims": len(claims),
        "claims_by_kind": dict(Counter(c.kind for c in claims)),
        # факт и позиция банка обязаны иметь дословную цитату, найденную кодом в источнике
        "fact_bank_quote_found": _pct(sum(1 for c in sourced if c.verified), len(sourced)),
        # вторая модель (не автор) подтвердила, что цитата действительно поддерживает утверждение
        "fact_bank_grounded": _pct(sum(1 for c in sourced if c.grounded), len(sourced)),
        "claims_without_source": sum(1 for c in claims if not c.source_ids and c.kind != "ai"),
        "cards_with_bank_view": _pct(sum(1 for c in cards if c.bank_view), len(cards)),
        "cards_with_actions": _pct(sum(1 for c in cards if c.actions), len(cards)),
        "hypotheses_per_card": round(sum(len(c.hypotheses) for c in cards) / len(cards), 2) if cards else None,
        "sources_per_card": round(sum(len(c.sources) for c in cards) / len(cards), 1) if cards else None,
        "cards_redrafted": _pct(revised, len(cards)),
        "cards_replanned": _pct(sum(1 for c in cards if any(t.step == "replan" and t.status == "revised" for t in c.trace)), len(cards)),
        "cards_by_rules": sum(1 for c in cards if c.generated_by == "rules"),
        "build_seconds_p50": _quantile(secs, 0.5), "build_seconds_p95": _quantile(secs, 0.95),
    }


def report() -> dict:
    cards = store.all_cards()
    out = {"llm_mode": config.LLM_MODE, "llm_spent_rub_24h": round(llm.spent_today(), 2),
           "llm_by_model": llm.spend_by_model(), "pipeline": health(cards), "feedback_30d": store.feedback_stats(),
           # новости, разобранные без модели (провайдер был недоступен) и ждущие переразбора: растёт — модель не отвечает
           "articles_waiting_reparse": len(store.articles_parsed_by_rules()),
           # входящие новости: отклонённые (нет текста, дата из будущего, битое сообщение) и повторы — intake.py
           "intake_7d": store.intake_stats(7)}
    if EVAL_FILE.exists():
        out["ranking_eval"] = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    return out
