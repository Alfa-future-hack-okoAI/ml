"""Карточка глазами роли: «что это значит для вас» и действия, которые выполняет именно эта роль.

Карточка строится одна на пару событие × компания: факты, позиция банка и выводы проверены (pipeline.build_card).
Пересобирать её под каждую из шести ролей — в шесть раз дороже, и проверки пришлось бы повторять. Поэтому для
роли пишется короткая надстройка: 1–2 утверждения и 1–2 действия, только из утверждений и источников этой
карточки. Код отбрасывает утверждение со ссылкой на чужой источник или с числом, которого в карточке нет.
Результат хранится по (card_id, версия карточки, роль): новая версия карточки — новая надстройка.
"""
import logging
import re
import threading
import time
from datetime import datetime, timezone

from alfa_ml import config, llm, store
from alfa_ml import pipeline as pl
from alfa_ml.contracts import Card, Claim, Profile

log = logging.getLogger("alfa_ml")
BLOCKS = ("what_happened", "why_important", "consequences", "actions", "bank_view", "hypotheses")
_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_busy: set[tuple] = set()
_busy_lock = threading.Lock()
BRIEF_VERSION = 2
BRIEF_RETRY_SECONDS = 300


def _numbers(text: str) -> set[str]:
    return {n.replace(",", ".") for n in _NUM.findall(text)}


def _allowed_numbers(card: Card) -> set[str]:
    text = " ".join(x.text for b in BLOCKS for x in getattr(card, b)) + " " + " ".join(s.text for s in card.sources.values())
    return _numbers(text)


def _hypothesis_only_sources(card: Card) -> set[str]:
    """Источники, на которые в карточке опираются только гипотезы: вывод из них — тоже гипотеза."""
    hyp = {i for b in BLOCKS for x in getattr(card, b) if x.kind == "hypothesis" for i in x.source_ids}
    other = {i for b in BLOCKS for x in getattr(card, b) if x.kind != "hypothesis" for i in x.source_ids}
    return hyp - other


HYPOTHESIS_MARK = "Гипотеза: "
HEDGE = re.compile(r"\b(может|могут|возможно|если|вероятно|не исключено|предполож\w*|гипотез\w*)\b", re.I)


def _clean(items: list, card: Card, allowed: set[str]) -> list[Claim]:
    """Утверждения роли: свои источники, без выдуманных чисел. Гипотеза остаётся гипотезой — по слову модели или
    потому, что опирается только на гипотезы карточки. Карточка на фронте показывает значок по kind, а дайджест —
    только текст: если в тексте нет слов допущения («может», «если»…), спереди ставится «Гипотеза:»."""
    out = []
    hyp_only = _hypothesis_only_sources(card)
    for it in items or []:
        try:
            ids = [i for i in it.get("source_ids", []) if i in card.sources]
            hyp = it.get("kind") == "hypothesis" or bool(ids and set(ids) <= hyp_only)
            text = str(it["text"]).strip()
            if hyp and not HEDGE.search(text):
                text = HYPOTHESIS_MARK + text[:1].lower() + text[1:]
            c = Claim(text=text, kind="hypothesis" if hyp else "ai", source_ids=ids)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        # число, которого нет ни в карточке, ни в её источниках, — выдумано: такое утверждение не показываем
        if c.text and c.source_ids and _numbers(c.text) <= allowed:
            out.append(c)
    return out[:2]


def build(card: Card, p: Profile) -> dict | None:
    """Вызов модели: надстройка роли над карточкой. None — модель недоступна или ничего не прошло проверку."""
    claims = [(b, x) for b in BLOCKS for x in getattr(card, b)]
    try:
        today = _today()
        out, meta = pl.ask("role_view", today=today, role=p.title, focus=", ".join(p.focus_topics) or "—", claims=claims,
                           sources=list(card.sources.values()))
    except llm.LLMError as e:
        log.info("надстройка роли %s для %s не построена: %s", p.role, card.card_id, str(e)[:120])
        return None
    allowed = _allowed_numbers(card)
    view = {"role": p.role, "title": p.title, "forYou": [c.model_dump() for c in _clean(out.get("for_you"), card, allowed)],
            "actions": [c.model_dump() for c in _clean(out.get("actions"), card, allowed)], "model": meta.get("model")}
    if not view["forYou"]:
        return None
    return add_brief(card, p, view)


def _today() -> str:
    return (datetime.fromisoformat(config.AS_OF) if config.AS_OF else datetime.now(timezone.utc)).strftime("%d.%m.%Y")


def add_brief(card: Card, p: Profile, view: dict) -> dict:
    """Досчитать плашку, сохранив прежний текст при отказе модели.

    Срок следующей попытки хранится вместе с надстройкой, чтобы перезапуск
    процесса или повторная загрузка сводки не обходили паузу между попытками.
    """
    updated = brief(card, view, _allowed_numbers(card), _today())
    view = dict(view)
    if updated is None:
        view.setdefault("brief", None)
        view["brief_retry_after"] = time.time() + BRIEF_RETRY_SECONDS
    else:
        view["brief"] = {**(view.get("brief") or {}), **updated}
        # A valid answer may omit insight or lose it during number validation.
        # Remember that this schema was attempted instead of retrying every GET.
        view["brief_version"] = BRIEF_VERSION
        view.pop("brief_retry_after", None)
    store.save_role_view(card.card_id, card.version, p.role, view)
    return view


def brief(card: Card, view: dict, allowed: set, today: str) -> dict | None:
    """Плашка для беглого чтения: что случилось, что сделать, суть — всего две строки. Отдельный вызов сильной модели.
    Поле с числом, которого нет в карточке и источниках, выбрасывается. None — модель не ответила."""
    claims = [(b, x) for b in BLOCKS for x in getattr(card, b)]
    try:
        out, _ = pl.ask("card_brief", today=today, role=view["title"], claims=claims, for_you=view["forYou"],
                        actions=view["actions"])
    except llm.LLMError as e:
        log.info("плашка %s не построена: %s", card.card_id, str(e)[:120])
        return None
    res = {k: str(out.get(k) or "").strip() for k in ("insight", "whatHappened", "action", "summary")}
    res = {k: v for k, v in res.items() if v and _numbers(v) <= allowed}
    return res or None


def get(card: Card, p: Profile) -> dict | None:
    return store.role_view(card.card_id, card.version, p.role)


def _needs_brief(view: dict | None) -> bool:
    if view is None:
        return True
    if retry_after := view.get("brief_retry_after"):
        return time.time() >= retry_after
    if view.get("brief_version") == BRIEF_VERSION:
        return False
    return "brief" not in view or bool(view["brief"] and "insight" not in view["brief"])


def prepare_async(cards: list[Card], p: Profile):
    """Построить недостающие надстройки в фоне: GET-сводка не ждёт модель, следующая загрузка их покажет."""
    if config.LLM_MODE == "replay":
        return
    with _busy_lock:
        todo = [c for c in cards if (c.card_id, c.version, p.role) not in _busy and _needs_brief(get(c, p))]
        if not todo:
            return
        _busy.update((c.card_id, c.version, p.role) for c in todo)

    def run():
        for c in todo:
            try:
                view = get(c, p)
                if view is None:
                    build(c, p)
                elif _needs_brief(view):
                    add_brief(c, p, view)
            finally:
                with _busy_lock:
                    _busy.discard((c.card_id, c.version, p.role))
    threading.Thread(target=run, daemon=True).start()
