"""Офлайн-проверки ядра (без LLM и RabbitMQ): uv run --with pytest pytest -q tests"""
import pytest

from alfa_ml import pipeline, sources
from alfa_ml import templates as tpl
from alfa_ml.contracts import Profile, ProcessedArticle, Sentence, TableValue, TemplateHit


def test_quote_check_survives_ocr_hyphens_and_dashes():
    s = Sentence(id="alfa:x:p1:s1", kind="alfa", doc="x", text="ускорение роста цен в устойчивых компонентах до 5–6%: Сам факт, что в начале пресс-\nрелиза")
    store = {s.id: s}
    assert sources.quote_found("компонентах до 5-6%", [s.id], store)
    assert sources.quote_found("в начале пресс-релиза", [s.id], store)
    assert not sources.quote_found("компонентах до 7%", [s.id], store)      # выдуманная цифра
    assert not sources.quote_found("компонентах до 5-6%", ["alfa:x:p1:s9"], store)   # чужой источник


def test_all_templates_valid():
    for path in sorted(tpl.config.TEMPLATES_DIR.glob("*.yaml")):
        tpl.validate(path.read_text(encoding="utf-8"))


def test_bad_template_rejected():
    with pytest.raises(Exception):
        tpl.validate("id: bad\ntitle: x\ndescription: x\nrules:\n  - {when: 'c.has_credit and', status: high_risk, level: low, channel: x, because: x}\n")


COMPANY = {"company_id": "U_1", "okved_code": "46.71", "okved_name": "Торговля оптовая топливом", "okved_section": "G",
           "region": "Москва", "has_credit": True, "has_leasing": False, "has_deposit": False, "has_foreign_trade": True,
           "fts_countries": ["КИТАЙ"], "is_large": True, "buyers": {"sections": {"F": 0.5}}, "suppliers": {"sections": {}},
           "buyer_concentration": True, "supplier_concentration": False, "has_payroll": False}


def _article(table: list[TableValue], tid="key_rate", **kw):
    return ProcessedArticle(news_id="n1", event_id="n1", title="t", url=None, published_at=None, source="test",
                            summary="s", importance=4, templates=[TemplateHit(template_id=tid, template_version=1,
                                                                               confidence=1.0, table=table)], **kw)


def test_rate_hold_fires_credit_risk_with_sources():
    a = _article([TableValue(name="direction", value="hold", source_ids=["news:n1:s2"])])
    chans = pipeline.channels(a, "U_1", COMPANY)
    credit = [c for c in chans if c.channel == "Стоимость заёмных средств"]
    assert credit and credit[0].status == "high_risk"
    assert "company:U_1:has_credit" in credit[0].source_ids and "news:n1:s2" in credit[0].source_ids
    assert credit[0].inputs["c.has_credit"] is True and credit[0].level == "low"   # пауза — риск низкого уровня (key_rate v2)


def test_match_explains_factors():
    a = _article([TableValue(name="direction", value="hold")])
    m = pipeline.match(a, "U_1", COMPANY)
    assert m.score > 0 and any("кредит" in f.why.lower() for f in m.factors)


def test_country_overlap_rule():
    a = _article([TableValue(name="trade_barrier", value=True)], tid="fx_trade", countries=["КИТАЙ"])
    chans = pipeline.channels(a, "U_1", COMPANY)
    assert any(c.channel == "Торговля со страной-партнёром" and c.level == "high" for c in chans)


def test_aliases_roundtrip():
    al = pipeline.Aliases()
    s = Sentence(id="news:591e6068-42ea-4049-98a8-36fd601b8607:s4", kind="news", doc="d", text="t")
    short = al.wrap([s])[0].id
    assert short == "N1" and al.full(["N1", "[N1]"]) == [s.id, s.id]


def test_profile_ops_closed_list(monkeypatch):
    from alfa_ml import service
    monkeypatch.setattr(service.store, "save_profile", lambda p: p)
    p = Profile(profile_id="p", role="CFO", title="x")
    q, done = service.apply_ops(p, [{"op": "weight", "template": "key_rate", "value": 2},
                                    {"op": "rm -rf", "template": "x"}, {"op": "mute", "template": "nope"}])
    assert q.channel_weights == {"key_rate": 2.0} and q.version == 2 and len(done) == 1


def test_rate_question_finds_latest_bank_view():
    """Регрессия: без стемминга и учёта свежести находился июльский прогноз 13,5% вместо сентябрьского 14%."""
    from datetime import datetime
    hits = sources.search_alfa("Что Альфа-Банк ждёт по ключевой ставке до конца года", k=5, now=datetime(2026, 10, 21))
    assert any(h.doc == "ALFA-Macro_Insights-Policy_Rate_11Sep" for h in hits[:3]), [h.id for h in hits]


def test_terms_thread_safe():
    """Стеммер snowball не потокобезопасен: API и пересборка карточек зовут поиск из нескольких потоков."""
    from concurrent.futures import ThreadPoolExecutor
    text = "Банк России сохранил ключевую ставку, снижение ставок по кредитам откладывается " * 20
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda _: sources.terms(text), range(200)))
    assert all(r == res[0] for r in res)


def test_bank_report_dates():
    """Регрессия: «Бонд Бриф» от 14.09.2026 получал 17.09.2031 (срок погашения ОФЗ на первой странице)."""
    d = {s.doc: s.published_at for s in sources.alfa_sentences()}
    assert d["Бонд_Бриф_14092026"].date().isoformat() == "2026-09-14"
    assert d["Gold_digest_August26"].strftime("%Y-%m") == "2026-08"
    assert d["ALFA_Russian_Steels_1К21PreviewUpdate_15Apr2021"].date().isoformat() == "2021-04-15"
    from datetime import datetime
    assert all(v is None or v <= datetime.now() for v in d.values())


def test_bank_freshness_and_next_sentence():
    """Июльский прогноз ставки 13,5% вытесняется сентябрьским 14%; к цитате добавляется следующее предложение,
    иначе обрезается «…теперь мы ожидаем её сохранения на 14,0%»."""
    found = sources.with_next(sources.search_alfa("ключевая ставка прогноз ЦБ РФ на конец года пауза снижение", k=6))
    kept, why = sources.drop_superseded(found)
    assert any("ALFA-macro_stat1H26" in w for w in why) and not any(s.doc == "ALFA-macro_stat1H26" for s in kept)
    assert any("14,0%" in s.text for s in kept)


def test_malformed_model_output_falls_back_and_enum_is_checked(monkeypatch):
    """Ответ модели не той формы не теряет новость (разбор правилами), значение вне enum шаблона обнуляется."""
    from datetime import datetime, timezone
    from alfa_ml import pipeline
    from alfa_ml.contracts import CollectedNews
    news = CollectedNews(id="n-bad", source="t", external_id="n-bad", title="ЦБ сохранил ключевую ставку 14%",
                         content="Банк России сохранил ключевую ставку на уровне 14%.", published_at=datetime.now(timezone.utc))
    monkeypatch.setattr(pipeline, "ask", lambda name, **k: ({"importance": "высокая"}, {}))
    assert pipeline.process_article(news).importance == 3        # rules_article, а не исключение
    sid = "news:n-bad:s2"
    def ask(name, **k):
        if name == "triage":
            return {"importance": 5}, {}
        return {"summary": "x", "importance": 5, "templates": [{"id": "key_rate", "confidence": 0.9, "table": [
            {"name": "direction", "value": "neutral", "source_ids": [sid], "quote": "сохранил ключевую ставку"},
            {"name": "rate_new", "value": 14, "source_ids": [sid], "quote": "на уровне 14%"}]}]}, {}
    monkeypatch.setattr(pipeline, "ask", ask)
    t = {v.name: v.value for v in pipeline.process_article(news).templates[0].table}
    assert t == {"direction": None, "rate_new": 14}
