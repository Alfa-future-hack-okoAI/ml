"""Контракты данных ML-сервиса: всё, что входит, выходит и передаётся между шагами.

Порядок по конвейеру: NewsCollected → ProcessedArticle → Match → Card → ProfileView.
Любое утверждение карточки — Claim с source_ids; source_id ссылается на Sentence
в хранилище источников (новость, аналитика банка, поле компании, правило шаблона, профиль).
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, Field

SCHEMA_VERSION = "0.1"

ImpactStatus = Literal["high_risk", "opportunity", "unaccounted"]  # как в front-api.md
ClaimKind = Literal["fact", "bank", "ai", "hypothesis"]  # вебинар, вопрос 44
SourceKind = Literal["news", "alfa", "company", "user", "template", "profile", "calc"]


# ── вход: событие News-Collector-Service (README ветки dev) ──────────────────
class CollectedNews(BaseModel):
    id: str
    source: str
    external_id: str
    title: str
    content: str | None = None
    url: str | None = None
    published_at: datetime | None = None
    rss_description: str | None = None
    content_status: str | None = None
    content_error: str | None = None
    collected_at: datetime | None = None


class NewsCollected(BaseModel):
    event_id: str
    event_type: str = "news.collected"
    version: int = 1
    occurred_at: datetime | None = None
    news: CollectedNews


# ── хранилище источников: всё, на что можно сослаться ────────────────────────
class Sentence(BaseModel):
    """Минимальная единица цитирования.

    id: news:<news_id>:s<N> | alfa:<doc>:p<page>:s<N> | company:<uid>:<feature> | user:<uid>:<feature> |
        template:<id>@v<ver>:rule:<N> | profile:<id>@v<ver>:<field> | calc:<name>
    """
    id: str
    kind: SourceKind
    doc: str                      # заголовок новости / имя отчёта / таблица
    text: str
    page: int | None = None
    line_start: int | None = None  # строки печатной страницы (аналитика банка)
    line_end: int | None = None
    char_start: int | None = None  # позиция в тексте документа
    char_end: int | None = None
    url: str | None = None
    published_at: datetime | None = None


# ── обработанная новость ─────────────────────────────────────────────────────
class TableValue(BaseModel):
    name: str
    value: str | float | int | bool | None
    source_ids: list[str] = []
    quote: str | None = None


class TemplateHit(BaseModel):
    template_id: str
    template_version: int
    confidence: float = Field(ge=0, le=1)
    table: list[TableValue] = []


class ProcessedArticle(BaseModel):
    schema_version: str = SCHEMA_VERSION
    news_id: str
    event_id: str                  # MVP: одно событие = одна новость; склейка дублей позже
    title: str
    url: str | None
    published_at: datetime | None
    source: str
    summary: str
    importance: int = Field(ge=1, le=5)          # значимость для бизнеса вообще
    okved_sections: list[str] = []               # разделы ОКВЭД A–U, которых касается
    regions: list[str] = []
    entities: list[str] = []
    countries: list[str] = []
    templates: list[TemplateHit] = []
    sentences: list[Sentence] = []
    # что это за сообщение: решение, данные, план, прогноз, слух — reliability.yaml задаёт, как это меняет уровень
    modality: Literal["decision", "data", "plan", "forecast", "rumor", "unknown"] = "unknown"
    parsed_by: Literal["llm", "rules"] = "llm"   # rules — модель была недоступна; такую новость переразбирают позже
    parse_note: str | None = None                # почему без модели — показывается пользователю


# ── сопоставление с компанией ────────────────────────────────────────────────
class Factor(BaseModel):
    name: str                      # что повлияло: "has_credit", "okved_section=G"
    weight: float
    source_ids: list[str] = []
    why: str


class Match(BaseModel):
    event_id: str
    company_id: str
    score: float
    factors: list[Factor]


# ── карточка: событие × компания ─────────────────────────────────────────────
class ChainLink(BaseModel):
    """Звено цепочки косвенного последствия: «рубль слабеет» → «импортное сырьё дорожает» → «у компании импорт из Китая»."""
    text: str
    source_ids: list[str] = []


class Claim(BaseModel):
    text: str
    kind: ClaimKind
    source_ids: list[str]
    quote: str | None = None       # дословная цитата для fact/bank
    verified: bool | None = None   # цитата найдена кодом в источниках
    grounded: bool | None = None   # LLM-проверка: цитата подтверждает утверждение
    # косвенное последствие: звенья от события к компании, у каждого свой источник; последнее — признак компании
    chain: list[ChainLink] = []


class Channel(BaseModel):
    template_id: str
    channel: str
    status: ImpactStatus
    level: Literal["low", "medium", "high"]
    because: str
    source_ids: list[str] = []
    when: str = ""                 # условие правила шаблона, как написано в YAML
    inputs: dict[str, Any] = {}    # значения, на которых условие сработало: {"c.has_credit": true, "t.direction": "hold"}


class FeatureValue(BaseModel):
    """Строка «таблицы метрик» компании: что за признак, какое значение, откуда и по какой формуле."""
    name: str
    title: str
    value: Any
    origin: Literal["data", "account", "user"]   # CSV организаторов / Account-Service / правка пользователя
    source_id: str
    formula: str = ""
    from_fields: list[str] = []
    note: str | None = None
    author: str = "team"          # кто добавил признак в реестр: команда или user:<профиль>


class EventValue(BaseModel):
    """Значение таблицы шаблона, извлечённое из новости, — с цитатой."""
    template_id: str
    name: str
    value: Any
    quote: str | None = None
    source_ids: list[str] = []


class TraceStep(BaseModel):
    step: str
    status: Literal["ok", "revised", "skipped", "error"] = "ok"
    summary: str = ""
    detail: dict = {}
    duration_ms: int = 0


class Card(BaseModel):
    schema_version: str = SCHEMA_VERSION
    card_id: str
    version: int = 1               # перестройка по просьбе пользователя — новая версия, старые в истории
    event_id: str
    company_id: str
    context_version: str | None = None   # версия бизнес-контекста компании, на котором построена карточка
    instruction: str | None = None       # уточнение пользователя, если карточка перестроена из чата
    status: ImpactStatus
    level: Literal["low", "medium", "high"]
    score: float
    what_happened: list[Claim]
    why_important: list[Claim]
    consequences: list[Claim]
    actions: list[Claim]
    bank_view: list[Claim]          # пусто = позиции банка по теме нет, так и пишем
    hypotheses: list[Claim] = []
    channels: list[Channel]
    factors: list[Factor]
    sources: dict[str, Sentence]    # всё, на что ссылаются claims
    company_features: list[FeatureValue] = []   # все данные компании, которые видела модель и правила
    event_table: list[EventValue] = []          # все значения, извлечённые из новости
    disclaimer: str
    trace: list[TraceStep]
    created_at: datetime
    generated_by: Literal["llm", "rules"] = "llm"   # rules — модель была недоступна, карточка собрана правилами шаблонов


# ── профиль пользователя: редактируемый шаблон подачи ────────────────────────
class Profile(BaseModel):
    profile_id: str
    version: int = 1
    role: str
    title: str
    aliases: list[str] = []                  # как роль называют другие сервисы: «финансовый директор»
    channel_weights: dict[str, float] = {}   # template_id → множитель
    feedback_weights: dict[str, float] = {}  # template_id → множитель по оценкам пользователя (service.apply_feedback)
    focus_topics: list[str] = []
    muted_topics: list[str] = []             # слова: новости, где они есть, не показываются (тема без своего шаблона)
    muted_templates: list[str] = []
    pinned_events: list[str] = []
    hidden_events: list[str] = []
    block_order: list[str] = ["what_happened", "why_important", "consequences", "actions", "bank_view"]
    min_level: Literal["low", "medium", "high"] = "low"


class ProfileView(BaseModel):
    """То, что видит конкретный пользователь: карточка, отфильтрованная и переупорядоченная профилем."""
    profile_id: str
    profile_version: int
    rank: float
    card: Card
    blocks: list[str]


# ── запрос карточек по компании: событие Account-Service ────────────────────
class Selection(BaseModel):
    lookback_hours: int = 168
    max_news: int = 5
    scheduled_for: AwareDatetime | None = None
    refresh_only: bool = Field(default=False, exclude_if=lambda value: not value)


class AiPreparationRequested(BaseModel):
    event_id: str
    event_type: str = "company.ai-preparation.requested"
    version: int = 1
    occurred_at: datetime | None = None
    request_id: str
    company_id: str
    requested_by: str
    role: str
    context_version: str | None = None
    selection: Selection = Selection()
    context: dict                            # company / payments / top_counterparties — как присылает Account-Service
