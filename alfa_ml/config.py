"""Настройки из окружения (.env в корне репозитория)."""
import gzip
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://alfahack-gateway26.ru/v1")   # шлюз организаторов финала (адрес от 23.11)

# Модель на роль шага: дешёвая — на разбор, сильная — на карточку, другая семья — на проверку,
# чтобы проверяющий не совпадал с автором.
MODELS = {
    # Gemma на разборе путала направление (налог на сверхприбыль → «нагрузка снижается»), поэтому Qwen.
    "classify": os.environ.get("MODEL_CLASSIFY", "qwen/qwen3.6-35b-a3b"),
    "extract": os.environ.get("MODEL_EXTRACT", "google/gemma-4-26b-a4b-it"),
    "card": os.environ.get("MODEL_CARD", "z-ai/glm-5.3-flash"),
    "check": os.environ.get("MODEL_CHECK", "deepseek/deepseek-v4.1-flash"),
    "chat": os.environ.get("MODEL_CHAT", "qwen/qwen3.6-35b-a3b"),
    # плашка карточки для беглого чтения (фидбек экспертов 29.11): самая сильная модель — меньше выдумок в сжатии
    "brief": os.environ.get("MODEL_BRIEF", "moonshotai/kimi-k2.6"),
}

# Скрытые рассуждения моделей — основная часть цены (Qwen: 699 из 741 выходного токена, ×15 к стоимости).
# По умолчанию выключены; REASONING_CARD=on использует уровень провайдера,
# REASONING_CARD=low задаёт минимальный уровень для модели с обязательными рассуждениями.
# Чат — малый поток, а без рассуждений Qwen путал противоречащие прогнозы банка (13,5% июля vs 14% сентября),
# поэтому для чата рассуждения включены по умолчанию.
REASONING = {role: os.environ.get(f"REASONING_{role.upper()}", "on" if role == "chat" else "off") for role in MODELS}

# Модели только для оценки качества (tools/eval_*.py): в пайплайне не участвуют, поэтому не оценивают свою работу.
# Отдельно от MODELS, чтобы не менять pipeline_version.
EVAL_MODELS = {"judge": os.environ.get("MODEL_JUDGE", "moonshotai/kimi-k2.6")}

DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "От организаторов данные для участников"))
ANALYTICS_DIR = Path(os.environ.get("ANALYTICS_DIR", ROOT / "аналитика_md"))
TEMPLATES_DIR = Path(os.environ.get("TEMPLATES_DIR", ROOT / "templates"))
PROFILES_DIR = Path(os.environ.get("PROFILES_DIR", ROOT / "profiles"))
COMPANY_NAMES_CSV = Path(os.environ.get("COMPANY_NAMES_CSV", ROOT / "от_команды" / "companies_names.csv"))
STATE_DIR = Path(os.environ.get("STATE_DIR", ROOT / "state"))
STATE_DIR.mkdir(parents=True, exist_ok=True)

# Ключ к моделям отключают после дедлайна. Без ключа сервис работает в режиме replay: карточки, разборы новостей
# и ответы моделей, полученные вживую, берутся из снапшота (tools/export_snapshot.py), новых вызовов нет.
SNAPSHOT_DIR = Path(os.environ.get("SNAPSHOT_DIR", ROOT / "snapshot"))
LLM_MODE = "live" if LLM_API_KEY else "replay"
AS_OF = os.environ.get("AS_OF", "")   # ISO-время, от которого считается окно ленты; пусто — сейчас (в replay — снапшот)
# Командные шаблоны через HTTP меняются только с заголовком X-Admin-Token; пусто — нельзя вовсе (только файлами в репозитории)
ADMIN_TOKEN = os.environ.get("ML_ADMIN_TOKEN", "")
# Потолок расходов на модели за 24 ч. Проверяется в llm.ask_json перед каждым живым вызовом — на всех путях
# (разбор новости, карточка, роль, чат), а не только при построении карточек.
BUDGET_RUB = float(os.environ.get("LLM_BUDGET_RUB_PER_DAY", "300"))
# Таймаут одной попытки вызова по роли, с. Карточка и проверка — p95 × 2 по трассам 417 карточек (черновик GLM
# p95 14,9 с, проверка DeepSeek p95 6,4 с); чат замеров нет — с большим запасом.
LLM_TIMEOUTS = {"card": float(os.environ.get("LLM_TIMEOUT_CARD", "30")), "check": float(os.environ.get("LLM_TIMEOUT_CHECK", "15")),
                "chat": float(os.environ.get("LLM_TIMEOUT_CHAT", "120")), "default": float(os.environ.get("LLM_TIMEOUT_DEFAULT", "60"))}
# Срок всей операции, с: карточка — p95 × 1,5 (p95 карточки 40,8 с); ответ чата — с большим запасом.
CARD_DEADLINE_S = float(os.environ.get("CARD_DEADLINE_S", "60"))
CHAT_DEADLINE_S = float(os.environ.get("CHAT_DEADLINE_S", "180"))
# Новости, разобранные без модели, переразбираются фоном раз в REPARSE_EVERY_S, не больше REPARSE_BATCH за раз.
REPARSE_EVERY_S = float(os.environ.get("REPARSE_EVERY_S", "300"))
REPARSE_BATCH = int(os.environ.get("REPARSE_BATCH", "20"))


def write_atomic(path: Path, text: str):
    """Запись через временный файл и replace: падение посреди записи не оставит обрезанный YAML,
    из-за которого load_all() падал бы на каждом запросе."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


for _name in ("ml.sqlite", "llm_cache.sqlite"):
    if not (STATE_DIR / _name).exists() and (SNAPSHOT_DIR / f"{_name}.gz").exists():
        # во временный файл, потом replace: обрыв распаковки не оставит полбазы, которую следующий старт примет за целую
        _tmp = STATE_DIR / f"{_name}.unpack"
        with gzip.open(SNAPSHOT_DIR / f"{_name}.gz") as _src, open(_tmp, "wb") as _dst:
            shutil.copyfileobj(_src, _dst)
        os.replace(_tmp, STATE_DIR / _name)
# Шаблоны и признаки, добавленные пользователями, — отдельно от командных (не в git, у каждого развёртывания свои).
USER_TEMPLATES_DIR = STATE_DIR / "user_templates"
USER_FEATURES_FILE = STATE_DIR / "user_features.yaml"
USER_TEMPLATES_DIR.mkdir(exist_ok=True)

RABBITMQ_URL = os.environ.get("RABBITMQ_URL", "amqp://news:news_local@localhost:25672/news")
RABBITMQ_EXCHANGE = os.environ.get("RABBITMQ_EXCHANGE", "news.events")
RABBITMQ_IN_QUEUE = os.environ.get("RABBITMQ_IN_QUEUE", "news.collected")
RABBITMQ_IN_KEY = os.environ.get("RABBITMQ_IN_KEY", "news.collected.v1")
RABBITMQ_OUT_KEY = os.environ.get("RABBITMQ_OUT_KEY", "news.article.processed.v1")
RABBITMQ_OUT_QUEUE = os.environ.get("RABBITMQ_OUT_QUEUE", "news.article.processed")
RABBITMQ_RETRY_QUEUE = "ml.news.retry"
RABBITMQ_RETRY_KEY = "ml.news.retry.v1"
RABBITMQ_CARD_UPDATE_KEY = "ml.card.updated.v1"
# Подготовка по запросу Account-Service — ОТДЕЛЬНЫЙ брокер (vhost account). Имена и аргументы очередей — контракт
# Account-Service: README_RABBITMQ.md, src/modules/ai_preparations/infrastructure/broker/{names,topology}.py.
ACCOUNT_RABBITMQ_ENABLED = os.environ.get("ACCOUNT_RABBITMQ_ENABLED", "1") == "1"
ACCOUNT_DAILY_CONCURRENCY = int(os.environ.get("AI_DAILY_PREPARATION_CONCURRENCY", "8"))
if not 1 <= ACCOUNT_DAILY_CONCURRENCY <= 16:
    raise ValueError("AI_DAILY_PREPARATION_CONCURRENCY must be between 1 and 16")
ACCOUNT_RABBITMQ_URL = os.environ.get("ACCOUNT_RABBITMQ_URL", "amqp://account:demo-account-rabbit-password@localhost:25674/account")
ACCOUNT_EXCHANGE = "account-service.ai"                    # direct
ACCOUNT_DLX = "account-service.ai.failed"                  # topic, binding #
ACCOUNT_REQUESTS_QUEUE = "ml-service.company-ai-preparations"
ACCOUNT_DAILY_EXCHANGE = "account-service.ai.daily"
ACCOUNT_DAILY_QUEUE = "ml-service.daily-ai-preparations"
ACCOUNT_RESULTS_QUEUE = "account-service.ai-results"
ACCOUNT_KEY_REQUESTED = "company.ai-preparation.requested.v1"
ACCOUNT_KEY_COMPLETED = "company.ai-preparation.completed.v1"
ACCOUNT_KEY_FAILED = "company.ai-preparation.failed.v1"

# Карточки строятся по запросу (событие Account-Service). AUTO_CARDS=1 — ещё и сразу при поступлении новости
# для компаний DEMO_COMPANIES (через запятую; пусто — демо-набор из data.py).
AUTO_CARDS = os.environ.get("AUTO_CARDS", "0") == "1"
DEMO_COMPANIES = [c for c in os.environ.get("DEMO_COMPANIES", "").split(",") if c]
CARDS_PER_EVENT = int(os.environ.get("CARDS_PER_EVENT", "3"))   # бюджет: карточки только для топ-N компаний
# 0,35 → 0,30 (held-out 29.11, правила v4/v5): при 0,30 точность показанных 0,80, полнота 0,76 по 84 компаниям
MIN_MATCH_SCORE = float(os.environ.get("MIN_MATCH_SCORE", "0.30"))
RANK_TAU = float(os.environ.get("RANK_TAU", "1.25"))     # ранг для показа = округлить(10 × (1 − e^(−rankRaw / τ))); τ = медиана / ln 2

DISCLAIMER = (
    "Материал носит информационный характер и не является индивидуальной инвестиционной "
    "рекомендацией. Выводы и оценки сформированы моделью и не являются официальной позицией Альфа-Банка; "
    "позиция банка приводится дословными цитатами из его отчётов, с датой отчёта."
)
