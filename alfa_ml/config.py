"""Настройки из окружения (.env в корне репозитория)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://changellenge.up.railway.app/v1")

# Модель на роль шага: дешёвая — на разбор, сильная — на карточку, другая семья — на проверку,
# чтобы проверяющий не совпадал с автором.
MODELS = {
    # Gemma на разборе путала направление (налог на сверхприбыль → «нагрузка снижается»), поэтому Qwen.
    "classify": os.environ.get("MODEL_CLASSIFY", "qwen/qwen3.6-35b-a3b"),
    "extract": os.environ.get("MODEL_EXTRACT", "google/gemma-4-26b-a4b-it"),
    "card": os.environ.get("MODEL_CARD", "z-ai/glm-5.3-flash"),
    "check": os.environ.get("MODEL_CHECK", "deepseek/deepseek-v4.1-flash"),
    "chat": os.environ.get("MODEL_CHAT", "qwen/qwen3.6-35b-a3b"),
}

# Скрытые рассуждения моделей — основная часть цены (Qwen: 699 из 741 выходного токена, ×15 к стоимости).
# По умолчанию выключены; включить для роли: REASONING_CARD=on.
# Чат — малый поток, а без рассуждений Qwen путал противоречащие прогнозы банка (13,5% июля vs 14% сентября),
# поэтому для чата рассуждения включены по умолчанию.
REASONING = {role: os.environ.get(f"REASONING_{role.upper()}", "on" if role == "chat" else "off") == "on" for role in MODELS}

DATA_DIR =Path(os.environ.get("DATA_DIR", ROOT / "От организаторов данные для участников"))
ANALYTICS_DIR = Path(os.environ.get("ANALYTICS_DIR", ROOT / "аналитика_md"))
TEMPLATES_DIR = Path(os.environ.get("TEMPLATES_DIR", ROOT / "templates"))
PROFILES_DIR = Path(os.environ.get("PROFILES_DIR", ROOT / "profiles"))
STATE_DIR = Path(os.environ.get("STATE_DIR", ROOT / "state"))
STATE_DIR.mkdir(parents=True, exist_ok=True)

RABBITMQ_URL = os.environ.get("RABBITMQ_URL", "amqp://news:news_local@localhost:25672/news")
RABBITMQ_EXCHANGE = os.environ.get("RABBITMQ_EXCHANGE", "news.events")
RABBITMQ_IN_QUEUE = os.environ.get("RABBITMQ_IN_QUEUE", "news.collected")
RABBITMQ_OUT_KEY = os.environ.get("RABBITMQ_OUT_KEY", "news.article.processed.v1")
RABBITMQ_OUT_QUEUE = os.environ.get("RABBITMQ_OUT_QUEUE", "news.article.processed")

# Компании, для которых в фоне строятся карточки (через запятую). Пусто — демо-набор из data.py.
DEMO_COMPANIES = [c for c in os.environ.get("DEMO_COMPANIES", "").split(",") if c]
CARDS_PER_EVENT = int(os.environ.get("CARDS_PER_EVENT", "3"))   # бюджет: карточки только для топ-N компаний
MIN_MATCH_SCORE = float(os.environ.get("MIN_MATCH_SCORE", "0.35"))

DISCLAIMER = (
    "Материал носит информационный характер и не является индивидуальной инвестиционной "
    "рекомендацией. Выводы, помеченные «AI» или «гипотеза», сформированы моделью и не являются "
    "официальной позицией Альфа-Банка."
)
