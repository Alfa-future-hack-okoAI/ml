"""Тесты пишут состояние (SQLite, пользовательские шаблоны и признаки) во временную папку, а не в state/."""
import os
import tempfile

os.environ["STATE_DIR"] = tempfile.mkdtemp(prefix="alfa_ml_test_")
os.environ["SNAPSHOT_DIR"] = tempfile.mkdtemp(prefix="alfa_ml_nosnap_")   # тесты начинают с пустой базы, без снапшота демо
os.environ.setdefault("RABBITMQ_ENABLED", "0")
