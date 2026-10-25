"""OCR аналитики Альфа-Банка (PDF-сканы) через разрешённую модель Qwen3-VL.

Каждая страница PDF — одна встроенная картинка. Результат: <out>/<pdf>/p<NN>.md,
готовые страницы при повторном запуске пропускаются.

uv run --with openai --with python-dotenv --with pypdf --with pillow python -X utf8 tools/ocr_alfa.py <pdf_dir> <out_dir>
"""
import base64
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pypdf
from dotenv import load_dotenv
from openai import OpenAI

MODEL = "qwen/qwen3-vl-30b-a3b-instruct"
WORKERS = 6
RETRIES = 5

PROMPT = """Перепиши страницу аналитического отчёта Альфа-Банка в Markdown.
1. Первой строкой, если есть на странице: `Дата: ... | Авторы: ... | Заголовок: ...`.
2. Текст переписывай ДОСЛОВНО, каждое слово и каждую цифру, без пропусков, сокращений и пересказа.
3. Сохрани заголовки разделов. Колонки: сначала левая целиком, потом правая.
4. Таблицы — таблицами Markdown.
5. Столбчатые диаграммы — заголовок и таблица подписанных значений.
6. Линейные графики — только заголовок и одна строка: какие подписанные значения видны (минимум, максимум, последнее). НЕ сопоставляй значения с датами по оси.
7. Юридический дисклеймер внизу страницы ("Все права защищены..." и т.п.) не переписывай.
8. Нечитаемый символ — [?]. Ничего от себя не добавляй."""


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def page_jpeg(page) -> str:
    buf = io.BytesIO()
    page.images[0].image.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def ocr_page(client, pdf_name, n, b64, out_file):
    for attempt in range(1, RETRIES + 1):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                ]}],
                timeout=300,
            )
            text = r.choices[0].message.content
            out_file.write_text(f"<!-- source: {pdf_name} | page {n} -->\n{text}\n", encoding="utf-8")
            cost = getattr(r.usage, "cost", None)
            return f"OK {pdf_name} p{n} tokens={r.usage.total_tokens} cost={cost}"
        except Exception as e:  # сеть, лимит, бюджет — ждём и повторяем
            if "Budget has been exceeded" in str(e):
                return f"BUDGET {pdf_name} p{n}: {e}"
            wait = min(60, 5 * attempt)
            log(f"RETRY {attempt}/{RETRIES} {pdf_name} p{n} через {wait}с: {type(e).__name__}: {str(e)[:200]}")
            time.sleep(wait)
    return f"FAIL {pdf_name} p{n}"


def main(pdf_dir, out_dir):
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"])
    jobs = []
    for pdf in sorted(Path(pdf_dir).glob("*.pdf")):
        target = Path(out_dir) / pdf.stem
        target.mkdir(parents=True, exist_ok=True)
        for i, page in enumerate(pypdf.PdfReader(pdf).pages, start=1):
            out_file = target / f"p{i:02d}.md"
            if not out_file.exists():
                jobs.append((pdf.name, i, page_jpeg(page), out_file))
    log(f"страниц в очереди: {len(jobs)}")
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(ocr_page, client, *job) for job in jobs]
        for f in as_completed(futures):
            log(f.result())
    log("DONE")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
