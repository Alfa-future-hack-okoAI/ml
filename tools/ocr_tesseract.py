"""Дословный текстовый слой аналитики Альфа-Банка через Tesseract.

Qwen3-VL на плотных страницах пересказывает текст и местами переворачивает смысл,
поэтому дословный текст берём из Tesseract (rus+eng, картинка увеличена в 2 раза),
а таблицы и диаграммы — из ocr_alfa.py. Результат: <out>/<pdf>/pNN.txt рядом с pNN.md.

uv run --with pypdf --with pillow python -X utf8 tools/ocr_tesseract.py <pdf_dir> <out_dir>
Нужны: Tesseract 5 и rus.traineddata (tessdata_best); пути — переменные TESSERACT_EXE, TESSDATA_DIR.
"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pypdf
from PIL import Image

TESSERACT = os.environ.get("TESSERACT_EXE", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
TESSDATA = os.environ.get("TESSDATA_DIR", str(Path.home() / "tessdata"))


def ocr(pdf_name, n, image, out_file):
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "page.png"
        image.convert("RGB").resize((image.width * 2, image.height * 2), Image.LANCZOS).save(png)
        subprocess.run([TESSERACT, str(png), str(Path(tmp) / "out"), "--tessdata-dir", TESSDATA,
                        "-l", "rus+eng", "--psm", "3"], check=True, capture_output=True)
        text = (Path(tmp) / "out.txt").read_text(encoding="utf-8")
    out_file.write_text(f"<!-- source: {pdf_name} | page {n} | engine: tesseract -->\n{text}", encoding="utf-8")
    print(f"OK {pdf_name} p{n} chars={len(text)}", flush=True)


def main(pdf_dir, out_dir):
    jobs = []
    for pdf in sorted(Path(pdf_dir).glob("*.pdf")):
        target = Path(out_dir) / pdf.stem
        target.mkdir(parents=True, exist_ok=True)
        for i, page in enumerate(pypdf.PdfReader(pdf).pages, start=1):
            out_file = target / f"p{i:02d}.txt"
            if not out_file.exists():
                jobs.append((pdf.name, i, page.images[0].image, out_file))
    print(f"страниц: {len(jobs)}", flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda j: ocr(*j), jobs))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
