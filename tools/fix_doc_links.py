"""Перенумеровать ссылки документации на строки кода после правки кода.

Зачем: ссылки вида [api.py:265](…/alfa_ml/api.py#L265) съезжают, когда выше в файле добавляются строки.
Скрипт берёт строку, на которую ссылка указывала в ревизии REV (по умолчанию — последний коммит, менявший
этот .md: тогда ссылки были выставлены; HEAD не годится, если код менялся в коммитах после документации),
находит ту же строку в текущем файле и меняет номер и в тексте ссылки, и в адресе.
Строка не нашлась, пустая или нашлась дважды — ссылка не трогается и печатается: её надо поправить руками.
Запускать ОДИН раз после правки кода: номера считаются от REV, повторный запуск сдвинет уже пересчитанные ссылки.
Ошибся — вернуть .md (git checkout) и запустить снова.

Запуск из корня репозитория:  uv run python -X utf8 tools/fix_doc_links.py [REV] [файлы .md…]
По умолчанию — docs/*.md и README.md.
Проверка без правки:          uv run python -X utf8 tools/fix_doc_links.py --check [файлы .md…]
— печатает каждую ссылку и строку кода, на которую она указывает: глазами видно, что это нужная функция.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\[(?P<label>[^\]]*?):(?P<n1>\d+)\]\((?P<url>[^)#]*?/(?P<path>alfa_ml/[\w/]+\.py))#L(?P<n2>\d+)\)")


def old_lines(rev: str, path: str) -> list[str]:
    out = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    return out.stdout.splitlines() if out.returncode == 0 else []


def check(files):
    for f in files:
        for m in LINK.finditer(f.read_text(encoding="utf-8")):
            lines = (ROOT / m["path"]).read_text(encoding="utf-8").splitlines()
            n = int(m["n2"])
            print(f"{f.name}: {m['path']}:{n} | {lines[n - 1].strip()[:80] if 0 < n <= len(lines) else '— строки нет'}")


def main():
    args = sys.argv[1:]
    if args and args[0] == "--check":
        return check([Path(a) for a in args[1:]] or sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"])
    rev_arg = args.pop(0) if args and not args[0].endswith(".md") else None
    files = [Path(a) for a in args] or sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"]
    cache_old, cache_new = {}, {}
    for f in files:
        text = f.read_text(encoding="utf-8")
        rev = rev_arg or subprocess.run(["git", "log", "-1", "--format=%H", "--", str(f)], cwd=ROOT, capture_output=True,
                                        text=True).stdout.strip() or "HEAD"

        def fix(m):
            path, n = m["path"], int(m["n2"])
            old = cache_old.setdefault((rev, path), old_lines(rev, path))
            new = cache_new.setdefault(path, (ROOT / path).read_text(encoding="utf-8").splitlines())
            if not 0 < n <= len(old):
                print(f"{f.name}: {path}#L{n} — в {rev} такой строки нет")
                return m[0]
            target = old[n - 1].strip()
            if not target and n < len(old) and old[n].strip():   # ссылка на пустую строку над определением — берём само определение
                target = old[n].strip()
            if not target:
                print(f"{f.name}: {path}#L{n} — в {rev[:7]} это пустая строка, поправить руками")
                return m[0]
            hits = [i + 1 for i, line in enumerate(new) if line.strip() == target]
            if len(hits) != 1:
                print(f"{f.name}: {path}#L{n} «{target[:60]}» — в текущем файле {len(hits)} совпадений")
                return m[0]
            k = hits[0]
            return f"[{m['label']}:{k}]({m['url']}#L{k})" if m["n1"] == m["n2"] else m[0].replace(f"#L{n})", f"#L{k})")

        new_text = LINK.sub(fix, text)
        if new_text != text:
            f.write_text(new_text, encoding="utf-8", newline="")
            print(f"{f.name}: ссылки обновлены")


if __name__ == "__main__":
    main()
