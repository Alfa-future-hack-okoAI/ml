"""Проверка образа: non-root, snapshot, Swagger с префиксом и сохранение SQLite."""
import json
import subprocess
import sys
import time
import uuid


def run(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def main(image):
    name = "ml-ci-" + uuid.uuid4().hex[:12]
    volume = name + "-state"
    run("volume", "create", volume)
    try:
        run("run", "-d", "--name", name, "--env", "LLM_API_KEY=", "--env", "RABBITMQ_ENABLED=0",
            "--env", "ACCOUNT_RABBITMQ_ENABLED=0", "--mount", f"type=volume,src={volume},dst=/state",
            image, "uvicorn", "alfa_ml.api:app", "--host", "0.0.0.0", "--port", "8090",
            "--root-path", "/api/ml-service", "--workers", "1")
        probe = """import json,urllib.request
h=json.load(urllib.request.urlopen('http://127.0.0.1:8090/health',timeout=5))
assert h['status']=='ok' and h['llm_mode']=='replay'
with urllib.request.urlopen('http://127.0.0.1:8090/docs',timeout=5) as r:
 assert '/api/ml-service/openapi.json' in r.read().decode()
s=json.load(urllib.request.urlopen('http://127.0.0.1:8090/openapi.json',timeout=5))
assert '/v1/results/{result_id}' in s['paths']
print('image ready')
"""
        for _ in range(45):
            p = subprocess.run(["docker", "exec", name, "python", "-c", probe], capture_output=True, text=True)
            if p.returncode == 0:
                break
            time.sleep(1)
        else:
            raise RuntimeError("Image did not become ready")
        run("exec", name, "python", "-c", """import os,sqlite3,pathlib
assert os.getuid()!=0
p=pathlib.Path('/state')
for name in ('ml.sqlite','llm_cache.sqlite'):
 db=sqlite3.connect(p/name)
 assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
 db.close()
(p/'ci-volume-marker').write_text('preserved')
""")
        run("restart", "--time", "30", name)
        run("exec", name, "python", "-c",
            "from pathlib import Path; assert Path('/state/ci-volume-marker').read_text()=='preserved'")
        print("Production image: replay snapshot, prefixed Swagger, non-root and persistent state OK")
    except Exception:
        subprocess.run(["docker", "logs", "--tail", "60", name], check=False)
        raise
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
        subprocess.run(["docker", "volume", "rm", volume], capture_output=True, check=False)


if __name__ == "__main__":
    main(sys.argv[1])
