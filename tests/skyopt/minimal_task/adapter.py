import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = {"timeout": 600}  # seconds one grade may take


def seed(ws):
    shutil.copytree(HERE / "code", ws, dirs_exist_ok=True)


def evaluate(ws):
    t0 = time.perf_counter()
    run = subprocess.run([sys.executable, "bench.py"], cwd=ws, capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    ok = run.returncode == 0 and run.stdout == (HERE / "expected.txt").read_text()
    return {"score": 1 / seconds, "detail": {"ok": ok, "seconds": seconds}}
