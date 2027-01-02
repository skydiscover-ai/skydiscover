import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = {"timeout": 600}  # seconds one grade may take


def evaluate(program_path):
    t0 = time.perf_counter()
    run = subprocess.run([sys.executable, program_path], capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    if run.returncode != 0 or run.stdout != (HERE / "expected.txt").read_text():
        return {"combined_score": 0.0, "error": "wrong output"}
    return {"combined_score": 1 / seconds, "seconds": seconds}
