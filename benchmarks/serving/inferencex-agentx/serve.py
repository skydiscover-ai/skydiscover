"""serve.py [--real] [--log F] <ws> <shape> -- <command>: serve a workspace as a grade does.

The command finds the server's URL in $URL, and the server stops when the command exits. Use it to
check a workspace by hand before grading it. --real verifies every draft token, as the accuracy gate
does; without it, acceptance is simulated, as in the benchmark.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import evaluator

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("ws")
ap.add_argument("shape", choices=sorted({shape for shape, _ in evaluator.POINTS}))
ap.add_argument("--real", action="store_true")
ap.add_argument("--log", default=Path(os.environ.get("TMPDIR", "/tmp")) / "server.log")
ap.add_argument("command", nargs=argparse.REMAINDER)
a = ap.parse_args()
command = a.command[1:] if a.command[:1] == ["--"] else a.command
with open(a.log, "w") as log:
    proc, url = evaluator._serve(Path(a.ws).resolve(), a.shape, simulate=not a.real, log=log)
    try:
        rc = subprocess.call(command or ["sleep", "infinity"], env={**os.environ, "URL": url})
    finally:
        evaluator._stop(proc)
sys.exit(rc)
