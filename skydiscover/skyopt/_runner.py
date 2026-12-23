"""The grade child: under python -I, so no planted module loads, it grades one copy and prints."""

import importlib.util
import inspect
import json
import os
import signal
import sys
import threading
import time

TAG = sys.stdin.readline().strip()  # on stdin, never in argv or the env a graded process can read
REASON_CAP = 2000  # characters of an unencodable detail kept as its reason
task, snap, gpus, fresh = sys.argv[1:5]


def orphaned(parent: int) -> None:
    while os.getppid() == parent:
        time.sleep(1)
    os.killpg(0, signal.SIGKILL)


def leaf(o):
    """A numpy scalar as its Python value, anything else unencodable as its string."""
    return o.item() if hasattr(o, "item") else str(o)


def call(fn, **kw):
    params = inspect.signature(fn).parameters
    return fn(snap, **{k: v for k, v in kw.items() if v and k in params})


threading.Thread(target=orphaned, args=(os.getppid(),), daemon=True).start()
sys.path.insert(0, task)
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("skyopt_task_adapter", task + "/adapter.py")
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
result = None
if getattr(mod, "pregate", None) is not None:
    gate = call(mod.pregate, gpus=gpus)
    if isinstance(gate, dict) and not gate.get("ok", True):
        reason = "[pregate] " + str(gate.get("detail"))
        result = {"score": None, "detail": {"ok": False, "reason": reason}}
if result is None:
    result = call(mod.evaluate, gpus=gpus, fresh=fresh == "1") or {}
out = {"score": result.get("score"), "detail": result.get("detail")}
try:
    line = json.dumps(out, default=leaf)
except (TypeError, ValueError):  # e.g. non-string keys: keep the verdict keys, the rest as text
    d = out["detail"]
    if isinstance(d, dict):
        verdict = {k: bool(d[k]) for k in ("ok", "gamed") if k in d}
        out["detail"] = {**verdict, "reason": str(d)[:REASON_CAP]}
    else:
        out["detail"] = str(d)[:REASON_CAP]
    line = json.dumps(out, default=leaf)
print(f"\n{TAG} {line}", flush=True)  # its own line, even after output with no newline
