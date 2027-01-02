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
evaluator, target, gpus, fresh = sys.argv[1:5]


def orphaned(parent: int) -> None:
    while os.getppid() == parent:
        time.sleep(1)
    os.killpg(0, signal.SIGKILL)


def leaf(o):
    """A numpy scalar or array as its Python value, anything else unencodable as its string."""
    return o.tolist() if hasattr(o, "tolist") else str(o)


def call(fn, **kw):
    params = inspect.signature(fn).parameters
    return fn(target, **{k: v for k, v in kw.items() if v and k in params})


def failure(detail: dict) -> str:
    """Why these metrics fail the grade, or "" if they do not."""
    validity = detail.get("validity")
    if validity in (0, -1):
        return f"validity {validity}"
    if detail.get("timeout") is True and validity is None:
        return "timed out"
    error = detail.get("error")
    return "" if error is None else str(error)


def grade(result) -> dict:
    """evaluate()'s result as a grade: combined_score is the score, the other keys its detail."""
    metrics = getattr(result, "metrics", result)  # an EvaluationResult, or its dict
    if not isinstance(metrics, dict):
        why = f"evaluate() returned {type(result).__name__}, not a dict of metrics"
        return {"score": None, "detail": {"ok": False, "reason": why}}
    detail = {k: v for k, v in metrics.items() if k != "combined_score"}
    artifacts = getattr(result, "artifacts", None)
    if isinstance(artifacts, dict) and artifacts.get("error"):
        detail["error"] = detail.get("error") or artifacts["error"]
    why = failure(detail)
    if why and "ok" not in detail:  # an explicit ok from the evaluator wins
        detail["ok"] = False
        detail["reason"] = detail.get("reason") or why
    return {"score": metrics.get("combined_score"), "detail": detail}


threading.Thread(target=orphaned, args=(os.getppid(),), daemon=True).start()
sys.path.insert(0, os.path.dirname(evaluator))
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("skyopt_task_evaluator", evaluator)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
out: "dict | None" = None
if getattr(mod, "pregate", None) is not None:
    gate = call(mod.pregate, gpus=gpus)
    if isinstance(gate, dict) and not gate.get("ok", True):
        reason = "[pregate] " + str(gate.get("detail"))
        out = {"score": None, "detail": {"ok": False, "reason": reason}}
if out is None:
    out = grade(call(mod.evaluate, gpus=gpus, fresh=fresh == "1"))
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
