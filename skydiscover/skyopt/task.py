"""A task dir (adapter.py, prompt.txt): its CONFIG, seed, hooks, and timed grading in a child."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib.util
import inspect
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from types import ModuleType

from . import devices, snapshot, stats
from .proc import child, tail

DEFAULTS = {
    "timeout": 600,  # the grade's wall-clock cap in seconds
    "noise_threshold": 0.0,
    "reverify_n": 3,
    "reverify_topk": 1,
    "fidelity": {},
    "snapshot": {},
}
KNOWN = {*DEFAULTS, "diffs"}  # the CONFIG keys references/task.md lists
TAIL = 2000  # bytes of a failed grade's output kept
# Past the timeout the adapter may still report its own: the lesser of a minute and a tenth of it.
GRADE_SLACK_S, GRADE_SLACK_K = 60.0, 0.1
# Credentials never enter trusted/env.json; a grade reads them from the live environment.
CREDENTIAL = re.compile(r"TOKEN|SECRET|PASSW|AUTH|CREDENTIAL|(API|ACCESS|PRIVATE)_?KEY", re.I)
CACHE = "SKYOPT_CACHE"  # a grade's build cache dir, one per device lane (references/task.md)
STATE = "SKYOPT_STATE"  # a run-scoped dir the grader keeps its own state in (references/task.md)
RUNNER = Path(__file__).with_name("_runner.py")


def resolve(path: str) -> Path:
    p = Path(path).expanduser().resolve()
    if not (p / "adapter.py").is_file():
        raise SystemExit(f"error: {path} is not a task dir (no adapter.py)")
    return p


@functools.cache
def load(task: Path) -> ModuleType:
    name = "skyopt_task_" + hashlib.sha1(str(task).encode()).hexdigest()[:8]
    spec = importlib.util.spec_from_file_location(name, task / "adapter.py")
    if spec is None or spec.loader is None:
        raise SystemExit(f"error: cannot import {task / 'adapter.py'}")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(task))
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    except Exception as e:  # task code: report it in one line
        raise SystemExit(f"error: {task / 'adapter.py'} failed to import: {e!r}") from None
    unknown = ", ".join(sorted(map(str, set(getattr(mod, "CONFIG", None) or {}) - KNOWN)))
    if unknown:  # once per process, as the import is cached
        print(f"warning: unknown CONFIG keys in {task / 'adapter.py'}: {unknown}", file=sys.stderr)
    return mod


def config(task: Path) -> dict:
    raw = getattr(load(task), "CONFIG", None) or {}
    cfg = {**DEFAULTS, **{k: v for k, v in raw.items() if v is not None}}
    for key in ("timeout", "reverify_n", "reverify_topk"):
        cfg[key] = int(cfg[key])
    cfg["noise_threshold"] = float(cfg["noise_threshold"])
    return cfg


def verify(task: Path, recorded: str) -> None:
    if snapshot.content_hash(task) != recorded:
        why = "the task directory changed since start.py; restore it or start a new run"
        raise SystemExit(f"error: {why}")


def _hook(task: Path, name: str):
    return getattr(load(task), name, None)


def perturbations(task: Path) -> tuple[list, str]:
    """The adapter's perturbed_inputs(), or ([], why) when it raises."""
    fn = _hook(task, "perturbed_inputs")
    try:
        return (list(fn() or []) if callable(fn) else []), ""
    except Exception as e:  # task code: one line, not a traceback
        return [], f"perturbed_inputs() raised {e!r}"[:TAIL]


def regions(task: Path) -> dict:
    """{key: weight or None} from coverage_regions() or COVERAGE_REGIONS; {} if the hook raises."""
    fn = _hook(task, "coverage_regions")
    try:
        rows = (fn() if callable(fn) else _hook(task, "COVERAGE_REGIONS")) or []
        return {str(r.get("key")): r.get("weight") for r in rows if isinstance(r, dict)}
    except Exception:  # task code: a broken hook declares nothing
        return {}


def redraws(task: Path) -> bool:
    """Whether the adapter's evaluate() takes `fresh`, so finalize can redraw its inputs."""
    fn = _hook(task, "evaluate")
    return callable(fn) and "fresh" in inspect.signature(fn).parameters


def recordable_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not CREDENTIAL.search(k)}


def seed(task: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    load(task).seed(dest)


def environment(recorded: dict, env: dict) -> dict:
    """A child's env: the recorded one, live credentials, then `env`; never the caller's shell."""
    live = {k: v for k, v in os.environ.items() if CREDENTIAL.search(k)}
    return {**recorded, **live, **env}


def lane_env(
    trusted: Path, devs: list[dict], device: str | None
) -> tuple[dict, str | None, list[int]]:
    """(env, gpus, CPUs) of a grade on `device`: its pin, its lane's build cache, the task state."""
    pin, cpus = devices.pin(devs, device)
    state = trusted / "task_state"
    state.mkdir(exist_ok=True)
    env = {**pin, CACHE: str(snapshot.cache(trusted, device)), STATE: str(state)}
    return env, (device if pin else None), cpus  # a core set pins CPUs only


def evaluate(
    task: Path, snap: Path, cfg: dict, recorded: dict, *, env, gpus, cpus, cwd, fresh=False
) -> dict:
    """Grade `snap` in a child session killed afterwards: {score, ok, detail, seconds}."""
    timeout = float(cfg["timeout"])
    tag = "SKYOPT_RESULT_" + uuid.uuid4().hex
    argv = [sys.executable, "-I", str(RUNNER), str(task), str(snap), gpus or "", str(int(fresh))]
    slack = min(GRADE_SLACK_S, GRADE_SLACK_K * timeout)
    t0 = time.time()
    with child(
        argv, cwd, environment(recorded, env), cpus, timeout + slack, f"{tag}\n".encode()
    ) as (out, rc):
        if rc is None:
            return _failed(f"grade timed out after {timeout:.0f}s", t0)
        return _result(out, tag.encode() + b" ", rc, t0)


def _result(out, tag: bytes, rc: int | None, t0: float) -> dict:
    line = b""
    for ln in out:
        if ln.startswith(tag):
            line = ln
            break  # the first: graded code can learn the tag only from that line
    if line:
        with contextlib.suppress(ValueError):
            return _normalize(json.loads(line[len(tag) :]), t0)
    return _failed(f"evaluator produced no result (rc={rc}):\n{tail(out, TAIL)}", t0)


def _failed(why: str, t0: float) -> dict:
    return {"score": None, "ok": False, "detail": {"error": why}, "seconds": _since(t0)}


def _since(t0: float) -> float:
    return round(time.time() - t0, 1)


def _normalize(r: dict, t0: float) -> dict:
    """A missing, non-finite or boolean score, or detail.ok False, is a failed grade."""
    value, detail = r.get("score"), r.get("detail")
    adapter_ok = detail.get("ok", True) if isinstance(detail, dict) else True
    scored = stats.finite(value) and value > stats.LOWEST
    ok = scored and bool(adapter_ok)
    d = {} if detail is None else detail
    if not scored and isinstance(d, dict) and not (d.get("reason") or d.get("error")):
        detail = {**d, "error": "score is missing, non-finite, boolean, or at or below -1e9"}
    out = {"score": float(value) if ok and value is not None else None, "ok": ok, "detail": detail}
    return {**out, "seconds": _since(t0)}
