"""The queue of submits for one persistent engine: one holds it at a time, the rest wait."""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterator

RECENT = 20  # the submits whose time holding the engine gives a job's median and p90
HOUR_S = 3600


@contextlib.contextmanager
def locked(state: Path, candidate) -> Iterator[float]:
    """Hold the engine for one submit, behind any other; yield the seconds it waited."""
    with _enqueue(state, candidate) as (since, started), open(state / "lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            place = _place(state, since)
            print(f"waiting: another submit holds the engine; {place}", file=sys.stderr)
            fcntl.flock(f, fcntl.LOCK_EX)
        yield started()


@contextlib.contextmanager
def _enqueue(state: Path, candidate) -> Iterator[tuple[float, Callable[[], float]]]:
    """This submit's entry in the queue; yields `since` and a call that marks it started."""
    folder = state / "queue"
    folder.mkdir(exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f"{os.getpid()}-", suffix=".tmp", dir=folder)
    path = Path(temp).with_suffix(".json")  # listed only once locked and renamed to .json
    os.fchmod(fd, 0o644)  # readable by a status run as another user
    since = time.time()
    entry = {"pid": os.getpid(), "candidate": str(candidate), "since": since}
    with os.fdopen(fd, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        _put(f, entry)
        os.replace(temp, path)

        def started() -> float:
            entry["started"] = now = time.time()
            _put(f, entry)
            return now - since

        try:
            yield since, started
        finally:
            path.unlink(missing_ok=True)


def _put(f, entry: dict) -> None:
    f.seek(0)
    f.write(json.dumps(entry))
    f.truncate()
    f.flush()


def _entries(state: Path) -> list[dict]:
    """The submits that wait for the engine or hold it, oldest first; dead ones are removed."""
    entries = []
    for path in (state / "queue").glob("*.json"):
        try:
            with open(path) as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:  # its submit holds it
                    entries.append(json.loads(f.read()))
                    continue
            path.unlink(missing_ok=True)
        except (OSError, ValueError):  # gone meanwhile, another user's, or being rewritten
            continue
    return sorted(entries, key=lambda e: e["since"])


def _jobs(state: Path, now: float) -> dict:
    """The median and p90 time the last RECENT submits held the engine, and the hour's count."""
    path = state / "results.jsonl"
    held: list[float] = []
    last_hour = 0
    for line in reversed(path.read_text().splitlines() if path.exists() else []):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        recent = now - row.get("at", 0) < HOUR_S
        last_hour += recent
        if len(held) < RECENT:
            held.append(row.get("engine_s", row.get("total_s", 0.0)))
        elif not recent:
            break
    held.sort()
    median = statistics.median(held) if held else None
    p90 = held[math.ceil(0.9 * len(held)) - 1] if held else None
    return {"job_s": {"median": median, "p90": p90, "of": len(held)}, "last_hour": last_hour}


def _wait_s(running: dict | None, ahead: int, job: float | None, now: float) -> float | None:
    """About how long a submit waits behind the running one and `ahead` others, if known."""
    if running is None and not ahead:
        return 0.0
    if job is None:
        return None
    left = max(job - (now - running["started"]), 0.0) if running else job
    return round(left + ahead * job, 1)


def status(state: Path, now: float | None = None) -> dict:
    """Who holds the engine and since when, how many wait, job times, and a new submit's wait."""
    now = time.time() if now is None else now
    entries = _entries(state)
    running = next((e for e in entries if "started" in e), None)
    waiting = len(entries) - (running is not None)
    jobs = _jobs(state, now)
    return {
        "running": running and {**running, "for_s": round(now - running["started"], 1)},
        "waiting": waiting,
        **jobs,
        "wait_s": _wait_s(running, waiting, jobs["job_s"]["median"], now),
    }


def line(status: dict) -> str:
    """status() as one line, as yardstick/status prints it for each engine."""
    running = status["running"]
    out = f"running a submit for {running['for_s']:.0f} s" if running else "idle"
    out += f", {status['waiting']} waiting"
    job = status["job_s"]
    if job["of"]:
        out += (
            f"; a submit holds it {job['median']:.0f} s (median), {job['p90']:.0f} s (p90) "
            f"over the last {job['of']}"
        )
    out += f"; {status['last_hour']} submits in the last hour"
    wait = status["wait_s"]
    if not running and not status["waiting"]:
        return out + "; a submit now starts at once"
    return out + (f"; a submit now waits about {wait:.0f} s" if wait is not None else "")


def _place(state: Path, since: float) -> str:
    """Where the submit that has waited `since` stands in line, and about how long it waits."""
    now, entries = time.time(), _entries(state)
    running = next((e for e in entries if "started" in e), None)
    ahead = [e for e in entries if "started" not in e and e["since"] < since]
    job = _jobs(state, now)["job_s"]["median"]
    place = f"place {len(ahead) + 1} in line"
    if running:
        place += f" behind a submit running for {now - running['started']:.0f} s"
    wait = _wait_s(running, len(ahead), job, now)
    return place + (f", about {wait:.0f} s" if wait is not None else "")
