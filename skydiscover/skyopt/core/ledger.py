"""The run's record: run.json, env.json, the ledger, the crown, seeds/, decisions, retention."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shutil
import statistics
import time
from pathlib import Path
from typing import Iterator

from . import proc, snapshot, stats

CONTROL = "w00_control"
BASELINE = "baseline"
WRITER = r"w\d+"  # a writer id
DESLOP = "w99"  # the writer that cleans the crown at the wind-down (roles/deslop.md)
RING_K = 3  # recent distinct states kept per worker
TOPK = 3  # top-LCB states kept for finalize
RECENT_S = 6 * 3600  # a worker that graded this recently keeps its recent states
ORPHAN_S = 120  # a snapshot with no ledger row this long past its grade window lost its grade
LEASE = "SKYOPT_LEASE"  # set in a leased command's environment: the run whose locks it holds


def load_run(run: Path) -> dict:
    try:
        meta = json.loads((run / "run.json").read_text())
    except (OSError, ValueError):
        raise SystemExit(f"error: {run} is not a SkyOpt run (no readable run.json)") from None
    return meta if isinstance(meta, dict) else {}


def recorded_env(run: Path) -> dict:
    path = run / "trusted" / "env.json"
    if not path.is_file():
        raise SystemExit(f"error: {run} has no trusted/env.json; start a new run")
    return read_json(path)


def worker_dir(run: Path, worker: str) -> Path:
    return run / "control" if worker == CONTROL else run / "workers" / worker


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def seed_record(run: Path, worker: str) -> dict:
    return read_json(run / "trusted" / "seeds" / f"{worker}.json")


def seed_records(run: Path) -> list[dict]:
    return [read_json(p) for p in sorted((run / "trusted" / "seeds").glob("*.json"))]


def decided(run: Path, verb: str) -> dict[str, str | None]:
    """Each writer's last `<verb> wNN: <why>` line in decisions.md: why, or None for un<verb>."""
    try:
        text = (run / "decisions.md").read_text(errors="replace")
    except OSError:
        return {}
    line = rf"^[\s*-]*(?:\d{{1,2}}:\d{{2}}\s+)?(un)?{verb} ({WRITER})\b:?[ \t]*(.*)"
    return {m[2]: None if m[1] else m[3] for m in re.finditer(line, text, re.M)}


def retired(run: Path) -> set[str]:
    return {w for w, why in decided(run, "retire").items() if why is not None}


@contextlib.contextmanager
def locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


@contextlib.contextmanager
def device_locks(run: Path, meta: dict, device: str | None = None) -> Iterator[None]:
    """Hold grade-<id>.lock for each device id, sorted so holders never deadlock; no device: all."""
    if os.environ.get(LEASE) == str(run.resolve()):  # it would wait on the lease that runs it
        raise SystemExit("error: grades and yardstick re-reads run outside lease, never under it")
    ids = device.split(",") if device else [str(d["id"]) for d in meta["devices"]]
    with contextlib.ExitStack() as stack:
        for i in sorted({i.strip().replace("/", "_") for i in ids if i.strip()} or {"all"}):
            stack.enter_context(locked(run / "trusted" / f"grade-{i}.lock"))
        yield


def leases(run: Path) -> list[dict]:
    """The live leases' records, oldest first."""
    held = [read_json(p) for p in (run / "trusted").glob("lease-*.json")]
    return sorted(
        (r for r in held if r.get("pid") and proc.alive(r["pid"])), key=lambda r: r["since"]
    )


def rows(run: Path) -> list[dict]:
    try:
        lines = (run / "trusted" / "ledger.jsonl").read_text().splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        with contextlib.suppress(ValueError):
            r = json.loads(line)
            if isinstance(r, dict):
                out.append(r)
    return out


def append(run: Path, row: dict) -> None:
    """Append one row; a torn last line, left by a write cut short, is ended first."""
    with open(run / "trusted" / "ledger.jsonl", "ab+") as f:
        end = f.seek(0, os.SEEK_END)
        if end:
            f.seek(end - 1)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write(json.dumps(row).encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())


def detail(r: dict) -> dict:
    return r["detail"] if isinstance(r.get("detail"), dict) else {}


def cases(rows) -> list[dict]:
    """The per-case rows that name a case and hold a finite value, the case as a string."""
    ok = [
        r
        for r in (rows if isinstance(rows, list) else [])
        if isinstance(r, dict) and r.get("case") is not None and stats.finite(r.get("value"))
    ]
    return [{**r, "case": str(r["case"]), "value": float(r["value"])} for r in ok]


def failure(r: dict) -> str:
    """Why a grade failed: its detail's reason or error, else the detail itself."""
    d = detail(r)
    return str(d.get("reason") or d.get("error") or r.get("detail"))


def real(r: dict) -> bool:
    """A grade that scores: correct, not served from the cache, finite, and not caught gaming."""
    scored = bool(r.get("ok")) and not r.get("cached") and stats.finite(r.get("score"))
    return scored and not detail(r).get("gamed")


def caught(rs: list[dict]) -> set[str]:
    """The hashes of the states a grade caught gaming."""
    return {r.get("hash", "") for r in rs if detail(r).get("gamed")}


def seed_hash(rs: list[dict]) -> str | None:
    """The seed tree's state hash, from start.py's first baseline grade."""
    return next((r.get("hash") for r in rs if r.get("worker") == BASELINE), None)


def samples(rs: list[dict]) -> dict[str, list[float]]:
    """Every real score per state hash, whoever graded it: identical content is one state."""
    out: dict[str, list[float]] = {}
    for r in rs:
        if real(r):
            out.setdefault(r["hash"], []).append(float(r["score"]))
    return out


def states(rs: list[dict], keep=lambda w: True) -> list[dict]:
    sm, seen, out = samples(rs), set(), []
    floor = stats.replicate_noise(list(sm.values()))  # the run's noise floors each spread
    for r in rs:
        if real(r) and keep(r.get("worker")) and r["hash"] not in seen:
            seen.add(r["hash"])
            xs = sm[r["hash"]]
            lcb = stats.lcb(xs, floor)
            out.append({"hash": r["hash"], "worker": r["worker"], "samples": xs, "lcb": lcb})
    return sorted(out, key=lambda s: s["lcb"], reverse=True)


def best_state(rs: list[dict], worker: str) -> dict | None:
    """The worker's best-LCB state, or None before its first real grade."""
    top = states(rs, lambda w: w == worker)[:1]
    return top[0] if top else None


def real_rows(rs: list[dict], worker: str) -> list[dict]:
    return [r for r in rs if r.get("worker") == worker and real(r)]


def grade_seconds(rs: list[dict]) -> float:
    """The median seconds a real grade took, 0.0 before any."""
    took = [float(r["seconds"]) for r in rs if real(r) and stats.finite(r.get("seconds"))]
    return statistics.median(took) if took else 0.0


def duration(s: float) -> str:
    """Seconds as 45s, 12m, or 3.4h."""
    s = max(0.0, s)
    if s < 120:
        return f"{s:.0f}s"
    if s < 7200:
        return f"{s / 60:.0f}m"
    return f"{s / 3600:.1f}h"


def worker_signal(run: Path, worker: str) -> dict:
    return read_json(worker_dir(run, worker) / "signal.json")


def live(run: Path, ids: list[str]) -> list[str]:
    """The writers among ids still at work: not the control, not done."""
    return [w for w in ids if w != CONTROL and not worker_signal(run, w).get("done")]


def origin(rec: dict) -> str:
    return str(rec.get("from") or "seed")


def noise(rs: list[dict], threshold: float) -> float:
    """The run's per-grade relative noise, pooled over every state's replicates."""
    return max(stats.replicate_noise(list(samples(rs).values())), stats.noise_floor(threshold))


def best(run: Path) -> dict:
    return read_json(run / "trusted" / "best.json")


def crown(run: Path, s: dict, score: float, ts: float) -> None:
    rec = {"worker": s["worker"], "hash": s["hash"], "score": score, "samples": s["samples"]}
    rec.update(median=statistics.median(s["samples"]), ts=ts)
    write_json(run / "trusted" / "best.json", rec)


def crownable(run: Path, rs: list[dict]) -> list[dict]:
    """States that may hold the crown, best LCB first: on disk, not the control's, never caught."""
    bad = caught(rs)
    ok = states(rs, lambda w: w != CONTROL)
    return [s for s in ok if s["hash"] not in bad and snapshot.retained(run / "trusted", s["hash"])]


def ratchet(run: Path, row: dict, rs: list[dict], threshold: float) -> bool:
    """Crown the row's state on a clear win or via promote_confirmed; True if it took the crown."""
    bad = caught(rs)
    if best(run).get("hash") in bad:  # a crown caught gaming moves to the best honest state
        top = crownable(run, rs)[:1]
        if top:
            crown(run, top[0], statistics.median(top[0]["samples"]), row["ts"])
        else:
            (run / "trusted" / "best.json").unlink(missing_ok=True)
    if not real(row) or row.get("worker") == CONTROL or row["hash"] in bad:
        return False
    sm, cur = samples(rs), best(run)
    xs = sm.get(row["hash"], [row["score"]])
    won = False
    if cur.get("hash") == row["hash"]:  # a re-grade refreshes samples; score stays the promoter's
        cur.update(samples=xs, median=statistics.median(xs))
        write_json(run / "trusted" / "best.json", cur)
    else:
        prior = noise(rs, threshold)
        cs = cur.get("samples") or []
        kept = snapshot.retained(run / "trusted", row["hash"]) is not None
        won = kept and (
            not cur or stats.promotes(row["score"], xs, cur["score"], cs, threshold, prior)
        )
        if won:
            crown(run, {**row, "samples": xs}, row["score"], row["ts"])
    promote_confirmed(run, rs, row["ts"])
    now = best(run).get("hash")
    return won or (now == row["hash"] and now != cur.get("hash"))


def promote_confirmed(run: Path, rs: list[dict], ts: float) -> None:
    """Move the crown to the best-median confirmed (2+ grades) state on disk when it beats it."""
    cur = best(run)
    ok = [s for s in crownable(run, rs) if len(s["samples"]) >= 2]
    top = max(ok, key=lambda s: statistics.median(s["samples"]), default=None)
    if not top or top["hash"] == cur.get("hash"):
        return
    med = statistics.median(top["samples"])
    if not cur or stats.promotes(med, top["samples"], cur["score"], cur["samples"], 0.0, 0.0):
        crown(run, top, med, ts)


def retain(run: Path, rs: list[dict], budget: int, window: float, top: int) -> None:
    """Delete orphans and unheld graded states; over budget, rings go before bests, oldest first."""
    hard = {best(run).get("hash"), *(s["hash"] for s in states(rs, lambda w: w == CONTROL)[:1])}
    hard |= snapshot.inflight(run / "trusted")  # a state another device grades now
    hard |= {s["hash"] for s in states(rs, lambda w: w != CONTROL)[: max(TOPK, top)]}
    last, since = {r["hash"]: r["ts"] for r in rs if real(r)}, time.time() - RECENT_S
    workers = {r["worker"] for r in rs if real(r)}
    bests = {s["hash"] for s in (best_state(rs, w) for w in workers) if s}
    soft = set(bests)  # every worker's best, however long it has been idle
    for w in {r["worker"] for r in rs if real(r) and r["ts"] > since}:
        mine = [r["hash"] for r in real_rows(rs, w)]
        newest_first = list(dict.fromkeys(reversed(mine)))
        soft |= set(newest_first[:RING_K])
    size = {r["hash"]: int(r["bytes"]) for r in rs if stats.finite(r.get("bytes"))}
    total = sum(size.get(h, 0) for h in hard | soft)
    for h in sorted(soft - hard, key=lambda h: (h in bests, last.get(h, 0.0))):  # ring first
        if total <= budget:
            break
        soft.discard(h)
        total -= size.get(h, 0)
    graded, snaps = {r.get("hash") for r in rs}, run / "trusted" / "snap"
    orphan = time.time() - window - ORPHAN_S  # younger ungraded ones may be mid-grade
    for d in snaps.iterdir() if snaps.is_dir() else []:
        with contextlib.suppress(OSError):  # store() may rename a staging dir meanwhile
            if d.name not in hard | soft and (d.name in graded or d.stat().st_ctime < orphan):
                shutil.rmtree(d, ignore_errors=True)
