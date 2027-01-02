"""grade.py <run> <worker> [--again]: grade a worker's work/, print one JSON line."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from .core import devices, instrument, ledger, snapshot, task
from .core.proc import exit_on_signal

DETAIL_CAP = 20000  # characters of grader detail one ledger row keeps
REASON_CAP = 2000  # characters of a reason, or of a declared region, one ledger row keeps
VERDICT_KEYS = ("ok", "reason", "error", "gamed", "perturbed", "input_sig", "input_seed")
SETTLE_S = 30  # seconds a device takes to free after a process leaves it


def last_reading(rs: list[dict], h: str, inst: str | None) -> dict | None:
    """The latest reading instrument `inst` took of state h, if any."""
    ys = [r["yardstick"] for r in rs if r.get("hash") == h and isinstance(r.get("yardstick"), dict)]
    return next((y for y in reversed(ys) if y.get("instrument") == inst), None)


def capped(detail, declared: dict):
    """An oversized detail keeps its verdict keys and the leading per-case rows that fit the cap."""
    if len(json.dumps(detail, default=str)) <= DETAIL_CAP:
        return detail
    d = detail if isinstance(detail, dict) else {"reason": detail}
    out: dict = {"truncated": True}
    for k, v in d.items():
        if k in VERDICT_KEYS:
            out[k] = str(v)[:REASON_CAP] if isinstance(v, (str, dict, list)) else v
    fields = {"case", "value", declared.get("weight_field"), declared.get("confounder_field")}
    room, rows = DETAIL_CAP - len(json.dumps({**out, "per_case": []})), []
    cases = d.get("per_case")
    for c in cases if isinstance(cases, list) else []:
        c = {k: v for k, v in c.items() if k in fields} if isinstance(c, dict) else {}
        room -= len(json.dumps(c, default=str)) + 2
        if room < 0:
            break
        rows.append(c)
    return {**out, "per_case": rows}


def case_map(detail: dict) -> dict[str, float]:
    return {r["case"]: r["value"] for r in ledger.cases(detail.get("per_case"))}


def summary(row: dict, crowned: bool, crown: dict, why: str = "") -> dict:
    out = {k: row.get(k) for k in ("worker", "hash", "score", "ok", "seconds")}
    out["cached"] = bool(row.get("cached"))
    fleet = row.get("worker") != ledger.CONTROL  # the bare control sees only its own grade
    if fleet:
        out.update(crowned=crowned, crown=crown.get("median"), crown_worker=crown.get("worker"))
    if not row.get("ok"):
        out["reason"] = ledger.failure(row)[:REASON_CAP]
    cases = case_map(ledger.detail(row))
    if cases:
        out["per_case"] = cases
    if fleet:
        out["yardstick"] = (row.get("yardstick") or {}).get("score")
        if row.get("ok") and out["yardstick"] is None:  # no why: it has no yardstick/run
            out["yardstick_error"] = why or instrument.NO_RUN
    if row.get("cached"):
        out["note"] = "already graded; pass --again to grade it again"
    return out


def cached(
    run: Path, worker: str, h: str, tmp: Path, inst: str | None, cfg: dict, env=None, cpus=None
) -> dict | None:
    """Serve graded state h free; a reading inst never took of it needs `env`, under the locks."""
    rs = ledger.rows(run)
    graded = [r for r in rs if r.get("hash") == h and not r.get("cached")]
    old = last_reading(rs, h, inst)
    new = bool(inst) and not old
    if not graded or (new and env is None):
        return None
    snapshot.store(tmp, run / "trusted", h, move=not new)
    yard, why = instrument.read(tmp, env, cpus, cfg["yardstick_timeout"]) if new else (old, "")
    row = {"ts": time.time(), "worker": worker, "hash": h, "cached": True, "yardstick": yard}
    row.update(score=graded[-1]["score"], ok=graded[-1]["ok"])
    if new and yard:  # a new reading of a graded state is a free fidelity pair
        with ledger.locked(run / "trusted" / "ledger.lock"):
            ledger.append(run, row)
    return summary({**graded[-1], **row}, False, ledger.best(run), why)


def wait_free(devs: list[dict], device: str | None) -> str:
    """Who still holds the device once one that just left has had SETTLE_S to free it."""
    end = time.time() + SETTLE_S
    while (busy := ", ".join(devices.holders(devs, device))) and time.time() < end:
        time.sleep(1)
    return busy


def grade_state(
    run: Path, meta: dict, worker: str, work: Path, *, again=False, device=None
) -> dict:
    """Freeze `work` now, then serve the cache or grade the frozen copy under the device locks."""
    trusted, task_dir = run / "trusted", Path(meta["task"])
    task.verify(task_dir, meta["task_hash"])
    cfg = task.config(task_dir)
    recorded = ledger.recorded_env(run)
    snapshot.sweep(trusted)
    h, tmp, size = snapshot.freeze(work, trusted, cfg, worker)
    sig = ledger.worker_signal(run, worker)
    region = str(sig.get("region") or "")[:REASON_CAP] or None  # as declared at submission
    inst = instrument.digest(tmp) if worker != ledger.CONTROL else None  # the control is bare
    try:
        hit = None if again else cached(run, worker, h, tmp, inst, cfg)
        if hit:
            return hit
        with ledger.device_locks(run, meta, device):  # a state graded meanwhile is served here
            seed = ledger.seed_hash(ledger.rows(run))  # none yet: start.py grades the seed first
            private = tmp.parent / "task_state" if seed and h != seed else None
            extra, gpus, cpus = task.lane_env(trusted, meta["devices"], device, private)
            env = task.environment(recorded, extra)
            hit = None if again else cached(run, worker, h, tmp, inst, cfg, env, cpus)
            if hit:
                return hit
            busy = wait_free(meta["devices"], device)
            if busy:  # a server, profiler, or REPL left there fails or slows the grade
                raise SystemExit(f"error: device {device} is in use by {busy}; free it and retry")
            snapshot.store(tmp, trusted, h)  # stored first: the evaluator may write into tmp
            pristine = tmp.with_name("reading")  # for the yardstick, after the grade
            if inst:
                shutil.copytree(tmp, pristine, symlinks=True)
            shutil.rmtree(tmp / snapshot.YARDSTICK, ignore_errors=True)  # graded as hashed
            res = task.evaluate(
                task_dir, tmp, cfg, recorded, env=extra, gpus=gpus, cpus=cpus, cwd=meta["project"]
            )
            yard, why = None, ""
            if inst and res["ok"]:
                yard, why = instrument.read(pristine, env, cpus, cfg["yardstick_timeout"])
            row = {
                "ts": time.time(),
                "worker": worker,
                "hash": h,
                "score": res["score"],
                "ok": res["ok"],
                "detail": capped(res["detail"], cfg["fidelity"]),
                "yardstick": yard,
                "seconds": res["seconds"],
                "device": device,
                "bytes": size,
                "region": region,
            }
            with ledger.locked(trusted / "ledger.lock"):
                rs = ledger.rows(run) + [row]
                row["crowned"] = crowned = ledger.ratchet(run, row, rs, cfg["noise_threshold"])
                ledger.append(run, row)
                budget = snapshot.BUDGET_K * snapshot.policy(cfg)[0]
                window = 2 * cfg["timeout"] + cfg["yardstick_timeout"]  # a grade, then its reading
                ledger.retain(run, rs, budget, window, cfg["reverify_topk"])
    finally:
        shutil.rmtree(tmp.parent, ignore_errors=True)
    return summary(row, crowned, ledger.best(run), why)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", help="the run dir")
    ap.add_argument("worker", help="the worker id: w01, w02, ... or w00_control")
    ap.add_argument("--again", action="store_true", help="grade even if this state was graded")
    a = ap.parse_args(argv)
    exit_on_signal()
    run = Path(a.run).resolve()
    meta = ledger.load_run(run)
    work = ledger.worker_dir(run, a.worker) / "work"
    if not work.is_dir():
        raise SystemExit(f"error: no workspace at {work}; create it with seed.py")
    device = ledger.seed_record(run, a.worker).get("device")
    print(json.dumps(grade_state(run, meta, a.worker, work, again=a.again, device=device)))


if __name__ == "__main__":
    main()
