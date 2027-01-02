"""seed.py <run> <worker> [--from seed|crown|<hash>] [--peers h1,h2] [--device D]: set up a slot."""

from __future__ import annotations

import argparse
import math
import re
import shutil
import time
from pathlib import Path

from .core import devices, ledger, snapshot, stats, task


def source(run: Path, ref: str) -> tuple[Path, str]:
    """(tree, origin) for --from: the seed tree and 'seed', or a retained state and its hash."""
    if ref == "seed":
        return run / "trusted" / snapshot.SEED_TREE, "seed"
    h = ledger.best(run).get("hash") if ref == "crown" else ref
    if not h:
        raise SystemExit("error: no crown yet; seed from 'seed'")
    snap = snapshot.find(run / "trusted", h)
    return snap, snap.name


def warnings(run: Path, meta: dict, worker: str, hashes: list[str], live: bool) -> list[str]:
    if not hashes:
        return []
    rs, cfg = ledger.rows(run), task.config(Path(meta["task"]))
    noise, exact = ledger.noise(rs, cfg["noise_threshold"]), cfg["fidelity"].get("deterministic")
    base = ledger.best_state(rs, ledger.BASELINE)
    sm = ledger.samples(rs)
    out = [
        f"warning: {h} is neither confirmed (C) nor a provisional win (p) over the baseline"
        for h in hashes
        if base and not stats.standing(sm.get(h, []), base["samples"], noise, bool(exact))
    ]
    best, gone = ledger.best(run), ledger.retired(run) | {worker}
    crown = best.get("hash")
    on = [
        r
        for r in ledger.seed_records(run)
        if r.get("worker") not in gone
        and crown in {ledger.origin(r), *r.get("peers", []), *r.get("cross", [])}
    ]
    if crown in hashes and len(on) >= math.ceil(meta["pool"] / 2):
        out.append(f"warning: {len(on)} of {meta['pool']} writers already build on crown {crown}")
    if live:  # never onto the crown holder or a combiner, nor before a grade in flight lands
        grading = {w for _, w, alive in snapshot.copies(run / "trusted") if alive}
        flags = {
            "holds the crown": best.get("worker") == worker,
            "is a combiner": bool(ledger.seed_record(run, worker).get("peers")),
            "has a grade in flight": worker in grading,
        }
        out += [f"warning: {worker} {flag}" for flag, hit in flags.items() if hit]
    return out


def refuse(a: argparse.Namespace, work: Path, peers: list[str]) -> None:
    if a.worker != ledger.CONTROL and not re.fullmatch(ledger.WRITER, a.worker):
        raise SystemExit(
            f"error: {a.worker!r} is not a worker id; use w01, w02, ... or {ledger.CONTROL}"
        )
    if a.worker == ledger.CONTROL and (peers or (a.src or "seed") != "seed"):
        raise SystemExit("error: the bare control starts from the seed tree and takes no peers")
    if work.exists() and (a.src or not (peers or a.device)):
        raise SystemExit(f"error: {work} exists; pick a new id (or pass only --peers or --device)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("worker")
    ap.add_argument("--from", dest="src", help="seed (default), crown, or a state hash")
    ap.add_argument(
        "--peers",
        default="",
        help="comma-separated state hashes: a new worker's combine inputs; on a live writer, one "
        "is a cross-seed or deepen and two or more make it a combiner",
    )
    ap.add_argument("--device", help="the slot's device id(s) from run.json: recorded, pin printed")
    a = ap.parse_args(argv)
    run = Path(a.run).resolve()
    meta = ledger.load_run(run)
    wdir = ledger.worker_dir(run, a.worker)
    work, peers = wdir / "work", [p.strip() for p in a.peers.split(",") if p.strip()]
    refuse(a, work, peers)
    env, cpus = devices.pin(meta["devices"], a.device)  # refuses an unknown device
    snaps = [snapshot.find(run / "trusted", p) for p in peers]  # all found, or nothing made
    created, crown = not work.exists(), ledger.best(run).get("hash")
    control = ledger.states(ledger.rows(run), lambda w: w == ledger.CONTROL)[:1]
    deepens = {crown, *(s["hash"] for s in control)}
    tree, src = source(run, a.src or "seed") if created else (work, "seed")
    built_on = [h for h in (src, *(snap.name for snap in snaps)) if h != "seed"]
    lines = warnings(run, meta, a.worker, built_on, not created)
    record = ledger.seed_record(run, a.worker)
    if created:
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(tree, work, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
        record = {"worker": a.worker, "from": src, "ts": time.time(), "peers": []}
        shown = f"crown {src}" if src == crown else src
        lines.append(f"seeded {a.worker} from {shown} -> {work}")
    # Peers at creation, or two or more at once, make a combiner; one later is a cross-seed.
    key = "peers" if created or len(snaps) > 1 else "cross"
    for snap in snaps:
        dest = wdir / "peers" / snap.name
        if not dest.exists():
            shutil.copytree(snap, dest, symlinks=True)
        record[key] = sorted(set(record.get(key, [])) | {snap.name})
        move = "cross-seed" if key == "cross" else "combine"
        if key == "cross" and snap.name in deepens:  # a deepen: status.py judges it from here
            record["deepen"], move = {"hash": snap.name, "ts": time.time()}, "deepen"
        lines.append(f"{move} {snap.name} -> {dest}")
    if a.device:  # grade.py pins to it, status.py shows it, a resumed lead re-spawns on it
        record["device"] = a.device
        pin = [f"{k}={v}" for k, v in env.items()]
        pin += [f"taskset -c {devices.cpu_list(cpus)}"] if cpus else []
        lines.append(f"pin: {' '.join(pin) or 'none'}")
    (run / "trusted" / "seeds").mkdir(parents=True, exist_ok=True)
    ledger.write_json(run / "trusted" / "seeds" / f"{a.worker}.json", record)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
