"""The fleet-vs-control verdict: WIN, TIE or LOSS from paired draws."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Callable

from . import ledger, stats


def verdict(pairs: list, least: int, margin: float) -> dict:
    """WIN iff the per-draw differences' CI clears the control by the noise; LOSS if against."""
    prs = [(f, c) for f, c in pairs if stats.finite(f) and stats.finite(c)]
    n, diffs = len(prs), [f - c for f, c in prs]
    fmc = statistics.median(diffs) if diffs else None
    out: dict = {"verdict": "n/a", "fleet_minus_control": fmc, "ci95": None, "n_pairs": n}
    out.update(diffs=diffs, paired=True)
    out["fleet_median"] = statistics.median([f for f, _ in prs]) if prs else None
    out["control_median"] = statistics.median([c for _, c in prs]) if prs else None
    if n < least:  # too few pairs for a trustworthy CI: never a WIN
        out["verdict"] = "TIE" if n else "n/a"
        out["reason"] = f"only {n} valid draw(s) (< {least})" if n else "no valid draws"
        return out
    _, ci = stats.median_ci(diffs)
    out["ci95"] = ci
    noise = margin * abs(out["control_median"])
    if fmc is not None and fmc - ci > noise:
        out["verdict"] = "WIN"
    elif fmc is not None and fmc + ci < -noise:
        out["verdict"] = "LOSS"
    else:
        out["verdict"] = "TIE"
    return out


def na(reason: str) -> dict:
    return {
        "verdict": "n/a",
        "n_pairs": 0,
        "fleet_minus_control": None,
        "ci95": None,
        "reason": reason,
    }


def built_on_control(run: Path, rs: list[dict], worker: str) -> bool:
    """Whether the worker's lineage (seed, peers, cross-seeds, recursively) reaches the control."""
    owner: dict[str, str] = {}
    for r in rs:
        if ledger.real(r):
            owner.setdefault(r["hash"], r["worker"])
    seen, todo = set(), [worker]
    while todo:
        w = todo.pop()
        if w in seen:
            continue
        seen.add(w)
        rec = ledger.seed_record(run, w)
        held = [*(rec.get("peers") or []), *(rec.get("cross") or [])]
        for h in [*held, ledger.origin(rec)]:
            if owner.get(h) == ledger.CONTROL:
                return True
            if owner.get(h):
                todo.append(owner[h])
    return False


def draws(run: Path) -> dict:
    """Openers (fresh from the seed) and combiners (with peers) against the control's one draw."""
    fleet = [r for r in ledger.seed_records(run) if r.get("worker") != ledger.CONTROL]
    openers = sum(ledger.origin(r) == "seed" and not r.get("peers") for r in fleet)
    combiners = sum(bool(r.get("peers")) for r in fleet)
    n_control = int((ledger.worker_dir(run, ledger.CONTROL) / "work").is_dir())
    out = {"n_openers": openers, "n_combiners": combiners, "n_control": n_control}
    out["spawn_asymmetric"] = len(fleet) > n_control
    out["opener_asymmetric"] = openers > n_control
    return out


def contrast(
    run: Path,
    rs: list[dict],
    pick: dict | None,
    ctl: dict | None,
    n: int,
    grade: Callable,
    least: int,
    margin: float,
) -> dict:
    """The pick against the control's best; `grade(paths)` grades each path once, in one batch."""
    if not pick:
        return na("no fleet state to contrast against the control")
    if not ctl or ctl.get("worker") != ledger.CONTROL or not ctl.get("path"):
        return na("no landed control state to pair against")
    if pick["hash"] == ctl["hash"]:
        return na("the fleet's pick is the control's own state")
    if len({s for s in pick.get("sigs") or [] if s is not None}) >= 2:
        # fleet then control interleaved in one batch, so each draw's pair shares its round
        res = grade([p for _ in range(n) for p in (pick["path"], ctl["path"])])
        v = verdict([(f[0], c[0]) for f, c in zip(res[::2], res[1::2]) if f and c], least, margin)
    else:  # fixed inputs: pairing adds nothing, so contrast the pools already graded
        v = {**verdict(list(zip(pick["samples"], ctl["samples"])), least, margin), "paired": False}
    v.update(fleet=pick["worker"], built_on_control=built_on_control(run, rs, pick["worker"]))
    return {**v, **draws(run)}
