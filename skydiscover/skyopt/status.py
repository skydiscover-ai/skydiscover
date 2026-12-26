"""status.py <run>: the lead's digest: time, triggers, steers, crown, writers, control, regions."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import statistics
import time
from pathlib import Path

from . import fidelity, finalize
from .core import instrument, ledger, lenses, snapshot, stats, task, triggers
from .core.triggers import best_median, case_rows

RESIST_GRADES = 4  # gainless grades by a region's writers before its rank decays
FAT, PHANTOM = 0.25, 0.01  # region shares: an unstaffed FAT region calls the analyst
REGIONS_SHOWN = 8
HEALTH_S = 3600  # the devices line counts the last hour's grades: a faulted device fails fast
SESSION = "CLAUDE_CODE_SESSION_ID"  # the harness session that runs status.py leads the run
PID = "CLAUDE_PID"  # its process: keepalive.sh starts no other lead while it runs
HEADER = (
    *("worker", "last", "ago", "best", "n", "if", "flat", "fidelity", "stage", "family"),
    *("region", "target", "SPDC", "notes", "sig", "ask"),
)
ROW = "%-15s %-8s %-5s %-8s %3s %2s %-9s %-19s %-6s %-12s %-16s %-20s %-4s %-5s %-5s %s"


def age(path: Path, now: float) -> str:
    try:
        return ledger.duration(now - path.stat().st_mtime)
    except OSError:
        return "-"


def fmt(x) -> str:
    return f"{x:.4f}" if isinstance(x, (int, float)) else "-"


def workers(run: Path) -> list[str]:
    ids = sorted(p.name for p in (run / "workers").glob("*") if (p / "work").is_dir())
    control = (ledger.worker_dir(run, ledger.CONTROL) / "work").is_dir()
    return ids + ([ledger.CONTROL] if control else [])


def clip(sig: dict, key: str, n: int) -> str:
    return str(sig.get(key) or "-").replace("\n", " ")[:n]


def since_best(rs: list[dict], w: str) -> tuple[int, float] | None:
    """(w's own grades since its best state first landed, when it landed)."""
    mine = ledger.real_rows(rs, w)
    top = ledger.states(mine)[:1]
    if not top:
        return None
    i = next(i for i, r in enumerate(mine) if r["hash"] == top[0]["hash"])
    return len(mine) - 1 - i, mine[i]["ts"]


def row_for(
    run: Path,
    rs: list[dict],
    w: str,
    fid: dict,
    *,
    now: float,
    inflight: list[str],
    held: set[str],
    win: str,
) -> str:
    mine = [r for r in rs if r.get("worker") == w and not r.get("cached")]
    last = mine[-1] if mine else {}
    shown = fmt(last.get("score")) if last.get("ok") else ("fail" if last else "-")
    ago = ledger.duration(now - last["ts"]) if last else "-"
    trust = (fid.get(w) or {}).get("trust") or "-"
    wdir, sig, sb = ledger.worker_dir(run, w), ledger.worker_signal(run, w), since_best(rs, w)
    flat = f"{sb[0]}g/{ledger.duration(now - sb[1])}" if sb else "-"
    marks = {"S": sig.get("structural"), "P": w in held, "D": sig.get("done")}
    flags = "".join(k for k, on in marks.items() if on) + win
    dev = ledger.seed_record(run, w).get("device")
    name = f"{w}@{dev}" if dev else w
    cells = (name, shown, ago, fmt(best_median(rs, w)), len(mine), inflight.count(w), flat, trust)
    widths = (("stage", 6), ("family", 12), ("region", 16), ("target", 20))
    signal_cells = (clip(sig, k, n) for k, n in widths)
    ages = (age(wdir / "notes.md", now), age(wdir / "signal.json", now))
    return ROW % (*cells, *signal_cells, flags or "-", *ages, clip(sig, "ask", 40))


def case_medians(rs: list[dict], keep) -> dict[str, float]:
    by: dict[str, list[float]] = {}
    for r, c in case_rows(rs):
        if keep(r):
            by.setdefault(c["case"], []).append(c["value"])
    return {k: statistics.median(v) for k, v in by.items()}


def remaining(
    shares: dict[str, float],
    keys: set[str],
    rs: list[dict],
    crown: dict,
    declared: dict,
    noise: float,
) -> dict[str, float]:
    """Shares of what the crown left, where a region names a graded case."""
    cur = case_medians(rs, lambda r: r["hash"] == crown.get("hash"))
    base = case_medians(rs, lambda r: r["worker"] == ledger.BASELINE)
    cases = {k for k in keys if cur.get(k, 0.0) > 0 and base.get(k, 0.0) > 0}
    if not cases:
        return shares
    agg = lenses.declared_name(declared) or ""
    if agg.startswith("geomean") and not declared.get("weight_field"):
        # one ceiling for every case: assumes they share one scale (speedups)
        top = max(c["value"] for r, c in case_rows(rs) if r["worker"] != ledger.CONTROL)
        least = math.log1p(stats.noise_floor(noise))  # even the top case has its noise left
        left = {k: max(math.log(top / cur[k]), least) for k in cases}
        whole = 1.0  # the cases split 1.0; other regions keep their cost shares
    else:  # a weight over the crown's speedup on its case
        left = {k: v * base[k] / cur[k] if k in cases else v for k, v in shares.items()}
        whole = sum(shares.values())
    total = sum(left.values())
    return {**shares, **{k: whole * v / total for k, v in left.items()}} if total > 0 else shares


def gainless(rs: list[dict], noise: float) -> dict[str, int]:
    """Per case, grades by writers on its region since its value last rose beyond noise."""
    best: dict[str, float] = {}
    n: dict[str, int] = {}
    for r, c in case_rows(rs):
        if r["worker"] == ledger.CONTROL:
            continue
        case, v = c["case"], c["value"]
        if case not in best or v > best[case] + noise * abs(best[case]):
            best[case], n[case] = v, 0
        elif instrument.mentioned(case, str(r.get("region") or "")):
            n[case] += 1
    return n


def regions(
    run: Path, task_dir: Path, ids: list[str], rs: list[dict], crown: dict, cfg: dict, noise: float
) -> list[tuple[str, float | None, list[str], int]]:
    """(region, share, live writers on it, gainless grades), by share ranked down as it resists."""
    task_regions = task.regions(task_dir)
    profiles = sorted((run / "workers").glob("*/profile.json"))  # retired writers' costs count
    got: dict[str, list[float]] = {}
    for m in [task_regions, *map(ledger.read_json, profiles)]:
        shares = {str(k): float(v) for k, v in m.items() if stats.finite(v) and v > 0}
        scale = max(1.0, sum(shares.values()))  # percentages or raw costs become shares
        for k, v in shares.items():
            # declared regions are the task's only regions
            if not task_regions or k in task_regions:
                got.setdefault(k, []).append(v / scale)
    live = {w: ledger.worker_signal(run, w) for w in ledger.live(run, ids)}
    on = {w: f"{s.get('region') or ''} {s.get('target') or ''}" for w, s in live.items()}

    def staff(k: str) -> list[str]:
        return [w for w, t in on.items() if instrument.mentioned(k, t)]

    median = {k: statistics.median(v) for k, v in got.items()}
    keys = set(task_regions) | set(median)
    left = remaining(median, keys, rs, crown, cfg["fidelity"], noise)
    stalled = gainless(rs, noise)
    decayed = {k: v / (1 + max(0, stalled.get(k, 0) - RESIST_GRADES)) for k, v in left.items()}
    order = sorted(left, key=lambda k: -decayed[k])
    shown = [
        (k, left[k], staff(k), stalled.get(k, 0))
        for k in order
        if left[k] >= PHANTOM or k in task_regions
    ]
    return shown + [(k, None, staff(k), 0) for k in task_regions if k not in left]


def fat(regs: list[tuple], now: float, wind: float) -> list[tuple[str, float]]:
    """Unstaffed regions of a FAT share that do not resist yet; none once the writers wind down."""
    if now >= wind:
        return []
    return [(k, v) for k, v, on, n in regs if (v or 0) >= FAT and not on and n <= RESIST_GRADES]


def lead_lives(lead: dict) -> bool:
    try:
        return b"claude" in Path(f"/proc/{int(lead['pid'])}/cmdline").read_bytes()
    except (KeyError, OSError, TypeError, ValueError):
        return False


def device_health(rs: list[dict], now: float) -> str:
    tally: dict[str, list[int]] = {}
    for r in rs:
        if not r.get("cached") and now - r["ts"] < HEALTH_S:
            t = tally.setdefault(str(r.get("device") or "all"), [0, 0])
            t[0] += not r.get("ok")
            t[1] += 1
    cells = "  ".join(f"{d} {bad}/{n} failed" for d, (bad, n) in sorted(tally.items()))
    return f"devices  {cells or 'no grade in the last hour'}"


def disk(run: Path, rs: list[dict]) -> str:
    free, big = shutil.disk_usage(run).free, max((r.get("bytes") or 0 for r in rs), default=0)
    low = "  LOW: a full disk fails every grade" if free < snapshot.BUDGET_K * big else ""
    return f"disk     {free / 2**30:.1f} GiB free{low}"


def lease_line(run: Path, now: float) -> str:
    held = [
        f"pid {r['pid']} on {r['device']} for {ledger.duration(now - r['since'])}: "
        f"{r['command'][:60]}"
        for r in ledger.leases(run)
    ]
    return f"leases   {'; '.join(held) or 'none'}"


def claim(run: Path) -> dict:
    """lead.json, after refusing a second lead while the first one runs."""
    lead, me = ledger.read_json(run / "trusted" / "lead.json"), os.environ.get(PID)
    if me and str(lead.get("pid")) != me and lead_lives(lead):
        raise SystemExit(
            f"error: session {lead.get('session')} (pid {lead['pid']}) still leads this run: stand "
            "down (spawn and message no one) and end this session; to take over, end it first"
        )
    return lead


def collect(run: Path, meta: dict, cfg: dict, rs: list[dict], now: float, wind: float) -> dict:
    """The fired triggers, and what the digest shows beside them: held, in flight, regions, dead."""
    exact = bool(cfg["fidelity"].get("deterministic"))  # a re-grade repeats the grade
    crown, fid = ledger.best(run), fidelity.verdicts(run)
    noise, pool = ledger.noise(rs, cfg["noise_threshold"]), meta["pool"]
    depth = finalize.queue_depth(meta, rs)
    every, gone = workers(run), ledger.retired(run)
    ids = [w for w in every if w not in gone]  # a retired slot staffs nothing and gets no row
    held, protection_line, over_cap = triggers.protection(run, rs, ids, pool, noise)
    inflight = [w for _, w, alive in snapshot.copies(run / "trusted") if alive]
    regs = regions(run, Path(meta["task"]), ids, rs, crown, cfg, noise)
    won = triggers.wins(run, rs, every, fid, noise, exact)
    kept = triggers.disjoint(run, won)
    spared = {ledger.CONTROL, str(crown.get("worker")), *held}
    busy = spared | set(inflight)
    found = [
        triggers.plateau(rs, now),
        triggers.per_case_regression(rs, crown, cfg["fidelity"], noise),
        triggers.convergence(run, rs, ids),
        triggers.combine_starved(run, rs, every, kept),
        over_cap,
        triggers.cross_seed(run, rs, ids, held, won),
        triggers.control_leads(rs, crown, noise),
        triggers.few_families(run, rs, ids, spared, triggers.family_floor(pool)),
        triggers.frozen_fleet(run, rs, ids, busy, pool, kept, now, depth),
        *(f"unstaffed fat region: {k} (share {v:.2f})" for k, v in fat(regs, now, wind)),
    ]
    dead = triggers.dead_slots(run, rs, ids)
    fired = [*dead.values(), *(t for t in found if t)]
    fired += triggers.combine_without_lift(run, rs, ids, noise)
    fired += triggers.retirees(run, rs, ids, busy, noise=noise, now=now, exact=exact, depth=depth)
    fired += triggers.deepen_flopped(run, rs, ids, noise)
    fired += triggers.fidelity_flags({w: f for w, f in fid.items() if w not in gone})
    out: dict = {"fired": fired, "held": held, "inflight": inflight, "regs": regs, "dead": dead}
    out.update(protection=protection_line, crown=crown, fid=fid, noise=noise, exact=exact)
    return {**out, "every": every, "gone": gone, "ids": ids}


def show(run: Path, meta: dict, rs: list[dict], v: dict, fresh: dict, end: str, now: float) -> None:
    """Print the digest: what to act on first, then the crown, the floor, writers, and regions."""
    crown, exact, ids, dead = v["crown"], v["exact"], v["ids"], v["dead"]
    inflight, noise = v["inflight"], v["noise"]
    left = meta["deadline"] - now
    print(f"run      {run}  ({meta['slug']}, grades: {sum(not r.get('cached') for r in rs)})")
    clock = f"{ledger.duration(left)} left" if left > 0 else f"over by {ledger.duration(-left)}"
    print(f"time     now {time.strftime('%H:%M', time.localtime(now))}; {clock}")
    undone = " ".join(ledger.live(run, ids))
    slots = f"writers not done: {undone or 'none'}; dead slots: {' '.join(dead) or 'none'}"
    print(f"endgame  {end}; {slots}")
    print("\ntriggers" + ("" if v["fired"] else "  none"))  # what to act on comes first
    for t in v["fired"]:
        print(f"- {t}")
    for w, f in sorted(fresh.items()):
        print(f"fidelity {fidelity.summary(w, f)}")
    once = len(crown.get("samples") or []) == 1 and not exact
    one = "  (one grade: its owner re-grades it with --again)" if once else ""
    cw, ch = crown.get("worker", "-"), crown.get("hash", "-")
    print(f"\ncrown    {fmt(crown.get('median'))}  {cw}  {ch}{one}")
    base, control = best_median(rs, ledger.BASELINE), best_median(rs, ledger.CONTROL)
    print(f"floor    baseline {fmt(base)}  control {fmt(control)}")
    print(f"queue    {len(inflight)} grade(s) in flight")
    print(lease_line(run, now))
    print(device_health(rs, now))
    print(disk(run, rs))
    print(v["protection"])
    print("\n" + ROW % HEADER)
    bs = (ledger.best_state(rs, ledger.BASELINE) or {}).get("samples") or []
    for w in ids:
        s = ledger.best_state(rs, w)
        win = stats.standing(s["samples"], bs, noise, exact) if s else ""
        print(row_for(run, rs, w, v["fid"], now=now, inflight=inflight, held=v["held"], win=win))
    print(f"retired  {' '.join(sorted(v['gone'] & set(v['every']))) or '-'}")
    print()
    for k, share, on, n in v["regs"][:REGIONS_SHOWN]:
        cost = "unprofiled" if share is None else f"{share:.2f}"
        cost += f", resisting ({n} gainless grades)" if n > RESIST_GRADES else ""
        print(f"region   {k}  share {cost}  staffed_by {', '.join(on) or 'UNSTAFFED'}")
    if not v["regs"]:
        print("region   none yet: the task declares no regions and no writer wrote profile.json")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    a = ap.parse_args(argv)
    run, now = Path(a.run).resolve(), time.time()
    lead = claim(run)
    meta, rs = ledger.load_run(run), ledger.rows(run)
    cfg = task.config(Path(meta["task"]))
    fresh = fidelity.refresh(run, meta, cfg)
    end, wind = finalize.endgame(run, meta, cfg, rs, now)
    me = os.environ.get(PID)
    if me:  # the lead's heartbeat, which keepalive.sh and loop_guard.py read
        sid = os.environ.get(SESSION) or lead.get("session")
        beat = {"ts": now, "session": sid, "pid": me, "wind": wind}
        ledger.write_json(run / "trusted" / "lead.json", beat)
    show(run, meta, rs, collect(run, meta, cfg, rs, now, wind), fresh, end, now)


if __name__ == "__main__":
    main()
