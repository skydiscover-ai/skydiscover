"""status.py's fleet triggers: each names one move for the lead, read from the run's record."""

from __future__ import annotations

import contextlib
import functools
import math
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Iterator

from . import ledger, lenses, snapshot, stats, task

PLATEAU_GRADES = 10  # fleet grades without a crown before stuck, until crown gaps give a bar
PLATEAU_MULT = 2.0  # stuck once flat for this many median gaps between crowns
FOLD_GRADES = 3  # grades per folded parent before a combiner shows "no lift" (combine.md)
CLIMB_GRADES = 5  # a protected writer's latest grades whose rise renews its window
ZERO_WORK_S = 6000  # no confirmed win this long after its spawn: a retire candidate
COLLAPSE_GRADES = 6  # a writer whose latest grades all sit at the baseline has collapsed
DEEPEN_GRADES = 4  # grades a deepen writer gets to beat the state it adopted
RECLAIM_S, RECLAIM_MAX = 900, 8  # frozen-fleet retires: 15 minutes after a spawn, 8 per run
WAIT_GRADES = 3  # slow grades stretch ZERO_WORK_S and RECLAIM_S to this many grades per writer
CASE_MIN_SAMPLES = 2  # per-case samples each side before a regression counts
PROTECT_CAP = 2 / 3  # the share of the pool that may hold protection at once


def family(run: Path, w: str) -> str:
    return str(ledger.worker_signal(run, w).get("family") or "").strip().lower()


def peers(run: Path, w: str, cross: bool = False) -> list[str]:
    rec = ledger.seed_record(run, w)
    return (rec.get("peers") or []) + ((rec.get("cross") or []) if cross else [])


def best_median(rs: list[dict], w: str) -> float | None:
    s = ledger.best_state(rs, w)
    return statistics.median(s["samples"]) if s else None


def patience(rs: list[dict], floor: float, depth: int) -> float:
    """floor, or WAIT_GRADES grades per writer when `depth` writers share each device lane."""
    return max(floor, WAIT_GRADES * depth * ledger.grade_seconds(rs))


def fleet_rows(rs: list[dict]) -> list[dict]:
    return [
        r for r in rs if ledger.real(r) and r["worker"] not in (ledger.CONTROL, ledger.BASELINE)
    ]


def case_rows(rs: list[dict]) -> Iterator[tuple[dict, dict]]:
    """(row, case) for each named per-case row with a finite value of a real grade."""
    for r in rs:
        if ledger.real(r):
            for c in ledger.cases(ledger.detail(r).get("per_case")):
                yield r, c


def bar(fleet: list[dict]) -> tuple[float, list[int]]:
    """(the stuck bar in fleet grades: twice the median gap between crowns, the crown marks)."""
    marks = [i for i, r in enumerate(fleet) if r.get("crowned")]
    gaps = [b - a for a, b in zip(marks, marks[1:])]
    return (PLATEAU_MULT * statistics.median(gaps) if gaps else PLATEAU_GRADES), marks


def plateau(rs: list[dict], now: float) -> str | None:
    fleet = fleet_rows(rs)
    lim, marks = bar(fleet)
    flat = len(fleet) - (marks[-1] + 1 if marks else 0)
    if flat <= lim:
        return None
    since = ledger.duration(now - fleet[marks[-1]]["ts"]) if marks else "the start"
    return f"plateau: no new crown in {flat} fleet grades (bar {lim:g}), since {since}"


def per_case_regression(rs: list[dict], crown: dict, declared: dict, noise: float) -> str | None:
    """The crown state's costliest case another state beats on median beyond the noise."""
    wf = declared.get("weight_field")
    by: dict[str, dict[str, list[float]]] = {}  # case -> state -> values
    weight: dict[str, float] = {}
    owner: dict[str, str] = {}
    for r, c in case_rows(fleet_rows(rs)):
        owner.setdefault(r["hash"], r["worker"])
        by.setdefault(c["case"], {}).setdefault(r["hash"], []).append(c["value"])
        if wf and stats.finite(c.get(wf)) and c[wf] > 0:
            weight[c["case"]] = float(c[wf])
    ch, worst = str(crown.get("hash")), None
    for case, held in by.items():
        mine = held.get(ch) or []
        others = [
            (statistics.median(v), h)
            for h, v in held.items()
            if h != ch and len(v) >= CASE_MIN_SAMPLES
        ]
        w = weight.get(case) if wf else 1.0
        if len(mine) < CASE_MIN_SAMPLES or not others or w is None:
            continue
        crown_med = statistics.median(mine)
        best_med, h = max(others)
        gap = (best_med - crown_med) * w
        if best_med > crown_med + 2 * noise * abs(crown_med) and (worst is None or gap > worst[0]):
            worst = (gap, case, crown_med, best_med, h)
    if worst is None:
        return None
    _, case, cv, fb, h = worst
    return (
        f"per-case regression: crown {ch} trails on {case} ({cv:.4g} vs {fb:.4g} on {owner[h]} {h})"
    )


@functools.cache
def edits(run: Path, h: str) -> dict | None:
    """File -> seed line spans state h changed (None: link or binary); None once h is evicted."""
    trusted = run / "trusted"
    path = snapshot.retained(trusted, h)
    if path is None:
        return None
    cfg = task.config(Path(ledger.load_run(run)["task"]))
    return snapshot.spans(trusted / snapshot.SEED_TREE, path, cfg)


def best_edits(run: Path, rs: list[dict], w: str) -> dict | None:
    s = ledger.best_state(rs, w)
    return edits(run, s["hash"]) if s else {}


def clash(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Whether two seed-line spans collide; an insert (i1 == i2) only inside a span or at one."""
    (a1, a2), (b1, b2) = a, b
    if a1 == a2 and b1 == b2:
        return a1 == b1
    if a1 == a2 or b1 == b2:
        return b1 < a1 < b2 or a1 < b1 < a2
    return a1 < b2 and b1 < a2


def overlap(x: dict, y: dict) -> bool:
    """Whether two states' edits touch a common seed line; edits of one binary file always do."""
    return any(
        x[f] is None or y[f] is None or any(clash(a, b) for a in x[f] for b in y[f])
        for f in x.keys() & y.keys()
    )


def convergence(run: Path, rs: list[dict], ids: list[str]) -> str | None:
    live = ledger.live(run, ids)
    on = [(w, family(run, w), e) for w in live if (e := best_edits(run, rs, w)) is not None]
    hits = [
        f"{a}, {b} on {fa}"
        for i, (a, fa, ea) in enumerate(on)
        for b, fb, eb in on[i + 1 :]
        if fa and fa == fb and overlap(ea, eb)
    ]
    return "convergence: " + "; ".join(hits) if hits else None


def combine_without_lift(run: Path, rs: list[dict], ids: list[str], noise: float) -> list[str]:
    out, sm = [], ledger.samples(rs)
    for w in ids:
        rec = ledger.seed_record(run, w)
        if not rec.get("peers"):
            continue
        parents = {*rec["peers"], ledger.origin(rec)} - {"seed"}
        top = max((statistics.median(sm[h]) for h in parents if sm.get(h)), default=None)
        n = len(ledger.real_rows(rs, w))
        b = best_median(rs, w)
        if top is None or b is None or n < (len(parents) - 1) * FOLD_GRADES + 1:
            continue
        if b <= top + noise * abs(top):
            out.append(f"combine without lift: {w} best {b:.4f} vs best parent {top:.4f}")
    return out


def merged(run: Path, rs: list[dict], w: str) -> set[str]:
    """The states w's work holds: its seed, its peers and cross-seeds, and every state it graded."""
    src = ledger.origin(ledger.seed_record(run, w))
    seed = {r["hash"] for r in rs if r.get("worker") == ledger.BASELINE} if src == "seed" else {src}
    own = {str(r.get("hash")) for r in rs if r.get("worker") == w}
    return seed | set(peers(run, w, cross=True)) | own


def wins(
    run: Path, rs: list[dict], every: list[str], fid: dict, noise: float, exact: bool
) -> list[tuple[str, dict, str]]:
    """(worker, best state, C or p) per win over the baseline still on disk, best first."""
    base, out = ledger.best_state(rs, ledger.BASELINE), []
    if not base:
        return []
    for w in every:
        s, f = ledger.best_state(rs, w), fid.get(w) or {}
        if not s or f.get("verdict") == lenses.BAD or f.get("climb") == lenses.MIRAGE:
            continue
        mark = stats.standing(s["samples"], base["samples"], noise, exact)
        if mark and snapshot.retained(run / "trusted", s["hash"]):
            out.append((w, s, mark))
    return sorted(out, key=lambda o: -statistics.median(o[1]["samples"]))


def disjoint(run: Path, won: list[tuple[str, dict, str]]) -> list[tuple[str, dict]]:
    """The strongest win per family, cut to the wins whose edits share no seed line."""
    per: dict[str, tuple[str, dict]] = {}
    for w, s, _ in won:
        per.setdefault(family(run, w) or w, (w, s))
    kept: list[tuple[str, dict]] = []
    kept_edits: list[dict] = []
    for w, s in per.values():
        e = edits(run, s["hash"])
        if e and not any(overlap(e, k) for k in kept_edits):
            kept.append((w, s))
            kept_edits.append(e)
    return kept


def combine_starved(
    run: Path, rs: list[dict], every: list[str], kept: list[tuple[str, dict]]
) -> str | None:
    """Disjoint wins that no combiner seeded since the newest, and no one work, holds yet."""
    hs = [s["hash"] for _, s in kept]
    if len(hs) < 2 or any(set(hs) <= merged(run, rs, w) for w in every):
        return None
    newest = max(min(r["ts"] for r in rs if r.get("hash") == h and ledger.real(r)) for h in hs)
    if any(r.get("peers") and r.get("ts", 0) >= newest for r in ledger.seed_records(run)):
        return None
    names = ", ".join(sorted(w for w, _ in kept))
    cmd = f"<python> -m skydiscover.skyopt.seed <run> <id> --from {hs[0]} --peers "
    return f"combine starved: disjoint wins ({names}): {cmd}{','.join(hs[1:])}"


def cross_seed(
    run: Path, rs: list[dict], ids: list[str], held: set[str], won: list[tuple[str, dict, str]]
) -> str | None:
    """The strongest C win and the free writers that lack it and edit other seed lines."""
    crowner = ledger.best(run).get("worker")
    free = [w for w in ledger.live(run, ids) if w not in {crowner, *held} and not peers(run, w)]
    for w, s, mark in won:
        e = edits(run, s["hash"]) if mark == "C" else None
        if e is None:
            continue
        to = [r for r in free if r != w and s["hash"] not in merged(run, rs, r)]
        to = [r for r in to if (b := best_edits(run, rs, r)) is not None and not overlap(e, b)]
        if to:
            med, n = statistics.median(s["samples"]), len(s["samples"])
            return f"cross-seed: {s['hash']} ({w} {med:.4g}, n={n}) to one of {', '.join(to)}"
    return None


def control_leads(rs: list[dict], crown: dict, noise: float) -> str | None:
    s, cs = ledger.best_state(rs, ledger.CONTROL), crown.get("samples") or []
    if not s or not cs:
        return None
    med = statistics.median(s["samples"])
    if not stats.promotes(med, s["samples"], crown["median"], cs, 0.0, noise):
        return None
    return f"control leads: {s['hash']} {med:.4g} vs crown {crown['median']:.4g}"


def fidelity_flags(fid: dict) -> list[str]:
    """A full-confidence BAD calls the analyst; the mirage guard calls the critic."""
    out = []
    for w, f in sorted(fid.items()):
        if f.get("verdict") == lenses.BAD and f.get("confidence") == "full":
            out.append(f"lying yardstick: {w} ({str(f.get('reason'))[:80]})")
        if f.get("critic"):
            out.append(f"critic: {w} mirage guard (yardstick accepting, noise unmeasured)")
    return out


def dead_slots(run: Path, rs: list[dict], ids: list[str]) -> dict[str, str]:
    """Slot -> trigger, per slot loop_guard let go early, ungraded since; done writers aside."""
    out = {}
    for w in ids:
        mark = run / "trusted" / "stops" / f"{w}.released"
        if not mark.exists() or (w != ledger.CONTROL and ledger.worker_signal(run, w).get("done")):
            continue
        at = mark.stat().st_mtime
        if any(r["ts"] > at for r in rs if r.get("worker") == w):
            continue
        hhmm = time.strftime("%H:%M", time.localtime(at))
        out[w] = f"dead slot: {w} stopped at {hhmm}, before its end; resume it with SendMessage"
    return out


def rise(ys: list[float]) -> float:
    """The least-squares rise across ys: slope times span."""
    if len(ys) < 2:
        return 0.0
    return statistics.linear_regression(range(len(ys)), ys).slope * (len(ys) - 1)


def window_start(run: Path, rs: list[dict], w: str, noise: float) -> float:
    """When w's protection window last opened: spawn, a `protected:` brief, gain, dip, or climb."""
    start = float(ledger.seed_record(run, w).get("ts") or 0.0)
    brief = ledger.worker_dir(run, w) / "brief.md"
    with contextlib.suppress(OSError):
        if re.search(r"^protected:", brief.read_text(errors="replace"), re.M):
            start = max(start, brief.stat().st_mtime)
    opened, low = start, False
    top: float | None = None  # its running best
    ys: list[float] = []  # its latest grades since start or its valley's first grade
    for r in rs:
        if r.get("worker") != w or not ledger.real(r):
            continue
        y = float(r["score"])
        dip = top is not None and y < top - noise * abs(top)
        if r["ts"] > start:
            ys = [y] if dip and not low else [*ys, y][-CLIMB_GRADES:]
            gain = top is None or y > top + noise * abs(top)
            if gain or (dip and not low) or rise(ys) > noise * abs(statistics.mean(ys)):
                opened = r["ts"]
        top, low = (y if top is None else max(top, y)), dip
    return opened


def in_valley(run: Path, rs: list[dict], w: str, noise: float) -> bool:
    """Whether w's latest grade sits more than noise below the best state its work holds."""
    mine = ledger.real_rows(rs, w)
    sm = ledger.samples(rs)
    held = [statistics.median(sm[h]) for h in merged(run, rs, w) if h in sm]
    return bool(mine and held) and mine[-1]["score"] < max(held) - noise * abs(max(held))


def protection(
    run: Path, rs: list[dict], ids: list[str], pool: int, noise: float
) -> tuple[set[str], str, str | None]:
    """(protected writers, the digest line, the cap trigger): a grant, or the flag in a valley."""
    grants = {w: why is not None for w, why in ledger.decided(run, "protect").items()}
    fleet = fleet_rows(rs)
    lim, flat = bar(fleet)[0], {}
    for w in ledger.live(run, ids):
        if w in grants:  # a logged protect/unprotect overrides the valley flag
            protected = grants[w]
        else:
            structural = ledger.worker_signal(run, w).get("structural")
            protected = bool(structural) and in_valley(run, rs, w, noise)
        if protected:
            start = window_start(run, rs, w, noise)
            flat[w] = sum(r["ts"] > start for r in fleet)
    held = {w for w, n in flat.items() if n < lim}
    notes = ", ".join(f"{w} {n}" + (" lapsed" if n >= lim else "") for w, n in flat.items())
    line = f"protected {len(held)}/{pool}"
    line += f"; flat fleet grades, lapse at {lim:g}: {notes}" if notes else ""
    cap = max(1, int(PROTECT_CAP * pool))
    if len(held) <= cap:
        return held, line, None
    w = max(sorted(held), key=lambda w: flat[w])
    return held, line, f"protection over the cap: {len(held)} of {pool} (cap {cap}): unprotect {w}"


def lifted(mine: list[dict], noise: float) -> str | None:
    """A case the last of these grades lifted beyond twice the noise over the others' best on it."""
    top: dict[str, float] = {}
    for _, c in case_rows(mine[:-1]):
        top[c["case"]] = max(c["value"], top.get(c["case"], c["value"]))
    for _, c in case_rows(mine[-1:]):
        best = top.get(c["case"])
        if best is not None and c["value"] > best + 2 * noise * abs(best):
            return c["case"]
    return None


def retirees(
    run: Path,
    rs: list[dict],
    ids: list[str],
    spared: set[str],
    *,
    noise: float,
    now: float,
    exact: bool,
    depth: int,
) -> list[str]:
    """Writers to retire, or to confirm first: no confirmed gain, or grades stuck at baseline."""
    base, fleet = ledger.best_state(rs, ledger.BASELINE), [
        float(r["score"]) for r in fleet_rows(rs)
    ]
    if not base or not fleet:
        return []
    bs, sm, out = base["samples"], ledger.samples(rs), []
    bm, top, zero_work = statistics.median(bs), max(fleet), patience(rs, ZERO_WORK_S, depth)
    at = bm + 2 * noise * abs(bm)  # a grade at or below it sits at the baseline
    for w in ledger.live(run, ids):
        if w in spared or peers(run, w):
            continue
        s = ledger.best_state(rs, w)
        if s and stats.standing(s["samples"], bs, noise, exact) == "C":
            continue
        mine = ledger.real_rows(rs, w)
        ys = [r["score"] for r in mine]
        leads = bool(ys) and top > bm and max(ys) >= top - noise * abs(top)  # the run's best
        rising = len(ys) >= 2 and min(ys[-2:]) > at
        lows = Counter(r["hash"] for r in mine if r["score"] <= at)
        why = ""
        if not leads and len(ys) >= COLLAPSE_GRADES and max(ys[-COLLAPSE_GRADES:]) <= at:
            why = f"its last {COLLAPSE_GRADES} grades sit at the baseline"
        elif not leads and not rising and max(lows.values(), default=0) >= 2:
            why = "one state graded twice at the baseline"
        elif not rising and now - float(ledger.seed_record(run, w).get("ts", now)) >= zero_work:
            peak = max(mine, key=lambda r: r["score"], default=None)
            if peak and peak["score"] > at and len(sm[peak["hash"]]) < 2:
                out.append(f"confirm first: {w} (re-grade {peak['hash']} with --again)")
                continue
            why = f"no confirmed gain {zero_work / 60:.0f} minutes after its spawn"
        case = lifted(mine, noise) if why and not exact else None
        if case:  # per-case progress: confirm it before retiring the writer
            again = f"re-grade {mine[-1]['hash']} with --again"
            out.append(f"confirm first: {w} (its last grade lifted {case}; {again})")
        elif why:
            out.append(f"retire candidate: {w} ({why})")
    return out


def deepen_flopped(run: Path, rs: list[dict], ids: list[str], noise: float) -> list[str]:
    out, sm = [], ledger.samples(rs)
    for w in ids:
        d = ledger.seed_record(run, w).get("deepen") or {}
        since, adopted = d.get("ts", math.inf), sm.get(d.get("hash", ""))
        ys = [r["score"] for r in ledger.real_rows(rs, w) if r["ts"] > since]
        if len(ys) < DEEPEN_GRADES or not adopted:
            continue
        floor = statistics.median(adopted)
        if max(ys) <= floor + 2 * noise * abs(floor):
            out.append(
                f"deepen flopped: {w} ({len(ys)} grades since adopting {d['hash']}, none beat it)"
            )
    return out


def family_floor(pool: int) -> int:
    return max(2, pool // 3)


def few_families(
    run: Path, rs: list[dict], ids: list[str], spared: set[str], floor: int
) -> str | None:
    """Fewer families than the floor among live graded writers: the weaker clone to move."""
    graded = {r["worker"] for r in fleet_rows(rs)}
    live = [w for w in ledger.live(run, ids) if w in graded]
    live.sort(key=lambda w: -(best_median(rs, w) or 0.0))
    fams = {w: family(run, w) for w in live}
    k = len(set(fams.values()) - {""})
    leader: dict[str, str] = {}
    for w in live:
        leader.setdefault(fams[w], w)
    movable = [w for w in live if fams[w] and leader[fams[w]] != w and w not in spared]
    movable = [w for w in movable if not peers(run, w)]
    if k >= floor or not movable:
        return None
    w = movable[-1]
    behind = f"behind {leader[fams[w]]} on {fams[w]}"
    return f"few families: {k} < {floor}; move {w} ({behind}) to an untried family"


def frozen_fleet(
    run: Path,
    rs: list[dict],
    ids: list[str],
    spared: set[str],
    pool: int,
    kept: list,
    now: float,
    depth: int,
) -> str | None:
    """A full, flat fleet on few families with nothing disjoint to combine: the writer to retire."""
    live = ledger.live(run, ids)
    fams = {family(run, w) for w in live} - {""}
    spawned = max((float(r.get("ts") or 0.0) for r in ledger.seed_records(run)), default=0.0)
    frozen = [why for why in ledger.decided(run, "retire").values() if why]
    frozen = [why for why in frozen if why.startswith("frozen fleet")]
    if len(live) < pool or len(fams) > family_floor(pool) or len(kept) >= 2:
        return None
    if (
        not plateau(rs, now)
        or now - spawned < patience(rs, RECLAIM_S, depth)
        or len(frozen) >= RECLAIM_MAX
    ):
        return None
    weak = [w for w in live if w not in spared and not peers(run, w) and ledger.best_state(rs, w)]
    if not weak:
        return None
    w = min(weak, key=lambda w: best_median(rs, w) or 0.0)
    log = f"log `retire {w}: frozen fleet`"
    return (
        f"frozen fleet: retire {w} ({log}), then spawn an explorer from the crown on a new family"
    )
