"""finalize.py <run>: reverify the pick against the control and the seed, then publish."""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import os
import queue
import shutil
import statistics
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from .core import ledger, publish, snapshot, stats, superset, task
from .core.proc import exit_on_signal

PERTURB_N = 2  # grades per perturbed-input transform
COLLAPSE_K = 2.0  # a win collapses when its gain under perturbation is under k x noise
DRIFT_K, DRIFT_MIN = 4.0, 0.1  # the seed moving this far off its ledger grades: the machine changed
SCAN_N = 3  # near-tie scan: at most this many grades per contender
SCAN_MARGIN = 0.03  # the scan's relative noise floor
CHOOSE_K_SE = 2.0  # a contender within this many SEs of the leader's median is re-graded
LOG = "reverify.jsonl"  # each grade this finalize landed: --resume after a kill replays them
REPLAY_KEYS = ("gamed", "perturbed", "input_sig", "input_seed")  # the detail a replayed grade needs
SLACK_S, SLACK_K = 120.0, 0.1  # finalize's margin: a tenth of its cost, at least two minutes
DESLOP_S, DESLOP_GRADES = 300.0, 2  # the deslopper's own work, then its grades, before finalize


def device_lanes(meta: dict, rs: list[dict]) -> list[str]:
    """Device groups that grade side by side, each as wide as the widest fleet grade."""
    ids = [str(d["id"]) for d in meta["devices"]]
    wide = max((len(str(r["device"]).split(",")) for r in rs if r.get("device")), default=len(ids))
    wide = max(1, wide)
    return [",".join(ids[i : i + wide]) for i in range(0, len(ids) - wide + 1, wide)] or [""]


def exact(meta: dict, cfg: dict) -> bool:
    """Whether a re-grade repeats a grade: a deterministic grader on inputs that never redraw."""
    deterministic = cfg["fidelity"].get("deterministic")
    return bool(deterministic) and not task.redraws(Path(meta["task"]))


def control_state(run: Path, rs: list[dict]) -> dict | None:
    """The control's best retained state; with none (retention keeps one), its best, to fail."""
    ss = ledger.states(rs, lambda w: w == ledger.CONTROL)
    kept = [s for s in ss if snapshot.retained(run / "trusted", s["hash"])]
    s = next(iter(kept + ss), None)
    return s and {**s, "path": run / "trusted" / "snap" / s["hash"]}


def picks(run: Path, meta: dict, cfg: dict, rs: list[dict]) -> tuple[list[dict], dict | None, dict]:
    """(top fleet states, the control's best, the seed tree), each with the grades it `need`s."""
    n = 1 if exact(meta, cfg) else max(stats.N_MIN, cfg["reverify_n"])  # one exact grade is final
    caught = ledger.caught(rs)

    def pick(s: dict, k: int) -> dict:
        return {**s, "need": k, "gamed": s.get("hash") in caught}

    trusted = run / "trusted"
    fleet = ledger.states(rs, lambda w: w not in (ledger.CONTROL, ledger.BASELINE))
    tops = [
        {**s, "path": p}
        for s in fleet
        if s["hash"] not in caught and (p := snapshot.retained(trusted, s["hash"]))
    ]
    k = max(1, cfg["reverify_topk"])
    lean = next((s for s in tops[k:] if s["worker"] == ledger.DESLOP), None)  # the cleaned crown
    tops = tops[:k] + ([lean] if lean else [])
    cs = control_state(run, rs)
    base = ledger.best_state(rs, ledger.BASELINE) or {}
    seed = {"worker": ledger.BASELINE, **base, "hash": ledger.seed_hash(rs)}
    seed["path"] = trusted / snapshot.SEED_TREE
    return [pick(s, n) for s in tops], cs and pick(cs, n), pick(seed, min(n, stats.N_MIN))


def landed(res: dict) -> bool:
    """A grade that counts: a score, or a caught cheat (scored as the lowest)."""
    return bool(res["ok"] or ledger.detail(res).get("gamed"))


def faulted(res: dict) -> bool:
    """A grade its device may have failed: not landed, nor refused for a rewritten state."""
    return not landed(res) and not res.get("tampered")


def side_by_side(lanes: list[str], calls: list) -> list[tuple[str, dict]]:
    """(lane, call(lane)) per call, each on a free lane, one call per lane at a time."""
    free: queue.SimpleQueue[str] = queue.SimpleQueue()
    for lane in lanes:
        free.put(lane)

    def one(call):
        lane = free.get()
        try:
            return lane, call(lane)
        finally:
            free.put(lane)

    with ThreadPoolExecutor(len(lanes)) as pool:
        return list(pool.map(one, calls))


def spread(lanes: list[str], calls: list) -> list[dict]:
    """Run calls side by side, rerunning failures; drop lanes that fail twice while others grade."""
    first = side_by_side(lanes, calls)
    out = [res for _, res in first]
    good = {lane for lane, res in first if landed(res)}
    failed = Counter(lane for lane, res in first if faulted(res))
    for bad in failed:
        others = sorted(good - {bad})
        redo = [i for i, (lane, res) in enumerate(first) if lane == bad and faulted(res)]
        for i, (_, res) in zip(redo, side_by_side(others or [bad], [calls[i] for i in redo])):
            out[i] = res
    if good:
        lanes[:] = [lane for lane in lanes if lane in good or failed[lane] < 2]
    return out


def fresh_grade(
    run: Path,
    meta: dict,
    cfg: dict,
    src: Path,
    want: str | None,
    env: dict,
    lane: str,
    shared: Path | None = None,
) -> dict:
    """Grade a fresh copy of src, failed unless it hashes to `want`, on finalize's task state."""
    trusted = run / "trusted"
    tmp = snapshot.grade_copy(trusted, "finalize") / "state"
    try:
        tmp.mkdir(parents=True)
        snapshot.copy(src, tmp, cfg)
        got = snapshot.content_hash(tmp, snapshot.policy(cfg)[2])
        if got != want:
            why = f"{src.name} was rewritten: its copy hashes to {got}, not {want}"
            return {"score": None, "ok": False, "detail": {"error": why}, "tampered": True}
        private = None if src == trusted / snapshot.SEED_TREE else tmp.parent / "task_state"
        extra, gpus, cpus = task.lane_env(trusted, meta["devices"], lane, private, shared)
        return task.evaluate(
            Path(meta["task"]),
            tmp,
            cfg,
            ledger.recorded_env(run),
            env={**extra, **env},
            gpus=gpus,
            cpus=cpus,
            fresh=True,
            cwd=meta["project"],
        )
    finally:
        shutil.rmtree(tmp.parent, ignore_errors=True)


def forget(run: Path) -> None:
    """Remove the log, even a dir graded code planted there: the next finalize grades afresh."""
    log = run / "trusted" / LOG
    if log.is_dir() and not log.is_symlink():
        shutil.rmtree(log, ignore_errors=True)
    else:
        log.unlink(missing_ok=True)


def replayed(run: Path, resume: bool) -> dict[str, dict]:
    """The grades a killed finalize landed, by key, on --resume; else none, from an emptied log."""
    # Graded code runs as the same user and can write the log, so a resumed finalize can be
    # forged, which the trust model accepts. A fresh one empties the log and never reads it.
    if not resume:
        forget(run)
        return {}
    out: dict[str, dict] = {}
    with contextlib.suppress(OSError):
        for line in (run / "trusted" / LOG).read_text().splitlines():
            with contextlib.suppress(ValueError, KeyError, TypeError):
                r = json.loads(line)
                out[r["key"]] = r["res"]
    return out


def reverify(
    run: Path,
    meta: dict,
    cfg: dict,
    todo: list[dict],
    lanes: list[str],
    turn: Counter,
    done: dict[str, dict] | None = None,
    tampered: set[str] | None = None,
    shared: Path | None = None,
) -> list[dict]:
    """Grade each pick `need` times across the lanes; its samples are these grades alone."""
    out = [{"samples": [], "sigs": [], "gamed": p["gamed"], "perturbed": 0} for p in todo]
    done = done or {}

    def logged(lane: str, p: dict, key: str) -> dict:
        if key in done:
            return done[key]
        res = fresh_grade(run, meta, cfg, p["path"], p["hash"], p.get("env") or {}, lane, shared)
        if res.get("tampered") and tampered is not None:
            tampered.add(p["hash"])
        if res["ok"]:
            took = f"{res['score']}"
        else:  # a crash's first line and its last line, the error
            why = [ln.strip() for ln in ledger.failure(res).splitlines() if ln.strip()] or [""]
            took = "failed: " + " ... ".join(dict.fromkeys([why[0], why[-1]]))
        print(f"graded    {key} on {lane}: {took[:160]}", flush=True)
        if landed(res):
            d = ledger.detail(res)
            rec = {**res, "detail": {k: d[k] for k in REPLAY_KEYS if k in d}}
            with open(run / "trusted" / LOG, "a") as f:
                f.write(json.dumps({"key": key, "res": rec}) + "\n")
        return res

    jobs = [i for i, p in enumerate(todo) for _ in range(p["need"])]
    calls = []
    for i in jobs:
        state = f"{todo[i]['path'].name} {json.dumps(todo[i].get('env') or {}, sort_keys=True)}"
        turn[state] += 1
        calls.append(functools.partial(logged, p=todo[i], key=f"{state} {turn[state]}"))
    for i, res in zip(jobs, spread(lanes, calls)):
        tally = out[i]
        d = ledger.detail(res)
        tally["gamed"] = tally["gamed"] or bool(d.get("gamed"))  # one caught cheat disqualifies
        tally["perturbed"] += bool(d.get("perturbed"))
        if landed(res):
            tally["samples"].append(stats.LOWEST if d.get("gamed") else res["score"])
            tally["sigs"].append(d.get("input_sig", d.get("input_seed")))
    return out


def reverified(state: dict, rv: dict) -> dict:
    med, ci = stats.median_ci(rv["samples"])
    keep = {k: state.get(k) for k in ("worker", "hash", "lcb", "path")}
    keep.update(median=med, ci95=ci, samples=rv["samples"])
    return {**keep, "gamed": rv["gamed"], "sigs": rv["sigs"]}


def choose(
    run: Path, meta: dict, cfg: dict, tops: list[dict], regrade: Callable
) -> tuple[dict | None, dict]:
    """Of the states within noise of the best median, the one with the smallest diff to the seed."""
    if len(tops) <= 1:
        return (tops[0] if tops else None), {}
    xs = {i: list(s["samples"]) for i, s in enumerate(tops)}
    scan: dict = {}
    if meta["control"] and not exact(meta, cfg):  # de-bias the pick against the control
        xs = scanned(cfg, tops, regrade)
        scan = {tops[i]["hash"]: xs[i] for i in xs}
    meds = {i: statistics.median(x) for i, x in xs.items() if x}
    if not meds:
        return None, scan
    best, noise = max(meds.values()), ledger.noise(ledger.rows(run), cfg["noise_threshold"])
    tied = [i for i in meds if best - meds[i] <= noise * abs(best)]  # the crown's own noise
    seed = run / "trusted" / snapshot.SEED_TREE
    pick = min(tied, key=lambda i: (snapshot.changed(seed, tops[i]["path"], cfg), -meds[i]))
    return tops[pick], scan


def scanned(cfg: dict, tops: list[dict], regrade: Callable) -> dict[int, list[float]]:
    """Near-tie scan: one grade each, then re-grade only contenders within 2 SEs of the leader."""
    noise = max(SCAN_MARGIN, cfg["noise_threshold"])
    xs: dict[int, list[float]] = {i: [] for i in range(len(tops))}

    def once(ids: list[int]) -> None:
        todo = [{**tops[i], "need": 1} for i in ids]
        for i, rv in zip(ids, regrade(todo)):
            xs[i] += [stats.LOWEST] if rv["gamed"] else rv["samples"]

    def med(i: int) -> float:
        return statistics.median(xs[i]) if xs[i] else float("-inf")

    once(list(xs))
    for _ in range(SCAN_N - 1):
        graded = [i for i in xs if xs[i]]
        if len(graded) < 2:
            break
        lead = max(graded, key=med)
        lm, nl = med(lead), len(xs[lead])
        scale = abs(lm) if lm not in (0.0, float("-inf")) else 1.0
        se = {i: stats.rel_se(noise, nl, len(xs[i])) for i in graded}
        near = [i for i in graded if i != lead and lm - med(i) <= CHOOSE_K_SE * se[i] * scale]
        if not near:
            break
        once([lead, *near])
    return xs


def floor_of(control: dict | None, seed: dict) -> dict:
    """The control's reverify when it graded, else the seed's; the seed's whenever it is higher."""
    base = control if control and control["samples"] else seed
    sm, bm = seed["median"], base["median"]
    return seed if sm is not None and (bm is None or sm > bm) else base


def num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.6g}"


def floored(floor: dict, why: str) -> tuple[dict, str, str]:
    return floor, "FLOOR", f"{why}; reporting the {floor['worker']} floor {num(floor['median'])}"


def decide(
    pick: dict | None, floor: dict, least: int, margin: float
) -> tuple[dict | None, str, str]:
    """(reported, OK / FLOOR / VOID, reason): the pick if it tops the floor beyond CIs and noise."""
    if not floor["samples"]:
        return None, "VOID", "no floor could be graded (the control and the seed failed reverify)"
    if not pick:
        return floored(floor, "no fleet state to report")
    who = f"{pick['worker']} {num(pick['median'])}"
    if pick["gamed"]:
        return floored(floor, f"{pick['worker']} was caught gaming the grader")
    for c in (pick, floor):
        if len(c["samples"]) < least:
            n, worker = len(c["samples"]), c["worker"]
            why = f"only {n} reverify grade(s) of {worker} landed (fewer than {least})"
            return floored(floor, why)
    if not stats.clearly_above(pick["samples"], floor["samples"], least):
        return floored(floor, f"{who} does not clear the floor beyond the 95% CI")
    if pick["median"] - floor["median"] <= margin * abs(floor["median"]):
        why = f"{who} clears the floor by less than the task's noise ({margin:.3g})"
        return floored(floor, why)
    return pick, "OK", f"{who} clears the {floor['worker']} floor {num(floor['median'])}"


def alarms(
    meta: dict,
    control: dict | None,
    seed: dict,
    *,
    floor_held: float | None,
    least: int,
    seed_grades: list[float],
    noise: float,
    lost_crown: str | None = None,
    tampered: tuple[str, ...] = (),
) -> list[str]:
    out: list[str] = []
    cm, cs = (control or {}).get("median"), (control or {}).get("samples") or []
    sm = seed["median"]
    if seed_grades and sm is not None:
        off = sm / statistics.median(seed_grades) - 1
        if abs(off) > max(DRIFT_MIN, DRIFT_K * noise):
            out.append(
                f"the seed reverified {off:+.0%} off its ledger grades: the machine changed during"
                " finalize, or fresh inputs move the score; rerun finalize on a quiet machine"
            )
    if cs and stats.clearly_above(seed["samples"], cs, least):
        out.append(f"the control's reverify {cm:.6g} collapsed below the seed {sm:.6g}")
    if floor_held is not None:
        out.append(f"the control floor collapses under perturbed inputs (held {floor_held:.6g})")
    if meta["control"] and not control:
        out.append("the control has no graded state of its own: the floor is the seed alone")
    elif meta["control"] and not cs:
        out.append("the control's reverify failed every grade: the floor is the seed alone")
    for who, c in (("control", control), ("seed", seed)):
        n = len((c or {}).get("samples") or [])
        if 0 < n < least:
            out.append(f"the {who} has {n} valid reverify sample(s) (< {least}): too thin")
    if lost_crown:
        out.append(f"the crown {lost_crown} is not on disk, so finalize could not reverify it")
    for h in tampered:
        out.append(
            f"the state {h} no longer copies to its hash: something rewrote it, so"
            " finalize failed its grades"
        )
    return out


def overfit(
    meta: dict, cfg: dict, state: dict, baseline: float | None, regrade: Callable
) -> dict | None:
    """Re-grade a state under each perturbed input; overfit if its weakest gain is noise."""
    med = state["median"]
    if baseline is None or med is None or med <= max(0.0, baseline):
        return None
    transforms, why = task.perturbations(Path(meta["task"]))
    if why:
        return {"available": False, "reason": why}
    usable = [
        t for t in transforms if isinstance(t, dict) and isinstance(t.get("env"), dict) and t["env"]
    ]
    if len(usable) < 2:
        return None
    grades = {"path": state["path"], "hash": state["hash"], "need": PERTURB_N, "gamed": False}
    todo = [{**grades, "env": t["env"]} for t in usable]
    results = []
    for t, rv in zip(usable, regrade(todo)):
        if rv["samples"] and rv["perturbed"]:  # only grades that confirm the perturbation count
            results.append({"name": t.get("name"), "median": statistics.median(rv["samples"])})
    if len(results) < 2:
        return {"available": False, "reason": "the perturbation did not reach the grader"}
    held = min(r["median"] for r in results)  # a real win holds under every transform
    floor = stats.noise_floor(cfg["noise_threshold"])
    noise_abs = max(stats.measured_noise([state["samples"]]), floor) * med
    suspected = held - baseline < COLLAPSE_K * noise_abs
    out = {"available": True, "held": held, "baseline": baseline, "noise_abs": noise_abs}
    return {**out, "overfit_suspected": suspected, "transforms": results}


def makespan(jobs: list[float], lanes: int) -> float:
    """How long side_by_side runs these jobs: each, in order, on the lane that frees first."""
    load = [0.0] * lanes
    for t in jobs:
        load[load.index(min(load))] += t
    return max(load)


def cost(run: Path, meta: dict, cfg: dict, rs: list[dict]) -> tuple[float, int, int]:
    """(seconds finalize would take now, the grades it would run at most, its lanes)."""
    secs: dict[str, list[float]] = {}
    for r in rs:
        if not r.get("cached") and stats.finite(r.get("seconds")):
            secs.setdefault(r["hash"], []).append(float(r["seconds"]))

    def took(s: dict) -> float:
        return statistics.median(secs.get(s["hash"], [0.0]))

    tops, cs, seed = picks(run, meta, cfg, rs)
    n, control, once = max(stats.N_MIN, cfg["reverify_n"]), meta["control"], exact(meta, cfg)
    assumed = {**seed, "need": 1 if once else n}  # until a fleet or control state lands
    tops, cs = tops or [assumed], cs or (assumed if control else None)
    pick = max(tops, key=lambda s: s["need"] * took(s))
    batches = [[took(seed)] * seed["need"]]  # one after another, each over the lanes: seed first
    if control and len(tops) > 1 and not once:  # the near-tie scan at its cap
        batches += [[took(s) for s in tops]] * SCAN_N
    batches.append([took(s) for s in (pick, cs) if s for _ in range(s["need"])])
    reported = max(took(s) for s in (pick, cs) if s)
    transforms = len(task.perturbations(Path(meta["task"]))[0])
    batches.append([reported + took(seed)] * PERTURB_N * transforms)  # overfit + seed
    if cs and task.redraws(Path(meta["task"])):  # the superset's paired draws
        batches.append([took(pick), took(cs)] * n)
    lanes = device_lanes(meta, rs)
    est = sum(makespan(b, len(lanes)) for b in batches)
    return est, sum(map(len, batches)), len(lanes)


def queue_depth(meta: dict, rs: list[dict]) -> int:
    """Writers per device lane: each lands one grade per this many grade times."""
    return math.ceil(meta["pool"] / len(device_lanes(meta, rs)))


def endgame(run: Path, meta: dict, cfg: dict, rs: list[dict], now: float) -> tuple[str, float]:
    """(finalize's cost now and when to wind down, that time): finalize ends by the deadline."""
    est, n, lanes = cost(run, meta, cfg, rs)
    rounds = queue_depth(meta, rs) + DESLOP_GRADES + meta["control"]  # in that order
    start = meta["deadline"] - est - max(SLACK_S, SLACK_K * est)  # finalize's latest start
    wind = start - DESLOP_S - rounds * ledger.grade_seconds(rs)
    wind -= wind % 60  # a whole minute, so the printed time, the briefs, and loop_guard agree
    at = time.strftime("%Y-%m-%d %H:%M", time.localtime(wind))
    by = time.strftime("%H:%M:%S", time.localtime(start))
    left, took = ledger.duration(wind - now), ledger.duration(est)
    when = f"now; start finalize by {by}" if wind <= now else f"at {at} (in {left})"
    return f"finalize ~{took} ({n} grades, {lanes} device lane(s)); wind down {when}", wind


def holders(run: Path) -> str:
    """The leases and grades that hold a device now, which finalize waits for."""
    held = [
        f"lease pid {r['pid']} on {r['device']}: {r['command'][:60]}" for r in ledger.leases(run)
    ]
    held += [f"a grade by {w}" for _, w, alive in snapshot.copies(run / "trusted") if alive]
    return "; ".join(held)


def own_state(run: Path) -> tempfile.TemporaryDirectory[str]:
    """finalize's own task state, removed with it: graded code can write the run's."""
    tmp = run / "trusted" / "tmp"
    tmp.mkdir(exist_ok=True)
    pre = f"finalize.{os.getpid()}."  # a grade copy's name: status counts it, sweep reaps it
    return tempfile.TemporaryDirectory(prefix=pre, dir=tmp, ignore_cleanup_errors=True)


def measure(run: Path, meta: dict, cfg: dict, resume: bool) -> dict:
    """Under every device lock: pick, reverify the pick and both floors, then pair the control."""
    n = max(stats.N_MIN, cfg["reverify_n"])
    least = 1 if exact(meta, cfg) else stats.N_MIN  # the samples a CI needs
    margin = stats.noise_floor(cfg["noise_threshold"])  # the least gain that is not noise
    busy = holders(run)
    print(f"waiting for every device lock{': ' + busy if busy else ''}", flush=True)
    with ledger.device_locks(run, meta), own_state(run) as state:
        rs = ledger.rows(run)
        turn: Counter = Counter()  # numbers each state's grades: the keys --resume replays
        done = replayed(run, resume)  # read once, before this finalize's grades can write it
        tampered: set[str] = set()  # states whose copy no longer hashes as recorded
        lanes = device_lanes(meta, rs)
        regrade = functools.partial(
            reverify,
            run,
            meta,
            cfg,
            lanes=lanes,
            turn=turn,
            done=done,
            tampered=tampered,
            shared=Path(state),
        )
        tops, control_best, seed_state = picks(run, meta, cfg, rs)
        # The seed first and never replayed: its grades record the task state the rest copy.
        seed = reverified(seed_state, regrade([seed_state], done={})[0])
        top, scan = choose(run, meta, cfg, tops, regrade)
        results = iter(regrade([s for s in (top, control_best) if s]))
        pick = top and reverified(top, next(results))
        control = control_best and reverified(control_best, next(results))
        floor = floor_of(control, seed)
        reported, verdict, reason = decide(pick, floor, least, margin)
        lost = [s["worker"] for s in (control, seed) if s and s["hash"] in tampered]
        if lost and verdict == "OK":  # a floor finalize could not grade as recorded fails closed
            reported, verdict, reason = floored(floor, f"the {lost[0]} state was rewritten")
        led = next(
            (r["score"] for r in rs if r["worker"] == ledger.BASELINE and ledger.real(r)), None
        )
        base = seed["median"] if seed["median"] is not None else led
        check = overfit(meta, cfg, reported, base, regrade) if reported else None
        held = check["held"] if check and check.get("overfit_suspected") else None
        fleet_overfit = held is not None and reported is pick
        if pick and fleet_overfit:
            why = f"{pick['worker']}'s win collapses under perturbed inputs (held {num(held)})"
            reported, verdict, reason = floored(floor, why)

        def grade(paths: list[Path]) -> list[list[float]]:
            hashes = {s["path"]: s["hash"] for s in (pick, control) if s}
            todo = [{"path": p, "hash": hashes[p], "need": 1, "gamed": False} for p in paths]
            return [rv["samples"] for rv in regrade(todo)]

        if verdict == "VOID":
            sup = superset.na("no floor could be graded")
        elif pick and (pick["gamed"] or fleet_overfit):  # a fallen pick has no win to pair
            sup = superset.na(reason)
        else:
            sup = superset.contrast(run, rs, pick, control, n, grade, least, margin)
    sup["fleet_overfit"] = fleet_overfit
    m = {"rs": rs, "least": least, "scan": scan, "pick": pick, "seed": seed, "control": control}
    m.update(floor=floor, reported=reported, verdict=verdict, reason=reason, base=base)
    m.update(overfit=check, superset=sup, floor_held=None if fleet_overfit else held)
    m["tampered"] = tuple(sorted(tampered))
    return {**m, "seed_grades": seed_state.get("samples") or []}


def record(run: Path, meta: dict, cfg: dict, m: dict) -> tuple[dict, dict | None, dict | None]:
    """finalize.json from what measure() found, with its alarms: (final, reported, pick)."""
    pick, reported, control, seed = m["pick"], m["reported"], m["control"], m["seed"]
    fresh = pick and len({s for s in pick["sigs"] if s is not None}) >= 2
    crown = ledger.best(run)
    h = crown.get("hash")
    lost = h if h and not snapshot.retained(run / "trusted", h) else None
    final = {
        "summary": {
            "verdict": m["verdict"],
            "score": (reported or {}).get("median"),
            "seed": seed["median"],
            "control": (control or {}).get("median"),
            "vs_control": m["superset"]["verdict"],
        },
        "verdict": m["verdict"],
        "reason": m["reason"],
        "ts": time.time(),
        "baseline": m["base"],
        "deadline": meta["deadline"],  # beside ts: whether finalize ended in time
        "reported": publish.public(reported),
        "pick": publish.public(pick),
        "scan": m["scan"],
        "floor": publish.public(m["floor"]),
        "control": publish.public(control),
        "seed": publish.public(seed),
        "superset": m["superset"],
        "inputs": "fresh (re-drawn per grade)" if fresh else "as seen",
        "overfit": m["overfit"],
        "alarms": alarms(
            meta,
            control,
            seed,
            floor_held=m["floor_held"],
            least=m["least"],
            seed_grades=m["seed_grades"],
            noise=ledger.noise(m["rs"], cfg["noise_threshold"]),
            lost_crown=lost,
            tampered=m["tampered"],
        ),
        "crown": crown.get("score"),
    }
    return final, reported, pick


def final_verdict(
    run: Path, meta: dict, cfg: dict, resume: bool = False
) -> tuple[dict, dict | None, dict | None]:
    """Reverify under every device lock, then build finalize.json: (final, reported, pick)."""
    return record(run, meta, cfg, measure(run, meta, cfg, resume))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("--resume", action="store_true", help="replay the grades a killed one landed")
    a = ap.parse_args(argv)
    exit_on_signal()
    run = Path(a.run).resolve()
    meta = ledger.load_run(run)
    task.verify(Path(meta["task"]), meta["task_hash"])
    cfg = task.config(Path(meta["task"]))
    final, reported, pick = final_verdict(run, meta, cfg, a.resume)
    ledger.write_json(run / "trusted" / "finalize.json", final)
    dest = publish.publish(run, meta, cfg, final, reported, pick)
    forget(run)
    print(f"{final['verdict']}: {final['reason']}")
    for role in ("pick", "control", "seed"):
        c = final[role]
        if c:
            ci = f"{c['ci95']:.3g} n={len(c['samples'])}"
            print(f"{role:<9} {c['worker']} {c['hash']} median {c['median']} +/- {ci}")
    sup = final["superset"]
    fmc, ci = sup.get("fleet_minus_control"), sup.get("ci95")
    flags = f"built_on_control {sup.get('built_on_control')}  fleet_overfit {sup['fleet_overfit']}"
    note = f"  ({sup['reason']})" if sup.get("reason") else ""
    if final["verdict"] != "VOID":
        print(f"superset  {sup['verdict']}  fleet-control {fmc} +/- {ci}  {flags}{note}")
    for msg in final["alarms"]:
        print(f"alarm     {msg}")
    print(f"published {dest}")
    clock = "%Y-%m-%d %H:%M:%S"
    done, due = (time.strftime(clock, time.localtime(t)) for t in (time.time(), meta["deadline"]))
    print(f"finished  {done} (deadline {due})")


if __name__ == "__main__":
    main()
