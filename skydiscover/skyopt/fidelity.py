"""fidelity.py <run> [<worker>]: does each writer's yardstick rank states like the real grade?"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import time
from pathlib import Path

from .core import instrument, ledger, lenses, rank, snapshot, stats, task
from .core.lenses import BAD, GOOD, MIRAGE, ND, TRUSTED
from .core.proc import exit_on_signal
from .core.stats import FAITH_MATH_FLOOR

MIRAGE_K, MIRAGE_K_OPENER = 3, 1  # abstaining looks while accepting before the critic is asked
RESCORE_N = 4  # retained states one writer call re-reads with its new yardstick
VERDICTS = Path("trusted", "fidelity.json")  # under the run: each writer's latest verdict
NO_READING = (
    "no reading yet: make work/yardstick/run print score=<float> ok=true on a copy of work/ "
    "alone (no ../ or scratch/ paths); each passing grade reads it there"
)
CLIMB = "climb on it"
CRITIC = (
    "mirage guard: spawn the critic on this writer (its yardstick keeps accepting while the noise "
    "is unmeasured); writer: re-grade one state with grade.py --again"
)


def seq(rs: list[dict], worker: str) -> list[dict]:
    """The writer's real grades that carry a reading, grouped by contiguous state hash."""
    out: list[dict] = []
    for r in sorted(rs, key=lambda r: r.get("ts", 0)):
        y = r.get("yardstick")
        if r.get("worker") != worker or not ledger.real(r) or not isinstance(y, dict):
            continue
        if not stats.finite(y.get("score")):
            continue
        d = ledger.detail(r)
        pc, ypc = ledger.cases(d.get("per_case")), ledger.cases(y.get("per_case"))
        if not out or out[-1]["hash"] != r["hash"]:
            g = {"hash": r["hash"], "yardstick": float(y["score"]), "real_runs": []}
            out.append(
                {**g, "instrument": y.get("instrument"), "per_case": pc, "yard_per_case": ypc}
            )
        g = out[-1]
        g["real_runs"].append(float(r["score"]))
        if ypc:
            g["yard_per_case"] = ypc
        if pc:
            g["per_case"], g["recon_real"] = pc, float(r["score"])
    return out


def accepts(sq: list[dict]) -> list[dict]:
    """Steps the yardstick accepted: its reading rose between states one instrument read."""
    steps = [(p, n) for p, n in zip(sq, sq[1:]) if p["instrument"] == n["instrument"]]
    return [{"prev": p, "new": n} for p, n in steps if n["yardstick"] > p["yardstick"]]


def probe(sq: list[dict]) -> dict | None:
    """The current instrument's states as top-1 candidates, when the yardstick has a unique #1."""
    cur = sq[-1]["instrument"] if sq else None
    use = [g for g in sq if cur is None or g["instrument"] == cur]
    if len(use) < 2:
        return None
    cands = {
        f"c{i}": {
            "yardstick": g["yardstick"],
            "real_runs": g["real_runs"],
            "per_case": g["per_case"],
            "recon_score": g.get("recon_real", g["real_runs"][-1]),
        }
        for i, g in enumerate(use)
    }
    top = sorted((c["yardstick"] for c in cands.values()), reverse=True)
    return {"candidates": cands} if top[0] > top[1] else None


def pairs_for(
    rs: list[dict], worker: str, sm: dict, rescores: dict
) -> tuple[str | None, list[dict]]:
    """(instrument, a pair per state) for the worker's yardstick from every reading and re-read."""
    read = [
        r
        for r in rs
        if isinstance(r.get("yardstick"), dict) and stats.finite(r["yardstick"].get("score"))
    ]
    mine = [r for r in read if r.get("worker") == worker]
    if not mine:
        return None, []
    inst = mine[-1]["yardstick"].get("instrument")
    same = [r for r in (read if inst else mine) if r["yardstick"].get("instrument") == inst]
    by_hash: dict[str, list[float]] = {}
    for r in same:
        if sm.get(r["hash"]):
            by_hash.setdefault(r["hash"], []).append(float(r["yardstick"]["score"]))
    for key, y in rescores.items():
        i, _, h = key.partition("|")
        if inst and i == inst and stats.finite(y) and sm.get(h):
            by_hash.setdefault(h, [float(y)])
    return inst, [
        {
            "yardstick": statistics.median(y),
            "real": statistics.median(sm[h]),
            "n": len(sm[h]),
            "hash": h,
        }
        for h, y in by_hash.items()
    ]


def verdicts(run: Path) -> dict:
    """Each writer's latest verdict, from trusted/fidelity.json."""
    return ledger.read_json(run / VERDICTS)


def rescored(run: Path) -> dict:
    """trusted/rescore.json: {"<instrument>|<hash>": its score on that state, or null}."""
    return ledger.read_json(run / "trusted" / "rescore.json")


def reread(
    trusted: Path, worker: str, tree: Path, yard: Path, env: dict, cpus, timeout: int
) -> float | None:
    copy = snapshot.grade_copy(trusted, worker)
    try:
        shutil.copytree(tree, copy, symlinks=True)
        shutil.rmtree(copy / snapshot.YARDSTICK, ignore_errors=True)
        shutil.copytree(yard, copy / snapshot.YARDSTICK, symlinks=True)
        return (instrument.read(copy, env, cpus, timeout)[0] or {}).get("score")
    except OSError:  # evicted meanwhile
        return None
    finally:
        shutil.rmtree(copy, ignore_errors=True)


def rescore(run: Path, meta: dict, worker: str, rs: list[dict], need: int) -> None:
    """Below `need` pairs, re-read the writer's graded states and the seed: RESCORE_N per call."""
    trusted, work = run / "trusted", ledger.worker_dir(run, worker) / "work"
    cache = rescored(run)
    inst, pairs = pairs_for(rs, worker, ledger.samples(rs), cache)
    if not inst or len(pairs) >= need or instrument.digest(work) != inst:
        return  # gated, or the live yardstick is a new instrument its next grade starts
    paired = {p["hash"] for p in pairs}
    mine = [r["hash"] for r in reversed(ledger.real_rows(rs, worker))]
    seed = [r["hash"] for r in rs if r.get("worker") == ledger.BASELINE][:1]
    trees = {h: p for h in mine if (p := snapshot.retained(trusted, h))}
    trees |= {h: trusted / snapshot.SEED_TREE for h in seed}
    todo = [h for h in trees if h not in paired and f"{inst}|{h}" not in cache][:RESCORE_N]
    if not todo:
        return
    device = ledger.seed_record(run, worker).get("device")
    extra, _, cpus = task.lane_env(trusted, meta["devices"], device)
    env = task.environment(ledger.recorded_env(run), extra)
    timeout = task.config(Path(meta["task"]))["yardstick_timeout"]
    with ledger.device_locks(run, meta, device):
        for h in todo:  # each reading lands at once, so a killed call keeps it
            y = reread(trusted, worker, trees[h], work / snapshot.YARDSTICK, env, cpus, timeout)
            with ledger.locked(trusted / "rescore.lock"):
                ledger.write_json(trusted / "rescore.json", {**rescored(run), f"{inst}|{h}": y})


def noise_for(rs: list[dict], worker: str, sm: dict, declared: dict, floor: float) -> float:
    """The grader's measured noise (point estimate), floored by the task's noise_threshold."""
    det = bool(declared.get("deterministic"))
    mine = {r.get("hash") for r in rs if r.get("worker") == worker}
    own = [sm[h] for h in mine if len(sm.get(h, [])) >= 2]
    pool = stats.drop_collapsed([g for g in sm.values() if len(g) >= 2])
    est = [stats.measured_noise(g, conf=None, deterministic=det) for g in (own, pool)]
    return max(*est, floor)


def own_noise(rs: list[dict], worker: str, declared: dict) -> float:
    """The writer's own replicate noise, unpooled and unfloored: what the mirage guard waits for."""
    mine = ledger.samples(ledger.real_rows(rs, worker))
    det = bool(declared.get("deterministic"))
    return stats.measured_noise(list(mine.values()), conf=None, deterministic=det)


def adopt(v: dict, confidence: str, **extra) -> dict:
    keep = {k: v[k] for k in ("verdict", "reason", "steer")}
    return {**keep, "confidence": confidence, **extra}


def headline(faith: dict | None, accept: dict | None, top1: dict | None) -> dict:
    """A trustworthy BAD from any lens wins; then faithfulness GOOD, accept GOOD, top-1 GOOD."""
    vs = [v for v in (faith, accept, top1) if v]

    def low_trust(v: dict) -> bool:  # a faith BAD on unmeasured, uncertified noise
        cert = v.get("run_certified") or float(v.get("faith_noise") or 0.0) > 0.0
        return v is faith and v["verdict"] == BAD and not cert

    bad = next((v for v in vs if v["verdict"] == BAD and not low_trust(v)), None)
    if bad:
        n_bad = sum(v["verdict"] == BAD for v in vs)
        sure = bool(faith and faith["verdict"] == BAD and not low_trust(faith))
        return adopt(bad, "full", bad_lenses=n_bad, bad_corroborated=n_bad >= 2 or sure)
    if faith and faith["verdict"] == GOOD:
        return adopt(faith, faith.get("confidence") or "full")
    if accept and accept["verdict"] == GOOD:
        only = bool(top1 and top1.get("confidence") == "top-1-only")
        return {**adopt(accept, "top-1-only" if only else "full"), "steer": None}
    if top1 and top1["verdict"] == GOOD:
        conf = str(top1.get("confidence") or "abstain")
        return adopt(top1, "top-1-only" if conf == "abstain" else conf)
    low = next((v for v in vs if v["verdict"] == BAD), None)
    if low:
        return {**adopt(low, "provisional"), "reason": low["reason"] + " [low-trust: advisory]"}
    if faith and faith["verdict"] == ND and faith.get("confidence") == "provisional":
        return adopt(faith, "provisional")
    src = accept or top1 or faith or {}
    why = src.get("reason") or "insufficient evidence"
    return {"verdict": ND, "reason": why, "steer": src.get("steer"), "confidence": "abstain"}


def fold(v: dict, sp: dict | None, size: dict, gate: dict, declared: dict) -> None:
    """Fold the per-case, gain-size, and tau-gate readings in; a BAD is never weakened."""
    if sp and sp.get("controlled") and declared.get("confounder_field"):
        if sp["verdict"] == BAD and v["verdict"] != BAD:  # per-case noise is unmeasured: advisory
            v.update(verdict=BAD, reason="PER-CASE: " + sp["reason"], steer=sp["steer"])
            v["confidence"] = "provisional"
        elif sp["verdict"] == GOOD and v["verdict"] == ND:
            v.update(verdict=GOOD, reason="PER-CASE: " + sp["reason"], steer=sp["steer"])
            v["confidence"] = sp["confidence"]
    for b in rank.size_bads(size.get("mirage"), size.get("inflation")):
        full = v["verdict"] == BAD and v["confidence"] == "full"
        if not full and (v["verdict"] != BAD or b["confidence"] == "full"):
            v.update(verdict=BAD, confidence=b["confidence"], reason=b["reason"], steer=b["steer"])
    full = v["verdict"] == BAD and v["confidence"] == "full"
    if gate["verdict"] == MIRAGE and (not full or gate.get("backwards")):
        v.update(verdict=BAD, confidence="full", reason="TAU-GATE " + gate["reason"])
        v.update(steer=gate["steer"], mirage_gate=True)


def writer_verdict(
    rs: list[dict],
    worker: str,
    declared: dict,
    *,
    prior=0.0,
    claimed=None,
    prev=None,
    opener=True,
    rescores=None,
) -> dict:
    """Every lens for one writer: the headline, climb trust, trust word, streaks, and steer."""
    sm = ledger.samples(rs)
    sq = seq(rs, worker)
    gp = rank.gate_params(declared)
    inst, pairs = pairs_for(rs, worker, sm, rescores or {})
    noise = noise_for(rs, worker, sm, declared, prior)
    own = own_noise(rs, worker, declared)
    lensed = [sq, pairs, noise, own, declared, prior, claimed, opener]
    key = hashlib.sha1(json.dumps(lensed, sort_keys=True, default=str).encode()).hexdigest()
    if prev and prev.get("inputs") == key:
        return prev
    cov = rank.coverage(sq, claimed, declared)
    acc = accepts(sq)
    pb = probe(sq)
    faith = rank.faithfulness(pairs, noise, coverage=cov) if pairs else None
    exact = bool(declared.get("deterministic"))
    accept = lenses.accepts_lens(acc[-1:], noise, stats.ALPHA, exact) if acc else None
    top1 = lenses.top1_lens(pb, declared, noise, stats.ALPHA) if pb else None
    # a resolved but uncertified rank: its steady gain ratios prove no gaming
    blind = faith is not None and faith["tau"] is not None and not rank.certified(faith, noise)
    gate = rank.tau_gate(pairs, noise, **gp)
    size = rank.gain_size(pairs, noise, blind=blind)
    sp = rank.state_lens(sq[-1], noise, cov, declared) if sq else None
    v = headline(faith, accept, top1)
    fold(v, sp, size, gate, declared)
    climb = rank.combine_trust(gate["verdict"], rank.climb_trust(sp, gp["min_states"]))
    sure = climb == TRUSTED or bool((faith or {}).get("run_certified"))
    word = {GOOD: f"TRUST ({'certified' if sure else 'provisional'})", BAD: "DISTRUST"}
    v.update(instrument=inst, n_pairs=len(pairs), noise=noise, coverage=cov, climb=climb)
    v.update(trust=word.get(v["verdict"], "UNKNOWN"), tau_gate=gate, faithfulness=faith)
    v.update(gain_size=size, accept=accept, top1=top1, per_case=sp)
    v["support_mismatch"] = rank.mismatch(sq[-1], declared) if sq else None
    v["own_noise"] = own
    streaks(v, prev or {}, sum(len(g["real_runs"]) for g in sq), bool(acc), opener)
    return {**v, "steer": steer(v, pairs), "inputs": key}


def streaks(v: dict, prev: dict, looks: int, accepting: bool, opener: bool) -> None:
    """Rebuild trigger and mirage guard, counted once per new graded reading (anti-thrash)."""
    rb, mg, critic = prev.get("rebuild_streak", 0), prev.get("mirage_streak", 0), prev.get("critic")
    abstain = v["verdict"] == ND and v["own_noise"] <= 0.0 and accepting
    if prev.get("looks") != looks:
        elig = (v["faithfulness"] or {}).get("rebuild_eligible")
        elig = elig or (v["per_case"] or {}).get("rebuild_eligible")
        rb = rb + 1 if elig else 0
        mg = mg + 1 if abstain else 0
        critic = mg >= (MIRAGE_K_OPENER if opener else MIRAGE_K)
        mg = 0 if critic else mg
    v.update(looks=looks, rebuild_streak=rb, mirage_streak=mg, critic=bool(critic) and abstain)
    v["rebuild_trigger"] = rb >= FAITH_MATH_FLOOR and v["verdict"] == ND
    if v["rebuild_trigger"]:
        sp = v["per_case"] or {}
        v["steer"] = (sp["steer"] if sp.get("rebuild_eligible") else v["steer"]) or rank.REBUILD


def steer(v: dict, pairs: list) -> str:
    if not pairs:
        return NO_READING
    if v["verdict"] == BAD:
        return v["steer"] or rank.REBUILD
    if v["critic"]:
        return CRITIC
    if v["support_mismatch"]:
        return rank.MISMATCH
    eligible = (v["faithfulness"] or {}).get("rebuild_eligible")
    if v["verdict"] == ND and eligible and not v["rebuild_trigger"]:
        return rank.SPREAD  # a rebuild needs persistent weak looks, not one
    if v["climb"] == TRUSTED and v["verdict"] == GOOD:
        return v["steer"] or CLIMB
    return v["steer"] or v["tau_gate"]["steer"] or rank.MORE


def refresh(run: Path, meta: dict, cfg: dict, worker: str | None = None) -> dict:
    """The verdicts of `worker`, else of every live writer, merged into trusted/fidelity.json."""
    declared = cfg["fidelity"]
    rs, old, new = ledger.rows(run), verdicts(run), {}
    if worker:  # the writer's own call re-reads on its device; a kill takes the reads down
        exit_on_signal()
        rescore(run, meta, worker, rs, rank.gate_params(declared)["min_states"])
    writers = {r["worker"] for r in rs} - {ledger.BASELINE, ledger.CONTROL} - ledger.retired(run)
    rescores = rescored(run)
    for w in sorted({worker} if worker else writers):
        claimed = ledger.worker_signal(run, w).get("coverage")
        opener = ledger.seed_record(run, w).get("from") == "seed"
        kw = {"prior": cfg["noise_threshold"], "claimed": claimed, "opener": opener}
        v = writer_verdict(rs, w, declared, prev=old.get(w), rescores=rescores, **kw)
        new[w] = {**v, "ts": time.time()}
    with ledger.locked(run / "trusted" / "fidelity.lock"):  # writers and the lead run it at once
        out = verdicts(run)  # a verdict on more looks, written meanwhile, stays
        out.update({w: v for w, v in new.items() if v["looks"] >= out.get(w, {}).get("looks", 0)})
        ledger.write_json(run / VERDICTS, out)
    return new


def summary(w: str, v: dict) -> str:
    return f"{w:<12} {v['trust']:<19} -> {v['steer']}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("worker", nargs="?")
    a = ap.parse_args(argv)
    run = Path(a.run).resolve()
    meta = ledger.load_run(run)
    new = refresh(run, meta, task.config(Path(meta["task"])), a.worker)
    print("\n".join(summary(w, v) for w, v in sorted(new.items())) or "no writer has graded yet")


if __name__ == "__main__":
    main()
