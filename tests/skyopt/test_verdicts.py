"""Verdicts: fidelity's lenses, finalize's reverify against the floor, the superset, publishing."""

import json
import re
import shutil
import subprocess
import threading
import time
from collections import Counter
from functools import partial
from pathlib import Path

import pytest

from skydiscover.skyopt import fidelity, finalize
from skydiscover.skyopt.core import (
    instrument,
    ledger,
    lenses,
    publish,
    rank,
    snapshot,
    stats,
    superset,
    task,
)
from skydiscover.skyopt.core.lenses import BAD, GOOD, MIRAGE, ND, TRUSTED, UNVALIDATED

GAINS = [1 + (7 * k % 20) / 10 for k in range(20)]  # per-case gains unrelated to case size k
FIXED = ("def evaluate(ws, fresh=False):", "def evaluate(ws):\n    fresh = False")  # no redraws
UP = [1.0, 2, 3, 4, 5, 6, 7, 8]
WIN = {"worker": "w01", "median": 2.0, "samples": [2.0] * 3, "gamed": False}
FLOOR = {"worker": ledger.CONTROL, "median": 1.5, "samples": [1.5] * 3}
THIN = {**FLOOR, "samples": [1.5]}
NEAR = {**WIN, "median": 1.505, "samples": [1.505] * 3}


def gate(noise):
    return partial(rank.tau_gate, noise=noise, **rank.gate_params({}))


@pytest.mark.parametrize(
    "lens, reals, verdict, why",
    [
        (gate(0.001), UP, TRUSTED, "clears the floor"),
        (gate(0.0), UP, UNVALIDATED, "noise unmeasured"),
        (gate(0.001), UP[:5], UNVALIDATED, "only 5 pairs"),
        (gate(0.001), [0.0, *UP[1:]], UNVALIDATED, "not strictly positive"),
        (gate(0.01), [1 + i / 1000 for i in range(8)], UNVALIDATED, "only 0 states separate"),
        (gate(0.001), [2, 1, 4, 3, 6, 5], UNVALIDATED, "under-powered"),  # tau 0.6, p 0.07
        (gate(0.001), [3, 1, 2, 6, 4, 5], UNVALIDATED, "under-powered"),  # tau 0.47, p 0.14
        (gate(0.001), UP[::-1], MIRAGE, "BACKWARDS"),
        (gate(0.001), [*range(2, 21, 2), *range(1, 21, 2)], MIRAGE, "below the floor"),  # 0.42
        (partial(rank.faithfulness, noise=0.001), UP, GOOD, "tracks the real grade ("),
        (partial(rank.faithfulness, noise=0.001, coverage=0.2), UP, GOOD, "not its gain sizes"),
        (partial(rank.gain_size, noise=0.001), [1 + 0.02 * x for x in UP], BAD, "MIRAGE"),
    ],
)
def test_rank_lenses_on_synthetic_pairs(lens, reals, verdict, why):
    v = lens([{"yardstick": i + 1.0, "real": y, "n": 1} for i, y in enumerate(reals)])
    assert v["verdict"] == verdict and why in v["reason"], v["reason"]


def test_writer_verdicts_from_ledger_readings():
    def states(yards, reals, spread=(1.0,)):  # each state graded once per spread factor
        return [
            {"worker": "w01", "hash": f"h{i}", "ok": True, "score": real * k, "ts": 2 * i + j}
            | {"yardstick": {"score": y, "instrument": "y1"}}
            for i, (y, real) in enumerate(zip(yards, reals))
            for j, k in enumerate(spread)
        ]

    once = [{"worker": "w01", "hash": "h", "ok": True, "score": 1.0}]  # exact: no replicate needed
    assert fidelity.own_noise(once, "w01", {"deterministic": True}) == stats.DET_FLOOR
    assert fidelity.own_noise(once * 2, "w01", {}) == stats.DET_FLOOR  # agreeing replicates: exact
    assert fidelity.own_noise(once, "w01", {}) == 0.0  # one grade: unmeasured
    reals = [1.0, 2, 3, 4, 5, 6, 7]
    v = fidelity.writer_verdict(states([10 * r for r in reals], reals), "w01", {}, prior=0.001)
    assert (v["n_pairs"], v["climb"], v["trust"]) == (7, TRUSTED, "TRUST (certified)")
    v = fidelity.writer_verdict(
        states([10 * r for r in reals[::-1]], reals), "w01", {}, prior=0.001
    )
    assert (v["trust"], v["climb"], v["steer"]) == ("DISTRUST", MIRAGE, rank.BACKWARDS)
    tau62 = [1.0 + 0.04 * p / 6 for p in (0, 1, 3, 5, 4, 2, 6)]  # climbable, uncertified
    inflated = states(tau62, [1 + i / 5 for i in range(7)], (0.995, 1.005))
    v = fidelity.writer_verdict(inflated, "w01", {})
    assert (v["verdict"], v["confidence"], v["steer"]) == (BAD, "provisional", rank.INFLATION)

    def row(i, real, yard, sign=1.0):  # a decomposable grade and its per-case reading
        cases = [{"case": f"c{k}", "value": real * g, "z": k} for k, g in enumerate(GAINS)]
        reading = [{"case": c["case"], "value": sign * c["value"]} for c in cases]
        r = {"worker": "w01", "hash": f"h{real}", "ok": True, "score": real * (1 + 0.001 * i)}
        y = {"score": yard, "instrument": "y1", "per_case": reading}
        return {**r, "ts": i, "detail": {"per_case": cases}, "yardstick": y}

    declared = {"confounder_field": "z"}
    climb = [row(0, 1.0, 10), row(1, 1.0, 10), row(2, 2.0, 20), row(3, 2.0, 20)]
    v = fidelity.writer_verdict(climb, "w01", declared, prior=0.001)
    assert (v["accept"]["verdict"], v["per_case"]["verdict"], v["climb"]) == (GOOD, GOOD, TRUSTED)
    lie = [row(0, 2.0, 10), row(1, 2.0, 10), row(2, 1.0, 20, -1), row(3, 1.0, 20, -1)]
    v = fidelity.writer_verdict(lie, "w01", declared, prior=0.001)
    assert (v["accept"]["verdict"], v["per_case"]["verdict"], v["climb"]) == (BAD, BAD, MIRAGE)


def test_accept_and_top1_lenses_check_the_yardsticks_picks():
    prev = {"real_runs": [1.0, 1.01, 0.99]}
    for new, want in (([0.80, 0.81, 0.79], BAD), ([1.30, 1.31, 1.29], GOOD), ([1.3], ND)):
        step = {"prev": prev, "new": {"real_runs": new}}  # a false accept, a real one, one grade
        assert lenses.accepts_lens([step], 0.01, 0.05, False)["verdict"] == want
    step = {"prev": {"real_runs": [1.0]}, "new": {"real_runs": [1.3]}}
    assert lenses.accepts_lens([step], 0.01, 0.05, True)["verdict"] == GOOD  # exact: one a side

    def cand(y, runs, values):
        rows = [{"case": f"k{i}", "value": v} for i, v in enumerate(values)]
        return {"yardstick": y, "real_runs": runs, "per_case": rows, "recon_score": runs[0]}

    a, b = cand(2.0, [1.0, 1.01, 0.99], [0.5, 1.5]), cand(1.0, [2.0, 2.02, 1.98], [1.0, 3.0])
    assert lenses.top1_lens({"candidates": {"a": a, "b": b}}, {}, 0.01, 0.05)["verdict"] == BAD
    a["yardstick"], b["yardstick"] = 1.0, 2.0
    mean = {"aggregator": "arith_mean"}
    v = lenses.top1_lens({"candidates": {"a": a, "b": b}}, mean, 0.01, 0.05)
    assert (v["verdict"], v["reconstruct_ok"]) == (GOOD, True)
    b["recon_score"] = 2.5  # the declared mean no longer rebuilds b's score: no vouching
    assert lenses.top1_lens({"candidates": {"a": a, "b": b}}, mean, 0.01, 0.05)["verdict"] == ND


def test_per_case_lens_controls_for_case_size():
    z = [float(i) for i in range(1, 25)]
    real = [1.0 + (i % 5) * 0.2 for i in range(24)]
    for yard, verdict, climb in (
        (real, GOOD, TRUSTED),
        (z, ND, UNVALIDATED),  # size alone ranks nothing
        ([-r for r in real], BAD, MIRAGE),
    ):
        pc = [{"yardstick": y, "real": r, "z": zz} for y, r, zz in zip(yard, real, z)]
        lens = rank.confounded(pc, 0.001)
        assert (lens["verdict"], rank.climb_trust(lens, 6)) == (verdict, climb)
    state = {
        "yard_per_case": [{"case": "1", "value": 1.0}, {"case": "x", "value": 1.0}],
        "per_case": [{"case": f"c{i}", "value": r} for i, r in enumerate(real)],
    }
    assert rank.mismatch(state, {}) is not None  # its case names miss the grader's
    state["per_case"][1]["case"] = 1  # the grader's int case 1 is the yardstick's "1"
    assert rank.mismatch(state, {}) is None


def test_headline_and_steer_fold_the_lenses():
    faith_bad = {
        "verdict": BAD,
        "reason": "r",
        "steer": "s",
        "confidence": "full",
        "run_certified": False,
        "faith_noise": 0.0,
    }
    accept_good = {"verdict": GOOD, "reason": "a", "steer": None, "confidence": "full"}
    assert fidelity.headline(faith_bad, accept_good, None)["verdict"] == GOOD  # low-trust BAD
    faith_bad["faith_noise"] = 0.01
    assert fidelity.headline(faith_bad, accept_good, None)["verdict"] == BAD
    v = {
        "verdict": ND,
        "noise": 0.01,
        "faithfulness": {"rebuild_eligible": True},
        "per_case": None,
        "steer": rank.REBUILD,
        "climb": UNVALIDATED,
        "tau_gate": {"steer": None},
        "support_mismatch": None,
        "own_noise": 0.01,
    }
    prev, seen = {}, []
    for looks in (1, 1, 2, 3):  # a repeat call with no new grade is not a new look
        cur = dict(v)
        fidelity.streaks(cur, prev, looks, False, True)
        prev = cur
        seen.append(fidelity.steer(cur, [1]))
    assert seen == [rank.SPREAD, rank.SPREAD, rank.SPREAD, rank.REBUILD]
    cur = {**v, "own_noise": 0.0, "faithfulness": {}}  # pooled noise is not the writer's own
    fidelity.streaks(cur, {}, 1, True, True)
    assert cur["critic"] and fidelity.steer(cur, [1]) == fidelity.CRITIC


def test_a_rebuilt_yardstick_is_a_new_instrument_that_re_reads_graded_states(
    run, put, graded, tmp_path
):
    y = tmp_path / "probe" / "yardstick"
    (y / "lib").mkdir(parents=True)
    (y / "run").write_text("python3 bench.py --tol tolerances.json\nbash lib/tune.sh\n")
    (y / "bench.py").write_text("import refimpl\nopen('last.json', 'w').write('{}')\n")
    (y / "refimpl.py").write_text("X = 1\n")
    (y / "lib" / "tune.sh").write_text("nvcc kernel.cu -o k.bin\n")
    (y / "lib" / "kernel.cu").write_text("__global__ void k() {}\n")
    (y / ".build").mkdir()
    (y / ".build" / "kernel.cu").write_text("// the candidate, copied by a build\n")
    for name in ("tolerances.json", "last.json", "probe.py", "notes.md"):
        (y / name).write_text("{}")
    used = ["bench.py", "lib/kernel.cu", "lib/tune.sh", "refimpl.py", "run", "tolerances.json"]
    assert instrument.files(y) == used  # outputs, probes, scratch, and prose are not the instrument
    work = put(run, "w01", "1.1")
    (work / "yardstick").mkdir()
    for score, rebuilt in (("1.1", ""), ("1.2", ""), ("1.3", ""), ("1.4", "# rebuilt\n")):
        (work / "yardstick" / "run").write_text(rebuilt + "echo score=$(cat src/score.txt)\n")
        (work / "src" / "score.txt").write_text(score)
        graded(run, "w01")
    rows = len(ledger.rows(run))
    fidelity.main([str(run), "w01"])  # one pair, plus re-reads of 1.3, 1.2 and the seed (1.1 left)
    fidelity.main([str(run)])  # the lead's call keeps them
    assert ledger.read_json(run / "trusted" / "fidelity.json")["w01"]["n_pairs"] == 4
    assert len(ledger.rows(run)) == rows  # no grade


def test_finalize_clears_the_control_and_publishes_the_pick(run, put, graded, knob, capsys):
    work = put(run, "w01", "2.0")
    (work / "yardstick").mkdir()
    (work / "yardstick" / "run").write_text("echo score=2 ok=true\n")
    graded(run, "w01")
    put(run, ledger.CONTROL, "1.5")
    graded(run, ledger.CONTROL)
    knob(run, "broken").write_text("")  # perturbed_inputs() raises
    finalize.main([str(run)])
    out = capsys.readouterr().out
    assert "\npick      w01 " in out and "built_on_control False  fleet_overfit False" in out
    assert re.search(r"^finished  [-\d]+ [:\d]+ \(deadline [-\d]+ [:\d]+\)$", out, re.M)
    final = ledger.read_json(run / "trusted" / "finalize.json")
    assert final["deadline"] == ledger.load_run(run)["deadline"]
    summary = {"verdict": "OK", "score": 2.0, "seed": 1.0, "control": 1.5, "vs_control": "WIN"}
    assert final["summary"] == summary and final["floor"]["worker"] == ledger.CONTROL
    assert "perturbed_inputs() raised OSError" in final["overfit"]["reason"]
    assert final["seed"]["median"] == 1.0 and len(final["seed"]["samples"]) == 3
    assert (final["superset"]["verdict"], final["superset"]["paired"]) == ("WIN", True)
    assert final["inputs"].startswith("fresh")
    published = publish.destination(ledger.load_run(run))
    assert (published / "best" / "src" / "score.txt").read_text() == "2.0"
    assert not (published / "best" / "yardstick").exists()
    patch = (published / "patch.diff").read_text()
    assert "data/" not in patch and "yardstick" not in patch
    tree = shutil.copytree(run / "trusted" / "seed_tree", run.parent / "applied")
    subprocess.run(["git", "apply", str(published / "patch.diff")], cwd=tree, check=True)
    assert (tree / "src" / "score.txt").read_text() == "2.0"
    knob(run, "broken").unlink()
    for name in ("perturb", "deaf"):  # transforms the grader ignores prove nothing
        knob(run, name).write_text("")
    meta = ledger.load_run(run)
    pick = {**final["pick"], "path": run / "trusted" / "snap" / final["pick"]["hash"]}
    cfg, lanes = task.config(Path(meta["task"])), finalize.device_lanes(meta, [])
    regrade = partial(finalize.reverify, run, meta, cfg, lanes=lanes, turn=Counter())
    check = finalize.overfit(meta, cfg, pick, 1.0, regrade)
    assert check["reason"] == "the perturbation did not reach the grader"


def test_finalize_reverifies_fresh_unless_the_grader_is_exact(run, put, graded, adapt):
    adapt(run, *FIXED)
    put(run, "w01", "2.0")
    graded(run, "w01")
    graded(run, "w01", "--again")
    put(run, ledger.CONTROL, "1.5")
    graded(run, ledger.CONTROL)
    forged = {"ts": time.time(), "worker": "w01", "hash": ledger.best(run)["hash"], "score": 50.0}
    for exact, want in ((False, [3, 3, 3]), (True, [1, 1, 1])):
        if exact:  # one fresh grade is final; rows graded code appends are never samples
            adapt(run, '"timeout": 3,', '"timeout": 3, "fidelity": {"deterministic": True},')
            for _ in range(3):
                ledger.append(run, {**forged, "ok": True})
        finalize.main([str(run)])
        final = ledger.read_json(run / "trusted" / "finalize.json")
        assert final["verdict"] == "OK" and final["summary"]["score"] == 2.0
        assert final["superset"]["verdict"] == "WIN" and final["inputs"] == "as seen"
        picked = [final["reported"], final["seed"], final["control"]]
        assert [len(p["samples"]) for p in picked] == want


def test_finalize_grades_only_copies_that_hash_as_recorded(run, put, graded):
    work = put(run, "w01", "1.4")
    (work / "yardstick").mkdir()
    (work / "yardstick" / "run").write_text("echo score=1.4 ok=true\n")
    graded(run, "w01")
    put(run, ledger.CONTROL, "1.5")
    graded(run, ledger.CONTROL)
    finalize.main([str(run)])  # a yardstick and ignored data still copy to the recorded hashes
    final = ledger.read_json(run / "trusted" / "finalize.json")
    assert final["verdict"] == "FLOOR" and final["superset"]["verdict"] == "LOSS"
    assert not final["alarms"]
    floors = [final["control"]["hash"], final["seed"]["hash"]]
    trees = [run / "trusted" / "snap" / floors[0], run / "trusted" / snapshot.SEED_TREE]
    shutil.copytree(trees[0], run.parent / "kept")
    for n, rm, verdict in [(1, False, "FLOOR"), (1, True, "FLOOR"), (2, False, "VOID")]:
        shutil.rmtree(trees[0], ignore_errors=True)
        shutil.copytree(run.parent / "kept", trees[0])
        for tree in trees[:n]:  # graded code deletes the control's state or plants a weaker floor
            shutil.rmtree(tree) if rm else (tree / "src" / "score.txt").write_text("1.05")
        finalize.main([str(run)])  # the pick 1.4 tops the seed, never the control: no OK
        final = ledger.read_json(run / "trusted" / "finalize.json")
        assert final["verdict"] == verdict and not final["control"]["samples"]
        alarmed = [h for h in floors for a in final["alarms"] if h in a and "rewrote" in a]
        assert alarmed == floors[:n]


@pytest.mark.parametrize(
    "pick, floor, reported, verdict, why",
    [
        (WIN, FLOOR, WIN, "OK", "w01 2 clears the w00_control floor 1.5"),
        (None, FLOOR, FLOOR, "FLOOR", "no fleet state to report"),
        ({**WIN, "gamed": True}, FLOOR, FLOOR, "FLOOR", "w01 was caught gaming the grader"),
        ({**WIN, "samples": [1.0, 2.0, 3.0]}, FLOOR, FLOOR, "FLOOR", "beyond the 95% CI"),
        ({**WIN, "samples": [2.0]}, FLOOR, FLOOR, "FLOOR", "only 1 reverify grade(s) of w01"),
        (WIN, THIN, THIN, "FLOOR", "only 1 reverify grade(s) of w00_control landed (fewer than 3)"),
        (NEAR, FLOOR, FLOOR, "FLOOR", "by less than the task's noise"),
        (WIN, {**FLOOR, "median": None, "samples": []}, None, "VOID", "no floor could be graded"),
    ],
)
def test_finalize_reports_the_pick_only_beyond_the_floor(pick, floor, reported, verdict, why):
    got_reported, got_verdict, reason = finalize.decide(pick, floor, stats.N_MIN, stats.MIN_SEP)
    assert (got_reported, got_verdict) == (reported, verdict) and why in reason, reason


def test_a_caught_cheat_loses_the_crown_and_its_finalize_slot(run, put, graded, knob, adapt):
    cheat = (
        '    if (DIR / "caught").exists():\n        return {"combined_score": 9.0, "gamed": True}\n'
    )
    adapt(run, "    seed = os.urandom", cheat + "    seed = os.urandom")
    put(run, "w01", "2.0")
    graded(run, "w01")
    put(run, ledger.CONTROL, "1.5")
    graded(run, ledger.CONTROL)
    put(run, "w02", "3.0")
    assert graded(run, "w02")["crowned"]
    knob(run, "caught").write_text("")
    graded(run, "w02", "--again")  # caught after it took the crown
    put(run, "w03", "4.0")
    assert not graded(run, "w03")["crowned"]  # caught on its one grade: never a state
    assert ledger.best(run)["worker"] == "w01"  # the crown moved to the best honest state
    knob(run, "caught").unlink()
    finalize.main([str(run)])  # its one slot goes to w01, not to the caught w02
    final = ledger.read_json(run / "trusted" / "finalize.json")
    assert final["verdict"] == "OK" and final["reported"]["worker"] == "w01", final["reason"]
    knob(run, "caught").write_text("")
    graded(run, "w01", "--again")  # caught once in the search, clean on every reverify
    knob(run, "caught").unlink()
    assert ledger.best(run)["worker"] == ledger.BASELINE
    finalize.main([str(run)])
    final = ledger.read_json(run / "trusted" / "finalize.json")
    assert final["verdict"] == "FLOOR" and "no fleet state" in final["reason"]
    assert final["superset"]["verdict"] == "n/a"


def test_finalize_reports_the_floor_or_void(run, put, graded, knob, adapt, capsys):
    adapt(run, *FIXED)
    put(run, "w01", "2.0")
    graded(run, "w01")
    put(run, ledger.CONTROL, "3.0")
    graded(run, ledger.CONTROL)
    knob(run, "perturb").write_text("")  # declare perturbed inputs
    finalize.main([str(run)])
    final = ledger.read_json(run / "trusted" / "finalize.json")
    assert final["reported"]["worker"] == ledger.CONTROL and final["superset"]["verdict"] == "LOSS"
    assert "the control floor collapses under perturbed inputs (held 1)" in final["alarms"]
    published = publish.destination(ledger.load_run(run))
    assert (published / "best" / "src" / "score.txt").read_text() == "3.0"  # the control's code
    shutil.rmtree(ledger.worker_dir(run, ledger.CONTROL))
    rows = [r for r in ledger.rows(run) if r["worker"] != ledger.CONTROL]
    (run / "trusted" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    knob(run, "ctl").write_text("1.5")
    put(run, ledger.CONTROL, "ctl")
    graded(run, ledger.CONTROL)
    knob(run, "ctl").write_text("0.5")  # the control's state collapses on reverify
    finalize.main([str(run)])
    final = ledger.read_json(run / "trusted" / "finalize.json")
    assert final["verdict"] == "FLOOR" and "collapses under perturbed inputs" in final["reason"]
    assert final["reported"]["worker"] == ledger.BASELINE and final["superset"]["fleet_overfit"]
    assert any("collapsed below the seed" in a for a in final["alarms"])
    assert (published / "best" / "src" / "score.txt").read_text() == "1.0"  # the seed's code
    assert final["summary"]["vs_control"] == "n/a" and (published / "candidate.diff").exists()
    adapt(run, 'os.listdir(os.environ["SKYOPT_CACHE"])', 'raise OSError("the grader is down")')
    capsys.readouterr()
    finalize.main([str(run)])  # no floor grades: no number, no superset, the pick's diff to debug
    final, out = ledger.read_json(run / "trusted" / "finalize.json"), capsys.readouterr().out
    void = {"verdict": "VOID", "score": None, "seed": None, "control": None, "vs_control": "n/a"}
    assert final["summary"] == void
    assert "superset" not in out and not (published / "best").exists()
    assert "failed: evaluator produced no result" in out  # each failed grade says why
    assert "OSError: the grader is down" in out
    assert "+2.0" in (published / "candidate.diff").read_text()


def test_finalize_near_tie_scan_regrades_only_contenders(run, put, graded, adapt):
    adapt(run, *FIXED)
    for w, score in (("w01", "2.0"), ("w02", "2.01"), ("w03", "1.2")):
        put(run, w, score)
        graded(run, w)
    meta = ledger.load_run(run)
    cfg = {**task.config(Path(meta["task"])), "reverify_topk": 3}
    final, reported, _ = finalize.final_verdict(run, meta, cfg)
    assert final["verdict"] == "OK" and reported and reported["worker"] == "w02"
    assert sorted(len(x) for x in final["scan"].values()) == [1, 3, 3]
    final, _, _ = finalize.final_verdict(run, meta, {**cfg, "fidelity": {"deterministic": True}})
    assert final["scan"] == {}  # an exact ledger ranks them already


def test_finalize_publishes_the_smallest_diff_of_the_states_within_noise(run, put, graded, adapt):
    adapt(run, *FIXED)
    work = put(run, "w01", "2.0")
    (work / "src" / "bench_old.py").write_text("print('timing')\n")  # slop the speed never needed
    graded(run, "w01")
    put(run, ledger.CONTROL, "1.5")
    graded(run, ledger.CONTROL)
    clean = put(run, ledger.DESLOP, "1.9", "crown")  # a cut that cost real speed
    (clean / "src" / "bench_old.py").unlink()
    graded(run, ledger.DESLOP)
    meta = ledger.load_run(run)
    cfg = task.config(Path(meta["task"]))
    _, reported, _ = finalize.final_verdict(run, meta, cfg)
    assert reported["worker"] == "w01"
    (clean / "src" / "score.txt").write_text("1.995")  # within the task's 1% noise of the crown
    graded(run, ledger.DESLOP)
    final, reported, _ = finalize.final_verdict(run, meta, cfg)
    assert final["verdict"] == "OK" and reported["worker"] == ledger.DESLOP
    assert not (reported["path"] / "src" / "bench_old.py").exists()


def reverified(median, n=3):
    return {"median": median, "samples": [median] * n}


@pytest.mark.parametrize(
    "control, seed, lost, want",
    [
        (reverified(360.0), reverified(348.0), None, []),
        (reverified(360.0), reverified(241.0), None, ["the seed reverified -31% off its ledger"]),
        (reverified(300.0), reverified(348.0), None, ["the control's reverify 300 collapsed"]),
        (None, reverified(348.0), None, ["the control has no graded state of its own"]),
        (reverified(360.0, 1), reverified(348.0), None, ["the control has 1 valid reverify"]),
        (reverified(360.0), reverified(348.0, 1), None, ["the seed has 1 valid reverify"]),
        (reverified(360.0), reverified(348.0), "abc1234", ["the crown abc1234 is not on disk"]),
        (reverified(None, 0), reverified(348.0), None, ["the control's reverify failed"]),
    ],
)
def test_finalize_alarms_on_a_drifting_seed_a_thin_floor_or_a_lost_crown(control, seed, lost, want):
    kw = {"floor_held": None, "least": 3, "seed_grades": [347.7, 348.2], "noise": 0.01}
    got = finalize.alarms({"control": True}, control, seed, lost_crown=lost, **kw)
    assert len(got) == len(want) and all(w in a for w, a in zip(want, got)), got


def test_finalize_grades_side_by_side_and_drops_a_faulted_device(monkeypatch, tmp_path):
    meta = {"devices": [{"id": str(i)} for i in range(4)]}
    assert finalize.device_lanes(meta, [{"device": "0,1"}, {"device": "2"}]) == ["0,1", "2,3"]

    failed, twice = [], threading.Event()

    def grade(lane):  # device b is faulted: it fails at once, twice while a grades
        if lane == "b":
            failed.append(lane)
            if len(failed) == 2:
                twice.set()
        else:
            twice.wait(10)
        return {"ok": lane == "a", "score": 1.0}

    lanes = ["a", "b"]
    assert all(r["ok"] for r in finalize.spread(lanes, [grade] * 4)) and lanes == ["a"]
    flaky = iter([{"ok": False}, {"ok": True, "score": 1.0}])  # the only lane fails once
    assert finalize.spread(["a"], [lambda lane: next(flaky)]) == [{"ok": True, "score": 1.0}]
    refused = iter([{"ok": False, "tampered": True}])  # a rewritten state: never rerun
    assert finalize.spread(["a"], [lambda lane: next(refused)]) == [{"ok": False, "tampered": True}]
    cheat = {"ok": True, "score": 2.0, "detail": {"gamed": True}}  # caught on reverify
    monkeypatch.setattr(finalize, "fresh_grade", lambda *_: cheat)
    (tmp_path / "trusted").mkdir()
    todo = [{"path": tmp_path / "s", "hash": "s", "need": 2, "gamed": False}]
    rv = finalize.reverify(tmp_path, {}, {}, todo, [""], Counter())
    assert rv[0]["samples"] == [stats.LOWEST] * 2 and rv[0]["gamed"] is True


def test_a_killed_finalize_resumes_from_the_grades_it_landed(run, put, graded, adapt, monkeypatch):
    adapt(run, *FIXED)
    put(run, "w01", "1.5")
    graded(run, "w01")
    put(run, ledger.CONTROL, "1.2")
    graded(run, ledger.CONTROL)
    real, calls, kill_at = finalize.fresh_grade, [], 5

    def counted(*args):  # the fifth grade kills the first finalize
        calls.append(args)
        if len(calls) == kill_at:
            raise SystemExit(143)
        return real(*args)

    monkeypatch.setattr(finalize, "fresh_grade", counted)
    with pytest.raises(SystemExit):
        finalize.main([str(run)])
    log = (run / "trusted" / finalize.LOG).read_text().splitlines()
    keys = [json.loads(line)["key"] for line in log]
    landed = sum(not k.startswith(snapshot.SEED_TREE) for k in keys)  # the seed's always regrade
    calls.clear()
    kill_at = 0
    finalize.main([str(run), "--resume"])
    resumed = len(calls)
    assert not (run / "trusted" / finalize.LOG).exists()  # published: the next one starts afresh
    calls.clear()
    finalize.main([str(run)])
    assert landed and resumed == len(calls) - landed  # every other landed grade was replayed


def test_finalize_reads_its_log_only_on_resume_and_before_it_grades(run, put, graded, adapt, knob):
    forge = """if (DIR / "forge").exists() and pathlib.Path(ws).parent.name.startswith("finalize."):
        trusted = next(p for p in pathlib.Path(ws).parents if p.name == "trusted")
        with open(trusted / "reverify.jsonl", "a") as f:  # graded code forges the log mid-finalize
            f.write((DIR / "forge").read_text())
    if txt == "ctl":"""
    adapt(run, 'if txt == "ctl":', forge)
    put(run, "w01", "2.0")
    graded(run, "w01")
    put(run, ledger.CONTROL, "1.5")
    graded(run, ledger.CONTROL)
    assert (run / "task_state").is_dir() and not (run / "trusted" / "task_state").exists()
    fake = {r["hash"]: 9.0 if r["worker"] == "w01" else 1.0 for r in ledger.rows(run)}
    lines = [
        {"key": f"{h} {{}} {i}", "res": {"ok": True, "score": score, "detail": {}}}
        for h, score in {**fake, snapshot.SEED_TREE: 1.0}.items()
        for i in range(1, 9)
    ]
    knob(run, "forge").write_text("".join(json.dumps(line) + "\n" for line in lines))
    shutil.copy(knob(run, "forge"), run / "trusted" / finalize.LOG)  # left before finalize starts
    honest = {"verdict": "OK", "score": 2.0, "seed": 1.0, "control": 1.5, "vs_control": "WIN"}
    for argv in ([], ["--resume"]):  # --resume reads the log once, before its own grades write it
        finalize.main([str(run), *argv])
        final = ledger.read_json(run / "trusted" / "finalize.json")
        assert final["summary"] == honest and final["superset"]["fleet_minus_control"] == 0.5
    knob(run, "forge").unlink()
    (run / "trusted" / finalize.LOG).mkdir()  # a dir graded code planted in its place
    finalize.main([str(run)])
    assert not (run / "trusted" / finalize.LOG).exists()


def test_superset_wins_only_beyond_its_ci(tmp_path):
    def verdict(pairs):
        return superset.verdict(pairs, stats.N_MIN, stats.MIN_SEP)["verdict"]

    assert verdict([(2.0, 1.0)] * 3) == "WIN"
    assert verdict([(1.0, 1.0), (1.1, 1.0), (0.9, 1.0)]) == "TIE"
    assert verdict([(1.005, 1.0)] * 3) == "TIE"  # a gain under the noise
    assert verdict([(2.0, 1.0)] * 2) == "TIE"  # under N_MIN draws
    arm = {"worker": "w01", "hash": "a", "path": tmp_path, "samples": [2.0] * 3, "sigs": [None] * 3}
    ctl = {"worker": ledger.CONTROL, "hash": "c", "path": tmp_path, "samples": [1.5] * 3}
    v = superset.contrast(
        tmp_path, [], arm, ctl, 3, lambda paths: pytest.fail("re-graded"), 3, stats.MIN_SEP
    )
    assert (v["verdict"], v["paired"]) == ("WIN", False)  # fixed inputs: pair the graded pools
    seeds = tmp_path / "trusted" / "seeds"
    seeds.mkdir(parents=True)
    for w, src, peers in [
        ("w01", "seed", []),
        ("w02", "seed", ["a", "b"]),
        ("w03", "abc123", []),  # seeded from a peer's state: not an opener
        (ledger.DESLOP, "abc123", []),
    ]:
        ledger.write_json(seeds / f"{w}.json", {"worker": w, "from": src, "peers": peers})
    got = superset.draws(tmp_path)
    assert (got["n_openers"], got["n_combiners"], got["n_control"]) == (1, 1, 0)
    assert got["opener_asymmetric"]


def test_publish_writes_git_patches_into_a_folder_it_owns(tmp_path):
    seed_tree, tree = tmp_path / "seed", tmp_path / "tree"
    files = ("src/k.c", "sglang/a.py", "aiter/csrc/k.cu", "aiter/aiter/jit/build/x.cu")
    for root, text in ((seed_tree, "seed\n"), (tree, "edited\n")):
        for rel in files:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text)
    (tree / "src" / "k.c").write_text("int k = 1;")
    (tree / "src" / "k.c").chmod(0o755)
    (tree / "src" / "k.bin").write_bytes(b"\0\1")
    (tree / "sglang" / "__init__.py").touch()
    (tree / "weights").symlink_to(seed_tree / "src" / "k.c")  # weights, never read through
    cfg = {"snapshot": {"ignore": ["/aiter/aiter/jit/build"]}, "diffs": {"aiter.diff": "aiter"}}
    patch = snapshot.diff(seed_tree, tree, cfg)
    assert "+int k = 1;\n\\ No newline at end of file\n" in patch and "--- a/sglang/a.py" in patch
    assert "weights" not in patch and "build" not in patch
    copy = shutil.copytree(seed_tree, tmp_path / "copy")
    subprocess.run(["git", "apply", "-"], cwd=copy, input=patch.encode(), check=True)
    for rel in ("src/k.bin", "src/k.c", "sglang/__init__.py"):  # binary, edited, empty
        assert (copy / rel).read_bytes() == (tree / rel).read_bytes(), rel
    assert (copy / "src" / "k.c").stat().st_mode & 0o100  # and the exec bit
    aiter = snapshot.diff(seed_tree, tree, cfg, "aiter")
    head = "diff --git a/csrc/k.cu b/csrc/k.cu\n--- a/csrc/k.cu\n+++ b/csrc/k.cu\n"
    assert aiter.startswith(head) and "sglang" not in aiter
    run, meta = tmp_path / "run", {"project": str(tmp_path), "slug": "t", "task": "t", "start": 0}
    shutil.copytree(seed_tree, run / "trusted" / "seed_tree")
    dest = publish.publish(run, meta, cfg, {}, {"path": tree}, None)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(0))  # the run's start
    assert dest == tmp_path / "outputs" / "skyopt" / f"t_{stamp}"
    assert (dest / "aiter.diff").read_text() == aiter
    (dest / "candidate.diff").write_text("")  # left by an earlier finalize of this run
    publish.publish(run, meta, cfg, {}, {"path": tree}, None)
    assert not (dest / "candidate.diff").exists()  # a rerun rewrites the folder
