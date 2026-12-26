"""Lead tools: the status digest and its triggers, the endgame, seeding, and retention."""

import itertools
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from skydiscover.skyopt import finalize, seed, status
from skydiscover.skyopt.core import ledger, publish, task, triggers
from skydiscover.skyopt.core.lenses import BAD

NOISE = 0.01  # the noise floor of a task that declares none
TICK = itertools.count(1)


def slot(run, w, **sig):
    """A writer seeded from the seed tree at ts 0, with this signal.json."""
    ledger.worker_dir(run, w).mkdir(parents=True, exist_ok=True)
    (ledger.worker_dir(run, w) / "signal.json").write_text(json.dumps(sig))
    (run / "trusted" / "seeds").mkdir(parents=True, exist_ok=True)
    ledger.write_json(run / "trusted" / "seeds" / f"{w}.json", {"from": "seed", "ts": 0.0})


def row(w, score, h=None, **extra):
    return {"worker": w, "hash": h or f"{w}-{score}", "score": score, "ok": True, **extra}


def landed(*rows):
    return [{**r, "ts": next(TICK)} for r in rows]


def retire(run, rs, ids, spared=(), now=None, exact=False, depth=1):
    now = time.time() if now is None else now
    return triggers.retirees(
        run, rs, ids, set(spared), noise=NOISE, now=now, exact=exact, depth=depth
    )


def case_row(worker, h, **cases):
    detail = {"per_case": [{"case": k, "value": v} for k, v in cases.items()]}
    return {"worker": worker, "hash": h, "ok": True, "score": 1.0, "detail": detail}


def fleet(run):
    """(ids, rows): six writers on one family, w01 crowned and w05 deepening it, 5-minute grades."""
    ids = ["w01", "w02", "w03", "w04", "w05", "w06"]
    for w in ids:
        slot(run, w, family="algorithm")
    deepen = {"from": "seed", "ts": 0.0, "deepen": {"hash": "w01-1.5", "ts": 0.0}}
    ledger.write_json(run / "trusted" / "seeds" / "w05.json", deepen)
    ledger.write_json(run / "trusted" / "best.json", {"worker": "w01", "hash": "w01-1.5"})
    rs = landed(*[row(ledger.BASELINE, 1.0, "base")] * 2, *[row("w01", 1.5)] * 2)
    rs += landed(*[row("w02", 1.0)] * 6, *[row("w03", 1.01)] * 2, row("w04", 1.05, "h4"))
    rs += landed(*[row("w05", 1.5)] * 3)  # 3 of the deepen's 4 grades, none beyond the crown
    rs += landed(row("w06", 1.3), row("w06", 1.3), row("w06", 1.0))  # flat, but it holds a C
    return ids, [{**r, "seconds": 300.0} for r in rs]


def test_protection_needs_a_valley_and_renews_only_on_progress(tmp_path):
    for w, structural in (("w01", True), ("w02", True), ("w03", False), ("w04", False)):
        slot(tmp_path, w, structural=structural)
    (tmp_path / "decisions.md").write_text("- 10:00 protect w03: explorer\nprotect w04: deepen\n")
    (ledger.worker_dir(tmp_path, "w04") / "brief.md").write_text("protected: build it out\n")
    rs = landed(row("w02", 2.1, crowned=True), row("w03", 1.2, crowned=True))  # lapse at 2
    rs += landed(row("w03", 1.2004), row("w02", 2.1), row("w01", 2.0), row("w01", 1.5))
    _, line, over = triggers.protection(tmp_path, rs, ["w01", "w02", "w03", "w04"], 4, NOISE)
    assert line == "protected 2/4; flat fleet grades, lapse at 2: w01 0, w03 4 lapsed, w04 0"
    assert over is None  # w02 flags at its best; w03's best is sub-noise
    flat = rs + landed(row("w01", 1.5), row("w02", 2.1))
    climb = rs + landed(row("w01", 1.6), row("w02", 2.1))
    assert "w01" not in triggers.protection(tmp_path, flat, ["w01"], 4, NOISE)[0]
    assert "w01" in triggers.protection(tmp_path, climb, ["w01"], 4, NOISE)[0]
    with open(tmp_path / "decisions.md", "a") as f:
        f.write("- 10:05 protect w02: rewrite\n")
    (ledger.worker_dir(tmp_path, "w02") / "brief.md").write_text("protected: rewrite\n")
    _, _, over = triggers.protection(tmp_path, climb, ["w01", "w02", "w04"], 4, NOISE)
    assert over == "protection over the cap: 3 of 4 (cap 2): unprotect w01"
    with open(tmp_path / "decisions.md", "a") as f:
        f.write("- 10:10 unprotect w02: matured\n")
    assert "w02" not in triggers.protection(tmp_path, climb, ["w01", "w02", "w04"], 4, NOISE)[0]


def test_retirees_are_writers_without_a_confirmed_gain(tmp_path):
    ids, rs = fleet(tmp_path)
    assert retire(tmp_path, rs, ids, {"w01"}) == [
        "retire candidate: w02 (its last 6 grades sit at the baseline)",
        "retire candidate: w03 (one state graded twice at the baseline)",
        "confirm first: w04 (re-grade h4 with --again)",
    ]
    assert len(retire(tmp_path, rs, ids, {"w01"}, exact=True)) == 2  # exact: w04 holds a C
    rs += landed(row("w04", 1.0, "h4"), row("w05", 1.5))
    assert retire(tmp_path, rs, ["w04"]) == [
        "retire candidate: w04 (no confirmed gain 100 minutes after its spawn)"
    ]
    lift = landed(case_row("w04", "c1", a=1.0), case_row("w04", "c2", a=1.3))  # flat, case a rose
    assert retire(tmp_path, rs + lift, ["w04"]) == [
        "confirm first: w04 (its last grade lifted a; re-grade c2 with --again)"
    ]
    slot(tmp_path, "w07")
    slow = landed(*(row(w, 1.0, seconds=3000.0) for w in (ledger.BASELINE, "w07")))
    assert retire(tmp_path, slow, ["w07"], now=triggers.ZERO_WORK_S) == []  # waits 3 slow grades
    assert retire(tmp_path, slow, ["w07"], now=9000.0) == [
        "retire candidate: w07 (no confirmed gain 150 minutes after its spawn)"
    ]
    assert retire(tmp_path, slow, ["w07"], now=9000.0, depth=2) == []  # 2 writers to a lane


FLOPPED = ["deepen flopped: w05 (4 grades since adopting w01-1.5, none beat it)"]
FEW = "few families: 1 < 2; move w02 (behind w01 on algorithm) to an untried family"
FROZEN = (
    "frozen fleet: retire w02 (log `retire w02: frozen fleet`), then spawn an explorer "
    "from the crown on a new family"
)


@pytest.mark.parametrize(
    "trigger, args, retired, want",
    [
        (triggers.deepen_flopped, (NOISE,), 0, FLOPPED),
        (triggers.few_families, ({"w01"}, 2), 0, FEW),
        (triggers.frozen_fleet, ({"w01"}, 4, [], 1000.0, 1), 0, FROZEN),  # 3 grades: 15 minutes
        (triggers.frozen_fleet, ({"w01"}, 4, [], 1000.0, 2), 0, None),  # 2 writers a lane: 30
        (triggers.frozen_fleet, ({"w01"}, 4, [], 1000.0, 1), 8, None),  # 8 retires a run at most
    ],
)
def test_fleet_triggers_flag_a_flopped_deepen_few_families_and_a_frozen_fleet(
    tmp_path, trigger, args, retired, want
):
    ids, rs = fleet(tmp_path)
    rs += landed(row("w05", 1.5))  # the deepen's 4th grade
    log = "".join(f"- 10:0{i} retire w1{i}: frozen fleet\n" for i in range(retired))
    (tmp_path / "decisions.md").write_text(log)
    assert trigger(tmp_path, rs, ids, *args) == want


def test_triggers_follow_the_seed_lines_each_win_edits(tmp_path):
    (tmp_path / "task").mkdir()  # its CONFIG says which paths are state
    (tmp_path / "task" / "evaluator.py").write_text("CONFIG = {}\n")
    ledger.write_json(tmp_path / "run.json", {"task": str(tmp_path / "task")})
    seed = tmp_path / "trusted" / "seed_tree"
    (seed / "src").mkdir(parents=True)
    text = "".join(f"line {i}\n" for i in range(8))
    (seed / "src" / "k.c").write_text(text)
    (seed / "src" / "old.c").write_text("old\n")

    def snap(h):  # a retained state that starts as the seed tree
        return shutil.copytree(seed, tmp_path / "trusted" / "snap" / h) / "src"

    def state(w, h, at, score):  # a retained state that rewrites seed line `at`, graded twice
        (snap(h) / "k.c").write_text(text.replace(f"line {at}\n", f"faster {at}\n"))
        return landed(row(w, score, h), row(w, score, h))

    for w, fam in (("w01", "algorithm"), ("w02", "layout"), ("w03", "caching")):
        slot(tmp_path, w, family=fam)
    rs = landed(row(ledger.BASELINE, 1.0, "base"), row(ledger.BASELINE, 1.0, "base"))
    rs += state("w01", "aaaa0001", 0, 1.5) + state("w02", "bbbb0002", 5, 1.4)
    rs += state("w03", "cccc0003", 0, 1.3)  # on w01's line: it cannot stack with w01
    ledger.write_json(tmp_path / "trusted" / "best.json", {"worker": "w01", "hash": "aaaa0001"})
    ids = ["w01", "w02", "w03"]
    won = triggers.wins(tmp_path, rs, ids, {}, NOISE, False)
    kept = triggers.disjoint(tmp_path, won)
    assert triggers.combine_starved(tmp_path, rs, ids, kept) == (
        "combine starved: disjoint wins (w01, w02): "
        "<python> -m skydiscover.skyopt.seed <run> <id> --from aaaa0001 --peers bbbb0002"
    )
    assert triggers.cross_seed(tmp_path, rs, ids, set(), won) == (
        "cross-seed: aaaa0001 (w01 1.5, n=2) to one of w02"
    )
    assert triggers.convergence(tmp_path, rs, ids) is None  # one line, two families: a spread
    for w in ("w02", "w03"):
        slot(tmp_path, w, family="Algorithm")
    assert triggers.convergence(tmp_path, rs, ids) == "convergence: w01, w03 on algorithm"
    lie = triggers.wins(tmp_path, rs, ids, {"w02": {"verdict": BAD}}, NOISE, False)
    assert triggers.combine_starved(tmp_path, rs, ids, triggers.disjoint(tmp_path, lie)) is None
    cross = {"from": "seed", "ts": 0.0, "cross": ["aaaa0001"]}  # w02 took w01's win
    ledger.write_json(tmp_path / "trusted" / "seeds" / "w02.json", cross)
    assert triggers.combine_starved(tmp_path, rs, ids, kept) is None  # w02's work holds both
    slot(tmp_path, "w02")
    slot(tmp_path, "w04")
    combiner = {"from": "aaaa0001", "peers": ["bbbb0002"], "ts": time.time()}
    ledger.write_json(tmp_path / "trusted" / "seeds" / "w04.json", combiner)
    assert triggers.combine_starved(tmp_path, rs, ids, kept) is None
    rs += landed(*[row("w04", 1.505, "dddd0004")] * 3)  # 3 of its 4 grades to fold one peer
    assert triggers.combine_without_lift(tmp_path, rs, ["w04"], NOISE) == []
    rs += landed(row("w04", 1.505, "dddd0004"))
    assert triggers.combine_without_lift(tmp_path, rs, ["w04"], NOISE) == [
        "combine without lift: w04 best 1.5050 vs best parent 1.5000"
    ]
    (snap("eeee0005") / "old.c").unlink()  # a state that only deletes a seed file
    (snap("ffff0006") / "old.c").write_text("new\n")
    cut, edit = (triggers.edits(tmp_path, h) for h in ("eeee0005", "ffff0006"))
    assert triggers.overlap(cut, edit)
    won = [("w05", {"hash": "eeee0005"}, "C")]
    assert triggers.disjoint(tmp_path, won) == [("w05", {"hash": "eeee0005"})]  # its edits count
    pair = ["w01", "w03"]  # one family, one seed line
    assert triggers.convergence(tmp_path, rs, pair) == "convergence: w01, w03 on algorithm"
    shutil.rmtree(tmp_path / "trusted" / "snap" / "cccc0003")  # w03's best, evicted
    triggers.edits.cache_clear()
    assert triggers.edits(tmp_path, "cccc0003") is None
    assert triggers.convergence(tmp_path, rs, pair) is None


def test_digest_shows_live_slots_their_verdicts_and_declared_regions(
    run, put, graded, capsys, monkeypatch
):
    monkeypatch.setenv(status.SESSION, "s1")
    monkeypatch.setenv(status.PID, str(os.getpid()))
    for w, score in (("w01", "2.0"), ("w02", "2.5")):
        put(run, w, score)
        graded(run, w)
    (run / "trusted" / "stops").mkdir()
    (run / "trusted" / "stops" / "w01.released").touch()  # loop_guard let it go after its grade
    sig = {"stage": "climb", "family": "layout", "region": "hist"}
    (ledger.worker_dir(run, "w02") / "signal.json").write_text(json.dumps(sig))
    profile = {"decode": 60, "hist": 25, "x": 15}  # percent; only declared regions count
    (ledger.worker_dir(run, "w02") / "profile.json").write_text(json.dumps(profile))
    seed.main([str(run), "w01", "--device", "0"])
    lie = {"verdict": BAD, "confidence": "full", "reason": "anti-tracks", "looks": 9}
    ledger.write_json(run / "trusted" / "fidelity.json", {"w02": lie})
    (run / "trusted" / "tmp" / f"w02.{os.getpid()}.a").mkdir(parents=True)  # a grade in flight
    capsys.readouterr()
    status.main([str(run)])
    out = capsys.readouterr().out
    assert ledger.read_json(run / "trusted" / "lead.json")["session"] == "s1"
    endgame = r"wind down at .* \(in \d\.\dh\); writers not done: w01 w02; dead slots: w01$"
    assert re.search(endgame, out, re.M)
    assert "queue    1 grade(s) in flight" in out
    w01 = next(line for line in out.splitlines() if line.startswith("w01@0 "))
    assert re.search(r"\sp\s", w01)  # its one grade clears the baseline by twice the noise
    assert re.search(r"^fidelity w01 +UNKNOWN +-> ", out, re.M) and "lying yardstick: w02" in out
    first = [out.index(k) for k in ("- dead slot: w01 ", "lying", "fidelity w01", "w01@0 ")]
    assert first == sorted(first)  # the triggers, dead slots first, and steers before the writers
    assert "region   hist  share 0.25  staffed_by w02" in out and "decode" not in out
    assert "region   pmax  share unprofiled  staffed_by UNSTAFFED" in out
    (run / "decisions.md").write_text("- 10:00 retire w02: duplicate of w01\n")
    status.main([str(run)])
    out = capsys.readouterr().out
    assert "retired  w02" in out and not re.search(r"^w02 ", out, re.M) and "lying" not in out
    other = subprocess.Popen(["claude", "60"], executable="sleep")  # another session's live lead
    ledger.write_json(run / "trusted" / "lead.json", {"session": "s0", "pid": other.pid})
    with pytest.raises(SystemExit, match="still leads this run: stand down"):
        status.main([str(run)])
    other.kill()
    other.wait()
    assert ledger.read_json(run / "trusted" / "lead.json")["session"] == "s0"  # left as it was
    monkeypatch.delenv(status.PID)
    status.main([str(run)])  # a person's or another tool's digest
    assert ledger.read_json(run / "trusted" / "lead.json") == {"session": "s0", "pid": other.pid}


def test_the_hooks_mirror_the_package(tmp_path, hooks):
    assert hooks.loop.CONTROL == ledger.CONTROL
    lines = ["- 12:30 stop w01: wind-down", "* stop w02", "stop w03", "12:30 unstop w04"]
    (tmp_path / "decisions.md").write_text("\n".join(lines) + "\n")
    stops = ledger.decided(tmp_path, "stop")
    for w in ("w01", "w02", "w03", "w04"):
        assert hooks.loop.stopped(tmp_path, w) == (stops[w] is not None), w
    meta = {"task": "t", "project": str(tmp_path), "slug": "s", "start": time.time() - 60}
    final = {"ts": time.time()}
    (tmp_path / "trusted").mkdir()
    ledger.write_json(tmp_path / "run.json", meta)
    ledger.write_json(tmp_path / "trusted" / "finalize.json", final)  # as finalize.main does
    publish.publish(tmp_path, meta, {}, final, None, None)
    assert hooks.loop.finalized(tmp_path)


def test_region_shares_count_what_the_crown_left_and_decay_where_its_writers_stall():
    rs = [
        case_row(ledger.BASELINE, "b", parse=1.0, plan=1.0),
        case_row("w01", "c", parse=10.0, plan=1.0),
    ]
    keys, crown = {"parse", "plan"}, {"hash": "c"}
    left = status.remaining({"parse": 0.5, "plan": 0.5}, keys, rs, crown, {}, 0.0)
    assert (round(left["parse"], 2), round(left["plan"], 2)) == (0.09, 0.91)
    geo = status.remaining({}, keys, rs, crown, {"aggregator": "geomean"}, 0.0)  # top: noise left
    assert (round(geo["parse"], 4), round(geo["plan"], 4)) == (0.0043, 0.9957)
    stalled = [
        {**case_row("w02", f"s{i}", parse=10.05, plan=1.0), "region": "parse"} for i in range(6)
    ]
    assert status.gainless(rs + stalled, NOISE) == {"parse": 6, "plan": 0}  # plan: nobody on it


def test_regression_and_plateau_triggers_need_replicated_evidence():
    crown = {"worker": "w01", "hash": "c"}
    rs = [case_row("w01", "c", a=1.0)] * 2 + [case_row("w02", "o", a=1.0004)]
    assert triggers.per_case_regression(rs, crown, {}, 0.01) is None  # one jittery grade
    rs += [case_row("w02", "o", a=1.5)] * 2
    found = triggers.per_case_regression(rs, crown, {}, 0.01)
    assert found.startswith("per-case regression: crown c")
    old = [case_row("w01", "c0", a=0.5)] * 4  # the crown writer's states before it led
    lead = [case_row("w01", "c", a=2.0)] * 2 + [case_row("w02", "o", a=1.5)] * 2  # the crown leads
    assert triggers.per_case_regression(old + lead, crown, {}, 0.01) is None
    rows = [row("w01", 1.0, "h", ts=t, crowned=t in (0, 2)) for t in range(7)]  # crown gap 2
    assert triggers.plateau(rows, 10.0) is None  # flat 4 = twice the median gap
    assert triggers.plateau(rows + [row("w01", 1.0, "h", ts=7)], 10.0).startswith("plateau")


def test_seed_takes_writer_ids_keeps_the_control_bare_and_pins_devices(run, put, graded, capsys):
    with pytest.raises(SystemExit, match="not a retained state"):
        seed.main([str(run), "w01", "--peers", "abcdef0"])
    with pytest.raises(SystemExit, match="not a worker id"):
        seed.main([str(run), "combiner1"])  # status.py could never parse its protect lines
    with pytest.raises(SystemExit, match="bare control"):
        seed.main([str(run), ledger.CONTROL, "--from", "crown"])
    put(run, "w01", "1.5")  # a retry with the same id seeds cleanly
    capsys.readouterr()
    seed.main([str(run), "w01", "--device", "0"])
    assert capsys.readouterr().out.startswith("pin: ")
    graded(run, "w01")  # the crown, on one grade: a provisional win
    assert ledger.rows(run)[-1]["device"] == "0"
    crown = ledger.best(run)["hash"]
    for w in ("w02", "w03", "w04"):
        seed.main([str(run), w, "--from", "crown"])
    out = capsys.readouterr().out
    assert f"seeded w02 from crown {crown}" in out
    assert ledger.seed_record(run, "w02")["from"] == crown
    assert "warning: 2 of 4 writers already build on crown" in out
    (ledger.worker_dir(run, "w02") / "work" / "src" / "score.txt").write_text("1.01")
    h = graded(run, "w02")["hash"]
    seed.main([str(run), "w03", "--peers", h])
    out = capsys.readouterr().out
    assert f"warning: {h} is neither confirmed (C) nor a provisional" in out
    assert f"cross-seed {h} -> " in out
    seed.main([str(run), "w02", "--peers", crown])
    assert ledger.seed_record(run, "w02")["deepen"]["hash"] == crown
    assert f"deepen {crown} -> " in capsys.readouterr().out
    put(run, ledger.CONTROL, "3.0")
    lead = graded(run, ledger.CONTROL)["hash"]  # the control leads: a deepen may adopt its state
    seed.main([str(run), "w04", "--peers", lead])
    assert ledger.seed_record(run, "w04")["deepen"]["hash"] == lead
    (run / "trusted" / "tmp" / f"w01.{os.getpid()}.a").mkdir(parents=True)  # a grade in flight
    capsys.readouterr()
    seed.main([str(run), "w01", "--peers", f"{h},{lead}"])  # two at once: a combine
    out = capsys.readouterr().out
    assert "warning: w01 holds the crown" in out and "warning: w01 has a grade in flight" in out
    assert ledger.seed_record(run, "w01")["peers"] == sorted([h, lead])


def test_retention_ranks_by_lcb_keeps_every_best_and_live_rings(tmp_path, monkeypatch):
    lucky = landed(row("w01", 1.095, "lucky"), *[row("w02", x, "sure") for x in (1.08, 1.09, 1.1)])
    assert ledger.states(lucky)[0]["hash"] == "sure"
    snaps, now, rows = tmp_path / "trusted" / "snap", time.time(), []
    for w, t0, top in (("w01", now - 7 * 3600, 1.0), ("w02", now, 2.0)):  # w01 went quiet
        for i in range(5):
            (snaps / f"{w}h{i}").mkdir(parents=True)
            r = {"worker": w, "hash": f"{w}h{i}", "ok": True, "ts": t0 + i, "bytes": 10}
            rows.append(r | {"score": top - i / 10})
    (snaps / "orphan").mkdir()  # stored by a grade killed before its row landed
    copy = tmp_path / "trusted" / "tmp" / f"w03.{os.getpid()}.a"  # a live grade of w01h3
    copy.mkdir(parents=True)
    (copy / "hash").write_text("w01h3")
    ledger.retain(tmp_path, rows, 1000, 1200, 1)  # a quiet worker keeps its best, a live its ring
    kept = ["orphan", "w01h0", "w01h3", "w02h0", "w02h1", "w02h2", "w02h3", "w02h4"]
    assert sorted(p.name for p in snaps.iterdir()) == kept  # a young orphan may be mid-grade
    shutil.rmtree(copy)  # that grade ended
    monkeypatch.setattr(ledger.time, "time", lambda: now + 2 * 600 + ledger.ORPHAN_S + 1)
    ledger.retain(tmp_path, rows, 40, 1200, 1)  # top-3 LCB hold 30 bytes; rings go before bests
    assert sorted(p.name for p in snaps.iterdir()) == ["w01h0", "w02h0", "w02h1", "w02h2"]


def test_the_wind_down_leaves_finalize_its_time(run, put, graded, knob):
    meta = {**ledger.load_run(run), "devices": []}
    cfg, rs = task.config(Path(meta["task"])), [{**r, "seconds": 60.0} for r in ledger.rows(run)]
    secs, grades, _ = finalize.cost(run, meta, cfg, rs)
    assert (secs, grades) == (900.0, 15)  # a pick and a control assumed
    two = {**meta, "devices": [{"id": "0"}, {"id": "1"}]}
    secs, _, lanes = finalize.cost(run, two, cfg, rs)
    assert (secs, lanes) == (480.0, 2)  # 9 grades take 5 rounds, then 6 take 3
    now = time.time()
    meta["deadline"] = now + 900 + 5 * 60 + 75  # finalize and five agents' last grades fit, barely
    by = time.strftime("%H:%M:%S", time.localtime(meta["deadline"] - 900 - finalize.SLACK_S))
    line, _ = finalize.endgame(run, meta, cfg, rs, now)
    assert line.endswith(f"now; start finalize by {by}")
    meta["deadline"] += 3600
    _, wind = finalize.endgame(run, meta, cfg, rs, now)
    assert wind % 60 == 0  # a whole minute, as printed
    for w, score in (("w01", "2.0"), (ledger.CONTROL, "1.5")):
        put(run, w, score)
        graded(run, w)
    rs = [
        {**r, "seconds": 60.0 if r["worker"] == ledger.BASELINE else 4.0} for r in ledger.rows(run)
    ]
    before, _, _ = finalize.cost(run, meta, cfg, rs)
    knob(run, "perturb").write_text("")  # two transforms
    after, _, _ = finalize.cost(run, meta, cfg, rs)
    assert after - before == 2 * finalize.PERTURB_N * (4.0 + 60.0)  # each re-measures the seed
