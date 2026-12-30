"""hotswap.engine, launch and jobqueue: submits, starting and stopping engines, and the queue."""

import contextlib
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from skydiscover.skyopt.hotswap import engine, jobqueue, launch

APPLY, REVERT, RESTART = "hotswap_apply", "hotswap_revert", ["stop", "start"]
SIGTERM = "Interrupted: SIGTERM"


def held(*swaps):
    """vLLM's swaps: the API server holds requests off around each."""
    return [call for swap in swaps for call in ("pause", swap, "resume")]


class FakeEngine:
    """What a submit talks to: ranks that answer swaps, a server that pauses, and a call log."""

    def __init__(self, monkeypatch, state, engine_name="vllm", ranks=1, **opts):
        state.mkdir(parents=True, exist_ok=True)
        self.state, self.ranks = state, ranks
        self.opts = {**launch.options("M", engine_name), **opts}
        self.calls, self.live, self.paused, self.up = [], None, False, True
        self.fail = {}  # a call -> the exception it raises, or the results the ranks return
        self.sigterm_at = None  # the call during which a SIGTERM arrives
        self.stopping = False  # engine.py stop runs during the candidate's reading
        monkeypatch.setattr(engine, "_rpc", self.rpc)
        monkeypatch.setattr(launch, "healthy", lambda url: self.up)
        monkeypatch.setattr(launch, "stop", lambda state: self._call("stop"))
        monkeypatch.setattr(launch, "start", self.start)
        gates = SimpleNamespace(min_match=0, max_nll_change=None, max_decode_change=None)
        monkeypatch.setattr(engine.bench, "Workload", lambda path, url: gates)
        monkeypatch.setattr(engine.bench, "post", self.post)
        monkeypatch.setattr(engine.bench, "measure", self.measure)
        launch.write_info(state, {"url": "http://x", "pid": 1, "opts": self.opts})
        self.candidate, self.workload = state / "cand.py", state / "workload.json"
        self.candidate.write_text("PATCHES = []")
        self.workload.write_text('{"decode": [1]}')

    def submit(self, candidate=None):
        return engine.submit(self.state, candidate or self.candidate, self.workload)

    def row(self):
        return json.loads((self.state / "results.jsonl").read_text().splitlines()[-1])

    def swaps(self):
        return [c for c in self.calls if not c.startswith("measure")]

    def arms(self):
        return "".join(c.split()[1][0] for c in self.calls if c.startswith("measure"))

    def _call(self, name):
        self.calls.append(name)
        if isinstance(self.fail.get(name), BaseException):
            raise self.fail[name]
        return self.fail.get(name)

    def rpc(self, url, method, *args, timeout=None):
        if method == self.sigterm_at:
            os.kill(os.getpid(), signal.SIGTERM)
        if method == "hotswap_status" and method not in self.fail:  # reads change nothing
            return [{"live": self.live}] * self.ranks
        if method == "hotswap_python_reach":
            return [{"watched": 0, "ran": [], "never": []}] * self.ranks
        results = self._call(method)
        if results is None:
            self.live = args[0] if args else None
            results = [{"live": self.live}] * self.ranks
        return results

    def post(self, url, body=None, timeout=None):
        name = url.rsplit("/", 1)[1].split("?")[0]  # pause or resume
        if name == "resume" and not self.paused:
            return
        self.paused = name == "pause"
        self._call(name)

    def measure(self, w):
        if self.live and self.sigterm_at == "measure":
            os.kill(os.getpid(), signal.SIGTERM)
        if self.live and self.stopping:  # the engine goes away mid-reading
            launch.write_info(self.state, {**launch.read_info(self.state), "stopped": True})
            self.up = False
            raise OSError("connection refused")
        self.calls.append(f"measure {'candidate' if self.live else 'seed'}")
        return {"cases": {"decode_c1": 110.0 if self.live else 100.0}, "gate": []}

    def start(self, state, opts):
        self._call("start")
        self.live = None


SUBMITS = [  # (name, engine, setup, what the submit does)
    # a warm-up pass once per engine and workload, then seed, candidate, seed
    ("ok", "vllm", {}, {"arms": "sscs", "calls": held(APPLY, REVERT), "ok": True}),
    (
        "apply-raises",
        "sglang",
        {"fail": {APPLY: RuntimeError("OutOfResources during capture")}},
        {"calls": [APPLY, REVERT], "error": "OutOfResources", "restarted": None},
    ),
    (
        "a-rank-missed-the-swap",
        "sglang",
        {"ranks": 2, "fail": {APPLY: [{"live": "/c.py"}, {"live": None}]}},
        {"calls": [APPLY, REVERT], "error": "not every rank runs", "restarted": None},
    ),
    (
        "revert-raises",
        "sglang",
        {"fail": {REVERT: RuntimeError("hotswap_revert: Worker failed")}},
        {"calls": [APPLY, REVERT, REVERT, *RESTART], "restarted": True, "crash": False},
    ),
    (
        "ranks-do-not-answer",
        "sglang",
        {"fail": {"hotswap_status": urllib.error.URLError("timed out")}},
        {"calls": ["hotswap_status", *RESTART], "error": "Hung: hotswap_status", "restarted": True},
    ),
    (
        "the-last-submit-was-killed-mid-swap",  # SIGKILL: no revert, no resume
        "vllm",
        {"live": "/state/candidates/0003-x.py", "paused": True},
        {"calls": ["resume", *held(REVERT, APPLY, REVERT)], "ok": True, "recovered": True},
    ),
    (
        "the-restart-fails",
        "sglang",
        {"fail": {REVERT: RuntimeError(), "stop": SystemExit("another container runs it")}},
        {"calls": [APPLY, REVERT, REVERT, "stop"], "exit": "another container runs it"},
    ),
    ("stopped-mid-reading", "sglang", {"stopping": True}, {"stopped": True, "restarted": False}),
    ("sigterm-in-a-reading", "vllm", {"sigterm_at": "measure"}, {"error": SIGTERM, "exit": 143}),
]


def test_a_submit_reverts_or_restarts_by_what_failed_and_exits_by_its_verdict(
    tmp_path, monkeypatch
):
    def term(signum, frame):  # a SIGTERM that gets past a submit fails the test, not pytest
        pytest.fail("SIGTERM reached the test")

    old = signal.signal(signal.SIGTERM, term), signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:  # under nohup
        for name, engine_name, setup, want in SUBMITS:
            setup, want = dict(setup), dict(want)
            fake = FakeEngine(monkeypatch, tmp_path / name, engine_name, setup.pop("ranks", 1))
            fake.fail.update(setup.pop("fail", {}))
            vars(fake).update(setup)
            exited = None
            try:
                fake.submit()
            except SystemExit as e:  # only once the row is written
                exited = e.code
            row = fake.row()
            assert exited == want.pop("exit", None), name
            assert signal.getsignal(signal.SIGTERM) == term, name
            assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN, name
            assert ("start" in fake.calls) == bool(row.get("restarted")), name
            if exited == 128 + signal.SIGTERM:
                assert fake.live is None, name
            if "calls" in want:
                assert fake.swaps() == want.pop("calls"), name
            if "arms" in want:
                assert fake.arms() == want.pop("arms"), name
                assert row["ratios"]["decode_c1"] == pytest.approx(1.1), name
            assert row["ok"] is want.pop("ok", False), name
            for key, value in want.items():
                assert value in row[key] if isinstance(value, str) else row.get(key) == value, name
    finally:
        signal.signal(signal.SIGTERM, old[0])
        signal.signal(signal.SIGHUP, old[1])


def test_a_submit_freezes_only_the_candidate_s_changes(tmp_path, monkeypatch):
    base, work = tmp_path / "base", tmp_path / "work"
    for root in (base, work):
        (root / "vllm" / "sub").mkdir(parents=True)
        (root / "vllm" / "sub" / "same.py").write_text("X = 1\n")
        (root / "vllm" / "edited.py").write_text("def f():\n    return 1\n")
    (work / "vllm" / "edited.py").write_text("def f():\n    return 2\n")
    fake = FakeEngine(monkeypatch, tmp_path / "state", tree=str(base))
    waits = jobqueue.locked

    @contextlib.contextmanager
    def locked(state, candidate):  # the writer edits on while its submit waits in line
        with waits(state, candidate) as wait_s:
            (work / "vllm" / "edited.py").write_text("def f():\n    return 3\n")
            yield wait_s

    monkeypatch.setattr(jobqueue, "locked", locked)
    row = fake.submit(work)
    overlay = Path(row["frozen"])
    frozen = sorted(p.relative_to(overlay).as_posix() for p in overlay.rglob("*") if p.is_file())
    assert row["ok"] and frozen == ["vllm/edited.py"]
    assert (overlay / "vllm" / "edited.py").read_text() == "def f():\n    return 2\n"
    assert fake.swaps().count("hotswap_apply_tree") == 1
    (work / "vllm" / "sub" / "same.py").unlink()
    assert "needs a cold start: removes vllm/sub/same.py" in fake.submit(work)["error"]


def test_start_and_stop_touch_only_the_engine_s_own_process_or_container(tmp_path, monkeypatch):
    live = subprocess.Popen(["sleep", "30"], start_new_session=True)
    launch.write_info(tmp_path, {"pid": live.pid})
    launch.stop(tmp_path)
    assert live.poll() is not None and launch.read_info(tmp_path)["stopped"]
    done = subprocess.Popen(["true"], start_new_session=True)
    time.sleep(0.5)  # it exited, and nobody reaped it: a zombie, which takes signals
    launch.write_info(tmp_path, {"pid": done.pid})
    t0 = time.time()
    launch.stop(tmp_path)
    assert time.time() - t0 < 5

    serve = "import socket, time\ns = socket.create_server(('127.0.0.1', 0))\n"
    serve += "print(s.getsockname()[1], flush=True)\ntime.sleep(60)"
    argv = [sys.executable, "-c", serve]
    child = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True, start_new_session=True)
    try:  # start's readiness: a port is the engine's only when its process group listens on it
        with socket.create_server(("127.0.0.1", 0)) as other:
            port = int(child.stdout.readline())
            assert launch._listens(child.pid, port)
            assert not launch._listens(child.pid, other.getsockname()[1])
            assert not launch._listens(os.getpgrp(), port)
    finally:
        child.kill()
        child.wait()

    signalled = []
    monkeypatch.setattr(launch.os, "killpg", lambda pid, sig: signalled.append(pid))
    monkeypatch.setattr(launch, "group_alive", lambda pid: True)  # its pid is some process here
    monkeypatch.setattr(launch, "healthy", lambda url: True)
    launch.write_info(tmp_path, {"pid": 4242, "url": "http://x", "pidns": "pid:[1]"})
    with pytest.raises(SystemExit, match="another container runs the engine"):
        launch.stop(tmp_path)
    monkeypatch.setattr(sys, "argv", ["engine", "start", str(tmp_path), "--model", "M"])
    with pytest.raises(SystemExit, match=r"already runs .*\(in another container\)"):
        engine.main()
    assert signalled == []


def test_a_grade_reads_a_fresh_production_engine_and_always_stops_it(tmp_path, monkeypatch):
    started, stopped, probed = [], [], []

    def start(state, opts):
        started.append(opts)
        if opts["model"] == "broken":
            raise SystemExit("vLLM exited (1) while starting")
        return {"url": "http://x", "ready_s": 5.0}

    monkeypatch.setattr(launch, "start", start)
    monkeypatch.setattr(launch, "stop", stopped.append)
    monkeypatch.setattr(launch.bench, "Workload", lambda path, url: path)
    monkeypatch.setattr(launch.bench, "measure", lambda w: {"cases": {"decode_c1": 1.0}})
    monkeypatch.setattr(launch.bench, "contamination", lambda w: probed.append(w) or {})
    w = tmp_path / "w.json"
    w.write_text(json.dumps({"decode": [{"concurrency": 8}], "gate": {"prompt_tokens": 256}}))
    opts = launch.options("M", layers=8, startup_patch="/p.py", capture_for=w)  # a fast engine's
    for probe in (False, True):
        reading = launch.cold_reading(tmp_path, opts, w, probe=probe)
        assert ("contamination" in reading) is probe and reading["ready_s"] == 5.0
    assert probed == [w]
    for production in started:
        assert production["role"] == "grade" and production["compile"]
        assert production["layers"] == 0 and production["startup_patch"] is None
        assert not production.get("capture") and not production.get("capture_from")
    with pytest.raises(SystemExit, match="exited"):
        launch.cold_reading(tmp_path, {**opts, "model": "broken"}, w)
    assert stopped == [tmp_path] * 3


def results(state, now, held_s):
    """results.jsonl: a row a minute, the last now, each holding the engine `held_s[i]` s."""
    rows = [{"at": now - 60 * (len(held_s) - 1 - i), "engine_s": s} for i, s in enumerate(held_s)]
    rows.insert(0, {"at": now - 7200, "total_s": 21.0})  # two hours ago, from before engine_s
    (state / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_concurrent_submits_wait_their_turn(tmp_path, capsys):
    results(tmp_path, time.time(), [10.0, 10.0, 10.0])
    waited = []

    def submit():
        with jobqueue.locked(tmp_path, "mine") as wait_s:
            waited.append(wait_s)

    with jobqueue._enqueue(tmp_path, "running") as (_, started), open(tmp_path / "lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # the running submit's
        started()
        with jobqueue._enqueue(tmp_path, "ahead"):
            thread = threading.Thread(target=submit)
            thread.start()
            time.sleep(0.5)
            assert not waited
            fcntl.flock(f, fcntl.LOCK_UN)
            thread.join(5)
    err = capsys.readouterr().err
    assert "waiting: another submit holds the engine; place 2 in line behind a submit" in err
    assert err.rstrip().endswith("about 20 s") and waited[0] >= 0.4


def test_status_reports_the_holder_and_the_wait(tmp_path):
    now = time.time()
    assert jobqueue.line(jobqueue.status(tmp_path, now)) == (
        "idle, 0 waiting; 0 submits in the last hour; a submit now starts at once"
    )
    results(tmp_path, now, [20.0, 22.0, 18.0, 40.0, 21.0])
    with jobqueue._enqueue(tmp_path, "running") as (_, started):
        started()
        with jobqueue._enqueue(tmp_path, "a"), jobqueue._enqueue(tmp_path, "b"):
            status = jobqueue.status(tmp_path, now + 5)
    assert status["running"]["candidate"] == "running" and status["waiting"] == 2
    assert jobqueue.line(status) == (
        "running a submit for 5 s, 2 waiting; a submit holds it 21 s (median), 40 s (p90) over the "
        "last 6; 5 submits in the last hour; a submit now waits about 58 s"
    )


def test_an_entry_still_being_written_is_neither_listed_nor_removed(tmp_path, monkeypatch):
    seen, fchmod = [], os.fchmod

    def listed_meanwhile(fd, mode):  # a status reads the queue before the new entry is locked
        fchmod(fd, mode)
        seen.append(jobqueue._entries(tmp_path))

    monkeypatch.setattr(jobqueue.os, "fchmod", listed_meanwhile)
    with jobqueue._enqueue(tmp_path, "mine"):
        assert seen == [[]] and [e["candidate"] for e in jobqueue._entries(tmp_path)] == ["mine"]
    (tmp_path / "queue" / "1-dead.json").write_text('{"since": 0}')  # its submit was killed
    assert jobqueue._entries(tmp_path) == [] and not list((tmp_path / "queue").iterdir())
