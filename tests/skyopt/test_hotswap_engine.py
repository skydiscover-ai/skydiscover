"""hotswap.engine and hotswap.launch: a submit's readings, swaps and failures, what it prints,
starting, grading on and stopping engines, and the queue. CPU only: fakes stand in for servers."""

import contextlib
import fcntl
import io
import json
import os
import shutil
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

from skydiscover.skyopt import proc
from skydiscover.skyopt.hotswap import (
    aiter_swap,
    candidates,
    diffpatch,
    engine,
    jobqueue,
    kernels,
    launch,
    swap,
    verdict,
)

APPLY, REVERT, RESTART = "hotswap_apply", "hotswap_revert", ["stop", "start"]


def held(*swaps):
    """vLLM's swaps: the API server holds requests off around each."""
    return [call for swap in swaps for call in ("pause", swap, "resume")]


class FakeEngine:
    """What a submit talks to: ranks that answer each swap with what they run, an API server that
    pauses, and readings that drift by `drift` each. Calls are recorded in order."""

    def __init__(self, monkeypatch, state, engine_name="vllm", ranks=1, **opts):
        state.mkdir(parents=True, exist_ok=True)
        self.state, self.ranks = state, ranks
        self.opts = {**launch.options("M", engine_name), **opts}
        self.calls, self.traced = [], []
        self.live, self.paused = None, False
        self.left, self.left_tree = 0, 0  # patches and tree changes a failed revert left
        self.sticky = False  # whether a revert leaves them
        self.written = []  # files the live candidate wrote into the tree; a revert deletes them
        self.fail = {}  # a call -> the exception it raises, or the results the ranks return
        self.health = []  # what /health answers next, before it answers yes
        self.crash = None  # what a reading raises
        self.sigterm_at = None  # the call during which a SIGTERM arrives
        self.stopping = False  # engine.py stop runs during the candidate's reading
        self.drift, self.measured = 0.0, 0
        self.kernels = {"seed": {}, "candidate": {}}
        monkeypatch.setattr(engine, "_rpc", self.rpc)
        for name, fake in {"healthy": self.healthy, "stop": self.stop, "start": self.start}.items():
            monkeypatch.setattr(launch, name, fake)
        gates = SimpleNamespace(min_match=0, max_nll_change=None, max_decode_change=None)
        monkeypatch.setattr(engine.bench, "Workload", lambda path, url: gates)
        monkeypatch.setattr(engine.bench, "post", self.post)
        monkeypatch.setattr(engine.bench, "measure", self.measure)
        monkeypatch.setattr(engine.bench, "warm", lambda w: None)
        monkeypatch.setattr(engine.bench, "probe", lambda w: None)
        self.info()
        self.candidate = state / "cand.py"
        self.candidate.write_text("PATCHES = []")
        self.workload = state / "workload.json"
        self.workload.write_text('{"decode": [1]}')

    def info(self, pid=1, **opts):
        self.opts.update(opts)
        launch.write_info(self.state, {"url": "http://x", "pid": pid, "opts": self.opts})

    def submit(self, candidate=None, **kw):
        return engine.submit(self.state, candidate or self.candidate, self.workload, **kw)

    def row(self):
        return json.loads((self.state / "results.jsonl").read_text().splitlines()[-1])

    def swaps(self):
        return [c for c in self.calls if not c.startswith("measure")]

    def arms(self):
        return "".join(c.split()[1][0] for c in self.calls if c.startswith("measure"))

    def arm(self):
        return "candidate" if self.live else "seed"

    def _call(self, name):
        self.calls.append(name)
        if isinstance(self.fail.get(name), BaseException):
            raise self.fail[name]
        return self.fail.get(name)

    def rpc(self, url, method, *args, timeout=None):
        if method == self.sigterm_at:
            os.kill(os.getpid(), signal.SIGTERM)
        if method not in self.fail:  # reads, which change nothing
            if method == "hotswap_status":
                status = {"live": self.live, "patches": self.left}
                return [{**status, "tree_changes": {"code": self.left_tree}}] * self.ranks
            if method == "hotswap_python_reach":
                return [{"watched": 0, "ran": [], "never": []}] * self.ranks
            if method == "hotswap_trace_start":
                return [{"tracing": True}] * self.ranks
            if method == "hotswap_trace_stop":
                self.traced.append(self.arm())
                return [{"kernels": self.kernels[self.arm()]}] * self.ranks
        results = self._call(method)
        if method == REVERT:
            if not self.sticky:
                self.left = self.left_tree = 0
            for path in self.written:
                path.unlink()
            self.written = []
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
            self.health, self.crash = [False] * 9, OSError("connection refused")
        if self.crash:
            raise self.crash
        self.calls.append(f"measure {self.arm()}")
        value = (110.0 if self.live else 100.0) * (1 + self.drift * self.measured)
        self.measured += 1
        return {"cases": {"decode_c1": value}, "gate": []}

    def healthy(self, url):
        return self.health.pop(0) if self.health else True

    def stop(self, state):
        self._call("stop")

    def start(self, state, opts):
        self._call("start")
        self.live = None


def aged(fake):
    """Make the cached seed reading SEED_TTL_S older."""
    seed = fake.state / "seed.json"
    cached = json.loads(seed.read_text())
    seed.write_text(json.dumps({**cached, "at": cached["at"] - engine.SEED_TTL_S}))


SINCE = {  # what happens between a submit and the next
    "nothing": lambda fake: None,
    "aged": aged,
    "torn": lambda fake: (fake.state / "seed.json").write_text('{"mark": {"pid": 1'),
    "empty": lambda fake: (fake.state / "warm.json").write_text(""),
    "restart": lambda fake: fake.info(pid=2),
    "workload": lambda fake: fake.workload.write_text('{"decode": [2]}'),  # continual.py's
}
SIGTERM = "Interrupted: SIGTERM"
SUBMITS = [  # (name, engine, setup, what the submit does)
    # a warm-up pass once per engine and workload, then seed, candidate, seed
    ("bracket", "vllm", {"drift": 0.01}, {"arms": "sscs", "pairs": 2, "ok": True}),
    ("rebracket", "vllm", {"drift": 0.05}, {"arms": "sscscs", "pairs": 4, "ok": True}),
    ("abba", "vllm", {"drift": 0.01, "rounds": 2}, {"arms": "ssccs", "pairs": 2, "ok": True}),
    ("cached", "vllm", {"since": "nothing"}, {"arms": "cs", "pairs": 2, "ok": True}),
    ("aged", "vllm", {"since": "aged"}, {"arms": "scs", "pairs": 2, "ok": True}),
    ("torn", "vllm", {"since": "torn"}, {"arms": "scs", "pairs": 2, "ok": True}),
    ("empty-warm-json", "vllm", {"since": "empty"}, {"arms": "scs", "pairs": 2, "ok": True}),
    ("restarted", "vllm", {"since": "restart"}, {"arms": "sscs", "pairs": 2, "ok": True}),
    ("new-workload", "vllm", {"since": "workload"}, {"arms": "sscs", "pairs": 2, "ok": True}),
    ("vllm-holds-requests-off", "vllm", {}, {"calls": held(APPLY, REVERT), "ok": True}),
    ("sglang-waits-on-its-own", "sglang", {}, {"calls": [APPLY, REVERT], "ok": True}),
    (
        "requests-never-finish",
        "vllm",
        {"fail": {"pause": TimeoutError()}},
        {"calls": ["pause", "resume"], "error": "requests still ran", "restarted": None},
    ),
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
        "revert-fails-on-a-rank",
        "sglang",
        {"ranks": 2, "fail": {REVERT: [{"live": None}, {"error": "boom"}]}},
        {"calls": [APPLY, REVERT, REVERT, *RESTART], "restarted": True},
    ),
    (
        "ranks-do-not-answer",
        "sglang",
        {"fail": {"hotswap_status": urllib.error.URLError("timed out")}},
        {"calls": ["hotswap_status", *RESTART], "error": "Hung: hotswap_status", "restarted": True},
    ),
    (
        "vllm-timed-out-the-status-read",
        "vllm",
        {"fail": {"hotswap_status": RuntimeError("hotswap_status: 500 Internal Server Error")}},
        {"calls": ["hotswap_status", *RESTART], "error": "Hung:", "restarted": True},
    ),
    (
        "the-last-submit-was-killed-mid-swap",  # SIGKILL: no revert, no resume
        "vllm",
        {"live": "/state/candidates/0003-x.py", "paused": True},
        {"calls": ["resume", *held(REVERT, APPLY, REVERT)], "ok": True, "recovered": True},
    ),
    (
        "a-failed-revert-left-patches",  # the seed live, but a failed revert's patches remain
        "sglang",
        {"left": 2},
        {"calls": [REVERT, APPLY, REVERT], "ok": True, "recovered": True},
    ),
    (
        "no-revert-clears-them",
        "sglang",
        {"left": 2, "sticky": True},
        {"calls": [REVERT, REVERT, *RESTART], "error": "still hold", "restarted": True},
    ),
    (
        "a-failed-revert-left-tree-changes",
        "sglang",
        {"left_tree": 3},
        {"calls": [REVERT, APPLY, REVERT], "ok": True, "recovered": True},
    ),
    (
        "no-revert-clears-tree-changes",
        "sglang",
        {"left_tree": 3, "sticky": True},
        {"calls": [REVERT, REVERT, *RESTART], "error": "still hold", "restarted": True},
    ),
    (
        "the-edited-functions-never-ran",  # read, but no change read is not no change made
        "sglang",
        {"fail": {"hotswap_python_reach": [{"watched": 1, "ran": [], "never": ["f"]}]}},
        {"calls": [APPLY, "hotswap_python_reach", REVERT], "error": None},
    ),
    (
        "the-seed-crashed-under-full-graphs",
        "vllm",
        {"opts": {"compile": False}, "health": [True, False], "crash": OSError("reset")},
        {"calls": RESTART, "crash": True, "decode_graphs_from_now": True},
    ),
    (
        "the-restart-fails",
        "sglang",
        {"fail": {REVERT: RuntimeError(), "stop": SystemExit("another container runs it")}},
        {"calls": [APPLY, REVERT, REVERT, "stop"], "exit": "another container runs it"},
    ),
    ("stopped-mid-reading", "sglang", {"stopping": True}, {"stopped": True, "restarted": False}),
    ("sigterm-in-a-reading", "vllm", {"sigterm_at": "measure"}, {"error": SIGTERM, "exit": 143}),
    ("sigterm-in-the-reach-check", "vllm", {"sigterm_at": "hotswap_python_reach"}, {"exit": 143}),
]


def test_what_a_submit_reads_sends_and_writes_and_how_it_exits(tmp_path, monkeypatch):
    def term(signum, frame):  # a SIGTERM that gets past a submit fails the test, not pytest
        pytest.fail("SIGTERM reached the test")

    old = signal.signal(signal.SIGTERM, term), signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:  # under nohup
        for name, engine_name, setup, want in SUBMITS:
            setup, want = dict(setup), dict(want)
            ranks, opts = setup.pop("ranks", 1), setup.pop("opts", {})
            fake = FakeEngine(monkeypatch, tmp_path / name, engine_name, ranks, **opts)
            if "since" in setup:
                fake.submit()
                fake.calls.clear()
                SINCE[setup.pop("since")](fake)
            fake.fail.update(setup.pop("fail", {}))
            rounds = setup.pop("rounds", 1)
            vars(fake).update(setup)
            exited = None
            try:
                fake.submit(rounds=rounds)
            except SystemExit as e:  # only once the row is written
                exited = e.code
            row = fake.row()
            assert exited == want.pop("exit", None), name
            assert signal.getsignal(signal.SIGTERM) == term, name
            assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN, name
            assert ("start" in fake.calls) == bool(row.get("restarted")), name
            if exited == 128 + signal.SIGTERM:
                assert fake.live is None and row["error"] == SIGTERM, name
            if "calls" in want:
                assert fake.swaps() == want.pop("calls"), name
            if "arms" in want:
                assert fake.arms() == want.pop("arms"), name
                assert len(row["rounds"]) == want.pop("pairs"), name
                assert row["ratios"]["decode_c1"] == pytest.approx(1.1, rel=0.02), name
            assert row["ok"] is want.pop("ok", False), name
            for key, value in want.items():
                assert value in row[key] if isinstance(value, str) else row.get(key) == value, name
    finally:
        signal.signal(signal.SIGTERM, old[0])
        signal.signal(signal.SIGHUP, old[1])


def frozen(row):
    """The files a submit froze, relative to its overlay."""
    overlay = Path(row["frozen"])
    return sorted(p.relative_to(overlay).as_posix() for p in overlay.rglob("*") if p.is_file())


def test_a_submit_freezes_only_what_the_candidate_changes_once_the_engine_runs_the_seed(
    tmp_path, monkeypatch
):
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
    assert row["ok"] and frozen(row) == ["vllm/edited.py"]
    assert (Path(row["frozen"]) / "vllm" / "edited.py").read_text() == "def f():\n    return 2\n"
    assert fake.swaps().count("hotswap_apply_tree") == 1

    fresh = "vllm/fresh.py"  # a live candidate wrote it into the tree; its revert deletes it
    for adds in (False, True):  # a workspace without the file, then one that adds it too
        (base / fresh).write_text("Y = 1\n")
        fake.live, fake.written = str(fake.state / "candidates" / "0001-tree"), [base / fresh]
        if adds:
            (work / fresh).write_text("Y = 1\n")
        row = fake.submit(work)
        assert row["ok"] and row["recovered"], row.get("error")
        assert frozen(row) == ["vllm/edited.py", fresh][: 1 + adds]

    (work / "vllm" / "sub" / "same.py").unlink()
    assert "needs a cold start: removes vllm/sub/same.py" in fake.submit(work)["error"]
    (tmp_path / "other" / "sglang").mkdir(parents=True)  # a workspace for the other engine
    assert "holds no vllm/" in fake.submit(tmp_path / "other")["error"]


def aiter_trees(root, package="sglang"):
    """A tree and a workspace, each with the engine's package and an aiter checkout; the
    workspace edits aiter's Python and one csrc file."""
    base, work = root / "base", root / "work"
    for tree in (base, work):
        (tree / package).mkdir(parents=True)
        (tree / package / "same.py").write_text("X = 1\n")
        (tree / "aiter" / "aiter").mkdir(parents=True)
        (tree / "aiter" / "aiter" / "__init__.py").write_text("")
        (tree / "aiter" / "aiter" / "ops.py").write_text("def g():\n    return 1\n")
        (tree / "aiter" / "csrc").mkdir()
        (tree / "aiter" / "csrc" / "k.cu").write_text("seed\n")
    (work / "aiter" / "aiter" / "ops.py").write_text("def g():\n    return 2\n")
    (work / "aiter" / "csrc" / "k.cu").write_text("edited\n")
    return base, work


REACHED = {  # the candidate's kernels in a probe -> what a submit says of the rebuilt module
    "its kernels launched 5 times": {"kernel(float*)": [5, 10.0], "other": [4, 30.0]},
    "no effect: none of its kernels launched": {"other": [4, 30.0]},
    "reach unknown: the profiler saw no kernel launch": {},
}
REFUSED = [("vllm", True, "only SGLang swaps aiter"), ("sglang", False, "holds no aiter checkout")]


def test_an_sglang_submit_builds_the_aiter_modules_its_edit_reaches_outside_the_lock(
    tmp_path, monkeypatch
):
    base, work = aiter_trees(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    (state / "engine.log").write_text("[aiter] import [module_k] under /jit/module_k.so\n")
    so = tmp_path / "module_k.so"
    so.write_bytes(b"\x7fELF\0_Z6kernelPf\0")  # one kernel, kernel(float*)
    fake = FakeEngine(monkeypatch, state, "sglang", tree=str(base))
    edit = {"edits": {"csrc/k.cu": b"edited\n"}, "modules": {"module_k": ["csrc/k.cu"]}, "cold": []}
    plans, builds = [], []

    def plan(checkout, seed, installed, loaded):
        plans.append(((checkout / "csrc" / "k.cu").read_text(), seed, loaded))
        return edit

    def build(module, edits, installed):
        with open(state / "lock", "w") as f:  # no submit holds the engine while this builds
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builds.append(module)
        return {"so": str(so), "edits": sorted(edits), "cached": False}

    monkeypatch.setattr(aiter_swap, "default_base", lambda: tmp_path / "installed")
    monkeypatch.setattr(aiter_swap, "plan", plan)
    monkeypatch.setattr(aiter_swap, "build", build)
    for said, probed in REACHED.items():
        fake.kernels["candidate"] = probed
        row = fake.submit(work)
        assert row["ok"] and said in verdict.reach_lines(row)[0], said
    assert plans[0] == ("edited\n", base / "aiter", ["module_k"]) and builds == ["module_k"] * 3
    assert frozen(row) == ["aiter/aiter/ops.py", aiter_swap.MODULES_FILE]
    assert f"'module_k': '{so}'" in (Path(row["frozen"]) / aiter_swap.MODULES_FILE).read_text()
    assert "launches" in row and "trace" not in row  # the full engine: kernels only with --trace

    edit["cold"] = ["csrc/k.cu: rebuilds module_aiter_core, which registers pybind types"]
    row = fake.submit(work)
    assert "needs a cold start: csrc/k.cu: rebuilds module_aiter_core" in row["error"]
    assert fake.swaps().count("hotswap_apply_tree") == 3

    for engine_name, checkout, why in REFUSED:  # an aiter edit no swap runs
        base, work = aiter_trees(tmp_path / engine_name, engine_name)
        installed = tmp_path / engine_name / "installed"  # the engine's own, without a checkout
        shutil.copytree(base / "aiter", installed)
        if not checkout:
            shutil.rmtree(base / "aiter")
        monkeypatch.setattr(aiter_swap, "default_base", lambda path=installed: path)
        state = tmp_path / engine_name / "state"
        fake = FakeEngine(monkeypatch, state, engine_name, tree=str(base))
        row = fake.submit(work)
        assert "needs a cold start: edits aiter, and" in row["error"] and why in row["error"]
        assert "hotswap_apply_tree" not in fake.calls


MUL_KERNEL = "void at::native::mul_kernel<float>(float*, int)"
MUL = "at::native::mul_kernel<float>"  # as a report names it, without its parameter list
SEED_KERNELS = {MUL_KERNEL: [100, 400.0], "gemm": [50, 9000.0], "norm": [50, 500.0]}
CHANGED = {"gemm": [50, 9030.0], "norm": [60, 520.0], "fresh": [10, 250.0]}


def kernel_report(candidate):
    return {**kernels.diff(SEED_KERNELS, candidate), "seconds": 1.4}


PRINTED = [  # (name, what prints, the report, the lines it prints)
    (
        "kernels-changed",
        kernels.lines,
        kernel_report({MUL_KERNEL: [500, 2000.0], **CHANGED}),
        [
            "GPU time 11.80 ms against 9.90 ms (+19.2%), 620 launches against 200; tracing "
            "added 1.4 s; the kernels that changed most:",
            f"  +1.600 ms  +400 launches  {MUL}",  # gemm and norm moved within noise
            "  +0.250 ms  +10 launches  fresh (new)",
        ],
    ),
    (
        "kernels-unchanged",
        kernels.lines,
        kernel_report({name: [n, us * 1.01] for name, (n, us) in SEED_KERNELS.items()}),
        ["GPU time", "no kernel's GPU time changed beyond noise (10% of its own and 1.5%"],
    ),
    (
        "kernels-gone",
        kernels.lines,
        kernel_report({"gemm": [50, 9000.0]}),
        ["GPU time", "-0.500 ms  -50 launches  norm (gone)", f"-100 launches  {MUL} (gone)"],
    ),
    (
        "kernels-error",
        kernels.lines,
        {"error": "RuntimeError: boom"},
        ["kernels: no report: RuntimeError: boom"],
    ),
    (
        "python-no-effect",
        verdict.reach_lines,
        {"ran": {"watched": 1, "ran": [], "never": ["RocmPlatform.get_attn_backend_cls"]}},
        ["no effect: none of the 1 functions this edit changed ran"],
    ),
    (
        "python-values-none-ran",
        verdict.reach_lines,
        {"ran": {"watched": 1, "ran": [], "never": ["helper"], "values": ["m.BLOCK_M"]}},
        [
            "of the edit's functions, these never ran: helper",
            "not watched: the edit sets values (m.BLOCK_M)",
        ],
    ),
    (
        "python-some-never-ran",
        verdict.reach_lines,
        {"ran": {"watched": 2, "ran": ["forward"], "never": ["select"]}},
        ["of the edit's functions, these never ran: select"],
    ),
    (
        "python-unwatched",
        verdict.reach_lines,
        {"ran": {"watched": 1, "ran": ["f"], "values": ["m.TILE"], "monitoring": False}},
        ["reach unknown: this Python has no sys.monitoring", "the edit sets values (m.TILE)"],
    ),
    (
        "python-files-unwatched",
        verdict.reach_lines,
        {"ran": {"watched": 0, "ran": [], "never": [], "files": ["vllm/configs/E=8.json"]}},
        ["not watched: the edit writes files (vllm/configs/E=8.json)"],
    ),
    (
        "python-reach-error",
        verdict.reach_lines,
        {"ran": {"error": "RuntimeError: boom"}},
        ["reach unknown: RuntimeError: boom"],
    ),
]


def test_a_submit_prints_the_kernels_a_candidate_changed_and_what_its_checks_found(
    tmp_path, monkeypatch, capsys
):
    fake = FakeEngine(monkeypatch, tmp_path, layers=16)
    fake.kernels["seed"] = {"mul": [100, 400.0], "gemm": [50, 5000.0]}
    fake.kernels["candidate"] = {"mul": [500, 2000.0], "gemm": [50, 5004.0]}
    row = fake.submit()
    assert fake.traced == ["seed", "candidate"] and not row["trace"]["seed_cached"]
    assert row["trace"]["changed"][0] == ["mul", 100, 500, 400.0, 2000.0]
    fake.submit()
    assert fake.traced[2:] == ["candidate"]  # the seed is traced once per engine and workload
    (tmp_path / "seed_kernels.json").write_text("")  # as a full disk leaves it
    assert fake.submit()["ok"] and fake.traced[3:] == ["seed", "candidate"]
    fake.info(pid=2)  # a restart
    fake.submit()
    assert fake.traced[5:] == ["seed", "candidate"]
    fake.info(layers=0)  # the full engine traces only when asked
    assert "trace" not in fake.submit() and len(fake.traced) == 7

    argv = ["engine", "submit", str(tmp_path), str(fake.candidate), "--workload"]
    monkeypatch.setattr(sys, "argv", [*argv, str(fake.workload), "--trace"])
    engine.main()
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("kernels in a short probe of each case, candidate against seed")
    assert out[1] == "  +1.600 ms  +400 launches  mul"
    assert out[-2:] == ["case=decode_c1 value=1.1000", "score=1.1000 ok=true"]
    refused = {"ratios": {"decode_c1": 1.1}, "score": 1.1, "ok": False, "swaps": []}
    refused["refused"] = ["mean NLL moved +0.200% from the seed's (limit 0.10%)"]
    failed = {"ratios": {}, "score": 0.0, "ok": False, "swaps": []}
    failed["error"] = "RuntimeError: hotswap_apply: needs a cold start: x"
    for row, first in ((refused, "refused: mean NLL moved"), (failed, "error: RuntimeError")):
        engine._print_submit(row)  # why it failed, before what it read
        out = capsys.readouterr().out.splitlines()
        assert out[0].startswith(first) and out[-1].startswith("score="), out

    for name, lines, report, want in PRINTED:
        got = lines(report)
        assert len(got) == len(want) and all(w in line for w, line in zip(want, got)), name


def exits(monkeypatch, state, opts):
    """Start an engine that exits at once: what Popen saw. start then stops what it left."""
    seen, stops = {}, []

    def popen(cmd, **kwargs):
        seen.update(cmd=cmd, **kwargs)
        return SimpleNamespace(pid=-1, poll=lambda: 1, returncode=1)  # no process group

    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    monkeypatch.setattr(launch, "stop", stops.append)
    monkeypatch.setattr(launch, "healthy", lambda url: False)
    monkeypatch.setattr(launch, "_listens", lambda pgid, port: True)
    with pytest.raises(SystemExit, match="exited"):
        launch.start(state, opts)
    assert stops == [state]  # its children may still run
    return seen


def workload(path):
    """A workload whose cases run at 4096, 1024, 512 and 256 prompt tokens, 8 and 32 users."""
    spec = {"prefill": [{"tokens": 4096, "requests": 2}, {"tokens": 1024, "requests": 8}]}
    spec.update(decode=[{"concurrency": 8}, {"concurrency": 32}], gate={"prompt_tokens": 256})
    path.write_text(json.dumps({**spec, "nll": {"tokens": 512}}))
    return path


DEV = "VLLM_SERVER_DEV_MODE"
PREFILL = [1, 8, 32, 256, 512, 1024, 4096]
VLLM_SIZES = {"cudagraph_capture_sizes": PREFILL[:-1], "max_cudagraph_capture_size": 1024}
STARTS = [  # (name, engine, options, flags, environment)
    (
        "vllm",
        "vllm",
        {},
        {"--worker-extension-cls": launch.VLLM_EXT, "--compilation-config": launch.VLLM_GRAPHS},
        {DEV: "1"},
    ),
    (
        "vllm-capture",
        "vllm",
        {"capture": True},
        {"--compilation-config": {**launch.VLLM_GRAPHS, **VLLM_SIZES}},
        {},
    ),
    ("vllm-grade", "vllm", {"role": "grade"}, {"--worker-extension-cls": None}, {DEV: "1"}),
    ("vllm-plain", "vllm", {"role": "serve"}, {"--worker-extension-cls": None}, {DEV: None}),
    ("sglang", "sglang", {}, {"-m": launch.SGLANG_SERVER, "--cuda-graph-max-bs-decode": "64"}, {}),
    (
        "sglang-capture",
        "sglang",
        {"capture": True},
        {
            "--cuda-graph-config": {"decode": {"bs": [1, 8, 32]}, "prefill": {"bs": PREFILL}},
            "--cuda-graph-max-bs-decode": None,
        },
        {},
    ),
    (
        "sglang-fast",
        "sglang",
        {"layers": 8},
        {"--json-model-override-args": {"num_hidden_layers": 8}, "--max-running-requests": "2048"},
        {swap.LAYERS: "8"},
    ),
    ("sglang-plain", "sglang", {"role": "serve"}, {"-m": launch.SGLANG_PLAIN}, {DEV: None}),
]


def test_start_runs_each_kind_of_engine_from_its_state_with_the_settings_it_recorded(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    for name, engine_name, kw, flags, env in STARTS:
        kw = dict(kw)
        if kw.pop("capture", False):
            kw["capture_for"] = workload(tmp_path / "w.json")
        monkeypatch.delenv(DEV, raising=False)
        if kw.get("role") == "serve":  # as a container may set it: a served engine drops it
            monkeypatch.setenv(DEV, "1")
        opts = launch.options("M", engine_name, None, ["--tp", "2"], **kw)
        with monkeypatch.context() as m:  # a start from a grade's yardstick, in its scratch dir
            m.setenv(proc.MARK, "m")
            m.setenv("TMPDIR", str(tmp_path / f"{proc.SCRATCH}1-x"))
            seen = exits(m, tmp_path / name, opts)
        grade = kw.get("role") == "grade"  # only a grade's engine ends with the grade
        assert (seen["env"].get(proc.MARK) == "m") is grade, name
        if not grade:
            assert seen["env"].get("TMPDIR") == opts["env"].get("TMPDIR"), name
        cmd = seen["cmd"]
        assert cmd[-2:] == ["--tp", "2"], name  # the caller's args last: argparse keeps the last
        for flag, value in flags.items():
            if value is None:
                assert flag not in cmd, (name, flag)
            else:
                arg = cmd[cmd.index(flag) + 1]
                assert (json.loads(arg) if isinstance(value, dict) else arg) == value, (name, flag)
        for var, value in env.items():
            assert seen["env"].get(var) == value, (name, var)

    base, work = aiter_trees(tmp_path)  # a tree with an aiter checkout, which a crash left edited
    overlay = tmp_path / "overlay"
    for root, text in ((base, '{"x": 1}'), (overlay, '{"x": 2}')):
        (root / "sglang").mkdir(parents=True, exist_ok=True)
        (root / "sglang" / "table.json").write_text(text)
    (overlay / "sglang" / "fresh.py").write_text("X = 1\n")
    plan = diffpatch.Plan("sglang", files=["sglang/fresh.py", "sglang/table.json"])
    diffpatch.apply(plan, base, overlay)  # then the engine dies: no revert
    installed = tmp_path / "installed"
    shutil.copytree(base / "aiter" / "csrc", installed / "csrc")
    (installed / "aiter" / "jit").mkdir(parents=True)
    (installed / "aiter" / "jit" / "module_k.so").write_bytes(b"\x7fELF")
    (installed / "3rdparty").mkdir()
    monkeypatch.setattr(aiter_swap, "default_base", lambda: installed)
    monkeypatch.setenv("SGLANG_SETTING", "1")
    monkeypatch.setenv("UNRELATED", "x")
    opts = launch.options("M", "sglang", base)
    monkeypatch.delenv("SGLANG_SETTING")  # a submit's shell lacks it when it restarts the engine
    monkeypatch.chdir(work)  # which holds an sglang/ of its own
    state = tmp_path / "state"
    seen = exits(monkeypatch, state, opts)
    assert (base / "sglang" / "table.json").read_text() == '{"x": 1}'
    assert not (base / "sglang" / "fresh.py").exists()
    assert Path(seen["cwd"]) == state  # python -m imports from its cwd first
    env = seen["env"]
    assert env["SGLANG_SETTING"] == "1" and "UNRELATED" not in opts["env"]
    assert env["HF_TOKEN"] == "hf_x" and "HF_TOKEN" not in opts["env"]  # never in engine.json
    assert env["PYTHONPATH"].split(os.pathsep)[:2] == [str(state / "aiter-root"), str(base)]
    assert env["AITER_JIT_DIR"] == str(state / "aiter-jit")
    assert (state / "aiter-root" / "aiter").resolve() == base / "aiter" / "aiter"
    assert (state / "aiter-root" / "3rdparty").resolve() == installed / "3rdparty"
    jit = installed / "aiter" / "jit" / "module_k.so"
    assert (state / "aiter-jit" / "module_k.so").resolve() == jit


def restarts(monkeypatch, state, log, opts, fault):
    """Start an engine that exits with `log`, or faults at `fault`, the first time it runs (at
    "port": another server answers on its port): what start returned or raised, its commands,
    the prompt lengths it probed, and its stops."""
    commands, sent, up, stops = [], [], [False], []

    def popen(cmd, **kwargs):
        commands.append(cmd)
        exited = log is not None and len(commands) == 1
        if exited:
            (state / "engine.log").write_text(log)
        up[0] = not exited
        return SimpleNamespace(pid=-1, poll=lambda: 1 if exited else None, returncode=1)

    def post(url, body=None, timeout=None):
        sent.append(len(body["prompt"]))
        if len(commands) == 1 and isinstance(fault, list) and sent[-1] == fault[-1]:
            up[0] = False

    def measure(w):
        if len(commands) == 1 and fault == "workload":
            up[0] = False

    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    monkeypatch.setattr(launch, "healthy", lambda url: up[0])
    monkeypatch.setattr(launch, "_listens", lambda pgid, port: fault != "port" or len(commands) > 1)
    monkeypatch.setattr(launch, "stop", stops.append)
    monkeypatch.setattr(launch.bench, "post", post)
    monkeypatch.setattr(launch.bench, "measure", measure)
    monkeypatch.setattr(launch.bench, "Workload", lambda path, url: path)
    monkeypatch.setattr(launch.time, "sleep", lambda s: None)
    try:
        started = launch.start(state, opts)
    except SystemExit as e:
        started = e
    return started, commands, sent, stops


SIZES = {"decode": [1, 8], "prefill": [1, 256, 4096]}
RESTARTS = [  # (name, engine.log as it exits, opts, where a prefill faults, the retry's opts)
    (
        "capture-failed",
        "Exception: Capture cuda graph failed: BFloat16\n",
        {"capture": SIZES},
        None,
        {"capture": None},
    ),
    (
        "port-race",
        "ValueError: port_base at 42877 is not available in 30 s\n",
        {},
        None,
        {"port_retried": True},
    ),
    ("port-taken", None, {}, "port", {"port_retried": True}),
    (
        "other-exit",
        "ValueError: Free memory on device cuda:0 is less than desired\n",
        {"capture": SIZES},
        None,
        None,
    ),
    (
        "capture-ok",
        "INFO graph capture took 3 s\nRuntimeError: HIP out of memory\n",
        {"capture": SIZES},
        None,
        None,
    ),
    ("probe", None, {}, [launch.PROBE_TOKENS], {"decode_graphs": True}),  # a long prefill faults
    ("lengths", None, {"capture": SIZES}, [1, 256], {"decode_graphs": True}),  # 4096 runs eagerly
    ("workload", None, {"capture": SIZES}, "workload", {"decode_graphs": True}),
]


def test_start_restarts_with_settings_that_avoid_a_known_failure(tmp_path, monkeypatch):
    for name, log, opts, fault, want in RESTARTS:
        state = tmp_path / name
        opts = {**launch.options("M"), **opts}
        if fault == "workload":
            opts["capture_from"] = str(workload(tmp_path / "w.json"))
        started, commands, sent, stops = restarts(monkeypatch, state, log, opts, fault)
        assert stops and set(stops) == {state}, name  # nothing the first engine left runs on
        if want is None:
            assert "exited" in str(started) and len(commands) == 1, name
        else:
            assert {k: started["opts"].get(k) for k in want} == want, name
            assert len(commands) == 2, name
        if isinstance(fault, list):
            assert sent == fault, name


@pytest.mark.skipif(not Path("/proc/net/tcp").exists(), reason="reads /proc")
def test_a_port_is_the_engine_s_only_when_its_process_group_listens_on_it():
    serve = "import socket, time\ns = socket.create_server(('127.0.0.1', 0))\n"
    serve += "print(s.getsockname()[1], flush=True)\ntime.sleep(60)"
    argv = [sys.executable, "-c", serve]
    child = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True, start_new_session=True)
    try:
        with socket.create_server(("127.0.0.1", 0)) as other:  # outside the child's group
            port = int(child.stdout.readline())
            assert launch._listens(child.pid, port)
            assert not launch._listens(child.pid, other.getsockname()[1])
            assert not launch._listens(os.getpgrp(), port)
    finally:
        child.kill()
        child.wait()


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
    w = workload(tmp_path / "w.json")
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


def test_stop_ends_its_own_engine_and_never_signals_another_container_s(tmp_path, monkeypatch):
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


def results(state, now, held):
    """results.jsonl: a row a minute, the last now, each holding the engine `held[i]` s."""
    rows = [{"at": now - 60 * (len(held) - 1 - i), "engine_s": s} for i, s in enumerate(held)]
    rows.insert(0, {"at": now - 7200, "total_s": 21.0})  # two hours ago, from before engine_s
    (state / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


DEAD_SUBMIT = """\
import sys, time
from pathlib import Path
from skydiscover.skyopt.hotswap import jobqueue
with jobqueue.locked(Path(sys.argv[1]), 'dead'):
    print('in', flush=True)
    time.sleep(60)
"""


def test_submits_at_once_keep_their_own_candidates_and_wait_their_turn(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(candidates, "_count", lambda state: "0000")  # both count the same
    copies = []
    for text in ("A = 1\n", "A = 2\n"):
        monkeypatch.setattr(sys, "stdin", io.StringIO(text))
        copies.append(candidates.copy(tmp_path, "-"))
    assert [c.read_text() for c in copies] == ["A = 1\n", "A = 2\n"]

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
            status = jobqueue.status(tmp_path)
            fcntl.flock(f, fcntl.LOCK_UN)
            thread.join(5)
    assert status["running"]["candidate"] == "running" and status["waiting"] == 2
    err = capsys.readouterr().err
    assert "waiting: another submit holds the engine; place 2 in line behind a submit" in err
    assert err.rstrip().endswith("about 20 s") and waited[0] >= 0.4
    assert jobqueue.status(tmp_path)["running"] is None

    cmd = [sys.executable, "-c", DEAD_SUBMIT, str(tmp_path)]
    child = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert child.stdout.readline() == b"in\n"
    assert jobqueue.status(tmp_path)["running"]["pid"] == child.pid
    child.kill()  # no cleanup runs: its entry stays behind, unlocked
    child.wait()
    assert len(list((tmp_path / "queue").glob("*.json"))) == 1
    assert jobqueue.status(tmp_path)["running"] is None
    assert not list((tmp_path / "queue").glob("*.json"))


def test_status_says_who_holds_the_engine_and_how_long_a_submit_waits(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(sys, "argv", ["engine", "status", str(tmp_path), "--brief"])
    engine.main()
    assert capsys.readouterr().out == f"not serving ({tmp_path})\n"
    launch.write_info(tmp_path, {"url": "http://x", "pid": 1, "opts": launch.options("M")})
    monkeypatch.setattr(launch, "healthy", lambda url: True)
    asked = []
    monkeypatch.setattr(engine, "_rpc", lambda url, method: asked.append(method) or [{}])
    engine.main()
    idle = "idle, 0 waiting; 0 submits in the last hour; a submit now starts at once\n"
    assert capsys.readouterr().out == idle and not asked  # ranks answer only between swaps

    now = time.time()
    results(tmp_path, now, [20.0, 22.0, 18.0, 40.0, 21.0])
    with jobqueue._enqueue(tmp_path, "running") as (_, started):
        started()
        with jobqueue._enqueue(tmp_path, "a"), jobqueue._enqueue(tmp_path, "b"):
            status = jobqueue.status(tmp_path, now + 5)
    assert jobqueue.line(status) == (
        "running a submit for 5 s, 2 waiting; a submit holds it 21 s (median), 40 s (p90) over the "
        "last 6; 5 submits in the last hour; a submit now waits about 58 s"
    )
    monkeypatch.setattr(sys, "argv", ["engine", "status", str(tmp_path)])
    engine.main()
    out = json.loads(capsys.readouterr().out)
    assert out["queue"]["waiting"] == 0 and out["workers"] == [{}] and asked == ["hotswap_status"]
