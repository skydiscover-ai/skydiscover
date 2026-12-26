"""SkyOpt fixtures. Kit modules load inside them: the hook tests also run on a bare Python 3.8."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

KIT = Path(__file__).resolve().parents[2] / "skydiscover" / "skyopt" / "workflow"
EVALUATOR = """
from __future__ import annotations
import dataclasses, os, pathlib, signal, subprocess, tempfile, time
DIR = pathlib.Path(__file__).resolve().parent.parent / "knobs"  # outside the hashed task dir
DIR.mkdir(exist_ok=True)
CONFIG = {"timeout": 3, "snapshot": {"ignore": ["data"]}}
COVERAGE_REGIONS = [{"key": "hist"}, {"key": "pmax"}]
@dataclasses.dataclass
class Score:  # postponed annotations: importable only when the module is in sys.modules
    value: float
def seed(ws):
    (pathlib.Path(ws) / "src").mkdir(parents=True, exist_ok=True)
    (pathlib.Path(ws) / "src" / "score.txt").write_text("1.0")
    (pathlib.Path(ws) / "data").mkdir()
    (pathlib.Path(ws) / "data" / "inputs.txt").write_text("task data, not state")
def pregate(ws):
    ok = (pathlib.Path(ws) / "src" / "score.txt").read_text().strip() != "bad"
    return {"ok": ok, "detail": "bad build"}
def cleanup(*_):  # a server's own SIGTERM handler
    (DIR / "cleaned").touch()
    raise SystemExit(0)
def evaluate(ws, fresh=False):
    os.listdir(os.environ["SKYOPT_CACHE"])  # the build cache every grade gets
    os.listdir(os.environ["SKYOPT_STATE"])  # and the run's task state
    if os.environ.get("FAKE_PERTURB") and not (DIR / "deaf").exists():
        return {"combined_score": 1.0, "ok": True, "perturbed": True}
    txt = (pathlib.Path(ws) / "src" / "score.txt").read_text().strip()
    if os.environ.get("FAKE_LEVER"):  # a lever only the shell carries
        txt = "9.0"
    if txt == "ctl":  # the score lives in a knob, so a test can collapse it
        txt = (DIR / "ctl").read_text()
    if txt == "sleep":
        (DIR / "sleep.tmp").write_text(tempfile.mkdtemp())  # what a killed grade must not leave
        (DIR / "sleep.pid").write_text(str(os.getpid()))
        signal.signal(signal.SIGTERM, cleanup)
        time.sleep(60)
    if txt == "daemon":  # a leftover server that holds stdout
        (DIR / "daemon.pid").write_text(str(subprocess.Popen(["sleep", "30"]).pid))
        txt = "2.0"
    seed = os.urandom(4).hex() if fresh else None
    token = os.environ.get("FAKE_TOKEN")
    score = Score(float(txt)).value
    return {"combined_score": score, "ok": True, "input_seed": seed, "token": token}
def perturbed_inputs():
    if (DIR / "broken").exists():
        raise OSError("no held-out inputs")
    if not (DIR / "perturb").exists():
        return []
    return [{"name": n, "env": {"FAKE_PERTURB": n}} for n in ("a", "b")]
"""


def pytest_collection_modifyitems(config, items):
    """Off Linux, run only the hook tests: grading pins CPUs and reads /proc."""
    if sys.platform == "linux":
        return
    skip = pytest.mark.skip(reason="SkyOpt grades on Linux only")
    for item in items:
        if item.path.parent == Path(__file__).parent and item.path.name != "test_hooks.py":
            item.add_marker(skip)


@pytest.fixture
def kit():
    return KIT


@pytest.fixture
def hooks():
    def load(name):
        spec = importlib.util.spec_from_file_location(
            f"_skyopt_{name}", KIT / "hooks" / f"{name}.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    return SimpleNamespace(trusted=load("trusted_guard"), loop=load("loop_guard"))


@pytest.fixture
def fake_task(tmp_path):
    """fake_task(extra): a task dir whose evaluator is EVALUATOR then `extra` (a later def wins)."""

    def make(extra=""):
        path = tmp_path / "fake"
        path.mkdir(exist_ok=True)
        (path / "evaluator.py").write_text(EVALUATOR + extra)
        return path

    return make


@pytest.fixture
def run(tmp_path, monkeypatch, fake_task):
    """A run of the fake task: its score is the number in src/score.txt (baseline 1.0)."""
    from skydiscover.skyopt import finalize, start
    from skydiscover.skyopt.core import devices

    task_dir = fake_task("from stats import BASE\n")  # an evaluator imports its own helpers
    (task_dir / "stats.py").write_text("BASE = 1.0\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(devices, "discover", devices.cpu_sets)  # this machine's GPUs stay out of it
    monkeypatch.setattr(finalize, "PERTURB_N", 1)  # one grade per perturbed input is enough here
    start.main([str(task_dir), "--run", str(tmp_path / "run"), "--pool", "4"])
    return tmp_path / "run"


@pytest.fixture
def put():
    """put(run, worker, score, src): seed the worker, write its score, return its work dir."""
    from skydiscover.skyopt import seed
    from skydiscover.skyopt.core import ledger

    def put_(run, worker, score, src="seed"):
        seed.main([str(run), worker, "--from", src])
        work = ledger.worker_dir(run, worker) / "work"
        (work / "src" / "score.txt").write_text(str(score))
        return work

    return put_


@pytest.fixture
def graded(capsys):
    """graded(run, worker, *flags): the JSON line grade.py prints."""
    from skydiscover.skyopt import grade

    def graded_(run, worker, *flags):
        capsys.readouterr()
        grade.main([str(run), worker, *flags])
        return json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    return graded_


@pytest.fixture
def knob():
    """knob(run, name): a file the fake evaluator reads beside its task dir, outside its hash."""
    from skydiscover.skyopt.core import ledger

    return lambda run, name: Path(ledger.load_run(run)["task"]).parent / "knobs" / name


@pytest.fixture
def adapt():
    """adapt(run, old, new): rewrite the run's fake evaluator and record the new task hash."""
    from skydiscover.skyopt.core import ledger, snapshot, task

    def adapt_(run, old, new):
        meta = ledger.load_run(run)
        path = Path(meta["task"]) / "evaluator.py"
        text = path.read_text()
        assert old in text, old
        path.write_text(text.replace(old, new))
        task.load.cache_clear()
        meta["task_hash"] = snapshot.content_hash(path.parent)
        ledger.write_json(run / "run.json", meta)

    return adapt_
