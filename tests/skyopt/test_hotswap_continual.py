"""hotswap.continual: each traffic shape compiles once, seeded from the deployed code, on the
parallelism its measurements chose; a known shape redeploys."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from skydiscover.skyopt.hotswap import candidates, continual, launch

SHAPE_A = {"prefill": [{"tokens": 2048, "requests": 8}], "decode": []}
SHAPE_B = {"prefill": [{"tokens": 8192, "requests": 4}], "decode": []}


class FakeCompiler(continual.Compiler):
    """Engines, setup and the fleet replaced. A shape's run adds `fleet.runs[key]` as a line of
    vllm/a.py; None verifies nothing (VOID), RuntimeError fails to start."""

    def __init__(self, config_path, fleet):
        super().__init__(config_path)
        self.fleet, self.calls = fleet, []
        self.served = {}  # engine state -> the server args it started with

    def engine_command(self, where, args, key=None):
        self.calls.append(("engine", args[0], where["state"]))
        if args[0] == "start":
            self.served[where["state"]] = self.server_args(key)

    def setup_task(self, task, seed):
        self.calls.append(("setup", str(seed), self.fleet_env(task)["HOTSWAP_STATE"]))

    def end_fleet(self, key):
        self.calls.append(("end", key))

    def launch_fleet(self, task, key):
        self.calls.append(("fleet", key))
        line = self.fleet.runs[key]
        if line is RuntimeError:
            raise RuntimeError("the fleet did not start")
        out = Path(self.config["project"]) / "outputs" / "skyopt" / task.name
        out.mkdir(parents=True, exist_ok=True)
        seed = self.deployed_tree()
        if line:
            new = out / "new"
            (new / "vllm").mkdir(parents=True)
            (new / "vllm" / "a.py").write_text((seed / "vllm" / "a.py").read_text() + line + "\n")
            (out / "patch.diff").write_text(continual.tree_diff(seed, new, "vllm"))
        verdict = self.fleet.verdict if line else "VOID"
        (out / "result.json").write_text(json.dumps({"summary": {"verdict": verdict}}))


@pytest.fixture
def loop(tmp_path, monkeypatch):
    """A config of the vllm-pr template on one yard; `compiler(shape)` sets the traffic first."""
    monkeypatch.setattr(continual, "SETTLED_S", -1)  # the fake fleet writes its folder at once
    pristine = tmp_path / "pristine"
    (pristine / "vllm").mkdir(parents=True)
    (pristine / "vllm" / "a.py").write_text("X = 1\n")
    (pristine / "vllm" / "_C.so").write_bytes(b"\x7fELF")
    template = tmp_path / "repo" / "benchmarks" / "skyopt" / "vllm-pr"
    (template / "seed").mkdir(parents=True)
    (template / "adapter.py").write_text("")
    (template / "serve.json").write_text(json.dumps({"model": "M", "server_args": []}))
    (template / "workload.json").write_text(json.dumps({"corpus": "corpus.txt", "gate": {}}))
    config = {
        "state": str(tmp_path / "state"),
        "engine": "vllm",
        "model": "M",
        "hardware": "MI355X",
        "pristine": str(pristine),
        "template": str(template),
        "traffic": str(tmp_path / "traffic.json"),
        "project": str(tmp_path / "proj"),
        "yard": {"state": str(tmp_path / "yard"), "pin": "GPU-0"},
        "fleet": {"writers": 2, "hours": 1},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    Path(config["state"]).mkdir()
    fleet = SimpleNamespace(runs={}, verdict="OK")

    def compiler(shape):
        Path(config["traffic"]).write_text(json.dumps(shape))
        return FakeCompiler(path, fleet)

    def key(shape):
        return continual.shape_key(shape, json.loads(path.read_text()))

    state = Path(config["state"])
    return SimpleNamespace(
        compiler=compiler, key=key, config=config, path=path, fleet=fleet, state=state
    )


PAR = {"sla": {"ttft": 1.5, "tps": 40}, "gpus": "GPU-1", "hf_config": "/a"}
KEYS = [  # (a config, another, whether a compilation for one serves the other)
    ({}, {"traffic": SHAPE_B}, False),
    ({}, {"yard": {"state": "/y", "pin": "GPU-7"}}, True),  # other GPUs of the same model
    ({}, {"hardware": "MI300X"}, False),
    ({}, {"server_args": ["--tensor-parallel-size", "2"]}, False),
    ({}, {"parallelism": PAR}, False),
    ({"parallelism": PAR}, {"parallelism": {**PAR, "gpus": "GPU-2"}}, True),
    ({"parallelism": PAR}, {"parallelism": {**PAR, "sla": {"ttft": 1.5, "tps": 100}}}, False),
]


def test_a_new_shape_compiles_from_the_deployed_code_and_a_known_one_redeploys(
    loop, tmp_path, monkeypatch
):
    def key(change):
        change = dict(change)
        return continual.shape_key(change.pop("traffic", SHAPE_A), {**loop.config, **change})

    for first, second, same in KEYS:
        assert (key(first) == key(second)) == same, (first, second)

    a, b = loop.key(SHAPE_A), loop.key(SHAPE_B)
    loop.fleet.runs.update({a: "Y = 2", b: "Z = 3"})
    c = loop.compiler(SHAPE_A)
    assert c.step() == f"compiled {a}" and c.step() == "unchanged"
    tree_a = loop.state / "deployments" / a / "tree"
    assert (tree_a / "vllm" / "a.py").read_text() == "X = 1\nY = 2\n"
    assert (tree_a / "vllm" / "_C.so").is_symlink()
    task = json.loads((c.task_path(a) / "workload.json").read_text())
    assert task["prefill"] == SHAPE_A["prefill"] and task["corpus"] == "corpus.txt"
    assert c.served[loop.config["yard"]["state"]] == []

    moved = str(loop.state.parent / "moved")
    loop.path.write_text(json.dumps({**loop.config, "yard": {"state": moved, "pin": "GPU-0"}}))
    c = loop.compiler(SHAPE_B)  # an operator moved the engine: each step reads the config anew
    setup, start = ("setup", str(tree_a), moved), ("engine", "start", moved)
    assert c.step() == f"compiled {b}"
    assert c.calls.index(setup) < c.calls.index(start)  # seeded from A, measured on the moved yard
    folder = loop.state / "deployments" / b
    pr, step = (folder / "pr.diff").read_text(), (folder / "step.diff").read_text()
    assert "+Y = 2" in pr and "+Z = 3" in pr  # the pull request holds both compilations
    assert "+Z = 3" in step and "+Y = 2" not in step

    c = loop.compiler(SHAPE_A)
    assert c.step() == f"redeployed {a}" and not [call for call in c.calls if call[0] == "fleet"]
    assert c.current()["key"] == a

    out, new = tmp_path / "run", tmp_path / "run" / "new"  # a run on the current shape
    candidates.copy_tree(tree_a, new, "vllm")
    (new / "vllm" / "a.py").write_text("X = 1\nY = 2\nW = 4")  # no newline at the end
    out.joinpath("patch.diff").write_text(continual.tree_diff(tree_a, new, "vllm"))
    out.joinpath("result.json").write_text(json.dumps({"summary": {"verdict": "OK"}}))
    monkeypatch.setattr(sys, "argv", ["continual", "adopt", str(loop.path), str(out)])
    continual.main()
    assert (tree_a / "vllm" / "a.py").read_text() == "X = 1\nY = 2\nW = 4"
    assert Path(c.current()["tree"]) == tree_a and c.current()["key"] == a


def test_a_deployment_is_the_state_its_verdict_reports_and_records_aiter_s_own_diff(loop, tmp_path):
    pristine = Path(loop.config["pristine"])
    (pristine / "aiter" / "aiter" / "jit").mkdir(parents=True)
    (pristine / "aiter" / "aiter" / "__init__.py").write_text("")
    (pristine / "aiter" / "aiter" / "jit" / "module_k.so").write_bytes(b"\x7fELF")
    (pristine / "aiter" / "csrc").mkdir()
    (pristine / "aiter" / "csrc" / "k.cu").write_text("seed\n")
    c = loop.compiler(SHAPE_A)
    assert c.has_aiter()
    out, new = tmp_path / "out", tmp_path / "out" / "new"
    candidates.copy_tree(pristine, new, "vllm")
    (new / "vllm" / "a.py").write_text("X = 2")  # no newline at the end
    (new / "aiter" / "csrc" / "k.cu").write_text("edited\n")
    (out / "patch.diff").write_text(continual.tree_diff(pristine, new, "vllm", "aiter"))
    folder = loop.state / "deployments" / "k"
    (out / "result.json").write_text(json.dumps({"summary": {"verdict": "VOID"}}))
    with pytest.raises(SystemExit, match="verified nothing"):
        c.record("k", str(pristine), str(out))
    assert not folder.exists() and not folder.with_name(".k.new").exists()
    for verdict in ("FLOOR", "OK"):  # FLOOR: the control's state, or the seed's
        (out / "result.json").write_text(json.dumps({"summary": {"verdict": verdict}}))
        c.record("k", str(pristine), str(out))
        assert json.loads((folder / "deployment.json").read_text())["verdict"] == verdict
        tree = [(folder / "tree" / rel).read_text() for rel in ("vllm/a.py", "aiter/csrc/k.cu")]
        assert tree == ["X = 2", "edited\n"] and (folder / "step.diff").read_text(), verdict
    assert (folder / "tree" / "aiter" / "aiter" / "jit" / "module_k.so").is_symlink()
    aiter = (folder / "aiter.diff").read_text()
    assert aiter.startswith("--- a/csrc/k.cu\n") and "+edited" in aiter and "vllm" not in aiter
    assert "aiter" not in (folder / "pr.diff").read_text()


PANES = [  # (the lead's tmux pane, the key the loop sends it)
    ("Dangerous rm operation\n Do you want to proceed?\n ❯ 1. Yes\n   2. No\n", "2"),
    ("Do you want to proceed?\n ❯ 1. Yes\n 2. Yes, and don't ask again\n 3. No\n", "3"),
    ("Do you want to proceed?\n ❯ 1. Run it\n", "Escape"),
    ("✻ Working… (3m 2s)\n❯ \n", None),
    (  # an earlier prompt's options stay on screen: the last prompt's own count
        "Do you want to proceed?\n 1. Yes\n 2. No\n● ok\n"
        "Do you want to proceed?\n 1. Yes\n 2. Yes, always\n 3. No\n",
        "3",
    ),
]


def waits(monkeypatch, compiler, pane):
    """wait_for_result on a run whose result.json is written, the lead showing `pane`: the
    folder it returns, the seconds it slept, and the keys it sent the lead."""
    task = compiler.task_path("k")
    out = Path(compiler.config["project"]) / "outputs" / "skyopt" / task.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text("{}")
    mtime = (out / "result.json").stat().st_mtime
    slept, sent = [], []
    clock = SimpleNamespace(time=lambda: mtime + 1 + 60 * len(slept), sleep=slept.append)
    monkeypatch.setattr(continual, "time", clock)

    def run(argv, **kw):
        sent.append(argv)
        return SimpleNamespace(stdout=pane.encode())

    monkeypatch.setattr(continual.subprocess, "run", run)
    found = compiler.wait_for_result(task, "k", mtime + 0.5)  # a clock ahead of the file's time
    return found == out, slept, [argv[-1] for argv in sent if argv[:2] == ["tmux", "send-keys"]]


FAILS = [  # (a config change, the template's model, the fleet's run, what step raises, its text)
    ({}, "M", RuntimeError, RuntimeError, "the fleet did not start"),
    ({}, "M", None, SystemExit, "verified nothing"),  # VOID
    ({}, "org/other", "Y = 2", RuntimeError, "newtask"),  # a template for another model
    ({"parallelism": PAR}, "M", "Y = 2", SystemExit, "dense FFN layers and shared experts"),
]


def test_a_compilation_waits_out_its_run_and_one_that_fails_is_tried_once_more(loop, monkeypatch):
    def unmodeled(path):
        raise SystemExit("dense FFN layers and shared experts are not modeled")

    template = Path(loop.config["template"])
    serve = (template / "serve.json").read_text()
    (template / "corpus.txt").write_text("x")  # select checks it before the cost model
    monkeypatch.setattr(continual.costmodel.Model, "from_hf", unmodeled)
    for i, (change, model, run, error, why) in enumerate(FAILS):
        shape = {**SHAPE_A, "prefill": [{"tokens": 2048, "requests": 8 + i}]}  # SHAPE_A first
        loop.path.write_text(json.dumps({**loop.config, **change}))
        (template / "serve.json").write_text(json.dumps({"model": model, "server_args": []}))
        c, key = loop.compiler(shape), loop.key(shape)
        loop.fleet.runs[key] = run
        with pytest.raises(error, match=why):
            c.step()
        record = json.loads((loop.state / "failed" / key).read_text())
        assert record["attempts"] == 1 and why in record["error"], why
    loop.path.write_text(json.dumps(loop.config))
    (template / "serve.json").write_text(serve)

    c, failed = loop.compiler(SHAPE_A), loop.state / "failed" / loop.key(SHAPE_A)

    def an_hour_later():
        record = json.loads(failed.read_text())
        failed.write_text(json.dumps({**record, "at": record["at"] - continual.RETRY_S - 1}))

    assert c.step() == "unchanged" and c.current() is None
    an_hour_later()  # an API outage passed: one more attempt
    with pytest.raises(RuntimeError):
        c.step()
    assert json.loads(failed.read_text())["attempts"] == continual.MAX_ATTEMPTS
    an_hour_later()
    assert c.step() == "unchanged"  # it failed twice: the loop leaves it

    def interrupted(key):
        raise KeyboardInterrupt

    b = loop.compiler(SHAPE_B)
    monkeypatch.setattr(b, "compile", interrupted)
    with pytest.raises(KeyboardInterrupt):
        b.step()
    assert not (loop.state / "failed" / loop.key(SHAPE_B)).exists()

    monkeypatch.setattr(continual, "SETTLED_S", 60)
    for pane, key in PANES:  # the lead's prompts, declined while its run goes
        found, slept, keys = waits(monkeypatch, continual.Compiler(loop.path), pane)
        assert found and slept == [60], pane  # a poll while finalize may still be writing
        assert keys == ([key] if key else []), pane


def commands(monkeypatch):
    """What the loop runs: each subprocess.run's argv, with the env it passes."""
    ran = []
    monkeypatch.setattr(continual.subprocess, "run", lambda argv, **kw: ran.append((argv, kw)))
    return ran


TP2 = ["--tensor-parallel-size", "2"]


def test_every_engine_serves_the_config_s_args_or_the_shape_s_chosen_parallelism(loop, monkeypatch):
    Path(loop.config["traffic"]).write_text(json.dumps(SHAPE_A))
    c = continual.Compiler(loop.path)
    yard, fast = loop.config["yard"]["state"], str(loop.state.parent / "fast")
    c.config.update(server_args=TP2, yard_fast={"state": fast, "pin": "GPU-1", "layers": 16})
    c.config.update(serve={"state": "/serve", "pin": "GPU-4,GPU-5"})
    c.config["fleet"]["env"] = {"ROCR_VISIBLE_DEVICES": "GPU-2,GPU-3"}
    ran = commands(monkeypatch)
    c.restart_yards(Path(loop.config["pristine"]), "k")
    c.deploy("k")
    engines = [(argv[3:], kw["env"]) for argv, kw in ran]  # after python -m engine
    starts = [args for args, _ in engines if args[0] == "start"]
    assert len(starts) == 3 and all(args[-3:] == ["--", *TP2] for args in starts)
    workload = str(c.task_path("k") / "workload.json")  # the yards capture graphs for its sizes
    assert all(args[args.index("--capture-for") + 1] == workload for args in starts[:2])
    assert "--layers" in starts[1] and "--plain" in starts[2]
    assert not any("--" in args for args, _ in engines if args[0] == "stop")
    pins = ["GPU-0", "GPU-0", "GPU-1", "GPU-1", "GPU-4,GPU-5", "GPU-4,GPU-5"]
    for (_, env), pin in zip(engines, pins):
        assert launch.pin(pin).items() <= env.items(), pin  # each engine on its own pin
    assert c.current()["key"] == "k"

    c.launch_fleet(Path("/t/vllm-pr-k"), "k")
    lead = ran[-1][0][-1]
    assert f"HOTSWAP_STATE={yard}" in lead and f"HOTSWAP_STATE_FAST={fast}" in lead
    assert "HOTSWAP_WORKLOAD=/t/vllm-pr-k/workload.json" in lead
    assert "ROCR_VISIBLE_DEVICES=GPU-2,GPU-3" in lead
    assert "/skyopt /t/vllm-pr-k with 2 writers and a control for 1 hours" in lead
    assert "Each agent has its own GPU for grades" in lead

    choice = {"scheme": "TP2/MoE-TP2", "gpus": 2, "server_args": TP2}  # a shape's measured choice
    (loop.state / "parallelism").mkdir()
    (loop.state / "parallelism" / "k2.json").write_text(json.dumps({"choice": choice}))
    c.config.update(server_args=[], yard={"state": yard, "pin": "GPU-0,GPU-1,GPU-2,GPU-3"})
    c.engine_command(c.config["yard"], ["start", yard], "k2")
    args, env = ran[-1][0][3:], ran[-1][1]["env"]
    assert args[-3:] == ["--", *TP2] and launch.pin("GPU-0,GPU-1").items() <= env.items()
    c.launch_fleet(Path("/t/vllm-pr-k2"), "k2")
    assert "Each agent has 2 GPUs of its own" in ran[-1][0][-1]
    c.make_task("k2")
    assert json.loads((c.task_path("k2") / "serve.json").read_text())["server_args"] == TP2
