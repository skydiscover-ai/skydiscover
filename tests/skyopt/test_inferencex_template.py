"""The inferencex-agentx template and its example config, on CPU: serve.json, routing, guards."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

from skydiscover.skyopt.core import snapshot

TEMPLATE = Path(__file__).resolve().parents[2] / "benchmarks" / "serving" / "inferencex-agentx"
EXAMPLE = TEMPLATE / "examples" / "muse-spark-mi355x"


def load(name, config):
    """A fresh import of evaluator.py, which reads INFX_CONFIG once, at import."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("INFX_CONFIG", str(config))
        spec = importlib.util.spec_from_file_location(name, TEMPLATE / "evaluator.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def plan():
    spec = importlib.util.spec_from_file_location("ix_plan", TEMPLATE / "harness" / "plan_point.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.plan


@pytest.fixture(scope="module")
def evaluator():
    return load("ix_evaluator", EXAMPLE)


def workspace(tmp_path, serve):
    (tmp_path / "serve.json").write_text(json.dumps(serve))
    return tmp_path


SIM = "if SIMULATE_ACC_LEN > 0:\n"  # a line of the seed's simulation code


def seeded(evaluator, tmp_path, monkeypatch):
    """A workspace seeded from a two-file pristine package."""
    pristine = tmp_path / "pristine" / "sglang"
    pristine.mkdir(parents=True)
    (pristine / "__init__.py").write_text(SIM)
    (pristine / "_C.abi3.so").write_bytes(b"\x7fELF")
    monkeypatch.setattr(evaluator, "HERE", tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()  # as task.seed leaves it
    evaluator.seed(ws)
    return ws


def test_serve_json_layers_on_the_recipe(evaluator, tmp_path):
    ws = workspace(
        tmp_path,
        {
            "all": {"args": {"stream-interval": "20"}, "env": {"MY_FLAG": 1}},
            "hicache": {"args": {"max-running-requests": "32", "prefill-decode-interval": None}},
        },
    )
    args, env = evaluator._spec(ws, "hicache", simulate=True)
    assert args["stream-interval"] == "20"
    assert args["max-running-requests"] == "32"  # the shape's entry applies last
    assert "prefill-decode-interval" not in args  # null drops a recipe arg
    assert env["MY_FLAG"] == "1"
    assert env["SGLANG_SIMULATE_ACC_LEN"]  # the benchmark's simulated acceptance stays in
    _, env = evaluator._spec(ws, "hicache", simulate=False)  # the accuracy gate verifies for real
    assert not [k for k in env if k.startswith("SGLANG_SIMULATE_")]


@pytest.mark.parametrize(
    "serve",
    [
        {"all": {"args": {"speculative-num-draft-tokens": "4"}}},
        {"hicache": {"env": {"SGLANG_SIMULATE_ACC_LEN": "6"}}},
        {"all": {"env": {"HIP_VISIBLE_DEVICES": "0"}}},
        {"all": {"args": {"speculative-num-draft-tokens=4": True}}},
        {"all": {"env": {"OPENSSL_CONF": "/tmp/evil.cnf"}}},  # a path the grade never sees
    ],
)
def test_serve_json_cannot_touch_what_the_benchmark_fixes(evaluator, tmp_path, serve):
    with pytest.raises(ValueError, match="may not set"):
        evaluator._spec(workspace(tmp_path, serve), "hicache", simulate=True)


@pytest.mark.parametrize(
    "conc, serve, want",
    [
        (1, None, {"recipe": "agentic.yaml", "shape": "kvnone", "kv": "none", "dram": 0}),
        (16, None, {"recipe": "agentic.yaml", "kv": "dram"}),  # HiCache starts at c16, as published
        (
            64,
            None,
            {
                "recipe": "agentic.yaml",
                "shape": "hicache",
                "kv": "dram",
                "backend": "hicache",
                "meta": '{"name": "hicache"}',
                "dram": 2549,
            },
        ),
        (56, None, {"recipe": "agentic_hiconc.yaml"}),  # the extra HiCache points
        (96, None, {"recipe": "agentic_hiconc.yaml"}),
        (16, {"kvnone_c16": {"args": {}}}, {"recipe": "agentic_kvn.yaml", "kv": "none", "dram": 0}),
        (16, {"kvnone_c12": {}}, {"kv": "dram"}),  # another point's entry changes nothing
        (64, {"kvnone_c64": {}}, {"kv": "dram"}),  # outside c10-c28 the entry changes nothing
    ],
)
def test_routing_picks_each_points_recipe_and_kv_offload(plan, conc, serve, want):
    point = plan(json.loads((EXAMPLE / "task.json").read_text()), conc, serve)
    assert {k: point[k] for k in want} == want


def test_exactness_scores_against_the_seed_reference(evaluator, tmp_path, monkeypatch):
    ref, reference, detail = {}, tmp_path / "reference.json", {}
    monkeypatch.setattr(evaluator, "EXACT", {})
    monkeypatch.setattr(evaluator, "_complete", lambda *a: pytest.fail("no server call when off"))
    assert evaluator._exactness("http://x", ref, True, reference, detail) == []
    monkeypatch.setattr(evaluator, "EXACT", {"prompts": 3, "max_tokens": 8})
    monkeypatch.setattr(evaluator, "_complete", lambda url, p, m: f"echo:{p}")
    assert evaluator._exactness("http://x", ref, True, reference, detail) == []  # the seed sets it
    assert detail["exactness"] == {"matched": 3, "prompts": 3}
    assert json.loads(reference.read_text())["exactness"] == ref["exactness"]
    for threshold, want in ((1.0, ["exactness: 2/3 greedy outputs matched the seed"]), (0.6, [])):
        monkeypatch.setattr(
            evaluator, "EXACT", {"prompts": 3, "max_tokens": 8, "threshold": threshold}
        )
        raced = iter([f"echo:{p}" for p in evaluator._prompts(2)] + ["raced"])
        monkeypatch.setattr(evaluator, "_complete", lambda url, p, m: next(raced))
        assert evaluator._exactness("http://x", ref, False, reference, detail) == want


def test_a_grade_copy_of_the_seed_is_the_seed(evaluator, tmp_path, monkeypatch):
    ws = seeded(evaluator, tmp_path, monkeypatch)
    (ws / "sglang" / "k.o").write_bytes(b"")  # a stray build output
    snapshot.copy(ws, tmp_path / "copy", evaluator.CONFIG)
    assert (tmp_path / "copy" / "sglang" / "_C.abi3.so").is_file()
    assert evaluator._is_seed(tmp_path / "copy") and evaluator._is_seed(ws)


@pytest.mark.parametrize(
    "files, reason",
    [
        ({"yardstick/run": "export SGLANG_SIMULATE_ACC_LEN=4"}, "the gate ran"),
        ({"sglang/w.py": "x = 1"}, "the gate ran"),
        ({"sitecustomize.py": ""}, "remove sitecustomize.py: work/ holds only sglang/"),
        ({"sglang/yardstick/hook.py": "SGLANG_SIMULATE_ACC_LEN"}, "simulated-acceptance"),
        ({"serve.json": '{"all": {"env": {"X": "SGLANG_SIMULATE_ACC_LEN"}}}'}, "simulated"),
        ({"sglang/w.py": "if self._simulate_acc_len > 0:"}, "simulated"),  # in any case
        ({"sglang/__init__.py": "", "sglang/w.py": SIM}, "simulated"),  # a seed line moved
        ({"sglang/w.py": Path("../../w.py")}, "replace the links sglang/w.py with files"),
        ({"sglang/w.py": "x = 1\fSGLANG_SIMULATE_ACC_LEN = 9"}, "simulated"),  # a hidden break
        (
            {"sglang/w.py": "\uff33\uff29\uff2d\uff35\uff2c\uff21\uff34\uff25_ACC_LEN = 9"},
            "simulated",
        ),
        ({"sglang/__pycache__/accel.so": "SGLANG_SIMULATE_ACC_LEN"}, "simulated"),
        ({"sglang/__init__.py/w.py": "x = 1"}, "simulated"),  # a file turned into a directory
    ],
)
def test_a_grade_scans_all_of_work_and_refuses_anything_else_there(
    evaluator, tmp_path, monkeypatch, files, reason
):
    ws = seeded(evaluator, tmp_path, monkeypatch)
    for path, text in files.items():
        if (ws / path).parent.is_file():
            (ws / path).parent.unlink()
        (ws / path).parent.mkdir(exist_ok=True)
        if isinstance(text, Path):  # a link to that target
            (ws / path).symlink_to(text)
        else:
            (ws / path).write_text(text)
    (tmp_path / "reference.json").write_text('{"points": {"c64": {}}}')  # the seed has graded
    monkeypatch.setenv("SKYOPT_STATE", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(evaluator, "_gate", lambda *a: ["the gate ran"])
    result = evaluator.evaluate(ws)
    assert result["ok"] is False and reason in result["reason"]


def test_the_server_sees_the_package_alone(evaluator, tmp_path, monkeypatch):
    ws = seeded(evaluator, tmp_path, monkeypatch)
    (ws / "sitecustomize.py").write_text("")
    seen = {}

    class Exits:  # a server that exits at once
        returncode = 1

        def __init__(self, argv, cwd, env, **kw):
            seen.update(cwd=Path(cwd), path=env["PYTHONPATH"])

        def poll(self):
            return 1

    monkeypatch.setattr(evaluator.subprocess, "Popen", Exits)
    monkeypatch.setattr(evaluator, "_stop", lambda proc: None)
    monkeypatch.setattr(evaluator.tempfile, "tempdir", str(tmp_path))
    with open(tmp_path / "server.log", "w") as log, pytest.raises(RuntimeError, match="healthy"):
        evaluator._serve(ws, "hicache", simulate=True, log=log)
    assert seen["path"] == str(seen["cwd"]) and os.listdir(seen["cwd"]) == ["sglang"]
    assert (seen["cwd"] / "sglang").resolve() == (ws / "sglang").resolve()


def test_a_task_without_config_fails_its_grade_cleanly(tmp_path):
    result = load("ix_bare", tmp_path / "missing").evaluate(tmp_path)
    assert result["combined_score"] == 0.0 and "task.json" in result["reason"]
