"""The inferencex-agentx template and its example config, on CPU: serve.json, routing, guards."""

import importlib.util
import json
from pathlib import Path

import pytest

from skydiscover.skyopt import snapshot

TEMPLATE = Path(__file__).resolve().parents[2] / "benchmarks" / "skyopt" / "inferencex-agentx"
EXAMPLE = TEMPLATE / "examples" / "muse-spark-mi355x"


def load(name, config):
    """A fresh import of adapter.py, which reads INFX_CONFIG once, at import."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("INFX_CONFIG", str(config))
        spec = importlib.util.spec_from_file_location(name, TEMPLATE / "adapter.py")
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
def adapter():
    return load("ix_adapter", EXAMPLE)


def workspace(tmp_path, serve):
    (tmp_path / "serve.json").write_text(json.dumps(serve))
    return tmp_path


def test_serve_json_layers_on_the_recipe(adapter, tmp_path):
    ws = workspace(
        tmp_path,
        {
            "all": {"args": {"stream-interval": "20"}, "env": {"MY_FLAG": 1}},
            "hicache": {"args": {"max-running-requests": "32", "prefill-decode-interval": None}},
        },
    )
    args, env = adapter._spec(ws, "hicache", simulate=True)
    assert args["stream-interval"] == "20"
    assert args["max-running-requests"] == "32"  # the shape's entry applies last
    assert "prefill-decode-interval" not in args  # null drops a recipe arg
    assert env["MY_FLAG"] == "1"
    assert env["SGLANG_SIMULATE_ACC_LEN"]  # the benchmark's simulated acceptance stays in
    _, env = adapter._spec(ws, "hicache", simulate=False)  # the accuracy gate verifies for real
    assert not [k for k in env if k.startswith("SGLANG_SIMULATE_")]


@pytest.mark.parametrize(
    "serve",
    [
        {"all": {"args": {"speculative-num-draft-tokens": "4"}}},
        {"hicache": {"env": {"SGLANG_SIMULATE_ACC_LEN": "6"}}},
        {"all": {"env": {"HIP_VISIBLE_DEVICES": "0"}}},
    ],
)
def test_serve_json_cannot_touch_what_the_benchmark_fixes(adapter, tmp_path, serve):
    with pytest.raises(ValueError, match="may not set"):
        adapter._spec(workspace(tmp_path, serve), "hicache", simulate=True)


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


def test_exactness_scores_against_the_seed_reference(adapter, tmp_path, monkeypatch):
    ref, reference, detail = {}, tmp_path / "reference.json", {}
    monkeypatch.setattr(adapter, "EXACT", {})
    monkeypatch.setattr(adapter, "_complete", lambda *a: pytest.fail("no server call when off"))
    assert adapter._exactness("http://x", ref, True, reference, detail) == []
    monkeypatch.setattr(adapter, "EXACT", {"prompts": 3, "max_tokens": 8})
    monkeypatch.setattr(adapter, "_complete", lambda url, p, m: f"echo:{p}")
    assert adapter._exactness("http://x", ref, True, reference, detail) == []  # the seed sets it
    assert detail["exactness"] == {"matched": 3, "prompts": 3}
    assert json.loads(reference.read_text())["exactness"] == ref["exactness"]
    for threshold, want in ((1.0, ["exactness: 2/3 greedy outputs matched the seed"]), (0.6, [])):
        monkeypatch.setattr(
            adapter, "EXACT", {"prompts": 3, "max_tokens": 8, "threshold": threshold}
        )
        raced = iter([f"echo:{p}" for p in adapter._prompts(2)] + ["raced"])
        monkeypatch.setattr(adapter, "_complete", lambda url, p, m: next(raced))
        assert adapter._exactness("http://x", ref, False, reference, detail) == want


def test_a_grade_copy_of_the_seed_is_the_seed(adapter, tmp_path, monkeypatch):
    pristine = tmp_path / "pristine" / "sglang"
    pristine.mkdir(parents=True)
    (pristine / "__init__.py").write_text("")
    (pristine / "_C.abi3.so").write_bytes(b"\x7fELF")
    monkeypatch.setattr(adapter, "HERE", tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()  # as task.seed leaves it
    adapter.seed(ws)
    (ws / "sglang" / "k.o").write_bytes(b"")  # a stray build output
    snapshot.copy(ws, tmp_path / "copy", adapter.CONFIG)
    assert (tmp_path / "copy" / "sglang" / "_C.abi3.so").is_file()
    assert adapter._is_seed(tmp_path / "copy") and adapter._is_seed(ws)


def test_a_task_without_config_fails_its_grade_cleanly(tmp_path):
    result = load("ix_bare", tmp_path / "missing").evaluate(tmp_path)
    assert result["score"] == 0.0 and "task.json" in result["detail"]["reason"]
