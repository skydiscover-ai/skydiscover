"""hotswap.selftest: its edits, its run, the verdict and limits it reads from the submits; and
newtask, which turns its report into a SkyOpt task with its yardstick scripts."""

import ast
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from skydiscover.skyopt.hotswap import launch, newtask, selftest, tasks

TASKS = Path(__file__).resolve().parents[2] / "benchmarks" / "skyopt"
LAYERNORM = '''import torch


class RMSNorm(CustomOp):
    """Root mean square normalization."""

    def __init__(self, hidden_size):
        self.hidden_size = hidden_size

    def forward_native(
        self,
        x: torch.Tensor,
        residual=None,
    ):
        """PyTorch-native implementation."""
        return x

    def forward_cuda(self, x, residual=None):
        # a comment stays above the statement it explains
        if residual is None:
            return x
        return x, residual

    @staticmethod
    def forward_static(weight, x):
        return x

    def forward_short(self, x): return x


class GemmaRMSNorm(CustomOp):
    def forward_native(self, x):
        return x
'''
LOGITS = """class LogitsProcessor(PluggableLayer):
    def forward(self, lm_head, hidden_states, embedding_bias=None):
        return lm_head(hidden_states)
"""


def first_lines(source: str, cls: str) -> dict:
    """The first statement of each method of `cls`, after its docstring."""
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == cls)
    body = {f.name: f.body for f in node.body if isinstance(f, ast.FunctionDef)}
    return {
        name: ast.unparse(b[1] if isinstance(b[0], ast.Expr) else b[0]) for name, b in body.items()
    }


SEED = {"prefill_2048": 1000.0, "decode_c1": 100.0}


def row(score=1.0, ok=True, nll=0.0002, decode=0.001, gates=None, seed_speed=1.0, error=None):
    """A submit's results.jsonl row; `gates`, the seed's greedy outputs in each round."""
    cases = {k: v * seed_speed for k, v in SEED.items()}
    gates = gates or [["a", "b"], ["a", "b"]]
    rounds = [{"seed": {"gate": [{"tokens": t} for t in g], "cases": cases}} for g in gates]
    out = {"score": score, "ok": ok, "ratios": dict.fromkeys(SEED, score), "rounds": rounds}
    out.update(total_s=60.0, swaps=[{"swap_s": 0.02, "capture_s": 5.0}] * 4, gate_match=1.0)
    out.update(nll_change=nll, decode_change=decode)
    if error:
        out.update(error=error, ratios={}, score=0.0, ok=False, rounds=[])
    return out


def report(fresh_slow=0.80, **slow):
    """What run() measured before the submits: fresh engines on the seed and on the slow edit,
    which read it `fresh_slow` of the seed; `slow` adds to the latter's reading."""
    edited = {k: v * fresh_slow for k, v in SEED.items()}
    return {
        "fresh_seed": {"cases": dict(SEED), "ready_s": 50.0, "measure_s": 20.0},
        "fresh_slow": {"cases": edited, "ready_s": 52.0, **slow},
        "grade": {"grade_s": 120.0, "start_s": 95.0, "measure_s": 20.0},
    }


def rows(**kinds):
    """A trustworthy engine's submits: the NLL misses the decode edit, the decode check sees it."""
    out = {"noop": [row(1.002), row(0.998), row(1.001)], "slow": [row(0.81)]}
    out.update(numeric=[row(0.99, ok=False, nll=0.02)], decode=[row(0.99, decode=0.4)])
    return {**out, "revert": [row(1.0)], **kinds}


START_FAILS = SystemExit("vLLM exited (-9) while starting: engine.log")


def run_on_fakes(monkeypatch, state, opts, starts):
    """selftest.run with engines that start, or exit at once, and submits that read rows():
    its report and the edit each submit got."""
    measured, submitted = report(), []
    queue = [r for rs in rows().values() for r in rs]

    def fresh(state, opts, workload, keep=False, probes=1):
        if not starts:
            raise START_FAILS
        return measured["fresh_seed" if keep else "fresh_slow"]

    def cold_reading(state, opts, workload, probe=False):
        if not starts:
            raise START_FAILS
        return {"cases": dict(SEED), "ready_s": 95.0, "measure_s": 20.0}

    def submit(state, candidate, workload, rounds):
        submitted.append(Path(candidate).name)
        return queue.pop(0)

    monkeypatch.setattr(selftest, "fresh", fresh)
    monkeypatch.setattr(launch, "cold_reading", cold_reading)
    monkeypatch.setattr(selftest.engine, "submit", submit)
    monkeypatch.setattr(launch, "stop", lambda state: None)
    return selftest.run(state, opts, state.parent / "w.json"), submitted


def test_selftest_submits_each_of_its_edits_and_saves_its_verdict(tmp_path, monkeypatch):
    rel, _ = selftest.TARGETS["vllm"]
    logits, _, arg = selftest.DECODE_TARGETS["vllm"]
    tree = tmp_path / "tree"
    (tree / rel).parent.mkdir(parents=True)
    (tree / rel).write_text(LAYERNORM)
    (tree / logits).write_text(LOGITS)
    (tree / "vllm" / "_C.so").write_bytes(b"\x7fELF")
    opts = launch.options("M", "vllm", tree)
    for name, starts in (("start-fails", False), ("starts", True)):
        r, submitted = run_on_fakes(monkeypatch, tmp_path / name, opts, starts)
        saved = json.loads((tmp_path / name / "selftest" / "report.json").read_text())
        assert saved["verdict"] == r["verdict"], name
        if starts:
            noops = ["noop"] * selftest.NOOP_SUBMITS
            assert submitted == [*noops, "slow", "numeric", "decode", "noop"]  # then the revert
            assert r["verdict"] == "trusted" and r["failed"] == []
        else:
            assert submitted == [] and r["failed"] == ["start"]
            assert r["verdict"] == "does not start" and r["why"] == "a production engine does too"
            assert "does not start here" in selftest.lines(r)[0]

    made = tmp_path / "starts" / "selftest"  # the edits, each at the start of every forward
    assert (tree / rel).read_text() == LAYERNORM
    assert all((made / kind / "vllm" / "_C.so").is_symlink() for kind in selftest.LINES)
    numeric = (made / "numeric" / rel).read_text()
    assert first_lines(numeric, "RMSNorm") == {
        "__init__": "self.hidden_size = hidden_size",
        "forward_native": "x = _hotswap_selftest_shift(x)",  # after the docstring
        "forward_cuda": "x = _hotswap_selftest_shift(x)",
        "forward_static": "return x",  # its second argument is no input
        "forward_short": "return x",  # def and body on one line
    }
    assert "_hotswap_selftest" not in numeric.split("class GemmaRMSNorm")[1].split("\ndef ")[0]
    cuda = (made / "slow" / rel).read_text().split("def forward_cuda")[1].splitlines()
    assert cuda[1].strip() == "_hotswap_selftest_spin(x)"
    assert cuda[2].strip().startswith("# a comment")
    noop = (made / "noop" / rel).read_text()
    assert ast.dump(ast.parse(noop)) == ast.dump(ast.parse(LAYERNORM))  # a comment, twice
    assert noop.count(selftest.LINES["noop"]) == 2
    assert selftest.LINES["decode"].format(x=arg) in (made / "decode" / logits).read_text()
    assert (made / "decode" / rel).read_text() == LAYERNORM
    with pytest.raises(SystemExit, match="no class RMSNorm"):
        selftest.edit("x = 1\n", "RMSNorm", "slow")

    installed = tmp_path / "site" / "hotswap_installed"
    installed.mkdir(parents=True)
    monkeypatch.syspath_prepend(str(installed.parent))
    for text in ("X = 1\n", "X = 2\n"):  # each run copies the package as installed now
        (installed / "__init__.py").write_text(text)
        copy = selftest.installed_tree("hotswap_installed", tmp_path / "copy")
        assert (copy / "hotswap_installed" / "__init__.py").read_text() == text


NAN = float("nan")
NOISY = [row(1.002, ok=False, nll=0.0025), row(0.999, nll=0.0007), row(1.0, nll=0.0005)]
HUNG = {"error": "Hung: x", "rounds": [], "ratios": {}, "score": 0.0, "ok": False, "swaps": []}
JUDGED = [  # (name, what run() measured, the submits that differ from rows(), the checks failed)
    ("trusted", {}, {}, []),
    ("the-slow-edit-never-ran", {}, {"slow": [row(0.999)]}, ["slow"]),
    ("a-restart-reads-it-otherwise", {"fresh_slow": 0.95}, {}, ["slow"]),
    (
        "the-fresh-engine-does-not-start",
        {"error": "SystemExit: vLLM exited (1) while starting"},
        {},
        ["slow"],
    ),
    ("the-fresh-engine-captured-other-graphs", {"decode_graphs": True}, {}, ["slow"]),
    ("the-gate-let-an-error-through", {}, {"numeric": [row(1.0)]}, ["numeric"]),
    (
        "refused-but-not-by-the-gate",
        {},
        {"numeric": [row(error="RuntimeError: cold")]},
        ["numeric"],
    ),
    (
        "the-error-is-within-the-nll-noise",
        {},
        {"noop": NOISY, "numeric": [row(0.9, ok=False, nll=0.005)]},
        ["numeric"],
    ),
    ("decode-under-the-floor", {}, {"decode": [row(0.99, decode=0.01)]}, ["decode"]),
    ("the-seed-reads-slower-after", {}, {"revert": [row(0.9)]}, ["revert"]),
    ("other-outputs-after", {}, {"revert": [row(gates=[["a", "b"], ["a", "x"]])]}, ["revert"]),
    ("the-seed-itself-slowed", {}, {"revert": [row(seed_speed=0.9)]}, ["revert"]),
    ("the-revert-hung", {}, {"revert": [HUNG]}, ["revert"]),
    ("nan-nll-after", {}, {"revert": [row(nll=NAN)]}, ["revert"]),
    ("too-noisy-to-trust", {}, {"noop": [row(1.05), row(1.0), row(1.0)]}, ["noop"]),
    (
        "noop-broke",  # nothing to compare against
        {},
        {"noop": [row(error="RuntimeError: boom"), row(), row()]},
        ["noop", "slow", "revert"],
    ),
]


def test_hot_swaps_are_trusted_only_when_every_check_passes_within_limits_it_measures():
    for name, measured, submits, failed in JUDGED:
        r = report(**measured)
        r.update(selftest.judge(r, rows(**submits)))
        assert r["failed"] == failed, name
        assert r["verdict"] == ("grade fresh" if failed else "trusted"), name
        assert selftest.lines(r)[-1] == (
            f"verdict: grade on fresh engines here; failed: {', '.join(failed)}"
            if failed
            else "verdict: trusted. Hot swaps measure what a restart measures here."
        ), name

    r = report()  # the limits cover what unchanged code moves within and across engines
    r.update(selftest.judge(r, rows()))
    assert r["recommend"] == {
        "min_effect": pytest.approx(0.006),  # 3 x the no-op submits' 0.2%
        "max_nll_change": pytest.approx(0.0006),
        "max_decode_change": selftest.MIN_DECODE_LIMIT,
        "max_contamination": selftest.MIN_CONTAMINATION,
    }
    assert r["cost"]["capture_s"] == 5.0 and r["cost"]["start_s"] == 52.0
    assert r["cost"]["grade_over_submit"] == 2.0  # a 120 s grade against a 60 s submit

    probe = {"prefix": 0.010, "batch": 0.012, "reuse": 0.0, "prefix_cached": 1.0}
    gate = [{"tokens": [5, 6], "logprobs": [-0.1, -0.3], "top": [{5: -0.1}, {6: -0.3}]}]
    moved = [{"tokens": [5, 6], "logprobs": [-0.12, -0.32], "top": [{5: -0.12}, {6: -0.32}]}]
    r["fresh_seed"].update(nll=2.0, gate=gate, contamination=[probe, probe])
    r["fresh_slow"].update(nll=2.002, gate=moved, contamination=[{**probe, "batch": 0.032}])
    r.update(selftest.judge(r, rows(noop=NOISY)))
    assert r["recommend"]["max_nll_change"] == pytest.approx(0.0075)  # 3 x the noisiest no-op
    assert r["recommend"]["max_decode_change"] == pytest.approx(0.06)  # 3 x the other engine's
    assert r["recommend"]["max_contamination"] == pytest.approx(0.06)  # 3 x its 0.02 spread
    assert r["verdict"] == "trusted" and r["checks"]["noop"]["workload_limit_too_tight"]
    assert any("NLL moved 2.00% against a limit of 0.75%" in line for line in selftest.lines(r))


REPORT = {
    "verdict": "trusted",
    "failed": [],
    "recommend": {
        "min_effect": 0.012,
        "max_nll_change": 0.0006,
        "max_decode_change": 0.03,
        "max_contamination": 0.027,
    },
    "cost": {"submit_s": 70},
}
LIMITS = {
    "nll": "max_nll_change",
    "gate": "max_decode_change",
    "contamination": "max_contamination",
}
GRADES_ONLY = [  # (name, the selftest report, what the prompt's last paragraph adds)
    ("untrusted", {**REPORT, "verdict": "grade fresh", "failed": ["slow"]}, "(slow)."),
    (
        "does-not-start",
        {"verdict": "does not start", "failed": ["start"], "error": "x"},
        "(start).",
    ),
    ("no-yardstick", None, ""),  # original SkyOpt: every reading a grade
]


@pytest.fixture
def templates(tmp_path, monkeypatch):
    """Copies of the task templates, with the files their setup writes, which a task makes anew."""
    for name in newtask.TEMPLATES.values():
        shutil.copytree(TASKS / name, tmp_path / name, ignore=shutil.ignore_patterns(*newtask.SKIP))
        (tmp_path / name / "golden.json").write_text("{}")
        (tmp_path / name / "pristine").mkdir()
    monkeypatch.setattr(newtask, "TASKS", tmp_path)
    monkeypatch.setattr(newtask, "_version", lambda engine: "9.9.9")
    return tmp_path


def limits(task):
    """The limits a task's workload.json sets, by section."""
    spec = json.loads((task / "workload.json").read_text())
    return {section: spec[section]["max_change"] for section in LIMITS}


def yardstick(task, script, *args, **env):
    """A task's yardstick script, run with a python3 that prints its arguments."""
    python = task.parent / "bin" / "python3"
    python.parent.mkdir(exist_ok=True)
    python.write_text('#!/usr/bin/env bash\necho "$@"\n')
    python.chmod(0o755)
    env = {
        "PATH": f"{python.parent}{os.pathsep}{os.environ['PATH']}",
        "HOTSWAP_WORKLOAD": "/w",
    } | env
    path = task / "seed" / "yardstick" / script
    return subprocess.run(["bash", str(path), *args], env=env, capture_output=True, text=True)


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_a_task_for_another_model_carries_its_selftest_limits_and_a_yardstick_if_trusted(
    templates, engine
):
    template = limits(templates / newtask.TEMPLATES[engine])
    task = newtask.make(f"{engine}-new", engine, "org/new-model", ["--tp", "2"], REPORT)
    serve = json.loads((task / "serve.json").read_text())
    assert serve["model"] == "org/new-model" and serve["server_args"] == ["--tp", "2"]
    assert serve["selftest"]["verdict"] == "trusted" and not [k for k in serve if "max_" in k]
    assert limits(task) == {section: REPORT["recommend"][key] for section, key in LIMITS.items()}
    prompt = (task / "prompt.txt").read_text()
    assert f"Make org/new-model serve faster under {newtask.NAMES[engine]} 9.9.9" in prompt
    assert "more than 0.06% from the seed's" in prompt and "work/yardstick/run" in prompt
    assert (task / "seed" / "yardstick" / "README.md").is_file()
    assert not (task / "golden.json").exists() and not (task / "pristine").exists()

    tiers = {"HOTSWAP_STATE": "/full", "HOTSWAP_STATE_FAST": "/fast"}
    submit = ["-m", "skydiscover.skyopt.hotswap.engine", "submit", "/full", ".", "--workload", "/w"]
    assert yardstick(task, "run", **tiers).stdout.split() == submit
    assert yardstick(task, "run", "fast", **tiers).stdout.split()[3] == "/fast"
    missing = yardstick(task, "run", "fast", HOTSWAP_STATE="/full")
    assert missing.returncode and "HOTSWAP_STATE_FAST" in missing.stderr and not missing.stdout
    unknown = yardstick(task, "run", "slow", **tiers)
    assert unknown.returncode == 2 and "usage" in unknown.stderr and not unknown.stdout
    status = "-m skydiscover.skyopt.hotswap.engine status"
    assert yardstick(task, "status", **tiers).stdout.splitlines() == [
        f"full: {status} /full --brief",
        f"fast: {status} /fast --brief",
    ]
    only = yardstick(task, "status", HOTSWAP_STATE="/full").stdout.splitlines()
    assert only[1] == "fast: no fast engine runs for this task"

    cases = templates / "cases.json"
    cases.write_text(json.dumps({"prefill": [], "decode": [{"concurrency": 8}], "corpus": "x"}))
    task = newtask.make(f"{engine}-cases", engine, "org/new-model", workload=cases)
    spec = json.loads((task / "workload.json").read_text())
    assert spec["decode"] == [{"concurrency": 8}] and spec["corpus"] == "corpus.txt"
    assert limits(task) == template
    with pytest.raises(SystemExit, match="exists"):
        newtask.make(f"{engine}-cases", engine, "org/other")

    for name, selftest_report, note in GRADES_ONLY:
        task = newtask.make(
            f"{engine}-{name}",
            engine,
            "org/new-model",
            report=selftest_report,
            yardstick=selftest_report is not None,
        )
        prompt = (task / "prompt.txt").read_text()
        assert not (task / "seed").exists() and "work/yardstick" not in prompt, name
        assert "Make org/new-model serve faster" in prompt, name
        assert prompt.endswith(f"{note}\n") and newtask.NO_YARDSTICK in prompt, name
        assert newtask.NO_YARDSTICK in (task / "README.md").read_text(), name
        (task / "pristine" / engine).mkdir(parents=True)
        (task / "pristine" / engine / "__init__.py").write_text("")
        tasks.seed(templates / f"ws-{name}", task, engine)  # a task without seed/ files
        assert (templates / f"ws-{name}" / engine / "__init__.py").is_file(), name
    assert limits(templates / f"{engine}-does-not-start") == template
    with pytest.raises(SystemExit, match="no verdict"):
        newtask.make(f"{engine}-bad", engine, "org/new-model", report={"failed": ["start"]})
    assert not (templates / f"{engine}-bad").exists()
