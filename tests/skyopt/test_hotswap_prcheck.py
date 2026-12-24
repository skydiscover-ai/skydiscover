"""hotswap.prcheck: a deployment's diff, mapped onto upstream's layout, applied, linted, tested
and reported."""

import shutil
import subprocess
from types import SimpleNamespace

from skydiscover.skyopt.hotswap import continual, prcheck

DIFF = """\
--- a/sglang/srt/a.py
+++ b/sglang/srt/a.py
@@ -1,3 +1,3 @@
 x = 1
--- a/looks/like/a/header
+++ b/looks/like/a/header
 z = 3
--- /dev/null
+++ b/sglang/srt/new.py
@@ -0,0 +1,2 @@
+def f():
+    return 1
\\ No newline at end of file
"""


def git(cwd, *args):
    cmd = ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args]
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout


def test_a_deployment_s_diff_applies_at_its_ref_and_onto_main_file_by_file(tmp_path):
    mapped, files = prcheck.map_paths(DIFF, "python/")  # SGLang's package is under python/
    lines = mapped.splitlines()
    assert lines[:2] == ["--- a/python/sglang/srt/a.py", "+++ b/python/sglang/srt/a.py"]
    assert lines[4:6] == ["--- a/looks/like/a/header", "+++ b/looks/like/a/header"]  # hunk lines
    assert "--- /dev/null" in lines and "+++ b/python/sglang/srt/new.py" in lines
    assert files == {
        "python/sglang/srt/a.py": {"status": "modified", "added": 1, "removed": 1},
        "python/sglang/srt/new.py": {"status": "added", "added": 2, "removed": 0},
    }
    assert prcheck.map_paths(DIFF, "")[0] == DIFF  # vLLM's package sits at the root

    upstream, old, new = tmp_path / "upstream", tmp_path / "old", tmp_path / "new"
    package = upstream / "python" / "sglang"
    package.mkdir(parents=True)
    for name in "abcd":
        (package / f"{name}.py").write_text(f"{name} = 1\nkeep = 0\n\n\n\nend = 1\n")
    git(upstream, "init", "-q", "-b", "main")
    git(upstream, "add", ".")
    git(upstream, "commit", "-qm", "base")
    git(upstream, "tag", "v1")
    shutil.copytree(package, old / "sglang")  # the engine's installed package: a deployment's seed
    shutil.copytree(package, new / "sglang")
    for name in "abcd":
        (new / "sglang" / f"{name}.py").write_text(f"{name} = 2\nkeep = 0\n\n\n\nend = 1\n")
    (new / "sglang" / "e.py").write_text("e = 1\n")
    (package / "a.py").write_text("a = 9\nkeep = 0\n\n\n\nend = 1\n")  # main moves on
    (package / "b.py").write_text("b = 1\nkeep = 0\n\nx = 0\n\nend = 1\n")
    (package / "c.py").unlink()
    git(upstream, "commit", "-qam", "main moves on")

    src = tmp_path / "work" / "src"
    assert (
        prcheck.checkout(f"file://{upstream}", "v1", src)
        == git(upstream, "rev-parse", "v1").strip()
    )
    mapped, files = prcheck.map_paths(continual.tree_diff(old, new, "sglang"), "python/")
    subprocess.run(["git", "apply", "--index", "-"], cwd=src, input=mapped, text=True, check=True)
    main = prcheck.try_main(src, tmp_path / "work" / "main", files)
    assert {p.removeprefix("python/sglang/"): r["result"] for p, r in main["files"].items()} == {
        "a.py": "conflicts",
        "b.py": "merges",
        "c.py": "fails",
        "d.py": "applies",
        "e.py": "applies",
    }
    assert main["files"]["python/sglang/a.py"]["hunks"] == 1
    assert main["commit"] == git(upstream, "rev-parse", "main").strip()


JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest">
<testcase classname="tests.test_a" name="test_ok"/>
<testcase classname="tests.test_a" name="test_wrong"><failure message="AssertionError: 1 != 2">
E   AssertionError: 1 != 2</failure></testcase>
<testcase classname="" name="tests.test_b"><error message="collection failure">
  File "vllm/platforms/cuda.py", line 3
E   AssertionError: Torch not compiled with CUDA enabled</error></testcase>
<testcase classname="tests.test_c" name="test_rocm"><skipped message="Only on ROCm"/></testcase>
<testcase classname="tests.test_c" name="test_slow"><skipped message="slow test"/></testcase>
</testsuite></testsuites>
"""


def test_the_tests_run_cover_a_changed_name_and_tell_a_gpu_need_from_a_failure(tmp_path):
    (tmp_path / "vllm").mkdir()
    source = "LIMIT = 1\n\n\ndef kept():\n    return 0\n\n\nclass Router:\n    SIZE = 4\n\n"
    (tmp_path / "vllm" / "a.py").write_text(source + "    def route(self):\n        return 2\n")
    diff = """\
--- a/vllm/a.py
+++ b/vllm/a.py
@@ -1 +1 @@
-LIMIT = 0
+LIMIT = 1
@@ -11,2 +11,2 @@ class Router:
     def route(self):
-        return 1
+        return 2
"""
    assert prcheck.changed_names(tmp_path, diff) == {"vllm/a.py": {"LIMIT", "Router", "route"}}

    tests = tmp_path / "tests"
    (tests / "platforms").mkdir(parents=True)
    (tests / "kernels").mkdir()
    imports = "from vllm.model_executor.layers.fused_moe import (\n    fused_moe,\n    other,\n)\n"
    (tests / "kernels" / "test_imports.py").write_text(imports)
    (tests / "kernels" / "test_patches.py").write_text('patch("vllm.platforms.rocm.priorities")\n')
    (tests / "platforms" / "test_rocm.py").write_text("import os\n")  # named after it
    (tests / "kernels" / "test_rocm.py").write_text("import os\n")  # another folder's name
    (tests / "kernels" / "test_near.py").write_text("import vllm.platforms.rocm_extra\n")
    gpu = "import vllm.platforms.rocm\nregister_cuda_ci(est_time=1)\nregister_amd_ci(est_time=1)\n"
    (tests / "kernels" / "test_gpu.py").write_text(gpu)
    (tests / "kernels" / "test_server.py").write_text("import vllm.platforms.rocm\nLLM(model)\n")
    names = {
        "vllm/platforms/rocm.py": {"priorities"},
        "vllm/model_executor/layers/fused_moe/fused_moe.py": {"fused_experts_impl"},
    }
    found = prcheck.find_tests(tmp_path, prcheck.ENGINES["vllm"], names)
    assert found[0]["file"] == "tests/kernels/test_patches.py"  # the one using a changed name
    assert found[0]["uses"] == ["priorities"]
    skips = {t["file"].removeprefix("tests/"): t["skip"] for t in found}
    assert skips == {
        "kernels/test_patches.py": None,
        "kernels/test_imports.py": None,
        "platforms/test_rocm.py": None,
        "kernels/test_gpu.py": "needs a GPU: registered for amd, cuda CI only",
        "kernels/test_server.py": "may start an engine",
    }

    xml = tmp_path / "junit.xml"
    xml.write_text(JUNIT)
    res = prcheck.outcomes(xml)
    counts = {k: res[k] for k in ("passed", "failed", "skipped", "gpu")}
    assert counts == {"passed": 1, "failed": 1, "skipped": 1, "gpu": 2}
    assert res["failures"] == {"tests.test_a::test_wrong": "AssertionError: 1 != 2"}
    assert "Torch not compiled with CUDA enabled" in res["gpu_reasons"][0]


def test_only_a_failure_the_diff_causes_counts_as_new(tmp_path, monkeypatch):
    src, base = tmp_path / "src", tmp_path / "base"
    old = {"tests.test_a::test_old": "AssertionError: old"}  # upstream fails it too
    new = {"tests.test_a::test_new": "AssertionError: new"}
    errors = {  # the test files whose run errors, on each tree
        "tests/test_b.py": {src: "timed out after 600 s"},
        "tests/test_c.py": {src: "ImportError: x", base: "ImportError: x"},
    }

    def run_tests(tree, spec, python, tests, out):
        failures = {**old, **new} if tree == src else old
        counts = {"passed": 1, "failed": len(failures), "skipped": 0, "gpu": 0}
        runs = {t["file"]: errors.get(t["file"], {}).get(tree) for t in tests}
        return {f: {"error": e} if e else {**counts, "failures": failures} for f, e in runs.items()}

    found = [
        {"file": f"tests/test_{x}.py", "modules": ["vllm.a"], "uses": ["route"], "skip": None}
        for x in "abc"
    ]
    monkeypatch.setattr(prcheck, "changed_names", lambda tree, diff: {"vllm/a.py": {"route"}})
    monkeypatch.setattr(prcheck, "find_tests", lambda tree, spec, names: found)
    monkeypatch.setattr(prcheck, "run_tests", run_tests)
    a = SimpleNamespace(python="python3")
    report = prcheck.tests(a, prcheck.ENGINES["vllm"], src, base, tmp_path, "")
    assert report["new_failures"] == new and report["failed"] == 2
    assert report["errors"] == {"tests/test_b.py": "timed out after 600 s"}


BASE_RUN = """\
[INFO] Installing environment for https://github.com/astral-sh/ruff-pre-commit.
ruff check...............................................................Failed
- hook id: ruff-check
- exit code: 1

::error title=Ruff (F841),file={root}/vllm/a.py,line=3,col=5::vllm/a.py:3:5: F841 unused x
typos....................................................................Passed
clang-format.....................................................(no files to check)Skipped
"""
AFTER_RUN = """\
ruff check...............................................................Failed
- hook id: ruff-check
- exit code: 1
- files were modified by this hook

::error title=Ruff (F841),file={root}/vllm/a.py,line=9,col=5::vllm/a.py:9:5: F841 unused x
::error title=Ruff (E501),file={root}/vllm/b.py,line=1,col=89::vllm/b.py:1:89: E501 too long
Found 3 errors (1 fixed, 2 remaining).
typos....................................................................Failed
- hook id: typos
- exit code: 2

error: `teh` should be `the`
  --> vllm/b.py:4:3
mypy.....................................................................Failed
- hook id: mypy
- exit code: 1

Found 1 error in 1 file (checked 2 source files)
"""
FIXES = """\
diff --git a/vllm/b.py b/vllm/b.py
index 1..2 100644
--- a/vllm/b.py
+++ b/vllm/b.py
@@ -2 +2 @@ import os
-import  sys
+import sys
"""


FLAGGED = """\
--- a/vllm/platforms/rocm.py
+++ b/vllm/platforms/rocm.py
@@ -1 +1,2 @@
-    use_aiter = False
+    use_aiter = True
+    if on_gfx950 and "MI355X": pass  # tuned by skyopt
--- /dev/null
+++ b/vllm/configs/E=128,N=768,device_name=AMD_Instinct_MI355X.json
@@ -0,0 +1 @@
+{}
"""
RESULT = {
    "summary": {"verdict": "FLOOR", "score": 1.0211, "seed": 0.9963, "control": 1.0211},
    "reported": {"samples": [1.02, 1.0211, 1.03], "ci95": 0.012},
}
TRAFFIC = {
    "prefill": [{"tokens": 2048, "requests": 8}],
    "decode": [{"concurrency": 1, "prompt_tokens": 512, "max_tokens": 128}],
}


def test_the_report_flags_new_lint_findings_and_what_maintainers_ask_about(tmp_path):
    files = ["vllm/a.py", "vllm/b.py"]
    base_hooks = prcheck.parse_hooks(BASE_RUN.format(root=tmp_path))
    assert [(h["id"], h["status"]) for h in base_hooks] == [
        ("ruff-check", "Failed"),
        ("typos", "Passed"),
        ("clang-format", "Skipped"),
    ]
    after_hooks = prcheck.parse_hooks(AFTER_RUN.format(root=tmp_path))
    base = prcheck.findings(base_hooks, "", files, tmp_path)
    new, old = prcheck.new_findings(base, prcheck.findings(after_hooks, FIXES, files, tmp_path))
    assert len(old) == 1 and "F841" in old[0]  # moved from line 3 to 9: the same finding
    assert any("E501" in f for f in new) and not any(str(tmp_path) in f for f in new)
    assert any(f.startswith("typos: error: `teh`") and "vllm/b.py" in f for f in new)
    assert "mypy: Found 1 error in 1 file (checked 2 source files)" in new  # it names no file
    assert "ruff-check: vllm/b.py: would change -import sys +import sys" in new  # a fixer's edit

    text = "\n".join(prcheck.review_flags(FLAGGED, prcheck.map_paths(FLAGGED, "")[1]))
    assert "changes 1 values, e.g. `use_aiter = False` to `use_aiter = True`" in text
    assert "names SkyOpt machinery" in text and "specific to a GPU model" in text
    assert "a new tuned table" in text and "platform or configuration code" in text
    assert "no test changed or added" in text


def test_the_report_drafts_the_pr_with_its_measured_gains_tests_and_merge_onto_main():
    _, files = prcheck.map_paths(FLAGGED, "")
    flags = prcheck.review_flags(FLAGGED, files)
    deployed = {"seed": "/state/deployments/3fd1fb7689/tree", "traffic": TRAFFIC}
    report = {"diff": "pr.diff", "engine": "vllm", "ref": "v0.33.0", "commit": "4ba787ec9959e566"}
    report.update(files=files, flags=flags, gains=prcheck.gains(RESULT, deployed, "vllm"))
    report.update(
        applies=True, lint={"new": ["ruff-check: vllm/a.py: E501"], "old": [], "after_hooks": []}
    )
    outcome = {"passed": 4, "failed": 0, "skipped": 1, "gpu": 7}
    report["tests"] = {
        **outcome,
        "files_run": 1,
        "new_failures": {},
        "results": {
            "tests/test_a.py": {**outcome, "failures": {}, "gpu_reasons": ["Only on ROCm"]}
        },
        "not_run": {"tests/test_b.py": "may start an engine"},
        "gpu_files": [],
        "uses": {"tests/test_a.py": ["route"]},
        "errors": {},
    }
    report["main"] = {
        "commit": "abcdef123456",
        "files": {"vllm/a.py": {"result": "conflicts", "hunks": 2}},
    }
    report["pr"] = prcheck.pr_draft(report)
    text = prcheck.render(report)
    assert "**Applies:** yes" in text and "New findings: 1" in text
    assert "| `tests/test_a.py` | route | 4 | 0 | 1 | 7 | Only on ROCm |" in text
    assert "- Not run, may start an engine: 1 files: `tests/test_b.py`" in text
    assert "- `vllm/a.py`: conflicts (2 hunks)" in text
    assert "- `vllm/platforms/rocm.py` (modified, +2 −1)" in report["pr"]
    assert "×1.021 over deployment 3fd1fb7689's code: the geomean" in report["pr"]
    assert "Traffic: prefill 8 prompts of 2048 tokens; decode 1 user at 512-token" in report["pr"]
    assert "- [ ] pre-commit: 1 new findings" in report["pr"]
    assert "- [x] 4 tests pass on CPU, 0 new failures;" in report["pr"]
    errored = {**report["tests"], "errors": {"tests/test_a.py": "timed out after 600 s"}}
    draft = prcheck.pr_draft({**report, "tests": errored}).splitlines()
    line = next(line for line in draft if "tests pass on CPU" in line)
    assert line.startswith("- [ ]") and "1 files errored" in line
    assert "over the unmodified vllm" in prcheck.gains(RESULT, {"seed": "/pristine"}, "vllm")[0]
    assert prcheck.gains({}, {}, "vllm") == [
        "No measured score (no result.json, or a run that verified nothing)."
    ]
