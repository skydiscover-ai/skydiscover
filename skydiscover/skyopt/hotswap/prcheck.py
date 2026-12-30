"""Check a deployment's PR diff on a clean checkout of upstream, with no SkyOpt machinery."""

from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENGINES = {
    "vllm": {
        "url": "https://github.com/vllm-project/vllm",
        "prefix": "",  # where the package sits in upstream's repository
        "tests": "tests",
        "test_cwd": "",
        # .github/workflows/pre-commit.yml: pre-commit run --all-files --hook-stage manual
        "precommit": ["--hook-stage", "manual"],
        "skip": "",
        "env": {"VLLM_TARGET_DEVICE": "cpu"},
        # the CPU test environment upstream pins (uv pip compile ... --torch-backend cpu)
        "venv": ["-r", "requirements/test/cpu.txt", "--torch-backend", "cpu"],
    },
    "sglang": {
        "url": "https://github.com/sgl-project/sglang",
        "prefix": "python/",
        "tests": "test",
        "test_cwd": "test",  # run_suite.py runs from test/
        # .github/workflows/lint.yml: SKIP=no-commit-to-branch pre-commit run --all-files
        "precommit": [],
        "skip": "no-commit-to-branch",
        "env": {"SGLANG_IS_IN_CI": "true"},  # as _pr-test-stage-cpu.yml sets it
        # _pr-test-stage-cpu.yml installs python[dev] with PyPI's torch on a runner with no GPU:
        # its dependencies, without building the package. CPU-only torch fails flashinfer's import.
        "venv": ["-r", "python/pyproject.toml", "--extra", "dev", "--prerelease", "allow"],
    },
}
MAX_TESTS = 12  # test files run per check, those using the most changed names first
TEST_TIMEOUT_S = 600  # one test file; a case times out at 120 s, a file stops at 20 failures
GENERIC = {"forward", "forward_cuda", "forward_hip", "forward_native", "apply", "logger", "main"}
# No device has this index, so none is visible; an empty value breaks SGLang's test_utils, which
# reads the variable's first character.
NO_GPU = {
    k: "9999" for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
}
GPU = re.compile(  # a skip or error for want of a GPU, or of the ops a GPU build compiles
    r"\b(cuda|hip|rocm|gpus?|nvml|amdsmi|aiter|nvidia|flashinfer)\b|0 active drivers|_OpNamespace",
    re.I,
)
STARTS_ENGINE = re.compile(r"popen_launch_server|RemoteOpenAIServer|vllm_runner|\bLLM\(|Engine\(")
CI_SUITE = re.compile(r"\bregister_(\w+?)_ci\(")
HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
HOOK = re.compile(r"^(.+?)\.{2,}(?:\(no files to check\))?(Passed|Failed|Skipped)$")


def git(cwd: Path, *args: str, check: bool = True, input: str | None = None):
    return subprocess.run(
        ["git", *args], cwd=cwd, input=input, text=True, capture_output=True, check=check
    )


# --- the diff ---------------------------------------------------------------------------------
def diff_lines(diff: str):
    """Each line of a unified diff as (kind, line, path), counting hunks."""
    # kind: old/new (file headers), @ (hunk header), -, + or space in a hunk, empty otherwise
    old = path = None
    left = right = 0  # lines of the current hunk still to come, on each side
    for line in diff.splitlines(keepends=True):
        if left > 0 or right > 0:
            kind = line[0] if line[:1] in ("-", "+", "\\") else " "
            left -= kind in ("-", " ")
            right -= kind in ("+", " ")
            yield ("" if kind == "\\" else kind), line, path  # "\ No newline at end of file"
        elif hunk := HUNK.match(line):
            left, right = (1 if n is None else int(n) for n in (hunk[1], hunk[3]))
            yield "@", line, path
        elif line.startswith("--- "):
            old = header_path(line[4:])
            yield "old", line, path
        elif line.startswith("+++ "):
            path = header_path(line[4:]) or old
            yield "new", line, path
        else:
            yield "", line, path


def map_paths(diff: str, prefix: str) -> tuple[str, dict[str, dict]]:
    """The diff with `prefix` before each path, and each touched file's status and counts."""
    out: list[str] = []
    files: dict[str, dict] = {}
    old = header = None
    for kind, line, path in diff_lines(diff):
        if line.startswith("diff --git "):  # a git header: an empty or binary file has no other
            header = prefix + line.rstrip("\n").rsplit(" b/", 1)[1]
            files[header] = {"status": "modified", "added": 0, "removed": 0}
            line = "diff --git " + " ".join(with_prefix(p, prefix) for p in line[11:].split(" "))
        elif header and line.startswith(("new file mode ", "deleted file mode ")):
            files[header]["status"] = "added" if line.startswith("new") else "deleted"
        elif kind == "old":
            old = header_path(line[4:])
            line = "--- " + with_prefix(line[4:], prefix)
        elif kind == "new":
            new = header_path(line[4:])
            status = "added" if old is None else "deleted" if new is None else "modified"
            files[prefix + path] = {"status": status, "added": 0, "removed": 0}
            line = "+++ " + with_prefix(line[4:], prefix)
        elif kind in ("-", "+"):
            files[prefix + path]["removed" if kind == "-" else "added"] += 1
        out.append(line)
    return "".join(out), files


def header_path(text: str) -> str | None:
    name = text.rstrip("\n").split("\t")[0]
    return None if name == "/dev/null" else name[2:]  # a/ or b/


def with_prefix(text: str, prefix: str) -> str:
    return text if text.startswith("/dev/null") else text[:2] + prefix + text[2:]


def changed_names(tree: Path, diff: str) -> dict[str, set[str]]:
    """Per touched Python file, the definitions and attributes a changed line falls in."""
    lines: dict[str, set[int]] = collections.defaultdict(set)
    at = 0  # the line of the new file the hunk has reached
    for kind, line, path in diff_lines(diff):
        if kind == "@":
            hunk = HUNK.match(line)
            at = int(hunk[2]) if hunk else at
        elif kind in ("+", " "):
            if kind == "+":
                lines[path].add(at)
            at += 1
        elif kind == "-":
            lines[path].add(at)  # where the removed line was
    names = {}
    for path, changed in lines.items():
        try:
            module = ast.parse((tree / path).read_text())
        except (OSError, SyntaxError, ValueError):
            continue
        found = set()
        scopes = [module.body] + [n.body for n in ast.walk(module) if isinstance(n, ast.ClassDef)]
        for node in ast.walk(module):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                ids = [node.name]
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and any(node in s for s in scopes):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                ids = [t.id for t in targets if isinstance(t, ast.Name)]
            else:
                continue
            end = node.end_lineno or node.lineno
            if any(node.lineno <= n <= end for n in changed):
                found |= {
                    i for i in ids if len(i) > 3 and not i.startswith("__") and i not in GENERIC
                }
        names[path] = found
    return names


def module_of(path: str, prefix: str) -> str | None:
    if not path.endswith(".py") or not path.startswith(prefix):
        return None
    return path[len(prefix) : -3].replace("/", ".").removesuffix(".__init__")


# --- upstream ---------------------------------------------------------------------------------
def checkout(url: str, ref: str, dest: Path) -> str:
    """`ref` of `url`, one commit deep, in `dest`, reset to it; its commit."""
    if not (dest / ".git").exists():
        dest.mkdir(parents=True, exist_ok=True)
        git(dest, "init", "-q")
        git(dest, "remote", "add", "origin", url)
    git(dest, "fetch", "-q", "--depth", "1", "origin", ref)
    git(dest, "checkout", "-q", "-f", "--detach", "FETCH_HEAD")
    git(dest, "clean", "-q", "-fdx")
    return git(dest, "rev-parse", "HEAD").stdout.strip()


def worktree(src: Path, dest: Path, commit: str) -> None:
    git(src, "worktree", "remove", "--force", str(dest), check=False)
    shutil.rmtree(dest, ignore_errors=True)
    git(src, "worktree", "prune")
    git(src, "worktree", "add", "-q", "--detach", str(dest), commit)


def try_main(src: Path, dest: Path, files: dict) -> dict:
    """The applied diff on upstream main, file by file: as is, by a 3-way merge, or how it fails."""
    git(src, "fetch", "-q", "--depth", "1", "origin", "main")
    worktree(src, dest, "FETCH_HEAD")
    out = {"commit": git(dest, "rev-parse", "HEAD").stdout.strip(), "files": {}}
    for path in files:
        patch = git(src, "diff", "--cached", "--full-index", "--binary", "HEAD", "--", path).stdout
        if git(dest, "apply", "--check", "-", input=patch, check=False).returncode == 0:
            git(dest, "apply", "-", input=patch)
            out["files"][path] = {"result": "applies"}
            continue
        run = git(dest, "apply", "--3way", "-", input=patch, check=False)
        if run.returncode == 0:
            out["files"][path] = {"result": "merges"}
        elif "with conflicts" in run.stderr:
            text = (dest / path).read_text(errors="replace")
            hunks = len(re.findall(r"^<<<<<<< ", text, re.M))
            out["files"][path] = {"result": "conflicts", "hunks": hunks}
        else:
            out["files"][path] = {"result": "fails", "error": first_error(run.stderr)}
    return out


def first_error(text: str) -> str:
    lines = [line for line in text.splitlines() if line.startswith("error:")]
    return (lines or text.splitlines() or [""])[0].removeprefix("error: ")


# --- lint -------------------------------------------------------------------------------------
def lint(tree: Path, spec: dict, files: list[str], log: Path) -> dict:
    """Upstream's pre-commit hooks on `files`; a fixer's edits are findings too, then undone."""
    # the index holds the tree under check
    files = [f for f in files if (tree / f).exists()]
    if not files:
        return {"hooks": [], "findings": []}
    cmd = ["pre-commit"] if shutil.which("pre-commit") else ["uvx", "pre-commit"]
    env = os.environ | ({"SKIP": spec["skip"]} if spec["skip"] else {})
    argv = [*cmd, "run", *spec["precommit"], "--files", *files]
    run = subprocess.run(argv, cwd=tree, env=env, capture_output=True, text=True)
    log.write_text(run.stdout + run.stderr)
    hooks = parse_hooks(run.stdout + run.stderr)
    fixes = git(tree, "diff", "-U0", "--", *files).stdout
    git(tree, "checkout", "--", *files)
    ran = [
        {k: h[k] for k in ("id", "status", "modified")} for h in hooks if h["status"] != "Skipped"
    ]
    return {"hooks": ran, "findings": findings(hooks, fixes, files, tree)}


def parse_hooks(output: str) -> list[dict]:
    """pre-commit run's report: each hook's id, status, whether it modified files, and output."""
    hooks: list[dict] = []
    for line in output.splitlines():
        if m := HOOK.match(line):
            hooks.append({"id": m[1], "status": m[2], "modified": False, "output": []})
        elif not hooks:
            continue  # [INFO] lines while hook environments install
        elif line.startswith("- hook id: "):
            hooks[-1]["id"] = line.removeprefix("- hook id: ")
        elif line == "- files were modified by this hook":
            hooks[-1]["modified"] = True
        elif not line.startswith(("- exit code: ", "- duration: ")):
            hooks[-1]["output"].append(line)
    return hooks


def findings(hooks: list[dict], fixes: str, files: list[str], root: Path) -> list[str]:
    """What failed hooks say about `files`, and each fixer hunk, without line numbers."""
    # so a finding the base has matches the same finding after the diff moved it
    found = []
    for hook in (h for h in hooks if h["status"] == "Failed"):
        lines = [line for line in hook["output"] if line.strip() and not line.startswith("Fixing ")]
        named = False
        for i, line in enumerate(lines):
            if any(f in line for f in files):
                named = True
                if re.match(r"^\s*(-->|at)?\s*\S+:\d+(:\d+)?:?\s*$", line) and i:
                    line = lines[i - 1] + " " + line  # a location alone, as typos prints it
                found.append(f"{hook['id']}: {normalize(line, root)}")
        if not named and not hook["modified"]:
            found.append(f"{hook['id']}: {normalize(lines[0], root) if lines else 'failed'}")
    fixers = ", ".join(h["id"] for h in hooks if h["modified"]) or "a fixer"
    for path, change in fix_hunks(fixes):
        found.append(f"{fixers}: {path}: would change {change}")
    return found


def normalize(text: str, root: Path) -> str:
    text = text.replace(f"{root}/", "")
    text = re.sub(r"\b(line|col|endLine|endColumn)=\d+", r"\1=", text)
    text = re.sub(r":\d+(?::\d+)?", ":", text)
    return " ".join(text.split())


def fix_hunks(diff: str) -> list[tuple[str, str]]:
    """Each hunk of a `git diff -U0` as (path, its removed and added lines)."""
    hunks: list[tuple[str, list[str]]] = []
    path, header = "", False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            header = True
        elif header and line.startswith("+++ "):
            path = line[6:]
        elif line.startswith("@@"):
            header = False
            hunks.append((path, []))
        elif hunks and not header and line[:1] in ("-", "+"):
            hunks[-1][1].append(line[0] + " ".join(line[1:].split()))
    return [(p, " ".join(lines)) for p, lines in hunks]


def new_findings(base: list[str], after: list[str]) -> tuple[list[str], list[str]]:
    """`after`'s findings split into new ones and ones the base has as well (as multisets)."""
    left = collections.Counter(base)
    new, old = [], []
    for f in after:
        if left[f]:
            left[f] -= 1
            old.append(f)
        else:
            new.append(f)
    return new, old


# --- tests ------------------------------------------------------------------------------------
def find_tests(tree: Path, spec: dict, names: dict[str, set[str]]) -> list[dict]:
    """Upstream's test files for the touched modules, those using most changed names first."""
    modules = {m: f for f in names if (m := module_of(f, spec["prefix"]))}
    found = []
    for path in sorted((tree / spec["tests"]).rglob("test_*.py")):
        text = path.read_text(errors="replace")
        hits = [m for m in modules if covers(text, path, m)]
        if hits:
            used = {n for m in hits for n in names[modules[m]] if re.search(rf"\b{n}\b", text)}
            rel = str(path.relative_to(tree))
            found.append(
                {"file": rel, "modules": hits, "uses": sorted(used), "skip": static_skip(text)}
            )
    return sorted(found, key=lambda t: (-len(t["uses"]), -len(t["modules"])))


def covers(text: str, test: Path, module: str) -> bool:
    """Whether `test` imports `module`, patches a name in it, or is named after it."""
    parent, _, stem = module.rpartition(".")
    if re.search(rf"(?<![\w.]){re.escape(module)}\b", text):
        return True
    for names in re.findall(rf"^\s*from {re.escape(parent)} import (\([^)]*\)|.*)$", text, re.M):
        if re.search(rf"\b{re.escape(stem)}\b", names):
            return True
    return test.name == f"test_{stem}.py" and test.parent.name == parent.rpartition(".")[2]


def static_skip(text: str) -> str | None:
    """Why a test file is not run: it is registered only for GPU CI, or may start an engine."""
    suites = set(CI_SUITE.findall(text))
    if suites and "cpu" not in suites:
        return "needs a GPU: registered for " + ", ".join(sorted(suites)) + " CI only"
    if STARTS_ENGINE.search(text):
        return "may start an engine"
    return None


def run_tests(tree: Path, spec: dict, python: str, tests: list[dict], out: Path) -> dict:
    """Each test file under pytest on CPU: test file -> outcome counts and failing cases."""
    cwd = tree / spec["test_cwd"]
    env = os.environ | spec["env"] | NO_GPU | {"PYTHONPATH": str(tree / spec["prefix"])}
    probe = subprocess.run([python, "-c", "import pytest_timeout"], capture_output=True)
    limits = ["--maxfail=20"] + (["--timeout=120"] if probe.returncode == 0 else [])
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    def one(test: dict) -> dict:
        xml = out / (test["file"].replace("/", "__") + ".xml")
        rel = os.path.relpath(tree / test["file"], cwd)
        argv = [python, "-m", "pytest", rel, "-q", "-p", "no:cacheprovider", f"--junitxml={xml}"]
        try:
            run = subprocess.run(
                argv + limits,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=TEST_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return {"error": f"timed out after {TEST_TIMEOUT_S} s"}
        if not xml.exists():
            return {"error": ((run.stdout + run.stderr).strip().splitlines() or ["no output"])[-1]}
        return outcomes(xml)

    with ThreadPoolExecutor(3) as pool:
        return dict(zip((t["file"] for t in tests), pool.map(one, tests)))


def outcomes(xml: Path) -> dict:
    """A JUnit file's cases: passed, failed, skipped, or needing a GPU, with the failures."""
    res: dict = {
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "gpu": 0,
        "failures": {},
        "gpu_reasons": [],
    }
    for case in ET.parse(xml).getroot().iter("testcase"):
        case_id = f"{case.get('classname', '')}::{case.get('name', '')}"
        bad = case.find("failure")
        bad = case.find("error") if bad is None else bad
        skip = case.find("skipped")
        if bad is not None:
            errors = [line[1:].strip() for line in (bad.text or "").splitlines() if line[:1] == "E"]
            text = " ".join([bad.get("message", ""), *errors])
            kind = "gpu" if GPU.search(text) else "failed"
            message = (errors or [bad.get("message", "")])[-1][:200]
        elif skip is not None:
            message = skip.get("message", "")[:200]
            kind = "gpu" if GPU.search(message) else "skipped"
        else:
            kind, message = "passed", ""
        res[kind] += 1
        if kind == "failed":
            res["failures"][case_id] = message
        elif kind == "gpu" and message not in res["gpu_reasons"] and len(res["gpu_reasons"]) < 3:
            res["gpu_reasons"].append(message)
    return res


def make_venv(spec: dict, src: Path, venv: Path) -> str:
    python = venv / "bin" / "python"
    if not python.exists():
        subprocess.run(["uv", "venv", "-q", "--python", "3.12", str(venv)], check=True)
        cmd = ["uv", "pip", "install", "-q", "--index-strategy", "unsafe-best-match", *spec["venv"]]
        subprocess.run(cmd, cwd=src, env=os.environ | {"VIRTUAL_ENV": str(venv)}, check=True)
    return str(python)


# --- review -----------------------------------------------------------------------------------
REVIEW = [
    (r"skyopt|skydiscover|hotswap|yardstick", "names SkyOpt machinery"),
    (r"gfx9\d\d|MI3\d\d|AMD_Instinct|H100|H200|B200", "specific to a GPU model"),
    (
        r"(?i:\b(qwen|llama|deepseek|mistral|mixtral|gemma|gpt-oss))"
        r"|\b(num_experts|hidden_size|intermediate_size|top_?k|E|N|K)\s*==\s*\d{2,}",
        "specific to a model or shape",
    ),
    (r"\bprint\(|breakpoint\(|\bTODO\b|\bHACK\b|\bXXX\b", "debugging leftover or TODO"),
]
LITERAL = re.compile(r"\b(True|False|None)\b|-?\d+(\.\d+)?|\"[^\"]*\"|'[^']*'")


def review_flags(diff: str, files: dict) -> list[str]:
    """What a maintainer would ask about: SkyOpt names, specific code, values, tables, tests."""
    flags, added, values = [], collections.defaultdict(list), collections.defaultdict(list)
    removed: list[str] = []
    for kind, line, path in diff_lines(diff):
        text = line[1:].strip()
        if kind == "@":
            removed = []
        elif kind == "-":
            removed.append(text)
        elif kind == "+":
            added[path].append(text)
            twin = [r for r in removed if LITERAL.sub("L", r) == LITERAL.sub("L", text) != text]
            if twin and twin[0] != text:
                values[path].append(f"`{twin[0][:80]}` to `{text[:80]}`")
    for p, changes in values.items():
        flags.append(f"{p}: changes {len(changes)} values, e.g. {'; '.join(changes[:3])}")
    for pattern, why in REVIEW:
        for p, lines in added.items():
            hits = [line for line in lines if re.search(pattern, line)]
            if hits and not p.endswith(".json"):
                flags.append(f"{p}: {why} ({len(hits)} lines, e.g. `{hits[0][:100]}`)")
    for p, f in files.items():
        if p.endswith(".json") and f["status"] == "added":
            flags.append(f"{p}: a new tuned table; maintainers ask how it was tuned")
        if "/platforms/" in p or re.search(r"envs?\.py$|environ\.py$|config\.py$", p):
            flags.append(f"{p}: platform or configuration code; a changed default needs agreement")
    new_code = [p for p, f in files.items() if p.endswith(".py") and f["status"] == "added"]
    if not any("test" in p.split("/")[0] or "/tests/" in p for p in files):
        flags.append(
            "no test changed or added" + (f" for new modules {new_code}" if new_code else "")
        )
    return flags


# --- the report -------------------------------------------------------------------------------
def describe_traffic(traffic: dict) -> str:
    pre = [f"{c['requests']} prompts of {c['tokens']} tokens" for c in traffic.get("prefill", [])]
    dec = [
        f"{c['concurrency']} user{'s' * (c['concurrency'] != 1)} at {c['prompt_tokens']}-token"
        f" prompts, {c['max_tokens']} out"
        for c in traffic.get("decode", [])
    ]
    return f"prefill {', '.join(pre) or 'none'}; decode {'; '.join(dec) or 'none'}"


def gains(result: dict, deployment: dict, engine: str) -> list[str]:
    """The measured gains, as result.json and deployment.json record them."""
    summary, reported = result.get("summary") or result, result.get("reported") or {}
    if summary.get("score") is None:
        return ["No measured score (no result.json, or a run that verified nothing)."]
    seed = deployment.get("seed", "")
    seeded = "/deployments/" in seed
    over = f"deployment {Path(seed).parent.name}'s code" if seeded else f"the unmodified {engine}"
    lines = [
        f"Score ×{summary['score']:.3f} over {over}: the geomean over the traffic's cases of"
        " throughput relative to the seed, on fresh production engines (SkyOpt finalize, verdict"
        f" {summary.get('verdict')}).",
    ]
    if seeded:
        lines.append("This diff includes that code; its gain over upstream was not measured here.")
    if reported.get("samples"):
        samples = ", ".join(f"{s:.3f}" for s in reported["samples"])
        lines.append(f"Reads: {samples} (95% CI ±{reported.get('ci95', 0):.3f}).")
    if summary.get("control") is not None:
        lines.append(
            f"The seed read ×{summary.get('seed', 1):.3f}; the run's control agent reached"
            f" ×{summary['control']:.3f} ({summary.get('vs_control', '')} against it)."
        )
    if deployment.get("traffic"):
        lines.append(f"Traffic: {describe_traffic(deployment['traffic'])}.")
    return lines


def pr_draft(report: dict) -> str:
    files = report["files"]
    plus = sum(f["added"] for f in files.values())
    minus = sum(f["removed"] for f in files.values())
    out = [f"## [Perf] {report['engine']}: faster serving on a measured traffic shape", ""]
    out += [f"This changes {len(files)} files (+{plus} −{minus}) on {report['ref']}:", ""]
    out += [f"- `{p}` ({f['status']}, +{f['added']} −{f['removed']})" for p, f in files.items()]
    out += ["", "### Performance", ""] + [f"- {line}" for line in report["gains"]]
    out += ["", "### Checks", ""]
    lint_new = report.get("lint", {}).get("new")
    tests = report.get("tests", {})
    out.append(f"- [{'x' if report['applies'] else ' '}] applies to {report['ref']}")
    if lint_new is not None:
        out.append(f"- [{' ' if lint_new else 'x'}] pre-commit: {len(lint_new)} new findings")
    if tests:
        errors = tests["errors"]
        x = f", {len(errors)} files errored" if errors else ""
        out.append(
            f"- [{' ' if tests['new_failures'] or errors else 'x'}] {tests['passed']} tests pass"
            f" on CPU, {len(tests['new_failures'])} new failures{x}; {tests['gpu']} cases and"
            f" {len(tests['gpu_files'])} files need a GPU (not run)"
        )
    return "\n".join(out) + "\n"


def render(report: dict) -> str:
    r, out = report, []
    out += [f"# PR check: {r['diff']}", ""]
    out += [f"{r['engine']} at {r['ref']} ({r['commit'][:12]}), mapped diff `upstream.diff`.", ""]
    out += [f"**Applies:** {'yes' if r['applies'] else 'no'}"]
    if not r["applies"]:
        out += ["", "```", r["apply_error"].strip(), "```"]
    if "lint" in r:
        lint_ = r["lint"]
        out += ["", "## Lint (upstream pre-commit)", ""]
        failed = [h["id"] for h in lint_["after_hooks"] if h["status"] == "Failed"]
        out += [f"Hooks run: {len(lint_['after_hooks'])}; failed: {', '.join(failed) or 'none'}."]
        out += [
            f"New findings: {len(lint_['new'])}; pre-existing on the base: {len(lint_['old'])}."
        ]
        out += [f"- {f[:300]}" for f in lint_["new"][:40]]
        if len(lint_["new"]) > 40:
            out += [f"- ... and {len(lint_['new']) - 40} more (report.json)"]
    if "tests" in r:
        t = r["tests"]
        out += ["", "## Tests (upstream, on CPU)", ""]
        out += [
            f"{t['files_run']} files run: {t['passed']} cases pass, {t['failed']} fail"
            f" ({len(t['new_failures'])} new against the base), {t['skipped']} skipped,"
            f" {t['gpu']} need a GPU. New errors: {len(t['errors'])} files. Not run:"
            f" {len(t['not_run'])} files.",
            "",
            "| Test file | Uses | Passed | Failed | Skipped | Needs a GPU | Note |",
            "|---|---|---|---|---|---|---|",
        ]
        for f, o in t["results"].items():
            mods = ", ".join(t["uses"][f][:4]) + (", ..." if len(t["uses"][f]) > 4 else "")
            if "error" in o:
                out.append(f"| `{f}` | {mods} | | | | | {o['error']} |")
                continue
            note = (list(o["failures"].values()) + o["gpu_reasons"] + [""])[0][:120]
            row = [o["passed"], o["failed"], o["skipped"], o["gpu"]]
            out.append(f"| `{f}` | {mods} | " + " | ".join(map(str, row)) + f" | {note} |")
        if t["new_failures"]:
            out += ["", "New failures:"] + [f"- `{c}`: {m}" for c, m in t["new_failures"].items()]
        reasons = collections.defaultdict(list)
        for f, why in t["not_run"].items():
            reasons[why].append(f)
        out += [""] if reasons else []
        for why, fs in reasons.items():
            shown = ", ".join(f"`{f}`" for f in fs[:8]) + (", ..." if len(fs) > 8 else "")
            out.append(f"- Not run, {why}: {len(fs)} files: {shown}")
    if "main" in r:
        m = r["main"]
        out += ["", f"## Upstream main ({m['commit'][:12]})", ""]
        for p, res in m["files"].items():
            detail = res.get("error") or (f"{res['hunks']} hunks" if "hunks" in res else "")
            out.append(f"- `{p}`: {res['result']}" + (f" ({detail})" if detail else ""))
    out += ["", "## Review flags", ""] + [f"- {f}" for f in r["flags"]]
    out += ["", "## PR description draft", "", r["pr"]]
    return "\n".join(out) + "\n"


# --- the check --------------------------------------------------------------------------------
def check(a: argparse.Namespace) -> dict:
    spec: dict = ENGINES[a.engine]
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    src, base = work / "src", work / "base"
    diff, files = map_paths(a.diff.read_text(), spec["prefix"])
    (work / "upstream.diff").write_text(diff)
    commit = checkout(spec["url"], a.ref, src)
    worktree(src, base, commit)
    result = json.loads(a.result.read_text()) if a.result and a.result.exists() else {}
    deployment = json.loads(a.deployment.read_text()) if a.deployment.exists() else {}
    report: dict = {"diff": str(a.diff), "engine": a.engine, "ref": a.ref, "commit": commit}
    report |= {"files": files, "flags": review_flags(diff, files)}
    report["gains"] = gains(result, deployment, a.engine)
    applied = git(src, "apply", "--check", "-v", str(work / "upstream.diff"), check=False)
    report |= {"applies": applied.returncode == 0, "apply_error": applied.stderr}
    if report["applies"]:
        git(src, "apply", "--index", str(work / "upstream.diff"))
        before = lint(base, spec, list(files), work / "lint-base.log")
        after = lint(src, spec, list(files), work / "lint-after.log")
        new, old = new_findings(before["findings"], after["findings"])
        report["lint"] = {"new": new, "old": old, "after_hooks": after["hooks"]}
        report["tests"] = tests(a, spec, src, base, work, diff)
        if a.main:
            report["main"] = try_main(src, work / "main", files)
    report["pr"] = pr_draft(report)
    (work / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (work / "report.md").write_text(render(report))
    return report


def tests(a, spec: dict, src: Path, base: Path, work: Path, diff: str) -> dict:
    """Run the tests that use a changed name; rerun on the base the files that fail or error."""
    names = changed_names(src, diff)
    found = find_tests(src, spec, names)
    not_run = {t["file"]: t["skip"] for t in found if t["skip"]}
    unused = [t for t in found if not t["skip"] and not t["uses"]]
    not_run |= {t["file"]: "imports a touched module, uses no changed name" for t in unused}
    runnable = [t for t in found if not t["skip"] and t["uses"]]
    not_run |= {t["file"]: f"beyond the first {MAX_TESTS}" for t in runnable[MAX_TESTS:]}
    runnable = runnable[:MAX_TESTS]
    python = a.python or make_venv(spec, src, work / "venv")
    results = run_tests(src, spec, python, runnable, work / "junit-after")
    failing = [t for t in runnable if results[t["file"]].get("failures")]
    errored = [t for t in runnable if "error" in results[t["file"]]]
    rerun = failing + errored
    on_base = run_tests(base, spec, python, rerun, work / "junit-base") if rerun else {}
    new_failures: dict[str, list] = {}
    for f, res in results.items():
        before = on_base.get(f, {}).get("failures", {})
        new_failures |= {c: m for c, m in res.get("failures", {}).items() if c not in before}
    base_errors = {f for f, r in on_base.items() if "error" in r}
    errors = {f: r["error"] for f, r in results.items() if "error" in r and f not in base_errors}
    counted = [r for r in results.values() if "error" not in r]
    total = {k: sum(r[k] for r in counted) for k in ("passed", "failed", "skipped", "gpu")}
    only_gpu = [f for f, r in results.items() if r.get("gpu") and not r.get("passed")]
    gpu_files = [f for f, why in not_run.items() if why.startswith("needs a GPU")] + only_gpu
    return total | {
        "changed_names": {f: sorted(n) for f, n in names.items()},
        "files_run": len(runnable),
        "results": results,
        "base_results": on_base,
        "new_failures": new_failures,
        "errors": errors,
        "not_run": not_run,
        "gpu_files": gpu_files,
        "uses": {t["file"]: t["uses"] for t in runnable},
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("diff", type=Path, help="a deployment's pr.diff")
    ap.add_argument("--engine", choices=sorted(ENGINES), required=True)
    ap.add_argument("--ref", required=True, help="upstream tag or commit the diff was made against")
    ap.add_argument("--work", type=Path, help="default: /tmp/prcheck/<engine>-<deployment>")
    ap.add_argument("--main", action="store_true", help="also try the diff on upstream main")
    ap.add_argument("--python", help="an interpreter with the engine's test dependencies")
    ap.add_argument("--result", type=Path, help="default: result.json beside DIFF")
    ap.add_argument("--deployment", type=Path, help="default: deployment.json beside DIFF")
    a = ap.parse_args(argv)
    if not a.diff.is_file():
        ap.error(f"no diff at {a.diff}")
    a.diff = a.diff.resolve()
    a.work = a.work or Path("/tmp/prcheck") / f"{a.engine}-{a.diff.parent.name}"
    a.result = a.result or a.diff.parent / "result.json"
    a.deployment = a.deployment or a.diff.parent / "deployment.json"
    report = check(a)
    print(f"{a.work / 'report.md'}: applies={report['applies']}", end="")
    if "lint" in report:
        print(f" lint_new={len(report['lint']['new'])}", end="")
        t = report["tests"]
        print(f" tests_passed={t['passed']} new_failures={len(t['new_failures'])}", end="")
        print(f" errors={len(t['errors'])}", end="")
    if "main" in report:
        bad = [
            p for p, r in report["main"]["files"].items() if r["result"] in ("conflicts", "fails")
        ]
        print(f" main_conflicts={len(bad)}", end="")
    print()


if __name__ == "__main__":
    main()
