"""Copy a hotswap SkyOpt task, vllm-pr or sglang-pr, for another model and its server args."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import shlex
import shutil
import sys
from pathlib import Path

from . import REPO
from .launch import NAMES, split_args

TASKS = REPO / "benchmarks" / "skyopt"
TEMPLATES = {"vllm": "vllm-pr", "sglang": "sglang-pr"}
SKIP = ("pristine", "golden.json", "corpus.txt", "__pycache__")  # setup makes them for the task
CASES = ("prefill", "decode", "gate", "nll")  # the workload sections --workload may replace
# each workload section whose max_change is a limit, and the selftest recommendation it takes
LIMITS = {
    "nll": "max_nll_change",
    "gate": "max_decode_change",
    "contamination": "max_contamination",
}
NO_YARDSTICK = "This task has no yardstick: every reading is a grade on a fresh production engine."
NO_ENGINES = " Skip the persistent engines and the `HOTSWAP_*` variables in the setup below."
UNTRUSTED = " selftest.py found that hot swaps on this engine cannot be trusted ({failed})."


def make(name, engine, model, server_args=(), report=None, workload=None, yardstick=True) -> Path:
    """The task directory, ready for `python3 adapter.py setup`."""
    template, task = TASKS / TEMPLATES[engine], TASKS / name
    if not template.is_dir():
        raise SystemExit(f"no {template}: newtask runs in a repository checkout")
    if task.exists():
        raise SystemExit(f"{task} exists")
    if report is not None and "verdict" not in report:
        raise SystemExit("the selftest report has no verdict: give selftest.py's report.json")
    serve = {"model": model, "server_args": list(server_args)}
    trusted = report is None or report["verdict"] == "trusted"
    grades_only = not trusted or not yardstick  # as original SkyOpt runs
    if report is not None:
        keys = ("verdict", "failed", "recommend", "cost")
        serve["selftest"] = {k: report[k] for k in keys if k in report}
    spec = _workload(template, workload, report)
    prompt = _prompt(template, engine, model, spec["nll"]["max_change"])
    if grades_only:
        note = NO_YARDSTICK
        if not trusted:
            note += UNTRUSTED.format(failed=", ".join((report or {}).get("failed", [])))
        paragraphs = [p for p in prompt.strip().split("\n\n") if "yardstick" not in p]
        prompt = "\n\n".join([*paragraphs, note]) + "\n"
    shutil.copytree(template, task, ignore=shutil.ignore_patterns(*SKIP))
    try:
        for doc in ("README.md", "adapter.py"):  # their paths and title name the template
            (task / doc).write_text((task / doc).read_text().replace(template.name, name))
        (task / "serve.json").write_text(json.dumps(serve, indent=1) + "\n")
        (task / "workload.json").write_text(json.dumps(spec, indent=2) + "\n")
        (task / "prompt.txt").write_text(prompt)
        if grades_only:  # the templates' seed holds only the yardstick
            shutil.rmtree(task / "seed")
            readme = task / "README.md"
            title, rest = readme.read_text().split("\n", 1)
            rest = "".join(r for r in rest.splitlines(True) if not r.startswith("| `seed/"))
            readme.write_text(f"{title}\n\n{NO_YARDSTICK}{NO_ENGINES}\n{rest}")
    except BaseException:
        shutil.rmtree(task, ignore_errors=True)
        raise
    return task


def _workload(template: Path, workload, report) -> dict:
    """The template's workload with --workload's cases and the report's limits."""
    spec = json.loads((template / "workload.json").read_text())
    limits = {section: spec[section]["max_change"] for section in LIMITS}
    if workload:
        cases = json.loads(Path(workload).read_text())
        spec.update({k: cases[k] for k in CASES if k in cases})
    recommend = (report or {}).get("recommend") or {}
    for section, key in LIMITS.items():
        value = recommend.get(key)
        spec[section]["max_change"] = limits[section] if value is None else value
    return spec


def _prompt(template: Path, engine: str, model: str, nll: float) -> str:
    """The template's prompt with `model`, the installed engine's version and the NLL limit."""
    old = json.loads((template / "serve.json").read_text())["model"]
    old_nll = json.loads((template / "workload.json").read_text())["nll"]["max_change"]
    prompt = (template / "prompt.txt").read_text().replace(old, model)
    prompt = prompt.replace(_limit(old_nll), _limit(nll))
    if version := _version(engine):
        name = NAMES[engine]
        prompt = re.sub(rf"{name} [0-9]+(?:\.[0-9]+)*", f"{name} {version}", prompt, count=1)
    return prompt


def _limit(change: float) -> str:
    """The NLL limit as the prompt says it: "more than 0.1% from the seed's"."""
    return f"more than {change * 100:.2g}% from the seed's"


def _version(engine: str) -> str | None:
    try:
        return importlib.metadata.version(engine).split("+")[0]
    except importlib.metadata.PackageNotFoundError:
        return None


def _steps(task: Path, a: argparse.Namespace, argv: list[str], server_args, report) -> list[str]:
    """The commands that set the task up and run it, from the repository root."""
    hs = "python3 -m skydiscover.skyopt.hotswap"
    hot = f"--engine {a.engine} --model {shlex.quote(a.model)}"
    args = " -- " + shlex.join(server_args) if server_args else ""
    w = task / "workload.json"
    out = [f"python3 {task}/adapter.py setup PRISTINE  # PRISTINE holds the {a.engine}/ to edit"]
    if not report:  # a new model: measure its limits first, then make the task again with them
        again = f"{hs}.newtask {shlex.join(argv)} --selftest CHECK/selftest/report.json{args}"
        out[:0] = [f"{hs}.selftest CHECK {hot}{args}", f"rm -r {task} && {again}"]
    if not a.no_yardstick and (not report or report["verdict"] == "trusted"):
        out += [  # the engine runs a copy of PRISTINE, since a swap writes into its tree
            "cp -a PRISTINE TREE",
            f"{hs}.engine start STATE --tree TREE {hot} --capture-for {w}{args}",
            "# a new model needs its own fast-engine depth: see the fast-engine step in "
            f"{task}/README.md",
            f"export HOTSWAP_STATE=STATE HOTSWAP_WORKLOAD={w}",
        ]
    return [*out, f"/skyopt {task}"]


def main() -> None:
    argv, server_args = split_args(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--engine", choices=tuple(TEMPLATES), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--selftest", type=Path, help="selftest.py's report.json for this model")
    ap.add_argument("--workload", type=Path, help="a workload file whose cases the task times")
    ap.add_argument("--no-yardstick", action="store_true", help="grades only, as original SkyOpt")
    a = ap.parse_args(argv)
    report = json.loads(a.selftest.read_text()) if a.selftest else None
    task = make(a.name, a.engine, a.model, server_args, report, a.workload, not a.no_yardstick)
    print(f"wrote {task}")
    print("Next, from the repository root after export PYTHONPATH=$PWD, in the engine's")
    print("environment, each engine on GPUs of its own, with each capitalized path made absolute")
    print("(the yardstick runs from the workspace, so a relative STATE breaks every submit; the")
    print("task's README.md explains each step):")
    print("\n".join(f"  {step}" for step in _steps(task, a, argv, server_args, report)))


if __name__ == "__main__":
    main()
