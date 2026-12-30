"""What the vllm-pr and sglang-pr tasks share: seed, grade and setup."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from . import aiter_swap, bench, launch, verdict
from .candidates import copy_tree

CHARS_PER_TOKEN = 5  # a margin over a tokenizer's characters per token of source code
LIMITS = ("nll", "gate", "contamination")  # the workload sections whose max_change a grade checks


def seed(ws, task_dir: Path, package: str) -> None:
    """A workspace: a copy of the task's pristine tree, and the task's seed files."""
    copy_tree(task_dir / "pristine", Path(ws), package)
    if (task_dir / "seed").is_dir():  # a grades-only task has none
        shutil.copytree(task_dir / "seed", ws, dirs_exist_ok=True)


def evaluate(ws, task_dir: Path, engine: str) -> dict:
    """The metrics of a workspace graded on a cold production engine against golden.json."""
    task_dir = Path(task_dir)
    spec = json.loads((task_dir / "workload.json").read_text())
    missing = [f"{k}.max_change" for k in LIMITS if "max_change" not in (spec.get(k) or {})]
    if missing:
        return _failed(f"workload.json sets no {', '.join(missing)}")
    nll_limit, decode_limit, kv_limit = (spec[k]["max_change"] for k in LIMITS)
    if not (task_dir / "golden.json").is_file():
        return _failed("no golden.json: run the task's setup first")
    golden = json.loads((task_dir / "golden.json").read_text())
    try:
        reading = _grade(Path(ws), task_dir, engine)
    except (Exception, SystemExit) as e:  # launch.start exits when the engine fails to start
        return _failed(f"{type(e).__name__}: {e}"[-400:])
    change = reading["nll"] / golden["nll"] - 1
    gate = golden.get("gate")
    seeded = bool(gate) and all(isinstance(g, dict) for g in gate)  # setup's greedy logprobs
    decode_change = bench.decode_change(gate, reading["gate"]) if seeded else None
    limits = {"nll": nll_limit, "decode": decode_limit if seeded else None}
    reasons = verdict.failures({"nll": change, "decode": decode_change}, limits)
    if not seeded:
        reasons.append("golden.json holds no greedy decode logprobs: run setup again")
    if "contamination" not in golden:
        reasons.append("golden.json holds no contamination baseline: run setup again")
    elif leak := verdict.contaminated(reading["contamination"], golden["contamination"], kv_limit):
        reasons.append(leak)
    ratios = {k: v / golden["cases"][k] for k, v in reading["cases"].items()}
    metrics = {
        "combined_score": bench.geomean(ratios.values()),
        "ok": not reasons,
        "nll_change": change,
        "decode_change": decode_change,
        "contamination": reading["contamination"],
        "cases": reading["cases"],
        "ready_s": reading["ready_s"],
        "per_case": [{"case": k, "value": v} for k, v in ratios.items()],
    }
    if reasons:
        metrics["reason"] = "; ".join(reasons)
    return metrics


def setup(task_dir: Path, pristine: Path, engine: str, core: str, aiter: bool = False) -> None:
    """Link the task's pristine/, write corpus.txt, and grade the seed into golden.json."""
    if aiter and not (pristine / "aiter").exists():
        aiter_swap.copy_checkout(aiter_swap.default_base(), pristine / "aiter")
    link = task_dir / "pristine"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(pristine.resolve())
    workload = json.loads((task_dir / "workload.json").read_text())
    (task_dir / "corpus.txt").write_text(_corpus(pristine / engine, core, workload))
    reading = _grade(link, task_dir, engine)
    (task_dir / "golden.json").write_text(json.dumps(reading, indent=1) + "\n")
    keys = ("nll", "cases", "contamination", "ready_s")
    print(json.dumps({k: reading.get(k) for k in keys}))


def _grade(tree: Path, task_dir: Path, name: str) -> dict:
    """cold_reading of the task's workload, with the probe, on an engine importing from `tree`."""
    serve = json.loads((task_dir / "serve.json").read_text())
    opts = launch.options(serve["model"], name, tree, serve["server_args"])
    state = Path(tempfile.mkdtemp(prefix=f"{task_dir.name}-grade-"))
    try:
        return launch.cold_reading(state, opts, task_dir / "workload.json", probe=True)
    finally:
        shutil.rmtree(state, ignore_errors=True)


def _failed(reason: str) -> dict:
    return {"combined_score": 0.0, "ok": False, "reason": reason}


def _corpus(package: Path, core: str, workload: dict) -> str:
    """The package's `core` source, then more of it until the workload's prompts never repeat."""
    # repeated prompts share prefix-cache blocks that real traffic does not
    chars = CHARS_PER_TOKEN * bench.prompt_tokens(workload)
    first = sorted(package.glob(core))
    rest = sorted(set(package.rglob("*.py")) - set(first))
    parts: list[str] = []
    total = 0
    for f in first + rest:
        if total >= chars and len(parts) >= len(first):
            break
        parts.append(f.read_text())
        total += len(parts[-1])
    return "".join(parts)
