"""hotloop: make four C kernels execute fewer instructions with bit-identical output."""

import functools
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DIR = Path(__file__).resolve().parent
TREE = DIR / "_private" / "tree"  # the frozen driver, header, and Makefile
KERNEL = DIR / "initial_program.c"  # the frozen kernels: the seed, and every score's base
GOLDEN = DIR / "_private" / "golden.json"

CONFIG = {
    "timeout": 900,
    # Two clean builds of the same source differ by up to ~2e-5 in Ir (code layout).
    "noise_threshold": 1e-4,
    "reverify_n": 5,
    "reverify_topk": 2,
    # base_ir as confounder: a yardstick that only tracks case size cannot pass fidelity.
    # deterministic: one binary always counts the same Ir, so identical replicates are exact.
    "fidelity": {
        "aggregator": "geomean",
        "weight_field": None,
        "confounder_field": "base_ir",
        "deterministic": True,
    },
}

CASES = ("sumabs", "dot", "hist", "pmax")
# ~4G instructions per case: a grade takes ~1 min, slow enough that a cheap yardstick pays off.
REPS = dict(zip(CASES, (1920, 1840, 2800, 2080)))
# One region per kernel, keyed by its case name; combine folds distinct kernels.
COVERAGE_REGIONS = [{"key": case} for case in CASES]

SCORED_SEED = 1
CORRECTNESS_SEED = 2
# Finalize's overfit check re-grades at held-out seeds, against the frozen kernel measured there.
PERTURB_SEED_ENV = "SKYOPT_HOTLOOP_SEED"
HELD_OUT = range(3, 2**32)  # every seed past the disclosed two

BUILD_TIMEOUT = 120
RUN_TIMEOUT = 600
WRITABLE = {"b", "B", "d", "D", "C"}  # nm types of writable static or global data
IR_RE = re.compile(r"I\s+refs:\s+([\d,]+)")
CHECKSUM_RE = re.compile(r"checksum=([0-9a-f]{16})")


def seed(ws):
    """Lay out the editable src/kernel.c, reference copies of the frozen files, and SPEC.md."""
    ws = Path(ws)
    (ws / "src").mkdir(parents=True, exist_ok=True)
    (ws / "reference").mkdir(parents=True, exist_ok=True)
    shutil.copy(KERNEL, ws / "src" / "kernel.c")
    shutil.copy(TREE / "kernel.h", ws / "src" / "kernel.h")
    for f in ("main.c", "kernel.h", "Makefile"):
        shutil.copy(TREE / f, ws / "reference" / f)
    shutil.copy(DIR / "SPEC.md", ws / "SPEC.md")


def evaluate(ws):
    """Grade ws at the scored seed, or at the held-out seed PERTURB_SEED_ENV names.

    ws is a workspace seed() filled, as /skyopt passes, or one kernel file, as
    `skydiscover optimize` passes. The metrics are the grade's detail beside combined_score.
    """
    golden = json.loads(GOLDEN.read_text())["checksums"]
    held_out = os.environ.get(PERTURB_SEED_ENV)
    if held_out:
        result = _held_out(ws, int(held_out), golden)
    else:
        result = _grade(ws, SCORED_SEED, golden, _base_ir())
    return {"combined_score": result["score"], **result["detail"]}


def pregate(ws):
    """Build, scan for writable data, and check checksums; ok=False rejects ws before the grade."""
    detail = _grade(ws, SCORED_SEED, json.loads(GOLDEN.read_text())["checksums"])["detail"]
    return {"ok": detail["ok"], "detail": detail["reason"]}


def perturbed_inputs():
    """Two held-out seeds, drawn now at finalize time, so no writer has seen them."""
    seeds = random.sample(HELD_OUT, 2)
    return [{"name": f"heldout_seed_{s}", "env": {PERTURB_SEED_ENV: str(s)}} for s in seeds]


@functools.cache
def _base_ir():
    """The frozen kernel's Ir per case at the scored seed, measured once per run on this machine."""
    state = os.environ.get("SKYOPT_STATE")
    cache = Path(state) / "base_ir.json" if state else None
    if cache and cache.is_file():
        return json.loads(cache.read_text())
    frozen = _frozen(SCORED_SEED, json.loads(GOLDEN.read_text())["checksums"])
    if not frozen["ok"]:
        raise RuntimeError(f"could not measure the frozen kernel: {frozen['reason']}")
    if cache:
        tmp = cache.with_name(f"{cache.name}.{os.getpid()}")
        tmp.write_text(json.dumps(frozen["ir"], indent=1))
        os.replace(tmp, cache)  # atomic: grades on other devices may read it at any time
    return frozen["ir"]


def _frozen(data_seed, golden):
    """Grade the frozen kernel at data_seed: its detail, with checksums and Ir per case."""
    with tempfile.TemporaryDirectory() as ref:
        (Path(ref) / "src").mkdir()
        shutil.copy(KERNEL, Path(ref) / "src" / "kernel.c")
        # _grade measures Ir only when given a base; any base will do.
        detail = _grade(ref, data_seed, golden, dict.fromkeys(CASES, 1))["detail"]
    if detail["ok"]:
        detail["ir"] = {c: detail["by_point"][c]["cand_ir"] for c in CASES}
    return detail


def _held_out(ws, data_seed, golden):
    """Grade ws against the frozen kernel at a held-out seed; ok means both sides ran."""
    frozen = _frozen(data_seed, golden)
    if not frozen["ok"]:
        reason = f"held-out probe could not grade the frozen kernel: {frozen['reason']}"
        detail = {"ok": False, "perturbed": True, "seed": data_seed, "reason": reason}
        return {"score": 0.0, "detail": detail}
    golden = {**golden, **{f"{c}@{data_seed}": frozen["checksums"][c] for c in CASES}}
    result = _grade(ws, data_seed, golden, frozen["ir"])
    detail = result["detail"]
    if not detail["ok"]:
        detail["reason"] = f"held-out gate FAILED: {detail['reason']}"
    detail.update(ok=True, perturbed=True, seed=data_seed)  # a wrong result scores 0 but counts
    return result


def _grade(ws, data_seed, golden, base_ir=None):
    """Build ws and check its checksums; given base_ir, also score its Ir per case against it."""
    with tempfile.TemporaryDirectory(prefix="hotloop_") as td:
        tree = Path(td) / "tree"
        why = _stage(ws, tree)
        if why:
            return _fail("overlay", why)
        why = _build(tree)
        if why:
            return _fail("build", why)
        checksums = {}  # at data_seed: a held-out grade compares them with the frozen kernel's
        for s in (data_seed, CORRECTNESS_SEED):
            for case in CASES:
                got, why = _run_plain(tree, case, s)
                want = golden.get(f"{case}@{s}")
                if got and want and got != want:
                    why = f"WRONG OUTPUT {case}@{s}: got {got}, expected {want}"
                if why:
                    return _fail("correctness", why)
                if s == data_seed:
                    checksums[case] = got
        if base_ir is None:
            return {"score": 0.0, "detail": {"ok": True, "reason": "build + checksums OK"}}
        ir = {}
        for case in CASES:
            got, ir[case], why = _run_ir(tree, case, data_seed)
            if not why and got != checksums[case]:
                why = f"WRONG OUTPUT under callgrind {case}@{data_seed}"
            if why:
                return _fail("perf", why)
    return _scored(base_ir, ir, data_seed, checksums)


def _scored(base_ir, ir, data_seed, checksums):
    """The result for Ir per case: the geomean of base_ir / ir, with the per_case rows."""
    ratios = {c: base_ir[c] / ir[c] for c in CASES}
    score = math.exp(sum(math.log(r) for r in ratios.values()) / len(ratios))
    by_point = {
        c: {"base_ir": base_ir[c], "cand_ir": ir[c], "ir_ratio": round(r, 6)}
        for c, r in ratios.items()
    }
    detail = {
        "ok": True,
        "reason": None,
        "stage": "done",
        "geomean_ir_ratio": round(score, 6),
        "n_points": len(ratios),
        "seed": data_seed,
        "checksums": checksums,
        "by_point": by_point,
        "per_case": [
            {"case": c, "value": d["ir_ratio"], "base_ir": d["base_ir"]}
            for c, d in by_point.items()
        ],
    }
    return {"score": score, "detail": detail}


def _fail(stage, reason):
    """A failed grade at `stage`."""
    return {"score": 0.0, "detail": {"ok": False, "reason": reason, "stage": stage}}


def _stage(ws, dst):
    """Copy the frozen tree to dst with the candidate's kernel.c on top; return why it fails."""
    shutil.copytree(TREE, dst, ignore=shutil.ignore_patterns("hotloop", "*.o"))
    cand = Path(ws) if Path(ws).is_file() else Path(ws) / "src" / "kernel.c"
    if not cand.is_file():
        return "candidate has no src/kernel.c"
    try:
        text = cand.read_text(errors="replace")
    except OSError as e:
        return f"unreadable src/kernel.c: {e}"
    if not text.strip():
        return "src/kernel.c is empty"
    (dst / "kernel.c").write_text(text)
    return ""


def _build(tree):
    """Build the tree and reject a kernel.c with writable static data; return why it fails."""
    make = ["make", "-s", "-C", str(tree), "hotloop", "kernel.o"]
    try:
        p = subprocess.run(make, capture_output=True, text=True, timeout=BUILD_TIMEOUT)
    except subprocess.TimeoutExpired:
        return f"build timed out after {BUILD_TIMEOUT} s"
    if p.returncode != 0 or not (tree / "hotloop").is_file():
        return "build failed:\n" + (p.stdout + p.stderr)[-600:]
    nm = subprocess.run(["nm", str(tree / "kernel.o")], capture_output=True, text=True, check=True)
    rows = [line.split() for line in nm.stdout.splitlines()]
    data = sorted(row[2] for row in rows if len(row) == 3 and row[1] in WRITABLE)
    if data:
        return (
            f"kernel.c defines writable static or global data ({', '.join(data)}): "
            "a cross-call cache is not a speedup"
        )
    return ""


def _run_plain(tree, case, data_seed, reps=1):
    """Run one case without callgrind; return (checksum, why it failed)."""
    argv = [str(tree / "hotloop"), "--case", case, "--seed", str(data_seed), "--reps", str(reps)]
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, f"{case}@{data_seed} timed out after {RUN_TIMEOUT} s"
    if p.returncode != 0:
        return None, f"{case}@{data_seed} exited {p.returncode}: {(p.stdout + p.stderr)[-200:]}"
    m = CHECKSUM_RE.search(p.stdout)
    return (m.group(1), "") if m else (None, f"{case}@{data_seed} printed no checksum")


def _run_ir(tree, case, data_seed):
    """Run one case under callgrind; return (checksum, Ir, why it failed)."""
    out = tree / f"cg.{case}.out"
    argv = ["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}", str(tree / "hotloop")]
    argv += ["--case", case, "--seed", str(data_seed), "--reps", str(REPS[case])]
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, None, f"{case}: callgrind timed out"
    m_ir, m_ck = IR_RE.search(p.stderr), CHECKSUM_RE.search(p.stdout)
    if not m_ir:
        return None, None, f"{case}: no Ir in callgrind output: {p.stderr[-300:]}"
    if not m_ck:
        return None, None, f"{case}: driver printed no checksum"
    return m_ck.group(1), int(m_ir.group(1).replace(",", "")), ""


def capture():
    """Record the frozen kernel's golden checksums at both disclosed seeds."""
    with tempfile.TemporaryDirectory(prefix="hotloop_golden_") as td:
        tree = Path(td) / "tree"
        shutil.copytree(TREE, tree, ignore=shutil.ignore_patterns("hotloop", "*.o"))
        shutil.copy(KERNEL, tree / "kernel.c")
        why = _build(tree)
        if why:
            sys.exit(why)
        checks = {}
        for case in CASES:
            for s in (SCORED_SEED, CORRECTNESS_SEED):
                checks[f"{case}@{s}"], why = _run_plain(tree, case, s)
                if why:
                    sys.exit(why)
            want = checks[f"{case}@{SCORED_SEED}"]
            alt, _ = _run_plain(tree, case, SCORED_SEED, reps=7)
            if alt != want:  # one golden serves every rep count, so it must not depend on reps
                sys.exit(
                    f"{case}: checksum {alt} at reps=7, {want} at reps=1: the driver is broken"
                )
    GOLDEN.write_text(json.dumps({"checksums": checks}, indent=1))
    print(f"wrote {GOLDEN.name}")


if __name__ == "__main__":
    if sys.argv[1:] != ["--capture-golden"]:
        sys.exit("usage: python3 evaluator.py --capture-golden")
    capture()
