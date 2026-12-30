"""Check that hot swaps measure what a restart measures, for one engine, model and set of GPUs."""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import importlib.util
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

from . import bench, diffpatch, engine, launch, verdict

TARGETS = {  # per engine package: the file and class the slow and numeric edits change
    "vllm": ("vllm/model_executor/layers/layernorm.py", "RMSNorm"),
    "sglang": ("sglang/srt/layers/layernorm.py", "RMSNorm"),
}
# the decode edit's: the logits processor's input holds a decode step's requests, one row each,
# and every prompt position for prompt logprobs. Inside the model a decode-sized branch never
# ran: vLLM compiles one graph for every size, traced at a prefill's
DECODE_TARGETS = {
    "vllm": ("vllm/model_executor/layers/logits_processor.py", "LogitsProcessor", "hidden_states"),
    "sglang": ("sglang/srt/layers/logits_processor.py", "LogitsProcessor", "hidden_states"),
}
# RMSNorm runs in every layer of the models checked so far (Qwen3, DeepSeek-V2); on a model
# without it, the slow and numeric checks fail
SLOW_OPS = 4  # extra kernels per RMSNorm forward call
SHIFT = 0.05  # of each row's mean magnitude
# the decode edit's, a gross error: smaller shifts read under the limit on a persistent engine
DECODE_SHIFT = 1.0
NOOP_SUBMITS = 3
NOOP_LIMIT = 0.03  # a no-op reading further from 1 than this: the readings are not usable
AGREE = 0.03  # largest gap between the hot and the fresh engines' ratio of a case, beyond noise
MIN_EFFECT = 0.005
MIN_NLL_LIMIT = 0.0005  # the NLL limit when the no-op submits' NLL does not move at all
MIN_DECODE_LIMIT = 0.04  # nats a token; verified PR diffs read at most 0.016 (VALIDATION.md)
MIN_CONTAMINATION = 0.025  # nats a token; the KV margin when the probe's conditions do not spread
CONTAMINATION_READS = 3
DECODE_ROWS = 32  # rows a decode step's logits take at most here; a prefill's 64 or more, or 1
WRAPPERS = {"staticmethod", "classmethod", "property"}  # methods whose second argument is no input
LINES = {
    "noop": "# hotswap selftest: a swap that changes nothing",
    "slow": "_hotswap_selftest_spin({x})",
    "numeric": "{x} = _hotswap_selftest_shift({x})",
    "decode": "{x} = _hotswap_selftest_shift({x}, decode_only=True)",
}
HELPERS = '''

def _hotswap_selftest_spin(x):
    """Kernels whose result nobody reads: the same outputs, more time."""
    import torch

    if isinstance(x, torch.Tensor):
        for _ in range({ops}):
            x = x * 1.0


def _hotswap_selftest_shift(x, decode_only=False):
    """A small error, as a wrong kernel makes; with decode_only, a gross one in decode alone."""
    import torch

    if not isinstance(x, torch.Tensor) or not x.is_floating_point():
        return x
    if decode_only and x.reshape(-1, x.shape[-1]).shape[0] > {rows}:
        return x
    return x + ({decode_shift} if decode_only else {shift}) * x.abs().mean(dim=-1, keepdim=True)
'''
WORKLOAD = {
    "corpus": "corpus.txt",
    "prefill": [{"tokens": 2048, "requests": 8}],
    "decode": [
        {"concurrency": 1, "prompt_tokens": 512, "max_tokens": 128},
        {"concurrency": 32, "prompt_tokens": 512, "max_tokens": 128},
    ],
    "gate": {"requests": 8, "prompt_tokens": 256, "max_tokens": 32, "min_match": 0.0},
    "nll": {"requests": 32, "tokens": 512, "max_change": 0.002},
    "contamination": {"probes": 8, "prefix_tokens": 512, "probe_tokens": 64, "max_tokens": 16},
}
CORPUS_CHARS = 1_000_000  # enough Python that the default workload's prompts stay distinct


def edit(source: str, cls: str, kind: str, ops: int = SLOW_OPS, arg: str | None = None) -> str:
    """`source` with `kind`'s line first in each forward method of `cls`, on its input."""
    module = ast.parse(source)
    node = next((n for n in module.body if isinstance(n, ast.ClassDef) and n.name == cls), None)
    if node is None:
        raise SystemExit(f"no class {cls} to edit")
    lines = source.splitlines(keepends=True)
    inserts = []
    for f in node.body:
        if not isinstance(f, ast.FunctionDef) or not f.name.startswith("forward"):
            continue
        wrapped = any(isinstance(d, ast.Name) and d.id in WRAPPERS for d in f.decorator_list)
        names = [a.arg for a in f.args.args]
        if wrapped or len(names) < 2 or (arg is not None and arg not in names):
            continue
        body = f.body[1:] if _docstring(f.body[0]) and len(f.body) > 1 else f.body
        if body[0].lineno == f.lineno:  # def and body on one line
            continue
        at = body[0].lineno - 1  # above the comments that lead the first statement
        while at - 1 > f.lineno - 1 and lines[at - 1].strip().startswith("#"):
            at -= 1
        indent = lines[body[0].lineno - 1][: body[0].col_offset]
        line = LINES[kind].format(x=arg or names[1])
        inserts.append((at, f"{indent}{line}\n"))
    if not inserts:
        raise SystemExit(f"{cls} has no forward method to edit")
    for i, line in sorted(inserts, reverse=True):
        lines.insert(i, line)
    helpers = HELPERS.format(ops=ops, shift=SHIFT, decode_shift=DECODE_SHIFT, rows=DECODE_ROWS)
    return "".join(lines) + ("" if kind == "noop" else helpers)


def _docstring(stmt: ast.stmt) -> bool:
    value = getattr(stmt, "value", None)
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(value, ast.Constant)
        and isinstance(value.value, str)
    )


def candidates(tree: Path, package: str, folder: Path, ops: int = SLOW_OPS) -> dict[str, Path]:
    """The noop, slow, numeric and decode trees: copies of `tree`'s package with one edit each."""
    out = {}
    for kind in LINES:
        rel, cls, *arg = DECODE_TARGETS[package] if kind == "decode" else TARGETS[package]
        dest = folder / kind
        if dest.exists():
            shutil.rmtree(dest)
        diffpatch.copy_package(tree / package, dest / package)
        path = dest / rel
        path.write_text(edit(path.read_text(), cls, kind, ops, *arg))
        out[kind] = dest
    return out


def installed_tree(package: str, dest: Path) -> Path:
    """A tree holding a fresh copy of the installed `package`, as engine.py --tree takes it."""
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit(f"{package} is not importable here; give --tree")
    shutil.rmtree(dest / package, ignore_errors=True)  # an upgraded engine: test what is installed
    diffpatch.copy_package(Path(list(spec.submodule_search_locations)[0]), dest / package)
    return dest


def default_workload(folder: Path, package_dir: Path) -> Path:
    """WORKLOAD, its corpus the package's own source."""
    parts, chars = [], 0
    for f in sorted(package_dir.rglob("*.py")):
        if chars >= CORPUS_CHARS:
            break
        parts.append(f.read_text(errors="replace"))
        chars += len(parts[-1])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "corpus.txt").write_text("".join(parts))
    path = folder / "workload.json"
    path.write_text(json.dumps(WORKLOAD, indent=1) + "\n")
    return path


def fresh(state: Path, opts: dict, workload: Path, keep: bool = False, probes: int = 1) -> dict:
    """Start an engine, read the workload after a warm pass, probe the KV cache, then stop it."""
    info = None
    try:
        info = launch.start(state, opts)
        w = bench.Workload(workload, info["url"])
        engine.warm_up(state, info, workload, w)  # submits then skip this engine's warm pass
        t0 = time.perf_counter()
        result = bench.measure(w)
        measure_s = time.perf_counter() - t0
        probed = [bench.contamination(w) for _ in range(probes if w.probes else 0)]
    except BaseException:
        if info is not None:  # an engine that serves but does not measure is no use to keep
            launch.stop(state)
        raise
    finally:
        if not keep:
            launch.stop(state)
    if keep:  # the first submit's bracket opens with this reading
        engine.cache_seed(state, info, workload, result)
    reading = {"ready_s": info["ready_s"], "measure_s": round(measure_s, 1)}
    reading["decode_graphs"] = info["opts"].get("decode_graphs", False)
    reading.update(cases=result["cases"], nll=result.get("nll"), gate=result["gate"])
    return {**reading, "contamination": probed}


def grade(state: Path, opts: dict, workload: Path) -> dict:
    """What a SkyOpt grade costs: a cold production engine of the whole model, a reading, a stop."""
    t0 = time.perf_counter()
    reading = launch.cold_reading(state, opts, workload)
    grade_s = round(time.perf_counter() - t0, 1)
    return {"grade_s": grade_s, "start_s": reading["ready_s"], "measure_s": reading["measure_s"]}


def run(state: Path, opts: dict, workload: Path, use_fresh=True, keep=False, rounds=1) -> dict:
    """Every check on the engine `opts` describes, its persistent engine in `state`."""
    folder = state / "selftest"
    folder.mkdir(parents=True, exist_ok=True)
    edits = candidates(Path(opts["tree"]), opts["engine"], folder)
    report = {k: opts[k] for k in ("model", "engine", "layers", "engine_args")}
    report.update(version=_version(opts["engine"]), gpus=opts["pin"])
    report.update(tree=opts["tree"], workload=str(workload), at=time.time())
    if use_fresh:  # first, so that the persistent engine can serve on after the checks
        try:
            edited = {**opts, "tree": str(edits["slow"])}
            report["fresh_slow"] = fresh(folder / "fresh", edited, workload)
        except (Exception, SystemExit) as e:  # launch.start exits when the engine fails to start
            report["fresh_slow"] = {"error": f"{type(e).__name__}: {e}"[-400:]}
        try:
            report["grade"] = grade(folder / "grade", opts, workload)
        except (Exception, SystemExit) as e:
            report["grade"] = {"error": f"{type(e).__name__}: {e}"[-400:]}
    try:
        report["fresh_seed"] = fresh(state, opts, workload, keep=True, probes=CONTAMINATION_READS)
    except (Exception, SystemExit) as e:  # nothing to check on an engine that does not serve
        grade_error = report.get("grade", {}).get("error")
        why = "a production engine does too" if grade_error else "a production engine starts"
        report.update(verdict="does not start", failed=["start"], error=f"{e}"[-400:], why=why)
        (folder / "report.json").write_text(json.dumps(report, indent=1) + "\n")
        return report
    rows = {
        "noop": [engine.submit(state, edits["noop"], workload, rounds) for _ in range(NOOP_SUBMITS)]
    }
    for kind in ("slow", "numeric", "decode"):
        rows[kind] = [engine.submit(state, edits[kind], workload, rounds)]
    rows["revert"] = [engine.submit(state, edits["noop"], workload, rounds)]
    if not keep:
        launch.stop(state)
    report.update(judge(report, rows))
    report["submits"] = {kind: [_brief(r) for r in rs] for kind, rs in rows.items()}
    (folder / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def judge(report: dict, rows: dict) -> dict:
    """The checks' verdicts, the thresholds the readings support, and the costs."""
    noop = rows["noop"]
    (slow,), (numeric,), (decode,), (revert,) = (
        rows[k] for k in ("slow", "numeric", "decode", "revert")
    )
    noise, limits = _noise(noop), _limits(report, noop)
    checks = {
        "noop": {
            "pass": noise["usable"] and noise["score"] <= NOOP_LIMIT,
            "scores": [round(r["score"], 4) for r in noop],
            "noise": noise["cases"],
            "errors": [r["error"] for r in noop if r.get("error")],
            "workload_limit_too_tight": noise["usable"] and not all(r["ok"] for r in noop),
        },
        "slow": _slow_check(report, slow, noise),
        "numeric": {
            "pass": _caught(numeric, limits["nll"], limits["decode"]) and not numeric.get("crash"),
            **{k: numeric.get(k) for k in ("gate_match", "nll_change", "decode_change", "error")},
        },
        "decode": {
            "pass": _measured(decode)
            and (decode.get("decode_change") or 0.0) > limits["decode"]
            and not decode.get("crash"),
            "decode_change": decode.get("decode_change"),
            "nll_change": decode.get("nll_change"),
            "nll_caught": _caught(decode, limits["nll"], None),
            "error": decode.get("error"),
        },
        "revert": _revert_check(report, noop, revert, noise, limits),
    }
    recommend = {
        "min_effect": round(noise["margin"], 4),
        "max_nll_change": limits["nll"] and round(limits["nll"], 5),
        "max_decode_change": round(limits["decode"], 4),
        "max_contamination": round(limits["contamination"], 4),
    }
    failed = [k for k, c in checks.items() if not c["pass"]]
    return {
        "verdict": "trusted" if not failed else "grade fresh",
        "failed": failed,
        "checks": checks,
        "recommend": recommend,
        "noise": limits["seen"],
        "cost": _cost(report, noop),
    }


def _noise(noop: list[dict]) -> dict:
    """How far the no-op submits read from 1, per case and in score, and the margin beyond."""
    usable = all(_measured(r) for r in noop)
    names = list(noop[0]["ratios"]) if usable else []
    cases = {n: max(abs(r["ratios"][n] - 1) for r in noop) for n in names}
    score = max((abs(r["score"] - 1) for r in noop), default=1.0) if usable else 1.0
    return {"usable": usable, "cases": cases, "score": score, "margin": max(3 * score, MIN_EFFECT)}


def _limits(report: dict, noop: list[dict]) -> dict:
    """The gates' limits: three times how far unchanged code moves them."""
    # within one engine (the no-op submits) and across two (the fresh engine on the slow edit),
    # as a grade compares with a golden.json another engine read
    hot_seed, other = report["fresh_seed"], report.get("fresh_slow", {})
    cross = "gate" in other
    nll = [r["nll_change"] for r in noop if r.get("nll_change") is not None]
    if cross and hot_seed.get("nll") and other.get("nll"):
        nll.append(abs(other["nll"] / hot_seed["nll"] - 1))
    moved = [r["decode_change"] for r in noop if r.get("decode_change") is not None]
    if cross:
        moved.append(bench.decode_change(hot_seed["gate"], other["gate"]))
    probed = hot_seed.get("contamination", []) + (other.get("contamination", []) if cross else [])
    spread = {
        c: max(p[c] for p in probed) - min(p[c] for p in probed)
        for c in (bench.CONDITIONS if probed else ())
    }
    return {
        "nll": max(3 * max(nll), MIN_NLL_LIMIT) if nll else None,
        "decode": max(3 * max(moved, default=0.0), MIN_DECODE_LIMIT),
        "contamination": max(3 * max(spread.values(), default=0.0), MIN_CONTAMINATION),
        "seen": {"decode": moved, "contamination_spread": spread, "cross_engine": cross},
    }


def _slow_check(report: dict, slow: dict, noise: dict) -> dict:
    """Whether the slow edit read slower beyond the noise, and as a fresh engine on it reads."""
    hot = slow["ratios"]
    slowed = _measured(slow) and slow["score"] < 1 - noise["margin"]
    entry = {"hot": hot, "hot_score": slow["score"], "error": slow.get("error")}
    entry["spread"] = slow.get("spread", {})  # how far its comparisons with the seed's part
    agree = True
    fresh = report.get("fresh_slow", {})
    if fresh.get("error"):
        agree = False
        entry["error"] = entry["error"] or f"the fresh engine: {fresh['error']}"
    elif "fresh_slow" in report and hot:
        seed, edited = report["fresh_seed"]["cases"], fresh["cases"]
        cold = {n: edited[n] / seed[n] for n in hot}
        gaps = {n: hot[n] - cold[n] for n in hot}
        agree = all(abs(gaps[n]) <= max(AGREE, 3 * noise["cases"].get(n, 0)) for n in hot)
        graphs = {report[k].get("decode_graphs", False) for k in ("fresh_seed", "fresh_slow")}
        if len(graphs) > 1:  # one fell back to decode graphs (launch.py): the two ran other graphs
            agree = False
            entry["error"] = "the fresh and the persistent engine captured different graphs"
        entry.update(fresh=cold, fresh_score=bench.geomean(cold.values()), gaps=gaps, agree=agree)
    return {"pass": slowed and agree, **entry}


def _revert_check(report: dict, noop: list, revert: dict, noise: dict, limits: dict) -> dict:
    """Whether the seed reads as it first did after the swaps: its score, gate outputs, speed."""
    # greedy outputs repeat from read to read, one prompt at a time (bench.py); the seed's within
    # one submit say how far they do here
    repeat = min(
        (verdict.share_equal(_gate(r, 0), _gate(r, -1)) for r in noop if r["rounds"]), default=1.0
    )
    read = noop[0]["rounds"] and revert["rounds"]
    same = verdict.share_equal(_gate(noop[0], 0), _gate(revert, -1)) if read else 0.0
    caught = _caught(revert, limits["nll"], limits["decode"])
    back = _measured(revert) and abs(revert["score"] - 1) <= noise["margin"] and not caught
    # and the seed's own speed: its last reading against its first, before any swap
    last = revert["rounds"][-1]["seed"]["cases"] if revert.get("rounds") else {}
    first = report["fresh_seed"]["cases"]
    drift = {n: last[n] / first[n] - 1 for n in last if n in first}
    bound = {n: max(noise["margin"], 3 * noise["cases"].get(n, 0)) for n in drift}
    steady = bool(drift) and all(abs(d) <= bound[n] for n, d in drift.items())
    return {
        "pass": back and steady and same >= repeat,
        "score": revert.get("score", 0.0),
        "seed_drift": drift,
        "seed_gate_same": same,
    }


def _cost(report: dict, noop: list[dict]) -> dict:
    """What a submit costs against a restart and a measurement, and against a grade."""
    swaps = [s for r in noop for s in r["swaps"]]
    restart = report.get("fresh_slow", {})
    restart = restart if "ready_s" in restart else report["fresh_seed"]
    cost = {
        "submit_s": statistics.median(r["total_s"] for r in noop),
        "swap_s": statistics.median(s["swap_s"] for s in swaps) if swaps else None,
        "capture_s": statistics.median(s["capture_s"] for s in swaps) if swaps else None,
        "start_s": restart["ready_s"],
        "measure_s": report["fresh_seed"]["measure_s"],
    }
    if report.get("grade", {}).get("grade_s"):  # what original SkyOpt pays for every check
        cost["grade_s"] = report["grade"]["grade_s"]
        cost["grade_over_submit"] = round(cost["grade_s"] / cost["submit_s"], 2)
    return cost


def _measured(row: dict) -> bool:
    """Whether a submit read the candidate and the seed, whatever its gate said."""
    return not row.get("error") and bool(row["ratios"])


def _caught(row: dict, limit: float | None, decode_limit: float | None) -> bool:
    """Whether the gate refuses the submit: greedy outputs, NLL, or decode beyond the limits."""
    if not _measured(row):
        return False
    changes = {"nll": row.get("nll_change"), "decode": row.get("decode_change")}
    changes["match"] = row.get("gate_match")
    limits = {"nll": limit, "decode": decode_limit, "min_match": row.get("min_match")}
    return bool(verdict.failures(changes, limits))


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _gate(row: dict, i: int) -> list:
    """The seed's gate outputs in round `i` of a submit."""
    return row["rounds"][i]["seed"]["gate"]


def _brief(row: dict) -> dict:
    keys: tuple[str, ...] = ("score", "ratios", "spread", "ok", "gate_match", "decode_change")
    keys += ("nll_change", "total_s", "error")
    return {k: row[k] for k in keys if k in row} | {"swaps": row["swaps"]}


def lines(report: dict) -> list[str]:
    """The report as a person reads it."""
    if report["verdict"] == "does not start":
        why = f"({report['why']}): {report['error']}"
        return [f"verdict: the persistent engine does not start here {why}"]
    c, rec, k = report["checks"], report["recommend"], report["cost"]
    out = _swap_lines(c) + _gate_lines(c, rec) + [_revert_line(c["revert"])]
    out.append(
        f"cost: a submit {k['submit_s']} s (swap {k['swap_s'] or 0:.2f} s, graph capture "
        f"{k['capture_s'] or 0:.1f} s, each way); a restart {k['start_s']} s to serve, "
        f"then {k['measure_s']} s a measurement"
    )
    if "grade_s" in k:
        out.append(
            f"against original SkyOpt: a grade on a fresh production engine {k['grade_s']} s, "
            f"{k['grade_over_submit']}x a submit"
        )
    out.append(
        f"recommend: trust yardstick effects beyond {rec['min_effect']:.1%}; "
        f"nll max_change {rec['max_nll_change']}; gate max_change {rec['max_decode_change']}; "
        f"contamination max_change {rec['max_contamination']}"
    )
    if report["verdict"] == "trusted":
        out.append("verdict: trusted. Hot swaps measure what a restart measures here.")
    else:
        out.append(f"verdict: grade on fresh engines here; failed: {', '.join(report['failed'])}")
    return out


def _mark(check: dict) -> str:
    return "PASS" if check["pass"] else "FAIL"


def _swap_lines(c: dict) -> list[str]:
    """The no-op and slow checks' lines."""
    noise = ", ".join(f"{n} {v:.1%}" for n, v in c["noop"]["noise"].items()) or "none"
    scores = ", ".join(f"{s:.3f}" for s in c["noop"]["scores"])
    out = [f"{_mark(c['noop'])}  noop: {NOOP_SUBMITS} no-op swaps read {scores}; noise {noise}"]
    s = c["slow"]
    line = f"{_mark(s)}  slow: the hot engine read {s['hot_score']:.3f}"
    if "fresh" in s:
        line += f", a fresh engine on the same code {s['fresh_score']:.3f}"
        line += "" if s["agree"] else f" (cases apart: {_pct(s['gaps'])})"
        if not s["agree"] and max(s["spread"].values(), default=0) > verdict.DRIFT:
            line += f"; the host's load moved the readings by up to {max(s['spread'].values()):.1%}"
    out.append(line + (f"; {s['error']}" if s.get("error") else ""))
    if c["noop"].get("workload_limit_too_tight"):
        out.append(
            "      the workload's NLL limit is below this engine's own NLL noise: use the one below"
        )
    return out


def _revert_line(r: dict) -> str:
    drift = ", ".join(f"{n} {v:+.1%}" for n, v in r["seed_drift"].items()) or "unread"
    return (
        f"{_mark(r)}  revert: the seed read {r['score']:.3f} after the swaps, "
        f"{r['seed_gate_same']:.0%} of its gate outputs as at first, its speed against "
        f"before the swaps {drift}"
    )


def _gate_lines(c: dict, rec: dict) -> list[str]:
    """The numeric and decode checks' lines."""
    n, limit = c["numeric"], rec["max_nll_change"]
    detail = n["error"] or (
        f"NLL moved {n['nll_change']:.2%} against a limit of {limit:.2%}, from the no-op swaps'"
        if n["nll_change"] is not None and limit is not None
        else f"gate match {n['gate_match']}"
    )
    out = [f"{_mark(n)}  numeric: {'refused' if n['pass'] else 'not refused'} ({detail})"]
    d = c["decode"]
    detail = d["error"] or (
        f"its decode moved {d['decode_change']:.4f} nats a token against a limit of "
        f"{rec['max_decode_change']}; the NLL {'caught' if d['nll_caught'] else 'missed'} it"
        if d["decode_change"] is not None
        else "no decode logprobs read"
    )
    verb = "refused" if d["pass"] else "not refused"
    out.append(f"{_mark(d)}  decode: a decode-only shift {verb} ({detail})")
    return out


def _pct(gaps: dict) -> str:
    return ", ".join(f"{n} {v:+.1%}" for n, v in gaps.items())


def main() -> None:
    argv, server_args = launch.split_args(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("state", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", choices=tuple(TARGETS), default="vllm")
    ap.add_argument("--tree", type=Path, help="a root holding the engine package, as engine.py's")
    ap.add_argument("--workload", type=Path)
    ap.add_argument("--layers", type=int, default=0, help="check the fast tier of N layers")
    ap.add_argument("--rounds", type=int, default=1, help="as engine.py submit's")
    ap.add_argument(
        "--no-fresh", action="store_true", help="skip the fresh engine on the slow edit"
    )
    ap.add_argument("--keep", action="store_true", help="leave the persistent engine serving")
    a = ap.parse_args(argv)
    state = a.state.resolve()
    if (info := launch.read_info(state)) and launch.running(info):
        raise SystemExit(f"an engine already runs from {state}: stop it first")
    tree = a.tree or installed_tree(a.engine, state / "selftest" / "tree")
    workload = a.workload or default_workload(state / "selftest", Path(tree) / a.engine)
    workload = workload.resolve()
    opts = launch.options(
        a.model, a.engine, tree, server_args, layers=a.layers, capture_for=workload
    )
    report = run(state, opts, workload, not a.no_fresh, a.keep, a.rounds)
    print("\n".join(lines(report)))
    print(f"report: {state / 'selftest' / 'report.json'}")
    sys.exit(0 if report["verdict"] == "trusted" else 1)


if __name__ == "__main__":
    main()
