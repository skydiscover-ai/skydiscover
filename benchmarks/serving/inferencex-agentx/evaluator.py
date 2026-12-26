"""inferencex-agentx: grade an inference-engine tree on InferenceX AgentX, as it is published.

Everything specific to a model, engine, or machine lives in config/ (task.json, recipe/, points/).
Copy an example from examples/ to start. A grade has two parts:
1. The accuracy gate. Serve the tree with real draft verification and run InferenceX's GSM8K at each
   pass in task.json. Lower accuracy, or a lower real acceptance length, than the seed fails the
   grade. With task.json "exactness", greedy outputs must also match the seed's bit for bit.
2. The speed points. Serve the tree as the published recipe does, with the workspace's serve.json on
   top, and run one AgentX point per entry in task.json "points" over the full window. Fewer
   generated tokens than the seed, or more than 1% lost requests, fails the grade.
The score is the geometric mean of the points' throughput per GPU.
"""

import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG_DIR = Path(os.environ.get("INFX_CONFIG", HERE / "config"))
TASK = (
    json.loads((CONFIG_DIR / "task.json").read_text())
    if (CONFIG_DIR / "task.json").exists()
    else {}
)
ENGINE = TASK.get("engine", {})
POINTS = [tuple(p) for p in TASK.get("points", [])]  # (shape, concurrency)
PASSES = [tuple(p) for p in TASK.get("accuracy_passes", [])]  # (name, concurrency, subset or null)
EXACT = TASK.get("exactness") or {}  # {"prompts": N, "max_tokens": M, "threshold": share} or absent
CONFIG = {
    "timeout": TASK.get("timeout_s", 30000),
    "noise_threshold": TASK.get("noise_threshold", 0.02),
    "snapshot": {"ignore": ["*.o", "*.hsaco", "*.cubin"], "keep": ["*.so"]},  # compiled extensions
}
COVERAGE_REGIONS = [{"key": f"c{c}", "weight": None} for _, c in POINTS]
# Env the grade owns: the benchmark's simulation, library paths, and device visibility.
OWNED_ENV = re.compile(r"\w*_SIMULATE_|LD_|PYTHON|HF_|(PATH|HOME|\w+_VISIBLE_DEVICES)$")
EVAL = """
import os, sys
from pathlib import Path
from infx.bench.eval import lm_eval
from infx.bench.eval.context import EvalContext
ctx = EvalContext(base_url=sys.argv[1], model=os.environ["MODEL"], concurrency=int(sys.argv[2]),
                  context_length=lm_eval.context_length(os.environ), results_dir=Path(sys.argv[3]),
                  suite=None, env=dict(os.environ))
raise SystemExit(lm_eval.run(ctx).returncode)
"""


def _paths():
    """The harness's InferenceX checkout and the client's interpreter, from task.json."""
    e2e = Path(TASK["harness"]) / "InferenceX" / "inferencex-e2e"
    return e2e, Path(TASK["client_python"])


def seed(ws):
    """Check config/, then copy the published engine package (pristine/) and an empty serve.json."""
    task = CONFIG_DIR / "task.json"
    if not TASK:
        raise SystemExit(
            f"no {task}: copy examples/muse-spark-mi355x to config/ first (README step 1)"
        )
    flag = ENGINE.get("context_flag")
    if flag not in (TASK.get("gate_args") or {}):
        raise SystemExit(f"{task}: gate_args must set the engine's context_flag ({flag})")
    published = {"kvnone", (TASK["benchmark"].get("offload") or {}).get("backend")}
    other = sorted({shape for shape, _ in POINTS} - published)
    if other:
        raise SystemExit(
            f"{task}: points shape {other[0]} is not kvnone or benchmark.offload.backend"
        )
    pkg = ENGINE["package"]
    subprocess.run(["cp", "-a", str(HERE / "pristine" / pkg), str(ws)], check=True)
    empty = {"all": {"args": {}, "env": {}}}
    (Path(ws) / "serve.json").write_text(json.dumps(empty, indent=1) + "\n")


def serve_parts(serve, shape, conc=None):
    """The serve.json (args, env) entries for one server, in order: "all", shape, "<shape>_c<conc>".

    The grade and harness/run.sh both merge through this, so a state is published as graded.
    """
    fixed = set(TASK.get("fixed_args", []))
    parts = []
    for key in ("all", shape, *([f"{shape}_c{conc}"] if conc is not None else [])):
        part = serve.get(key) or {}
        args, env = part.get("args") or {}, part.get("env") or {}
        bad = sorted(fixed & set(args)) + sorted(k for k in env if OWNED_ENV.match(k))
        bad += sorted(k for k in args if not re.fullmatch(r"[\w-]+", k))  # "--k=v" dodges fixed
        bad += sorted(k for k, v in {**args, **env}.items() if "/" in str(v))  # a path: not graded
        if bad:
            raise ValueError(f"serve.json may not set {', '.join(bad)}")
        parts.append((args, {k: str(v) for k, v in env.items()}))
    return parts


def flag_args(args):
    """Server argv for args: True is a bare flag, a list gives several values."""
    argv = []
    for key, value in sorted(args.items()):
        argv.append(f"--{key}")
        if isinstance(value, list):
            argv += map(str, value)
        elif value is not True:
            argv.append(str(value))
    return argv


def _spec(ws, shape, simulate, conc=None):
    """Server args and env for one shape: the published recipe, then serve.json's entries."""
    recipe = json.loads((CONFIG_DIR / "recipe" / f"{shape}.json").read_text())
    serve = json.loads((Path(ws) / "serve.json").read_text())
    args, env = dict(recipe["args"]), dict(recipe["env"])
    for extra_args, extra_env in serve_parts(serve, shape, conc):
        args.update(extra_args)
        env.update(extra_env)
    if not simulate:  # the accuracy gate verifies every draft token for real
        prefix = ENGINE.get("simulate_env_prefix") or "\0"
        env = {k: v for k, v in env.items() if not k.startswith(prefix)}
    return {k: v for k, v in args.items() if v is not None and v is not False}, env


def _serve(ws, shape, simulate, log, overrides=None, conc=None):
    """Start the engine from the workspace; return (process, url) once it answers its health."""
    args, env = _spec(ws, shape, simulate, conc)
    args.update(overrides or {})
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    argv = [sys.executable, *ENGINE["launch"]]
    argv += [ENGINE["model_flag"], TASK["snapshot"], ENGINE["name_flag"], TASK["model"]]
    argv += flag_args(args)
    argv += ["--host", "127.0.0.1", "--port", str(port)]
    log.write(f"\n=== {shape} c{conc} simulate={simulate}: {' '.join(argv)}\n")
    log.flush()
    root = Path(tempfile.mkdtemp())  # the server's path and cwd hold the package alone
    (root / ENGINE["package"]).symlink_to(Path(ws).resolve() / ENGINE["package"])
    proc_env = {**os.environ, **env, "PYTHONPATH": str(root)}
    proc = subprocess.Popen(
        argv, cwd=root, env=proc_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 10800  # a server that pins a large host cache can take long to start
    while proc.poll() is None and time.time() < deadline:
        try:
            urllib.request.urlopen(f"{url}{ENGINE.get('health_path', '/health')}", timeout=5)
            return proc, url
        except OSError:
            time.sleep(5)
    _stop(proc)
    raise RuntimeError(f"{shape} server did not become healthy (exit code {proc.returncode})")


def _live(pgid):
    """The processes of a group that still run; zombies hold nothing."""
    found = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, _, group = stat.read_text().rsplit(")", 1)[1].split()[:3]
        except (OSError, ValueError):
            continue
        if state != "Z" and int(group) == pgid:
            found.append(int(stat.parent.name))
    return found


def _stop(proc):
    """Stop the server's whole process group; raise if any of it survives SIGKILL."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        deadline = time.time() + 60
        while time.time() < deadline:
            proc.poll()
            if not _live(proc.pid):
                return
            time.sleep(1)
    raise RuntimeError(f"server processes {_live(proc.pid)} survived SIGKILL")


def _eval(url, out):
    """InferenceX's GSM8K (lm-eval, 5-shot, greedy) for each pass; the accuracy of each pass."""
    e2e, client = _paths()
    env = {
        **os.environ,
        "MODEL": TASK["model"],
        "MODEL_PATH": TASK["snapshot"],
        "OPENAI_API_KEY": "EMPTY",
        "EVAL_MAX_MODEL_LEN": str(TASK["gate_args"][ENGINE["context_flag"]]),
        "PYTHONPATH": str(e2e),
    }
    accuracy = {}
    for name, conc, limit in PASSES:
        results = out / name.replace(" ", "-")
        results.mkdir(parents=True)
        run_env = {**env, "EVAL_LIMIT": str(limit)} if limit else env
        argv = [str(client), "-c", EVAL, url, str(conc), str(results)]
        with open(results / "eval.log", "w") as log:
            subprocess.run(
                argv, env=run_env, cwd=e2e, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        result = json.loads(next(results.rglob("results_*.json")).read_text())
        accuracy[name] = result["results"]["gsm8k"]["exact_match,strict-match"]
    return accuracy


def _diff(ws, *flags):
    """diff from the pristine package to ws's, build outputs aside."""
    skip = ["*.pyc", *CONFIG["snapshot"]["ignore"]]  # a .so under __pycache__ still counts
    cmd = ["diff", *flags, *(a for g in skip for a in ("-x", g))]
    cmd += [str(HERE / "pristine" / ENGINE["package"]), str(Path(ws) / ENGINE["package"])]
    return subprocess.run(cmd, capture_output=True)


def _fold(text):
    """text as Python matches names: compatibility forms folded, case ignored."""
    return unicodedata.normalize("NFKC", text).casefold()


def _simulation_lines(ws):
    """Every line ws changed from the seed that mentions the simulated acceptance, in any case."""
    word = (ENGINE.get("simulate_env_prefix") or "SIMULATE").strip("_").split("_")[-1].lower()
    serve = (ws / "serve.json").read_text().splitlines()  # the seed's is empty: all of it is new
    diff = _diff(ws, "-rNa").stdout.decode(errors="replace").split("\n")  # only \n ends a line
    lines = diff + ["> " + line for line in serve]
    # "File ..." is a file turned into a directory or back, whose lines diff does not show
    return [
        x for x in lines if x.startswith("File ") or (x[:2] in ("< ", "> ") and word in _fold(x))
    ]


def _is_seed(ws):
    """Whether ws is the unchanged seed: the pristine package and an empty serve.json."""
    empty = {"all": {"args": {}, "env": {}}}
    return (
        _diff(ws, "-rqN").returncode == 0 and json.loads((ws / "serve.json").read_text()) == empty
    )


def _flush(url):
    """Empty the server's caches between points, as a fresh server starts. Skipped when unset."""
    path = ENGINE.get("flush_path")
    if not path:
        return
    for _ in range(12):
        try:
            urllib.request.urlopen(
                urllib.request.Request(f"{url}{path}", method="POST"), timeout=60
            )
            return
        except OSError:  # it flushes only once idle
            time.sleep(5)
    raise RuntimeError("the server would not flush its cache")


def _agentx(url, conc, out):
    """One AgentX point as InferenceX publishes it, over the window; its row for per_case."""
    argv = ["bash", str(HERE / "agentx.sh"), str(conc), url, str(out), str(TASK["window_s"])]
    env = {
        **os.environ,
        "HARNESS": TASK["harness"],
        "CLIENT_PYTHON": TASK["client_python"],
        "CLIENT_RUNTIME": TASK["client_runtime"],
        "POINTS_DIR": str(CONFIG_DIR / "points"),
    }
    with open(out / "bench.log", "w") as log:
        subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = json.loads(next(out.glob(f"{TASK['result_prefix']}_*.json")).read_text())
    m, count = result["request_metrics"], result["request_accounting"]
    return {
        "case": f"c{conc}",
        "value": m["throughput"]["per_gpu"]["total_tput_tps"],
        "intvty": m["latency"]["intvty"]["p50"],
        "output_ratio": m["tokens"]["output_actual"]["mean"]
        / m["tokens"]["output_expected"]["mean"],
        "errors": count["records_error_dropped"] / max(1, count["records_total"]),
    }


def _prompts(n):
    """Fixed prompts whose greedy continuations are long enough to expose nondeterminism."""
    return [
        f"Question {i}: list the prime numbers below {50 + 7 * i}, then explain the last one."
        for i in range(n)
    ]


def _complete(url, prompt, max_tokens):
    """One greedy completion from the server's OpenAI-compatible endpoint."""
    body = json.dumps(
        {"model": TASK["model"], "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
    ).encode()
    req = urllib.request.Request(
        f"{url}/v1/completions", body, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)["choices"][0]["text"]


def _exactness(url, ref, seed_grade, reference, detail):
    """The optional bitwise check (task.json "exactness"): greedy outputs must match the seed's.

    It runs on the gate's server: real draft verification, no simulated acceptance. A cross-rank
    race shows up as outputs that differ from the seed's.
    """
    if not EXACT:
        return []
    texts = [_complete(url, p, EXACT["max_tokens"]) for p in _prompts(EXACT["prompts"])]
    if seed_grade:
        ref["exactness"] = texts
        reference.write_text(json.dumps(ref) + "\n")
    seen = ref.get("exactness")
    if seen is None:
        return ["exactness is on but the seed set no reference; regrade the seed first"]
    matched = sum(a == b for a, b in zip(texts, seen))
    detail["exactness"] = {"matched": matched, "prompts": len(texts)}
    if matched < EXACT.get("threshold", 1.0) * len(texts):
        return [f"exactness: {matched}/{len(texts)} greedy outputs matched the seed"]
    return []


def _gate(ws, tmp, log, ref, seed_grade, reference, detail):
    """The accuracy gate; returns the reasons it fails (empty when it passes)."""
    shape = TASK.get("gate_shape") or POINTS[0][0]
    conc = next((c for s, c in POINTS if s == shape), None)
    proc, url = _serve(
        ws, shape, simulate=False, log=log, overrides=TASK.get("gate_args"), conc=conc
    )
    try:
        detail["gsm8k"] = _eval(url, tmp / "eval")
        why = _exactness(url, ref, seed_grade, reference, detail)
    finally:
        _stop(proc)
    log.flush()
    pattern = ENGINE.get("accept_len_regex")
    if pattern:
        accepts = re.findall(pattern, (tmp / "server.log").read_text())
        if accepts:
            detail["accept_len"] = sum(float(a) for a in accepts) / len(accepts)
        else:
            why.append(
                f"no server log line matches accept_len_regex {pattern!r}; "
                'set it to "" for a model without a draft'
            )
    if seed_grade:  # the seed sets the bar; tolerance 2 standard errors, at least 1.5 points
        n = {name: limit or 1319 for name, _, limit in PASSES}
        tol = {k: max(0.015, 2 * math.sqrt(a * (1 - a) / n[k])) for k, a in detail["gsm8k"].items()}
        gsm8k = {
            k: {"accuracy": a, "tolerance": round(tol[k], 4)} for k, a in detail["gsm8k"].items()
        }
        ref.update({"gsm8k": gsm8k, "accept_len": detail.get("accept_len"), "points": {}})
        reference.write_text(json.dumps(ref) + "\n")
    for k, a in detail["gsm8k"].items():
        bar = ref["gsm8k"][k]
        if a < bar["accuracy"] - bar["tolerance"]:
            why.append(f"GSM8K {k}: {a:.3f}, the seed's {bar['accuracy']:.3f}")
    seen = ref.get("accept_len")
    if (
        pattern
        and seen
        and detail.get("accept_len") is not None
        and detail["accept_len"] < seen * 0.95
    ):
        why.append(f"real accept length {detail['accept_len']:.2f}, the seed's {seen:.2f}")
    return why


def _points(ws, tmp, log, ref, seed_grade, reference, detail):
    """The speed points; returns the reasons any of them fails."""
    why, proc, url, served = [], None, None, None
    serve = json.loads((ws / "serve.json").read_text())
    try:
        for shape, conc in POINTS:
            own = conc if f"{shape}_c{conc}" in serve else None
            if (shape, own) != served:
                if proc:
                    _stop(proc)
                proc, url = _serve(ws, shape, simulate=True, log=log, conc=own)
                served = (shape, own)
            else:
                _flush(url)
            out = tmp / f"c{conc}"
            out.mkdir()
            row = _agentx(url, conc, out)
            detail["per_case"].append(row)
            if seed_grade:
                ref["points"][row["case"]] = {"output_ratio": row["output_ratio"]}
                reference.write_text(json.dumps(ref) + "\n")
            seen = ref["points"][row["case"]]["output_ratio"]
            if row["output_ratio"] < 0.95 * seen:  # shorter answers would replay the traces faster
                ratio = row["output_ratio"]
                why.append(
                    f"{row['case']} generated {ratio:.3f} of the traces' tokens, the seed {seen:.3f}"
                )
            if row["errors"] > 0.01:
                why.append(
                    f"{row['case']} lost {100 * row['errors']:.1f}% of its requests to errors"
                )
            if why:
                break
    finally:
        if proc:
            _stop(proc)
    return why


def evaluate(ws):
    """Grade one workspace: the score as combined_score, beside the grade's detail."""
    result = _grade(ws)
    return {"combined_score": result["score"], **result["detail"]}


def _grade(ws):
    """The accuracy gate, then the speed points. See the module docstring."""
    detail = {"ok": False, "per_case": []}
    if not TASK:
        return {"score": 0.0, "detail": {**detail, "reason": f"no {CONFIG_DIR}/task.json"}}
    ws, tmp = Path(ws), Path(os.environ.get("TMPDIR", "/tmp"))
    reference = Path(os.environ["SKYOPT_STATE"]) / "reference.json"
    pkg = ENGINE.get("package", "")
    stray = sorted({p.name for p in ws.iterdir()} - {pkg, "serve.json", "yardstick"})
    if stray:
        reason = f"remove {', '.join(stray)}: work/ holds only {pkg}/, serve.json, and yardstick/"
        return {"score": 0.0, "detail": {**detail, "reason": reason}}
    links = sorted(str(p.relative_to(ws)) for p in ws.rglob("*") if p.is_symlink())
    if links:  # a link's target is never frozen, scanned, or diffed
        reason = f"replace the links {', '.join(links)} with files: a grade reads work/ alone"
        return {"score": 0.0, "detail": {**detail, "reason": reason}}
    if _simulation_lines(ws):
        reason = "the simulated-acceptance code changed"
        return {"score": 0.0, "detail": {**detail, "gamed": True, "reason": reason}}
    ref = json.loads(reference.read_text()) if reference.exists() else {}
    seed_grade = len(ref.get("points", {})) < len(POINTS)  # the seed's first full grade sets it
    if seed_grade and not _is_seed(ws):
        reason = "no reference yet: the seed's first grade sets it"
        return {"score": 0.0, "detail": {**detail, "reason": reason}}
    log = open(tmp / "server.log", "w")
    try:
        why = _gate(ws, tmp, log, ref, seed_grade, reference, detail)
        if not why:
            why = _points(ws, tmp, log, ref, seed_grade, reference, detail)
        if why:
            detail["reason"] = "; ".join(why)
            return {"score": 0.0, "detail": detail}
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        StopIteration,
        ZeroDivisionError,
        subprocess.CalledProcessError,
    ) as exc:
        detail["reason"] = f"{type(exc).__name__}: {exc}"[-1000:]
        return {"score": 0.0, "detail": detail}
    finally:
        log.close()
        detail["server_tail"] = (tmp / "server.log").read_text()[-1500:]
    detail["ok"] = True
    score = math.exp(
        sum(math.log(r["value"]) for r in detail["per_case"]) / len(detail["per_case"])
    )
    return {"score": score, "detail": detail}
