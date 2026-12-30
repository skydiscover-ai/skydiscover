"""Start and stop a vLLM or SGLang engine: its command line, environment, and readiness."""

from __future__ import annotations

import contextlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from ..core.devices import free_port
from ..core.proc import MARK
from ..core.task import CREDENTIAL
from . import REPO, aiter_swap, bench, candidates, diffpatch
from .swap import LAYERS, STARTUP_PATCH

NAMES = {"vllm": "vLLM", "sglang": "SGLang"}
VLLM_EXT = "skydiscover.skyopt.hotswap.ext.HotSwap"
# Mode 0: no torch.compile. Full graphs for batches up to 2048 tokens, prefill too: an eager
# prefill is bound by kernel launches and reads noisier on a busy host, though each swap then has
# more graphs to capture again.
VLLM_GRAPHS = {"mode": 0, "cudagraph_mode": "FULL", "max_cudagraph_capture_size": 2048}
VLLM_DECODE_GRAPHS = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}  # where full graphs fault
SGLANG_SERVER = "skydiscover.skyopt.hotswap.sglang_server"
SGLANG_PLAIN = "sglang.launch_server"  # without the swap routes and schedulers
# Decode graphs for 1 to 64 requests: fewer shapes for each swap to capture again than the ones up
# to 512 that SGLang captures by default. Larger batches run eagerly.
SGLANG_GRAPHS = ["--cuda-graph-max-bs-decode", "64"]
# A shortened model leaves room for many times the KV cache, which raises SGLang's default
# max_running_requests to its cap, 4096; on ROCm, aiter's decode workspace grows with it and can
# outgrow the memory SGLang leaves free. 2048 is that default's floor.
SGLANG_FAST = ["--max-running-requests", "2048"]
PROBE_TOKENS = 2048
# The engine settings start records and a restart applies again: a submit's shell may lack them,
# and a restart in a grade's yardstick must not take that child's scratch TMPDIR.
ENGINE_ENV = tuple("SGLANG_ VLLM_ AITER_ HSA_ HIP_ NCCL_ RCCL_ TORCH_ HF_ TMPDIR".split())
PIN_VARS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
READY_S = 3600  # one cold start: weights, compile, autotune, graph capture
GRACE_S = 30  # the engine's own shutdown before SIGKILL


def start(state: Path, opts: dict) -> dict:
    """Start the engine `opts` describes and wait until it serves; return its engine.json."""
    state.mkdir(parents=True, exist_ok=True)
    if opts["role"] != "persistent" and (
        opts["layers"] or opts["startup_patch"] or not opts["compile"]
    ):
        raise SystemExit("a plain engine serves the whole model with torch.compile and no patch")
    aiter = candidates.aiter_checkout(opts["tree"])
    _replay(state, opts, aiter)
    port = free_port()
    cmd = _command(opts, port)
    env = _env(state, opts, aiter)
    t0 = time.time()
    with open(state / "engine.log", "ab") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=state,  # python -m imports from its cwd first: a submit runs in a workspace
            env=_child_env(opts, env),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=_no_core_dumps,
        )
    info: dict = {"pid": proc.pid, "url": f"http://127.0.0.1:{port}", "opts": opts, "env": env}
    info.update(cmd=cmd, started=t0, pidns=_pid_namespace())
    write_info(state, info)
    if (retry := _wait_ready(state, proc, info, port)) is not None:
        return start(state, {**opts, **retry})
    info["ready_s"] = round(time.time() - t0, 1)
    write_info(state, info)
    if full_graphs(opts) and not _prefill_survives(info):
        stop(state)
        print(
            f"{state}: a prefill crashed the engine under full CUDA graphs; restarting with "
            "decode graphs only",
            file=sys.stderr,
        )
        return start(state, {**opts, "decode_graphs": True})
    return info


def stop(state: Path) -> None:
    """Stop the engine's whole process group: SIGTERM, then SIGKILL after GRACE_S."""
    info = read_info(state)
    if not info:
        return
    if not here(info):  # its pid means another process in this container's namespace
        if healthy(info["url"]):
            raise SystemExit(f"{state}: another container runs the engine; stop it there")
        return
    write_info(state, {**info, "stopped": True})  # before any signal: no submit restarts it
    if info["pid"] <= 1 or not group_alive(info["pid"]):
        return
    for sig, wait_s in ((signal.SIGTERM, GRACE_S), (signal.SIGKILL, GRACE_S)):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(info["pid"], sig)
        deadline = time.time() + wait_s
        while group_alive(info["pid"]) and time.time() < deadline:
            time.sleep(0.5)
    with contextlib.suppress(ChildProcessError):  # reap it when this process started it
        os.waitpid(info["pid"], os.WNOHANG)


def options(
    model: str,
    engine: str = "vllm",
    tree=None,
    server_args=(),
    role: str = "persistent",
    layers: int = 0,
    compile: bool = False,
    startup_patch: str | None = None,
    capture_for=None,
) -> dict:
    """start's opts for `model`, with the caller's GPU pins and engine settings for restarts."""
    # role: "persistent" takes swaps; "grade" and "serve" run the engine as it ships, and a grade
    # keeps vLLM's development mode for bench.py's /reset_prefix_cache
    opts = {"model": model, "engine": engine, "role": role, "layers": layers}
    opts.update(compile=compile or role != "persistent", startup_patch=startup_patch)
    opts["tree"] = str(Path(tree).resolve()) if tree else None
    if capture_for:
        opts["capture"] = bench.capture_sizes(capture_for)
        opts["capture_from"] = str(Path(capture_for).resolve())
    opts["pin"] = {var: os.environ[var] for var in PIN_VARS if var in os.environ}
    opts["env"] = {
        k: v for k, v in os.environ.items() if k.startswith(ENGINE_ENV) and not CREDENTIAL.search(k)
    }
    return {**opts, "engine_args": list(server_args)}


def cold_reading(state: Path, opts: dict, workload: Path, probe: bool = False) -> dict:
    """A grade's reading of `workload` on a cold production engine; raises on failure."""
    production = {k: v for k, v in opts.items() if k not in ("capture", "capture_from")}
    production |= {"role": "grade", "compile": True, "layers": 0, "startup_patch": None}
    try:
        info = start(state, production)
        t0 = time.perf_counter()
        w = bench.Workload(workload, info["url"])
        reading = bench.measure(w)
        measure_s = round(time.perf_counter() - t0, 1)
        if probe:
            reading["contamination"] = bench.contamination(w)
        return {**reading, "ready_s": info["ready_s"], "measure_s": measure_s}
    finally:
        stop(state)


def pin(gpus: str) -> dict:
    """The variable that pins an engine to the GPUs `gpus` names: ROCR's on ROCm, else CUDA's."""
    var = "ROCR_VISIBLE_DEVICES" if Path("/dev/kfd").exists() else "CUDA_VISIBLE_DEVICES"
    return {var: gpus}


def split_args(argv: list[str]) -> tuple[list[str], list[str]]:
    """A command line's own arguments, and the server args after its `--`."""
    if "--" not in argv:
        return argv, []
    return argv[: argv.index("--")], argv[argv.index("--") + 1 :]


def read_info(state: Path) -> dict | None:
    """The engine.json of the engine `state` holds, if one was started."""
    path = state / "engine.json"
    return json.loads(path.read_text()) if path.exists() else None


def write_info(state: Path, info: dict) -> None:
    """Write the engine.json of the engine `state` holds."""
    write_json(state / "engine.json", info)


def write_json(path: Path, data) -> None:
    """Write `path` whole: a process killed mid-write leaves the old file, never half a new one."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(part, path)


def running(info: dict) -> bool:
    """Whether the engine engine.json describes still runs, here or in another container."""
    return group_alive(info["pid"]) if here(info) else healthy(info["url"])


def healthy(url: str) -> bool:
    """Whether a server answers /health at `url`."""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=10) as resp:
            return resp.status == 200
    except OSError:
        return False


def here(info: dict) -> bool:
    """Whether the engine was started in this container: only then is its pid ours to signal."""
    return info.get("pidns", _pid_namespace()) == _pid_namespace()


def group_alive(pgid: int) -> bool:
    """Whether a process of the group still runs, from /proc: a zombie still takes signals."""
    return bool(_members(pgid))


def full_graphs(opts: dict) -> bool:
    """Whether a persistent vLLM engine captures prefills in graphs too."""
    return opts["engine"] == "vllm" and not opts["compile"] and not opts.get("decode_graphs")


def _replay(state: Path, opts: dict, aiter: Path | None) -> None:
    """Put back the files a swap wrote into the trees and a crash kept it from reverting."""
    root = state / "aiter-root"
    trees = [Path(opts["tree"])] if opts["tree"] else []
    trees += [root] if aiter and root.is_dir() else []  # its journal of aiter's files
    for tree in trees:
        if restored := diffpatch.replay(tree):
            print(f"put back what a crashed swap wrote: {', '.join(restored)}", file=sys.stderr)


def _command(opts: dict, port: int) -> list[str]:
    """The engine's command line, serving on 127.0.0.1:`port`."""
    swaps, capture, args = opts["role"] == "persistent", opts.get("capture"), opts["engine_args"]
    where = ["--host", "127.0.0.1", "--port", str(port)]
    layers = json.dumps({"num_hidden_layers": opts["layers"]})
    if opts["engine"] == "sglang":
        server = SGLANG_SERVER if swaps else SGLANG_PLAIN
        cmd = [sys.executable, "-m", server, "--model-path", opts["model"], *where]
        cmd += ["--json-model-override-args", layers, *SGLANG_FAST] if opts["layers"] else []
        if opts["compile"]:
            return cmd + args  # SGLang's own graphs
        if capture and "--cuda-graph-config" not in args:
            # each phase's backend stays SGLang's default; prefill sizes are tokens, so the
            # workload's few replace the breakable prefill graphs' many
            sizes = {phase: {"bs": capture[phase]} for phase in ("decode", "prefill")}
            return cmd + ["--cuda-graph-config", json.dumps(sizes)] + args
        return cmd + SGLANG_GRAPHS + args
    cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", opts["model"], *where]
    cmd += ["--worker-extension-cls", VLLM_EXT] if swaps else []
    if not opts["compile"]:
        decode = opts.get("decode_graphs")
        graphs = VLLM_DECODE_GRAPHS if decode else VLLM_GRAPHS
        if capture:
            graphs = {**graphs, **_vllm_sizes(capture, not decode)}
        cmd += ["--compilation-config", json.dumps(graphs)]
    cmd += ["--hf-overrides", layers] if opts["layers"] else []
    return cmd + args


def _env(state: Path, opts: dict, aiter: Path | None) -> dict:
    """The variables start sets for the engine: import path, aiter modules, tier, startup patch."""
    roots = [aiter and str(state / "aiter-root"), opts["tree"], str(REPO)]
    roots.append(os.environ.get("PYTHONPATH"))
    env = {} if opts["role"] == "serve" else {"VLLM_SERVER_DEV_MODE": "1"}
    env["PYTHONPATH"] = os.pathsep.join(str(r) for r in roots if r)
    if aiter:
        env["AITER_JIT_DIR"] = str(state / "aiter-jit")
        _link_aiter(aiter, state / "aiter-root", state / "aiter-jit")
    if opts["layers"]:
        env[LAYERS] = str(opts["layers"])
    if opts["startup_patch"]:
        env[STARTUP_PATCH] = str(candidates.copy(state, opts["startup_patch"]))
        env["VLLM_DISABLE_COMPILE_CACHE"] = "1"  # never load a compile cached from other code
    return env


def _link_aiter(aiter: Path, root: Path, jit: Path) -> None:
    """Run the aiter checkout `aiter` from `root`, its modules in `jit` (aiter_swap.jit_dir)."""
    base = aiter_swap.default_base()
    aiter_swap.link_root(aiter, base, root)
    made = aiter_swap.jit_dir(aiter, base, jit)
    if made["edits"]:
        print(
            f"aiter: {len(made['edits'])} csrc files edited; aiter_swap's builds of "
            f"{sorted(made['built']) or 'none'} linked; aiter builds any of the "
            f"{len(made['absent'])} other modules they reach when an op first needs it",
            file=sys.stderr,
        )


def _child_env(opts: dict, env: dict) -> dict:
    """The engine's whole environment: the caller's, the recorded engine settings, and `env`."""
    child = {**os.environ, **opts["env"], **env}
    if opts["role"] != "grade":  # a restart in a grade's yardstick must outlive that child
        child.pop(MARK, None)
        if "TMPDIR" not in opts["env"]:
            child.pop("TMPDIR", None)
    if opts["role"] == "serve":  # no swap settings, even from the caller's environment
        for var in ("VLLM_SERVER_DEV_MODE", STARTUP_PATCH, LAYERS):
            child.pop(var, None)
    for var in PIN_VARS:  # a restart from a grading slot's shell must not move the engine there
        child.pop(var, None)
    return {**child, **opts["pin"]}


def _wait_ready(state: Path, proc: subprocess.Popen, info: dict, port: int) -> dict | None:
    """Wait until the engine serves on `port`; on a failure, stop it and return a retry, if any."""
    opts = info["opts"]
    name = NAMES[opts["engine"]]
    while proc.poll() is None:
        if healthy(info["url"]):
            if _listens(proc.pid, port):
                return None
            stop(state)
            if opts.get("port_retried"):
                raise SystemExit(f"{name}: another server answers on port {port}")
            print(f"{state}: another server answers on port {port}; restarting", file=sys.stderr)
            return {"port_retried": True}
        if time.time() - info["started"] > READY_S:
            stop(state)
            raise SystemExit(f"{name} did not serve within {READY_S} s: {state}/engine.log")
        time.sleep(2)
    stop(state)  # its children may still run
    if (retry := _retry(state, opts)) is not None:
        return retry
    raise SystemExit(f"{name} exited ({proc.returncode}) while starting: {state}/engine.log")


def _listens(pgid: int, port: int) -> bool:
    """Whether a process of the group holds a socket listening on `port`, from /proc."""
    sockets = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        with contextlib.suppress(OSError):
            for row in Path(table).read_text().splitlines()[1:]:
                fields = row.split()  # slot, local address, remote address, state, ..., inode
                if fields[3] == "0A" and int(fields[1].rsplit(":", 1)[1], 16) == port:
                    sockets.add(f"socket:[{fields[9]}]")
    if not sockets:
        return False
    for pid in _members(pgid):
        with contextlib.suppress(OSError):
            for fd in Path(f"/proc/{pid}/fd").iterdir():
                with contextlib.suppress(OSError):  # closed meanwhile
                    if os.readlink(fd) in sockets:
                        return True
    return False


def _members(pgid: int) -> list[str]:
    """The pids of the group's processes that are not zombies."""
    pids = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, _ppid, pgrp = stat.read_text().rsplit(")", 1)[1].split()[:3]
        except (OSError, ValueError):
            continue
        if int(pgrp) == pgid and state != "Z":
            pids.append(stat.parent.name)
    return pids


def _retry(state: Path, opts: dict) -> dict | None:
    """The change of opts that avoids the start failure engine.log ends with, if one does."""
    if _port_race(state) and not opts.get("port_retried"):
        print(f"{state}: SGLang raced itself for a port it derives; restarting", file=sys.stderr)
        return {"port_retried": True}
    if opts.get("capture") and _capture_failed(state):
        print(
            f"{state}: the engine failed to start with graphs for the workload's sizes only; "
            "restarting with its own sizes",
            file=sys.stderr,
        )
        return {"capture": None}
    return None


def _capture_failed(state: Path) -> bool:
    """Whether engine.log ends saying a graph capture failed, rather than anything else."""
    lines = _log_tail(state).lower().splitlines()[-200:]  # the end: what made it exit
    return any(
        "capture cuda graph failed" in line or "graph capture" in line and "error" in line
        for line in lines
    )


def _port_race(state: Path) -> bool:
    """Whether SGLang's attention-DP start found its own process on the port it derives."""
    tail = _log_tail(state)
    return "port_base at" in tail and "is not available in" in tail


def _log_tail(state: Path) -> str:
    with open(state / "engine.log", "rb") as log:
        log.seek(0, os.SEEK_END)
        log.seek(max(0, log.tell() - 200_000))
        return log.read().decode(errors="replace")


def _vllm_sizes(capture: dict, full: bool) -> dict:
    """vLLM's compilation-config keys that capture graphs for `capture`'s sizes only."""
    top = VLLM_GRAPHS["max_cudagraph_capture_size"]
    sizes = set(capture["decode"]) | (
        {t for t in capture["prefill"] if t <= top} if full else set()
    )
    return {"cudagraph_capture_sizes": sorted(sizes), "max_cudagraph_capture_size": max(sizes)}


def _prefill_survives(info: dict) -> bool:
    """Whether the engine survives a prefill of each length a graph was captured for."""
    # some attention backends fault under full graphs at some lengths only
    workload = info["opts"].get("capture_from")
    if workload and Path(workload).is_file():  # the workload itself, once: synthetic prompts
        try:  # of every captured length can run where the workload's own first reading faults
            bench.measure(bench.Workload(workload, info["url"]))
        except Exception:  # noqa: BLE001  a fault surfaces as any transport or HTTP error
            pass
        time.sleep(1)
        return healthy(info["url"])
    capture = info["opts"].get("capture")
    top = VLLM_GRAPHS["max_cudagraph_capture_size"]
    lengths = [t for t in capture["prefill"] if t <= top] if capture else [PROBE_TOKENS]
    for length in lengths:
        prompt = list(range(1000, 1000 + length))
        body = {"model": info["opts"]["model"], "prompt": prompt, "max_tokens": 1}
        try:
            bench.post(f"{info['url']}/v1/completions", body, timeout=600)
        except Exception:  # noqa: BLE001  a fault surfaces as any transport or HTTP error
            pass
        time.sleep(1)
        if not healthy(info["url"]):
            return False
    return True


def _no_core_dumps() -> None:
    """A GPU fault would dump the engine's memory, tens of GB, into its cwd, the state directory."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _pid_namespace() -> str:
    """This process's pid namespace: one per container, which a hostname is not."""
    return os.readlink("/proc/self/ns/pid")
