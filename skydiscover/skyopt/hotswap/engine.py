"""Run one persistent vLLM or SGLang engine, and swap candidates into it to measure each."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import shutil
import signal
import sys
import threading
import time
import urllib.error
from pathlib import Path

from . import aiter_swap, bench, candidates, jobqueue, kernels, launch, verdict
from .swap import IDLE_S, RPC_S

STATUS_S = 30  # a rank that does not say what it runs in this long is hung: restart at once
SEED_TTL_S = 600  # a seed reading this recent, by the same engine on the same workload, is reused


def submit(
    state: Path, candidate: Path, workload: Path, rounds: int = 1, trace: bool = False
) -> dict:
    """Measure the candidate against the seed on the live engine; return the results.jsonl row."""
    info = launch.read_info(state)
    if not info:
        raise SystemExit(f"no engine serves from {state}: run start first")
    row: dict = {"candidate": str(candidate), "at": time.time(), "rounds": [], "swaps": []}
    t0 = time.perf_counter()
    snapshot: Path | None = None
    builds: dict = {}
    failed: BaseException | None = None
    try:  # before the lock: later edits never reach it, and aiter builds overlap other submits
        snapshot = candidates.snapshot(state, info["opts"], Path(candidate))
        builds = candidates.build(state, info["opts"], snapshot, row)
    except SystemExit as e:  # aiter_swap.build exits when a build fails
        failed = RuntimeError(str(e))
    except Exception as e:
        failed = e
    try:
        with jobqueue.locked(state, candidate) as wait_s, _Signals() as signals:
            row["wait_s"], held = round(wait_s, 1), time.perf_counter()
            engine = _Held(state, _serving(state), row)
            hung = False  # the ranks did not report what they run: restart, try no revert
            try:
                signals.raising = True
                if signals.got:  # a signal that came after the lock, before the measuring
                    raise Interrupted(signal.Signals(signals.got[0]).name)
                engine.recover()
                if failed is not None:
                    raise failed
                assert snapshot is not None  # set, since nothing failed
                call = candidates.freeze(state, engine.info["opts"], snapshot, row, builds)
                _measure(engine, Path(workload), call, rounds, trace)
            except (Exception, Interrupted) as e:  # Interrupted is no Exception: none swallows it
                signals.raising = False  # from here on a signal waits until the row is written
                row["error"] = f"{type(e).__name__}: {e}"
                hung = isinstance(e, Hung)
            signals.raising = False
            unstarted = engine.release(hung)
            row["engine_s"] = round(time.perf_counter() - held, 1)
            row["total_s"] = round(time.perf_counter() - t0, 1)
            row.update(verdict.reading(row))
            with open(state / "results.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
    finally:  # a directory's snapshot: the overlay freeze made keeps what changed
        if snapshot is not None and snapshot.is_dir():
            shutil.rmtree(snapshot, ignore_errors=True)
    if unstarted is not None:
        raise unstarted
    if signals.got:
        raise SystemExit(128 + signals.got[0])
    return row


def _serving(state: Path) -> dict:
    """engine.json of the engine a submit now holds, which must serve and take swaps."""
    info = launch.read_info(state)
    if not info or not launch.healthy(info["url"]):
        raise SystemExit(f"no engine serves from {state}: run start first")
    if info["opts"]["role"] != "persistent":
        raise SystemExit(f"{state} runs an engine that takes no swaps")
    return info


class _Held:
    """The engine a submit holds, and what every rank runs: seed, candidate, or None if unsure."""

    def __init__(self, state: Path, info: dict, row: dict):
        self.state, self.info, self.row = state, info, row
        self.url = info["url"]
        self.live: str | None = None

    def swap(self, arm: str, call: tuple[str, ...]) -> None:
        """Make every rank run `arm` by `call`, a hotswap method and its arguments."""
        if arm != self.live:
            with _idle(self.info):
                self.live = None
                self.row["swaps"].append(_swap(self.url, *call))
            self.live = arm

    def recover(self) -> None:
        """Put every rank back on the seed if a submit before left a candidate's changes."""
        self.live = _settle(self.info)
        if self.live != "seed":
            with _idle(self.info):
                self.row["swaps"].append(_swap(self.url, "hotswap_revert"))
            if _settle(self.info) != "seed":
                raise RuntimeError("the ranks still hold a candidate's changes after a revert")
            self.live, self.row["recovered"] = "seed", True

    def release(self, hung: bool) -> BaseException | None:
        """Leave the engine on the seed, by a revert or a restart; return a restart's failure."""
        healthy = launch.healthy(self.url)
        seed_crashed = not healthy and self.live == "seed"  # the engine's own fault
        if self.live != "seed" and healthy and not hung:
            try:
                with _idle(self.info):
                    self.row["swaps"].append(_swap(self.url, "hotswap_revert"))
                self.live = "seed" if _settle(self.info) == "seed" else None
            except Exception as e:
                self.row.setdefault("error", f"{type(e).__name__}: {e}")
        if self.live == "seed" and healthy:
            return None
        return self._restart(not healthy, seed_crashed)

    def _restart(self, crashed: bool, seed_crashed: bool) -> BaseException | None:
        if (launch.read_info(self.state) or {}).get("stopped"):  # engine.py stop ran meanwhile
            self.row.update(restarted=False, stopped=True)
            return None
        self.row.update(crash=crashed, restarted=True)
        opts = self.info["opts"]
        if seed_crashed and launch.full_graphs(opts):
            # the seed's own prefill faulted under full graphs, which the start probe let
            # through: once the KV cache holds other requests' blocks, some backends do
            opts = {**opts, "decode_graphs": True}
            self.row["decode_graphs_from_now"] = True
        try:
            launch.stop(self.state)
            launch.start(self.state, opts)
        except (Exception, SystemExit) as e:  # the row still says what happened
            self.row.update(restarted=False, restart_error=f"{type(e).__name__}: {e}"[-400:])
            return e
        return None


def _measure(
    engine: _Held, workload: Path, call: tuple[str, ...], rounds: int, trace: bool
) -> None:
    """Read the seed and the candidate in turns into the row, with the candidate's reports."""
    state, info, row = engine.state, engine.info, engine.row
    w = bench.Workload(workload, engine.url)
    row.update(min_match=w.min_match, max_nll_change=w.max_nll_change)
    row["max_decode_change"] = w.max_decode_change
    warm_up(state, info, workload, w)
    tracing = trace or bool(info["opts"]["layers"])
    seed_probe = _seed_kernels(state, info, workload, w) if tracing else None
    cached = _cached_seed(state, info, workload) if rounds == 1 else None
    readings = [("seed", cached)] if cached else []
    row["seed_cached"] = cached is not None
    arms = verdict.arms(rounds, cached is not None)
    while arms:
        arm = arms.pop(0)
        engine.swap(arm, call if arm == "candidate" else ("hotswap_revert",))
        readings.append((arm, bench.measure(w)))
        if arm == "candidate" and "ran" not in row:
            _reports(engine.url, w, row, seed_probe)
        if rounds == 1 and not arms and not row.get("rebracketed") and verdict.drift(readings):
            arms, row["rebracketed"] = ["candidate", "seed"], True
    row["rounds"] = verdict.pairs(readings, rounds)
    if rounds == 1:
        cache_seed(state, info, workload, readings[-1][1])


def _reports(url: str, w: bench.Workload, row: dict, seed_probe: dict | None) -> None:
    """After the candidate's first reading: which of its functions ran, and its kernels."""
    modules = row.get("aiter", {}).get("modules")
    if modules or seed_probe is not None:
        probe = _kernels(url, w)
        if modules:
            row["launches"] = aiter_swap.launches(probe, modules)
        if seed_probe is not None:
            row["trace"] = kernels.compare(seed_probe, probe)
    row["ran"] = _python_reach(url)


def warm_up(state: Path, info: dict, workload: Path, w: bench.Workload) -> None:
    """One untimed pass of the seed per engine and workload, before a submit's readings."""
    # the first long prompts after a start can run slow, which would favor the candidate
    mark = _mark(info, workload)
    if _cached(state / "warm.json", mark) is None:
        bench.measure(w)
        launch.write_json(state / "warm.json", {"mark": mark})


def _mark(info: dict, workload: Path) -> dict:
    """Which engine process measured which workload."""
    path = Path(workload)
    text = path.read_bytes() if path.is_file() else str(path).encode()
    return {"pid": info["pid"], "workload": hashlib.sha1(text).hexdigest()}


def _cached_seed(state: Path, info: dict, workload: Path) -> dict | None:
    """The seed's last reading, if this engine took it on this workload within SEED_TTL_S."""
    cached = _cached(state / "seed.json", _mark(info, workload))
    if cached is None or time.time() - cached.get("at", 0) >= SEED_TTL_S:
        return None
    return cached["reading"]


def cache_seed(state: Path, info: dict, workload: Path, reading: dict) -> None:
    """Keep the seed's reading for the next submit's bracket to open with."""
    record = {"mark": _mark(info, workload), "at": time.time(), "reading": reading}
    launch.write_json(state / "seed.json", record)


def _swap(url: str, method: str, *args: str) -> dict:
    """Swap on every rank; return rank 0's result once every rank runs `args[0]` (or the seed)."""
    results = _rpc(url, method, *args)
    want = args[0] if args else None
    if not results or any(not isinstance(r, dict) or r.get("live", "") != want for r in results):
        raise RuntimeError(f"{method}: not every rank runs {want or 'the seed'}: {results}")
    return results[0]


class Interrupted(BaseException):
    """A signal that reached a submit while it measured: no `except Exception` swallows it."""


class Hung(RuntimeError):
    """The ranks did not say what they run within STATUS_S."""


class _Signals:
    """Record a submit's SIGTERM, SIGINT and SIGHUP, and while `raising` raise the first."""

    SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)

    def __init__(self) -> None:
        self.got: list[int] = []
        self.raising = False
        self.old: dict = {}

    def __enter__(self) -> _Signals:
        if threading.current_thread() is threading.main_thread():
            # a submit run under nohup ignores SIGHUP, and goes on ignoring it
            mine = [s for s in self.SIGNALS if signal.getsignal(s) != signal.SIG_IGN]
            self.old = {s: signal.signal(s, self._handle) for s in mine}
        return self

    def __exit__(self, *exc) -> None:
        for s, handler in self.old.items():
            signal.signal(s, handler)

    def _handle(self, signum: int, frame) -> None:
        self.got.append(signum)
        if self.raising and len(self.got) == 1:
            raise Interrupted(signal.Signals(signum).name)


def _settle(info: dict) -> str | None:
    """What every rank runs as a submit starts: "seed", else None; Hung if none answers."""
    # a submit killed mid-swap (SIGKILL runs no handler) leaves its candidate live, vLLM paused
    if info["opts"]["engine"] != "sglang":
        with contextlib.suppress(OSError):
            bench.post(f"{info['url']}/resume", timeout=STATUS_S)
    try:
        ranks = _rpc(info["url"], "hotswap_status", timeout=STATUS_S)
    except (OSError, RuntimeError) as e:  # urllib's timeouts; vLLM's own timeout is an HTTP 500
        raise Hung(f"hotswap_status: the ranks did not answer ({e})") from None
    return "seed" if ranks and all(_on_seed(r) for r in ranks) else None


def _on_seed(rank) -> bool:
    """Whether a rank runs the seed, with no patch or source change that a failed revert left."""
    if not isinstance(rank, dict) or rank.get("live") is not None:
        return False
    return not rank.get("patches") and not sum((rank.get("tree_changes") or {}).values())


@contextlib.contextmanager
def _idle(info: dict):
    """Hold the engine idle until the block ends, so no request runs on two candidates."""
    # vLLM's workers cannot see its scheduler, so it is paused from the API server; an
    # SGLang swap waits on its own schedulers (sglang_server.py)
    if info["opts"]["engine"] == "sglang":
        yield
        return
    try:
        try:
            bench.post(f"{info['url']}/pause?mode=wait", timeout=IDLE_S)
        except TimeoutError:
            raise RuntimeError(f"requests still ran after {IDLE_S} s: no swap") from None
        yield
    finally:
        with contextlib.suppress(OSError):  # a crashed engine: the caller restarts it
            bench.post(f"{info['url']}/resume")


def _rpc(url: str, method: str, *args, timeout: float = RPC_S) -> list:
    body = {"method": method, "args": list(args), "timeout": timeout}
    try:
        return bench.post(f"{url}/collective_rpc", body, timeout=timeout + 30)["results"]
    except urllib.error.HTTPError as e:  # the server's own message says why, e.g. a cold-only edit
        raise RuntimeError(f"{method}: {e.read().decode(errors='replace')[-600:]}") from None


def _kernels(url: str, w: bench.Workload) -> dict:
    """Each kernel's launches and GPU time, over every rank, in a short probe of every case."""
    t0 = time.perf_counter()
    try:
        bench.warm(w)
        _rpc(url, "hotswap_trace_start")
        try:
            bench.probe(w)
        finally:
            results = _rpc(url, "hotswap_trace_stop")
    except Exception as e:  # a reading beside the measurement, never its verdict
        return {"error": f"{type(e).__name__}: {e}"}
    table = kernels.merge(r["kernels"] for r in results)
    return {"kernels": table, "seconds": round(time.perf_counter() - t0, 1)}


def _seed_kernels(state: Path, info: dict, workload: Path, w: bench.Workload) -> dict:
    """The seed's _kernels on this engine and workload: traced before, or now."""
    path, mark = state / "seed_kernels.json", _mark(info, workload)
    if (cached := _cached(path, mark)) is not None:
        return {**cached["probe"], "cached": True}
    probe = _kernels(info["url"], w)
    if "kernels" in probe:
        launch.write_json(path, {"mark": mark, "probe": probe})
    return probe


def _python_reach(url: str) -> dict:
    """Which of the edit's functions ran on any rank since its swap (reach.py)."""
    try:
        results = _rpc(url, "hotswap_python_reach")
        ran = sorted({name for r in results for name in r["ran"]})
        never = sorted({name for r in results for name in r["never"]} - set(ran))
        out = {"watched": max(r["watched"] for r in results), "ran": ran, "never": never}
        out["values"] = sorted({name for r in results for name in r.get("values", [])})
        out["files"] = sorted({rel for r in results for rel in r.get("files", [])})
        out["monitoring"] = all(r.get("monitoring", True) for r in results)
        return out
    except Exception as e:  # a reading beside the measurement, never its verdict
        return {"error": f"{type(e).__name__}: {e}"}


def _cached(path: Path, mark: dict) -> dict | None:
    """The record at `path` if `mark` made it; None when it is missing, half written or stale."""
    try:
        record = json.loads(path.read_text())
        return record if record["mark"] == mark else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("start")
    p.add_argument("state", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--layers", type=int, default=0, help="load only the first N layers")
    p.add_argument("--compile", action="store_true", help="keep vLLM's torch.compile defaults")
    p.add_argument("--startup-patch", help="a candidate applied before the model is built")
    p.add_argument("--tree", help="a root holding the engine package to import, the seed of edits")
    p.add_argument("--engine", choices=tuple(launch.NAMES), default="vllm")
    p.add_argument("--plain", action="store_true", help="a production engine that takes no swaps")
    p.add_argument("--capture-for", type=Path, help="a workload: capture graphs for its sizes only")
    p = sub.add_parser("submit")
    p.add_argument("state", type=Path)
    p.add_argument(
        "candidate",
        type=Path,
        help="a PATCHES file (- reads it from stdin), or an edited copy of the --tree directory",
    )
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=1, help="1 brackets; 2 or more run ABBA rounds")
    p.add_argument("--trace", action="store_true", help="a kernel report, as a fast engine gives")
    p = sub.add_parser("status")
    p.add_argument("state", type=Path)
    p.add_argument("--brief", action="store_true", help="one line: the queue and job times")
    sub.add_parser("stop").add_argument("state", type=Path)
    return ap


def _print_submit(row: dict) -> None:
    """A submit's yardstick reading on stdout, its details as one JSON line on stderr."""
    for line in verdict.reach_lines(row) + (kernels.lines(row["trace"]) if "trace" in row else []):
        print(line)
    for warning in row.get("warnings", []):
        print(f"warning: {warning}")
    for why in row.get("refused", []):
        print(f"refused: {why}")
    if row.get("error"):
        print(f"error: {row['error']}")
    for name, value in row["ratios"].items():
        print(f"case={name} value={value:.4f}")
    print(f"score={row['score']:.4f} ok={'true' if row['ok'] else 'false'}")
    keys: tuple[str, ...] = ("spread", "latency", "gate_match", "decode_change", "nll_change")
    keys += ("error", "crash", "restarted", "restart_error", "recovered")
    keys += ("wait_s", "engine_s", "total_s", "aiter", "launches", "ran")
    summary = {k: row[k] for k in keys if k in row}
    print(json.dumps({**summary, "swaps": row["swaps"]}), file=sys.stderr)


def _print_status(state: Path, brief: bool) -> None:
    """The engine's status as one JSON line, or with --brief one line about its queue."""
    info = launch.read_info(state)
    serving = info is not None and launch.healthy(info["url"])
    if brief:  # no RPC: a rank answers only between a swap's steps
        print(jobqueue.line(jobqueue.status(state)) if serving else f"not serving ({state})")
        return
    if not info:
        raise SystemExit(f"no engine.json in {state}")
    swaps = serving and info["opts"]["role"] == "persistent"
    out = {k: info.get(k) for k in ("url", "pid", "ready_s", "opts")}
    out["serving"] = serving
    out["workers"] = _rpc(info["url"], "hotswap_status") if swaps else None
    print(json.dumps({**out, "queue": jobqueue.status(state)}))


def main() -> None:
    argv, server_args = launch.split_args(sys.argv[1:])
    a = _parser().parse_args(argv)
    a.state = a.state.resolve()  # the server resolves a frozen candidate's path from it
    if a.cmd == "start":
        if (info := launch.read_info(a.state)) and launch.running(info):
            where = f"pid {info['pid']}" if launch.here(info) else "in another container"
            raise SystemExit(f"an engine already runs from {a.state} ({where})")
        patch = str(Path(a.startup_patch).resolve()) if a.startup_patch else None
        opts = launch.options(
            a.model,
            a.engine,
            a.tree,
            server_args,
            role="serve" if a.plain else "persistent",
            layers=a.layers,
            compile=a.compile,
            startup_patch=patch,
            capture_for=a.capture_for,
        )
        info = launch.start(a.state, opts)
        print(f"serving {info['url']} after {info['ready_s']} s (pid {info['pid']})")
    elif a.cmd == "submit":
        _print_submit(submit(a.state, a.candidate, a.workload, a.rounds, a.trace))
    elif a.cmd == "status":
        _print_status(a.state, a.brief)
    else:
        launch.stop(a.state)


if __name__ == "__main__":
    main()
