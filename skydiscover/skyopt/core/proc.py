"""Child processes: run one pinned in its own session, then kill all it started, even daemons."""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import IO, Iterator

LIVE: set[int] = set()  # child process groups this process is running
STOP = threading.Event()  # set once this process was told to exit
MARK = "SKYOPT_CHILD"  # every process a child starts inherits it: the reap finds strays by it
SCRATCH = "skyopt-child-"  # a child's own TMPDIR: <temp dir>/skyopt-child-<grader pid>-<random>
GRACE_S = 10  # a server's own SIGTERM cleanup (shared memory, sockets, lock files) before SIGKILL


def stop(signum: int, _frame) -> None:
    """On SIGTERM or SIGHUP: kill every running child, then exit so each copy is removed."""
    STOP.set()
    for pid in list(LIVE):
        with contextlib.suppress(OSError):
            os.killpg(pid, signal.SIGKILL)
    raise SystemExit(128 + signum)


def exit_on_signal() -> None:
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)


def alive(pid: int) -> bool:
    """Whether the process runs, even one this user may not signal."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def tail(f: IO[bytes], n: int) -> str:
    f.seek(max(0, f.seek(0, os.SEEK_END) - n))
    return f.read().decode(errors="replace")


@contextlib.contextmanager
def pinned(cpus) -> Iterator[None]:
    """Run the block on `cpus`, so every process it starts runs there too (no cpus: unpinned)."""
    if not cpus:
        yield
        return
    old = os.sched_getaffinity(0)
    os.sched_setaffinity(0, cpus)
    try:
        yield
    finally:
        os.sched_setaffinity(0, old)


def reap(mark: str, sig: int = signal.SIGKILL) -> int:
    """Send `sig` to every process that carries `mark`; how many there were."""
    want, n = f"{MARK}={mark}".encode(), 0
    for env in Path("/proc").glob("[0-9]*/environ"):
        with contextlib.suppress(OSError):
            if want in env.read_bytes().split(b"\0"):
                os.kill(int(env.parent.name), sig)
                n += 1
    return n


def end(pid: int, mark: str) -> None:
    """Stop all a child started, even what left its group: SIGTERM, then SIGKILL after GRACE_S."""
    try:
        os.killpg(pid, signal.SIGTERM)
        group = True
    except OSError:  # the group is gone: never signal its id again, which another may now hold
        group = False
    reap(mark, signal.SIGTERM)
    deadline = time.monotonic() + GRACE_S
    while reap(mark, 0) and time.monotonic() < deadline:
        time.sleep(0.2)
    if group:
        with contextlib.suppress(OSError):
            os.killpg(pid, signal.SIGKILL)
    reap(mark)


@contextlib.contextmanager
def scratch() -> Iterator[str]:
    """A child's own TMPDIR, removed with all it holds; first reaps those killed graders left."""
    for d in Path(tempfile.gettempdir()).glob(SCRATCH + "*"):
        pid = d.name[len(SCRATCH) :].partition("-")[0]
        if pid.isdigit() and not alive(int(pid)):
            shutil.rmtree(d, ignore_errors=True)
    tmp = tempfile.mkdtemp(prefix=f"{SCRATCH}{os.getpid()}-")
    try:
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@contextlib.contextmanager
def child(
    argv: list[str],
    cwd: Path,
    env: dict,
    cpus,
    timeout: float,
    stdin: bytes = b"",
    stderr: int = subprocess.STDOUT,
) -> Iterator[tuple[IO[bytes], int | None]]:
    """Run argv in a new session on `cpus`, then kill all it started: yield (output, exit code)."""
    mark = uuid.uuid4().hex
    if STOP.is_set():
        raise SystemExit(128 + signal.SIGTERM)
    # A file, not a pipe: a leftover child cannot stall it. Its own TMPDIR: a kill leaves no files.
    with tempfile.TemporaryFile() as out, scratch() as tmp:
        with pinned(cpus):
            p = subprocess.Popen(
                argv,
                cwd=str(cwd),
                env={**env, MARK: mark, "TMPDIR": tmp},
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=stderr,
                start_new_session=True,
            )
        LIVE.add(p.pid)
        rc = None  # stays None when it times out
        try:
            if STOP.is_set():
                raise SystemExit(128 + signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.communicate(stdin, timeout=timeout)
                rc = p.returncode
        finally:  # servers and daemons it started die with it
            end(p.pid, mark)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(10)
            LIVE.discard(p.pid)
        out.seek(0)
        yield out, rc
