"""lease.py [--timeout S] <run> <D> -- <command>: run a command on shared devices, holding locks."""

from __future__ import annotations

import argparse
import contextlib
import os
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .core import devices, ledger, task
from .core.proc import MARK, alive, end, exit_on_signal, pinned


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("device", help="the device id(s) from run.json the command uses, e.g. 3 or 0,1")
    ap.add_argument(
        "--timeout", type=float, help="seconds before it is stopped (default: a grade's)"
    )
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        raise SystemExit("error: name the command after --")
    run = Path(a.run).resolve()
    meta = ledger.load_run(run)
    env, cpus = devices.pin(meta["devices"], a.device)  # refuses an unknown device
    timeout = task.config(Path(meta["task"]))["timeout"] if a.timeout is None else a.timeout
    if timeout <= 0:
        raise SystemExit("error: --timeout takes a positive number of seconds")
    exit_on_signal()
    mark = uuid.uuid4().hex
    for old in (run / "trusted").glob("lease-*.json"):  # left by leases that were killed
        pid = ledger.read_json(old).get("pid")
        if not pid or not alive(pid):
            old.unlink(missing_ok=True)
    record = run / "trusted" / f"lease-{os.getpid()}.json"
    with ledger.device_locks(run, meta, a.device):  # a grade on these devices waits for it
        with pinned(cpus):
            child_env = {**os.environ, **env, MARK: mark, ledger.LEASE: str(run)}
            try:
                p = subprocess.Popen(command, env=child_env, start_new_session=True)
            except OSError as e:
                raise SystemExit(f"error: cannot run {command[0]}: {e.strerror}") from None
        try:
            held = {"pid": os.getpid(), "device": a.device, "since": time.time()}
            held["command"] = shlex.join(command)[:200]
            ledger.write_json(record, held)  # status.py and finalize.py list it
            rc = p.wait(timeout)
            raise SystemExit(128 - rc if rc < 0 else rc)  # killed by signal N: 128 + N, as a shell
        except subprocess.TimeoutExpired:
            print(f"lease: stopped after {timeout:.0f}s (--timeout)", file=sys.stderr)
            raise SystemExit(124) from None
        finally:  # nothing it started outlives the lock, even what left its group
            end(p.pid, mark)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(10)
            record.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
