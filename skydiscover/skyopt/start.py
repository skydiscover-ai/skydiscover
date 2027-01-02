"""start.py [<task>] [--budget H] [--pool N] [--control 0|1] [--run DIR]: create or change a run."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

from . import finalize, grade
from .core import devices, ledger, snapshot, task
from .core.proc import exit_on_signal

BUDGET_H = 4.0
CPU_POOL = 3  # writers at once on a CPU machine, each on its own core set


def persist_seed(task_dir: Path, trusted: Path) -> None:
    dest, tmp = trusted / snapshot.SEED_TREE, trusted / f".{snapshot.SEED_TREE}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        task.seed(task_dir, tmp)
    except Exception as e:  # task code: one line, not a traceback
        raise SystemExit(f"error: the task's seed() failed: {e!r}") from None
    shutil.rmtree(dest, ignore_errors=True)  # left by a start that never finished
    os.replace(tmp, dest)


def link_home(run: Path, project: Path) -> None:
    """Link a run kept elsewhere into the project's .skydiscover/, where the guards find runs."""
    home = project / ".skydiscover"
    if run.parent != home.resolve():
        home.mkdir(exist_ok=True)
        link = home / f"{run.name}-{hashlib.sha1(str(run).encode()).hexdigest()[:8]}"
        if not os.path.lexists(link):
            link.symlink_to(run, target_is_directory=True)


def default_pool(devs: list[dict], control: int) -> int:
    combiner = devs[0]["vendor"] == "cpu"  # a CPU run keeps a core set free for a combiner
    return max(1, len(devs) - control - combiner)


def budget(meta: dict) -> str:
    deadline = time.strftime("%Y-%m-%d %H:%M", time.localtime(meta["deadline"]))
    control = "on" if meta["control"] else "off"
    return f"budget    {meta['budget_h']}h until {deadline}, pool {meta['pool']}, control {control}"


def crowded(meta: dict) -> str:
    """A warning when a CPU run has fewer core sets than its writers, control, and combiner."""
    sets, need = len(meta["devices"]), meta["pool"] + meta["control"] + 1
    if meta["devices"][0]["vendor"] != "cpu" or need <= sets:
        return ""
    return f"warning   {sets} core sets for {need} slots: agents will share cores; lower --pool"


def change(run: Path, hours: float | None, pool: int | None) -> None:
    meta = ledger.load_run(run)
    if hours is not None:
        meta.update(budget_h=hours, deadline=meta["start"] + hours * 3600)
    meta["pool"] = pool or meta["pool"]
    ledger.write_json(run / "run.json", meta)
    cfg, rs = task.config(Path(meta["task"])), ledger.rows(run)
    print(budget(meta))
    if warning := crowded(meta):
        print(warning)
    print(f"endgame   {finalize.endgame(run, meta, cfg, rs, time.time())[0]}")


def baseline(run: Path, task_dir: Path, a: argparse.Namespace) -> tuple[dict, dict, dict | None]:
    """(meta, the baseline's grade, its replicate or None): the seed tree graded on this machine."""
    trusted = run / "trusted"
    (run / "workers").mkdir(parents=True, exist_ok=True)
    trusted.mkdir(exist_ok=True)
    for stale in ("ledger.jsonl", "best.json"):  # left by a start that failed before run.json
        (trusted / stale).unlink(missing_ok=True)
    persist_seed(task_dir, trusted)
    ledger.write_json(trusted / "env.json", task.recordable_env())
    # On CPU, a core set per agent and one kept free for a combiner.
    devs = devices.discover((a.pool or CPU_POOL) + a.control + 1)
    hours = BUDGET_H if a.budget is None else a.budget
    meta: dict = {"task": str(task_dir), "slug": task_dir.name, "project": os.getcwd()}
    meta.update(budget_h=hours, pool=a.pool or default_pool(devs, a.control), control=a.control)
    meta["devices"] = devs
    meta["python"] = sys.executable  # the interpreter every script of the run runs under
    meta["package"] = str(Path(__file__).resolve().parent)  # the package grading the run; guarded
    meta["task_hash"] = snapshot.content_hash(task_dir)  # grades refuse to run once it changes
    seed_tree = trusted / snapshot.SEED_TREE
    first = devs[0]["id"] if devs[0]["vendor"] == "cpu" else None  # a core set, as fleet grades
    base = grade.grade_state(run, meta, ledger.BASELINE, seed_tree, device=first)
    if not base["ok"]:  # before run.json, so the task dir stays editable and a rerun just works
        why = f"the baseline did not grade: {base.get('reason')}"
        raise SystemExit(f"error: {why}; fix the task and rerun start.py")
    if not base["score"] > 0:  # every ratio, log, and noise estimate needs a positive score
        why = f"the baseline scored {base['score']}; report a positive, higher-is-better score"
        raise SystemExit(f"error: {why} (references/task.md)")
    cfg = task.config(task_dir)
    if cfg["fidelity"].get("deterministic") or cfg["noise_threshold"]:
        return meta, base, None  # an exact grader has no noise; a stated noise needs no replicate
    rep = grade.grade_state(run, meta, ledger.BASELINE, seed_tree, again=True, device=first)
    return meta, base, rep  # the replicate measures the noise before anyone climbs


def create(task_dir: Path, a: argparse.Namespace) -> tuple[Path, dict, dict, dict | None]:
    """A new run, (run, meta, baseline, replicate); a failed start leaves no run behind."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    runs = Path(os.environ.get("SKYDISCOVER_RUNS") or ".skydiscover").expanduser()
    run = Path(a.run or runs / f"skyopt-{task_dir.name}-{stamp}").resolve()
    try:
        meta, base, rep = baseline(run, task_dir, a)
    except SystemExit:
        if not a.run:  # the dir start named itself holds nothing to keep
            shutil.rmtree(run, ignore_errors=True)
        raise
    meta["start"] = time.time()  # the budget is the fleet's: it starts once the baseline is in
    meta["deadline"] = meta["start"] + meta["budget_h"] * 3600
    ledger.write_json(run / "run.json", meta)  # last, so a failed start can simply be rerun
    link_home(run, Path(meta["project"]))
    return run, meta, base, rep


def replicate(rep: dict | None, cfg: dict) -> str:
    """The replicate's score, why it failed, or why none ran."""
    if rep:
        return str(rep["score"]) if rep["ok"] else f"failed: {rep.get('reason')}"
    return "none (exact grader)" if cfg["fidelity"].get("deterministic") else "none (noise stated)"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", nargs="?", help="the task dir; omit it to change an existing --run")
    ap.add_argument(
        "--budget", type=float, help=f"hours from the run's start (default {BUDGET_H:g})"
    )
    ap.add_argument(
        "--pool",
        type=int,
        help=f"writers at once (default: one per device, less the control's; on CPU, {CPU_POOL} "
        "if the cores allow)",
    )
    ap.add_argument(
        "--control",
        type=int,
        choices=(0, 1),
        default=1,
        help="1 runs the bare control (default), 0 skips it",
    )
    ap.add_argument(
        "--run",
        help="run dir (default skyopt-<slug>-<ts> in $SKYDISCOVER_RUNS, else in .skydiscover); "
        "an existing run takes the new --budget and --pool",
    )
    a = ap.parse_args(argv)
    exit_on_signal()
    if a.run and (Path(a.run) / "run.json").exists():
        if a.task:
            raise SystemExit(f"error: {a.run} already holds a run; omit the task to change it")
        change(Path(a.run).resolve(), a.budget, a.pool)
        return
    if not a.task:
        raise SystemExit("error: name a task dir, or an existing run with --run")
    task_dir = task.resolve(a.task)
    run, meta, base, rep = create(task_dir, a)
    print(f"run       {run}")
    print(f"task      {task_dir}")
    took = f"state {base['hash']}, {base['seconds']}s"
    print(f"baseline  {base['score']}, replicate {replicate(rep, task.config(task_dir))}  ({took})")
    print(f"devices   {devices.describe(meta['devices'])}")
    print(budget(meta))
    if warning := crowded(meta):
        print(warning)


if __name__ == "__main__":
    main()
