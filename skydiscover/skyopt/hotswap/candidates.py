"""Freeze a submitted candidate in STATE/candidates, where later edits never reach it."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from . import aiter_swap, diffpatch


def snapshot(state: Path, opts: dict, candidate: Path) -> Path:
    """Before the lock: a copy of the candidate file, or of the edited tree's packages."""
    if not candidate.is_dir():
        return copy(state, candidate)
    if not opts["tree"]:
        raise ValueError("the engine was started without --tree: submit a PATCHES file")
    if not (candidate / opts["engine"]).is_dir():
        raise ValueError(f"{candidate} holds no {opts['engine']}/ to swap in")
    dest = Path(
        tempfile.mkdtemp(prefix=f"{_count(state)}-", suffix="-snapshot", dir=_folder(state))
    )
    copy_tree(candidate, dest, opts["engine"])
    return dest


def copy_tree(src: Path, dest: Path, package: str) -> None:
    """A writable copy of `src`'s engine package and aiter checkout, compiled code linked."""
    diffpatch.copy_package(src / package, dest / package)
    if aiter_checkout(src):
        aiter_swap.copy_checkout(src / "aiter", dest / "aiter")


def build(state: Path, opts: dict, candidate: Path, row: dict) -> dict:
    """Before the lock: build the aiter modules a snapshot's csrc edits reach, or refuse the edit."""
    work = aiter_checkout(candidate) if candidate.is_dir() else None
    if work is None:
        return {}
    seed = aiter_checkout(opts["tree"])
    if seed is None or opts["engine"] != "sglang":
        if _aiter_edited(work, seed or aiter_swap.default_base()):
            why = "only SGLang swaps aiter" if seed else f"{opts['tree']} holds no aiter checkout"
            raise ValueError(f"needs a cold start: edits aiter, and {why}")
        return {}
    base = aiter_swap.default_base()
    plan = aiter_swap.plan(work, seed, base, aiter_swap.loaded_modules(state / "engine.log"))
    if plan["cold"]:
        raise ValueError("needs a cold start: " + "; ".join(plan["cold"]))
    t0 = time.perf_counter()
    builds = {module: aiter_swap.build(module, plan["edits"], base) for module in plan["modules"]}
    row["aiter"] = {
        "reached": plan["modules"],  # {module: the csrc files that reach it}
        "modules": {module: result["so"] for module, result in builds.items()},
        "cached": sorted(module for module, result in builds.items() if result["cached"]),
        "build_s": round(time.perf_counter() - t0, 1),
    }
    return builds


def freeze(state: Path, opts: dict, candidate: Path, row: dict, builds: dict) -> tuple[str, str]:
    """In the lock, with the tree on the seed: the hotswap method and the frozen snapshot."""
    if not candidate.is_dir():
        row["frozen"] = str(candidate)
        return "hotswap_apply", row["frozen"]
    base = Path(opts["tree"])
    frozen = _overlay(state, candidate, base, opts["engine"])
    row["frozen"] = str(frozen)
    if "aiter" in row:  # build() found an SGLang tree with an aiter checkout
        python = _add_aiter(frozen, candidate / "aiter", base / "aiter")
        if builds:
            (frozen / aiter_swap.MODULES_FILE).write_text(aiter_swap.candidate_source(builds))
        if python or row["aiter"]["reached"]:
            row["aiter"] = {"python": python, **row["aiter"]}
        else:
            del row["aiter"]
    return "hotswap_apply_tree", str(frozen)


def copy(state: Path, path: str | Path) -> Path:
    """Copy a candidate file to a path of its own; `-` reads it from stdin."""
    name = "stdin.py" if str(path) == "-" else Path(path).name
    fd, dest = tempfile.mkstemp(prefix=f"{_count(state)}-", suffix=f"-{name}", dir=_folder(state))
    os.fchmod(fd, 0o644)  # the engine reads it, perhaps as another user
    with os.fdopen(fd, "w") as f:
        f.write(sys.stdin.read() if str(path) == "-" else Path(path).read_text())
    return Path(dest)


def aiter_checkout(tree) -> Path | None:
    """The aiter checkout a source tree holds beside its engine package, if it holds one."""
    checkout = Path(tree) / "aiter" if tree else None
    return checkout if checkout and (checkout / "aiter" / "__init__.py").is_file() else None


def _overlay(state: Path, work: Path, base: Path, package: str) -> Path:
    """Copy the files `work` changes against `base` into an overlay of their own."""
    changed, removed = diffpatch.changed_files(base, work, package)
    if removed:
        raise ValueError("needs a cold start: removes " + ", ".join(removed))
    dest = Path(tempfile.mkdtemp(prefix=f"{_count(state)}-", suffix="-tree", dir=_folder(state)))
    _copy_files(work, dest, changed)
    return dest


def _add_aiter(frozen: Path, work: Path, seed: Path) -> list[str]:
    """Add the aiter checkout's Python edits to the overlay; return the files it changes."""
    changed, removed = diffpatch.changed_files(seed, work, "aiter")
    if removed:
        raise ValueError("needs a cold start: removes " + ", ".join(removed))
    _copy_files(work, frozen / "aiter", changed)
    return changed


def _copy_files(src: Path, dest: Path, rels: list[str]) -> None:
    for rel in rels:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dest / rel)


def _aiter_edited(work: Path, seed: Path) -> bool:
    """Whether the aiter checkout `work` changes the package or csrc of the one at `seed`."""
    return any(diffpatch.changed_files(seed, work, part)[0] for part in aiter_swap.EDITABLE)


def _folder(state: Path) -> Path:
    folder = state / "candidates"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _count(state: Path) -> str:
    """The number a new candidate's name starts with; mkstemp keeps equal ones apart."""
    return f"{len(list(_folder(state).iterdir())):04d}"
