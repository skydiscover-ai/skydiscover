"""What both engines' extensions share: swap a candidate into one rank and swap it back out."""

from __future__ import annotations

import importlib
import inspect
import os
import re
import time
from pathlib import Path
from typing import Callable

from . import aiter_swap, diffpatch, kernels, patch, reach

STARTUP_PATCH = "HOTSWAP_STARTUP_PATCH"
LAYERS = "HOTSWAP_LAYERS"
LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)\.")
IDLE_S = 600  # how long a swap waits for the requests in flight
RPC_S = 900  # one swap: a candidate's kernels compile and every graph is captured again
LAZY = ""  # an op that resolved its forward on first call: a rebind makes it resolve again


class Swapper:
    """Methods an engine adds to the class of each rank: `self` is one rank's worker."""

    _hotswap_undo: list = []  # the live candidate file's undo list; never mutated in place
    _hotswap_tree_undo: list = []  # the live source edit's (diffpatch.apply)
    _hotswap_startup: list = []  # the startup patch's, part of the seed
    _hotswap_live: str | None = None  # the candidate every swap so far left running

    def hotswap_apply(self, path: str) -> dict:
        """Swap the candidate file at `path` in, replacing any live candidate."""
        self._hotswap_check()

        def swap():
            self._hotswap_undo = patch.apply(patch.load(path))
            undo = [("patches", self._hotswap_undo)]
            reach.watch(reach.functions(undo), reach.values(undo))  # before the capture

        return self._hotswap_swap(swap, path)

    def hotswap_revert(self) -> dict:
        """Swap the live candidate out, back to the seed."""
        return self._hotswap_swap(lambda: None)

    def hotswap_python_reach(self) -> dict:
        """Which of the live edit's functions ran on this rank since its swap (reach.py)."""
        return reach.ran()

    def hotswap_trace_start(self) -> dict:
        """Start recording the GPU kernels this rank launches (kernels.py)."""
        kernels.start()
        return {"tracing": True}

    def hotswap_trace_stop(self) -> dict:
        """Stop recording: each kernel's launches and GPU time since hotswap_trace_start."""
        return {"kernels": kernels.stop()}

    def _hotswap_status(self) -> dict:
        """What every engine's hotswap_status reports."""
        undo = self._hotswap_tree_undo
        return {
            "live": self._hotswap_live,
            "startup_patches": len(self._hotswap_startup),
            "patches": len(self._hotswap_undo),
            "tree_changes": {
                "code": sum(entry[0] == "code" for entry in undo),
                "patches": sum(len(entry[1]) for entry in undo if entry[0] == "patches"),
                "files": sum(entry[0] == "file" for entry in undo),
            },
            "pid": os.getpid(),
        }

    def _hotswap_apply_tree(
        self, overlay: str, packages: list[str], write: bool = True, files_ok: bool = True
    ) -> dict:
        """Swap in the edit `overlay` holds of each package, and the aiter modules it rebuilt."""
        # write=False: another process on the host writes the edit's files;
        # files_ok=False: an edit that writes files needs a cold start
        root = Path(overlay)
        parts = [(p, source_root(p), root / "aiter" if p == "aiter" else root) for p in packages]

        def swap():
            undo, values, files = apply_tree(parts, root / aiter_swap.MODULES_FILE, write, files_ok)
            self._hotswap_tree_undo = undo
            reach.watch(reach.functions(undo), values, files)  # before the capture

        return self._hotswap_swap(swap, overlay)

    def _hotswap_swap(self, swap: Callable[[], None], live: str | None = None) -> dict:
        """Undo the live candidate, run `swap`, and make the rank run the result, `live`."""
        t0 = time.perf_counter()
        ops = self._hotswap_ops()
        remember_forwards(ops)
        reach.watch({})
        self._hotswap_live = None
        patch.revert(self._hotswap_undo)
        diffpatch.revert(self._hotswap_tree_undo)
        self._hotswap_undo, self._hotswap_tree_undo = [], []
        try:
            swap()
        finally:
            rebind_forwards(ops)
            t1 = time.perf_counter()
            self._hotswap_recapture()
            capture_s = time.perf_counter() - t1
        self._hotswap_live = live
        return {
            "live": live,
            "patches": len(self._hotswap_undo) + len(self._hotswap_tree_undo),
            "swap_s": t1 - t0,
            "capture_s": capture_s,
        }

    def _hotswap_check(self) -> None:
        """Raise when a swap would not reach all the code the rank runs."""

    def _hotswap_ops(self) -> list:
        """The rank's built ops, each of which may cache its forward method."""
        raise NotImplementedError

    def _hotswap_recapture(self) -> None:
        """Capture the rank's CUDA graphs again, so they replay the current code."""
        raise NotImplementedError


def apply_tree(
    parts: list[tuple[str, Path, Path]], modules: Path, write: bool, files_ok: bool
) -> tuple[list, list[str], list[str]]:
    """Apply every (package, base, overlay) part and the rebuilt modules, or none of them."""
    # returns the undo list, the names set to values, and the files the plans write
    plans: list = []
    undo: list = []
    try:
        for package, base, overlay in parts:
            plans.append((_plan(package, base, overlay, files_ok), base, overlay))
        cold = [why for plan, _, _ in plans for why in plan.cold]
        if cold:
            raise ValueError("needs a cold start: " + "; ".join(cold))
        for plan, base, overlay in plans:
            undo += diffpatch.apply(plan, base, overlay, write)
        values = reach.values(undo)  # a rebuilt module's reach is its kernels' launches
        if modules.is_file():
            undo.append(("patches", patch.apply(patch.load(modules))))
    except BaseException:
        diffpatch.revert(undo)
        for plan, _, _ in plans:
            diffpatch.discard(plan)
        raise
    return undo, values, [rel for plan, _, _ in plans for rel in plan.files]


def _plan(package: str, base: Path, overlay: Path, files_ok: bool) -> diffpatch.Plan:
    plan = diffpatch.plan_for(base, overlay, package)
    data = [f for f in plan.files if Path(f).suffix in diffpatch.DATA]
    if data and package == "aiter":  # it merges its tuned tables once, at import
        plan.cold.append(f"{', '.join(data)}: aiter reads it once per process")
    elif plan.files and not files_ok:
        plan.cold.append(f"every rank would write its files into {base}: only TP 1 does")
    return plan


def source_root(package: str) -> Path:
    """The directory the engine imports `package` from: diffpatch's base."""
    return Path(next(iter(importlib.import_module(package).__path__))).parent


def remember_forwards(ops: list) -> None:
    """Record once how each op chose its cached forward: by name, or lazily (LAZY)."""
    for op in ops:
        cached = op.__dict__.get("_forward_method")
        if "_hotswap_forward" in op.__dict__ or not (
            inspect.ismethod(cached) and cached.__self__ is op
        ):
            continue
        resolve = getattr(op, "_resolve_forward_method", None)
        lazy = resolve is not None and resolve() == cached
        op.__dict__["_hotswap_forward"] = LAZY if lazy else cached.__name__


def rebind_forwards(ops: list) -> None:
    """Make each op read its forward again, so a method patched on its class reaches it."""
    # engines bind forward_cuda, forward_hip, or another into _forward_method once
    for op in ops:
        name = op.__dict__.get("_hotswap_forward")
        if name == LAZY:
            op._forward_method = None
        elif name is not None:
            op._forward_method = getattr(op, name)


def apply_startup_patch(cls: type[Swapper]) -> None:
    """Apply HOTSWAP_STARTUP_PATCH, if set, as part of the seed of `cls`'s ranks."""
    path = os.environ.get(STARTUP_PATCH)
    if path:
        cls._hotswap_startup = patch.apply(patch.load(path))


def skip_absent_layers(module: str, loader: str, method: str) -> None:
    """With HOTSWAP_LAYERS=n, make a loader's weights skip the layers past the first n."""
    keep = int(os.environ.get(LAYERS) or 0)
    if not keep:
        return
    cls = getattr(importlib.import_module(module), loader)
    weights = getattr(cls, method)

    def kept(self, model_config, model):
        for name, tensor in weights(self, model_config, model):
            index = LAYER_INDEX.search(name)
            if index is None or int(index[1]) < keep:
                yield name, tensor

    setattr(cls, method, kept)
