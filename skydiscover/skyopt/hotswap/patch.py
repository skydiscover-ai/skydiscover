"""A candidate file whose PATCHES list (owner, name, new) replacements: load, apply, revert."""

from __future__ import annotations

import itertools
import sys
import types
from pathlib import Path

ABSENT = object()  # no attribute of the owner's own: the override is deleted, or is a deletion
_loads = itertools.count()


def load(path: str | Path) -> list[tuple]:
    """Run the candidate as a fresh module, out of sys.modules after, and return its PATCHES."""
    path = Path(path).resolve()
    module = types.ModuleType(f"hotswap_candidate_{next(_loads)}")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module  # dataclasses and the like look their module up
    try:
        # Compiled from the source each time: a cached .pyc is keyed to whole-second mtimes and
        # the size, so a quick same-size edit would otherwise load the previous candidate.
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    finally:
        sys.modules.pop(module.__name__, None)
    patches = getattr(module, "PATCHES", None)
    if not isinstance(patches, (list, tuple)):
        raise ValueError(f"{path}: PATCHES must be a list of (owner, name, new)")
    for entry in patches:
        if not (isinstance(entry, tuple) and len(entry) == 3 and isinstance(entry[1], str)):
            raise ValueError(f"{path}: bad PATCHES entry {entry!r}")
        if not hasattr(entry[0], entry[1]):
            raise ValueError(f"{path}: {entry[0]!r} has no attribute {entry[1]!r} to replace")
    return list(patches)


def apply(patches: list[tuple]) -> list[tuple]:
    """Set each replacement in order and return the undo list; a failure undoes what it set."""
    undo: list[tuple] = []
    try:
        for owner, name, new in patches:
            old = vars(owner).get(name, ABSENT)
            if new is ABSENT:
                delattr(owner, name)
            else:
                setattr(owner, name, new)
            undo.append((owner, name, old))  # only once set: an Enum member refuses a setattr
    except BaseException:
        revert(undo)
        raise
    return undo


def revert(undo: list[tuple]) -> None:
    """Put the originals back, last replacement first; try each, then raise the first error."""
    error: BaseException | None = None
    for owner, name, old in reversed(undo):
        try:
            if old is ABSENT:
                delattr(owner, name)
            else:
                setattr(owner, name, old)
        except BaseException as e:
            error = error or e
    if error is not None:
        raise error
