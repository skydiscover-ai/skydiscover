"""Which of a swap's edited functions ran in this process since the swap."""

from __future__ import annotations

import sys
import types

TOOL = "hotswap"
_watched: dict[types.CodeType, str] = {}  # the code a swap put in place -> its qualified name
_seen: set[types.CodeType] = set()
_values: list[str] = []  # the names the swap set to values, not functions
_files: list[str] = []  # the files the swap wrote into the live tree
_monitoring = True  # whether the last watch() could watch: sys.monitoring, Python 3.12


def functions(undo: list) -> dict[types.CodeType, str]:
    """The code an undo list put in place: changed functions and new definitions' methods."""
    out: dict[types.CodeType, str] = {}
    for entry in undo:
        if entry[0] == "code":
            fn = entry[1]
            fn = fn.__func__ if isinstance(fn, (staticmethod, classmethod)) else fn
            out[fn.__code__] = fn.__qualname__
        elif entry[0] == "patches":
            for owner, name, _ in entry[1]:
                for fn in _plain(vars(owner).get(name)):
                    out[fn.__code__] = fn.__qualname__
    return out


def values(undo: list) -> list[str]:
    """The names each patch of `undo` set to a value that defines no Python function."""
    return sorted(
        f"{getattr(owner, '__name__', owner)}.{name}"
        for entry in undo
        if entry[0] == "patches"
        for owner, name, _ in entry[1]
        if not _plain(vars(owner).get(name))
    )


def _plain(obj, depth: int = 0) -> list[types.FunctionType]:
    """The Python functions `obj` defines: itself, or a class's methods."""
    if isinstance(obj, (staticmethod, classmethod)):
        obj = obj.__func__
    if isinstance(obj, property):
        return [f for f in (obj.fget, obj.fset) if isinstance(f, types.FunctionType)]
    if isinstance(obj, types.FunctionType):
        return [obj]
    if isinstance(obj, type) and depth == 0:
        return [fn for value in vars(obj).values() for fn in _plain(value, 1)]
    return []


def watch(codes: dict[types.CodeType, str], set_values=(), files=()) -> bool:
    """Watch `codes` for their first call instead of the last swap's; False before Python 3.12."""
    global _monitoring
    _values[:] = sorted(set_values)
    _files[:] = sorted(files)
    mon = getattr(sys, "monitoring", None)
    _monitoring = mon is not None
    if mon is None:
        return False
    tool = _tool(mon)
    for code in _watched:
        mon.set_local_events(tool, code, 0)
    _watched.clear()
    _seen.clear()
    _watched.update(codes)
    mon.restart_events()  # what an earlier watch disabled after a first call fires again
    for code in codes:
        mon.set_local_events(tool, code, mon.events.PY_START)
    return True


def ran() -> dict:
    """Which watched functions ran and which never did, and the values and files the edit set."""
    names = {code: name for code, name in _watched.items()}
    return {
        "watched": len(names),
        "ran": sorted({names[code] for code in _seen if code in names}),
        "never": sorted({name for code, name in names.items() if code not in _seen}),
        "values": list(_values),
        "files": list(_files),
        "monitoring": _monitoring,
    }


def _tool(mon) -> int:
    for tool in range(6):
        if mon.get_tool(tool) == TOOL:
            return tool
    for tool in (4, 3, 5, 1):  # ids no debugger or profiler claims
        if mon.get_tool(tool) is None:
            mon.use_tool_id(tool, TOOL)
            mon.register_callback(tool, mon.events.PY_START, _first_call)
            return tool
    raise RuntimeError("no free sys.monitoring tool id")


def _first_call(code: types.CodeType, offset: int):
    _seen.add(code)
    return getattr(sys, "monitoring").DISABLE  # Python 3.12; mypy checks as 3.10
