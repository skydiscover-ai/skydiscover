"""Turn edits of an engine's source tree into a swap of the live engine, as a PR changes it."""

from __future__ import annotations

import abc
import ast
import base64
import collections
import contextlib
import enum
import functools
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import shutil
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

from . import patch

DATA = {".json", ".csv", ".yaml", ".yml"}  # read at run time: written into the live tree
DOCS = {".md", ".rst", ".txt"}  # nothing a running engine reads
SKIP = {"__pycache__"}
# Code that processes other than the model's workers run, which swaps never reach: the API server
# and the tokenizer, and vLLM's engine core and scheduler, apart from the workers at TP > 1.
COLD_PARTS = (
    "/entrypoints/",
    "/tokenizer_manager",
    "/detokenizer_manager",
    "/vllm/v1/engine/",
    "/vllm/v1/core/",
)
BLOCKS = (ast.If, ast.Try, ast.With)
JOURNAL = ".hotswap-journal"  # in base: what the files a swap wrote held before, until its revert
# values that equal constants in two modules may share by chance: small ints, None, interned strings
CONSTANTS = (bool, int, float, complex, str, bytes, tuple, frozenset, type(None))


@dataclass
class Plan:
    package: str
    code: list[tuple] = field(default_factory=list)  # (function, new function)
    patches: list[tuple] = field(default_factory=list)  # (owner, name, new or patch.ABSENT)
    files: list[str] = field(default_factory=list)  # paths relative to the root, copied into base
    cold: list[str] = field(default_factory=list)
    # modules loaded before planning; revert unloads the rest
    loaded: set[str] = field(default_factory=set)


def changed_files(base: Path, work: Path, package: str) -> tuple[list[str], list[str]]:
    """Files of `package` that `work` adds or changes, and those it removes, relative to roots."""
    changed, removed = [], []
    old, new = _files(base / package), _files(work / package)
    for rel, path in new.items():
        prev = old.get(rel)
        if prev is None or not _same(prev, path):
            changed.append(f"{package}/{rel}")
    # Only a missing module or data file changes what the engine runs; SkyOpt's snapshots drop
    # other files, such as packaging metadata, from every workspace.
    gone = [rel for rel in old if rel not in new and Path(rel).suffix in DATA | {".py"}]
    removed = [f"{package}/{rel}" for rel in gone]
    return sorted(changed), sorted(removed)


def copy_package(src: Path, dest: Path) -> None:
    """A writable copy of the package directory `src` at `dest`, its compiled libraries linked."""
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("*.so", "__pycache__"), symlinks=True)
    for lib in src.rglob("*.so"):
        (dest / lib.relative_to(src)).symlink_to(lib.resolve())


def plan_for(base: Path, overlay: Path, package: str) -> Plan:
    """What swapping in the changed files under `overlay` (laid out like `base`) takes."""
    plan, new = Plan(package, loaded=set(sys.modules)), {}
    live: list[tuple[types.ModuleType, list[ast.stmt], list[ast.stmt], Path]] = []
    for path in sorted(p for p in (overlay / package).rglob("*") if p.is_file() and _kept(p)):
        rel = path.relative_to(overlay).as_posix()
        if path.suffix in DOCS:
            continue
        if any(part in f"/{rel}" for part in COLD_PARTS):
            plan.cold.append(f"{rel}: runs in another process than the model's workers")
        elif path.suffix in DATA:
            plan.files.append(rel)
        elif path.suffix != ".py":
            plan.cold.append(f"{rel}: not Python; a cold start rebuilds or reloads it")
        elif not (base / rel).exists():
            plan.files.append(rel)  # a new module: importable once it is in the live tree
            new[_module_name(rel)] = path
        else:
            module = sys.modules.get(_module_name(rel))
            if module is None:
                plan.files.append(rel)  # never imported yet: it loads the new file when it is
                new[_module_name(rel)] = path
            else:
                old, edit = (ast.parse(p.read_text()).body for p in (base / rel, path))
                live.append((module, old, edit, path))
    for module, old, edit, path in live:
        plan.cold += _cold_edits(module, old, edit, path)
    if plan.cold:
        return plan
    try:
        with _importable(new, base, overlay):
            for module, old, edit, path in live:
                _plan_module(plan, module, old, edit, path)
    except BaseException:
        _unload(package, plan.loaded)
        raise
    return plan


def apply(plan: Plan, base: Path, overlay: Path, write: bool = True) -> list:
    """Carry out a plan with no cold reasons; return the undo list. A failure undoes itself."""
    # write=False: another process importing from the same `base` writes the files
    if plan.cold:
        _unload(plan.package, plan.loaded)
        raise ValueError("needs a cold start: " + "; ".join(plan.cold))
    undo: list = [("caches", plan.package), ("unload", plan.package, plan.loaded)]
    try:
        if write and plan.files:
            undo.append(("journal", base / JOURNAL))
        for rel in plan.files if write else []:
            target = base / rel
            data = target.read_bytes() if target.exists() else None
            _journal(base, rel, data)
            undo.append(("file", target, data))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(overlay / rel, target)
        for fn, new in plan.code:
            undo.append(("code", fn, _code_of(fn)))
            _set_code(fn, _code_of(new))
        undo.append(("patches", patch.apply(plan.patches)))
        _clear_caches(plan.package)
    except BaseException:
        revert(undo)
        raise
    return undo


def discard(plan: Plan) -> None:
    """Drop a plan that will not be applied: unload the modules its planning imported."""
    _unload(plan.package, plan.loaded)


def revert(undo: list) -> None:
    for entry in reversed(undo):
        if entry[0] == "patches":
            patch.revert(entry[1])
        elif entry[0] == "code":
            _set_code(entry[1], entry[2])
        elif entry[0] == "file":
            _restore(entry[1], entry[2])
        elif entry[0] == "journal":  # every file it saved is back
            shutil.rmtree(entry[1], ignore_errors=True)
        elif entry[0] == "unload":
            _unload(entry[1], entry[2])
        else:  # "caches", first in the list, so last here: drop what the candidate filled
            _clear_caches(entry[1])


def replay(base: Path) -> list[str]:
    """Put back what swaps wrote into `base` and never reverted; return the paths put back."""
    journal = base / JOURNAL
    saved = [json.loads(p.read_text()) for p in sorted(journal.glob("*.json"))]
    for entry in reversed(saved):
        data = entry["data"]
        _restore(base / entry["path"], None if data is None else base64.b64decode(data))
    shutil.rmtree(journal, ignore_errors=True)
    return [entry["path"] for entry in saved]


def _journal(base: Path, rel: str, data: bytes | None) -> None:
    """Save what `rel` holds (None: no file) before a swap writes it; each entry whole or absent."""
    journal = base / JOURNAL
    journal.mkdir(exist_ok=True)
    entry = journal / f"{len(list(journal.glob('*.json'))):04d}.json"
    saved = None if data is None else base64.b64encode(data).decode()
    entry.with_suffix(".tmp").write_text(json.dumps({"path": rel, "data": saved}))
    os.replace(entry.with_suffix(".tmp"), entry)


def _restore(target: Path, data: bytes | None) -> None:
    if data is None:
        target.unlink(missing_ok=True)
    else:
        target.write_bytes(data)
    if target.suffix == ".py":  # a .pyc of the candidate's, written in the same second, would match
        Path(importlib.util.cache_from_source(str(target))).unlink(missing_ok=True)


def _cold_edits(module: types.ModuleType, old: list, new: list, path: Path) -> list[str]:
    """Why an edit of a live module needs a cold start, read from the source alone."""
    cold, before, after = [], _by_key(old), _by_key(new)
    for key, node in after.items():
        prev = before.get(key)
        if (prev is not None and ast.dump(prev) == ast.dump(node)) or _inert(node):
            continue
        where = f"{path.name}:{node.lineno}"
        if isinstance(node, ast.ClassDef) and prev is not None:
            cold += _cold_class(module, node, prev, path)
        elif (why := _cold(node, module)) is not None:
            cold.append(f"{where}: {why}")
    for key, node in before.items():
        if key not in after and (why := _cold_removal(node)) is not None:
            cold.append(f"{path.name}, line {node.lineno} of the seed's: {why}")
    return cold


def _cold_class(module, node, prev, path) -> list[str]:
    """Why an edit of a live class needs a cold start, read from the source alone."""
    where, cls = f"{path.name}:{node.lineno}", module.__dict__.get(node.name)
    if not isinstance(cls, type):
        return [f"{where}: {node.name} is no class once imported"]
    if ast.dump(_header(prev)) != ast.dump(_header(node)):
        return [f"{where}: class {node.name} changed its bases or decorators"]
    old, new = _by_key(prev.body), _by_key(node.body)
    # a decorator (dataclass), a NamedTuple base, or a metaclass (pydantic) reads the fields once
    made = node.decorator_list or issubclass(cls, tuple) or type(cls) not in (type, abc.ABCMeta)
    cold = []
    for item in (n for k, n in new.items() if k not in old or ast.dump(old[k]) != ast.dump(n)):
        assigns = isinstance(item, (ast.Assign, ast.AnnAssign))
        if issubclass(cls, enum.Enum) and assigns:
            why = f"an Enum member of {node.name} is fixed when the class is made"
        elif made and assigns:
            why = (
                f"a field of class {node.name} is fixed when its decorator, metaclass, or "
                "NamedTuple base makes the class"
            )
        elif not _binds(item):
            why = f"a changed statement in class {node.name} runs only at import"
        else:
            continue
        cold.append(f"{path.name}:{item.lineno}: {why}")
    return cold + [
        f"{path.name}, line {item.lineno} of the seed's: a removed statement in class {node.name}"
        " ran at import, which a swap cannot undo"
        for key, item in old.items()
        if key not in new and not _binds(item)
    ]


def _binds(item) -> bool:
    """Whether a statement in a class body only defines or assigns a name, which a swap can redo."""
    if isinstance(item, (ast.Assign, ast.AnnAssign)):
        return bool(_names(item))
    return isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) or _inert(item)


def _plan_module(plan: Plan, module: types.ModuleType, old: list, new: list, path: Path) -> None:
    before = _by_key(old)
    scope: dict = {}  # what the changed statements bind, as an import of the new file leaves it
    imported: set[str] = set()
    for key, node in _by_key(new).items():
        prev = before.get(key)
        if prev is not None and ast.dump(prev) == ast.dump(node):
            for name in _defined(node):  # an unchanged later definition wins, as it does live
                scope.pop(name, None)
            continue
        if isinstance(node, ast.ClassDef) and prev is not None:
            _plan_class(plan, module, node, prev, path)
        elif not _inert(node):
            bound = _run(node, module, path, scope)
            imported = (imported - bound.keys()) | (_imported(node) & bound.keys())
    for name, value in scope.items():
        old_value = module.__dict__.get(name)
        if value is old_value:
            continue
        if name in imported:  # other modules may import the same object on their own
            plan.patches.append((module, name, value))
        else:
            _replace(plan, module, name, value, old_value, module)
    _plan_removals(plan, module, old, new)


def _plan_class(plan, module, node, prev, path) -> None:
    cls = module.__dict__[node.name]
    old = _by_key(prev.body)
    for key, item in _by_key(node.body).items():
        before = old.get(key)
        if before is not None and ast.dump(before) == ast.dump(item):
            continue
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            new = _define(item, module, path, cls)
            name = _mangled(cls, item.name)
            _replace(plan, cls, name, new, cls.__dict__.get(name), module)
        elif isinstance(item, (ast.Assign, ast.AnnAssign)) and _names(item):
            value = _eval(item.value, module, path)
            plan.patches += [(cls, _mangled(cls, name), value) for name in _names(item)]
    _plan_removals(plan, cls, prev.body, node.body)


def _plan_removals(plan: Plan, owner, old: list, new: list) -> None:
    """Delete from the owner what the old statements defined and the new ones no longer bind."""
    for name in sorted(_bound(old) - _bound(new, imports=True)):
        name = _mangled(owner, name) if isinstance(owner, type) else name
        if name in vars(owner):
            plan.patches.append((owner, name, patch.ABSENT))


def _cold(node, module, top: bool = True) -> str | None:
    """Why a changed top-level statement cannot run again just to bind names, or None if it can."""
    if isinstance(node, BLOCKS):
        reasons = (_cold(child, module, top=False) for child in _body(node))
        return next((why for why in reasons if why is not None), None)
    if isinstance(node, ast.ClassDef):
        if node.decorator_list:
            return f"new class {node.name} has decorators, which may register it at import"
        if isinstance(module.__dict__.get(node.name), type):
            return f"class {node.name} is made anew, but objects built from the live one keep it"
        return None
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Import, ast.ImportFrom)):
        return None
    if (isinstance(node, (ast.Assign, ast.AnnAssign)) and _names(node)) or _inert(node):
        return None
    if top:
        return "a changed top-level statement runs only at import"
    return (
        f"line {node.lineno} of a changed block runs only at import; it is not an import, a "
        "definition, or an assignment"
    )


def _cold_removal(node) -> str | None:
    """Why removing a top-level statement needs a cold start, or None."""
    if _inert(node):
        return None
    if isinstance(node, BLOCKS):
        return next((why for why in map(_cold_removal, _body(node)) if why is not None), None)
    if isinstance(node, ast.ClassDef) and node.decorator_list:
        return f"class {node.name} is removed, but its decorators may have registered it at import"
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return None
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return None
    if isinstance(node, (ast.Assign, ast.AnnAssign)) and _names(node):
        return None
    return "a removed statement ran at import, which a swap cannot undo"


def _run(node, module, path: Path, scope: dict) -> dict:
    """Run a statement that only binds names in the module's globals; return what it binds."""
    # names the edit's earlier statements bound (`scope`) resolve as at import
    bound: dict = {}
    tree = ast.fix_missing_locations(ast.Module([node], []))
    exec(compile(tree, str(path), "exec"), module.__dict__, collections.ChainMap(bound, scope))
    scope.update(bound)
    return bound


def _replace(plan: Plan, owner, name: str, new, old, module) -> None:
    """Swap code in place when old and new are plain functions alike, else rebind the name."""
    if _swappable(old, new, module):
        plan.code.append((old, new))
        return
    plan.patches.append((owner, name, new))
    if owner is module and old is not None:
        package = module.__name__.split(".")[0]
        for other in list(sys.modules.values()):
            if other is module or not _in_package(getattr(other, "__name__", ""), package):
                continue
            if vars(other).get(name) is not old:
                continue
            # a `from module import name` copy; an equal constant may be the same object by chance
            if not isinstance(old, CONSTANTS) or _imports_name(other, module.__name__, name):
                plan.patches.append((other, name, new))


def _imports_name(other, module_name: str, name: str) -> bool:
    """Whether module `other`'s source has `from module_name import name`, or `*`, unrenamed."""
    try:
        tree = ast.parse(Path(other.__file__).read_text())
    except (AttributeError, OSError, SyntaxError, TypeError, ValueError):  # no source file
        return False
    for node in (n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)):
        relative = "." * node.level + (node.module or "")
        try:
            source = importlib.util.resolve_name(relative, other.__package__)
        except ImportError:  # beyond the top-level package
            continue
        if source == module_name and any(
            a.name in (name, "*") and a.asname in (None, name) for a in node.names
        ):
            return True
    return False


def _swappable(old, new, module) -> bool:
    if isinstance(old, (staticmethod, classmethod)) and type(new) is type(old):
        old, new = old.__func__, new.__func__
    return (
        isinstance(old, types.FunctionType)
        and isinstance(new, types.FunctionType)
        and not hasattr(old, "__wrapped__")
        # Both defined here: new code in another module's function would run everywhere it is used.
        and old.__module__ == new.__module__ == module.__name__
        and old.__code__.co_freevars == new.__code__.co_freevars
    )


def _define(node, module, path: Path, cls: type):
    """The method a def in `cls` binds, compiled inside a class of the same name."""
    # so private names mangle as in the original and super() gets a class cell
    tree = ast.fix_missing_locations(ast.Module([_class(cls.__name__, [], [], [node], [])], []))
    scope: dict = {}
    exec(compile(tree, str(path), "exec"), module.__dict__, scope)
    return _with_class_cell(vars(scope[cls.__name__])[_mangled(cls, node.name)], cls)


def _mangled(cls: type, name: str) -> str:
    """The name a class body stores `name` under: `__x` becomes `_Class__x`."""
    if name.startswith("__") and not name.endswith("__"):
        return f"_{cls.__name__.lstrip('_')}{name}"
    return name


def _with_class_cell(obj, cls: type):
    """`obj` with its __class__ cell pointing at the live class, not the one it compiled in."""
    if isinstance(obj, (staticmethod, classmethod)):
        return type(obj)(_with_class_cell(obj.__func__, cls))
    if isinstance(obj, property):
        get, set_, delete = (p and _with_class_cell(p, cls) for p in (obj.fget, obj.fset, obj.fdel))
        return property(get, set_, delete, obj.__doc__)
    if not isinstance(obj, types.FunctionType) or "__class__" not in obj.__code__.co_freevars:
        return obj
    cells = tuple(
        types.CellType(cls) if name == "__class__" else cell
        for name, cell in zip(obj.__code__.co_freevars, obj.__closure__ or ())
    )
    new = types.FunctionType(obj.__code__, obj.__globals__, obj.__name__, obj.__defaults__, cells)
    new.__kwdefaults__, new.__qualname__ = obj.__kwdefaults__, obj.__qualname__
    new.__dict__.update(obj.__dict__)
    return new


def _eval(expr, module, path: Path):
    tree = ast.fix_missing_locations(ast.Expression(expr))
    return eval(compile(tree, str(path), "eval"), module.__dict__)


def _code_of(fn):
    fn = fn.__func__ if isinstance(fn, (staticmethod, classmethod)) else fn
    return fn.__code__, fn.__defaults__, fn.__kwdefaults__


def _set_code(fn, code) -> None:
    fn = fn.__func__ if isinstance(fn, (staticmethod, classmethod)) else fn
    fn.__code__, fn.__defaults__, fn.__kwdefaults__ = code


def _module_name(rel: str) -> str:
    return rel[: -len(".py")].replace("/", ".").removesuffix(".__init__")


class _Source(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):  # never a cached .pyc: a size and mtime alike may hide an edit
        return compile(self.get_data(self.path), self.path, "exec", dont_inherit=True)


class _Overlay(importlib.abc.MetaPathFinder):
    def __init__(self, files: dict, base: Path, overlay: Path):
        self.files, self.base, self.overlay = files, base, overlay  # files: module -> overlay file

    def find_spec(self, name, path=None, target=None):
        file = self.files.get(name)
        if file is None:
            return None
        package = None
        if file.name == "__init__.py":  # its unchanged modules are only in base
            package = [str(self.base / file.parent.relative_to(self.overlay)), str(file.parent)]
        loader = _Source(name, str(file))
        return importlib.util.spec_from_file_location(
            name, file, loader=loader, submodule_search_locations=package
        )


@contextlib.contextmanager
def _importable(files: dict, base: Path, overlay: Path):
    """Let imports find the edit's new modules in the overlay, before base holds them."""
    finder = _Overlay(files, base, overlay)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)


def _unload(package: str, loaded: set[str]) -> None:
    """Unload the modules of `package` not in `loaded`: a candidate's, and any its code imported."""
    for name in [n for n in sys.modules if _in_package(n, package) and n not in loaded]:
        module = sys.modules.pop(name, None)
        parent, _, child = name.rpartition(".")
        owner = sys.modules.get(parent)
        if module is not None and getattr(owner, child, None) is module:
            delattr(owner, child)


def _clear_caches(package: str) -> None:
    """Empty the functools caches of the package's modules and of the classes they define."""
    for name, module in list(sys.modules.items()):
        if module is None or not _in_package(name, package):
            continue
        # By type alone: engines keep placeholders for optional dependencies that raise
        # ImportError on any attribute access.
        values = list(getattr(module, "__dict__", {}).values())
        classes = [v for v in values if issubclass(type(v), type) and v.__module__ == name]
        for value in values + [item for cls in classes for item in vars(cls).values()]:
            if type(value) in (staticmethod, classmethod):
                value = value.__func__
            if type(value) is functools._lru_cache_wrapper:
                value.cache_clear()


def _in_package(name: str, package: str) -> bool:
    return name == package or name.startswith(package + ".")


def _by_key(body: list) -> dict:
    """Statements by _key and how often that key came before: typing.overload stubs share a name."""
    seen: collections.Counter = collections.Counter()
    nodes = {}
    for node in body:
        key = _key(node)
        nodes[key, seen[key]] = node
        seen[key] += 1
    return nodes


def _key(node) -> str:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return f"def {node.name}"
    if isinstance(node, (ast.Assign, ast.AnnAssign)) and _names(node):
        return "set " + ",".join(_names(node))
    return f"stmt {ast.dump(node)}"


def _bound(body: list, imports: bool = False) -> set[str]:
    """The names statements define or assign, in blocks too, and with `imports` import."""
    names: set[str] = set()
    for node in body:
        if isinstance(node, BLOCKS):
            names |= _bound(_body(node), imports)
        elif imports and isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= _imported(node)
        else:
            names.update(_defined(node))
    return names


def _defined(node) -> list[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    return _names(node) if isinstance(node, (ast.Assign, ast.AnnAssign)) else []


def _imported(node) -> set[str]:
    if isinstance(node, BLOCKS):
        return set().union(*(_imported(child) for child in _body(node)))
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(alias.asname or alias.name).split(".")[0] for alias in node.names}
    return set()


def _body(block) -> list:
    handlers = [stmt for handler in getattr(block, "handlers", []) for stmt in handler.body]
    return block.body + getattr(block, "orelse", []) + handlers + getattr(block, "finalbody", [])


def _names(node) -> list[str]:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    names = [t.id for t in targets if isinstance(t, ast.Name)]
    return names if len(names) == len(targets) and node.value is not None else []


def _header(node: ast.ClassDef) -> ast.ClassDef:
    return _class(node.name, node.bases, node.keywords, [], node.decorator_list)


def _class(name, bases, keywords, body, decorators) -> ast.ClassDef:
    extra: dict[str, list] = {"type_params": []} if sys.version_info >= (3, 12) else {}
    return ast.ClassDef(name, bases, keywords, body, decorators, **extra)  # type: ignore[arg-type]


def _inert(node) -> bool:
    """A docstring, `pass`, or an `if __name__ == "__main__"` block: nothing a live engine runs."""
    if isinstance(node, ast.Pass) or (
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    ):
        return True
    return isinstance(node, ast.If) and "__main__" in ast.dump(node.test)


def _files(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        return {}
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file() and _kept(p)}


def _kept(path: Path) -> bool:
    if any(part.endswith((".egg-info", ".dist-info")) for part in path.parts):
        return False  # packaging metadata: nothing the engine runs
    return not (SKIP & set(path.parts)) and path.suffix != ".pyc"


def _same(a: Path, b: Path) -> bool:
    """Whether two files hold the same bytes, unread when the size and mtime say so safely."""
    # an mtime of whole seconds survives an edit within that second, so those are read
    sa, sb = a.stat(), b.stat()
    if sa.st_size != sb.st_size:
        return False
    racy = any(s.st_ctime_ns // 10**9 == s.st_mtime_ns // 10**9 for s in (sa, sb))
    return (sa.st_mtime_ns == sb.st_mtime_ns and not racy) or a.read_bytes() == b.read_bytes()
