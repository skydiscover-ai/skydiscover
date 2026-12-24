"""hotswap.diffpatch: an edit of a live package's source swaps in as a pull request changes it, and
swaps back out; what no swap reaches asks for a cold start."""

import importlib
import json
import os
import shutil
import sys
import time

import pytest

from skydiscover.skyopt.hotswap import diffpatch

PKG = "vllm"  # its scheduler and engine core run in another process: cold
A = """
import functools
import json
from pathlib import Path

REGISTRY = {{}}
K = 3


class _Missing:
    def __getattr__(self, name):
        raise ImportError("an optional dependency")


AUDIO = _Missing()  # as engines keep placeholders for optional dependencies


def f():
    return {f}


REGISTRY["f"] = f


def deco(fn):
    @functools.wraps(fn)
    def inner(*args, **kwargs):
        return fn(*args, **kwargs)

    return inner


@deco
def wrapped():
    return "{wrapped}"


class Base:
    def m(self):
        return "base"

    @staticmethod
    @functools.lru_cache
    def rows():
        return [K]


class C(Base):
    def m(self):
        return "{m}-" + super().m()

    def __secret(self):
        return "{secret}"

    def reveal(self):
        return self.__secret()


@functools.lru_cache
def table():
    return json.loads((Path(__file__).parent / "table.json").read_text())
{extra}"""
B = f"""
from {PKG}.a import K, f, wrapped


def g():
    return f() + 10
"""
REG = """
import enum

REGISTRY = {}
K = 3


def keep(cls):
    REGISTRY[cls.__name__] = cls
    return cls


@keep
class D:
    pass


REGISTRY["x"] = 1


class Mode(enum.Enum):
    EAGER = 1
"""
SEED = dict(f=1, wrapped="seed", m="seed", secret="s", extra="")
EXTRA = """
K = 4


def h():
    return "new"


import functools as ft


class D(Base):
    def m(self):
        return "d-" + super().m()


@ft.lru_cache
def make(cls=D):
    return cls().m()
"""


@pytest.fixture
def live(tmp_path, monkeypatch):
    """The package imported from base/ (a, b, reg), and an empty overlay/ beside it."""
    base, overlay = tmp_path / "base", tmp_path / "overlay"
    (base / PKG).mkdir(parents=True)
    files = {"__init__.py": "", "a.py": A.format(**SEED), "b.py": B, "reg.py": REG}
    for name, text in {**files, "table.json": json.dumps({"x": 1})}.items():
        (base / PKG / name).write_text(text)
    monkeypatch.syspath_prepend(str(base))
    a, b = (importlib.import_module(f"{PKG}.{name}") for name in ("a", "b"))
    importlib.import_module(f"{PKG}.reg")
    yield base, overlay, a, b
    for name in [n for n in sys.modules if n.split(".")[0] == PKG]:
        del sys.modules[name]


def edit(overlay, name, text):
    path = overlay / PKG / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_an_edit_reaches_every_reference_and_reverts_cleanly(live):
    base, overlay, a, b = live
    reg, c = sys.modules[f"{PKG}.reg"], a.C()
    bound = c.m  # what a built layer caches
    a.table(), a.Base.rows()  # fills the caches
    edit(overlay, "a.py", A.format(f=2, wrapped="cand", m="cand", secret="t", extra=EXTRA))
    edit(overlay, "table.json", json.dumps({"x": 2}))

    plan = diffpatch.plan_for(base, overlay, PKG)
    assert plan.cold == [] and plan.files == [f"{PKG}/table.json"]
    undo = diffpatch.apply(plan, base, overlay)
    assert (a.f(), b.g(), a.REGISTRY["f"]()) == (2, 12, 2)  # copies and registries run the new code
    assert bound() == "cand-base" and c.reveal() == "t"  # bound methods, super(), mangled names
    assert (a.wrapped(), b.wrapped()) == ("cand", "cand")  # a decorated function, rebound
    assert (a.K, b.K, a.h(), a.make()) == (4, 4, "new", "d-base")  # new names see each other
    assert reg.K == 3  # its own K, equal to a.K's old value but not imported from it
    assert a.table() == {"x": 2} and a.Base.rows() == [4]  # the package's caches are emptied

    diffpatch.revert(undo)
    assert (a.f(), b.g(), a.REGISTRY["f"](), bound(), c.reveal()) == (1, 11, 1, "seed-base", "s")
    assert (a.wrapped(), b.wrapped(), a.K, b.K, reg.K) == ("seed", "seed", 3, 3, 3)
    assert not any(hasattr(a, name) for name in ("h", "D", "make", "ft"))
    assert a.table() == {"x": 1} and a.Base.rows() == [3]
    assert json.loads((base / PKG / "table.json").read_text()) == {"x": 1}


C = """
import contextlib
from typing import overload

K = 3


class Env:
    A = 1
    {field}


if K > 0:
    from json import {names}

    def pick():
        return "{pick}"
{block}

try:
    import {fast} as fast
except ImportError:
    fast = None


@overload
def conv(x: int) -> int: ...


@overload
def conv(x: str) -> str: ...


def conv(x):
    return "{pick}"
{tail}"""
C_SEED = dict(field="", names="dumps", pick="seed", block="", fast="json", tail="")
BLOCK = """
    class Plain:
        pass

    LIMIT = 8
"""
WITH = """
with contextlib.suppress(ImportError):
    from json import JSONDecoder as Decoder
"""


@pytest.fixture
def blocks(live):
    """live, with c.py (top-level blocks and overload stubs) and d.py, which copies from c."""
    base, overlay, *_ = live
    (base / PKG / "c.py").write_text(C.format(**C_SEED))
    (base / PKG / "d.py").write_text(f"from {PKG}.c import conv, pick\n")
    importlib.invalidate_caches()
    c, d = importlib.import_module(f"{PKG}.c"), importlib.import_module(f"{PKG}.d")
    return base, overlay, c, d


def test_a_changed_block_runs_again_and_a_removed_name_is_deleted_until_the_revert(blocks):
    base, overlay, c, d = blocks
    edits = dict(names="dumps, loads", pick="cand", block=BLOCK, fast="no_such_module", tail=WITH)
    edit(overlay, "c.py", C.format(**{**C_SEED, **edits}))
    plan = diffpatch.plan_for(base, overlay, PKG)
    assert plan.cold == [] and not {"dumps", "pick", "conv"} & {n for _, n, _ in plan.patches}
    undo = diffpatch.apply(plan, base, overlay)
    assert (c.pick(), d.pick(), c.conv(1), d.conv(1)) == ("cand",) * 4  # code swapped in place
    assert c.loads is json.loads and c.LIMIT == 8 and isinstance(c.Plain, type)
    assert c.fast is None and c.Decoder is json.JSONDecoder  # the except branch, a with block
    diffpatch.revert(undo)
    assert (c.pick(), d.pick(), c.conv(1), c.fast) == ("seed", "seed", "seed", json)
    assert not any(hasattr(c, name) for name in ("loads", "LIMIT", "Plain", "Decoder"))

    edit(overlay, "c.py", C.format(**{**C_SEED, "field": "B = 2"}))  # overload stubs unchanged
    plan = diffpatch.plan_for(base, overlay, PKG)
    assert plan.cold == [] and plan.code == [] and plan.patches == [(c.Env, "B", 2)]

    a = sys.modules[f"{PKG}.a"]
    text = A.format(**SEED).replace("K = 3\n", "")
    text = text.replace('@deco\ndef wrapped():\n    return "seed"\n', "")
    text = text.replace('    def __secret(self):\n        return "s"\n\n', "")
    edit(overlay, "a.py", text)
    edit(overlay, "c.py", C.format(**C_SEED).replace("    A = 1\n", "    pass\n"))
    plan = diffpatch.plan_for(base, overlay, PKG)
    assert plan.cold == []
    undo = diffpatch.apply(plan, base, overlay)
    assert not any(hasattr(a, name) for name in ("K", "wrapped"))
    assert not hasattr(a.C, "_C__secret") and not hasattr(c.Env, "A")
    diffpatch.revert(undo)
    assert (a.K, a.wrapped(), a.C().reveal(), c.Env.A) == (3, "seed", "s", 1)


REGISTERS = "\nif K > 0:\n    from json import dumps\n    REGISTRY['dumps'] = dumps\n"
CALLS = "\ntry:\n    import json\nexcept ImportError:\n    print('no json')\n"
DECORATED = "\nif K > 0:\n\n    @deco\n    class D:\n        pass\n"
RUNS = A.format(**{**SEED, "extra": "\nprint('again')\n"}).replace(
    "K = 3", "K = REGISTRY.setdefault('ran', 4)"
)
USES_FRESH = B + f"from {PKG}.fresh import z\nprint(z())\n"


COLD = [  # (the files an edit changes, why no swap reaches it)
    ({"a.py": RUNS}, "a changed top-level statement runs only at import"),
    ({"a.py": A.format(**SEED).replace("C(Base):", "C(Base, object):")}, "its bases"),
    ({"a.py": A.format(**SEED) + "\n\n@deco\nclass D:\n    pass\n"}, "new class D has decorators"),
    ({"a.py": A.format(**{**SEED, "extra": REGISTERS})}, "of a changed block runs only"),
    ({"a.py": A.format(**{**SEED, "extra": CALLS})}, "of a changed block runs only"),
    ({"a.py": A.format(**{**SEED, "extra": DECORATED})}, "new class D has decorators"),
    ({"a.py": A.format(**SEED) + "\nif K:\n    class C:\n        pass\n"}, "C is made anew"),
    ({"reg.py": REG.replace("@keep\nclass D:\n    pass\n", "")}, "but its decorators"),
    ({"reg.py": REG.replace('REGISTRY["x"] = 1\n', "")}, "a removed statement ran"),
    ({"reg.py": REG.replace("EAGER = 1", "EAGER = 2")}, "an Enum member of Mode"),
    ({"reg.py": REG.replace("class D:\n    pass", "class D:\n    X = 2")}, "a field of class D"),
    ({"fresh.py": "def z():\n    return 2\n", "b.py": USES_FRESH}, "top-level statement"),
    ({"_C.so": "binary"}, "not Python"),
    ({"entrypoints/api.py": "X = 1\n"}, "runs in another process"),
    ({"srt/managers/tokenizer_manager.py": "X = 1\n"}, "runs in another process"),
    ({"v1/core/sched/scheduler.py": "X = 1\n"}, "runs in another process"),
    ({"v1/engine/core.py": "X = 1\n"}, "runs in another process"),
]


def test_what_a_swap_cannot_reach_asks_for_a_cold_start_and_runs_nothing(live):
    base, overlay, a, _ = live
    reg = sys.modules[f"{PKG}.reg"]
    for files, why in COLD:
        shutil.rmtree(overlay, ignore_errors=True)
        for name, text in files.items():
            edit(overlay, name, text)
        loaded = set(sys.modules)
        plan = diffpatch.plan_for(base, overlay, PKG)
        assert any(why in reason for reason in plan.cold), (why, plan.cold)
        with pytest.raises(ValueError, match="needs a cold start"):
            diffpatch.apply(plan, base, overlay)
        assert a.f() == 1 and list(a.REGISTRY) == ["f"] and list(reg.REGISTRY) == ["D", "x"], why
        assert reg.Mode.EAGER.value == 1 and set(sys.modules) <= loaded, why  # nothing stayed


USES = f"""
from {PKG}.fresh import z
from {PKG}.idle import I
from {PKG}.lazy import L


def h():
    return z() + L + I
"""


def test_an_edit_runs_its_own_version_of_new_modules_and_journals_the_files_it_writes(
    live, monkeypatch
):
    base, overlay, _, b = live
    (base / PKG / "lazy.py").write_text("L = 1\n")  # in the tree, never imported
    (base / PKG / "idle.py").write_text("I = 1\n")
    importlib.invalidate_caches()
    for write, value in ((True, 2), (True, 3), (False, 2)):  # False: another rank writes them
        edit(overlay, "fresh.py", f"def z():\n    return {value}\n")  # each candidate's own
        edit(overlay, "lazy.py", f"L = {value}\n")
        edit(overlay, "README.md", "notes")  # nothing a running engine reads
        edit(overlay, "b.py", B + USES)
        plan = diffpatch.plan_for(base, overlay, PKG)
        assert plan.cold == [] and plan.files == [f"{PKG}/fresh.py", f"{PKG}/lazy.py"]
        undo = diffpatch.apply(plan, base, overlay, write)
        assert b.h() == 2 * value + 1 and (base / PKG / "fresh.py").exists() == write
        diffpatch.revert(undo)
        assert not {f"{PKG}.{m}" for m in ("fresh", "lazy", "idle")} & set(sys.modules)
        assert not hasattr(b, "h") and not (base / PKG / "fresh.py").exists()
    assert importlib.import_module(f"{PKG}.lazy").L == 1

    shutil.rmtree(overlay)
    edit(overlay, "table.json", json.dumps({"x": 2}))
    edit(overlay, "fresh.py", "X = 1\n")
    journaled, copy = [], shutil.copyfile

    def copyfile(src, dst):
        journaled.append(sorted(p.name for p in (base / diffpatch.JOURNAL).iterdir()))
        copy(src, dst)

    monkeypatch.setattr(diffpatch.shutil, "copyfile", copyfile)
    diffpatch.apply(diffpatch.plan_for(base, overlay, PKG), base, overlay)  # then a crash
    assert journaled == [["0000.json"], ["0000.json", "0001.json"]]  # each saved before written
    assert diffpatch.replay(base) == [f"{PKG}/fresh.py", f"{PKG}/table.json"]
    assert json.loads((base / PKG / "table.json").read_text()) == {"x": 1}
    assert not (base / PKG / "fresh.py").exists() and not (base / diffpatch.JOURNAL).exists()
    assert diffpatch.replay(base) == []

    undo = diffpatch.apply(diffpatch.plan_for(base, overlay, PKG), base, overlay)
    diffpatch.revert(undo)
    assert not (base / diffpatch.JOURNAL).exists()


def test_changed_files_are_what_a_workspace_adds_changes_or_removes(live, tmp_path):
    base = live[0]
    meta = base / PKG / "kernels" / "pkg_kernel.egg-info"
    meta.mkdir(parents=True)
    (meta / "PKG-INFO").write_text("Name: pkg-kernel\n")
    (base / PKG / "NOTICE").write_text("license text\n")
    work = tmp_path / "work"
    drop = shutil.ignore_patterns("*.egg-info", "NOTICE", "__pycache__")  # as snapshots drop them
    shutil.copytree(base, work, ignore=drop)  # copies keep their mtimes, as seed.py's do
    assert diffpatch.changed_files(base, work, PKG) == ([], [])

    old, new = base / PKG / "a.py", work / PKG / "a.py"
    new.write_text(A.format(**{**SEED, "f": 5}))  # the same size
    while True:  # and the same whole-second mtime as the seed's, within the second of the edit
        now = time.time_ns() // 10**9 * 10**9
        for path in (old, new):
            os.utime(path, ns=(now, now))
        if all(p.stat().st_ctime_ns // 10**9 == now // 10**9 for p in (old, new)):
            break
    (work / PKG / "new.py").write_text("X = 1\n")
    (work / PKG / "b.py").unlink()
    changed, removed = diffpatch.changed_files(base, work, PKG)
    assert changed == [f"{PKG}/a.py", f"{PKG}/new.py"] and removed == [f"{PKG}/b.py"]
