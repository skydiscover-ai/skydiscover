"""Rebuild an edited aiter JIT module outside the engine, and swap it into every rank (ROCm)."""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import functools
import hashlib
import importlib
import importlib.util
import json
import mmap
import os
import posixpath
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import REPO

STORE = Path(os.environ.get("AITER_SWAP_STORE") or Path.home() / ".cache" / "aiter-swap")
JOBS = int(os.environ.get("AITER_SWAP_JOBS") or 8)  # compile jobs per build
VERSION = 1  # of the build recipe; part of every key
# read by builds (code generators import ../../aiter/jit/utils), never edited: linked, not copied
LINKED = ("aiter", "3rdparty", "hsa")
BUILD_ENV = (  # read by aiter's build: a different value is a different module
    "ENABLE_CK",
    "AITER_FP4x2",
    "ENABLE_ROPE_POSITIONS_INT32",
    "AITER_DISABLE_KERNARG_PRELOAD",
    "AITER_ASM_DEBUG",
    "GEMM_A4W4_BLOCKWISE_HIP_CLANG_PATH",
    "CK_DIR",
)
CK2STAGES = re.compile(
    r"module_moe_ck2stages_(?P<a>[a-z0-9]+)_(?P<b>[a-z0-9]+)_preshuffle_(?P<shuffle>on|off)"
    r"_(?P<c>[a-z0-9]+)_(?P<act>[a-z]+)_(?P<quant>[a-z0-9_]+?)_mulWeightStage(?P<stage>[12])"
    r"(?P<splitk>_splitk)?"
)
OFFLOAD_ARCH = re.compile(rb"amdhsa-+(gfx[0-9a-f]+)")
UNSWAPPABLE = {"module_aiter_core": "registers pybind types, which load once per process"}
CONFIG = "aiter/jit/optCompilerConfig.json"  # each module's recipe: sources, includes, generators
CSRC_PATH = re.compile(r"\{AITER_CSRC_DIR\}/([\w./-]+)")  # a csrc path in a recipe's f-strings
DEFAULT_INCLUDES = ("csrc/include", "csrc/include/torch")  # build_module adds both to every module
INCLUDE = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"]+)[>"]', re.M)
IMPORTED = re.compile(rb"import \[(\w+)\] under ")  # aiter's log line when get_module loads one
MANGLED = re.compile(rb"_Z[\w$.]{6,}(?=\0)")
EDITABLE = ("aiter", "csrc")  # what a source tree holds of an aiter checkout; engines link the rest
SKIPPED = ("aiter/jit/build", "aiter/jit/flydsl_cache")  # build outputs and caches: never copied
MODULES_FILE = "aiter_modules.py"  # in a frozen tree: the PATCHES of the modules its edits rebuilt


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def relative_source(path: str | Path, root: str | Path | None = None) -> str:
    """The aiter path ("csrc/...") an edited file stands for."""
    path = Path(path).absolute()
    if root is not None:
        rel = path.relative_to(Path(root).absolute()).as_posix()
    elif "csrc" in path.parts:
        at = len(path.parts) - 1 - path.parts[::-1].index("csrc")
        rel = "/".join(path.parts[at:])
    else:
        raise ValueError(f"{path}: not under a csrc/ directory; give --root")
    if not rel.startswith("csrc/") or ".." in rel.split("/"):
        raise ValueError(f"{path}: aiter path {rel!r} is not under csrc/")
    return rel


def collect_edits(paths, base: Path, root=None) -> dict[str, bytes]:
    """{aiter path: bytes} of each given file, or file under a given directory, that differs."""
    edits = {}
    for given in paths:
        given = Path(given)
        files = [given] if given.is_file() else sorted(p for p in given.rglob("*") if p.is_file())
        if not given.exists():
            raise FileNotFoundError(given)
        for path in files:
            if "__pycache__" in path.parts:
                continue
            rel = relative_source(path, root)
            data = path.read_bytes()
            seed = base / rel
            if not seed.is_file() or seed.read_bytes() != data:
                edits[rel] = data
    return edits


def base_fingerprint(base: Path) -> str:
    """Names, sizes and times of the base aiter's csrc: a changed base starts slots afresh."""
    digest = hashlib.sha256()
    for top, dirs, files in os.walk(base / "csrc"):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            info = os.stat(os.path.join(top, name))
            rel = os.path.relpath(os.path.join(top, name), base)
            digest.update(f"{rel}\0{info.st_size}\0{info.st_mtime_ns}\n".encode())
    version = Path("/opt/rocm/.info/version")
    if version.is_file():
        digest.update(version.read_bytes())
    return digest.hexdigest()[:20]


def build_key(module: str, arch: str, base: str, edits: dict[str, bytes], env: dict) -> str:
    recipe = {
        "version": VERSION,
        "module": module,
        "arch": arch,
        "base": base,
        "env": env,
        "edits": {rel: _sha(data) for rel, data in sorted(edits.items())},
    }
    return _sha(json.dumps(recipe, sort_keys=True).encode())[:20]


def offload_archs(so: Path) -> list[str]:
    """The gfx targets a built module carries code for."""
    with open(so, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return sorted({m.group(1).decode() for m in OFFLOAD_ARCH.finditer(data)})


def is_python_extension(so: Path, module: str) -> bool:
    with open(so, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return data.find(b"PyInit_" + module.encode() + b"\0") >= 0


def ck2stages_blob_cmd(module: str, csrc: str) -> str | None:
    """The code-generation command aiter gives a CK two-stage MoE module, else None."""
    m = CK2STAGES.fullmatch(module)
    if m is None:
        return None
    preshuffle = "--preshuffle" if m["shuffle"] == "on" and m["b"] == "fp4x2" else ""
    splitk = "--issplitk" if m["splitk"] else ""
    return (
        f"{csrc}/ck_gemm_moe_2stages_codegen/gen_instances.py -a {m['a']} -b {m['b']} "
        f"-c {m['c']} -q {m['quant']} -act {m['act']} -m {m['stage']} {preshuffle} {splitk} "
        "-w {}"
    )


def sync_tree(tree: Path, base: Path, edits: dict[str, bytes], before) -> list[str]:
    """Write base's files and `edits` into `tree`, only where its bytes differ; return those."""
    # ninja then rebuilds only what depends on them; `before` names the last sync's writes
    written = []
    for rel in sorted(set(before) | set(edits)):
        path = tree / rel
        want = edits.get(rel)
        if want is None and (base / rel).is_file():
            want = (base / rel).read_bytes()
        have = path.read_bytes() if path.is_file() else None
        if want == have:
            continue
        if want is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(want)
        written.append(rel)
    return written


def keep_times(tree: Path, record: Path) -> int:
    """Give each file under `tree` whose bytes match the last record its old time."""
    # so ninja recompiles only what a code generator changed; returns how many kept their time
    old = json.loads(record.read_text()) if record.is_file() else {}
    new, kept = {}, 0
    for path in sorted(p for p in tree.rglob("*") if p.is_file()):
        rel = path.relative_to(tree).as_posix()
        digest = _sha(path.read_bytes())
        if rel in old and old[rel][0] == digest:
            os.utime(path, ns=(old[rel][1], old[rel][1]))
            kept += 1
        new[rel] = [digest, path.stat().st_mtime_ns]
    record.write_text(json.dumps(new))
    return kept


def _recipe(core, module: str) -> dict:
    """The build_module arguments aiter gives `module`, as compile_ops would build it."""
    blob = ck2stages_blob_cmd(module, core.AITER_CSRC_DIR)
    if blob is not None:
        args = core.get_args_of_build("module_moe_ck2stages")
        args.update(md_name=module, blob_gen_cmd=[blob])
    else:
        args = core.get_args_of_build(module)
    if not args.get("srcs"):
        raise SystemExit(f"{module}: aiter's optCompilerConfig.json has no sources for it")
    return args


def _worker(spec_path: str) -> None:
    """Build one module in a slot (run in a subprocess the environment of which names the slot)."""
    spec = json.loads(Path(spec_path).read_text())
    base = Path(spec["base"])
    # aiter's __init__ asks rocminfo for a GPU, and a build needs none: load aiter.jit alone
    init = base / "aiter" / "__init__.py"
    spec_ = importlib.util.spec_from_file_location(
        "aiter", init, submodule_search_locations=[str(init.parent)]
    )
    assert spec_ is not None
    sys.modules["aiter"] = importlib.util.module_from_spec(spec_)
    core: Any = importlib.import_module("aiter.jit.core")
    module = spec["module"]
    stage = core._stage_blob_sources

    def staged(*args, **kwargs):
        out = stage(*args, **kwargs)
        if out[1] is not None:
            kept = keep_times(Path(out[1]), Path(spec["generated"]))
            print(f"aiter_swap: {kept} generated files unchanged", flush=True)
        return out

    core._stage_blob_sources = staged
    args = _recipe(core, module)
    clang = args.get("hip_clang_path")
    if clang and os.path.exists(clang):
        os.environ["HIP_CLANG_PATH"] = clang
    op_dir = Path(core.bd_dir) / module
    for name in ("blob", "blob.staging"):  # the generators run afresh; keep_times restores times
        shutil.rmtree(op_dir / name, ignore_errors=True)
    core.build_module(
        module,
        args["srcs"],
        args["flags_extra_cc"],
        args["flags_extra_hip"],
        args["blob_gen_cmd"],
        args["extra_include"],
        args["extra_ldflags"],
        args["verbose"],
        args["is_python_module"],
        args["is_standalone"],
        args["torch_exclude"],
        args.get("third_party", []),
        args.get("hipify", False),
        flags_extra_hip_per_source=args.get("flags_extra_hip_per_source", {}),
    )


def default_base() -> Path:
    """The checkout the importable aiter runs from."""
    spec = importlib.util.find_spec("aiter")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("aiter is not importable here: install it from a source checkout")
    return Path(list(spec.submodule_search_locations)[0]).parent


def seed_module(base: Path, module: str) -> Path:
    """The engine's built module (in AITER_JIT_DIR when that is set, as aiter loads it)."""
    jit = Path(os.environ.get("AITER_JIT_DIR") or base / "aiter" / "jit")
    path = jit / f"{module}.so"
    if not path.is_file():
        raise SystemExit(f"{module}: no {path}; let the engine build it once")
    return path


def _lock(path: Path, block: bool):
    handle = open(path, "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
    except BlockingIOError:
        handle.close()
        return None
    return handle


def _take_slot(root: Path, count: int):
    root.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        handle = _lock(root / f"{i}.lock", block=False)
        if handle is not None:
            return root / str(i), handle
    return root / "0", _lock(root / "0.lock", block=True)


def _prepare_slot(slot: Path, base: Path, fingerprint: str) -> dict:
    state_path = slot / "state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    if state.get("base") == fingerprint:
        return state
    shutil.rmtree(slot, ignore_errors=True)  # its objects were built from another base
    meta = slot / "meta"
    shutil.copytree(
        base / "csrc", meta / "csrc", symlinks=True, ignore=shutil.ignore_patterns("__pycache__")
    )
    for name in LINKED:
        if (base / name).exists():
            (meta / name).symlink_to(base / name)
    state = {"base": fingerprint, "edits": []}
    state_path.write_text(json.dumps(state))
    return state


def _target(module: str, edits: dict[str, bytes], base: Path, store: Path, arch: str | None):
    """(key, arch, base fingerprint, the .so path) of a build of `module` with `edits`."""
    seed = seed_module(base, module)
    arch = arch or ";".join(offload_archs(seed)) or os.environ.get("GPU_ARCHS", "")
    if not arch:
        raise SystemExit(f"{seed}: no gfx target found; give --arch")
    env_used = {name: os.environ.get(name) for name in BUILD_ENV}
    fingerprint = base_fingerprint(base)
    key = build_key(module, arch, fingerprint, edits, env_used)
    return key, arch, fingerprint, store / "builds" / key / f"{module}.so"


def cached(module: str, edits: dict[str, bytes], base: Path, store: Path = STORE) -> Path | None:
    """The build of `module` with `edits` if one was made before, else None."""
    so = _target(module, edits, base, store, None)[3]
    return so if so.is_file() else None


def build(
    module: str,
    edits: dict[str, bytes],
    base: Path,
    store: Path = STORE,
    jobs: int = JOBS,
    slots: int = 2,
    arch: str | None = None,
    log=sys.stderr,
) -> dict:
    """Build `module` from base aiter with `edits` written over it, unless built before."""
    key, arch, fingerprint, so = _target(module, edits, base, store, arch)
    started = time.monotonic()
    hit = {"so": str(so), "key": key, "cached": True, "module": module, "edits": sorted(edits)}
    if so.is_file():
        return {**hit, "seconds": 0.0}
    slot, handle = _take_slot(store / "slots" / module, slots)
    try:
        if so.is_file():  # built while this waited for the slot
            return {**hit, "seconds": round(time.monotonic() - started, 1)}
        state = _prepare_slot(slot, base, fingerprint)
        written = sync_tree(slot / "meta", base, edits, state["edits"])
        state["edits"] = sorted(edits)
        (slot / "state.json").write_text(json.dumps(state))
        changed = f"{len(edits)} edited files, {len(written)} changed since its last build"
        print(f"aiter_swap: building {module} in {slot} ({changed})", file=log, flush=True)
        recompiled = _run_worker(slot, module, base, _build_env(slot, base, arch, jobs))
        manifest = {"module": module, "key": key, "arch": arch, "base": str(base)}
        manifest.update(edits=sorted(edits), recompiled=recompiled, slot=str(slot))
        manifest["seconds"] = round(time.monotonic() - started, 1)
        _publish(slot / "jit" / f"{module}.so", so, manifest, edits)
        return {"so": str(so), "key": key, "cached": False, **manifest}
    finally:
        handle.close()


def _build_env(slot: Path, base: Path, arch: str, jobs: int) -> dict:
    """The environment of a build in `slot`: its own aiter directories, and no GPU."""
    hidden = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    env = {k: v for k, v in os.environ.items() if k not in hidden}
    env.update(
        AITER_META_DIR=str(slot / "meta"),
        AITER_JIT_DIR=str(slot / "jit"),
        AITER_REBUILD="0",
        GPU_ARCHS=arch,
        MAX_JOBS=str(jobs),
        # aiter orders torch's include dirs by set(): a hash seed of its own per process would
        # change every command line, and ninja would recompile every source
        PYTHONHASHSEED="0",
        ROCR_VISIBLE_DEVICES="-1",
        PYTHONPATH=os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")])),
    )
    env.setdefault("CK_DIR", str(base / "3rdparty" / "composable_kernel"))
    return env


def _run_worker(slot: Path, module: str, base: Path, env: dict) -> list[str]:
    """Build `module` in `slot` in a worker process; return the objects it compiled anew."""
    spec = {"module": module, "base": str(base), "generated": str(slot / "generated.json")}
    (slot / "spec.json").write_text(json.dumps(spec))
    objects = slot / "jit" / "build" / module / "build"
    before = {p.name: p.stat().st_mtime_ns for p in objects.glob("*.o")}
    log_path = slot / "build.log"
    argv = [sys.executable, "-m", "skydiscover.skyopt.hotswap.aiter_swap", "_worker"]
    with open(log_path, "w") as log:
        done = subprocess.run(
            [*argv, str(slot / "spec.json")], env=env, stdout=log, stderr=subprocess.STDOUT
        )
    if done.returncode != 0 or not (slot / "jit" / f"{module}.so").is_file():
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
        raise SystemExit(f"aiter_swap: build of {module} failed; {log_path} ends:\n{tail}")
    return sorted(p.name for p in objects.glob("*.o") if before.get(p.name) != p.stat().st_mtime_ns)


def _publish(built: Path, so: Path, manifest: dict, edits: dict[str, bytes]) -> None:
    """Put a build in the store at `so`, whole, with its manifest and edited sources beside it."""
    out = so.parent
    out.mkdir(parents=True, exist_ok=True)
    partial = out / f".{so.name}.{os.getpid()}"
    shutil.copyfile(built, partial)
    os.replace(partial, so)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for rel, data in edits.items():
        (out / "src" / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / "src" / rel).write_bytes(data)


class Entries:
    """A dict's items as attributes, so PATCHES can set and restore them (patch.py reads vars())."""

    __slots__ = ("_table",)

    def __init__(self, table: dict):
        object.__setattr__(self, "_table", table)

    @property
    def __dict__(self):
        return self._table

    def __getattr__(self, name):
        try:
            return self._table[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self._table[name] = value

    def __delattr__(self, name):
        try:
            del self._table[name]
        except KeyError:
            raise AttributeError(name) from None

    def __repr__(self):
        return f"Entries({len(self._table)} items)"


def load_module(name: str, path: str):
    """The extension module at `path`, built as `name`, loaded once under a name of its own."""
    alias = f"aiter_swap_{hashlib.sha256(str(path).encode()).hexdigest()[:16]}.{name}"
    if alias not in sys.modules:
        spec = importlib.util.spec_from_file_location(alias, path)
        assert spec is not None and spec.loader is not None, path
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[alias] = module
    return sys.modules[alias]


def exports(module) -> set[str]:
    return {
        name
        for name, value in vars(module).items()
        if not name.startswith("__") and callable(value)
    }


def patches(modules: dict[str, str], core=None, load=load_module) -> list[tuple]:
    """PATCHES that make aiter call each module in `modules` ({name: .so}) instead of its own."""
    if core is None:
        core = importlib.import_module("aiter.jit.core")
    table = vars(core)["__mds"]
    get_module = getattr(core.get_module, "__wrapped__", core.get_module)
    out = []
    for name, path in modules.items():
        if name in UNSWAPPABLE:
            raise ValueError(f"{name} cannot be swapped: it {UNSWAPPABLE[name]}")
        if not is_python_extension(Path(path), name):
            raise ValueError(f"{path} is not a Python extension named {name} (a ctypes module?)")
        seed = core.get_module(name)  # loads the seed if no op has yet
        new = load(name, path)
        missing = sorted(exports(seed) - exports(new))
        if missing:
            raise ValueError(f"{path} lacks {', '.join(missing)}, which {name} has")
        out.append((Entries(table), name, new))
    out.append((core, "get_module", functools.lru_cache(maxsize=1024)(get_module)))
    return out


CANDIDATE = '''"""aiter {names}, rebuilt with aiter_swap from {sources}."""

from skydiscover.skyopt.hotswap import aiter_swap

MODULES = {modules}

PATCHES = aiter_swap.patches(MODULES)
'''


def candidate_source(builds: dict[str, dict]) -> str:
    """A PATCHES candidate swapping in each built module ({name: build()'s result})."""
    edits = sorted({rel for result in builds.values() for rel in result.get("edits", [])})
    sources = ", ".join(edits) if edits else "unchanged sources"
    modules = (
        "{\n"
        + "".join(f"    {name!r}: {result['so']!r},\n" for name, result in builds.items())
        + "}"
    )
    return CANDIDATE.format(names=", ".join(builds), sources=sources, modules=modules)


def loaded_modules(log: Path) -> list[str]:
    """The aiter modules an engine's log says it imported through get_module."""
    if not log.is_file() or log.stat().st_size == 0:
        return []
    with open(log, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return sorted({name.decode() for name in IMPORTED.findall(data)})


def recipe_name(module: str, config: dict) -> str | None:
    """The entry of aiter's build config `module` builds from: its own or its family's."""
    if CK2STAGES.fullmatch(module):
        return "module_moe_ck2stages"
    parts = module.split("_")
    names = [module] + [f"module_{'_'.join(parts[:n])}" for n in range(len(parts) - 1, 0, -1)]
    return next((name for name in names if name in config), None)


def _csrc_paths(field) -> list[str]:
    return ["csrc/" + rel for rel in CSRC_PATH.findall(json.dumps(field or ""))]


def module_inputs(base: Path, module: str, config: dict, cache=None) -> set[str] | None:
    """The aiter paths whose edit changes a build of `module`, or None without a recipe."""
    # its csrc sources, the headers they include (whatever #if guards them), and, ending in /,
    # each directory of a code generator its recipe runs
    name = recipe_name(module, config)
    if name is None:
        return None
    recipe = config[name]
    sources: list = []
    dirs: list = []
    for rel in _csrc_paths(recipe.get("srcs")):
        (dirs if (base / rel).is_dir() else sources).append(rel)  # a directory compiles whole
    dirs += [posixpath.dirname(rel) for rel in _csrc_paths(recipe.get("blob_gen_cmd"))]
    for folder in dirs:
        sources += [_rel(p, base) for p in sorted((base / folder).rglob("*")) if _source(p)]
    includes = [*DEFAULT_INCLUDES, *_csrc_paths(recipe.get("extra_include"))]
    return _included(base, sources, includes, {} if cache is None else cache) | {
        f"{folder}/" for folder in dirs
    }


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _source(path: Path) -> bool:
    return path.is_file() and "__pycache__" not in path.parts


def _included(base: Path, roots: list[str], includes: list[str], cache: dict) -> set[str]:
    """`roots` and the csrc files they include, transitively."""
    seen, todo = set(), list(roots)
    while todo:
        rel = todo.pop()
        if rel in seen or not (base / rel).is_file():
            continue
        seen.add(rel)
        if rel not in cache:
            cache[rel] = [m.decode() for m in INCLUDE.findall((base / rel).read_bytes())]
        for name in cache[rel]:
            for folder in (posixpath.dirname(rel), *includes):
                found = posixpath.normpath(posixpath.join(folder, name))
                if found.startswith("csrc/") and (base / found).is_file():
                    todo.append(found)
                    break
    return seen


def modules_for(changed, base: Path, modules) -> tuple[dict[str, list[str]], list[str]]:
    """Which of `modules` the changed paths reach, and the paths that reach none."""
    # a module without a recipe takes every path: what it builds from is unknown
    config = json.loads((base / CONFIG).read_text())
    reach: dict = {}
    cache: dict = {}
    for module in modules:
        inputs = module_inputs(base, module, config, cache)
        hits = sorted(
            rel
            for rel in changed
            if inputs is None or rel in inputs or any(rel.startswith(d) for d in inputs)
        )
        if hits:
            reach[module] = hits
    matched = {rel for hits in reach.values() for rel in hits}
    return reach, sorted(set(changed) - matched)


def refusal(module: str, base: Path, config: dict) -> str | None:
    """Why a rebuilt `module` cannot be swapped into a live engine, or None if it can."""
    if module in UNSWAPPABLE:
        return UNSWAPPABLE[module]
    name = recipe_name(module, config)
    if name is None:
        return "has no recipe in aiter's build config"
    if name != module and not CK2STAGES.fullmatch(module):
        return (
            f"is a variant of {name} that its op configures when called, which no build here makes"
        )
    seed = base / "aiter" / "jit" / f"{module}.so"
    if seed.is_file() and not is_python_extension(seed, module):
        return "is a ctypes module, whose library aiter keeps in a closure"
    return None


def plan(work: Path, seed: Path, base: Path, loaded) -> dict:
    """What swapping in the csrc of the checkout `work` takes on an engine running `seed`."""
    # edits: work's csrc files that differ from base's; modules: what each reaches; cold: why not
    changed = collect_edits([work / "csrc"], seed, root=work)
    ours = {_rel(p, work) for p in (work / "csrc").rglob("*") if _source(p)}
    removed = [_rel(p, seed) for p in sorted((seed / "csrc").rglob("*")) if _source(p)]
    cold = [f"{rel}: removed" for rel in removed if rel not in ours]
    reach, unmatched = modules_for(changed, base, loaded)
    cold += [
        f"{rel}: builds no aiter module this engine loaded through get_module (a ctypes module, "
        "or one this model does not run)"
        for rel in unmatched
    ]
    config = json.loads((base / CONFIG).read_text())
    for module, paths in reach.items():
        if (why := refusal(module, base, config)) is not None:
            cold.append(f"{', '.join(paths)}: rebuilds {module}, which {why}")
    edits = collect_edits([work / "csrc"], base, root=work) if changed else {}
    return {"edits": edits, "modules": reach, "cold": cold}


def copy_checkout(src: Path, dest: Path) -> None:
    """A writable copy of an aiter checkout's package and csrc, its built modules linked."""
    for name in EDITABLE:
        for top, dirs, files in os.walk(src / name):
            rel = _rel(Path(top), src)
            dirs[:] = [d for d in dirs if d != "__pycache__" and f"{rel}/{d}" not in SKIPPED]
            (dest / rel).mkdir(parents=True, exist_ok=True)
            for file in files:
                path, target = Path(top) / file, dest / rel / file
                if file.endswith(".so"):  # compiled code: linked, never copied or edited here
                    target.symlink_to(path.resolve())
                elif path.is_symlink():
                    target.symlink_to(os.readlink(path))
                else:
                    shutil.copy2(path, target)


def link_root(tree: Path, base: Path, root: Path) -> Path:
    """Make `root` an aiter checkout of links: `tree`'s package and csrc, base's rest."""
    # aiter builds from the path it was imported from, so an engine importing it from `root`
    # builds `tree`'s csrc
    shutil.rmtree(root, ignore_errors=True)  # removes links, never what they point to
    root.mkdir(parents=True)
    for entry in sorted(base.iterdir()):
        own = tree / entry.name
        if entry.name != ".git":
            mine = entry.name in EDITABLE and own.exists()
            (root / entry.name).symlink_to(own.absolute() if mine else entry)
    return root


def jit_dir(tree: Path, base: Path, jit: Path, store: Path = STORE) -> dict:
    """Fill an engine's AITER_JIT_DIR with base's built modules, or builds of `tree`'s edits."""
    # a module an edit reaches and nobody built stays out: aiter builds it on first use
    jit.mkdir(parents=True, exist_ok=True)
    for old in jit.glob("*.so"):
        old.unlink()
    edits = collect_edits([tree / "csrc"], base, root=tree) if (tree / "csrc").is_dir() else {}
    seeds = {p.stem: p for p in sorted((base / "aiter" / "jit").glob("*.so"))}
    reach = modules_for(edits, base, seeds)[0] if edits else {}
    built: dict = {}
    absent: list[str] = []
    for module, so in seeds.items():
        if module in reach:
            build = cached(module, edits, base, store)
            if build is None:
                absent.append(module)
                continue
            built[module], so = str(build), build
        (jit / f"{module}.so").symlink_to(so)
    return {"edits": sorted(edits), "built": built, "absent": absent}


def launches(probe: dict, modules: dict[str, str]) -> dict:
    """Launches of each rebuilt module's kernels in a kernel probe: 0 means it never ran."""
    if "error" in probe:
        return {"error": probe["error"]}
    table = probe["kernels"]
    counts = {
        module: sum(n for name, (n, _) in table.items() if name in kernel_names(so))
        for module, so in modules.items()
    }
    seen = sum(n for n, _ in table.values())
    return {"launches": counts, "kernels": seen, "seconds": probe["seconds"]}


@functools.lru_cache(maxsize=64)
def kernel_names(path: str) -> frozenset[str]:
    """The demangled C++ names a built module holds, as a profiler names its kernels."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        mangled = set(MANGLED.findall(data))
    return frozenset(filter(None, map(_demangle, mangled)))


@functools.lru_cache(maxsize=1)
def _cxxabi():
    lib, libc = ctypes.CDLL("libstdc++.so.6"), ctypes.CDLL(None)
    lib.__cxa_demangle.restype = ctypes.c_void_p
    lib.__cxa_demangle.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.__cxa_demangle.argtypes += [ctypes.POINTER(ctypes.c_int)]
    libc.free.argtypes = [ctypes.c_void_p]
    return lib, libc


def _demangle(name: bytes) -> str | None:
    lib, libc = _cxxabi()
    status = ctypes.c_int()
    out = lib.__cxa_demangle(name, None, None, ctypes.byref(status))
    if not out:
        return None
    try:
        return ctypes.string_at(out).decode(errors="replace") if status.value == 0 else None
    finally:
        libc.free(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="aiter_swap", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build", help="build edited aiter sources and write a candidate")
    make.add_argument("files", nargs="*", help="edited aiter sources (files or directories)")
    make.add_argument("--module", "-m", action="append", required=True, help="module to rebuild")
    make.add_argument("-o", "--output", required=True, help="candidate file to write")
    make.add_argument("--root", help="directory that mirrors aiter's root (default: from csrc/ on)")
    make.add_argument(
        "--base", type=Path, help="the engine's aiter checkout (default: importable aiter)"
    )
    make.add_argument("--store", type=Path, default=STORE)
    make.add_argument("--jobs", type=int, default=JOBS, help="compile jobs per build")
    make.add_argument("--slots", type=int, default=2, help="concurrent builds per module")
    make.add_argument("--arch", help="gfx target(s) (default: those of the seed module)")
    worker = sub.add_parser("_worker")
    worker.add_argument("spec")
    args = parser.parse_args(argv)
    if args.command == "_worker":
        _worker(args.spec)
        return 0
    base = (args.base or default_base()).absolute()
    edits = collect_edits(args.files, base, args.root)
    results = {}
    for module in args.module:
        result = build(module, edits, base, args.store, args.jobs, args.slots, args.arch)
        print(json.dumps({k: v for k, v in result.items() if k != "base"}), file=sys.stderr)
        results[module] = result
    Path(args.output).write_text(candidate_source(results))
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
