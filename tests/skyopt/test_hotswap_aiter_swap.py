"""hotswap.aiter_swap: building an edited aiter module once per edit, the patches that swap it into
aiter's table, which loaded modules a csrc edit reaches, and the aiter checkout of a source tree.
CPU only, without aiter: fakes stand in for aiter.jit.core and its builds."""

import ast
import functools
import importlib.machinery
import io
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

from skydiscover.skyopt.hotswap import aiter_swap, patch

MD = "module_moe_ck2stages_b16_b16_preshuffle_off_b16_silu_no_mulWeightStage2"
CODEGEN = "csrc/ck_gemm_moe_2stages_codegen"
MHA = "mha_batch_prefill_bf16_nlogits_nbias_mask"


def built(path: Path, name: str) -> Path:
    """A stand-in for a built module: the bytes aiter_swap reads from one (gfx950, PyInit)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x7fELFhipv4-amdgcn-amd-amdhsa--gfx950\0PyInit_" + name.encode() + b"\0")
    return path


CK_FLAGS = [  # (a CK MoE module, the flags its code generator takes)
    (MD, "-a b16 -b b16 -c b16 -q no -act silu -m 2 -w {}"),
    (MD.replace("b16_b16_preshuffle_off", "fp4x2_fp4x2_preshuffle_on"), "-m 2 --preshuffle -w {}"),
    (
        "module_moe_ck2stages_f8_f8_preshuffle_on_b16_silu_per_1x128_mulWeightStage1_splitk",
        "-q per_1x128 -act silu -m 1 --issplitk -w {}",  # preshuffled f8 takes no flag
    ),
]


def builds(tmp_path, monkeypatch):
    """An aiter checkout holding the engine's own build of MD, its store, and the edited b.py each
    build saw: builds run on no GPU, and write MD into their slot's jit directory."""
    base, store = tmp_path / "aiter", tmp_path / "store"
    (base / "csrc" / "ck").mkdir(parents=True)
    (base / "csrc" / "ck" / "a.cu").write_text("seed a\n")
    (base / "csrc" / "ck" / "b.py").write_text("seed b\n")
    (base / "3rdparty").mkdir()
    built(base / "aiter" / "jit" / f"{MD}.so", MD)
    runs = []

    def run(cmd, env, stdout, stderr):
        slot = Path(env["AITER_META_DIR"]).parent
        runs.append((slot / "meta" / "csrc" / "ck" / "b.py").read_text())
        assert env["ROCR_VISIBLE_DEVICES"] == "-1" and env["GPU_ARCHS"] == "gfx950"  # no GPU
        assert env["PYTHONHASHSEED"] == "0"  # aiter orders include dirs by set()
        built(Path(env["AITER_JIT_DIR"]) / f"{MD}.so", MD)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(aiter_swap.subprocess, "run", run)
    monkeypatch.delenv("AITER_JIT_DIR", raising=False)
    return base, store, runs


def test_a_build_compiles_each_edit_once_and_writes_a_candidate_that_swaps_it_in(
    tmp_path, monkeypatch
):
    base, store, runs = builds(tmp_path, monkeypatch)
    edit = tmp_path / "edit" / "csrc" / "ck"
    edit.mkdir(parents=True)
    (edit / "a.cu").write_text("seed a\n")  # as the base's: no edit
    (edit / "b.py").write_text("edited b\n")
    (edit / "__pycache__").mkdir()
    (edit / "__pycache__" / "b.cpython-312.pyc").write_bytes(b"junk")
    out = tmp_path / "candidate.py"
    argv = ["build", str(tmp_path / "edit"), "--module", MD, "-o", str(out)]
    argv += ["--base", str(base), "--store", str(store)]
    assert aiter_swap.main(argv) == 0 and runs == ["edited b\n"]
    tree = ast.parse(out.read_text())
    modules = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign))
    so = Path(modules[MD])
    assert so.parent.parent == store / "builds" and "csrc/ck/b.py" in ast.get_docstring(tree)
    assert (so.parent / "src" / "csrc" / "ck" / "b.py").read_text() == "edited b\n"
    slot = store / "slots" / MD / "0" / "meta"
    assert (slot / "aiter").is_symlink() and (slot / "3rdparty").is_symlink()
    assert aiter_swap.main(argv) == 0 and len(runs) == 1  # built before: from the store


def test_a_build_runs_its_code_generator_in_a_slot_it_reuses_and_a_failed_one_exits(
    tmp_path, monkeypatch
):
    for module, flags in CK_FLAGS:
        cmd = " ".join(aiter_swap.ck2stages_blob_cmd(module, "/m/csrc").split())
        assert cmd.startswith("/m/csrc/ck_gemm_moe_2stages_codegen/gen_instances.py -a ")
        assert cmd.endswith(flags), module
    assert aiter_swap.ck2stages_blob_cmd("module_rmsnorm", "/c") is None

    base, store, runs = builds(tmp_path, monkeypatch)
    quiet = io.StringIO()
    aiter_swap.build(MD, {"csrc/ck/b.py": b"edited b\n"}, base, store, log=quiet)
    slot = store / "slots" / MD / "0" / "meta"
    kept = (slot / "csrc" / "ck" / "a.cu").stat().st_mtime_ns
    noop = aiter_swap.build(MD, {}, base, store, log=quiet)
    assert not noop["cached"] and runs[-1] == "seed b\n"  # the slot undid the last edit
    assert (slot / "csrc" / "ck" / "a.cu").stat().st_mtime_ns == kept  # ninja rebuilds b alone
    (base / "csrc" / "ck" / "a.cu").write_text("seed a, upgraded\n")  # another base: build afresh
    assert not aiter_swap.build(MD, {}, base, store, log=quiet)["cached"] and len(runs) == 3

    def fails(cmd, env, stdout, stderr):
        stdout.write("error: something broke\n")
        stdout.flush()
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(aiter_swap.subprocess, "run", fails)
    with pytest.raises(SystemExit, match="something broke"):
        aiter_swap.build(MD, {"csrc/ck/b.py": b"broken\n"}, base, store, log=quiet)
    assert len(list((store / "builds").glob("*/*.so"))) == 3


def fake_core():
    """aiter.jit.core as patches() uses it: the table of loaded modules and a cached get_module."""
    core = types.ModuleType("fake_core")
    seed = types.SimpleNamespace(ck_moe_stage1=len, ck_moe_stage2=len)

    @functools.lru_cache(maxsize=1024)
    def get_module(md_name):
        return vars(core)["__mds"].setdefault(md_name, seed)

    vars(core)["__mds"] = {}
    core.get_module = get_module
    return core, seed


def test_patches_swap_aiter_s_table_entry_and_cache_and_refuse_what_cannot_swap(
    tmp_path, monkeypatch
):
    core, seed = fake_core()
    so = built(tmp_path / f"{MD}.so", MD)
    new = types.SimpleNamespace(ck_moe_stage1=len, ck_moe_stage2=len, extra=len)
    original = core.get_module
    found = aiter_swap.patches({MD: str(so)}, core=core, load=lambda name, path: new)
    assert core.get_module(MD) is seed  # making the patches changes nothing yet
    undo = patch.apply(found)
    assert core.get_module is not original and core.get_module(MD) is new  # a fresh cache
    patch.revert(undo)
    assert core.get_module is original and core.get_module(MD) is seed
    assert vars(core)["__mds"] == {MD: seed}

    lacking = types.SimpleNamespace(ck_moe_stage1=len)
    with pytest.raises(ValueError, match="lacks ck_moe_stage2"):
        aiter_swap.patches({MD: str(so)}, core=core, load=lambda name, path: lacking)
    (tmp_path / "libffi.so").write_bytes(b"\x7fELF no python init here")
    with pytest.raises(ValueError, match="not a Python extension"):
        aiter_swap.patches({"module_ffi": str(tmp_path / "libffi.so")}, core=core)
    with pytest.raises(ValueError, match="pybind types"):
        aiter_swap.patches({"module_aiter_core": str(so)}, core=core)

    class Loader:  # each build of a module loads under a name of its own, once
        def create_module(self, spec):
            loads.append(spec.name)
            return types.ModuleType(spec.name)

        def exec_module(self, module):
            pass

    def spec(name, path):
        return importlib.machinery.ModuleSpec(name, Loader(), origin=str(path))

    loads = []
    monkeypatch.setattr(aiter_swap.importlib.util, "spec_from_file_location", spec)
    one, two = (str(tmp_path / build / f"{MD}.so") for build in ("1", "2"))
    first = aiter_swap.load_module(MD, one)
    assert aiter_swap.load_module(MD, one) is first and aiter_swap.load_module(MD, two) is not first
    assert len(loads) == 2 and all(name.endswith("." + MD) for name in loads)
    for name in loads:
        sys.modules.pop(name)


def checkout(tmp_path: Path) -> Path:
    """An aiter checkout with a build config: the CK MoE module (a source, a header beside it, a
    code generator), rmsnorm (a source including a header that includes another), an mha variant
    (its family's recipe), aiter_core, a ctypes module, and what a source tree leaves out."""
    base = tmp_path / "aiter"
    files = {
        f"{CODEGEN}/gemm_moe_ck2stages.cu": '#include "gemm_moe_ck2stages.h"\n#include <vector>\n',
        f"{CODEGEN}/gemm_moe_ck2stages.h": "#pragma once\n",
        f"{CODEGEN}/gen_instances.py": "TILE = 32\n",
        "csrc/kernels/rmsnorm.cu": '#include "shared.h"\n',
        "csrc/include/shared.h": '  #  include "nested/deep.h"\n',
        "csrc/include/nested/deep.h": "",
        "csrc/include/unused.h": "",
        "csrc/kernels/mha.cu": "",
        "csrc/kernels/core.cu": "",
        "csrc/kernels/ffi.cu": "",
        "aiter/__init__.py": "",
        "aiter/ops.py": "def f():\n    pass\n",
        "aiter/jit/build/module_x/x.o": "object",
        "aiter/jit/flydsl_cache/k.bin": "cache",
        "aiter/__pycache__/ops.cpython-312.pyc": "",
        "3rdparty/composable_kernel/ck.hpp": "",
        "hsa/gfx950/kernel.co": "",
        ".git/HEAD": "ref: main\n",
    }
    for rel, text in files.items():
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / rel).write_text(text)
    (base / "aiter" / "alias.py").symlink_to("ops.py")
    src, gen = "f'{AITER_CSRC_DIR}/%s'", CODEGEN.removeprefix("csrc/")
    config = {
        "module_moe_ck2stages": {
            "srcs": [src % f"{gen}/gemm_moe_ck2stages.cu"],
            "blob_gen_cmd": [src[:-1] % f"{gen}/gen_instances.py --working_path {{{{}}}}'"],
        },
        "module_rmsnorm_quant": {"srcs": [src % "kernels/rmsnorm.cu"], "blob_gen_cmd": "''"},
        "module_mha_batch_prefill": {
            "srcs": [src % "kernels/mha.cu"],
            "blob_gen_cmd": ["f'{CK_DIR}/example/ck_tile/01_fmha/generate.py'"],
        },
        "module_aiter_core": {"srcs": [src % "kernels/core.cu"]},
        "module_ffi": {"srcs": [src % "kernels/ffi.cu"]},
    }
    (base / aiter_swap.CONFIG).write_text(json.dumps(config))
    for name in (MD, "module_rmsnorm_quant", MHA, "module_aiter_core"):
        built(base / "aiter" / "jit" / f"{name}.so", name)
    (base / "aiter" / "jit" / "module_ffi.so").write_bytes(
        b"\x7fELFhipv4-amdgcn-amd-amdhsa--gfx950\0"
    )
    return base


def test_a_csrc_edit_rebuilds_the_loaded_modules_it_reaches_or_says_why_it_cannot(tmp_path):
    base = checkout(tmp_path)
    seed, work = tmp_path / "seed", tmp_path / "work"
    aiter_swap.copy_checkout(base, seed)
    aiter_swap.copy_checkout(base, work)
    loaded = [MD, "module_rmsnorm_quant", MHA, "module_aiter_core", "module_ffi"]
    assert aiter_swap.plan(seed, seed, base, loaded) == {"edits": {}, "modules": {}, "cold": []}
    (work / CODEGEN / "gen_instances.py").write_text("TILE = 64\n")  # a code generator it runs
    deep = work / "csrc" / "include" / "nested" / "deep.h"  # included twice over
    deep.write_text("// edited\n")
    plan = aiter_swap.plan(work, seed, base, loaded)
    assert plan["modules"] == {
        MD: [f"{CODEGEN}/gen_instances.py"],
        "module_rmsnorm_quant": ["csrc/include/nested/deep.h"],
    }
    assert sorted(plan["edits"]) == [f"{CODEGEN}/gen_instances.py", "csrc/include/nested/deep.h"]
    assert plan["cold"] == []

    for rel in ("mha.cu", "core.cu", "ffi.cu"):
        (work / "csrc" / "kernels" / rel).write_text("// edited\n")
    (work / "csrc" / "include" / "unused.h").unlink()
    cold = "\n".join(aiter_swap.plan(work, seed, base, [*loaded, "mha_unknown_bf16"])["cold"])
    assert "csrc/include/unused.h: removed" in cold
    assert f"rebuilds {MHA}, which is a variant of module_mha_batch_prefill" in cold
    assert "rebuilds module_aiter_core, which registers pybind types" in cold
    assert "rebuilds module_ffi, which is a ctypes module" in cold
    assert "rebuilds mha_unknown_bf16, which has no recipe" in cold  # every edit reaches it
    cold = "\n".join(aiter_swap.plan(work, seed, base, [MD])["cold"])
    assert "csrc/kernels/ffi.cu: builds no aiter module this engine loaded" in cold


def test_a_tree_s_aiter_checkout_runs_from_links_with_its_own_builds(tmp_path, monkeypatch):
    monkeypatch.delenv("AITER_JIT_DIR", raising=False)
    base, tree, root = checkout(tmp_path), tmp_path / "tree", tmp_path / "root"
    jit, store = tmp_path / "jit", tmp_path / "store"
    aiter_swap.copy_checkout(base, tree)
    so = tree / "aiter" / "jit" / f"{MD}.so"
    assert so.is_symlink() and so.resolve() == (base / "aiter" / "jit" / f"{MD}.so").resolve()
    assert os.readlink(tree / "aiter" / "alias.py") == "ops.py"
    assert not (tree / "aiter" / "ops.py").is_symlink()
    for absent in (
        "aiter/jit/build",
        "aiter/jit/flydsl_cache",
        "aiter/__pycache__",
        "3rdparty",
        "hsa",
        ".git",
    ):
        assert not (tree / absent).exists(), absent

    aiter_swap.link_root(tree, base, root)
    assert (root / "aiter").resolve() == tree / "aiter" and (
        root / "csrc"
    ).resolve() == tree / "csrc"
    assert (root / "3rdparty").resolve() == base / "3rdparty" and not (root / ".git").exists()
    shutil.rmtree(tree / "csrc")
    aiter_swap.link_root(tree, base, root)  # again: the old links go, never their targets
    assert (root / "csrc").resolve() == base / "csrc" and (tree / "aiter" / "ops.py").is_file()
    shutil.copytree(base / "csrc", tree / "csrc")

    seeds = sorted(p.name for p in (base / "aiter" / "jit").glob("*.so"))
    assert aiter_swap.jit_dir(tree, base, jit, store) == {"edits": [], "built": {}, "absent": []}
    assert sorted(p.name for p in jit.glob("*.so")) == seeds
    (tree / CODEGEN / "gen_instances.py").write_text("TILE = 64\n")
    made = aiter_swap.jit_dir(tree, base, jit, store)  # nobody built the edit: aiter builds it
    assert made == {"edits": [f"{CODEGEN}/gen_instances.py"], "built": {}, "absent": [MD]}
    assert not (jit / f"{MD}.so").exists() and len(list(jit.glob("*.so"))) == len(seeds) - 1
    edits = {f"{CODEGEN}/gen_instances.py": b"TILE = 64\n"}
    build = built(aiter_swap._target(MD, edits, base, store, None)[3], MD)  # as build() leaves it
    assert aiter_swap.jit_dir(tree, base, jit, store)["built"] == {MD: str(build)}
    assert (jit / f"{MD}.so").resolve() == build.resolve()
