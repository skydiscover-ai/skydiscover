"""hotswap off the GPU: swaps, source edits, aiter builds, gates, deployments, and selftest."""

import ast
import enum
import importlib
import json
import math
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import skydiscover.skyopt.hotswap.costmodel as cm
from skydiscover.skyopt.core import snapshot, task
from skydiscover.skyopt.hotswap import (
    aiter_swap,
    bench,
    candidates,
    continual,
    diffpatch,
    ext,
    launch,
    newtask,
    parallelism,
    patch,
    prcheck,
    selftest,
    sglang_ext,
    verdict,
)

NAN, INF = float("nan"), float("inf")
TASKS = Path(__file__).resolve().parents[2] / "benchmarks" / "serving"


def write(root, files):
    """Write {relative path: text} under root."""
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


class Base:
    def f(self):
        return "base"


class Op:
    """Caches its forward on first call, as SGLang's ops do, or at build (`pin`), as vLLM's."""

    def __init__(self, pin=None):
        self._forward_method = getattr(self, pin) if pin else None

    def _resolve_forward_method(self):
        return self.forward_hip

    def forward_hip(self):
        return "seed"

    def forward_native(self):
        return "seed"

    def __call__(self):
        if self._forward_method is None:
            self._forward_method = self._resolve_forward_method()
        return self._forward_method()


class Model:
    def __init__(self, ops):
        self.ops = ops

    def modules(self):
        return [self, *self.ops]


class VllmRank(ext.HotSwap):
    """A vLLM worker whose runner releases its graphs (model runner v2) and counts captures."""

    def __init__(self, ops):
        model = Model(ops)
        manager = SimpleNamespace(release_graphs=lambda: None)
        self.model_runner = SimpleNamespace(get_model=lambda: model, cudagraph_manager=manager)
        self.vllm_config = SimpleNamespace(speculative_config=None)
        self.captures = 0

    def _hotswap_capture(self, runner):
        self.captures += 1


class SglangRank(sglang_ext.HotSwap):
    """An SGLang scheduler of one TP rank that counts captures."""

    def __init__(self, ops):
        self.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(model=Model(ops)))
        self.captures = 0

    def _hotswap_recapture(self):
        self.captures += 1


def candidate(path, value):
    """A candidate file that makes both of Op's forwards return `value`."""
    path.write_text(
        f"import {__name__} as t\n"
        f"PATCHES = [(t.Op, 'forward_hip', lambda s: {value!r}), "
        f"(t.Op, 'forward_native', lambda s: {value!r})]\n"
    )
    return str(path)


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_a_patch_puts_back_what_it_replaced_and_a_swap_reaches_every_op(
    engine, tmp_path, monkeypatch
):
    class Owner(Base):  # the test's own, so that no patch outlives it
        def g(self):
            return "seed"

    class Member(enum.Enum):  # refuses a setattr
        X = 1

    undo = patch.apply([(Owner, "f", lambda self: "cand"), (Owner, "g", patch.ABSENT)])
    assert Owner().f() == "cand" and not hasattr(Owner, "g")
    patch.revert(undo)
    assert "f" not in vars(Owner) and (Owner().f(), Owner().g()) == ("base", "seed")
    with pytest.raises(AttributeError):  # the patches before it come back
        patch.apply([(Owner, "g", lambda self: "cand"), (Member, "X", 2)])
    assert Owner().g() == "seed"

    ops = [Op(pin="forward_native"), Op()]
    if engine == "vllm":
        rank = VllmRank(ops)
    else:  # and an op kept as a module global, as sglang.kernels.ops keeps RMSNorm
        shared = types.ModuleType("sglang.fake_ops")
        shared.SHARED = Op()
        monkeypatch.setitem(sys.modules, shared.__name__, shared)
        rank, ops = SglangRank(ops), [*ops, shared.SHARED]
    for op in ops:
        op()  # each caches its bound forward
    good = candidate(tmp_path / "good.py", "cand")
    (tmp_path / "bad.py").write_text("raise RuntimeError('broken candidate')")
    try:
        assert rank.hotswap_apply(good)["patches"] == 2
        assert [op() for op in ops] == ["cand"] * len(ops) and rank.captures == 1
        with pytest.raises(RuntimeError, match="broken candidate"):
            rank.hotswap_apply(str(tmp_path / "bad.py"))
        assert [op() for op in ops] == ["seed"] * len(ops) and rank.captures == 2
        rank.hotswap_apply(good)
        assert rank.hotswap_revert()["live"] is None
        assert [op() for op in ops] == ["seed"] * len(ops)
    finally:
        rank.hotswap_revert()  # no candidate's patches outlive the test


PKG = "vllm"  # its scheduler and engine core run in another process: cold
A = """
import functools
import json
from pathlib import Path

REGISTRY = {{}}
K = 3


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
A_SEED = dict(f=1, wrapped="seed", m="seed", secret="s", extra="")
EXTRA = """
K = 4


def h():
    return "new"


class D(Base):
    def m(self):
        return "d-" + super().m()


@functools.lru_cache
def make(cls=D):
    return cls().m()
"""


@pytest.fixture
def live(tmp_path, monkeypatch):
    """The package imported from base/ (a, b, reg), and an empty overlay/ beside it."""
    base, overlay = tmp_path / "base", tmp_path / "overlay"
    files = {"__init__.py": "", "a.py": A.format(**A_SEED), "b.py": B, "reg.py": REG}
    write(base / PKG, {**files, "table.json": json.dumps({"x": 1})})
    monkeypatch.syspath_prepend(str(base))
    a, b, reg = (importlib.import_module(f"{PKG}.{name}") for name in ("a", "b", "reg"))
    yield base, overlay, a, b, reg
    for name in [n for n in sys.modules if n.split(".")[0] == PKG]:
        del sys.modules[name]


def test_a_source_edit_reaches_every_reference_and_reverts_cleanly(live):
    base, overlay, a, b, reg = live
    c = a.C()
    bound = c.m  # what a built layer caches
    a.table(), a.Base.rows()  # fills the caches
    edit = A.format(f=2, wrapped="cand", m="cand", secret="t", extra=EXTRA)
    write(overlay / PKG, {"a.py": edit, "table.json": json.dumps({"x": 2})})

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
    assert not any(hasattr(a, name) for name in ("h", "D", "make"))
    assert a.table() == {"x": 1} and a.Base.rows() == [3]
    assert json.loads((base / PKG / "table.json").read_text()) == {"x": 1}


REGISTERS = "\nif K > 0:\n    from json import dumps\n    REGISTRY['dumps'] = dumps\n"
RUNS = A.format(**{**A_SEED, "extra": "\nprint('again')\n"}).replace(
    "K = 3", "K = REGISTRY.setdefault('ran', 4)"
)
COLD = [  # (the files an edit changes, why no swap reaches it)
    ({"a.py": RUNS}, "a changed top-level statement runs only at import"),
    ({"a.py": A.format(**A_SEED).replace("C(Base):", "C(Base, object):")}, "its bases"),
    ({"a.py": A.format(**A_SEED) + "\n\n@deco\nclass D:\n    pass\n"}, "class D has decorators"),
    ({"a.py": A.format(**{**A_SEED, "extra": REGISTERS})}, "of a changed block runs only"),
    ({"reg.py": REG.replace("@keep\nclass D:\n    pass\n", "")}, "but its decorators"),
    ({"reg.py": REG.replace('REGISTRY["x"] = 1\n', "")}, "a removed statement ran"),
    ({"reg.py": REG.replace("EAGER = 1", "EAGER = 2")}, "an Enum member of Mode"),
    ({"reg.py": REG.replace("class D:\n    pass", "class D:\n    X = 2")}, "a field of class D"),
    ({"_C.so": "binary"}, "not Python"),
    ({"v1/engine/core.py": "X = 1\n"}, "runs in another process"),
]


def test_what_a_swap_cannot_reach_asks_for_a_cold_start_and_runs_nothing(live):
    base, overlay, a, _, reg = live
    for files, why in COLD:
        shutil.rmtree(overlay, ignore_errors=True)
        write(overlay / PKG, files)
        loaded = set(sys.modules)
        plan = diffpatch.plan_for(base, overlay, PKG)
        assert any(why in reason for reason in plan.cold), (why, plan.cold)
        with pytest.raises(ValueError, match="needs a cold start"):
            diffpatch.apply(plan, base, overlay)
        assert a.f() == 1 and list(a.REGISTRY) == ["f"] and list(reg.REGISTRY) == ["D", "x"], why
        assert reg.Mode.EAGER.value == 1 and set(sys.modules) <= loaded, why  # nothing stayed


MD = "module_moe_ck2stages_b16_b16_preshuffle_off_b16_silu_no_mulWeightStage2"
CODEGEN = "csrc/ck_gemm_moe_2stages_codegen"
MHA = "mha_batch_prefill_bf16_nlogits_nbias_mask"


def built(path: Path, name: str) -> Path:
    """A stand-in for a built module: the bytes aiter_swap reads from one (gfx950, PyInit)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x7fELFhipv4-amdgcn-amd-amdhsa--gfx950\0PyInit_" + name.encode() + b"\0")
    return path


def test_an_aiter_build_compiles_each_edit_once(tmp_path, monkeypatch):
    base, store, runs = tmp_path / "aiter", tmp_path / "store", []
    write(base, {"csrc/ck/a.cu": "seed a\n", "csrc/ck/b.py": "seed b\n"})
    built(base / "aiter" / "jit" / f"{MD}.so", MD)

    def run(cmd, env, stdout, stderr):  # a build on no GPU, into its slot's jit directory
        slot = Path(env["AITER_META_DIR"]).parent
        runs.append((slot / "meta" / "csrc" / "ck" / "b.py").read_text())
        assert env["ROCR_VISIBLE_DEVICES"] == "-1" and env["GPU_ARCHS"] == "gfx950"
        assert env["PYTHONHASHSEED"] == "0"  # aiter orders include dirs by set()
        built(Path(env["AITER_JIT_DIR"]) / f"{MD}.so", MD)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(aiter_swap.subprocess, "run", run)
    monkeypatch.delenv("AITER_JIT_DIR", raising=False)
    write(tmp_path / "edit", {"csrc/ck/a.cu": "seed a\n", "csrc/ck/b.py": "edited b\n"})
    out = tmp_path / "candidate.py"
    argv = ["build", str(tmp_path / "edit"), "--module", MD, "-o", str(out)]
    argv += ["--base", str(base), "--store", str(store)]
    assert aiter_swap.main(argv) == 0 and runs == ["edited b\n"]
    tree = ast.parse(out.read_text())
    modules = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign))
    so = Path(modules[MD])
    assert so.parent.parent == store / "builds" and "csrc/ck/b.py" in ast.get_docstring(tree)
    assert (so.parent / "src" / "csrc" / "ck" / "b.py").read_text() == "edited b\n"
    assert aiter_swap.main(argv) == 0 and len(runs) == 1  # built before: from the store


def checkout(tmp_path: Path) -> Path:
    """An aiter checkout: the CK MoE module, rmsnorm, an mha variant, aiter_core, a ctypes one."""
    base = tmp_path / "aiter"
    write(
        base,
        {
            f"{CODEGEN}/gemm_moe_ck2stages.cu": '#include "gemm_moe_ck2stages.h"\n',
            f"{CODEGEN}/gemm_moe_ck2stages.h": "#pragma once\n",
            f"{CODEGEN}/gen_instances.py": "TILE = 32\n",
            "csrc/kernels/rmsnorm.cu": '#include "shared.h"\n',
            "csrc/include/shared.h": '  #  include "nested/deep.h"\n',
            "csrc/include/nested/deep.h": "",
            "csrc/include/unused.h": "",
            **{f"csrc/kernels/{name}.cu": "" for name in ("mha", "core", "ffi")},
        },
    )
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
    write(base, {aiter_swap.CONFIG: json.dumps(config)})
    for name in (MD, "module_rmsnorm_quant", MHA, "module_aiter_core"):
        built(base / "aiter" / "jit" / f"{name}.so", name)
    (base / "aiter" / "jit" / "module_ffi.so").write_bytes(b"\x7fELFgfx950\0")  # no PyInit
    return base


def test_aiter_refuses_an_edit_whose_rebuilt_module_cannot_swap(tmp_path):
    base, work = checkout(tmp_path), tmp_path / "work"
    shutil.copytree(base / "csrc", work / "csrc")
    loaded = [MD, "module_rmsnorm_quant", MHA, "module_aiter_core", "module_ffi"]
    (work / CODEGEN / "gen_instances.py").write_text("TILE = 64\n")  # a code generator it runs
    (work / "csrc" / "include" / "nested" / "deep.h").write_text("// edited\n")  # included twice
    plan = aiter_swap.plan(work, base, base, loaded)
    assert plan["cold"] == [] and plan["modules"] == {
        MD: [f"{CODEGEN}/gen_instances.py"],
        "module_rmsnorm_quant": ["csrc/include/nested/deep.h"],
    }

    for name in ("mha", "core", "ffi"):
        (work / "csrc" / "kernels" / f"{name}.cu").write_text("// edited\n")
    (work / "csrc" / "include" / "unused.h").unlink()
    cold = "\n".join(aiter_swap.plan(work, base, base, [*loaded, "mha_unknown_bf16"])["cold"])
    for why in (
        "csrc/include/unused.h: removed",
        f"rebuilds {MHA}, which is a variant of module_mha_batch_prefill",
        "rebuilds module_aiter_core, which registers pybind types",
        "rebuilds module_ffi, which is a ctypes module",
        "rebuilds mha_unknown_bf16, which has no recipe",  # every edit reaches it
    ):
        assert why in cold, why
    cold = "\n".join(aiter_swap.plan(work, base, base, [MD])["cold"])
    assert "csrc/kernels/ffi.cu: builds no aiter module this engine loaded" in cold


def decoded(tokens, logprobs, tops):
    """A greedy decode as bench._generate reads one."""
    return {"tokens": tokens, "logprobs": logprobs, "top": tops}


SEED_GATE = [decoded([5, 6], [-0.1, -0.3], [{5: -0.1}, {6: -0.3}])]
MOVED = [decoded([5, 6], [-0.6, -0.8], [{5: -0.6}, {6: -0.8}])]  # every logprob 0.5 nats off
FLIPPED = [decoded([5, 9], [-0.1, -0.31], [{5: -0.1}, {9: -0.31, 6: -0.32}])]  # a near tie
NAN_TOP = [decoded([5, 6], [-0.1, -0.3], [{5: NAN}, {6: -0.3}])]


def pair(value=110.0, gate=SEED_GATE, nll=2.0):
    """One round: the seed read 100 and NLL 2.0, the candidate `value` and `nll` (None: unread)."""
    cand = {"cases": {"d": value}, "gate": gate}
    if nll is not None:
        cand["nll"] = nll
    return {"seed": {"cases": {"d": 100.0}, "gate": SEED_GATE, "nll": 2.0}, "candidate": cand}


UNCHECKED = "the workload sets no gate.max_change: the decode is read, not checked"
READINGS = [  # (name, the row, what its reading holds)
    (
        "median-of-rounds",
        {"rounds": [pair(110.0), pair(90.0), pair(105.0)]},
        {"ok": True, "score": pytest.approx(1.05)},
    ),
    (
        "greedy-outputs-differ",
        {"min_match": 1.0, "rounds": [pair(), pair(gate=FLIPPED)]},
        {"ok": False, "gate_match": 0.0},
    ),
    ("nll-within-limit", {"rounds": [pair(nll=2.0003)]}, {"ok": True}),
    (
        "nll-worse",
        {"rounds": [pair(nll=2.004)]},
        {"ok": False, "refused": ["mean NLL moved +0.200% from the seed's (limit 0.10%)"]},
    ),
    ("nll-better", {"rounds": [pair(nll=1.996)]}, {"ok": False}),
    ("nll-unread", {"rounds": [pair(), pair(nll=None)]}, {"ok": False}),
    (
        "decode-moved",
        {"rounds": [pair(gate=MOVED)]},
        {"ok": False, "decode_change": pytest.approx(0.5)},
    ),
    (
        "decode-unchecked",
        {"max_decode_change": None, "rounds": [pair(gate=MOVED)]},
        {"ok": True, "warnings": [UNCHECKED]},
    ),
    ("nan-decode", {"rounds": [pair(), pair(gate=NAN_TOP)]}, {"ok": False}),
    ("nan-nll", {"rounds": [pair(), pair(nll=NAN)]}, {"ok": False}),
    (
        "none-ran",
        {"ran": {"watched": 1, "ran": [], "never": ["f"]}, "rounds": [pair(120.0)]},
        {"ok": False},
    ),
    (
        "none-ran-but-it-sets-values",  # which code no check watches may read
        {
            "ran": {"watched": 1, "ran": [], "never": ["helper"], "values": ["m.BLOCK_M"]},
            "rounds": [pair(120.0)],
        },
        {"ok": True},
    ),
    ("error", {"error": "boom", "rounds": []}, {"ok": False, "score": 0.0, "ratios": {}}),
]
DECODES = [  # (name, the seed's decode, the other, how far it moved)
    ("same", SEED_GATE, SEED_GATE, 0.0),
    ("near-tie-read-up-to-where-it-parts", SEED_GATE, FLIPPED, 0.01),
    (
        "moved-both-ways",
        SEED_GATE,
        [decoded([5, 6], [-0.12, -0.28], [{5: -0.12}, {6: -0.28}])],
        0.02,
    ),
    (
        "wrong-from-golden-json",
        SEED_GATE,
        [decoded([7, 7], [-0.5, -0.5], [{"7": -0.5, "5": -2.1}, {"7": -0.5}])],
        2.0,
    ),
    ("generated-nothing", SEED_GATE, [decoded([], [], [])], INF),
    ("stopped-early", SEED_GATE, [decoded([5], [-0.1], [{5: -0.1}])], INF),
    ("fewer-prompts", [*SEED_GATE, *SEED_GATE], SEED_GATE, INF),
    ("nan", SEED_GATE, NAN_TOP, NAN),
]


def test_a_reading_is_ok_only_within_every_gate():
    limits = {"min_match": 0.0, "max_decode_change": 0.04, "max_nll_change": 0.001}
    for name, row, want in READINGS:
        reading = verdict.reading({**limits, **row})
        assert {k: reading.get(k) for k in want} == want, name
    for name, seed, other, moved in DECODES:
        assert bench.decode_change(seed, other) == pytest.approx(moved, nan_ok=True), name


QWEN = cm.Model("Qwen/Qwen3-30B-A3B", 48, 2048, 32, 4, 128, 128, 128, 8, 768, 151936)
# 2 layers; hidden 4; 2 query heads and 1 KV head of width 2; 2 experts of width 1, top-1
TOY = cm.Model("toy", 2, 4, 2, 1, 2, 2, 2, 1, 1, 8)
FLAT = {"flops": 1e3, "hbm_bw": 1e3, "hbm_bytes": 1e9, "domain": 8, "topology": "full_mesh"}
FLAT["link_bw"] = 1e30  # collectives take no time
TIMED = {**FLAT, "fit": {op: {"alpha": 1.0, "bw": 1e30} for op in ("all_reduce", "all_gather")}}
UNIFORM2 = cm.zipf(2, 1, 0.0)
MESH = {"domain": 8, "topology": "full_mesh", "link_bw": 7e9, "alpha_hop": 1e-6}  # 7 GB/s links
SWITCH = {"topology": "switch", "link_bw": 1e9, "alpha_hop": 0.0}
TORUS = {"topology": "torus", "torus": [4, 4, 4], "link_bw": 6e9, "alpha_hop": 1e-6}
MEASURED = {
    "curves": {"all_reduce": {"2": [[1e3, 1e-5], [1e5, 1e-4]]}},
    "fit": {"all_gather": {"alpha": 2e-5, "bw": 1e9}},
}
A2A = {"domain": 8, "fit": {"all_to_all": {"alpha": 0.0, "bw": 1e9}}, "nic_bw": 1e8}
SHAPE = {
    "prefill": [{"tokens": 2048, "requests": 8}],
    "decode": [
        {"concurrency": 1, "prompt_tokens": 512, "max_tokens": 128},
        {"concurrency": 32, "prompt_tokens": 512, "max_tokens": 128},
    ],
}
SMALL = {
    "prefill": [{"tokens": 1000, "requests": 2}],
    "decode": [{"concurrency": 4, "prompt_tokens": 100, "max_tokens": 50}],
}
SMALL_READ = {
    "cases": {"prefill_1000": 10000.0, "decode_c4": 50.0},
    "stats": {"prefill_1000": {"ttft_s": 0.1}},
}
F_PAIR, EXPERT_BYTES = 6 * 2048 * 768, 3 * 2048 * 768 * 2  # one (token, expert) pair; one expert
ONE = cm.Scheme(1, 1, 1, "ep")
ROWS = [cm.Row(cm.Scheme(n, n, 1, "ep"), 8, 0.1, s) for n, s in ((4, 1.00), (2, 1.04), (1, 1.10))]


def model(**kw):
    """A one-layer model of width 1 with `kw`'s attention."""
    return cm.Model("m", 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, **kw)


def toy_pass(spec, scheme, phase, c=1):
    """One pass of TOY: c requests of 3 tokens after 2 cached, under UNIFORM2 routing."""
    return cm.pass_time(TOY, spec, scheme, phase, c, 3, 2, UNIFORM2)


WORKED = [  # (name, a value the model computes, the value by hand)
    # D.1, eqs 7 to 13: query-key pairs and KV bytes
    ("causal-1+2+3+4", lambda: cm.pairs(4, 0, math.inf), 10),
    ("decode-sees-cache-and-itself", lambda: cm.pairs(1, 100, math.inf), 101),
    ("capped-at-m-keys", lambda: cm.pairs(4, 2, 5), 17),
    (
        "window-and-sparse-cache",
        lambda: cm.layer_pairs(model(window=5, ratio=4, select=2), 4, 10),
        4 * 5 + 4 * 8 / 4,  # the window, and the top-s entries of r tokens over r
    ),
    ("kv-bf16-k-v", lambda: cm.kv_stored(QWEN, 1000, 4), 1000 * 2 * 4 * 256),
    ("kv-window", lambda: cm.kv_stored(model(window=100), 1000, 1), 2 * 100 * 2),
    ("kv-reads-s", lambda: cm.kv_read(model(ratio=4, select=64), 1000, 1), 2 * 64 * 2),
    # D.2: routed experts
    ("zipf-0-uniform", lambda: cm.zipf(128, 8, 0.0)[5], pytest.approx(8 / 128)),
    ("zipf-sums-to-k", lambda: cm.zipf(128, 8, 2.0).sum(), pytest.approx(8)),
    ("max-of-two-coins", lambda: cm.max_experts(np.array([[0.5], [0.5]])), pytest.approx(0.75)),
    ("max-pairs-coins", lambda: cm.max_pairs(1, np.array([0.5, 0.5])), pytest.approx(0.75)),
    (
        "moe-tp-no-imbalance",
        lambda: cm.moe_load(QWEN, cm.Scheme(4, 4, 1, "tp"), 64, cm.zipf(128, 8, 0.0)),
        pytest.approx((F_PAIR * 64 * 8 / 4, EXPERT_BYTES * 128 * (1 - (1 - 1 / 16) ** 64) / 4)),
    ),
    (
        "moe-ep-waits-for-its-busiest",  # above the mean rank's share: the busiest rank's
        lambda: 1 / 4
        < cm.moe_load(QWEN, cm.Scheme(4, 1, 4, "ep"), 64, cm.zipf(128, 8, 0.0))[0]
        / (F_PAIR * 64 * 8)
        < 1 / 3,
        True,
    ),
    # D.3, eqs 14 to 16: collectives
    (
        "mesh-all-links",
        lambda: cm.comm_time(MESH, "all_reduce", 1e6, 8),
        pytest.approx(1e-6 + 1e6 * 1.75 / 7e9),
    ),
    ("switch-rs-ag", lambda: cm.comm_time(SWITCH, "all_reduce", 1e6, 4), pytest.approx(1.75e-3)),
    (
        "torus-2x2x2",
        lambda: cm.comm_time(TORUS, "all_gather", 6e6, 8),
        pytest.approx(3e-6 + 6e6 * 7 / 8 / 6e9),
    ),
    (
        "curve-log-log",
        lambda: cm.comm_time(MEASURED, "all_reduce", 1e4, 2),
        pytest.approx(math.sqrt(1e-9)),
    ),
    (
        "eq14-fit",
        lambda: cm.comm_time(MEASURED, "all_gather", 1e6, 2),
        pytest.approx(2e-5 + 0.5e-3),
    ),
    (
        "a2a-nic-and-links-at-once",
        lambda: cm.a2a_time(A2A, "decode", 1e6, 16, 8),
        pytest.approx(max(0.5e6 * 7 / 8 / 1e9, 0.5e6 / 1e8)),
    ),
    (
        "a2a-over-pcie",
        lambda: cm.a2a_time({**A2A, "pcie": True}, "decode", 1e6, 16, 8),
        pytest.approx(0.5e6 * 7 / 8 / 1e9 + 0.5e6 / 1e8),
    ),
    # eqs 1 to 6: a pass, chip-seconds, tokens per minute
    (
        "decode-larger-of-compute-and-memory",
        # FLOPs: projections and router 2 * 56, attention 2 * 5 pairs * 2 heads * 4, an expert
        # 24; bytes: weights 2 * 56, KV 2 * 4 tokens * 4, the expected expert 24
        lambda: toy_pass(FLAT, ONE, "decode"),
        pytest.approx(2 * max(0.216, 0.168)),
    ),
    (
        "prefill-compute-bound",  # 2 * 3 * 56 + 2 * 6 * 2 * 4 + 3 * 24: compute alone
        lambda: toy_pass(FLAT, ONE, "prefill"),
        pytest.approx(2 * 0.504),
    ),
    (
        "tp-collectives",  # attention TP's and expert TP's all-reduce, per layer
        lambda: toy_pass(TIMED, cm.Scheme(2, 2, 1, "tp"), "decode")
        - toy_pass(FLAT, cm.Scheme(2, 2, 1, "tp"), "decode"),
        pytest.approx(2 * 2),
    ),
    ("qwen3-30b-weights", lambda: cm.weight_bytes(QWEN, ONE), pytest.approx(2 * 30.53e9, rel=1e-3)),
    (
        "kv-capacity",
        lambda: cm.c_memory(QWEN, cm.MI355X, ONE, 2000),
        int((288e9 - cm.weight_bytes(QWEN, ONE)) // (48 * 2 * 4 * 256 * 2000)),
    ),
    (
        "weights-do-not-fit",
        lambda: cm.c_memory(QWEN, {**cm.MI355X, "hbm_bytes": 1e9}, ONE, 2000),
        0,
    ),
    ("fewer-chips-within-eps", lambda: [cm.choose(ROWS, e).scheme.n for e in (0.05, 0)], [2, 4]),
    (
        "eq6-tpm",
        lambda: cm.tpm((1000, 200), cm.Row(ONE, 1, 0.1, 0.1), cm.Row(ONE, 1, 0.1, 0.5)),
        pytest.approx(60 * 1200 / 0.6),
    ),
    # parallelism.py: a shape's ISL and OSL, the shortlist's length, a reading's score, flags
    ("isl-osl", lambda: parallelism.traffic(SHAPE), (round((8 * 2048 + 33 * 512) / 41), 128)),
    ("top-k", lambda: [parallelism.top_k((1.5, t)) for t in (40, 60, 61, 150)], [3, 3, 5, 5]),
    (
        "score",  # 2000 prompt tokens at 10000/s on 2 chips: 0.4 chip-s; 4 x 50 in 1 s on 2: 2
        lambda: parallelism.score(SMALL, SMALL_READ, 2, (1.5, 40.0)),
        {"tpm": pytest.approx(60 * 2200 / 2.4), "misses": []},
    ),
    (
        "vllm-flags",
        lambda: parallelism.server_args(cm.Scheme(4, 2, 2, "ep"), "vllm", []),
        ["--tensor-parallel-size", "2", "--data-parallel-size", "2", "--enable-expert-parallel"],
    ),
    (
        "sglang-flags",  # attention DP's default memory share can leave none to capture graphs in
        lambda: parallelism.server_args(cm.Scheme(4, 1, 4, "tp"), "sglang", []),
        ["--tp-size", "4", "--attn-dp-size", "4", "--mem-fraction-static", "0.8"],
    ),
]


def test_the_cost_model_on_cases_worked_out_by_hand():
    for name, value, want in WORKED:
        assert value() == want, name


def test_a_deployment_is_the_run_s_verified_state(tmp_path):
    pristine, out, state = tmp_path / "pristine", tmp_path / "out", tmp_path / "state"
    write(pristine, {"vllm/a.py": "X = 1\n", "aiter/aiter/__init__.py": "", "aiter/csrc/k.cu": ""})
    built(pristine / "vllm" / "_C.so", "_C")  # compiled code: linked into every copy
    built(pristine / "aiter" / "aiter" / "jit" / "module_k.so", "module_k")
    config = {"state": str(state), "engine": "vllm", "pristine": str(pristine)}
    config["traffic"] = str(tmp_path / "traffic.json")
    write(tmp_path, {"config.json": json.dumps(config), "traffic.json": "{}"})
    compiler = continual.Compiler(tmp_path / "config.json")

    seed, final = tmp_path / "seed", tmp_path / "final"  # a run's workspaces, as tasks.seed copies
    for tree in (seed, final):
        candidates.copy_tree(pristine, tree, "vllm")
    edits = {"vllm/a.py": "X = 2", "vllm/empty.py": "", "aiter/csrc/k.cu": "edited\n"}
    write(final, edits)  # a.py without a newline at the end
    blob = bytes(range(256))
    (final / "vllm" / "table.bin").write_bytes(blob)
    for name, lib in (("vllm-pr", "vllm/_C.so"), ("sglang-pr", "aiter/aiter/jit/module_k.so")):
        graded = tmp_path / name  # a grade's copy of the state keeps the links to compiled code
        snapshot.copy(final, graded, task.config(TASKS / name))
        assert (graded / lib).is_symlink(), name
    write(out, {"patch.diff": continual.tree_diff(seed, final, "vllm", "aiter")})

    folder = state / "deployments" / "k"
    (out / "result.json").write_text(json.dumps({"summary": {"verdict": "VOID"}}))
    with pytest.raises(SystemExit, match="verified nothing"):
        compiler.record("k", str(pristine), str(out))
    assert not folder.exists() and not folder.with_name(".k.new").exists()
    for said in ("FLOOR", "OK"):  # FLOOR: the control's state, or the seed's
        (out / "result.json").write_text(json.dumps({"summary": {"verdict": said}}))
        compiler.record("k", str(pristine), str(out))
        assert json.loads((folder / "deployment.json").read_text())["verdict"] == said
        tree = folder / "tree"
        assert {rel: (tree / rel).read_text() for rel in edits} == edits, said
        assert (tree / "vllm" / "table.bin").read_bytes() == blob, said
    assert (tree / "vllm" / "_C.so").is_symlink()
    aiter, pr = (folder / "aiter.diff").read_text(), (folder / "pr.diff").read_text()
    assert "--- a/csrc/k.cu\n" in aiter and "+edited" in aiter and "vllm" not in aiter
    assert "vllm/table.bin" in pr and "aiter" not in pr and ".so" not in pr + aiter


DIFF = """\
--- a/sglang/srt/a.py
+++ b/sglang/srt/a.py
@@ -1,3 +1,3 @@
 x = 1
--- a/looks/like/a/header
+++ b/looks/like/a/header
 z = 3
--- /dev/null
+++ b/sglang/srt/new.py
@@ -0,0 +1,2 @@
+def f():
+    return 1
\\ No newline at end of file
"""


def git(cwd, *args):
    cmd = ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args]
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout


def test_a_pr_diff_applies_at_its_ref_and_onto_main_file_by_file(tmp_path):
    mapped, files = prcheck.map_paths(DIFF, "python/")  # SGLang's package is under python/
    lines = mapped.splitlines()
    assert lines[:2] == ["--- a/python/sglang/srt/a.py", "+++ b/python/sglang/srt/a.py"]
    assert lines[4:6] == ["--- a/looks/like/a/header", "+++ b/looks/like/a/header"]  # hunk lines
    assert files == {
        "python/sglang/srt/a.py": {"status": "modified", "added": 1, "removed": 1},
        "python/sglang/srt/new.py": {"status": "added", "added": 2, "removed": 0},
    }

    upstream, old, new = tmp_path / "upstream", tmp_path / "old", tmp_path / "new"
    package = upstream / "python" / "sglang"
    write(package, {f"{name}.py": f"{name} = 1\nkeep = 0\n\n\n\nend = 1\n" for name in "abcd"})
    git(upstream, "init", "-q", "-b", "main")
    git(upstream, "add", ".")
    git(upstream, "commit", "-qm", "base")
    git(upstream, "tag", "v1")
    shutil.copytree(package, old / "sglang")  # the engine's installed package: a deployment's seed
    edited = {f"{name}.py": f"{name} = 2\nkeep = 0\n\n\n\nend = 1\n" for name in "abcd"}
    write(new / "sglang", {**edited, "e.py": "e = 1\n", "empty.py": ""})
    (new / "sglang" / "table.bin").write_bytes(bytes(range(256)))
    (package / "a.py").write_text("a = 9\nkeep = 0\n\n\n\nend = 1\n")  # main moves on
    (package / "b.py").write_text("b = 1\nkeep = 0\n\nx = 0\n\nend = 1\n")
    (package / "c.py").unlink()
    git(upstream, "commit", "-qam", "main moves on")

    src = tmp_path / "work" / "src"
    ref = prcheck.checkout(f"file://{upstream}", "v1", src)
    assert ref == git(upstream, "rev-parse", "v1").strip()
    mapped, files = prcheck.map_paths(continual.tree_diff(old, new, "sglang"), "python/")
    subprocess.run(["git", "apply", "--index", "-"], cwd=src, input=mapped, text=True, check=True)
    main = prcheck.try_main(src, tmp_path / "work" / "main", files)
    assert {p.removeprefix("python/sglang/"): r["result"] for p, r in main["files"].items()} == {
        "a.py": "conflicts",
        "b.py": "merges",
        "c.py": "fails",
        "d.py": "applies",
        "e.py": "applies",
        "empty.py": "applies",
        "table.bin": "applies",
    }
    assert main["commit"] == git(upstream, "rev-parse", "main").strip()


SEED_CASES = {"prefill_2048": 1000.0, "decode_c1": 100.0}


def row(score=1.0, ok=True, nll=0.0002, decode=0.001, gates=None, seed_speed=1.0, error=None):
    """A submit's results.jsonl row; `gates`, the seed's greedy outputs in each round."""
    cases = {k: v * seed_speed for k, v in SEED_CASES.items()}
    gates = gates or [["a", "b"], ["a", "b"]]
    rounds = [{"seed": {"gate": [{"tokens": t} for t in g], "cases": cases}} for g in gates]
    out = {"score": score, "ok": ok, "ratios": dict.fromkeys(SEED_CASES, score), "rounds": rounds}
    out.update(total_s=60.0, swaps=[{"swap_s": 0.02, "capture_s": 5.0}] * 4, gate_match=1.0)
    out.update(nll_change=nll, decode_change=decode)
    if error:
        out.update(error=error, ratios={}, score=0.0, ok=False, rounds=[])
    return out


def report(fresh_slow=0.80):
    """What run() reads before the submits: a fresh engine on the slow edit reads `fresh_slow`."""
    return {
        "fresh_seed": {"cases": dict(SEED_CASES), "ready_s": 50.0, "measure_s": 20.0},
        "fresh_slow": {"cases": {k: v * fresh_slow for k, v in SEED_CASES.items()}},
        "grade": {"grade_s": 120.0, "start_s": 95.0, "measure_s": 20.0},
    }


def rows(**kinds):
    """A trustworthy engine's submits: the NLL misses the decode edit, the decode check sees it."""
    out = {"noop": [row(1.002), row(0.998), row(1.001)], "slow": [row(0.81)]}
    out.update(numeric=[row(0.99, ok=False, nll=0.02)], decode=[row(0.99, decode=0.4)])
    return {**out, "revert": [row(1.0)], **kinds}


NOISY = [row(1.002, ok=False, nll=0.0025), row(0.999, nll=0.0007), row(1.0, nll=0.0005)]
JUDGED = [  # (name, the fresh engine's reading of the slow edit, the submits rows() lacks, failed)
    ("trusted", 0.80, {}, []),
    ("the-slow-edit-never-ran", 0.80, {"slow": [row(0.999)]}, ["slow"]),
    ("a-restart-reads-it-otherwise", 0.95, {}, ["slow"]),
    ("the-gate-let-an-error-through", 0.80, {"numeric": [row(1.0)]}, ["numeric"]),
    (
        "the-error-is-within-the-nll-noise",
        0.80,
        {"noop": NOISY, "numeric": [row(0.9, ok=False, nll=0.005)]},
        ["numeric"],
    ),
    ("decode-under-the-floor", 0.80, {"decode": [row(0.99, decode=0.01)]}, ["decode"]),
    ("the-seed-reads-slower-after", 0.80, {"revert": [row(0.9)]}, ["revert"]),
    ("other-outputs-after", 0.80, {"revert": [row(gates=[["a", "b"], ["a", "x"]])]}, ["revert"]),
    ("the-seed-itself-slowed", 0.80, {"revert": [row(seed_speed=0.9)]}, ["revert"]),
    ("too-noisy-to-trust", 0.80, {"noop": [row(1.05), row(1.0), row(1.0)]}, ["noop"]),
    (
        "noop-broke",  # nothing to compare against
        0.80,
        {"noop": [row(error="RuntimeError: boom"), row(), row()]},
        ["noop", "slow", "revert"],
    ),
]


def test_selftest_trusts_hot_swaps_only_within_the_limits_it_measures():
    for name, fresh_slow, submits, failed in JUDGED:
        r = report(fresh_slow)
        r.update(selftest.judge(r, rows(**submits)))
        assert r["failed"] == failed, name
        assert r["verdict"] == ("grade fresh" if failed else "trusted"), name

    r = report()  # the limits cover what unchanged code moves within and across engines
    r.update(selftest.judge(r, rows()))
    assert r["recommend"] == {
        "min_effect": pytest.approx(0.006),  # 3 x the no-op submits' 0.2%
        "max_nll_change": pytest.approx(0.0006),
        "max_decode_change": selftest.MIN_DECODE_LIMIT,
        "max_contamination": selftest.MIN_CONTAMINATION,
    }
    probe = {"prefix": 0.010, "batch": 0.012, "reuse": 0.0, "prefix_cached": 1.0}
    moved = [decoded([5, 6], [-0.12, -0.32], [{5: -0.12}, {6: -0.32}])]
    r["fresh_seed"].update(nll=2.0, gate=SEED_GATE, contamination=[probe, probe])
    r["fresh_slow"].update(nll=2.002, gate=moved, contamination=[{**probe, "batch": 0.032}])
    r.update(selftest.judge(r, rows(noop=NOISY)))
    assert r["recommend"]["max_nll_change"] == pytest.approx(0.0075)  # 3 x the noisiest no-op
    assert r["recommend"]["max_decode_change"] == pytest.approx(0.06)  # 3 x the other engine's
    assert r["recommend"]["max_contamination"] == pytest.approx(0.06)  # 3 x its 0.02 spread
    assert r["verdict"] == "trusted" and r["checks"]["noop"]["workload_limit_too_tight"]


REPORT = {
    "verdict": "trusted",
    "failed": [],
    "recommend": {
        "min_effect": 0.012,
        "max_nll_change": 0.0006,
        "max_decode_change": 0.03,
        "max_contamination": 0.027,
    },
    "cost": {"submit_s": 70},
}


def goal(task):
    """A task's prompt.system_message, unwrapped."""
    config = yaml.safe_load((task / "config.yaml").read_text())
    return " ".join(config["prompt"]["system_message"].split())


def test_newtask_carries_the_selftest_verdict_and_limits(tmp_path, monkeypatch):
    for name in newtask.TEMPLATES.values():
        shutil.copytree(TASKS / name, tmp_path / name, ignore=shutil.ignore_patterns(*newtask.SKIP))
    monkeypatch.setattr(newtask, "TASKS", tmp_path)
    monkeypatch.setattr(newtask, "_version", lambda engine: "9.9.9")
    for engine in newtask.TEMPLATES:
        task = newtask.make(f"{engine}-new", engine, "org/new-model", ["--tp", "2"], REPORT)
        serve = json.loads((task / "serve.json").read_text())
        assert serve == {"model": "org/new-model", "server_args": ["--tp", "2"], "selftest": REPORT}
        spec = json.loads((task / "workload.json").read_text())
        limits = {section: spec[section]["max_change"] for section in newtask.LIMITS}
        assert limits == {section: REPORT["recommend"][k] for section, k in newtask.LIMITS.items()}
        prompt = goal(task)
        assert f"Make org/new-model serve faster under {launch.NAMES[engine]} 9.9.9" in prompt
        assert "more than 0.06% from the seed's" in prompt and "work/yardstick/run" in prompt

        untrusted = {**REPORT, "verdict": "grade fresh", "failed": ["slow"]}
        task = newtask.make(f"{engine}-untrusted", engine, "org/new-model", report=untrusted)
        prompt = goal(task)
        assert not (task / "seed").exists() and "work/yardstick" not in prompt
        assert prompt.endswith("cannot be trusted (slow).") and newtask.NO_YARDSTICK in prompt
