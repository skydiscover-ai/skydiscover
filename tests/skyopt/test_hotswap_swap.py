"""hotswap on one rank of each engine: patches, swaps and reverts, refusals, the startup patch, the
SGLang server, kernel traces, and reach. CPU only: fakes stand in for vLLM, SGLang and torch."""

import asyncio
import enum
import importlib
import json
import sys
import types
import urllib.error
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from skydiscover.skyopt.hotswap import (
    aiter_swap,
    engine,
    ext,
    patch,
    reach,
    sglang_ext,
    sglang_server,
    swap,
)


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

    def __init__(self, ops, speculative=None):
        model = Model(ops)
        manager = SimpleNamespace(release_graphs=lambda: None)
        self.model_runner = SimpleNamespace(get_model=lambda: model, cudagraph_manager=manager)
        self.vllm_config = SimpleNamespace(speculative_config=speculative)
        self.captures = 0

    def _hotswap_capture(self, runner):
        self.captures += 1


class SglangRank(sglang_ext.HotSwap):
    """An SGLang scheduler of one TP rank, idle once `busy` checks have passed."""

    def __init__(self, ops, world_size=1):
        runner = SimpleNamespace(model=Model(ops), decode_cuda_graph_runner=None)
        runner.prefill_cuda_graph_runner = None
        self.tp_worker = SimpleNamespace(model_runner=runner)
        self.tp_group = SimpleNamespace(world_size=world_size, rank_in_group=0)
        self.busy = 0
        self.captures = 0

    def is_fully_idle(self):
        self.busy -= 1
        return self.busy < 0

    def _hotswap_recapture(self):
        self.captures += 1


@pytest.fixture
def ranks(monkeypatch):
    """ranks(engine, **kw): a rank of `engine` whose `ops` hold a pinned op, a lazy one, and on
    SGLang one kept as a module global, as sglang.kernels.ops keeps RMSNorm. Each is reverted
    after the test, so no candidate's patches outlive it."""
    monkeypatch.setattr(sglang_ext, "_memory", dict)  # it reads the GPU
    made = []

    def make(engine, **kw):
        ops = [Op(pin="forward_native"), Op()]
        if engine == "vllm":
            rank = VllmRank(ops, **kw)
        else:
            shared = types.ModuleType("sglang.fake_ops")
            shared.SHARED = Op()
            monkeypatch.setitem(sys.modules, shared.__name__, shared)
            rank = SglangRank(ops, **kw)
            ops = ops + [shared.SHARED]
        rank.ops = ops
        made.append(rank)
        return rank

    yield make
    for rank in made:
        rank.hotswap_revert()


@pytest.fixture(params=["vllm", "sglang"])
def rank(request, ranks):
    return ranks(request.param)


def candidate(path, value):
    path.write_text(
        f"import {__name__} as t\n"
        f"PATCHES = [(t.Op, 'forward_hip', lambda s: {value!r}), "
        f"(t.Op, 'forward_native', lambda s: {value!r})]\n"
    )
    return str(path)


MALFORMED = [
    ("X = 1", "PATCHES must be a list"),
    ("PATCHES = [(1, 2)]", "bad PATCHES entry"),
    ("import os\nPATCHES = [(os, 'no_such_name', 0)]", "no attribute"),
]
ENGINE = "def select_backend():\n    return 'triton'\n\ndef forward(x):\n    return x\n"


def test_a_patch_puts_back_what_it_replaced_and_reach_names_what_it_put_in_place(
    tmp_path, monkeypatch
):
    for body, why in MALFORMED:
        (tmp_path / "cand.py").write_text(body)
        with pytest.raises(ValueError, match=why):
            patch.load(tmp_path / "cand.py")

    class Owner(Base):  # the test's own, so that no patch outlives it
        def g(self):
            return "seed"

    class Member(enum.Enum):  # refuses a setattr
        X = 1

    mod = types.ModuleType("m")
    mod.k = 1
    undo = patch.apply(
        [(Owner, "f", lambda self: "cand"), (Owner, "g", patch.ABSENT), (mod, "k", 2)]
    )
    try:
        assert Owner().f() == "cand" and not hasattr(Owner, "g") and mod.k == 2
    finally:
        patch.revert(undo)
    assert "f" not in vars(Owner) and Owner().f() == "base"  # the inherited one again
    assert Owner().g() == "seed" and mod.k == 1
    with pytest.raises(AttributeError):  # the patches before it come back
        patch.apply([(Owner, "g", lambda self: "cand"), (Member, "X", 2)])
    assert Owner().g() == "seed"
    undo = patch.apply([(Owner, "g", lambda self: "cand")])
    with pytest.raises(AttributeError):  # a revert puts back what it can, then raises
        patch.revert([*undo, (Member, "X", 2)])
    assert Owner().g() == "seed"

    m = types.ModuleType("fake_engine")
    exec(ENGINE, vars(m))
    m.LIMIT = 64

    class Norm:
        def forward_cuda(self, x):
            return x

        @staticmethod
        def helper():
            return 0

    undo = [
        ("code", m.select_backend, m.select_backend.__code__),
        ("code", m.forward, m.forward.__code__),
        ("patches", patch.apply([(m, "Norm", Norm), (m, "LIMIT", 128)])),
    ]
    watched = ["forward", Norm.forward_cuda.__qualname__, Norm.helper.__qualname__]
    assert sorted(reach.functions(undo).values()) == sorted([*watched, "select_backend"])
    assert reach.values(undo) == ["fake_engine.LIMIT"]
    if hasattr(sys, "monitoring"):  # Python 3.12
        assert reach.watch(reach.functions(undo), reach.values(undo))
        m.forward(1)
        m.Norm().forward_cuda(1)
        assert reach.ran() == {
            "watched": 4,
            "ran": sorted(watched[:2]),
            "never": sorted(["select_backend", watched[2]]),
            "values": ["fake_engine.LIMIT"],
            "files": [],
            "monitoring": True,
        }
        reach.watch(reach.functions(undo))  # the next submit's swap: a first call counts again
        assert reach.ran()["ran"] == []
        m.forward(2)
        assert reach.ran()["ran"] == ["forward"]
        monkeypatch.delattr(sys, "monitoring")
    assert not reach.watch({}, ["m.X"]) and reach.ran()["monitoring"] is False


DRAFTS = [  # (engine, its draft, why a swap is refused)
    ("vllm", SimpleNamespace(method="eagle"), "speculative decoding .eagle."),
    ("vllm", SimpleNamespace(method="mtp"), "speculative decoding .mtp."),
    ("vllm", SimpleNamespace(method="ngram"), None),  # no draft model: swaps reach it all
    ("sglang", object(), "speculative decoding runs a draft worker"),
]


def test_a_swap_reaches_every_op_and_a_broken_candidate_or_a_draft_model_leaves_the_seed(
    rank, ranks, tmp_path
):
    for op in rank.ops:
        op()  # each caches its bound forward
    good = candidate(tmp_path / "good.py", "cand")
    assert rank.hotswap_apply(good)["patches"] == 2
    assert [op() for op in rank.ops] == ["cand"] * len(rank.ops) and rank.captures == 1
    assert not [name for name in sys.modules if name.startswith("hotswap_candidate")]

    candidate(tmp_path / "good.py", "again")  # an edit within the second: read afresh
    rank.hotswap_apply(good)
    assert [op() for op in rank.ops] == ["again"] * len(rank.ops)

    (tmp_path / "bad.py").write_text("raise RuntimeError('broken candidate')")
    with pytest.raises(RuntimeError, match="broken candidate"):
        rank.hotswap_apply(str(tmp_path / "bad.py"))
    assert [op() for op in rank.ops] == ["seed"] * len(rank.ops) and rank.captures == 3
    assert rank.hotswap_status()["live"] is None

    rank.hotswap_apply(good)
    assert rank.hotswap_status()["live"] == good
    assert rank.hotswap_revert()["live"] is None
    assert [op() for op in rank.ops] == ["seed"] * len(rank.ops)

    noop = tmp_path / "noop.py"
    noop.write_text("PATCHES = []")
    engine = "vllm" if isinstance(rank, VllmRank) else "sglang"
    for name, draft, refused in (row for row in DRAFTS if row[0] == engine):
        drafted = ranks(name, speculative=draft) if name == "vllm" else ranks(name)
        if name == "sglang":
            drafted.draft_worker = draft
        if refused is None:
            assert drafted.hotswap_apply(str(noop))["live"] == str(noop)
        else:
            for apply, arg in (
                (drafted.hotswap_apply, noop),
                (drafted.hotswap_apply_tree, tmp_path),
            ):
                with pytest.raises(ValueError, match=f"needs a cold start: {refused}"):
                    apply(str(arg))
            assert drafted.captures == 0
        assert drafted.hotswap_revert()["live"] is None


@pytest.fixture
def packages(tmp_path, monkeypatch):
    """packages(name, ops, **files): package `name` live from tmp_path; returns its ops module."""
    names = []

    def make(name, ops, **files):
        root = tmp_path / f"{name}-base"
        (root / name).mkdir(parents=True)
        for rel, text in {"__init__.py": "", "ops.py": ops, **files}.items():
            (root / name / rel).write_text(text)
        monkeypatch.syspath_prepend(str(root))
        names.append(name)
        return importlib.import_module(f"{name}.ops")

    yield make
    for name in [n for n in sys.modules if n.split(".")[0] in names]:
        del sys.modules[name]


SEED_F = "def f():\n    return 'seed'\n"
STATIC = "\n\nclass N:\n    @staticmethod\n    def h():\n        return {!r}\n"
GROUP = """import types

LOCAL_RANK = 0


def get_world_group():
    return types.SimpleNamespace(local_rank=LOCAL_RANK)
"""


def test_a_source_edit_swaps_in_and_out(rank, packages, tmp_path):
    package = "vllm" if isinstance(rank, VllmRank) else "sglang"
    group = {"distributed.py": GROUP} if package == "vllm" else {}  # the rank's local_rank
    ops = packages(package, SEED_F + STATIC.format("seed"), **group)
    work = tmp_path / "work"
    (work / package).mkdir(parents=True)
    (work / package / "ops.py").write_text(SEED_F.replace("seed", "cand") + STATIC.format("cand"))
    assert rank.hotswap_apply_tree(str(work))["live"] == str(work) and ops.f() == "cand"
    if hasattr(sys, "monitoring"):
        assert rank.hotswap_python_reach()["ran"] == ["f"]
    assert ops.N.h() == "cand"  # a staticmethod's body too
    assert sorted(reach.functions(rank._hotswap_tree_undo).values()) == ["N.h", "f"]
    assert sum(rank.hotswap_status()["tree_changes"].values()) == 2
    rank.hotswap_revert()
    assert (ops.f(), ops.N.h()) == ("seed", "seed")
    assert not any(rank.hotswap_status()["tree_changes"].values())

    if package == "vllm":  # another rank of the host writes the edit's files into the tree
        importlib.import_module("vllm.distributed").LOCAL_RANK = 1
        (work / package / "table.json").write_text("{}")
        assert rank.hotswap_apply_tree(str(work))["live"] == str(work)
        assert not (Path(ops.__file__).parent / "table.json").exists()
        rank.hotswap_revert()
        (work / package / "table.json").unlink()

    (work / package / "kernel.cu").write_text("")
    with pytest.raises(ValueError, match="needs a cold start: .*kernel.cu: not Python"):
        rank.hotswap_apply_tree(str(work))
    assert ops.f() == "seed" and rank.hotswap_status()["live"] is None


def test_an_sglang_source_edit_swaps_aiter_and_its_rebuilt_modules_with_it(
    ranks, packages, tmp_path
):
    ops = packages("sglang", SEED_F)
    aiter_ops = packages("aiter", SEED_F.replace("f()", "g()"))
    work = tmp_path / "work"
    (work / "sglang").mkdir(parents=True)
    (work / "sglang" / "ops.py").write_text("def f():\n    return 'cand'\n")
    (work / "aiter" / "aiter").mkdir(parents=True)
    (work / "aiter" / "aiter" / "ops.py").write_text("def g():\n    return 'cand'\n")
    modules = work / aiter_swap.MODULES_FILE  # what aiter_swap wrote for its builds
    candidate(modules, "built")
    s = ranks("sglang")

    def running():
        return ops.f(), aiter_ops.g(), Op().forward_hip()

    s.hotswap_apply_tree(str(work))
    assert running() == ("cand", "cand", "built")
    s.hotswap_revert()
    assert running() == ("seed", "seed", "seed")

    modules.write_text("raise RuntimeError('a build that does not load')")
    with pytest.raises(RuntimeError, match="does not load"):
        s.hotswap_apply_tree(str(work))
    assert running() == ("seed", "seed", "seed")

    (work / "aiter" / "aiter" / "tuned.csv").write_text("token,block_m\n")
    with pytest.raises(ValueError, match="aiter/tuned.csv: aiter reads it once per process"):
        s.hotswap_apply_tree(str(work))
    (work / "aiter" / "aiter" / "tuned.csv").unlink()
    (work / "sglang" / "table.json").write_text("{}")
    s.tp_group.world_size = 2
    with pytest.raises(ValueError, match="every rank would write its files"):
        s.hotswap_apply_tree(str(work))
    assert running() == ("seed", "seed", "seed")


WEIGHTS = [
    "model.embed_tokens.weight",
    "model.layers.0.self_attn.qkv_proj.weight",
    "model.language_model.layers.7.mlp.experts.w13_weight",
    "model.layers.8.mlp.gate.weight",
    "model.layers.47.input_layernorm.weight",
    "model.norm.weight",
    "lm_head.weight",
]
LOADERS = {  # each engine's default loader, as its extension skips absent layers there
    "vllm": ("vllm.model_executor.model_loader.default_loader", "get_all_weights"),
    "sglang": ("sglang.srt.model_loader.loader", "_get_all_weights"),
}


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_a_rank_starts_on_the_startup_patch_and_the_fast_tier_s_layers(
    engine, ranks, tmp_path, monkeypatch
):
    class Loader:
        def weights(self, model_config, model):
            yield from ((name, None) for name in WEIGHTS)

    class Scheduler:
        def handle_rpc_request(self, req):
            return "original"

    module, method = LOADERS[engine]
    setattr(Loader, method, Loader.weights)
    fakes = {module: {"DefaultModelLoader": Loader}}
    if engine == "sglang":  # what install() imports
        fakes["sglang.srt.managers.io_struct"] = {"RpcReqOutput": SimpleNamespace}
        fakes["sglang.srt.managers.scheduler"] = {"Scheduler": Scheduler}
    for name, attrs in fakes.items():
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            prefix = ".".join(parts[:i])
            monkeypatch.setitem(sys.modules, prefix, types.ModuleType(prefix))
        vars(sys.modules[name]).update(attrs)
    startup = tmp_path / "startup.py"
    startup.write_text(f"import {__name__} as t\nPATCHES = [(t.Base, 'f', lambda s: 'startup')]")
    monkeypatch.setenv(swap.STARTUP_PATCH, str(startup))
    monkeypatch.setenv(swap.LAYERS, "8")
    extension = ext if engine == "vllm" else sglang_ext
    cls = extension.HotSwap
    monkeypatch.setattr(cls, "_hotswap_startup", [])
    try:
        extension.install()  # what each rank runs before it builds the model
        if engine == "sglang":
            assert hasattr(Scheduler, "hotswap_apply")
            assert Scheduler().handle_rpc_request(SimpleNamespace(method="get_load")) == "original"
        rank = ranks(engine)
        noop = tmp_path / "noop.py"
        noop.write_text("PATCHES = []")
        rank.hotswap_apply(str(noop))
        rank.hotswap_revert()
        assert Base().f() == "startup" and rank.hotswap_status()["startup_patches"] == 1
    finally:
        patch.revert(cls._hotswap_startup)
    kept = [name for name, _ in getattr(Loader(), method)(None, None)]
    assert kept == WEIGHTS[:3] + WEIGHTS[5:]


class Socket:
    """SGLang's RPC socket, wired to one scheduler: each call is answered after a late reply to
    the call before it, as a call that timed out leaves one."""

    def __init__(self, scheduler):
        self.scheduler, self.replies = scheduler, []
        self.handle = sglang_ext._rpc_handler(lambda s, req: "original", SimpleNamespace)

    def send(self, req):
        late = {"call": req.parameters["call"] - 1, "results": [{"live": "/old.py"}]}
        self.replies.append(SimpleNamespace(success=True, message=json.dumps(late)))
        self.replies.append(self.handle(self.scheduler, req))

    def poll(self, ms):
        return bool(self.replies)


def test_the_sglang_server_runs_a_method_on_every_rank_once_they_are_idle(
    ranks, tmp_path, monkeypatch
):
    io = types.ModuleType("sglang.srt.managers.io_struct")
    io.RpcReqInput = SimpleNamespace
    io.sock_send = lambda socket, req: socket.send(req)
    io.sock_recv = lambda socket: socket.replies.pop(0)
    monkeypatch.setitem(sys.modules, io.__name__, io)
    monkeypatch.setattr(sglang_server, "BUSY_POLL_S", 0)
    s = ranks("sglang")
    rpc = sglang_server.Rpc()
    rpc.socket = Socket(s)
    noop = tmp_path / "noop.py"
    noop.write_text("PATCHES = []")

    sent = []

    def post(url, body, timeout):
        sent.append(body)
        return {"results": []}

    monkeypatch.setattr(engine.bench, "post", post)
    engine._rpc("http://x", "hotswap_apply", str(noop))
    name, params = sglang_server.collective_params(sent[0])  # the body engine.py sends
    s.busy = 2  # requests run: the swap waits
    status, results = asyncio.run(rpc.run(name, params))
    assert status == 200 and [r["live"] for r in results] == [str(noop)] and s.busy < 0
    s.busy = 1  # status needs no idle scheduler
    assert asyncio.run(rpc.run("status", {}))[1][0]["live"] == str(noop) and s.busy == 1

    status, results = asyncio.run(rpc.run("apply", {"path": str(tmp_path / "missing.py")}))
    assert status == 500 and "FileNotFoundError" in results[0]["error"]
    monkeypatch.setattr(sglang_server, "IDLE_S", 0)
    s.busy = 10**6
    assert asyncio.run(rpc.run("revert", {})) == (503, [{"busy": True}])
    for bad in ({"method": "hotswap_revert", "args": ["/c.py"]}, {"method": "save_remote_model"}):
        with pytest.raises(ValueError):
            sglang_server.collective_params(bad)

    def refuse(url, body, timeout):
        raise urllib.error.HTTPError(url, 500, "error", {}, BytesIO(b"needs a cold start: x"))

    monkeypatch.setattr(engine.bench, "post", refuse)
    with pytest.raises(RuntimeError, match="hotswap_apply: needs a cold start: x"):
        engine._rpc("http://x", "hotswap_apply", str(noop))  # the server's own reason


@pytest.fixture
def fake_profiler(monkeypatch):
    """torch.profiler, as kernels.py uses it: k1 ran twice (1 and 2 us), k2 once (4 us), and the
    runtime made one CPU call."""

    class Profile:
        def __init__(self, activities):
            pass

        def start(self):
            pass

        def stop(self):
            pass

        def events(self):
            cuda, cpu = SimpleNamespace(name="CUDA"), SimpleNamespace(name="CPU")
            seen = [("k1", cuda, 1.0), ("k1", cuda, 2.0), ("k2", cuda, 4.0), ("k1", cpu, 9.0)]
            return [
                SimpleNamespace(
                    name=n, device_type=d, time_range=SimpleNamespace(elapsed_us=lambda us=us: us)
                )
                for n, d, us in seen
            ]

    profiler = SimpleNamespace(profile=Profile, ProfilerActivity=SimpleNamespace(CUDA="cuda"))
    monkeypatch.setitem(sys.modules, "torch.profiler", profiler)


class Graphs:
    def can_run_graph(self, forward_batch):
        return True


def test_a_trace_sums_each_kernel_s_launches_and_gpu_time(rank, fake_profiler):
    graphs = Graphs()
    if isinstance(rank, SglangRank):
        rank.tp_worker.model_runner.decode_cuda_graph_runner = graphs
    assert rank.hotswap_trace_start() == {"tracing": True}
    if isinstance(rank, SglangRank):  # the profiler misses kernels a graph replays
        assert not graphs.can_run_graph("batch")
    assert rank.hotswap_trace_stop() == {"kernels": {"k1": [2, 3.0], "k2": [1, 4.0]}}
    assert graphs.can_run_graph("batch")
    with pytest.raises(RuntimeError, match="no kernel trace was started"):
        rank.hotswap_trace_stop()
