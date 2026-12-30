"""The SGLang counterpart of ext.py: swap a candidate into a live SGLang server's schedulers."""

from __future__ import annotations

import gc
import json
import logging
import sys
from pathlib import Path
from typing import Any

from . import kernels, swap

METHODS = (
    "hotswap_apply",
    "hotswap_apply_tree",
    "hotswap_revert",
    "hotswap_status",
    "hotswap_python_reach",
    "hotswap_trace_start",
    "hotswap_trace_stop",
)
SWAPS = METHODS[:3]  # the ones that need an idle scheduler
GRAPH_RUNNERS = ("prefill_cuda_graph_runner", "decode_cuda_graph_runner")
BREAKABLE = (
    "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph"
)
_GRAPH_POOL = None  # see _graph_pool()

logger = logging.getLogger(__name__)


class HotSwap(swap.Swapper):
    """Methods install() adds to SGLang's Scheduler: `self` is the scheduler of one TP rank."""

    tp_worker: Any  # the scheduler's, which SGLang sets
    tp_group: Any

    def hotswap_apply_tree(self, overlay: str) -> dict:
        """Swap in an edit of SGLang's source, and of aiter's under aiter/."""
        self._hotswap_check()
        packages = ["sglang"] + (["aiter"] if (Path(overlay) / "aiter" / "aiter").is_dir() else [])
        return self._hotswap_apply_tree(overlay, packages, files_ok=self.tp_group.world_size == 1)

    def hotswap_trace_start(self) -> dict:
        """Record the kernels this rank launches, with CUDA graphs off until trace_stop."""
        # the profiler does not reliably see the kernels a graph replays
        runners = _graph_runners(self.tp_worker.model_runner)
        for graphs in runners:
            graphs.can_run_graph = lambda forward_batch: False
        try:
            kernels.start()
        except BaseException:  # no trace_stop follows: the graphs serve again
            for graphs in runners:
                vars(graphs).pop("can_run_graph", None)
            raise
        return {"tracing": True}

    def hotswap_trace_stop(self) -> dict:
        """Stop recording: each kernel's launches and GPU time since hotswap_trace_start."""
        for graphs in _graph_runners(self.tp_worker.model_runner):
            vars(graphs).pop("can_run_graph", None)
        return {"kernels": kernels.stop()}

    def hotswap_status(self) -> dict:
        runner = self.tp_worker.model_runner
        graphs = {
            name.split("_")[0]: type(getattr(runner, name)).__name__ for name in GRAPH_RUNNERS
        }
        status = {"runner": type(runner).__name__, "graphs": graphs}
        status["tp_rank"] = self.tp_group.rank_in_group
        return {**self._hotswap_status(), **status, **_memory()}

    def _hotswap_check(self) -> None:
        if getattr(self, "draft_worker", None) is not None:
            raise ValueError(
                "needs a cold start: speculative decoding runs a draft worker, whose model and "
                "CUDA graphs a swap does not reach"
            )

    def _hotswap_ops(self) -> list:
        return _ops(self.tp_worker.model_runner.model)

    def _hotswap_recapture(self) -> None:
        _recapture(self.tp_worker.model_runner)


def run_scheduler_process(*args, **kwargs):
    """SGLang's scheduler process after install(): launch_server's run_scheduler_process_func."""
    install()
    from sglang.srt.managers.scheduler import run_scheduler_process

    return run_scheduler_process(*args, **kwargs)


def install() -> None:
    """Skip absent layers' weights, apply the startup patch, and extend SGLang's Scheduler."""
    swap.skip_absent_layers(
        "sglang.srt.model_loader.loader", "DefaultModelLoader", "_get_all_weights"
    )
    swap.apply_startup_patch(HotSwap)
    from sglang.srt.managers.io_struct import RpcReqOutput
    from sglang.srt.managers.scheduler import Scheduler

    for cls in reversed(HotSwap.__mro__):
        for name, value in vars(cls).items():
            if name.startswith(("hotswap_", "_hotswap_")):
                setattr(Scheduler, name, value)
    Scheduler.handle_rpc_request = _rpc_handler(Scheduler.handle_rpc_request, RpcReqOutput)


def _rpc_handler(handle_rpc_request, output_cls):
    """Scheduler.handle_rpc_request, replying to METHODS with one JSON result per rank."""

    def handle(self, recv_req):
        if recv_req.method not in METHODS:
            return handle_rpc_request(self, recv_req)
        params = dict(recv_req.parameters or {})
        call = params.pop("call", None)  # echoed, so the caller can drop a late reply
        if recv_req.method in SWAPS and not all(_gather(self, self.is_fully_idle())):
            result = {"busy": True}
        else:
            try:
                result = getattr(self, recv_req.method)(**params)
            except Exception as e:
                logger.exception("%s failed", recv_req.method)
                result = {"error": f"{type(e).__name__}: {e}"}
        results = _gather(self, result)
        ok = not any("error" in r for r in results)
        return output_cls(success=ok, message=json.dumps({"call": call, "results": results}))

    return handle


def _gather(scheduler, value) -> list:
    """`value` from every TP rank, in rank order; every rank calls this at the same point."""
    group = scheduler.tp_group
    if group.world_size == 1:
        return [value]
    import torch.distributed as dist

    out = [None] * group.world_size
    dist.all_gather_object(out, value, group=group.cpu_group)
    return out


def _recapture(runner) -> None:
    """Capture the prefill and decode graphs again, prefill first, into the swaps' one pool."""
    from sglang.srt.model_executor.runner import set_global_graph_memory_pool
    from sglang.srt.platforms import current_platform

    _release_graphs(runner, current_platform)
    _clear_breakable_capture()
    set_global_graph_memory_pool(_graph_pool().id)
    runner.init_prefill_cuda_graph()
    runner.init_decode_cuda_graph()
    current_platform.synchronize()


def _graph_runners(runner) -> list:
    return [g for name in GRAPH_RUNNERS if (g := getattr(runner, name, None)) is not None]


def _release_graphs(runner, platform) -> None:
    """Drop both phases' graphs, as an elastic-EP scale-up drops its decode graphs."""
    # ModelRunner.init_*_cuda_graph alone would capture new graphs beside the old ones
    import torch

    platform.synchronize()
    for name in GRAPH_RUNNERS:
        graphs = getattr(runner, name)
        if graphs is not None and graphs is not runner.eager_runner:
            graphs.backend.cleanup()
        setattr(runner, name, None)
    platform.synchronize()
    gc.collect()
    platform.empty_cache()
    # torch's pinned-memory allocator keeps a released graph pool until its cache is emptied,
    # and asserts (CachingHostAllocator.h, use_count > 0) when a capture reuses the pool's id.
    # Breakable prefill graphs (SGLang's default on CUDA) allocate pinned memory as they capture.
    torch._C._host_emptyCache()
    runner._kernel_warmed_up = False  # the warmup before capture (autotune, workspaces) reruns


def _clear_breakable_capture() -> None:
    """Reset the capture state a capture that failed to enter leaves set."""
    # BreakableCUDAGraphCapture.__enter__ never resets it, and every later warmup would fail
    module = sys.modules.get(BREAKABLE)
    if module is not None:
        module._current_capture_var.set(None)
        module._current_stream_var.set(None)


def _graph_pool():
    """The graph memory pool every swap's capture reuses, kept between swaps."""
    # required at TP > 1 on ROCm: aiter's custom all-reduce maps each new graph buffer of the
    # other ranks and unmaps none until exit, so a fresh pool per swap would leak device memory
    global _GRAPH_POOL
    if _GRAPH_POOL is None:
        import torch

        _GRAPH_POOL = torch.cuda.MemPool()
    return _GRAPH_POOL


def _ops(model) -> list:
    """The model's modules and the fused ops SGLang keeps as module globals, such as RMSNorm."""
    ops = {id(m): m for m in model.modules()}
    for name, module in list(sys.modules.items()):
        if name.startswith("sglang.") and module is not None:
            for value in list(vars(module).values()):
                if "_forward_method" in getattr(value, "__dict__", ()):
                    ops.setdefault(id(value), value)
    return list(ops.values())


def _memory() -> dict:
    import torch

    free, _total = torch.cuda.mem_get_info()
    return {"free_gb": free / 2**30, "reserved_gb": torch.cuda.memory_reserved() / 2**30}
