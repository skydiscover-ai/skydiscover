"""The vLLM worker extension that swaps a candidate into a live engine (swap.py)."""

from __future__ import annotations

from typing import Any

from . import swap

CPU_DRAFTERS = ("ngram", "suffix")  # speculative methods without a draft model


class HotSwap(swap.Swapper):
    """Methods vLLM adds to its worker class: `self` is the worker."""

    model_runner: Any  # the worker's, which vLLM sets
    vllm_config: Any
    _hotswap_stream = None

    def hotswap_apply_tree(self, overlay: str) -> dict:
        """Swap in an edit of vLLM's source: `overlay` holds the changed files."""
        self._hotswap_check()
        from vllm.distributed import get_world_group

        # The ranks of a host share the tree. If each wrote the files, one could save another's
        # copy as the original and restore it on revert.
        write = get_world_group().local_rank == 0
        return self._hotswap_apply_tree(overlay, ["vllm"], write=write)

    def hotswap_status(self) -> dict:
        return {**self._hotswap_status(), "runner": type(self.model_runner).__name__}

    def _hotswap_check(self) -> None:
        spec = self.vllm_config.speculative_config
        if spec is not None and spec.method not in CPU_DRAFTERS:
            raise ValueError(
                f"needs a cold start: speculative decoding ({spec.method}) runs a draft model, "
                "whose layers and CUDA graphs a swap does not reach"
            )

    def _hotswap_ops(self) -> list:
        return list(self.model_runner.get_model().modules())

    def _hotswap_recapture(self) -> None:
        runner = self.model_runner
        manager = getattr(runner, "cudagraph_manager", None)
        if manager is not None:  # model runner v2
            manager.release_graphs()
        else:  # model runner v1
            from vllm.compilation.cuda_graph import CUDAGraphWrapper

            CUDAGraphWrapper.clear_all_graphs()
        self._hotswap_capture(runner)

    def _hotswap_capture(self, runner) -> None:
        """Capture every swap's graphs on one stream."""
        # graph_capture makes a stream for every capture, and on ROCm wvSplitKrc
        # (csrc/rocm/skinny_gemms.cu) holds one of 8 workspace slots for each stream it captured on
        import torch
        from vllm.distributed import get_world_group, parallel_state

        world = get_world_group()
        if world.world_size > 1:
            world.barrier()  # every rank is done swapping: the files local rank 0 wrote are there
            _reset_custom_all_reduce()
        if self._hotswap_stream is None:
            self._hotswap_stream = torch.cuda.Stream(device=torch.cuda.current_device())
        context, stream = parallel_state.GraphCaptureContext, self._hotswap_stream
        parallel_state.GraphCaptureContext = lambda *args, **kwargs: context(stream)
        try:
            runner.capture_model()
        finally:
            parallel_state.GraphCaptureContext = context


def _reset_custom_all_reduce() -> None:
    """Empty the table of graph buffers in vLLM's custom all-reduce before a capture."""
    # each capture appends its buffers to a fixed 8 MB rank_data and nothing removes them; the
    # graphs that used the old entries are released by now
    from vllm import _custom_ops as ops
    from vllm.distributed import get_tp_group

    ca = getattr(get_tp_group().device_communicator, "ca_comm", None)
    if ca is None or ca.disabled:
        return
    old, ca._ptr = ca._ptr, ops.init_custom_ar(
        ca.meta_ptrs, ca.rank_data, ca.rank, ca.fully_connected
    )
    ops.register_buffer(ca._ptr, ca.buffer_ptrs)
    ops.dispose(old)  # also unmaps the other ranks' graph buffers that the old table opened


def install() -> None:
    """Skip absent layers' weights and apply the startup patch, before vLLM builds the model."""
    swap.skip_absent_layers(
        "vllm.model_executor.model_loader.default_loader", "DefaultModelLoader", "get_all_weights"
    )
    swap.apply_startup_patch(HotSwap)


# vLLM imports this module in each worker before it builds the model: the model is built, and
# torch.compile traces it, with the startup patch applied
install()
