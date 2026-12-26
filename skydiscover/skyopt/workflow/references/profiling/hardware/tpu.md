---
name: tpu
description: >-
  TPU (v4 to TPU7x) profiling for JAX/XLA and Pallas kernels: XProf capture, tools and CLI, XLA
  dumps and HLO reading, per-generation roofs, perf counters, levers. Read when the graded code runs
  on a Google Cloud TPU.
---
# TPU profiling

Google Cloud TPU v4, v5e, v5p, v6e (Trillium) and TPU7x (Ironwood) running JAX/XLA, including Pallas
(Mosaic) kernels. JAX framework-level capture (traces, memory profiles) is in
runtimes/ml-systems.md.

## Tools and access

- Profiler: XProf 2.24.0 (`pip install xprof`, TensorFlow-free), driven in-process by
  `jax.profiler`; overhead <1%. Uninstall `tensorboard-plugin-profile` first. XProf is diagnosis
  only: the grade comes from the harness's timer.
- XProf CLI (`xprof`, in the 2.24.0 wheel; JSON on stdout, no browser):
  `xprof <subcommand> <logdir | run dir | .xplane.pb>`, subcommands in Commands below.
  `xprof-install-skills --target_dir <dir>` installs its agent skill (session diff, SQL over
  events).
- No privilege needed: tracing, perf counters (`tpu_perf_counters`, on by default) and libtpu
  metrics run in your JAX process.
- Chip state: `tpu-info` (`pip install tpu-info`) shows HBM use, duty cycle and TensorCore
  utilization; `--process` adds PIDs per chip; `--streaming --rate 2` and
  `--metric duty_cycle_percent --metric hbm_usage` monitor live. In-process:
  `libtpu.sdk.tpumonitoring.get_metric(name)`.
- Hardware facts: `pltpu.get_tpu_info()` (`from jax.experimental.pallas import tpu as pltpu`) gives
  per-TensorCore VMEM/SMEM/HBM bytes, MXU count and peak ops/s per dtype; never hardcode.

## Capture

- Your kernel: compile and warm up outside the trace, dispatch N iterations inside it, block once at
  the end.
  ```python
  step = jax.jit(my_kernel); jax.block_until_ready(step(x))   # compile + warmup
  with jax.profiler.trace(logdir):
      for _ in range(20):
          out = step(x)
      out.block_until_ready()
  ```
  Or `jax.profiler.start_trace(logdir)` / `jax.profiler.stop_trace()`. Output:
  `<logdir>/plugins/profile/<session>/*.xplane.pb`.
- Device time only (drop host and Python events):
  ```python
  opts = jax.profiler.ProfileOptions(); opts.python_tracer_level = 0
  opts.host_tracer_level = 0   # 0 off, 1 user TraceMe only, 2 default, 3 verbose
  opts.advanced_configuration = {"tpu_trace_mode": "TRACE_COMPUTE"}   # optional
  jax.profiler.start_trace(logdir, profiler_options=opts)
  ```
- `advanced_configuration` TPU keys: `tpu_trace_mode` (`TRACE_ONLY_XLA` default, `TRACE_COMPUTE`,
  `TRACE_COMPUTE_AND_SYNC`, `TRACE_ONLY_HOST`), `tpu_perf_counters`, `tpu_power_trace_level` (0
  none, 1 normal, 2 SPI), `tpu_e2e_enable_fw_throttle_event`,
  `tpu_enable_periodic_counter_sampling`. Unknown keys raise `InvalidArgumentError`.
- Long-running process: `jax.profiler.start_server(9999)` inside it, then
  `python -m jax.collect_profile 9999 3000 --log_dir=<dir> --no_perfetto_link` (port, ms).
- Name regions with `with jax.named_scope("stage"):` (reaches HLO, op tables and dumps).
  `jax.profiler.TraceAnnotation` / `annotate_function` mark only the host timeline.
- Inside a kernel: `jax.named_scope` regions become trace markers (shown with
  `--xla_enable_transpose_trace`); `pltpu.trace_value("label", x)` (i32 or f32 scalar) attaches a
  value to the enclosing event. TPU7x+:
  `advanced_configuration={"tpu_enable_kernel_profiling": True}` samples TensorCore counters every 1
  us. `--xla_jf_poison_vmem_allocations=true` poisons VMEM to expose reads of unset data.

## Commands

| `xprof` subcommand | XProf tool | Use for |
|---|---|---|
| `get_overview` | Overview Page | start here: duty cycle, MXU and HBM utilization, step time |
| `get_hlo_stats --sort_by=self_time --limit=20` | HLO Op Stats | self-time %, FLOPs, HBM BW, `bound_by` and source line per op; `--category_filter='loop fusion'` |
| `get_top_hlo_ops` | HLO Op Stats | the top ops by self time, by FLOPs, and by bytes accessed |
| `get_hlo_op_profile` | HLO Op Profile | program → category → op tree; fusions expandable |
| `get_roofline_model --top_n=15` | Roofline Model | per-op intensity, `bound_by`, achieved BW, DMA stall; peaks in `p` |
| `get_hlo_neighborhood --instruction_name=fusion.123 --radius=2` | Graph Viewer | the copies, bitcasts and layout changes around a fusion blocker; tiled layouts `T(8,128)` |
| `get_kernel_stats --include_summary=True` | Kernel Stats | custom-call (Pallas) latency; read `total_device_duration_us`, never sum the rows |
| `get_perf_counters`, `get_utilization_viewer` | Perf Counters, Utilization Viewer | instruction counts; unit and DMA-path utilization (if traced) |
| `get_memory_profile` | Memory Profile | the allocation timeline (Pitfalls) |
| `get_peak_allocations` | Memory Viewer | peak memory per HLO module and its largest buffers |
| `list_xplane_events --max_events=200000` | Trace Viewer | per-core tracks `XLA Modules`, `XLA Ops`; gaps, collectives, host offload |

- Optimized HLO without a profile: `c = jax.jit(f).lower(*args).compile(); print(c.as_text())`.
- Compiler estimates: `c.cost_analysis()['flops']`; `c.memory_analysis().temp_size_in_bytes` (also
  `argument_size_in_bytes`, `output_size_in_bytes`); backend-dependent.
- Analytic floor: `from jax.experimental.roofline import roofline; _, r = roofline(f)(*args)` →
  `r.flops`, `r.hbm_bytes`, `r.unfused_hbm_bytes`, `r.peak_hbm_bytes`, `r.ici_bytes`. Pass `mesh`,
  `in_specs`, `out_specs` for sharded code.
- Dumps: `XLA_FLAGS="--xla_dump_to=scratch/hlo --xla_dump_hlo_as_text"` (pre- and
  post-optimization); Mosaic (Pallas) IR: `LIBTPU_INIT_ARGS="--xla_mosaic_dump_to=scratch/mosaic"`.
  Set both before importing JAX.
  - Per module: `module_NNNN.<name>.before_optimizations.txt`, `.after_optimizations.txt`,
    `-buffer-assignment.txt`, `-memory-usage-report.txt` (allocations per memory space, largest
    first).
  - `--xla_dump_hlo_pass_re=.*` writes `...after_<pass>.before_<next>.txt` per pass, the pass order;
    narrow with `--xla_dump_hlo_module_re=jit_<fn>` and `--xla_dump_hlo_pipeline_re`.
  - Bisect a pass: `--xla_disable_hlo_passes=algsimp` (also `algsimp:2`, `simplification/algsimp`,
    `@42`), or the allow-list `--xla_enable_hlo_passes_only=`.
  - Jits under 10 MLIR ops (one `pallas_call`) are skipped:
    `JAX_COMPILER_DETAILED_LOGGING_MIN_OPS=0`. One function only:
    `jax.jit(f).lower(*a).compile({'xla_dump_to': D, 'xla_dump_hlo_pass_re': '.*'})`.
    Pre-optimization HLO with source lines: `lowered.as_text(dialect="hlo", debug_info=True)`.
  - TPU backend: `LIBTPU_INIT_ARGS=--xla_jf_dump_to=<dir>` (`*-register-pressure.txt`,
    `*-per-bundle-utilization.txt`, `*-memory-space-assignment-*info.txt`); the Mosaic dump also
    holds each kernel's LLO. `--xla_dump_fusion_visualization` is GPU-only.
- Pallas IR without files: `pallas_call(..., debug=True)` prints the kernel jaxpr and Mosaic module
  (`window_params` show `#tpu.pipeline_mode<synchronous|double_buffered>`; body ops `tpu.matmul`,
  `tpu.dynamic_rotate`, `tpu.assume_multiple`). Kernels appear in HLO as
  `custom_call_target="tpu_custom_call"`, named by `pallas_call(name=...)`.
- Per-function flags: `jax.jit(f, compiler_options={"<xla_flag>": value})` (no `--`; top-level jit
  only). Process-wide: `XLA_FLAGS`; TPU flags such as `xla_tpu_scoped_vmem_limit_kib` go in
  `LIBTPU_INIT_ARGS`.
- Recompiles: `JAX_LOG_COMPILES=1`; `jax.config.update("jax_explain_cache_misses", True)`.
- Runtime log: `/tmp/tpu_logs/tpu_driver.INFO`, or `TPU_STDERR_LOG_LEVEL=0` to print it.
- Wrong kernel output: `xla_mosaic_on_device_checks=bounds`; compare against
  `pallas_call(..., interpret=pltpu.InterpretParams(detect_races=True))`, which simulates HBM, VMEM,
  DMAs and semaphores on CPU, NaN-fills new buffers, raises on out-of-bounds reads and shuffles
  parallel grid steps.
- Inside a Pallas kernel (LLO): `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` before
  importing JAX (jax >= 0.10.2, libtpu >= 0.0.42; no runtime cost) records the compiled schedule.
  Then `xprof get_llo_analysis` (instruction counts, cycle estimates), `get_llo_debug_string`
  (disassembly), `get_llo_static_analysis <trace> --mode=list_ops`, then
  `--mode=bundle_util|register_pressure|spills| bdi_stalls|source_for_bundle --hlo_op=<kernel>`
  (modelled, not measured; PyPI wheels only).
- Runtime lanes (`Pallas Primitives`, `LLO Ops`): add `--xla_xprof_enable_custom_call_tracing=true`
  (jax >= 0.11.0, libtpu >= 0.0.44). Traces grow 6-12x; on dropped events raise
  `trace_best_effort_frequency` and `trace_guaranteed_frequency` (default 10) to 50-100.

## Metrics that matter

Per chip unless noted. Ridge = bf16 peak / HBM BW (FLOP/byte); below it an op is HBM-bound.

| Gen | TCs (JAX devices) | MXUs per TC | bf16 TFLOPs | Low precision | HBM, BW | VMEM per TC | ICI bidi | Ridge |
|---|---|---|---|---|---|---|---|---|
| v4 | 2 (1, megacore) | 4 x 128² | 275 | int8 275 | 32 GiB, 1200 GB/s | 16 MiB + CMEM | 6 links, 3D mesh | ~229 |
| v5e | 1 (1) | 4 x 128² | 197 | int8 393 | 16 GB, 800 GiB/s | 128 MiB | 400 GB/s, 2D torus | ~229 |
| v5p | 2 (1, megacore) | 4 x 128² | 459 | fp8 459 (bytes only) | 95 GiB, 2765 GB/s | 64 MiB | 1200 GB/s, 3D torus | ~166 |
| v6e | 1 (1) | 2 x 256² | 918 | int8 1836; fp8 918 (bytes only) | 32 GB, 1638 GB/s | 128 MiB | 800 GB/s, 2D torus | ~560 |
| TPU7x | 2 (2, one per chiplet) | 2 x 256² | 2307 | fp8 4614 | 192 GiB, 7380 GB/s | 64 MiB | 1200 GB/s, 3D torus | ~313 |

- TPU7x: each chiplet (1 TC, 2 SparseCores, 96 GB HBM) is its own JAX device, so per-device roofs
  are half the chip. The die-to-die link is 6x a 1D ICI link.
- TPU7x has no native int8/int4 matmul (`get_tpu_info` reports 0); Google cites ~1.3x from FP8 over
  BF16 on dense matmuls in training. Pallas can drive each MXU explicitly (TPU7x only): `pltpu.ACC`
  accumulators with `pltpu.matmul_push_rhs`, `matmul_acc_lhs`, `matmul_pop`.
- Megacore (v4, v5p): two TCs share HBM but have separate VMEM, SMEM and vector registers; Pallas
  uses both only for `"parallel"` grid axes.
- Every TC: 32-bit vector registers of 8 sublanes x 128 lanes; SMEM 1 MiB; the MXU does bf16[8,128]
  @ bf16[128,128] → f32[8,128] every 8 cycles; the VPU is ~30x slower than the MXUs (v5p core: ~7e12
  vs ~2e14 FLOP/s).
- XLA scoped VMEM per op: 16 MiB default (`xla_tpu_scoped_vmem_limit_kib=16384`; range 4096 to
  VMEM - 1024). Caps: v4 16384, v5e 131072, v5p 65472, v6e 131008, TPU7x 65472 KiB. On TPU7x the 64
  MiB is shared with weight prefetch: a larger scoped limit leaves less to prefetch.
- Second-minor tiling (`TpuInfo.get_sublane_tiling`): 32-bit 8; 8-bit 32; 16-bit 8, or 16 on TPU7x
  (earlier chips with `xla_tpu_enable_large_2nd_minor_layout_for_x16`). XLA pads data to 128 x 8
  chunks (`T(8,128)`).
- Reading optimized HLO:
  - `bf16[8,128]{1,0:T(8,128)(2,1)S(1)}`: `{1,0}` is minor-to-major order; `T(8,128)(2,1)` the
    tiling (bf16 packs two rows per 32-bit word, 8-bit types `(4,1)`); `S(1)` = VMEM (none or S(0) =
    HBM, S(5) = host).
  - A second-minor dim of 1-2 tiles as 2x128, 3-4 as 4x128; `(129,1024)` can pad to `(256,1024)`.
  - `bitcast` moves no data; a `copy` or fusion that changes `{...}` or `T(...)` is a relayout. Fix
    it at the boundary (`jax.experimental.layout`: compile with `Format(Layout.AUTO)`, feed inputs
    in `compiled.input_formats`) or inside with `with_layout_constraint`.
  - Fusion kinds: kLoop (elementwise root), kInput (reduce root), kOutput (main op below the root),
    kCustom (backend: TPU fused reduce-scatter, Pallas input fusion).
  - `copy-start`/`copy-done` are memory-space-assignment prefetches to VMEM or evictions; ops
    between them overlap the copy.
- ICI one-way per link: 45 GB/s (v4, v5e), 90 GB/s (v5p, v6e, TPU7x). SparseCores: v5p 4, v6e 2,
  TPU7x 4.
- MXU-native inputs (`TpuInfo.is_matmul_supported`): v5e/v5p/v6e bf16, f32, fp8 (e5m2, e4m3b11fnuz),
  int8, int4; TPU7x bf16, f32, fp8 (e5m2, e4m3fn). Pallas TPU kernel dtypes: f32, bf16, int (not
  int4), uint, bool.

| Metric (exact name) | Read it as |
|---|---|
| `peak_flop_rate`, `peak_hbm_bw`, `hbm_ridge_point` (roofline `p`) | XProf's denominators: match the table (TPU7x per chiplet); XProf's BW is GiB/s, not GB/s |
| `total_self_time_percent`; "Cumulative total self time (%)" | the target list: attack from the top until the cumulative share flattens |
| `operational_intensity` vs `hbm_ridge_point`; `bound_by` (HBM, VMEM, CMEM on v4, Compute) | below ridge: cut bytes; above: raise MXU efficiency; VMEM-bound: fix layout and reuse, not HBM bytes |
| `roofline_efficiency_percent` (model TFLOP/s / peak) | big bf16 matmuls reach ~78-92% on v5e; far lower = tiling or shape problem |
| `measured_memory_bw`; "HBM BW" (static bytes / measured time) | near `peak_hbm_bw` = at the roof, stop; far below = DMA latency or layout |
| "DMA stall (%)" (`dma_stall_percent`) | high = copies not hidden behind compute |
| "Normalized GFLOPS/s" (normalized to bf16 peak) | compares ops across dtypes (int8 counts 2x on v6e) |
| `peakHeapMib`; buffer size with vs without padding (Memory Viewer, per module) | padding = wasted bytes; peak near HBM = OOM risk |
| `count_matmul`, `count_vector_load`, `count_vector_store`, `count_v0_instruction`+`count_v1_instruction`, `count_transpose`, `count_rpu_instruction` (Perf Counters: one sample over the window, cleared at start) | Utilization Viewer: MXU = matmul / (cycles/8); vector ALUs = (v0+v1) / (2 x cycles); loads, stores = count / cycles; XU, RPU = count / (cycles/8) |
| Utilization Viewer DMA paths (NF_CTRL counters): HBM→VMem, VMem→HBM, ICI→VMem, HIB↔HBM | HBM→VMem near peak = true HBM roof; HIB traffic = host copies in the loop |
| libtpu `duty_cycle_pct`, `hlo_exec_timing` (per-core HLO time); `tpu-info --process` | busy chip or foreign PID before your run = co-tenant, timings invalid |

## Symptoms and levers

| Symptom | Likely cause | Lever |
|---|---|---|
| gaps between `XLA Ops`; low `device_duty_cycle_percent` | dispatch, Python or host fetches between ops | jit the outermost function; no per-iteration `block_until_ready` or `np.asarray`; donate buffers |
| long first call; recurring compiles | retrace: new shape/dtype, fresh lambda/partial per call, changed static arg | pad to fixed buckets; hoist function definitions; `lax.scan` over Python loops |
| many small elementwise/reduce ops on top | missed fusion | larger jit region; `jax.experimental.xla_metadata.must_fuse_call` forces one fusion (`fuse_limit` sets a boundary); one Pallas kernel for the chain |
| `bound_by=HBM`, BW near peak | too many bytes | fuse intermediates away; if tolerance allows, int8 on v5e/v6e (2x TOPs, half bytes) or fp8 on TPU7x (2x FLOPs); fp8 on v5e/v5p/v6e only halves bytes; VMEM-resident weights need intensity of only 10-20 |
| HBM- or VMEM-bound, BW far below peak, high DMA stall | layout or DMA latency | trailing dims multiples of (8,128), none singleton; fold transposes into `lax.dot_general`; bigger blocks; inside `pltpu.emit_pipeline`, `pl.Buffered(buffer_count=3)` or `use_lookahead=True` for uneven blocks (a `pallas_call` BlockSpec takes only Buffered 1 or 2) |
| VMEM out of memory, or a block whose index never changes | double buffers for resident data | `pl.Buffered(1)` on that operand (half the VMEM, no overlap); smaller blocks; per-kernel `vmem_limit_bytes` |
| Pallas kernel waits on an input XLA produced | separate producer op | `CompilerParams(allow_input_fusion=[True, ...])`; confirm `kind=kCustom` in `compile().as_text()` |
| sparse or skipped blocks still cost DMAs | index_map fetches every block | scalar prefetch: the index_map returns the next non-skipped block, so repeats issue no copy |
| unaligned dynamic slices | alignment unprovable | `pl.multiple_of(idx, 128)` (a false claim is undefined behavior), or load aligned and `pltpu.roll` |
| low-intensity dots or dot chains | XLA rewrites | A/B `xla_tpu_enable_dot_strength_reduction` and `xla_tpu_dot_dot_fusion` (both default true) |
| compute-bound, low `mxu_utilization_percent` or efficiency | MXU under-filled | matmul dims multiples of the MXU edge (128; 256 on v6e/TPU7x); batch multiple of 64 with features multiple of 128 (or 1024 and 8); bf16 inputs with `preferred_element_type=jnp.float32` |
| 32-bit share in "Device Compute Precisions" on a bf16 model | f32 matmul runs as bf16 passes (`HIGH` 3, `HIGHEST` 6) | bf16 operands; f32 only where tolerance needs it; middle step `DotAlgorithmPreset.BF16_BF16_F32_X3` |
| vector ALU or load/store busy, MXU idle | VPU-bound elementwise or transcendental work | `sin`/`cos` expensive, `exp`/`tanh`/`/` medium; reduce and broadcast over leading dims (last dim slowest, second-last slower); recast as a matmul |
| Pallas matmul far from roof | small blocks re-read operands: HBM bytes = (m·k·n/bn + k·n·m/bm + m·n) x itemsize | bigger blocks (v5e bf16, 4096-8192³: 512/1024/1024 blocks 78-92%, 128³ blocks 4-6%); reduction axis last; reused operand's index constant on inner axes; raise `vmem_limit_bytes` with `xla_tpu_scoped_vmem_limit_kib` |
| Pallas kernel at half speed on v4/v5p | second TC idle | `dimension_semantics=("parallel", ..., "arbitrary")`; parallel leading axis a multiple of 2, balanced cost per step |
| exposed collectives | sync or latency-bound | `xla_tpu_enable_async_collective_fusion_fuse_all_reduce=true` (v5e all-reduce); `xla_tpu_enable_async_all_to_all=true`; `xla_*_latency_bound_threshold_in_bytes` 4-16 MiB for small messages; collective matmul (`xla_jf_spmd_threshold_for_windowed_einsum_mib`; techniques/kernels.md); ICI all-gather pipelining needs all three of `xla_should_allow_loop_variant_parameter_in_chain=kEnabled`, `xla_should_add_loop_invariant_op_in_chain=kEnabled`, `xla_tpu_enable_ici_ag_pipelining=true`; TPU7x: SparseCore offload (below), tensor parallelism within the chip |
| host↔device copies in the trace | staging through the premapped pool | `memory_kind="pinned_host"` for offload round trips; grow `TPU_PREMAPPED_BUFFER_SIZE` (multiple of 4 KiB) |
| embedding gathers dominate | sparse lookups on the TensorCore | offload to SparseCore (v5p, v6e, TPU7x) |

Best-known substrate per op class (cross-backend map: techniques/kernels.md):

- Dense GEMM: beat XLA `dot`; Pallas pays when it fuses epilogues, quantization or odd layouts.
  Quantized: vLLM tpu-inference `quantized_matmul` (in-kernel activation quantization).
- Long-sequence attention: splash attention (`make_splash_mha`, `make_splash_mqa`); sweep
  `BlockSizes.block_q`/`block_kv` (dkv/dq blocks for backward); mask objects (`CausalMask`,
  `LocalMask`) skip empty blocks. Tokamax splash adds `max_logit_const`.
- Serving attention: in-tree `ragged_paged_attention` (start from `TUNED_BLOCK_SIZES`, v5/v6 only)
  or tpu-inference RPA v3 (decode, prefill and mixed each tune `(bq_sz, bkv_sz, bq_csz, bkv_csz)`;
  fused KV-cache update).
- MoE: megablox `gmm`/`tgmm` (ragged groups, default tiling (128, 128, 128)); tokamax `ragged_dot`;
  tpu-inference `fused_ep_moe` (gating, expert-parallel dispatch and both GEMMs fused).
- MLA, gated deltanet, Kimi delta attention, flex attention, top-k: check tokamax's supported ops
  before writing a kernel; tune with `tokamax.autotune(f, *args)` (kwargs via
  `tokamax.get_bound_args`).
- Communication plus compute: tpu-inference `all_gather_matmul`; Pallas remote DMA
  (`pltpu.make_async_remote_copy`) rings that use both ICI directions.
- TPU7x collective offload: `xla_tpu_enable_sparse_core_collective_offload_all_reduce=true` (also
  `_all_gather`, `_reduce_scatter`) with the matching
  `xla_tpu_enable_async_collective_fusion_fuse_*=false` and MaxText's base SparseCore flags; fusion
  or offload per collective, not both.
- Per-core programs:
  `pl.kernel(body, out_type=..., mesh=pltpu.TensorCoreMesh(axis_name="core"), ...)` with
  `pltpu.emit_pipeline` inside (`pl.core_map` is deprecated).

## Target and yardstick

- Target: rank ops by self-time share; keep those above their floor (memory: bytes / `peak_hbm_bw`;
  compute: FLOPs / dtype peak; from `roofline` or `cost_analysis()`).
- Collective floor on a bidirectional ICI ring: all-gather or reduce-scatter ≈ V / W_ici, all-reduce
  ≈ 2V / W_ici, all-to-all ≈ 1/4 of all-gather (1D). Much slower = latency-bound or mis-sharded.
- Yardstick: device time of your jitted module (`XLA Modules` track, or summed `XLA Ops`), never
  wall clock (Python overhead can exceed kernel time). Either
  `tokamax.benchmark(f_std, args, method="xprof_hermetic")` after
  `f_std, args = tokamax.standardize_function(f, kwargs=...)`, or parse `*.xplane.pb` with a TF-free
  `xplane_pb2`. Fix shapes, dtypes, seeds and n_iters; take the median of >=5.
- Time warm, repeated calls: buffers XLA prefetched across programs stay resident, so a rerun of the
  same program skips that prefetch.
- Prefer several short, spaced runs: long bursts can thermally throttle compute-heavy kernels. To
  check, capture with `tpu_power_trace_level=1` and `tpu_e2e_enable_fw_throttle_event=True`.
- Deterministic gates: Perf Counters, `cost_analysis()` FLOPs, `memory_analysis()` temp bytes,
  padding, compile count.
- The yardstick tracks the grade only on the harness's device kind, JAX/libtpu version, shapes and
  dtypes.

## Pitfalls

- No warmup (the trace measures compilation) or blocking every iteration (host-sync gaps) reads as
  false "host-bound".
- `create_perfetto_link=True` blocks until someone opens the link: never use it unattended.
- `jax.profiler.trace` does not expand `~`: pass absolute paths.
- Overview percentages assume training steps and read near zero on step-less microbenchmarks: trust
  the per-op tables.
- Roofline and Op Stats FLOPs/bytes are XLA static estimates, not counters: high HBM GB/s alone does
  not prove spilling. Cross-check the program-level roofline's counter-derived FLOPS point.
- A Pallas kernel is a Mosaic custom call: pass
  `cost_estimate=pl.CostEstimate(flops=, transcendentals=, bytes_accessed=)` (or
  `pl.estimate_cost(ref_fn, *args)`), and check its row against Perf Counters. XProf's Roofline and
  Overview can still show `tpu_custom_call` at 0 GFLOP/s, `bound_by` Unknown, 0% MXU: time it with
  `get_kernel_stats`, count its work with the LLO tools.
- XProf CLI results are cached 24 h per session: pass `--bypass_cache=True` after re-profiling into
  the same path, quote numeric session ids (`--session_id='"2026_08_24_04_28_33"'`), and never run
  two commands on one run directory at once (shared cache files).
- Default Cloud TPU VM images (Python 3.10) cap JAX at 0.6.2 and libtpu at 0.0.17, which reject the
  LLO flags (`Unknown command line flag`): use Python 3.11+.
- HLO tools need the fully-qualified module name `jit_fn(program_id)` or fail with
  `No such file ... hlo_proto.pb`: `xprof list_hlo_modules <dir>` lists them, and an op's
  `get_hlo_stats` row gives its `program_id`. Memory Viewer is per module: pick the one you grade.
- `get_memory_profile` is a near-empty allocation timeline: read Memory Viewer
  (`get_peak_allocations`) instead.
- Static args (block sizes) recompile per value: budget sweep time.
- A default-precision JAX reference on TPU is only bf16-accurate: build references with
  `precision="highest"`.
- Pallas: `index_map` returns block indices, not element offsets; reduction axes must stay
  `"arbitrary"`; `fori_loop` is a real loop unless `unroll` equals the trip count; int32 sum/max/min
  reductions work, unsigned and other integer widths don't; omitting `dimension_semantics` on v4/v5p
  uses one TC (libtpu logs "Mosaic failed to partition the kernel across cores. Running on one core
  only.").
- `vmem_limit_bytes` takes effect only with `--xla_tpu_scoped_vmem_limit_kib=N` set above it.
- Old snippets: removed `pltpu.repeat` (use `jnp.tile`), `pltpu.ANY` (`pl.ANY`),
  `pl.load`/`pl.store`, `pl.dot` (`jnp.dot`); deprecated `pltpu.semaphore_*` (use the `pl.` names).
- `jax.debug.print` in timed code can force a tensor out to HBM and break fusion.
- A core halt naming semaphores means a DMA was never awaited or a signal has no matching wait.
- Remote DMA: mismatched bytes or unwaited semaphores hang or crash (restart needed). Barrier
  semaphores are few (~20-30): share a `collective_id` only across kernels with the same pattern.
  v5e routes only to power-of-2 device offsets.
- In-tree `ragged_paged_attention` masks with -0.7 x float32 max (RPA v3: `finfo(out_dtype).min`),
  not -inf: match it in references.
- XLA memory flags (`xla_latency_hiding_scheduler_rerun`, `xla_memory_scheduler=kBrkga`,
  `xla_tpu_rwb_fusion`, `xla_tpu_enable_latency_hiding_scheduler`) are for compile-time HBM OOM
  only; otherwise they can slow you.
- An oversized `TPU_PREMAPPED_BUFFER_SIZE` makes TPU init take >15 s (looks like a hang).
- `pod_viewer` and `megascale_stats` appear only in multi-host traces.

## Sources

- XProf docs: https://openxla.org/xprof
- XProf agent skill and CLI reference: https://github.com/openxla/xprof/tree/master/skills/xprof
- XProf custom call and LLO profiling: https://openxla.org/xprof/custom_call_profiling
- JAX docs (profiling, AOT, Pallas TPU): https://docs.jax.dev/en/latest/
- XLA docs (flags, HLO dumps, tiled layout): https://openxla.org/xla
- Cloud TPU docs (specs, performance guide): https://docs.cloud.google.com/tpu/docs
- vLLM tpu-inference kernels:
  https://github.com/vllm-project/tpu-inference/tree/main/tpu_inference/kernels
- Tokamax benchmarking: https://openxla.org/tokamax/benchmarking
- MaxText SparseCore offload flags: https://github.com/AI-Hypercomputer/maxtext/blob/c0abc4c0c0a98e02413d7b6c669927d013467045/benchmarks/xla_flags_library.py
- JAX scaling book: https://jax-ml.github.io/scaling-book/tpus/
