---
name: nvidia-gpu
description: >-
  NVIDIA Hopper and Blackwell GPUs: ncu, nsys and in-kernel capture, SASS and register reading,
  KernelWiki, metric thresholds, symptom-to-lever tables. Read when the task runs CUDA, Triton, CuTe
  DSL or PyTorch on an NVIDIA GPU.
---
# NVIDIA GPU profiling

Hopper (H100/H200, sm_90) and Blackwell datacenter (B200 sm_100, B300 sm_103); tuned for B200.
Kernel techniques, precision formats and megakernels are in techniques/kernels.md; PyTorch and
serving capture in runtimes/ml-systems.md.

## Tools and access

- Run `ncu --version` and `nsys --version` before trusting a flag.
- Counters need CAP_SYS_ADMIN, CAP_PERFMON or host `RmProfilingAdminOnly=0`. Profilers run as your
  own user on the host. When `ncu` fails quietly with ERR_NVGPUCTRPERM, the host denies counters:
  fall back to CUDA events, `torch.profiler`, Proton, nsys timelines, in-kernel timestamps, IKET,
  `cuobjdump`/`nvdisasm`, `nvidia-smi`.
- Custom counter harnesses use CUPTI Range Profiling (`cupti_range_profiler.h`) or PM Sampling
  (`cupti_pmsampling.h`); the Event/Metric APIs are gone
  (`CUPTI_ERROR_LEGACY_PROFILER_NOT_SUPPORTED`).
- KernelWiki (MIT HAN Lab's Kernel Design Agents; a Blackwell/Hopper kernel knowledge base): when
  your brief names its path, query it offline before designing a kernel:
  `python3 <KernelWiki>/scripts/query.py --tag nvfp4 --type kernel --compact` (also
  `--symptom tail-effect`, `--architecture sm100`, free text), then
  `get_page.py <id> --follow-sources` (`--include-code` adds kernel files) and
  `grep_wiki.py "tcgen05" --only wiki`. Trust `verified` > `source-reported` > `inferred` >
  `experimental`; re-measure every number on your shapes. Its companion ncu-report-skill ranks
  stalls per source line and plots PM-sampling timelines as text.

## Capture

- Start with a whole-grade roofline: the grade spans every workload.
- Counter cost = kernels x metric groups (one replay pass each). Scope the kernel filter (regex over
  demangled base names) to steady-state kernels; raise the launch budget only when the report says
  kernels were missed. Keep `sass_` metrics (SASS-patched, highest overhead) out of exploratory
  lists.
- Triton (Proton): `proton -n name script.py`, or `proton.start(name, context='shadow')` ...
  `proton.finalize()`. `with proton.scope('fwd', {'bytes': N}):` gives per-scope roofline ratios
  without replay; view with `proton-viewer -m time/s name.hatchet`.
  `do_bench_proton`/`do_bench_cudagraph_proton` remove CPU-launch and unflushed-L2 bias.
- CuTe DSL (IKET): put `cute.experimental.iket.range_push`/`range_pop`/`mark` in `@cute.kernel`,
  then `run-iket profile --postprocess perfetto -- python app.py` writes `*.pftrace`. Calls are
  stripped unless run under `run-iket` or built with `CUTE_DSL_COMPILER_OPT=iket`.
- Static code (no counters needed):
  - Build with `-lineinfo`, never `-G` (it turns off device optimization). `nvcc -Xptxas -v` (or
    `--resource-usage`) prints `Used N registers` and `bytes spill stores`/`spill loads` per kernel;
    `-Xptxas -warn-spills`, `-warn-lmem-usage` flag them.
  - `cuobjdump -res-usage <cubin>` over the Triton cache (`REG`/`STACK`/`SHARED`/`LOCAL`); CuTe DSL
    SASS via `CUTE_DSL_KEEP=sass` (needs `nvidia-cutlass-dsl[sass]`). From a binary:
    `cuobjdump -lelf` lists cubins, `-xelf <name|all>` extracts them, `-sass -fun <kernel>` (or
    `-ptx`) dumps one.
  - `nvdisasm -plr -lrm count <cubin>`: live registers per SASS line (`#` column; the peak is the
    pressure to cut); `-gi` adds source lines and inlining (needs `-lineinfo`); `-cfg` writes a dot
    CFG.
  - `LDL`/`STL` in the hot loop = spills or stack arrays in local memory.
  - Hot SASS without a GUI: `ncu --section SourceCounters --import-source yes -o r ...`, then
    `ncu -i r.ncu-rep --page source --print-source sass --csv` (`cuda,sass` adds source): samples
    and stall reasons per instruction.
- Clocks, checked before trusting a timing: `nvidia-smi
  --query-gpu=clocks.current.sm,clocks.max.sm,clocks_throttle_reasons.active,power.draw
  --format=csv`.

## Commands

- ncu, gated by `cudaProfilerStart/Stop` after 3 warmups:
  ```
  ncu --csv --target-processes all --kernel-name-base function --kernel-name regex:'k1|k2' --profile-from-start off --launch-count <4 x alternatives, cap 64> --launch-skip 0 --metrics <list> python3 probe_ncu.py
  ```
  ncu defaults then apply: `--replay-mode kernel`, `--cache-control all`, `--clock-control` (locks
  clocks), `--graph-profiling node`. `-c`/`-s` count only matching launches.
- Metric presets: `memory` = DRAM bytes and sectors, DRAM and SM throughput, L2 hit rate;
  `compute` = both throughputs, tensor pipe, `sm__inst_executed.sum`; `occupancy` = achieved warps,
  occupancy limits, regs/thread, static shared, waves.
- Other lists go verbatim to `ncu --metrics`, with prefixes `group:memory__shared_table` (also
  `group:memory__first_level_cache_table`, `group:memory__l2_cache_table`,
  `group:memory__dram_table`), `breakdown:sm__throughput.avg.pct_of_peak_sustained_elapsed`,
  `regex:<pattern>`, `pmsampling:<metric>` (single-pass, non-SASS only; adds a timeline).
- Discover names on the attached GPU first: `ncu --query-metrics`
  (`--query-metrics-mode suffix|all`).
- nsys timeline: `nsys profile --force-overwrite true -o scratch/prof --trace=cuda python3 h.py`,
  then `nsys stats --report cuda_gpu_trace --format csv --force-export=true scratch/prof.nsys-rep`.
- Capture the whole run and split warmup off by median+MAD on the gaps: on Blackwell,
  `--capture-range=cudaProfilerApi` (or `nvtx`) can drop the GPU trace.
- nsys reports: `cuda_gpu_kern_sum` (per-kernel totals), `cuda_gpu_trace` (per launch, gaps),
  `cuda_kern_exec_trace`/`cuda_kern_exec_sum` (API vs queue vs kernel time), `cuda_api_sum`,
  `nvtx_sum`.
- nsys options: `--cuda-graph-trace=node` (default `graph` traces a graph as one unit and hides its
  gaps); `--pytorch=autograd-shapes-nvtx` adds op names and shapes;
  `--python-sampling=true --python-sampling-frequency=1000` and `--python-backtrace=cuda` (needs CPU
  sampling) map launches to Python call sites.
- nsys expert rules:
  `nsys analyze -r gpu_gaps,gpu_time_util,cuda_api_sync,cuda_memcpy_sync rep.nsys-rep`. The
  `gpu_gaps` threshold defaults to 500 ms, useless for microsecond gaps: set it per `--help-rules`.
- Multi-GPU: `--trace=cuda,nvtx,nccl` with `--nccl-trace` (default `api,ce-coll,group,gpu`; add
  `proxy-op,proxy-step,proxy-counters` for internode stalls).
  `nsys recipe nccl_straggler --input <reports dir>` finds the slow rank; merge ranks with
  `--ts-normalize`.
- Link baselines (nccl-tests): `./build/all_reduce_perf -b 8 -e 128M -f 2 -g 8 -R 2` (`-R 2`
  symmetric registration); `NCCL_TESTS_SPLIT="DIV 8"` tests intra-node, `"MOD 8"` network only.
- `busbw` = algbw x 2(n-1)/n for AllReduce, x (n-1)/n for ReduceScatter, AllGather and AlltoAll.
  Below 80% of NVLink or NIC peak at large sizes = a transport or algorithm problem.

## Metrics that matter

Hardware limits ("-" = not stated):

| Limit | H100 SXM | H200 | B200 | B300 |
|---|---|---|---|---|
| SMs | 132 | - | 148 | up to 160 |
| HBM bandwidth | 3.35 TB/s | 4.8 TB/s | 7.664 TB/s peak; 6.7 read, 6.1 copy measured | 8 TB/s |
| L2 | 50 MB | - | 126 MB over two dies | - |
| Tensor rate | WGMMA baseline | - | 2x Hopper; mxf4 4x Hopper FP8 | NVFP4 1.5x B200; FP8 equal; attention SFU 2x |

- H100, H200 and B200 share: 228 KB shared per SM (227 per block), 64 warps and 32 blocks per SM,
  64K registers per SM (255 per thread), clusters of 8 portable or 16 non-portable.
- B200 is two dies joined at ~10 TB/s, below L2's ~21 TB/s, so cross-die L2 hits are link-capped.
  Localize memory with per-domain pools (`cudaDevAttrLocalityDomainCount`,
  `cudaMemLocationTypeDeviceLocalityDomain`); `cudaMalloc` memory cannot be localized.
- `tcgen05.mma` is issued by one thread (`cta_group::1`, or one thread for a CTA pair with `::2`)
  and accumulates in TMEM. Dense shapes: M=64/128 (2-CTA 128/256; `mxf4`/`mxf4nvf4` 128), N=8..256
  step 8 (2-CTA step 16).
- TMEM (B200, B300) is 128 lanes x 512 columns x 32 bit per SM. One warp allocates it with
  `tcgen05.alloc` in 32-column power-of-two units; dealloc everything before exit or later launches
  fail. A TMEM-allocating kernel runs 1 block per SM.
- TMA (`cp.async.bulk.tensor`, 1-5D, `.tile::gather4`/`.tile::scatter4`): tensor map 64 B aligned,
  global address 16 B aligned; `CU_TENSOR_MAP_SWIZZLE_32B/64B/128B` need inner box bytes
  <=32/64/128; the SMEM swizzle must match the tcgen05 descriptor.
- B200 clusters: size 4 activates only 132 of 148 SMs; use size 2, or set preferred and minimum
  sizes.
- Build targets: `sm_100a` pins one chip (neither forward nor backward compatible); `sm_100f` covers
  B200 and B300.

| Metric (exact name) | Reading |
|---|---|
| `dram__bytes_read.sum` + `dram__bytes_write.sum`; `dram__sectors_read.sum` (x 32 B vs bytes) | bytes / analytic floor = `redundancy`: <1.15 at the floor; >1.5 re-reading (~1-1/r wasted). Sector efficiency <0.8 = whole 32 B sectors fetched for a fraction |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`, `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` | DRAM >=75 = memory-bound and done (~86% of the achievable 6.7 TB/s); SM >=75 = compute-bound; both <60 = latency-bound |
| `breakdown:<throughput metric>` | inputs behind an SOL %: the largest is the limiter; never act on the roll-up |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`; `sm__pipe_tc_cycles_active` (SM 10.x, UTCMMA) | high on GEMM/attention = compute ceiling, low = starved; on B200 read both (find `sm__pipe_*` with `--query-metrics`) |
| `smsp__issue_active.avg.per_cycle_active`; `smsp__warps_eligible.avg.per_cycle_active` vs `smsp__warps_active.avg.per_cycle_active` | issue ~0.5 healthy, <0.5 issue-starved, <0.2 severe; eligible/active <~0.5 = latency-bound |
| `l1tex__data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_elapsed` | >~60 heavy; high with DRAM sub-peak = wavefront-bound (common on Blackwell) |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` / `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`; `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct` | 4 per 128 B request is ideal, >4 uncoalesced; useful bytes per sector <100% = stride or misalignment, <~50% wastes most bandwidth |
| `lts__t_sector_hit_rate.pct`, `l1tex__t_sector_hit_rate.pct` | count DRAM traffic with `dram__sectors`, never `lts__t_sectors_lookup_miss.sum` |
| `group:memory__shared_table`, `l1tex__data_bank_conflicts_pipe_lsu.sum` | conflicts >~10% of shared wavefronts = remap; ceiling 32 x requests |
| `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` (`_st`), `sass__inst_executed_register_spilling`, `launch__registers_per_thread` | spill bytes are not in the floor; find the LDL/STL lines |
| `sm__warps_active.avg.pct_of_peak_sustained_active` vs `sm__maximum_warps_per_active_cycle_pct`; `launch__occupancy_limit_registers`/`_shared_mem`/`_warps`/`_blocks`/`_barriers` | <60% is low unless tensor-dominated or SOL is high; achieved << theoretical = tail or imbalance; the smallest limit binds |
| `launch__waves_per_multiprocessor`, `launch__grid_size`; `launch__cluster_max_active`, `launch__occupancy_cluster_pct` | <1 under-filled; 1.0-1.5 = the tail wave idles half the slots; large clusters cut residency |
| `sm__cycles_active.max` / `sm__cycles_active.avg` (same for `smsp__`) | >~1.2 = SM (or warp) load imbalance |
| `smsp__average_warps_issue_stalled_<reason>_per_issue_active.ratio`; `smsp__pcsamp_warps_issue_stalled_<reason>` / `smsp__pcsamp_sample_count` | stall cycles per issue; sampled share, charged to the consuming instruction. One reason >~30% picks the lever (stall table); `selected`/`not_selected` are not stalls; act only when latency-bound |
| `smsp__thread_inst_executed_per_inst_executed.ratio`, `smsp__thread_inst_executed_pred_on_per_inst_executed.ratio`, `smsp__branch_targets_threads_divergent` | <~24 of 32 lanes active or predicated on = divergence or predication loss |
| nsys `SMs Active`, `SM Issue`, `Tensor Active`, `DRAM Read/Write Bandwidth`, NVLink/PCIe rows | sampled whole-GPU timeline. Dips = launch gaps; a spinning persistent kernel shows SMs Active ~100%: read SM Issue, Tensor Active, DRAM; 100% Tensor Active is unreachable |

## Symptoms and levers

| Symptom | Cause | Lever |
|---|---|---|
| redundancy >1.5, sector efficiency ~1 | data re-read instead of kept resident | check `lts__t_sector_hit_rate` first (126 MB L2 may absorb it); fuse; bigger CTA tiles or 2-SM UMMA sharing B; TMA `.multicast::cluster`; swizzled tile order; `accessPolicyWindow` (`hitProp=cudaAccessPropertyPersisting`, `num_bytes` < `accessPolicyMaxWindowSize`) |
| sector efficiency <0.8, sectors/request >4 | uncoalesced, strided or misaligned access; sub-32 B writes | 16 B vector loads; structure-of-arrays; TMA tensor maps; transpose through shared; widen and align stores |
| redundancy ~1, dram% >=75 | at the HBM roofline | only fewer bytes: NVFP4 (4.5 bits/value, ~1.8x fewer than FP8) or MXFP8/FP8 if tolerance allows; fuse intermediates away; else stop |
| DRAM sub-peak, `long_scoreboard` leads, sectors ideal | too few bytes in flight | more TMA/cp.async stages; more K per thread; 16 B vectors; load early, consume late; L2 prefetch; more CTAs/SM; split-K on small grids |
| LSU wavefront % high, DRAM sub-peak | wavefront-bound | vectorize, tile, sub-warp `__shfl_sync`; more in-flight loads won't help |
| a resource limit binds, or spills | registers or shared memory (stages x tiles) | shorten live ranges; smaller tiles; `__launch_bounds__`/`maxnreg` (one register can cross an occupancy step; more spills = cap too tight); TMEM accumulators; fewer stages; warp-specialize over more CTAs |
| waves/SM <1 or 1.0-1.5 | wave quantization or tail | persistent kernel with Cluster Launch Control (CUTLASS `PersistentTileSchedulerSm100`; techniques/kernels.md); stream-K/split-K; retile to SM count; cluster size 2 |
| `warpgroup_arrive` high (Hopper) | scheduler skew; mismatched TMA/MMA pipelining | balance producer and consumer; ping-pong (epilogue overlaps MMA) or cooperative (bigger tiles) |
| `math_pipe_throttle`, tensor pipe >=70% | tensor-core bound | `kind::mxf4`/`mxf4nvf4` (TN only) if tolerance allows (FP4 via `kind::f8f6f4` runs at FP8 speed); 2-CTA tiles; TMEM double accumulation |
| sm% high, tensor pipe low on GEMM | MMAs starved, or another pipe is the ceiling | `breakdown:sm__throughput...` names the pipe; ADU (address math) saturated: move indexing to TMA; confirm tcgen05/TMEM, not `mma.sync` |
| tensor kernel slower than its pipeline model | unneeded fences | audit `fence.proxy.async`/`tcgen05.fence` (techniques/kernels.md, GEMM) |
| timeline `gap%` high, many short kernels; dependent kernels pay prologue latency | launch and dependency overhead | budget = launches x per-launch cost; CUDA graphs (conditional nodes keep control flow on GPU), PDL, persistent kernel or megakernel (techniques/kernels.md) |
| divergent branch targets high | divergence (e.g. MoE routing) | sort tokens by expert; uniform control flow |
| `lts__t_requests_op_atom` (raw only) high, plus `long_scoreboard` | contended global atomics | warp `__reduce_*_sync`, block-level shared atomics, privatized histograms |
| comm and compute serialize (multi-GPU) | collectives steal SMs or block | techniques/kernels.md, Communication and compute overlap |
| redundancy <1 on sparse or data-dependent work | the dense floor over-counts | rank by wall-time share |

| Leading stall | Means | First lever |
|---|---|---|
| `long_scoreboard` | waiting on L1TEX (global, local, texture) | find the producing load; ILP, stages, prefetch |
| `short_scoreboard` | MIO: shared loads, MUFU, dynamic branches | bank conflicts (XOR swizzle or padding, `ldmatrix`, vector smem ops); fewer MUFU |
| `mio_throttle` / `lg_throttle` / `tex_throttle` | MIO / L1 local-global / texture queue full | fewer, wider instructions (128-bit vectors, TMA bulk copies); remove spills |
| `math_pipe_throttle` | one math pipe oversubscribed | rebalance the instruction mix |
| `wait` | fixed-latency dependency | more warps, unroll |
| `barrier` / `membar` | CTA barrier / memory fence | even out work before the barrier or warp-specialize with mbarriers; narrower fence scope |

## Target and yardstick

- Target: the whole-grade roofline names the bottleneck workload (the lowest %-of-floor caps the
  geomean); counters name the kernel with the largest time share x slack; the bound picks the lever
  class (bytes, schedule or compute).
- Floors: memory = analytic bytes / measured bandwidth; compute = FLOPs / tensor peak.
- A bf16 GEMM with M << N,K has intensity ~M FLOP/B (~2M with fp8 weights), far below B200's ridge
  (hundreds of FLOP/B), so decode-sized M is byte-bound.
- Yardstick by bound: bytes → real full-size shapes, cold L2 if the grade flushes; schedule → the
  whole steady-state pipeline at full size (gaps and tails don't shrink with token count); compute →
  time the bounding stage on real inputs.
- Low noise: CRN-paired CUDA-event timing (same inputs, interleaved A/B, same clocks, median of
  paired ratios). Rotate input buffers over >=2x L2 (>=252 MB on B200) instead of flushing; keep
  warmup and timed loops separate; GPC clocks settle after ~3 s of back-to-back work.
- ncu %-of-peak is relative to its own clock lock: compare across tools with ncu
  `--clock-control none` at the clocks as they are. Never run `nvidia-smi --lock-gpu-clocks`: it
  changes every GPU on the host.
- Decode: per-token time = min over replicates of (t(80) - t(16)) / 64; MBU = bytes per step / (t x
  peak BW); ncu read amplification rho caps MBU at 1/rho. Attainable bars: techniques/kernels.md.
- Deterministic gates: launch count (`torch.profiler`), regs/spills (`cuobjdump -res-usage`),
  `sm__inst_executed.sum`, `dram__bytes_*`. Re-probe on any yardstick/grade disagreement.

## Pitfalls

- Counter durations are not latencies (replay serializes, flushes caches, locks clocks): rank only
  with your yardstick, CUDA events or an nsys timeline.
- Counters are cold-cache: cross-launch L2 reuse is invisible, and unflushed grades run fewer real
  bytes.
- A custom metric list drops `redundancy` and the bound verdict unless it includes both throughputs
  and `dram__bytes_*`.
- redundancy <0.98: the kernel filter missed traffic (a stale filter self-heals into a census pass);
  widen it.
- Long lists replay many passes and data-dependent kernels (atomics, routing, autotune) differ per
  pass, so cross-pass ratios can lie. Slightly >100% is a multi-pass artifact; large or negative
  values mean re-collect with fewer metrics.
- Kernels under 5% of traffic are never the lever.
- Warp-specialized TMA/UMMA kernels stall by design: judge them by tensor-pipe % and DRAM %, not
  stall shares or IPC (one Hopper WGMMA counts as 4 warp instructions, one tcgen05 MMA as 1).
- First calls JIT, allocate and autotune: warm your yardstick and pin configs. FlashInfer
  JIT-compiles on first use: install the `flashinfer-cubin` and jit-cache wheels before timing.
- A low %-of-floor on every workload = not memory-bound: read saturation instead.
- CuTe DSL kernels (FA4, QuACK, FlashInfer) are version-coupled to `nvidia-cutlass-dsl`: pin the
  version you tuned on. Install QuACK with pip, not uv (cutlass#3259).
- NCCL network buffer registration is off while PXN is on (`NCCL_PXN_DISABLE=1`).

## Sources

- Nsight Compute CLI: https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html
- Nsight Compute Profiling Guide: https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
- Nsight Systems User Guide: https://docs.nvidia.com/nsight-systems/UserGuide/index.html
- CUDA Binary Utilities (cuobjdump, nvdisasm):
  https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html
- PTX ISA: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
- Blackwell tuning guide: https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html
- CUDA Programming Guide: https://docs.nvidia.com/cuda/cuda-programming-guide/
- KernelWiki: https://github.com/mit-han-lab/KernelWiki
- nccl-tests: https://github.com/NVIDIA/nccl-tests
