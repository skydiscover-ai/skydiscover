---
name: trainium
description: >-
  Profiling and tuning on AWS Trainium/Inferentia (NeuronCore v2-v4) with Neuron Explorer, NKI and
  nrtpy. Read before you measure, profile or write NKI kernels for anything on Trn1, Inf2, Trn2 or
  Trn3.
---
# Trainium profiling

AWS Trainium Trn1/Inf2 (NeuronCore-v2), Trn2 (NC-v3) and Trn3 (NC-v4).

## Tools and access

- Neuron Explorer (`neuron-explorer capture|view|inspect|show-session`) writes parquet tables you
  query with pandas or DuckDB.
- `neuron-monitor` streams live JSON; nrtpy loads, times and traces a NEFF; the NKI CPU
  simulator checks correctness only.
- Recipes here target Neuron SDK 2.32 and NKI 0.6.0: run `pip show nki` and
  `neuron-explorer --version` first, and record both with your results.
- `nki.benchmark`, `nki.profile`, `nki.baremetal` and `nki.simulate_kernel` raise 'not available';
  `neuronxcc.nki.*` inside a kernel is a compile error. Latency comes only from a capture or nrtpy.
- Capture and nrtpy execute a NEFF on a real NeuronCore: run them when `neuron-ls` lists a device,
  else use the simulator and static reading. `neuron-explorer view`, parquet/DuckDB analysis of any
  NEFF+NTFF you hold, and the simulator always run.
- Use one profile folder per run; pin `NEURON_RT_VISIBLE_CORES` per concurrent agent.

## Capture

- NKI kernel flow. Debug metadata is embedded at compile time: set it before compiling and clear the
  NEFF cache, or `nki_source_location` comes back NULL:
  ```
  export NEURON_FRAMEWORK_DEBUG=1 XLA_IR_DEBUG=1 XLA_HLO_DEBUG=1 NKI_DEBUG_INFO=True
  # run once, e.g. torch_neuronx.trace(..., compiler_workdir='./compiler_workdir') -> graph.neff
  neuron-explorer capture -n ./compiler_workdir/graph.neff -s profile.ntff \
      --profile-nth-exec=2 --enable-dge-notifs IN1 x.npy IN2 y.npy   # -> profile_exec_2.ntff
  ```
- `--enable-dge-notifs` (or `NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1`) fills the DmaPacket tables and
  names DMAs. Drop both if capture times out (many DGE instructions overflow the notification
  queue).
- Without `<NAME> <FILE>` pairs, capture zero-fills every input: pass real data for data-dependent
  kernels (MoE routing, gather, top-k, masks); `--ignore-exec-errors` continues past errors.
- Isolated single core: compile with `NEURON_CC_FLAGS='--target trn2 --lnc 1'`, run with
  `NEURON_LOGICAL_NC_CONFIG=1` (compiler and runtime LNC must match) and
  `NEURON_RT_VISIBLE_CORES=<n>`. LNC is 1 or 2 only; the Trn2 runtime default is 2.
- NKI launch: `kernel[lnc](...)` must equal `NEURON_LOGICAL_NC_CONFIG`; plain `kernel(...)` means
  LNC 1, so it errors under the Trn2 default. With LNC 2, split work on `nl.program_id(0)` and
  divide utilization by 2.
- Set the target with `NEURON_PLATFORM_TARGET_OVERRIDE=trn1|trn2|trn3`.
- Any framework, no code change: `NEURON_RT_INSPECT_ENABLE=1 NEURON_RT_INSPECT_OUTPUT_DIR=./out`
  records a system profile. Add `NEURON_RT_INSPECT_DEVICE_PROFILE=model` (or `1`) for compiled
  graphs: first execution of each unique NEFF per core, sync only. Use `=session` for vLLM, eager
  mode, PJRT runtimes (PyTorch native, JAX) or repeated executions of one NEFF.
- Filters: `NEURON_RT_INSPECT_EVENT_FILTER_NC=0-3`,
  `NEURON_RT_INSPECT_EVENT_FILTER_TYPE=hardware|software` (`^` excludes, e.g. `hardware,^cc_exec`).
  On 'events were dropped due to full ring buffers', raise
  `NEURON_RT_INSPECT_SYS_TRACE_MAX_EVENTS_PER_NC`.
- One capture mechanism per run: INSPECT_ENABLE together with torch.profiler or jax.profiler.trace
  gives empty or partial traces.
- JAX: `NEURON_RT_INSPECT_DEVICE_PROFILE=1` plus OUTPUT_DIR with jax.profiler.trace, no
  INSPECT_ENABLE.
- PyTorch native: torch.profiler with NeuronConfig (modes DEVICE/RUNTIME/CPU_UTIL/HOST_MEMORY);
  set TORCH_NEURONX_NEFF_CACHE_DIR to the output directory so NEFFs land beside NTFFs.
- nrtpy, in its own venv (the nrtpy and nki wheels conflict): `NrtpyModel.load_from_neff(path)`,
  then `model.benchmark(inputs=..., warmup_iter=10, benchmark_iter=100, mode="device")` returns
  mean/min/max/std ms of NeuronCore time only; `mode="host"` adds the round trip;
  `model(inputs=..., save_trace=True, ntff_name="k.ntff")` writes an NTFF.
- Simulator: `NKI_SIMULATOR=1` (PyTorch, not JAX) or `nki.simulate(kernel)(args)`; it models no
  timing or SBUF/PSUM capacity. `NKI_PRECISE_FP=1` (default) models bf16/fp8 rounding; `=0` runs in
  FP32 to isolate algorithmic bugs.

## Commands

| Tool | Command | Gives |
|---|---|---|
| capture | `neuron-explorer capture -n k.neff -s p.ntff [--num-exec N] [--profile-nth-exec M] [IN1 x.npy ...]` | executes the NEFF, records NTFF(s) |
| capture gates | `--check-output-determinism` (CRC32 vs exec 1), `--disable-profile` (execute only), `--save-output[-npy]` | determinism gate / fast run / outputs |
| collectives | `-r <workers-per-node> --collectives-worker-count N [-i <rank>\|all]` | per-rank NTFFs (`_rank_{id}` suffix) |
| view (parquet) | `neuron-explorer view -n k.neff -s p.ntff --data-path db --display-name k --ingest-only` | parquet under `db/profiles/global/k@latest/`; `--output-format parquet --output-file <dir>` writes into `<dir>` |
| view (summary) | `--output-format summary-json` | Summary metrics, JSON keyed by NEFF hash |
| view (SQL) | `neuron-explorer view ... --disable-ui`, then POST `/api/v1/db/<display-name>/_search` on :3002 with `{"type":"databaseExplorerQuery","tableName":"Instruction","query":"SELECT ..."}` | DuckDB SQL, SELECT only |
| inspect | `neuron-explorer inspect -o <dir> <cmd>` (`-n` caps trace events) | host vs device split (system-only <2% CPU): NEFFs, per-vnc NTFFs, ntrace.pb, cpu_util.pb, host_mem.pb |
| schema | `neuron-explorer view --show-profile-schema` | exact table/field names for the installed version |
| per-exec cycles | `neuron-explorer show-session -s p.ntff --show-errors -j` | JSON with `NeffNodes[].NodeInfo.Graphs[].{NC, CycleCount}` |
| live | `neuron-monitor` | `neuroncore_utilization`, `flops`, `latency_stats.device_latency` p0..p100, error counts |

- NTFF naming: `--num-exec=1` gives profile.ntff; `--num-exec=N` gives profile.ntff plus
  profile_exec_2..N.ntff; adding `--profile-nth-exec=N` gives only profile_exec_N.ntff and skips the
  warmup of execution 1.
- Read the Warning table first: its rows flag data-quality problems.
- Large tables split into numbered files (glob `BirInstruction*.parquet`); a table exists only if
  that activity occurred.
- Hotspots: `pd.read_parquet('.../Instruction.parquet').groupby(['engine','opcode'])['duration_ns']`
  `.agg(['count','sum'])`; group by `nki_source_location` (or `bir_debug_info_source_location`) for
  hot lines.
- TensorE opcodes are LDWEIGHTS (stationary load) and MATMUL, not the guides'
  LoadStationary/MultiplyMoving.

## Metrics that matter

Per NeuronCore unless noted. Docs disagree on some limits, so read floors from the profile's
Metadata table: `dma_ddr_bandwidth`, `hbm_ddr_bandwidth`, `tensor_engine_num_rows`,
`tensor_engine_num_cols`, `tensor_engine_clock_freq`, `vector_engine_clock_freq`.

| Limit | Trn1/Inf2 (NC-v2) | Trn2 (NC-v3) | Trn3 (NC-v4) |
|---|---|---|---|
| TensorE 128x128 PE | 2.8 GHz; 92 BF16 / 23 FP32 TFLOPS | 2.4 GHz; 79 BF16 / 158 FP8 (double_row) / 20 FP32 | 2.4 GHz; 79 BF16 / 315 MXFP8-MXFP4 / 20 FP32 |
| SBUF (128 partitions) | 24 MiB (192 KiB/part) | 28 MiB (224 KiB/part) | 32 MiB (256 KiB/part) |
| PSUM | 2 MiB; 16 KiB/part = 8 banks x 2 KiB (bank = 512 FP32) | same | same; matmul can write BF16 to PSUM |
| nc_matmul max tile | stationary [128,128], moving free ≤512 (one bank) | same | moving free ≤4096 FP32 / 8192 BF16 (all 8 banks) |
| VectorE | 1.12 GHz; 128 el/cyc | 0.96 GHz; 512 BF16/FP16 el/cyc (256 other) | 1.2 GHz; 512 BF16/FP16/FP8 el/cyc (256 other) |
| DMA (16 engines/NC) | 17 B/ns each ≈ 272 GB/s | 23 B/ns ≈ 368 GB/s | 33 B/ns ≈ 528 GB/s |
| Chip | 2 NC; 32 GiB HBM @ 820 GB/s | 8 NC; 96 GiB @ 2.9 TB/s | 8 NC; 144 GiB @ 4.9 TB/s |

- SBUF has ~20x HBM bandwidth and no hardware cache: arithmetic intensity counts HBM bytes, spills
  and reloads included.
- Partition-start rules: a tensor over 64 partitions must start at partition 0; 33-64 at 0 or 64;
  ≤32 at 0/32/64/96. No partition-dimension striding; NKI 0.6.0 rejects compute operands over 128
  partitions.

| Metric (exact name) | Meaning | Healthy vs bad |
|---|---|---|
| `total_time` (Summary, seconds) | on-device span; excludes host, runtime and host-device copies | the number to climb |
| `tensor_engine_active_time_percent`, `vector_…`, `scalar_…`, `gpsimd_…`, `sync_engine_active_time_percent`, `dma_active_time_percent` | share of `total_time` each engine runs an instruction (semaphore waits excluded) | one engine ≥90% = compute-bound; all well below = serialization between engines |
| `mbu_estimated_percent` | HBM bytes / `total_time` / peak of ONE HBM stack | ≥60% = memory-bound |
| `mm_arithmetic_intensity` vs `peak_flops_bandwidth_ratio` | (hardware − transpose FLOPs) / HBM bytes vs machine balance | below the ratio = memory-bound |
| `mfu_estimated_percent`, `mfu_inst_estimated_percent`, `hfu_estimated_percent`, `*_max_achievable_estimated_percent` | MFU: model (HLO) FLOPs, 0 for NKI, so read `mfu_inst_*` (traced MATMULs minus transposes); HFU: all TE FLOPs | far below max-achievable = data-movement waste; HFU ≫ MFU = TE busy on transposes or padding |
| `hbm_read_bytes`, `hbm_write_bytes`, `spill_save_bytes`, `spill_reload_bytes`, `sbuf_read_bytes`, `sbuf_write_bytes` | HBM traffic and the spill part of it | drive spills to 0; spill reloads > 25% of HBM reads is an alarm |
| `adjusted_hardware_flops`, `adjusted_transpose_flops`, Instruction `adjusted_flops` | BF16-equivalent FLOPs: FP32 4.0x; FP8 0.5x on Trn2/Trn3, 1.0x on Trn1/Inf2; UINT8 0.5x; MXFP8/MXFP4 0.25x on Trn3 | divide these, never raw FLOPs, by the BF16 peak |
| `transpose_flops`, Instruction `tensor_instruction_type` (REGULAR/TRANSPOSE) | TE work spent on layout changes | > 10% of hardware FLOPs = layout alarm |
| `dma_transfer_average_bytes`, `dma_transfer_count`, `dynamic_dma_packet_percent` | DMA payload size and descriptor mix | small average = descriptor-bound DMA |
| Instruction `evt_wait_time_ns`, `dma_wait_time_ns` | time the instruction waited on a semaphore or a DMA | high at loop boundaries = cross-engine sync; high DMA wait = load not overlapped |
| TensorInfo `load_to_sbuf_repeat_factor`, `load_to_sbuf_dma_count` | bytes loaded into SBUF / tensor size | ~1 = loaded once; > 1 = reloads, sort descending |
| Throttle `k`, `n` (utilization_limit = k/n); ThrottleSummary `throttle_active_time_percent`, `max_achievable_util_with_throttling_percent` | TE cap from dI/dt or power limits | only Active Throttled % costs real work |

## Symptoms and levers

Numbers are Trn2 unless noted. Substrate choice per op class: techniques/kernels.md.

- Vendor baselines to beat (NKI Library, `nkilib`; `_cte` = prefill, `_tkg` = decode):
  `attention_cte`, `attention_tkg`, `mlp`, `qkv`, `output_projection_*`, `moe_cte`, `moe_tkg`,
  `rmsnorm_quant`, `router_topk`, `rope`, `cumsum`; experimental `transformer_tkg`, `matmul_mxfp8`,
  `attention_mxfp8_tkg`, `gpsimd_topk`, `selective_scan`, `ssd`.

| Symptom | Likely cause | Lever |
|---|---|---|
| DMA ~100%, TE low, repeat factor > 1 | operand reloads | block loads so tiles stay resident, then use larger row loads |
| DMA busy at < 60% of bandwidth; payload < 4 KiB/partition | fragmented DMA | widen the dma_copy free dim to ≥4 KiB/partition (minimum 2 KiB: 512 fp32 / 1024 bf16 / 2048 fp8); use P=128 so all 16 engines run |
| `spill_save_bytes`/`spill_reload_bytes` > 0 | SBUF overflow | if spill traffic is over ~30% of SBUF read/write bytes, fuse producer and consumer loops tile by tile; if already blocked, shrink the block; declare per-iteration buffers inside the inner loop |
| TE active, TFLOPS far below dtype peak | undersized tiles | full K=128 / M=128 / N=512 tiles reach 98% of 78.6 TFLOPS, small tiles 39%; K and M losses are linear, N losses smaller; read tile sizes from MATMUL `operands` per source line; small stationary tiles: row tiling (`tile_position`/`tile_size`, 2x64 on NC-v2+, 4x32 on NC-v3+) runs matmuls in parallel |
| TE slow on FP32 or skinny shapes | FP32 costs 4x; wrong operand mapping | downcast to BF16 before matmul; map the short tensor to moving (fast LoadStationary: a MM every ~64 cycles, not ~128); 0/1 FP32 tiles (masks, identity): `is_stationary_onezero`/`is_moving_onezero`, up to 2x |
| TE loses time in bursts | dI/dt throttling (Trn2/Trn3): starts at ~50%, ramps over ~3 us, re-engages when util < 50% over any ~3 us window | keep TE ≥50% busy, overlap DMA with compute, bridge idle gaps with dummy matmuls |
| TE waits on PSUM eviction | one accumulation bank | rotate accumulation groups over the 8 PSUM banks (`nl.ndarray(..., buffer=nl.psum, address=(0, bank*2048))`, offset in bytes; `psum_num_banks` = usable count); NC-v3+: ScalarE and VectorE evict from different banks in parallel; NC-v4: BF16 PSUM output halves eviction bytes |
| `transpose_flops` > 10% | layout | swap stationary/moving so the output lands in the consumer's layout; prefer TensorE transpose (`is_transpose=True`, 2x for FP32) over VectorE (32x32 max); `nisa.dma_transpose` HBM→SBUF reaches 90% of DMA rate (output partitions a multiple of 128, inner free dim a multiple of 16; hwdge: 2-byte dtypes, last dim ≤128, `src.shape[0]` in {1,2,4,8,16}), SBUF→SBUF 50%; NC-v4 hides TE transposes behind matmuls |
| engine idle gap | first instruction after the gap: engine-named semaphore (`S[4] (Scalar)`) = cross-engine dependency; `q...` (qSyncIO0) = DMA wait; qSyncSpillReload0 = spills | pipeline tiles across engines / prefetch and overlap loads / anti-spill work |
| VectorE/ScalarE bound (softmax, norms) | elementwise chains | fuse into one `nisa.activation(op, data, bias, scale)` (3x) plus `activation_reduce` for a free reduction; NC-v4 `nisa.activate2` adds two-stage scale/bias; keep ≥128 elements/partition (~100 cycles fixed cost per instruction, ~60 per SBUF/PSUM access; innermost stride > 16 B halves bandwidth); replace serial 1-element chains with `nisa.tensor_tensor_scan` |
| `performance_mode` null or '2x' where '4x' expected | fast path off | 4x tensor_copy/tensor_scalar needs both sides in SBUF, BF16/FP16, contiguous innermost dim; NC-v4 ScalarE also has a 2x BF16/FP16 mode for these, so split work across engines; NC-v4 softmax: `nisa.exponential` on VectorE (4x ScalarE `activation(op=nl.exp)`, fused max-subtract and sum) |
| vector instruction on < 128 partitions | partition under-fill | 64 partitions cost the same as 128: write two 64-partition tiles into one 128-partition tensor and reduce once (2x) |
| GpSimd busy generating descriptors | swdge | `dge_mode`: fully static → `none` (host-built descriptors); dynamic but direct → `hwdge` from ScalarE (`engine=nisa.engine.scalar`, ~600 ns per DMA); only `swdge` does `vector_offset` gather/scatter; add `name='...'` to DMAs |
| FP8 run, no speedup | double mode off | `perf_mode=nisa.matmul_perf_mode.double_row`: stationary [128,2,≤128], moving [128,2,≤512], K split over the size-2 dim (pad odd K with zeros); FP8_E4/E5 only (E3 runs at BF16 speed); NC-v4 OCP `float8_e4m3fn` never mixes with legacy `float8_e4m3`; no column tiling; confirm via `adjusted_flops` 0.5x |
| Trn3 compute-bound, tolerance allows | MX unused | `nisa.nc_matmul_mx` (4x BF16, effective K=512; x4 packed dtypes + `float8_e8m0fnu` scales; 32-element groups as 8 partitions x 4; partition dim a multiple of 32; row tiling only) with online `nisa.quantize_mx` (VectorE, BF16/FP16 in, MXFP8 out; scale = 2^(floor(log2 amax) − (Emax − 1))); MXFP4 saves bytes, not TE time |
| scheduler issues a DMA late or serializes | compiler ordering | `kernel.with_schedule([("later", "earlier")])` over `name='...'` instructions (first runs after second); `with nl.no_reorder():` blocks |
| decode bound by weight movement | HBM round trips per layer; MoE experts known only after routing | baselines `transformer_tkg` (fused layers, SBUF residual, SBUF-to-SBUF all-reduce, H a multiple of 128) and `moe_tkg`; overlap expert DMA with compute on several engines |
| device fast, wall slow | host/framework overhead | `neuron-explorer inspect` for the split; keep the NEFF resident; batch launches |

## Target and yardstick

- Cost map: merged instruction time grouped by `nki_source_location`, or per NEFF from a system
  profile.
- Bounds ladder (always interval-merge: raw duration sums double-count overlap): memory_bound =
  merged DmaPacket time; memory_bound_ideal = DmaPacket `transfer_bytes`
  (`queue_type != 'instruction'`, `transfer_bytes > 4`) / `dma_ddr_bandwidth`; no_reloads = IN/OUT
  TensorInfo `size` / `dma_ddr_bandwidth`; compute_bound = merged tensor ActiveTime;
  compute_bound_ideal = MATMUL `adjusted_flops` / TE peak ('useful' variant drops TRANSPOSE rows);
  perfect_pipeline = max per-engine active time; bn_speedup = total_time / max(bound, slowest
  non-improved engine).
- Each gap in the ladder names the lever: DMA idle → overlap; DMA inefficiency → coalesce; excess
  traffic → reloads and spills; TE idle → pipelining; TE underutilization → tiles and throttling;
  transposes → layout.
- Device yardstick (AWS nki-library harness): profile every run (`--num-exec N`, no
  `--profile-nth-exec`), run `show-session -j` on each NTFF, read
  `NeffNodes[].NodeInfo.Graphs[].{NC, CycleCount}`, drop values outside Q1 − 1.5·IQR .. Q3 +
  1.5·IQR, average per physical core, take the max over cores.
- Noise floor: QCD = IQR / median x 100; deltas smaller than QCD are noise. Timing-only A/B:
  `--disable-profile` or nrtpy `benchmark(mode="device")` mean and std.
- Summary yardstick: `--output-format summary-json`, parse `next(iter(data.values()))`, climb
  `total_time` (hardware-measured). MFU = (`adjusted_hardware_flops` − `adjusted_transpose_flops`) /
  (2 x 128 x 128 x 2.4e9 x `total_time` x LNC) on Trn2 and Trn3.
- Framework yardstick: 3+ warmup iterations, `torch.neuron.synchronize()`, time 50 iterations,
  synchronize again; never read iteration 0 (compile + load). `neuron-monitor` `device_latency`
  p50/p99 is runtime-measured and excludes host time.
- Mapping to the grade: device numbers (`total_time`, CycleCount, nrtpy device mode) exclude host
  and launch time. If the grade times a framework call, confirm every win on the real grade.
- Determinism gate once per candidate: `--check-output-determinism`; per-instruction `crc_out` must
  match across runs. A `numerical` error count > 0 in neuron-monitor means NaNs during the run.
- Calibration: AWS's tuned 4096x4096 BF16 GEMM lands 3% above adjusted FLOPs / 78.6 TFLOPS with
  TE active 98.9%, even with a 3x operand reload left in.
- Stop: one engine ≥90% active, or MBU ≥60%, means the region is tapped.

## Pitfalls

- A measured ~0.2 ms usually means you timed async queue submission, not execution: synchronize, or
  use nrtpy device mode.
- One profiled job per NeuronCore: co-tenancy corrupts the numbers.
- Device profiling reserves ~5 GB HBM on Trn2/Trn3: kernels near the HBM limit can OOM only when
  profiled. Filter cores at capture or time with `--disable-profile`. NTFFs over ~5 GB can fail
  processing (ERROR_PROCESS_INCOMPLETE).
- Regions under the amber 'Small DMA transfers' band can lose profiling data: coalesce the DMAs,
  then re-profile.
- In PyTorch, reference math and RNG on device each compile to their own NEFF: run them on CPU.
- Capture and inspect pair files by numeric ID (`neff_<id>_vnc_0.neff` ↔ `<id>_vnc_0.ntff`);
  torch.profiler output does not (`profile_nc_<n>_session_<m>.ntff`).
- `NEURON_RT_STOCHASTIC_ROUNDING_EN=1` (on by default in PyTorch-Neuron with `XLA_USE_BF16=1`) makes
  results non-deterministic and biased vs a CPU/GPU reference; set `=0` (RNE) before comparing.
- `accumulate=True` on uninitialized PSUM is undefined behavior; on NC-v2/NC-v3 so is matmul
  accumulation onto PSUM that a non-matmul instruction (memset, tensor_copy) initialized.
- NKI API rules that break old kernels: `dma_copy` cannot read PSUM (tensor_copy to SBUF first);
  list kernel arguments must be tuples; outputs need `buffer=nl.shared_hbm`; use `nl.fori_loop` /
  `nl.while_loop`, not `nl.dynamic_range` or `while reg:`.
- Some `*_percent` fields are fractions (1.0 = 100%), e.g. `average_utilization_limit_percent`;
  AWS's harness multiplies `mbu_estimated_percent` by 100. Check the scale on a known profile before
  thresholding.
- Re-base floors per dtype and NC version: NC-v2 lacks double-row FP8, TE transpose mode, hwdge and
  parallel Vector/GpSimd SBUF access.

## Sources

- Neuron Explorer: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-explorer/
- NKI guides and API reference: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/
- NKI architecture guides (Trn1/Inf2, Trn2, Trn3):
  https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/
- nrtpy validate/benchmark tutorial: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/neuron-runtime/nrtpy/tutorial-validate-benchmark.html
- neuron-agentic-development skills: https://github.com/aws-neuron/neuron-agentic-development
- nki-library (kernel list, profiler harness): https://github.com/aws-neuron/nki-library
