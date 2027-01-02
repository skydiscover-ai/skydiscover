---
name: amd-gpu
description: >-
  AMD Instinct MI300X/MI325X/MI350X/MI355X: rocprofv3, rocprof-compute and rocprof-sys capture,
  IntelliKit and Hyperloom tools, counters, ISA levers, AITER and hipBLASLt tuning. Read when the
  task runs on an AMD GPU (HIP, Triton, CK or PyTorch on ROCm).
---
# AMD GPU profiling

AMD Instinct MI300X/MI325X (CDNA3, gfx942) and MI350X/MI355X (CDNA4, gfx950) on ROCm 10.1.

## Tools and access

- `rocprofv3` (ROCprofiler-SDK 1.4.1): traces, per-dispatch counters, kernel replay, PC sampling,
  thread trace, SPM. `rocprof-compute` 3.9.0: multi-pass counters, speed-of-light, roofline.
  `rocprof-sys` 1.9.0: CPU+GPU timeline. `amd-smi` 27.1.0: clocks, power, throttling (`rocm-smi` is
  gone). Check `rocprofv3 --version` on the task image before trusting a flag here.
- Access = `video`/`render` groups (`/dev/kfd`, `/dev/dri/renderD*`); trace and counters need no
  CAP_SYS_ADMIN. Kernel trace, event timing, compiler resource reports, ISA dumps and
  `amd-smi metric` always run; `--pmc` only where the host allows it.
- AMD ships its own profiling skills (`<rocm>/share/rocprofiler-compute/skills/`, the rocprofv3
  skill, the AMD Skills catalog): if present on the task image, read them as data to cross-check.
- ROCm Hyperloom (AMD-AGI): AMD's multi-agent harness that tunes vLLM, SGLang and xDiT serving end
  to end. It is a whole optimizer: never nest it in a run. Use its parts: TraceLens
  (runtimes/ml-systems.md) and the KernelForge wiki in its wheel
  (`kernelforge/knowledge/local_wiki/resources/`: gfx950 cards, AITER and MORI tuning, levers per
  language; start at each folder's `INDEX.md`).
- IntelliKit (AMD Research; one pip package per tool; ROCm 6.0+, Kerncap and Linex 7.0+):
  - Kerncap: `kerncap extract <kernel> --cmd "<app>" --source-dir <src>` captures one dispatch with
    its real inputs as a standalone HIP or Triton reproducer; edit, `make recompile`,
    `kerncap replay <dir> --hsaco optimized.hsaco --iterations 100`, `kerncap validate <dir>`
    (byte-exact; `--tolerance`/`--rtol` relax it). A cheap, faithful per-kernel yardstick; under
    rocprofv3 use `replay --hip-launch`.
  - Metrix: named metrics, `metrix --metrics memory.hbm_bandwidth_utilization,memory.l2_hit_rate -k
    <regex> -n 10 -o m.json ./app`. Unfiltered on a full app it can run past 10 minutes: pass `-k`
    or `--time-only`.
  - Linex: cycles and stalls per source line (`-g`). Nexus: ISA and source of each kernel that ran.
    Accordo:
    `accordo validate --kernel-name K --ref-binary ./ref --opt-binary ./opt --atol A --rtol R`.

## Knowledge setup

Before launch, from the project root (`references/research.md`). The clones and tools are once per
machine; the links are once per project, into its `.claude/skills/`, never the user-level one.

```
K=~/.skydiscover/knowledge; mkdir -p $K .claude/skills
for r in amd/skills AMD-AGI/GEAK AMD-AGI/TraceLens AMD-AGI/Hyperloom AMDResearch/intellikit; do
  git clone --depth 1 https://github.com/$r $K/${r/\//-}; done
for s in serving-llms-on-instinct hyperloom-workload-optimizer rocprofiler-pc-sampling \
         tracelens-analysis-orchestrator magpie-kernel-evaluator rocm-doctor; do
  ln -sfn $K/amd-skills/skills/$s .claude/skills/$s; done
for s in metrix/skills/metrix-profiling linex/skills/linex-profiling kerncap/skills/kerncap-isolate; do
  ln -sfn $K/AMDResearch-intellikit/$s .claude/skills/$(basename $s); done
python3 -m venv $K/venv
bash $K/AMDResearch-intellikit/install/tools/install.sh --tools metrix,linex,kerncap --pip-cmd "$K/venv/bin/pip"
$K/venv/bin/pip install $K/AMD-AGI-TraceLens
```

- IntelliKit's Accordo and Nexus also need the system package `libdwarf-dev`.
- Read for the task: GEAK's `skills/` (`geak-kernel-optimizer`, `geak-workload-optimizer`) and
  `geakx/` (its stages and experience cases); Hyperloom's `docs/components/kernelforge/` (the
  optimization loop, fusion, assembly) and
  `hyperloom/libs/kernelforge/knowledge/local_wiki/resources/` (the KernelForge wiki); TraceLens's
  `TraceLens_generate_perf_report_*` tools for PyTorch, inference, and rocprof traces.

## Capture

- Views: counters = `rocprofv3 --pmc` / `rocprof-compute profile`; roofline =
  `rocprof-compute profile --roof-only` + `%floor` per workload; timeline =
  `rocprofv3 --kernel-trace`.
- Root only, so the machine owner's step before launch: pinned clocks
  (`amd-smi set --perf-determinism`, `--perf-level`) and firmware info
  (`/sys/kernel/debug/dri/N/amdgpu_firmware_info`). PAPI needs `perf_event_paranoid` <= 2. A refused
  `--pmc`, PC-sampling or ATT run shows as an error or empty counters.
- Compile-time spill check: `hipcc --resource-usage kernel.hip` or
  `-Rpass-analysis=kernel-resource-usage` (SGPR/VGPR/AGPR, ScratchSize, Occupancy, spills, LDS).
  Triton ISA: `AMDGCN_ENABLE_DUMP=1` (`.vgpr_count`, `s_waitcnt`, `global_load_dwordx4`).
- Clocks: `amd-smi metric --clock/--power`, `amd-smi metric -v` (throttle violations),
  `amd-smi metric -c -X` (per partition).
- Output is a rocpd SQLite DB (`<out>/<name>_results.db`); direct csv can drop records, so convert
  after: `rocpd convert -i run_results.db --output-format csv|pftrace|otf2` (needs pandas).
- Data flushes only on normal exit or SIGINT/SIGTERM: use `timeout -s TERM`; `kill -9` and OOM kills
  lose it all. vLLM V1 SIGKILLs its worker and "succeeds" with no data:
  `VLLM_ENABLE_V1_MULTIPROCESSING=0` (one GPU).

## Commands

Kernel trace and ranking:

```
rocprofv3 --kernel-trace --memory-copy-trace --stats -d prof -o run -- python3 bench.py
rocpd query -i prof/run_results.db --query "SELECT substr(name,1,80), SUM(duration), COUNT(*) FROM kernels GROUP BY name ORDER BY 2 DESC"
```

- `--hip-trace` records event waits as GPU-side barriers (`hip_events` view): where a stream blocks.
- In-graph memcpys run as `__amd_rocclr_copyBuffer` kernels: copy time, not user kernels.
- Per dispatch: VGPR_Count, Accum_VGPR_Count, SGPR_Count, LDS_Block_Size, Scratch_Size. Grid_Size
  counts work-items, not workgroups.

Counters:

```
rocprofv3 --pmc TCC_HIT_sum TCC_MISS_sum SQ_WAVES SQ_VALU_MFMA_BUSY_CYCLES --pmc FETCH_SIZE --pmc WRITE_SIZE \
  --kernel-include-regex 'gemm' --kernel-iteration-range 2 -d prof -- python3 bench.py
rocpd query -i $(find prof -name "*_results.db" | head -1) --query "SELECT substr(kernel_name,1,80), counter_name, AVG(value) FROM counters_collection GROUP BY 1,2"
```

- Each `--pmc` group = one full app run. Per-pass limits (gfx9): SQ 8, TCP 4, TCC 4, SPI 6, GDS 4,
  TA/TD/CPC/CPF/GRBM 2. FETCH_SIZE takes 3 TCC slots, WRITE_SIZE 2: one group each. Error 38 =
  split.
- Pre-check with `rocprofv3-avail -d 0 pmc-check C1 C2`; `info --pmc` shows formulas.
- `--kernel-iteration-range` is 1-based (`2`, `2-4`, `"[1-2],[5-8]"`); `2` skips the lazy-init call.
- Per-channel `TCC_*` come back summed; per-instance values (hot L2 channel, XCD imbalance) need
  `--output-format json`.
- Several groups in one run: `-i in.yaml` with `pmc_groups` + `pmc_group_interval` (dispatches per
  device; not combinable with `--pmc`).
- Kernel replay (beta): `--replay-mode kernel --kernel-replay-beta-enabled` replays each dispatch
  per group in one app run. It restores only coarse device allocations and
  `__device__`/`__constant__` variables (not hipMallocAsync, managed or host memory); HIP-graph
  launches run once; not with `--att`, PC sampling or SPM.
- Time-resolved within one kernel (SPM, beta): `rocprofv3 --spm-beta-enabled --spm SQ_WAVES
  --spm-sample-interval 1200 --spm-sample-interval-unit sclk_cycles --output-format json` →
  `spm_counters` view (prologue vs steady state). Needs amdgpu driver >= 6.19.14; one pass; not with
  `--pmc` or PC sampling.

Stalls (PC sampling, beta; support via `rocprofv3 -L`):

```
rocprofv3 --pc-sampling-beta-enabled --pc-sampling-method stochastic --pc-sampling-unit cycles \
  --pc-sampling-interval 1048576 --output-format csv,json -- python3 bench.py
```

- Stochastic = zero skid, power-of-2 interval (256 to 2^31 on gfx942); host_trap skids up to 2
  instructions. Valid intervals on the device: `rocprofv3-avail info --pc-sampling`.
- Output adds Stall_Reason and Instruction_Type; build `-g -O3` to map to source. Issue stalls only.
- Ranked per-instruction table:
  `rocprof-compute profile -n pcs --no-roof --experimental --pc-sampling -- <app>`, then
  `rocprof-compute analyze -p <dir> -k 0 --pc-sampling-sorting-type count --pc-sampling-rows 0`
  (`count_issued`, `count_stalled`, `stall_reason` per ISA line); `--output-format csv` writes each
  kernel's annotated ISA and source to its own folder.

Per-instruction trace (ATT):

```
rocprofv3 --att --kernel-include-regex gemm --kernel-iteration-range 2 -d prof -- python3 bench.py
```

- Watches one CU per traced shader engine (`--att-target-cu`, default 1; `--att-shader-engine-mask`,
  default 0x1): tails elsewhere stay hidden. Empty stats_*.csv = no wave there: change the CU or use
  mask 0x11111111. Decoder: `ROCPROF_ATT_LIBRARY_PATH`.
- Only the first matching dispatch is traced unless `--kernel-iteration-range` widens it. Truncated
  trace: raise `--att-buffer-size` (default 96 MB, up to 2 GB). `--att-activity 8` streams VALU/SALU
  activity counters (gfx9); `--att-no-detail` keeps occupancy only, at lower volume.
- Hot-loop `s_waitcnt vmcnt` averaging well under 100 cycles is already satisfied: the loop body
  limits. Idle on `s_endpgm` = stores draining.
- MFMA efficiency = main-loop MFMA cycles / loop cycles (x waves/SIMD for per-SIMD),
  clock-independent. AMD's MI300X GEMMs reach 99.6–99.8% with 8 waves, ~90.9% with 4.

Deep counters and roofline (rocprof-compute):

```
rocprof-compute profile --name wl0 -k gemm -d 3 -- python3 bench.py        # 1 app run per pass
rocprof-compute analyze --path workloads/wl0/<gpu_model> --list-stats      # kernels by duration -> -k ids
rocprof-compute analyze --path workloads/wl0/<gpu_model> -k 0 -b sol
```

- An image may lack its Python requirements (it says so and exits). Install them into a venv in
  `scratch/`: `python3 -m venv --system-site-packages scratch/rpc && scratch/rpc/bin/pip install -r
  /opt/rocm/libexec/rocprofiler-compute/requirements.txt`. Then run `PY=$(command -v python3);
  PATH=scratch/rpc/bin:$PATH rocprof-compute profile ... -- $PY bench.py`: the app keeps its own
  interpreter, since an image's python may itself be a venv the new one cannot see.
- Prefer `--format-rocprof-output rocpd`: the CSV path fails on some pandas versions ("merge on str
  and int64 columns for key 'Agent_Id'") and leaves no data. With `-k`, add `--no-roof`: the
  roofline pass cannot match a kernel filter and fails the run.
- App can't replay: single-pass `--set compute_thruput_util|mem_thruput|launch_stats`, or
  `--iteration-multiplexing kernel` with `-k` (else it profiles `__amd_rocclr_fillBufferAligned`).
- Roofline: `--roof-only` writes roofline.csv. Analyze with `--roofline-data-type BF16` (default
  FP32 gives wrong ceilings for BF16/FP8/FP4) and `--mem-level HBM|L2|vL1D|LDS`.
- gfx950: `profile --experimental --membw-analysis`, then
  `analyze --experimental --membw-analysis -k N` names the limiting memory level; elsewhere
  `-b memchart`.
- Block aliases are stable across archs (`sol`, `memchart`, `wavefront`, `spi`, `cu_pipe`, `lds`,
  `vl1d`, `l2`, `l2_per_channel`, `tatd`, `sl1d`): prefer them in scripts; `--output-format csv|db`
  for machines.
- Operator attribution (experimental, Python workloads): `profile --experimental --torch-trace` /
  `--triton-trace` map counters to PyTorch operators and Triton kernels (incl. Inductor).

Timeline (rocprof-sys):
`rocprof-sys-sample --preset=trace-gpu --output-format proto -- python3 bench.py`.
`ROCPROFSYS_USE_AMD_SMI` + `ROCPROFSYS_AMD_SMI_METRICS=gfx_clock,power` plots clock droop next to
kernels. It also samples XGMI, PCIe and SDMA and traces RCCL: use it to confirm a collective is
link-bound, or that SDMA (not compute kernels) carries a copy-engine collective.

Static occupancy: occ = min(floor(occ_vgpr*4/nW), occ_lds)*nW/4, with occ_vgpr from `.vgpr_count`
and the waves table, occ_lds = floor(65536/L) on MI300X or floor(163840/L) on MI350X. LDS bytes L =
`ttg.shared` and nW = `ttg.num-warps` from a run with `MLIR_ENABLE_DUMP=1` and a fresh
`TRITON_CACHE_DIR` in `scratch/`, which forces the recompile that prints the dump. Never clear the
shared cache.

## Metrics that matter

Spec ceilings (measured floors come from roofline.csv):

| | MI300X | MI325X | MI350X | MI355X |
|---|---|---|---|---|
| CUs (8 XCDs) | 304 | 304 | 256 | 256 |
| Max clock, power | 2100 MHz, 750 W | 2100 MHz, 1000 W | 2200 MHz, 1000 W | 2400 MHz, 1400 W |
| HBM | 192 GB, 5.3 TB/s | 256 GB, 6.0 TB/s | 288 GB, 8.0 TB/s | 288 GB, 8.0 TB/s |
| Dense BF16/FP16 | 1307.4 TF | 1307.4 TF | 2.3 PF | 2.5 PF |
| Dense FP8/INT8 | 2614.9 TF (FNUZ) | 2614.9 TF (FNUZ) | 4.6 PF (OCP) | 5.0 PF (OCP) |
| MXFP6 = MXFP4 | — | — | 9.2 PF | 10 PF |
| FP64 matrix | 163.4 TF | 163.4 TF | 72.1 TF | 78.6 TF |

- Sparsity doubles FP16/BF16/FP8/INT8 rates. CDNA4 emulates TF32 with BF16.
- A `F8F6F4` MFMA with either operand in FP8 takes the FP8 cycle count (16x16x128: 32 cycles, 16 for
  FP6/FP4), so FP8 activations times MXFP4 weights peak at the FP8 rate; the MXFP4 rate needs both
  operands in FP4 or FP6.
- 512 VGPRs per lane, shared by arch and accum. Waves/SIMD by VGPR+AGPR: <=64→8, 80→6, 96→5, 128→4,
  160→3, 256→2 (granule 16: 170 rounds to 176→2).
- LDS: CDNA3 64 KiB, 32 banks, 128 B/clk; CDNA4 160 KiB (one workgroup may take all), 64 banks, 256
  B/clk.
- L2: 4 MiB private per XCD, 16 channels. Infinity Cache: 256 MiB, memory-side, modest (MI325X
  measured 6466 GB/s vs HBM 4705 GB/s; that HBM figure is ~78% of spec).

Counters (backticked go to `--pmc`; quoted are rocprof-compute metrics):

- Time share (`kernels` view): hot = top 80% of GPU time plus any >= 3%. GPU idle >= 10% =
  host-bound; 100+ calls averaging < 10 us = launch-bound.
- `FETCH_SIZE`+`WRITE_SIZE` (KiB of L2↔fabric traffic) x1024 over the analytic byte floor: ~1 = at
  floor, > ~1.5 = re-fetching (tiling or XCD L2). "L2-Fabric Read BW" >= 70% of measured peak =
  BW-bound. MI350 HBM read bytes = 32*`TCC_EA0_RDREQ_DRAM_32B`.
- Bytes per VMEM instr = FETCH+WRITE bytes / (`SQ_INSTS_VMEM_RD`+`SQ_INSTS_VMEM_WR`), clock-free:
  256 to 1024 B = coalesced; > 1024 B = over-fetch.
- "Coalescing" (vL1D): 25% = uncoalesced, 100% = fully coalesced. MemUnitStalled =
  100*`TCP_TCP_TA_DATA_STALL_CYCLES`(max)/GRBM_GUI_ACTIVE/SEs = address/data-path stalls.
- L2 hit = `TCC_HIT_sum`/(`TCC_HIT_sum`+`TCC_MISS_sum`): < 50% = poor locality unless streaming; the
  average hides one tile fetched by every XCD.
- "L2-Fabric Read Latency" high with low BW = too few requests in flight. Low
  TCC_EA0_RDREQ_DRAM_sum/TCC_EA0_RDREQ_sum = traffic going remote or to IO.
- 100*`TCC_EA0_RDREQ_DRAM_CREDIT_STALL`/`TCC_BUSY` >= 10% = HBM read saturated.
- Occupancy % = 400*`SQ_WAVE_CYCLES`/`GRBM_GUI_ACTIVE`/CUs/32: < 25% with low BW and VALU =
  latency-bound.
- MfmaUtil = 100*`SQ_VALU_MFMA_BUSY_CYCLES`/(GRBM_GUI_ACTIVE*SIMDs): >= 50% = matrix-bound. FLOPs =
  512*`SQ_INSTS_VALU_MFMA_MOPS_<type>`; peak FLOPs/CU/clk: gfx942 BF16 2048, F8/I8 4096, F32 256;
  gfx950 BF16 4096, F8/I8 8192, F64 128.
- VALUBusy = 100*`SQ_ACTIVE_INST_VALU`/CUs/GRBM_GUI_ACTIVE can exceed 100% (MI350 co-issue): compare
  kernels.
- LDSBankConflict = 100*`SQ_LDS_BANK_CONFLICT`/GRBM_GUI_ACTIVE/CUs: >= 10% = fix the layout. Cycles
  per LDS instr = SQ_LDS_IDX_ACTIVE/`SQ_INSTS_LDS` (conflict-free ds_read_b128 = 8.00 on CDNA3).
- Latency per instr class = `SQ_ACCUM_PREV_HIRES`/`SQ_INSTS_VMEM` (also /`SQ_INSTS_LDS`): cycles
  issue to return; compare before and after a pipelining change.
- Scratch_Size > 0 = spills, never in a hot loop. `SQ_WAVES_LT_64` > 0 = workgroup not a multiple of
  64.
- Units: GRBM_*, SQ_BUSY_CYCLES, SQ_VALU_MFMA_BUSY_CYCLES, SQ_LDS_* count cycles; SQ_WAVE_CYCLES,
  SQ_WAIT_ANY, SQ_ACTIVE_INST_ANY count quad-cycles. `L2CacheHit`, `GPUBusy`, `MemUnitBusy`,
  `ALUStalledByLDS` don't exist on gfx942/950.

## Symptoms and levers

- FETCH redundancy > ~1.5 with good coalescing: a tile lands in several XCDs' L2 (SPX round-robins
  workgroups over 8 XCDs). Remap program ids so consecutive block ids share an XCD, in 8x4 or 4x8 L2
  tiles (14592³ BF16: 900 → 1068 TF), plus GROUP_SIZE_M (4–8 is within 0.8% on MI300X; Tensile
  WorkGroupMapping a multiple of 8). Judge end-to-end: an L2-only swizzle can wreck Infinity-Cache
  reuse (MI355X 9216^3: 1113 → 991 TF; balanced swizzle 1145). Drop-in remap: AITER `remap_xcd`
  (`aiter/ops/triton/_triton_kernels/common/pid_preprocessing.py`); for GQA attention put all Q
  heads of one KV head on one XCD.
- Bytes per VMEM instr > 1024 B: `global_load_dwordx4`/`buffer_load_dwordx4`, transpose through LDS.
- GEMM stride a multiple of 512 B (worst for TN): pad the leading dimension (lda = ldb = K + 128
  when K % 256 == 0); on MI350, `TCP_TAGRAM0..3_REQ` imbalance confirms it.
- LDSBankConflict >= 10%: pad or XOR-swizzle; redo it when porting MI300 ↔ MI355 (32 vs 64 banks).
  MI355X banking depends on the instruction (ds_read_b128: 4 phases over 64 banks; ds_write_b64: 32
  banks).
  - Gluon: PaddedSharedLayout([[512,16]]) for 256x64 FP16, [[1024,16],[2048,32]] for FP8; kWidth 8
    for FP16, 16/32 for FP8; `_b128` LDS ops.
  - A layout chosen by env var is not in Triton's cache key: one TRITON_CACHE_DIR per variant.
- MfmaUtil >= ~50%: lower precision if tolerance allows (FP8 = 2x; MXFP6/MXFP4 = 4x on MI355, see
  the F8F6F4 rule above). CDNA4: K-doubled shapes (16x16x32 BF16, 32x32x16, 16x16x128 F8F6F4);
  legacy 16x16x16/32x32x8 and FP8 16x16x32 run at half peak. Match BLOCK_K to the MFMA K (BF16 64,
  FP8 128, MXFP4 256). MI300X: `matrix_instr_nonkdim=16` (same throughput as 32x32, half the
  latency, 4 acc VGPRs vs 16).
- MFMA low while VALU/LDS are busy: no producer waves, since registers split statically and can't
  move between waves (MI355X: 0/8 producers/consumers at 256x256 hit 1605 TF, 4/8 at 128x256 only
  893). Use 8-wave ping-pong or 4-wave interleave; start with 8-wave (FP8 GEMM hot loop 48 vs 183
  lines, 3222 vs 3327 TF), as 4-wave buys only the last 3-20%.
  - HIPCC never feeds AGPRs to MFMA A/B: pin registers by hand (HipKittens MHA backward 855 → 1024
    TF) or keep accumulators in AGPRs with Gluon `cd_regclass="a"` (1549 TF fp16, MI355X).
  - Schedule with `__builtin_amdgcn_sched_group_barrier(mask, count, id)` (0x8 MFMA, 0x20 VMEM read,
    0x100 DS read, 0x200 DS write, 0x800 LDS-DMA, which 0x20 misses) and `s_setprio` 0–3 (outranks
    wave age).
  - Triton `schedule_hint='mfma-schedule'` is a no-op in 3.8.0; on main since 2026-10-10 (gfx950,
    then gfx942) it lifts in-loop MFMA use ~70% → 96% (+10–16% TFLOPS).
  - Hand-written ISA: reading an MFMA result as A/B or from VALU/VMEM/LDS needs 5/8/12/20 wait
    states after a 2/4/8/16-pass MFMA (`s_nop N` = N+1); a violation silently reads stale data.
  - Triton `num_stages`: 2 for GEMM, 1 for fused dual-GEMM (FA) or no GEMM; 3–4 fit MI350's 160 KB
    LDS.
  - gfx950 issues one ds_read_b128 per SIMD per 16 cycles: pair it 1:1 with 16-cycle MFMAs (2:1 for
    32-cycle); prefetch, but don't over-issue.
- Low occupancy, VGPR+AGPR just over a boundary, or spills: `waves_per_eu`, `__launch_bounds__`,
  smaller tiles; AGPR escape `amdgpu-mfma-vgpr-form=false`, `amdgpu-agpr-alloc=256` (~5% cost).
  MI355 GEMM target: 256x256 tile, 384–448 VGPRs, 4 waves/CU, 2-stage prefetch. A restructure that
  adds live state can spill and run 3-7x slower: check `hipcc --resource-usage` before timing.
  - HIP's default flat workgroup bound (1,1024) caps a kernel at 128 VGPRs: declare the real size
    (`__launch_bounds__(256)`) to unlock more.
  - Triton no longer turns on LLVM's AMDGPU register-pressure trackers: a gfx950 kernel at the
    512-VGPR edge can spill hard (241 spills, 219 vs 1043 TF); keep headroom (~448) by slicing N.
  - Compute-bound GEMMs keep the same tile on MI300X and MI350X (both 512 VGPRs); only LDS-bound
    kernels gain from MI350X's bigger LDS.
- Stall_Reason WAITCNT leads (memory/LDS latency): more loads in flight (software pipelining,
  double-buffered LDS, later `s_waitcnt vmcnt(n)`); spread buffer_loads over ~1500 MFMA cycles.
  - At most 32 KB of requests are in flight per CU: BW per CU <= min(bytes in flight, 32 KB) /
    latency. Up to 4 adjacent `global_load_dwordx4` merge into one fabric transaction: give each
    wave 512 contiguous bytes.
  - CDNA4 direct global→LDS (GLOBAL_LOAD_LDS_DWORDX4, Gluon `buffer_load_to_shared`; counter
    `TA_BUFFER_READ_LDS_WAVEFRONTS`) saves ~100 VGPR/wave (AMD GEMM 697 → 1113 TF). Swizzle the HBM
    addresses, since the LDS side is fixed. CDNA3 moves only 4 B per lane this way: stage through
    VGPRs on MI300.
  - gfx950 transposed LDS reads (`ds_read_b64_tr_b16`, `_b8`, `_b4`, `ds_read_b96_tr_b6`) load
    column-major A or row-major B directly; EXEC must be all ones.
- ALU_DEPENDENCY, or ARBITER_NOT_WIN/ARBITER_WIN_EX_STALL (pipe oversubscription by back-to-back
  long MFMAs): interleave independent MFMAs (unroll by 2 removes v_accvgpr_mov), fewer barriers.
  NO_INSTRUCTION_AVAILABLE (I-cache): less unroll, smaller code.
- Under ~1024 workgroups or a CU tail: grids in CU multiples (+6.7–12.1% on MI300X); Stream-K via
  hipBLASLt TENSILE_SOLUTION_SELECTION_METHOD=2 (always on for MI350).
- Persistent kernels: co-schedule same-weight-tile workers per XCD (Fleet: L2 hit 12% → 54%). A
  workgroup reads its XCD from hwreg XCC_ID (`s_getreg_b32 %0, hwreg(HW_REG_XCC_ID, 0, 16)`); HW_ID
  holds only CU, SH and SE, and Triton's `tl.extra.hip.smid()` omits the XCD.
- Launch-bound: fuse, batch, HIP graphs; keep `HIP_FORCE_DEV_KERNARG=1` (the default; worth 2–3 us
  on some kernels).
- Host-bound, or copies < 10 GB/s at multi-MiB: `hipHostMalloc` + async copies (64 MiB H2D: 1.6 → 21
  GB/s). Streams beyond GPU_MAX_HW_QUEUES (default 4) share hardware queues.

Libraries per op class (cross-vendor map and bars: techniques/kernels.md):

- GEMM bar = hipBLASLt. `HIPBLASLT_LOG_MASK=32` prints a hipblaslt-bench line per GEMM; tune hot
  shapes offline (`HIPBLASLT_TUNING_FILE=tuning.txt`), apply with `HIPBLASLT_TUNING_OVERRIDE_FILE`
  (solution indices don't survive library or arch changes); cache hipblasLtMatmulAlgoGetHeuristic
  (tens of us per call).
  - hipblaslt-bench defaults are warm (`--rotating 0`, `--cold_iters 2`): pass
    `--rotating 512 --cold_iters 100 --use_gpu_timer --flush`; `--algo_method all` sweeps every
    solution. `TENSILE_STREAMK_FIXED_GRID=N` leaves CUs free for an overlapped kernel.
- K-stride is first-order: fp16 4096x4864 gave 449.8 TF at K=8192 vs 592.6 TF at K=8256.
- Per-shape library baseline: CK `ckProfiler gemm_universal` (its rotating buffer, arg 17 in MB,
  defaults to 0 = warm: pass >= 512; CK tile_engine's "OK" means only non-zero output, add
  `--verify`). Hand-written: Gluon (gfx950-gluon-tutorials) or HipKittens (cdna3 branch for gfx942).
- Attention, MoE, top-k: AITER. `AITER_LOG_LEVEL=INFO` logs `LoadKernel: <name> hsaco: <path>` (a
  swapped .co needs a process restart); tuned CSVs are per-release and per-arch.
  - vLLM and SGLang GEMMs on ROCm go through AITER's tuned CSVs, which TunableOp and
    `HIPBLASLT_TUNING_FILE` never reach. Capture shapes (`AITER_TUNE_GEMM=1`), tune
    (`python3 csrc/gemm_a16w16/gemm_a16w16_tune.py -i <untuned.csv> -o <tuned.csv> --mp <GPUs>`; CK
    ops `csrc/ck_*/*_tune.py`, MoE `gemm_moe_tune.py`), deploy (`AITER_CONFIG_GEMM_BF16=<csv>`, one
    variable per op).
  - Prove hits: `AITER_LOG_TUNED_CONFIG=1` logs `is tuned on cu_num` per hit,
    `will use default config!` per miss. Rows key on gfx and cu_num: a DPX/CPX partition or binned
    part misses every shipped row.
- PyTorch: TunableOp (`PYTORCH_TUNABLEOP_ENABLED=1`) needs
  `PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE` >= 256 (MiB) or it picks warm-cache winners. Inductor:
  `TORCHINDUCTOR_MAX_AUTOTUNE=1` plus `TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=TRITON,ATEN,CK`;
  `TORCH_COMPILE_DEBUG=1` dumps output_code.py; "max-autotune-no-cudagraphs" keeps launches honest.
- Triton: defaults num_warps 4, num_stages 2, waves_per_eu 0 (N pins LLVM to one register budget);
  kpack is forced to 1 on gfx950. A/B TRITON_HIP_USE_ASYNC_COPY (on for gfx950) and
  TRITON_HIP_USE_BLOCK_PINGPONG (on for gfx942, and for gfx950 with async copy; needs num_stages >
  1). Tensors > 2 GB silently lose buffer loads. `input_precision='tf32'` is gfx942 only;
  'bf16x3'/'bf16x6' emulate FP32.
- RCCL 2.30.7: zero-CU copy-engine all-gather/all-to-all (NCCL_CTA_POLICY_ZERO +
  ncclCommWindowRegister(NCCL_WIN_COLL_SYMMETRIC), single node) frees all CUs for an overlapped
  GEMM. FSDP overlap: `TORCH_NCCL_HIGH_PRIORITY=1` + `GPU_MAX_HW_QUEUES=2`.

## Target and yardstick

- Rank kernels by trace time share across all workloads, times their gap to floor.
- Memory floor = analytic bytes / measured BW (roofline.csv or a streaming microbenchmark), never
  the spec.
- Compute floor = FLOPs / MFMA peak at the observed clock: MI300X GEMMs run 1.34–1.48 GHz under the
  750 W cap, and XCD clocks spread 3–10% (XCD7 slowest): use the slowest. SOL "% of peak" assumes
  max clock.
- Timing: interleaved A/B events. Clean per-kernel numbers: `AMD_SERIALIZE_KERNEL=3` +
  `rocprofv3 --kernel-trace` over >= 512 MB of rotating buffers (past the 256 MiB Infinity Cache).
  Triton >= 3.8 `do_bench_proton` removes launch and warm-L2 bias.
- Use the grade's data: all-zero inputs run > 20% faster than random floats (random ints ~10%), and
  BF16 runs faster than F16.
- Deterministic gates: bytes per VMEM instr, FETCH+WRITE, `SQ_INSTS_VALU`, `SQ_INSTS_MFMA`,
  `SQ_LDS_BANK_CONFLICT`, launches, VGPR/scratch. Compute-bound loops: climb ATT MFMA efficiency.
- In-kernel phases: `wall_clock64()` (`hipDeviceAttributeWallClockRate`, kHz), never `clock64()`
  (follows DVFS); tag events with XCC_ID for per-XCD imbalance.
- Note GPU model and partition mode in notes.md. For SGLang serving,
  `<kit>/scripts/sglang-triage/README.md` reads the trace and writes profile.json; stock trace
  readers that know only CUDA names put hipBLASLt (`Cijk_*`), `wvSplitK` and RCCL kernels in
  "other".

## AITER first

AITER is AMD's library of inference kernels that SGLang and vLLM call on ROCm. Useful kernels often
sit in open pull requests for weeks. Look there before you write a kernel; writing your own is still
often right.

- Layout: Python entry points in `aiter/ops/`, Triton kernels in `aiter/ops/triton/` with the
  assembly and FlyDSL backends beside them; HIP and CK sources in `csrc/`, built on first use by
  `aiter/jit/`; tuned configs per shape in `aiter/configs/`; a test per op in `op_tests/`, the
  quickest place to see an entry point called.
- Search for your op and shapes in the AITER clone your brief names, else the installed package.
  When a kernel fits, call its public entry point and let AITER's selection logic and tuned configs
  pick the variant: a copy of that logic works only until AITER changes it. When one comes close,
  start from it.
- A kernel from an unmerged pull request ships only once it merges: pin its commit, and note in
  notes.md what you looked at.
- A better fix inside AITER, such as a tuned config or a kernel variant, ships as its own AITER
  pull request (`references/upstreaming.md`, Delivering).
- Tune AITER's configs and prove a tuned hit (Symptoms and levers, above).

## Pitfalls

- Counter runs serialize each dispatch (GRBM_GUI_ACTIVE == GRBM_COUNT, durations inflate);
  rocprof-compute reruns the app per pass. Rank only with events or a kernel trace.
- Replay needs determinism: autotuners, TunableOp and routing break passes; pin configs or use
  `--set`, `--iteration-multiplexing`, `pmc_groups`.
- rocprof-compute models MI350 LDS as 32 banks (trust ratios, not GB/s); its gfx950 F6F4 peak reads
  ~2.7% low.
- The Infinity Cache sits behind the L2 counters: a warm <= 256 MB working set beats an HBM floor,
  and so can an unflushed grade.
- FP8: MI300 = FNUZ only (float8_e4m3fnuz, ±240, 0x80 = NaN); MI355 = OCP only (float8_e4m3fn,
  ±448); FP4/FP6 are gfx950 only. FN weights on MI300: zero 0x80 bytes, reinterpret as fnuz, double
  weight_scale and input_scale (vLLM normalize_e4m3fn_to_e4m3fnuz), else NaNs or 2x-wrong outputs.
- MFMA keeps denormals (F32-input MFMA follows the MODE flags) and rounds RNE.
- Known bugs: RCCL LL-protocol allreduce can be wrong on MI350 (ROCm 10.1;
  `NCCL_PROTO=LL128,Simple`); Triton before 3.8 miscompiles gfx950 BF16.
- FlyDSL MoE kernels cap each scratch buffer at 2 GiB: very large prefill chunks (32k tokens) fail
  at start.
- Wave64: Triton `num_warps=8` = 512 threads; 32-lane warp math breaks.
- Record the partition mode: SPX = 8 XCDs as one device; DPX = 4 XCDs (152 CUs on MI300X); CPX = 1
  XCD (38 CUs). CU and channel counts follow it. MI350X/MI355X: 32 active CUs per XCD; DPX/QPX/CPX
  run NPS2 with 144/72/36 GB. AMD rates MI300X QPX+NPS4 and MI355X DPX+NPS2 most efficient. Restrict
  CUs with `HSA_CU_MASK` or `hipExtStreamCreateWithCUMask`.
- On an MI300X node run collectives on 1 or 8 GPUs (2 or 4 get a fraction of link bandwidth).
- After a server with a large host KV cache stops, GPU memory can take 10 to 40 minutes to free (the
  driver frees its page tables one by one), and a server started meanwhile spends that time in RCCL
  init. Start the next server only when every GPU has under 4 GiB in use
  (`/sys/class/drm/card*/device/mem_info_vram_used`).
- GPU core dumps may be unavailable in a container (`GPU coredump: execvp failed`), so a memory
  access fault names no kernel: keep the server log and the exact build.

## Sources

- ROCm 10.1 release notes: https://rocm.docs.amd.com/en/latest/about/release-notes.html
- ROCprofiler-SDK (rocprofv3) 1.4.1: https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/
- rocprofiler-compute 3.9.0: https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/
- rocprofiler-systems 1.9.0: https://rocm.docs.amd.com/projects/rocprofiler-systems/en/latest/
- AMD SMI 27.1.0 CLI:
  https://rocm.docs.amd.com/projects/amdsmi/en/latest/how-to/amdsmi-cli-tool.html
- MI300 counters:
  https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi300-mi200-performance-counters.html
- MI350 counters:
  https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350-performance-counters.html
- CDNA4 ISA: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf
- hipBLASLt: https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/
- AITER: https://github.com/ROCm/aiter
- IntelliKit: https://github.com/AMDResearch/intellikit
- ROCm Hyperloom: https://github.com/AMD-AGI/Hyperloom
