---
name: cpu
description: >-
  CPU counters, topdown analysis and hot spots on Linux for Intel Xeon, AMD EPYC and Arm Neoverse
  (Graviton, Grace). Read when graded time is CPU compute, to find the bound, the hot code or the
  memory roof.
---
# CPU profiling

Linux on Intel Xeon (Sapphire/Emerald/Granite Rapids, Sierra Forest), AMD EPYC (Zen 4, Zen 5) and
Arm Neoverse V1/V2/V3 (Graviton3/4/5, NVIDIA Grace).

## Tools and access

- `perf` (linux-tools for `uname -r`): `stat` (counts, metric groups), `record`/`report`/`annotate`
  (sampling), `c2c` (false sharing), `mem` (load latency).
- Vendor tools, where installed: Intel `toplev` (pmu-tools; EMR modeled as SPR) and VTune; AMD uProf
  (`AMDuProfCLI`, `AMDuProfPcm`); Arm `topdown-tool`; AWS APerf (Graviton).
- LIKWID (`likwid-perfctr`, `likwid-pin`, `likwid-bench`); valgrind `callgrind`/`cachegrind`
  (simulated, deterministic, no privilege).
- Gate: `kernel.perf_event_paranoid` plus CAP_PERFMON. At 2 (default) a process may count and sample
  itself in user space (`:u`), enough for most yardsticks; 1 adds kernel profiling; 0 adds CPU-wide
  events; -1 adds raw tracepoints, almost no restrictions.
- LIKWID's `perf_event` backend with `--execpid` works at paranoid 1-2 (your PID only, no uncore).
- Privileged: uncore DRAM bandwidth, `perf record -a` and `--off-cpu`, toplev's default full-system
  mode, LIKWID `MEM*` groups and direct/accessdaemon modes, `topdown-tool` and APerf (paranoid -1).

## Capture

- Probe the gate first:
  ```
  cat /proc/sys/kernel/perf_event_paranoid; perf stat -e instructions:u -- true; perf list metricgroup
  ```
  If `instructions:u` fails you have no counters: use valgrind plus timing.
- Pin before timing, within your own cores: `taskset -c <cpu> ./bench` or
  `numactl --physcpubind=<cpus> --membind=<their node> ./bench`; keep the SMT sibling idle and data
  on the threads' NUMA node.
- Read clocks before timing (`scaling_governor`, `boost`, `no_turbo`). Turbo and governor drift
  dwarf sub-% deltas: interleave A/B runs so drift cancels. Graviton has no turbo. On Grace, check
  the clock with NVIDIA arm-kernels `fp64_sve_pred_fmla` (52-53 GOps/s per core at 3.3 GHz).
- Topdown below level 1 needs repeated identical work: loop the hot region, or use `-I 1000` to see
  phases.
- ASLR off for deterministic diffs: `setarch $(uname -m) -R ./bench`.

## Commands

- First look: `perf stat -r 5 -d -- ./bench` (`insn per cycle`, branch and cache misses, context
  switches, page faults, stddev; `-dd` adds TLB, `-ddd` prefetch).
- Time series: `perf stat -x, -I 100 -e instructions:u,cycles:u -- ./bench` (CSV every 100 ms; `-j`
  JSON; scope with `-p PID`, `-C cpus`, `-G cgroup`).
- Intel (Ice Lake and later): `perf stat -M TopdownL1 -- ./bench` uses the fixed SLOTS counter: keep
  it in every run. Drill one flagged node with its group, e.g. `-M tma_backend_bound_group` (more
  accurate than `TopdownL2`). GNR: add `--record-tpebs`, else `:R` retire-latency events read as
  zero.
- `-M` also takes the twelve Intel `tma_bottleneck_*` summaries (e.g. `tma_bottleneck_big_code`).
- AMD Zen 4/5: `-M PipelineL1`, then `-M PipelineL2` or `-M backend_bound_group` (`--topdown` fails
  on Zen).
- Arm V2 (Grace, Graviton4) and V3: `-M TopdownL1`, `-M MPKI,Miss_Ratio`; V3 adds `Topdown_Backend`,
  `Topdown_Frontend`, `SVE_Effectiveness`, `FP_Arithmetic_Intensity`.
- toplev: `toplev -l1 --single-thread ./bench` (most accurate single-thread L1);
  `toplev --drilldown --only-bottleneck ./bench` (reruns to the critical node, marked `<==`);
  `-NB --run-sample` (bottleneck, then sampling to locate it); `-I 100 -x, -o t.csv` (CSV).
- Arm `topdown-tool` (privileged): `topdown-tool -- ./bench`; `--cpu-metric-group MPKI,Miss_Ratio`;
  `--cpu-node frontend_bound`; `-I 1000 --generate-csv metrics`; `-p PID` attaches.
- VTune: `vtune -collect performance-snapshot -- ./app` names the next analysis;
  `vtune -collect uarch-exploration -knob collect-memory-bandwidth=true -- ./app` (cut multiplexing
  with `-knob collect-bad-speculation=false -knob collect-core-bound=false`); `vtune -collect
  memory-access -knob analyze-mem-objects=true -knob dram-bandwidth-limits=true -- ./app` names the
  allocations driving bandwidth; `vtune -report hotspots -r <dir> -report-output h.csv -format csv`.
- Locate: `perf record -F 999 -g -- ./bench` (build `-fno-omit-frame-pointer` or stacks are bogus);
  else `--call-graph dwarf,4096`, or `--call-graph lbr` for Intel user space.
- Read: `perf report --stdio --no-children --percent-limit 1` (self time), `--sort dso,symbol`;
  `perf annotate --stdio -s <symbol>`. Many processes or a large codebase: `--sort comm,dso,symbol`
  ranks process, then binary, then function; `--sort srcfile` or `srcline` (needs DWARF) names the
  files to open.
- Precise: `-e cycles:pp` (Intel PEBS; `:P` = max level). AMD core events are not precise; IBS
  (`ibs_op//`) is.
- Off-CPU (blocked) time: runtimes/linux-system.md.
- False sharing: `perf c2c record ./app`, then `perf c2c report --stdio` (`-d rmt|lcl` sorts by HITM
  type). Loads are sampled with Intel `ldlat=30`, AMD `ibs_op//`, Arm SPE.
- Load latency: `perf mem record -- ./app`, then `perf mem report`. AMD `--ldlat` accepts 128-2048
  only.
- Arm SPE (metal): `perf record -e arm_spe_0/ts_enable=1,load_filter=1,min_latency=30/ -- ./bench`
  keeps only slow loads.
- AMD uProf: `AMDuProfCLI collect --config tbp -g -o scratch/tbp ./app` (`--config ibs`;
  `--config memory` for false sharing), then `AMDuProfCLI report -i scratch/tbp/<SESSION-DIR>`. Zen
  4/5 IBS adds `IBS_[LD,ST]_L1_DTLB_REFILL_LAT`. `AMDuProfCLI timechart` logs power, thermal and
  frequency.
- AMD pipeline view:
  `AMDuProfPcm -m pipeline_util --msr -A system -o td.csv -- /usr/bin/taskset -c 0 ./bench` (root)
  gives the dispatch-slot split and its level-2 breakdown.
- Bandwidth and FLOPs (uncore, privileged): `likwid-perfctr -C 0-7 -g MEM_DP ./bench` gives DRAM
  GB/s and DP FLOP/s in one run (`-a` lists groups). Region: `-m` with
  `LIKWID_MARKER_START("hot")`/`LIKWID_MARKER_STOP("hot")`, built with `-DLIKWID_PERFMON`.
- Measured roof: STREAM (arrays at least 4x the sum of all LLCs, `OMP_PROC_BIND=spread`) or
  `likwid-bench -t stream_mem -w S0:2GB`.
- Graviton runbook metrics (paranoid -1): `aperf record`, else perfrunbook
  `measure_aggregated_pmu_stats.py --timeout 300`.
- Callgrind: `valgrind --tool=callgrind --toggle-collect=<hot_fn> ./bench`, then
  `callgrind_annotate --inclusive=yes callgrind.out.<pid>`; `--instr-atstart=no` plus
  `CALLGRIND_START_INSTRUMENTATION` starts cold; `--dump-instr=yes` for per-instruction costs.
- Build diff: `valgrind --tool=cachegrind --cachegrind-out-file=old.out ./bench_old` (same for new),
  then `cg_annotate --diff old.out new.out` (new minus old; `--mod-filename='s/v[0-9]/vN/'` if paths
  differ). Region: `--instr-at-start=no` with
  `CACHEGRIND_START_INSTRUMENTATION`/`CACHEGRIND_STOP_INSTRUMENTATION`.
- Vectorizer: GCC `-fopt-info-vec-missed`; Clang
  `-Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize`.
- Arm features: `gcc -dM -E -mcpu=native - < /dev/null | grep ARM_FEATURE` (LSE, SVE2, BF16, I8MM).
- oneDNN: `ONEDNN_VERBOSE=profile_exec,dispatch ./app` (per-primitive time, implementation, ISA);
  A/B with `ONEDNN_MAX_CPU_ISA=AVX512_CORE_BF16` vs `AVX512_CORE_AMX` (`AVX512_CORE_AMX_FP16` on
  GNR).

## Metrics that matter

| x86 part | ISA | `-march` (min GCC) |
|---|---|---|
| Sapphire / Emerald Rapids | AVX-512, AVX-VNNI, AMX-TILE/INT8/BF16 (no AMX-FP16) | `sapphirerapids` (11), `emeraldrapids` (13) |
| Granite Rapids | + AMX-FP16, PREFETCHI; GNR-D + AMX-COMPLEX | `graniterapids` (13) |
| Sierra Forest (E-core) | no AVX-512; AVX-IFMA, AVX-NE-CONVERT, AVX-VNNI-INT8, CMPccXADD | `sierraforest` (13) |
| Zen 4 | AVX-512 (512-bit auto-vectorization) | `znver4` (13) |
| Zen 5 | + AVX512VP2INTERSECT, AVXVNNI, MOVDIR64B/MOVDIRI, PREFETCHI | `znver5` (14) |

| Arm part | GHz, cores | SIMD | L2/core, LLC | `-mcpu` (min GCC, LLVM) |
|---|---|---|---|---|
| Graviton3 (`*7g`) | 2.6, 64 | 4x128 NEON, 2x256 SVE | 1 MB, 32 MB | `neoverse-v1` (11, 14) |
| Graviton4 (`*8g`) | 2.8, 96/socket | 4x128 NEON/SVE2 | 2 MB, 36 MB | `neoverse-v2` (13, 16; AL2023 GCC 11) |
| Graviton5 (`*9g`) | 3.3, 192 | 4x128 NEON/SVE | 2 MB, 48 or 96 MB per NUMA node | `neoverse-v3` (15, 19) |
| Grace | 3.3 | 4x128 NEON/SVE2 | STREAM TRIAD 410-486 GB/s (Grace Hopper), 820-972 GB/s (Superchip) | `neoverse-v2` (12.3, 16) |

- `-mcpu=neoverse-512tvb` targets several Graviton generations. On V2, SVE2 and NEON peak equally;
  SVE2 wins only where NEON can't vectorize (gather/scatter, predication, FP16).

Intel expected TMA level-1 ranges by workload class (VTune cookbook); outside the band = suspect:

| Class | Retiring | Back-end bound | Front-end bound | Bad speculation |
|---|---|---|---|---|
| Client/desktop | 20-50% | 20-40% | 5-10% | 5-10% |
| Server/database | 10-30% | 20-60% | 10-25% | 5-10% |
| HPC | 30-70% | 20-40% | 5-10% | 1-5% |

Intel nodes (GNR `MetricThreshold`; drill only flagged nodes, below is noise):

| Node | Flagged above |
|---|---|
| `tma_frontend_bound`, `tma_bad_speculation`, `tma_backend_bound`, `tma_retiring` | 0.15, 0.15, 0.2, 0.7 (or `tma_heavy_operations` > 0.1) |
| `tma_memory_bound`, `tma_core_bound` (with backend > 0.2) | 0.2, 0.1 |
| `tma_l1_bound`, `tma_l2_bound`, `tma_l3_bound`, `tma_store_bound` | 0.1, 0.05, 0.05, 0.2 |
| `tma_l3_miss_bound` (SPR `tma_dram_bound`), `tma_mem_bandwidth`, `tma_mem_latency` | 0.1, 0.2, 0.1 |
| `tma_ports_utilization`, `tma_divider`, `tma_amx_busy`, `tma_microcode_sequencer` | 0.15, 0.2, 0.5, 0.05 |
| `tma_branch_mispredicts`, `tma_machine_clears`, `tma_dtlb_load` | 0.1 each |
| `tma_fetch_latency`, `tma_icache_misses`, `tma_itlb_misses`, `tma_dsb_switches` | 0.1, 0.05, 0.05, 0.05 |
| `tma_false_sharing`, `tma_contested_accesses`, `tma_lock_latency` | 0.05, 0.05, 0.2 |
| `tma_info_memory_tlb_page_walks_utilization` | 0.5 |
| `tma_info_bad_spec_ipmispredict`, `tma_info_frontend_dsb_coverage` | bad below 200, below 0.7 |

- Also Intel: `insn per cycle` (low = stalls; high but slow = too many instructions);
  `tma_info_memory_l1mpki`/`l2mpki`/`l3mpki` (trend across builds); low `tma_info_memory_mlp` with
  high latency = dependent loads; `tma_info_system_dram_bw_use` (GB/s) near STREAM = at the memory
  roof.
- AMD (no in-tree thresholds; compare to your own baseline):
  - `PipelineL1`: `frontend_bound`, `bad_speculation`, `backend_bound`, `smt_contention`,
    `retiring`, as shares of 6 (Zen 4) or 8 (Zen 5) dispatch slots;
  - the larger of `backend_bound_by_memory` and `_by_cpu` (Zen 4: `backend_bound_memory`, `_cpu`)
    picks the lever class;
  - Zen 5 NUMA: `l3_read_miss_latency_for_remote_dram` well above `_for_local_dram` (a ratio:
    labeled ns, counts clocks), or `l1_data_cache_fills_from_remote_node_pti` > 0, means misplaced
    memory;
  - trend `all_l2_cache_misses_pti`, `l1_dtlb_misses_pti`, `l2_dtlb_misses_pti`,
    `branch_misprediction_rate`, `op_cache_fetch_miss_ratio`; `umc_mem_bandwidth` (MB/s) near
    STREAM = at the roof.
- Arm `TopdownL1` and `MPKI` (`branch_mpki`, `l1d_cache_mpki`, `l2_cache_mpki`,
  `ll_cache_read_mpki`, `dtlb_walk_ratio`): compare to your own baseline.
- Graviton runbook trip wires:
  - the larger of `stall_frontend_pkc` and `stall_backend_pkc` names the half to drill;
  - bad above: `branch-mpki` 10, `inst-l1-mpki` 20, `data-l1-mpki` 20, `l2-mpki` 10, `l3-mpki` 10;
  - `inst-tlb-mpki`, `data-tlb-mpki`, `*-tlb-tw-pki` > 0 = page walks; `code-sparsity` > 0.5 = very
    sparse code;
  - high `inst-sve-partial-pkc`/`-empty-pkc` vs `inst-sve-full-pkc` = masked lanes (fix trip counts
    and layout so vectors run full); `flop-sve-pkc` FP32 FMUL ceiling ~16000.

## Symptoms and levers

| Symptom | Lever |
|---|---|
| `tma_memory_bound` leads; `tma_l3_miss_bound`, `backend_bound_by_memory` or `l3-mpki` high | tile for L2/LLC, fuse passes over the same data, AoS to SoA, narrower types |
| `tma_mem_bandwidth` flagged, DRAM GB/s near STREAM: at the roof | fewer bytes only (fusion, smaller types, streaming stores for write-only output); else stop |
| `tma_mem_latency` flagged, low MLP: dependent loads | interleave independent chains, software prefetch, flatten linked structures |
| `tma_retiring` or IPC high, still slow | better algorithm; vectorize (read the remarks); `-march`/`-mcpu`; strength-reduce |
| hand-written GEMM, convolution or attention | oneDNN (AMX; Graph API fuses SDPA/GQA); Arm: KleidiAI, or oneDNN with Arm Compute Library; check `ONEDNN_VERBOSE`, `tma_amx_busy` |
| scalar sort, partition, select; per-ISA intrinsics | x86-simd-sort (AVX-512/AVX2); Highway vqsort and dynamic dispatch (incl. NEON/SVE) |
| `tma_dtlb_load`, page-walk utilization, `data-tlb-tw-pki` or `l2_dtlb_misses_pti` up | `madvise(MADV_HUGEPAGE)` on large buffers (THP `enabled` = `madvise` or `always`); check `AnonHugePages` in /proc/meminfo |
| `tma_remote_mem` > 0.1, remote fills, high remote/local latency | `numactl --cpunodebind=N --membind=N`; first-touch from the consuming thread; per-node copies |
| `tma_l1_bound`, `tma_store_fwd_blk`, `tma_split_loads`, `tma_store_bound` | fewer live temporaries (check `-O`), align hot arrays, no wide load from just-stored narrow data |
| `tma_ports_utilization`, `tma_divider`, `backend_bound_by_cpu` | multiple accumulators, unroll, FMA, multiply by a reciprocal |
| `tma_branch_mispredicts`, low ipmispredict, `branch-mpki`, high `Bcm` | branchless code (cmov, masks), sort or partition inputs, PGO (`-fprofile-generate`, then `-fprofile-use`) |
| frontend nodes (icache, itlb, DSB), `inst-l1-mpki`, `code-sparsity`, `op_cache_fetch_miss_ratio` | PGO or AutoFDO (`-fauto-profile`); BOLT: `perf record -e cycles:u -j any,u`, `perf2bolt`, `llvm-bolt -reorder-blocks=ext-tsp -reorder-functions=cdsort -split-functions -split-all-cold`; outline cold paths |
| `tma_microcode_sequencer`, `retiring_from_microcode` | locate them with `perf annotate` on `:pp` samples; rewrite that sequence |
| `tma_false_sharing`, `tma_contested_accesses`, c2c HITM lines | pad or split per-thread data at the c2c offsets; per-thread accumulators |
| Arm atomics heavy (missing LSE); Intel `tma_lock_latency` | the part's `-mcpu` or `-moutline-atomics`; shard counters and locks |
| `malloc`/`free` high in `perf report` | hoist allocation out of the hot loop; swap the allocator (runtimes/linux-system.md) |
| AMD `smt_contention` high | one thread per core for the hot work |
| wall time well above task-clock: blocked | `perf record --off-cpu`; fix the I/O, lock or sleep it names |

- Attention, MoE and low-precision op classes: techniques/kernels.md.

## Target and yardstick

- Cost map: `perf report --no-children` self-time shares, or callgrind inclusive costs.
- Floor each hot region: bytes / measured STREAM (Grace: TRIAD below 80-95% of theoretical peak
  means a misconfigured platform); FLOPs / (FMA per cycle x lanes x clock), e.g. Grace 52-53 FP64
  GOps/s per core.
- Yardstick by bound:
  - instruction-bound: scoped `Ir` (`--toggle-collect=<hot_fn>` or client requests), diffable with
    `cg_annotate --diff`; it confirms sub-% gains that wall time hides;
  - memory-bound: the bound resource (LLC misses or `l3-mpki`, DRAM bytes from likwid `MEM`); `Ir`
    can fall while time rises;
  - frontend or branch-bound: frontend share or branch misses per 1k instructions.
- Pair every count with CRN-paired, pinned wall time; MIN-of-N is valid because contention noise
  only adds time. Noise floor: `perf stat -r 5` stddev plus unchanged yardstick runs; if the box is
  too noisy, use `Ir`.

## Pitfalls

- Counter running < 100% = multiplexed, scaled estimate. perf has no `--no-multiplex`: use fewer
  events, a `_group` metric, `--metric-no-merge` or `--metric-no-threshold` (`--metric-no-group` can
  skew IPC). toplev `--no-multiplex` reruns the workload (reproducible runs only).
- Names drift: SPR `tma_dram_bound` is GNR `tma_l3_miss_bound`; Zen 4 `frontend_bound_latency` is
  Zen 5 `frontend_bound_by_latency`. Run `perf list metricgroup` before scripting.
- Topdown values are shares of slots, not time, and slot widths differ (Zen 4: 6, Zen 5: 8, Intel:
  cycles x issue width): compare only against your own baseline on the same part, never across
  vendors.
- Pre-Ice Lake Intel and Atom: per-core topdown needs `-a` (paranoid -1 or root) and
  `/proc/sys/kernel/nmi_watchdog` = 0.
- `perf record` defaults to 4000 Hz; the kernel lowers `perf_event_max_sample_rate` (default 100000)
  when sampling exceeds `perf_cpu_time_max_percent` (25). Check dmesg, or pass `-F` with
  `--strict-freq` (fails instead of throttling).
- Lost samples: unprivileged buffers are capped by `perf_event_mlock_kb` (512 KiB + 1 page per CPU);
  lower `-F` or `-m`.
- valgrind runs one thread at a time (no scaling, contention or real stalls) and is about 2-4x
  slower even with instrumentation off. Callgrind counts only `Ir` unless you add `--cache-sim=yes`
  or `--branch-sim=yes` (about 2x more cost).
- Cachegrind's `D1mr`, `DLmr`, `D1mw`, `DLmw` (misses) and `Bc`/`Bcm`, `Bi`/`Bim` (branches,
  mispredicts) are simulated on a circa-2002 AMD Athlon cache model: rank ideas with them, confirm
  on hardware.
- `Ir` shifts with binary size, file-name lengths and ASLR: same build layout, `setarch -R`,
  like-for-like only.
- toplev downloads event lists from github.com/intel/perfmon on first run: offline, pre-stage
  `~/.cache/pmu-events`. An old pmu-tools doesn't know GNR.
- `perf c2c` doesn't work on Zen3; on Arm it needs SPE, which AWS exposes only on metal.
- Graviton `<not supported>` means a small instance size (full PMU on `*9g` 12/24/48xlarge, `*8g`
  24/48xlarge, `*7g` 16xlarge), not "no problem".
- Graviton DRAM bandwidth counters (CMN) exist only on metal (Graviton4: kernel 6.8 or later);
  elsewhere estimate `l3-mpki` x line size x instruction rate.
- SVE width changes by generation (Graviton3 256-bit, Graviton4/5 128-bit): re-measure SVE-tuned
  code.
- LIKWID direct and accessdaemon modes need boot option `msr.allow_writes=on`; the `perf_event`
  backend does not.
- Vectorized or reassociated reductions change FP rounding: check against a float64 reference with
  explicit tolerances (`torch.testing.assert_close` fp32 default rtol 1.3e-6, atol 1e-5).
- Porting x86 SIMD to NEON: signed and unsigned vectors don't convert implicitly; use
  `vreinterpretq_*` (`-flax-vector-conversions` is for legacy code only).
- Profile your current best, not the naive baseline.

## Sources

- perf man pages: https://man7.org/linux/man-pages/man1/perf.1.html
- Linux perf topdown.txt:
  https://raw.githubusercontent.com/torvalds/linux/master/tools/perf/Documentation/topdown.txt
- Linux pmu-events metric files (names, thresholds):
  https://github.com/torvalds/linux/tree/master/tools/perf/pmu-events/arch
- kernel.org perf-security: https://www.kernel.org/doc/html/latest/admin-guide/perf-security.html
- pmu-tools toplev: https://github.com/andikleen/pmu-tools
- VTune cookbook, TMA: https://www.intel.com/content/www/us/en/docs/vtune-profiler/cookbook/current/top-down-microarchitecture-analysis-method.html
- AMD uProf User Guide: https://docs.amd.com/go/en-US/57368-uProf-user-guide
- Arm topdown-tool: https://gitlab.arm.com/telemetry-solution/telemetry-solution/-/raw/main/tools/topdown_tool/README.md
- AWS Graviton perf runbook: https://raw.githubusercontent.com/aws/aws-graviton-getting-started/main/perfrunbook/debug_hw_perf.md
- NVIDIA Grace CPU Benchmarking Guide: https://github.com/NVIDIA/grace-cpu-benchmarking-guide
- LIKWID: https://github.com/RRZE-HPC/likwid
- Valgrind manual (Callgrind, Cachegrind): https://valgrind.org/docs/manual/
