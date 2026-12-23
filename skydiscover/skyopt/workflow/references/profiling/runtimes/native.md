---
name: native
description: >-
  C, C++ and Rust on Linux: perf flame graphs, hyperfine, Google Benchmark, Criterion, Valgrind,
  heaptrack, sanitizers, and -O/LTO/PGO/BOLT/allocator levers. Read when the graded program is a
  compiled native binary.
---
# Native binaries (C, C++, Rust)

Linux binaries built with GCC, Clang or rustc: find hot code with perf flame graphs, climb a
low-noise benchmark, then pull build-level levers. Counters, perf access, pinning and Cachegrind:
hardware/cpu.md; OS noise, off-CPU time and allocator tuning: runtimes/linux-system.md; build time:
runtimes/builds.md.

## Tools and access

- Flame graphs: FlameGraph scripts (stackcollapse-perf.pl, flamegraph.pl, difffolded.pl); inferno, a
  faster Rust port (also inferno-diff-folded); cargo-flamegraph; samply.
- Slow addr2line under `perf script`: `cargo install addr2line --features=bin`.
- Rust PGO needs llvm-profdata: `rustup component add llvm-tools-preview` puts it in
  ~/.rustup/toolchains/<toolchain>/lib/rustlib/<triple>/bin/, not on PATH. GCC AutoFDO needs
  create_gcov (github.com/google/autofdo); cargo-pgo's BOLT mode needs llvm-bolt and merge-fdata on
  PATH.

## Capture

- CPU flame graph: `perf record -F 99 -p PID -g -- sleep 60; perf script > out.perf;
  ./stackcollapse-perf.pl out.perf > out.folded; ./flamegraph.pl out.folded > out.svg` (`-a` instead
  of `-p PID` samples the whole system). inferno: `perf script | inferno-collapse-perf >
  stacks.folded; inferno-flamegraph < stacks.folded > out.svg`. Zoom by grepping the folded file:
  `grep cpuid out.folded | ./flamegraph.pl > cpuid.svg`.
- Sample at odd rates (99 Hz, not 100 or 200) to avoid lockstep with periodic work.
- `--call-graph fp|dwarf|lbr` implies -g; default fp. dwarf copies 8192 B of stack per sample and
  bloats perf.data (`--call-graph dwarf,4096` shrinks it). lbr needs no rebuild but gives user
  stacks only (Intel Haswell and later).
- Truncated towers mean missing frame pointers (GCC omits them at -O1 and up): rebuild with
  -fno-omit-frame-pointer (Rust `-C force-frame-pointers=yes`), or keep DWARF debuginfo and use
  `--call-graph dwarf`.
- lld (Rust's default linker on x86_64 Linux) and mold break perf unwinding: link the profiling
  build with `-Wl,--no-rosegment` (layout only, not codegen). Rust:
  `[target.x86_64-unknown-linux-gnu] rustflags = ["-Clink-arg=-Wl,--no-rosegment"]`.
- Rust debuginfo: `[profile.release] debug = true` (or CARGO_PROFILE_RELEASE_DEBUG=true), or a
  `[profile.profiling]` with `inherits = "release"` and `debug = true`, built by
  `cargo build --profile profiling`. cargo bench uses `[profile.bench]`; Cargo honors profiles only
  in the workspace-root Cargo.toml.
- samply: `samply record ./app args` samples per-thread stacks at 1000 Hz, on-CPU only.
  cargo-flamegraph (997 Hz): `cargo flamegraph` (release profile), `flamegraph -- /path/bin args`,
  `flamegraph --pid N`, `--bench NAME -- --bench` for Criterion; custom perf args
  `-c "record -e branch-misses -c 100 --call-graph lbr -g"`; --no-inline skips perf's slow inline
  resolution.
- heaptrack: `heaptrack ./app args` writes /tmp/heaptrack.APP.PID.gz (or .zst);
  `heaptrack --pid $(pidof app)` attaches through gdb. Massif: `valgrind --tool=massif ./prog`;
  DHAT: `valgrind --tool=dhat ./prog` (JSON).

## Commands

- hyperfine A/B: `hyperfine -w 3 -r 30 --export-json r.json './baseline' './candidate'`. The first
  command is the reference; without -r it runs at least 10 times, about 3 s. `-p CMD` before each
  run; `--setup CMD` once per command; sweeps `-P name lo hi [-D step]` and `-L name a,b`;
  `--env 'OMP_NUM_THREADS={threads}'` sets variables without a shell.
- Cold-cache runs: copy the input into `scratch/`, then
  `-p 'dd if=scratch/<input> iflag=nocache count=0'` drops its pages; never drop the host's caches.
- `--metrics time_wall_clock:ms,memory_peak_resident:MiB,instructions` (also cycles, cache and
  branch misses, or presets default, time, all). Counters need the shell disabled; they include
  threads and children, not kernel or hypervisor time. Only CSV and JSON exports hold every metric.
- Google Benchmark: build the library with `-DCMAKE_BUILD_TYPE=Release`; link
  `-lbenchmark -lpthread` (CMake target benchmark::benchmark), or link benchmark_main and drop
  BENCHMARK_MAIN(). Flags: `--benchmark_filter=<regex>`, `--benchmark_repetitions=N`,
  `--benchmark_min_time=<float>s` or `<int>x` (default 0.5s), `--benchmark_min_warmup_time` (default
  0), `--benchmark_enable_random_interleaving` (cuts drift), `--benchmark_out=f.json`,
  `--benchmark_perf_counters=cycles,instructions` (libpfm names).
- Google Benchmark A/B (needs scipy): `tools/compare.py benchmarks <baseline> <contender>` on
  binaries or JSON files; columns are (new - old) / |old|; its U test needs at least 9 repetitions.
  `filters <bin> <A> <B>` compares two benchmark families in one binary.
- Criterion: `[dev-dependencies] criterion = "0.8"` and `[[bench]] name = "my_benchmark"` with
  `harness = false`; wrap constant inputs in `std::hint::black_box`.
  `cargo bench --bench my_benchmark -- --save-baseline main` compares, then overwrites;
  `--baseline main` compares read-only; `--load-baseline new --baseline main` compares two stored
  sets without measuring. `--profile-time <secs>` iterates without analysis, so a profiler sees
  clean stacks. Defaults: sample_size 100, warm_up_time 3 s, measurement_time 5 s, noise_threshold
  0.01, significance_level 0.05 (per group: `group.significance_level(0.1)`).
- heaptrack_print lists MOST CALLS TO ALLOCATION FUNCTIONS, PEAK MEMORY CONSUMERS and MOST TEMPORARY
  ALLOCATIONS (an allocation directly followed by its free).
- Massif: `ms_print massif.out.<pid>`; --time-unit=B for short programs; --alloc-fn=<name> folds
  malloc wrappers out of the trees; --pages-as-heap=yes counts every mapped page, so it catches pool
  allocators.
- DHAT: open dhat.out.<pid> in dh_view.html; the default sort, "Total (blocks)" (allocator calls),
  matters most: check tiny, short-lived, and zero-read or zero-write blocks. Per-byte access
  histograms (blocks of 1024 B or less) expose alignment holes; `--mode=copy` profiles memcpy,
  memmove and strcpy.
- Diff flame graph: `./difffolded.pl -n before.folded after.folded | ./flamegraph.pl > diff.svg`.
  Red grew, blue shrank; widths come from the after profile; -n normalizes for a load change; -s
  strips hex addresses. Paths that vanish cannot show blue: swap the inputs and add
  `flamegraph.pl --negate`.
- Sanitizers are pass/fail gates on separate builds; never benchmark them. Pass -fsanitize= at
  compile and link, at most one of address, thread, memory per build: ASan+UBSan, then TSan, then
  optionally MSan.
  - ASan: `clang++ -O1 -g -fsanitize=address -fno-omit-frame-pointer`, linked with clang; about 2x
    time, up to 3x stack; needs llvm-symbolizer on PATH or ASAN_SYMBOLIZER_PATH.
  - UBSan: `-fsanitize=undefined`, small cost; `-fno-sanitize-recover=all` makes the first report
    fail the run. Stacks: -g -fno-sanitize-merge -fno-omit-frame-pointer and
    UBSAN_OPTIONS=print_stacktrace=1.
  - TSan: `clang -fsanitize=thread -g -O1`; 5-15x time, 5-10x memory; 64-bit only, no static
    libc/libstdc++. ALL code must be instrumented, or races hide. TSAN_OPTIONS: halt_on_error=1
    (exitcode 66); raise history_size (0..7) on "failed to restore the stack".
  - MSan: detects reads of uninitialized memory; about 3x.
- GCC -O3 adds loop transforms to -O2 (interchange, unroll-and-jam, distribution, unswitching,
  peeling, versioning for strides, predictive commoning) and the dynamic vectorizer cost model. -O2
  already vectorizes, but with -fvect-cost-model=very-cheap, which skips loops that need runtime
  checks. Only the last -O counts. -fipa-pta is off at every -O level; it can cost excessive memory
  and compile time.
- -fno-plt replaces PLT stubs with GOT loads (no lazy binding). -fno-semantic-interposition lets
  -fPIC code inline across exported symbols; safe unless something interposes them (LD_PRELOAD).
- GCC LTO: -flto and the same -O and -m flags at compile AND link, through the gcc/g++ driver (-O
  only at link is ineffective); -flto=auto parallelizes. Clang ThinLTO:
  `clang -flto=thin -O2 -c a.c b.c && clang -flto=thin -O2 a.o b.o -o app`.
- Clang IR PGO: `clang++ -O2 -fprofile-generate=pgo/ code.cc -o code`; run representative input;
  `llvm-profdata merge -output=code.profdata pgo/` (required even for one .profraw); rebuild with
  `-O2 -fprofile-use=code.profdata`. Prefer it over front-end -fprofile-instr-generate.
  LLVM_PROFILE_FILE patterns: %p (pid), %h (host), %m (merge per binary), %b (build ID).
- Clang CSPGO adds a post-inline round: build with
  `-fprofile-use=code.profdata -fcs-profile-generate=cs/`, run,
  `llvm-profdata merge -output=cs.profdata cs/ code.profdata`, rebuild with
  `-fprofile-use=cs.profdata`.
- Clang AutoFDO (sampled): build
  `-O2 -gline-tables-only -fdebug-info-for-profiling -funique-internal-linkage-names`;
  `perf record -b -e BR_INST_RETIRED.NEAR_TAKEN:uppp ./code` (fallback branches:u);
  `llvm-profgen --binary=./code --output=code.prof --perfdata=perf.data`; rebuild with
  `-fprofile-sample-use=code.prof` and the same debug-info flags. Optional:
  -fpseudo-probe-for-profiling (more accurate mapping), -fsample-profile-use-profi (infers missing
  counts).
- GCC PGO: -fprofile-generate at compile and link, train, rebuild with -fprofile-use[=path].
  Threaded training: -fprofile-update=atomic; unjoined or detached threads can still corrupt the
  profile. GCC AutoFDO: `perf record -e br_inst_retired:near_taken -b -o perf.data -- ./prog`;
  `create_gcov --binary=prog.unstripped --profile=perf.data --gcov=profile.afdo`; compile with
  -fauto-profile=profile.afdo.
- BOLT (x86-64 and AArch64 ELF) is post-link: link with -Wl,--emit-relocs (-q) and keep the symbol
  table. Profile: `perf record -e cycles:u -j any,u -o perf.data -- ./exe`;
  `perf2bolt -p perf.data -o perf.fdata ./exe` (use cycles, not BR_INST_RETIRED.*, and about 1B
  profiled instructions per -dyno-stats). Optimize: `llvm-bolt ./exe -o exe.bolt -data=perf.fdata
  -reorder-blocks=ext-tsp -reorder-functions=cdsort -split-functions -split-all-cold -split-eh
  -dyno-stats`; check `readelf -S exe.bolt | grep bolt`.
- BOLT without branch stacks (LBR on x86, BRBE on AArch64; often missing in VMs): `perf2bolt -ba`,
  smaller gains. Without perf: `llvm-bolt exe -instrument
  -instrumentation-file=<run>/workers/<id>/scratch/prof.fdata -o exe.inst` (the default
  /tmp/prof.fdata is shared), run it, combine with `merge-fdata *.fdata > combined.fdata`.
- Rust: release defaults are in runtimes/builds.md (Cargo profiles), plus panic='unwind'; keep
  incremental off in release, it inhibits some optimizations. Max-speed start: `codegen-units = 1`,
  `lto = "fat"` (or "thin", which can beat fat on larger projects: A/B both), `panic = "abort"`. A/B
  settings in a custom profile (`[profile.release-lto] inherits = "release"`,
  `cargo build --profile release-lto`). `-C linker-plugin-lto` gives cross-language LTO with clang.
- Rust PGO: `P=<run>/workers/<id>/scratch/pgo-data; rm -rf $P`;
  `RUSTFLAGS="-Cprofile-generate=$P" cargo build --release --target=<triple>`; run workloads;
  `llvm-profdata merge -o $P/merged.profdata $P`; rebuild with
  `RUSTFLAGS="-Cprofile-use=$P/merged.profdata -Cllvm-args=-pgo-warn-missing-function"`. Paths must
  be absolute; an explicit --target keeps RUSTFLAGS away from build scripts.
- cargo-pgo: `cargo pgo info` checks the setup; `cargo pgo build`; run workloads (or
  `cargo pgo bench|test`); `cargo pgo optimize`. BOLT on top: `cargo pgo bolt build --with-pgo`, run
  <bin>-bolt-instrumented, `cargo pgo bolt optimize --with-pgo`. Put custom flags in
  `[target.<triple>] rustflags`; cargo-pgo overrides `[build] rustflags`.
- Rust allocator: `tikv-jemallocator = "0.7"` with
  `#[global_allocator] static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;`,
  or `mimalloc = "0.1"` with mimalloc::MiMalloc. tikv-jemallocator build-time options:
  `JEMALLOC_SYS_WITH_MALLOC_CONF=dirty_decay_ms:30000`; feature
  unprefixed_malloc_on_supported_platforms also routes the binary's C and C++ malloc to jemalloc.

## Metrics that matter

| Metric | Meaning | Healthy vs bad |
| --- | --- | --- |
| time_wall_clock (hyperfine) | end-to-end runtime, closest to the grade | percent-level drift: pin and interleave |
| instructions, Cachegrind Ir | instructions executed | near-identical run to run; rising is worse |
| cpu_cycles vs instructions | cycles for the work done | cycles flat, instructions down: stalls |
| cache_misses vs cache_references | memory traffic (CPU-specific) | misses up, instructions flat: layout |
| branch_misses | mispredicted branches | high on hot paths: PGO and BOLT |
| offcpu-time (perf --off-cpu) | ns blocked or sleeping, per stack | big share of wall: locks or I/O |

## Symptoms and levers

- Slow everywhere, no single hot frame -> build configuration, not code -> one-line levers first.
  Rust Performance Book priors: release over dev 10-100x, LTO 10-20% or more, PGO 10% or more;
  codegen-units=1 and an allocator swap also help. Benchmark each.
- Wall time high, on-CPU flame graph flat -> blocked on locks or I/O -> `perf record --off-cpu`;
  gate any locking, atomics or work-partitioning change with TSan.
- Wide malloc/free towers -> allocation churn -> delete temporaries first (heaptrack MOST TEMPORARY
  ALLOCATIONS, DHAT tiny and short-lived blocks), then swap the allocator.
- High cycles at flat instructions, cache misses dominant -> memory-bound -> fix struct layout holes
  (DHAT per-byte histograms); counter work in hardware/cpu.md.
- Hot calls across shared-library boundaries -> PLT stubs and interposition -> -fno-plt,
  -fno-semantic-interposition, or static linking.
- Source wins exhausted, branch misses high on a large binary -> code layout -> PGO (instrumented,
  or AutoFDO on the real service), then BOLT last, on the final PGO/LTO binary.
- -O3 (or Rust opt-level 3) slower than -O2 -> extra loop transforms misfire -> A/B both; the
  vectorizer cost model is often the real difference.
- SIGILL or mistuned binary on the grader -> -march=native or `-C target-cpu=native` built elsewhere
  -> build on the grading node, or target -march=x86-64-v2, -v3 or -v4.
- Output changed after a flag experiment -> -Ofast/-ffast-math, or UB exposed by -O3 or LTO -> a
  correctness bug: run the UBSan gate and full grader verification.
- Peak memory too high -> heaptrack PEAK MEMORY CONSUMERS, Massif snapshots (--pages-as-heap=yes for
  pools).

## Target and yardstick

- Flame graphs pick the target but never measure the gain (slowing other code makes the optimized
  function look smaller): build a dedicated benchmark for each target.
- Lowest-noise yardstick: instruction counts (Cachegrind Ir, or the cheaper
  `hyperfine --metrics instructions`); on virtualized cloud CI, trust only Cachegrind. They miss
  cache and memory effects: confirm every accepted step on wall time.
- Micro yardstick: Criterion saved baselines or Google Benchmark compare.py with >= 9 repetitions.
  Whole program: the hyperfine A/B above.
- Pin and turn ASLR off as in hardware/cpu.md; in Google Benchmark,
  benchmark::MaybeReenterWithoutASLR(argc, argv) first in main turns ASLR off (benchmark_main
  already does it). Link statically.
- Even pinned, innocuous setup changes can bias a comparison (Mytkowicz, ASPLOS 2009): re-check a
  win under a second setup.

## Pitfalls

- hyperfine runs commands without a shell; -S picks sh, and --setup, --prepare, --conclude and
  --cleanup always use one. JSON: `results[i].summary.time_wall_clock.mean` and
  `results[i].measurements[j].time_wall_clock.value` (seconds; memory in bytes).
- benchmark::DoNotOptimize(expr) keeps the result but does not stop folding of the expression: store
  to a local first. PauseTiming/ResumeTiming (and ScopedPauseTiming) inside the loop have high
  overhead.
- Google Benchmark's default CPU timer sees only the main thread: use ->UseRealTime() or
  ->MeasureProcessCPUTime() for threaded or OpenMP code, ->UseManualTime() with
  state.SetIterationTime() for GPU or async work.
- `cargo bench -- --save-baseline x` fails with "Unrecognized option" (libtest rejects Criterion
  flags): use `cargo bench --bench my_benchmark -- ...`, or set `[lib] bench = false` (and on each
  auto-discovered [[bin]]).
- Rust `lto = false` does NOT disable LTO: it runs thin local LTO across codegen units (skipped at
  codegen-units=1 or opt-level=0). `lto = "off"` disables it; true or "fat" is fat; "thin" is
  cross-crate.
- Rust `panic = "abort"` is ignored by tests, benches, build scripts and proc macros, so Criterion
  never measures it: time the real binary with hyperfine. It breaks code that relies on
  catch_unwind.
- -mtune=native only changes tuning, unlike -march=native. Rust: diff `rustc --print cfg` against
  `rustc --print cfg -C target-cpu=native`.
- GCC -Ofast is -O3 plus -ffast-math and -fallow-store-data-races, not standards-compliant: check
  the grader's tolerance.
- ASan maps 16+ TB of virtual memory (ulimit -v breaks it) and cannot link static executables. TSan
  may fail to map shadow memory with ASLR disabled: skip setarch -R for TSan runs.
- PGO trap: GCC optimizes untrained code for size, so unrepresentative training can slow the grader
  workload. Train on the grader's mix, merge profiles from several inputs, confirm PGO and BOLT on
  the real grade. -fprofile-partial-training compiles untrained functions as if unprofiled, at a
  large code-size cost. GCC errors on source drift since training; -Wno-error=coverage-mismatch
  downgrades it (code may optimize poorly).
- BOLT does not work with -freorder-blocks-and-partition, on by default in GCC (x86 -O2, -O3, -Os):
  add -fno-reorder-blocks-and-partition. Stripping the symbol table breaks BOLT (`strip -g` is
  fine).
- `heaptrack cargo run` profiles cargo itself: run heaptrack on target/release/<bin>. heaptrack
  cannot see stack usage or pools that bypass malloc. Binaries linked with old gold give garbage
  backtraces (relink with ld.bfd); Rust symbols demangle only if rustc_demangle is installed.
- tikv-jemallocator reads _RJEM_MALLOC_CONF, so a plain MALLOC_CONF is silently ignored. jemalloc
  only warns on a bad option ("Invalid conf pair") unless abort_conf:true.
- setarch -R and MaybeReenterWithoutASLR use personality(2), which seccomp may block (the Docker
  default).

## Sources

- hyperfine: https://github.com/sharkdp/hyperfine
- FlameGraph: https://github.com/brendangregg/FlameGraph
- Google Benchmark user guide and tools: https://github.com/google/benchmark
- Criterion.rs book: https://criterion-rs.github.io/book/
- heaptrack: https://github.com/KDE/heaptrack
- Clang docs (sanitizers, PGO, ThinLTO): https://clang.llvm.org/docs/
- BOLT: https://github.com/llvm/llvm-project/blob/main/bolt/README.md
- Rust Performance Book, build configuration:
  https://nnethercote.github.io/perf-book/build-configuration.html
- cargo-pgo: https://github.com/Kobzol/cargo-pgo
- Mytkowicz et al., Producing Wrong Data Without Doing Anything Obviously Wrong!, ASPLOS 2009:
  https://doi.org/10.1145/1508244.1508275
