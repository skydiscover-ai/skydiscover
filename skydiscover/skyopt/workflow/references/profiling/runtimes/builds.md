---
name: builds
description: >-
  Build and compile-time profiling and tuning: Clang/GCC timing flags, Cargo, Bazel, Ninja, CMake,
  ccache/sccache, linkers, LTO, PCH, unity builds. Read when the grade is a build time or a compile
  step.
---
# Build-system profiling

Where build wall time goes (parse, codegen, link, cache misses, scheduling) for C/C++, Rust, Go and
Gradle builds on Linux; runtime effects of build flags (LTO values, PGO, BOLT) are in
runtimes/native.md.

## Tools and access

- Built in, no privilege: Clang `-ftime-trace`, `-fproc-stat-report`; GCC `-ftime-report`, `-time`,
  `-H`; ClangBuildAnalyzer aggregates -ftime-trace JSONs. Rust: `cargo build --timings` is stable;
  rustc -Zself-profile is nightly only.
- Bazel writes a JSON trace profile for every build by default: read it with the Bazel Invocation
  Analyzer CLI, jq on the decompressed JSON, or chrome://tracing / Perfetto. Ninja: ninjatracing
  turns .ninja_log into a Chrome/Perfetto/Speedscope trace.
- hyperfine (runtimes/native.md) times whole builds; `--metrics` adds counters and peak RSS.
  `perf stat` counts child processes by default, so one run covers every compiler and linker
  subprocess; at the default perf_event_paranoid 2, `instructions:u` on your own process tree needs
  no privilege. If container seccomp blocks perf_event_open, use wall clock with more repeats.
- gradle-profiler benchmarks Gradle, and Bazel, Buck or Maven via --bazel/--buck/--maven (benchmark
  only).

## Capture

- Clang per TU: -ftime-trace writes one Chrome-trace JSON per compile (foo.o gives foo.json next to
  it), or at -ftime-trace=<file or dir>; -ftime-trace-granularity=<us> (default 500; 50 shows small
  template instantiations). One file: `clang -c foo.c -ftime-trace=compile-trace.json -o foo.o`.
- Whole build: -fproc-stat-report=<file> in CFLAGS/LDFLAGS writes one CSV row per tool run (tool,
  output, total us, user us, peak KB); the file is locked, so it is parallel-safe.
- ClangBuildAnalyzer: `--start <dir>`, build with -ftime-trace, `--stop <dir> <cap>`,
  `--analyze <cap>`: slow files (parse vs codegen), templates (count, average), functions, and
  headers with include chains.
- GCC: -ftime-report prints per-pass times to stderr (-ftime-report-details adds infrastructure
  time); -time[=file] splits CPU time across cc1/cc1plus, as and ld. -H prints every header by
  include depth, PCHs marked '...!' valid or '...x' invalid; -Winvalid-pch warns when a PCH is found
  but cannot be used.
- Rust: cargo --timings writes target/cargo-timings/cargo-timing.html, a per-unit timeline (codegen
  and build.rs runs marked) with total and codegen time per unit; per crate is the finest grain on
  stable. Nightly -Zself-profile writes {crate}-{pid}.events/.string_data/.string_index; read with
  measureme summarize, crox (Chrome trace) or inferno.
  -Zself-profile-events=query-cache-hit,query-keys,function-args,llvm adds off-by-default events
  (big traces).
- Bazel: profile at <output_base>/command-$INVOCATION_ID.profile.gz (symlink command.profile.gz;
  last 5 kept); --profile=<path> sets the path; --noslim_profile stops event merging;
  --experimental_profile_include_target_label and --experimental_profile_include_primary_output
  label each action. Read the Critical Path, Main Thread and Garbage Collector rows and the CPU
  counter. When loading or analysis dominates: --starlark_cpu_profile=<file> (pprof).
- Ninja: .ninja_log has start, end, mtime, output and hash per output.
  `ninjatracing .ninja_log > trace.json`; -e embeds each output's -ftime-trace JSON (-g sets the
  minimum event, default 50000 us). `-d explain` shows why each command ran; `-d stats` gives
  operation counts and times.
- CMake configure: `cmake --profiling-format=google-trace --profiling-output=<path>`; --fresh
  discards CMakeCache.txt. Exact per-TU commands: CMAKE_EXPORT_COMPILE_COMMANDS=ON (Makefile and
  Ninja generators) or `ninja -t compdb` writes compile_commands.json.
- Gradle: `./gradlew --profile <tasks>` writes HTML to build/reports/profile, offline.
  gradle-profiler `--benchmark --project-dir <dir> <task>` runs 6 warm-ups and 10 measured builds on
  a warm daemon and writes profile-out/benchmark.{html,csv,json} (every iteration plus median,
  P25/P75, stddev). Mutators: apply-abi-change-to, apply-non-abi-change-to,
  clear-build-cache-before, clear-configuration-cache-state-before; --cold-daemon or --no-daemon for
  cold starts; --profile takes chrome-trace, jfr, async-profiler or buildscan.
- Link step: ld.lld --time-trace, --time-trace-file=<file>, --time-trace-granularity=<us>.

## Commands

- Replay slow TUs with their compile_commands.json command under hyperfine. Scan parallelism:
  `hyperfine --prepare 'make clean' --parameter-scan num_threads 1 12 'make -j {num_threads}'`;
  `-L compiler g++,clang++`; `--setup` runs once per set (e.g. a git switch).
- `perf stat -e instructions:u -r 5 -- make -j8`: -r N (max 100) prints mean and stddev; -i stops
  counting children; --table per-run times, -x <sep> CSV, -j JSON, --null wall clock only;
  --pre/--post run setup outside the measurement.
- make: a bare -j is unlimited, so always pass N; -l <load> stops new jobs above that load average;
  --shuffle exposes missing dependencies under -j.
- Ninja: default -j is CPUs + 2, so pass -j; -l N holds jobs above load N. It acts as a jobserver
  client only when no -j is given and MAKEFLAGS has --jobserver-auth=fifo:PATH. Tools (-t): compdb,
  deps, graph, inputs, missingdeps, query, recompact, restat, cleandead, targets. Custom pools of
  depth N cap heavy rules such as LTO links. `deps = gcc` keeps depfiles in the deps log; a plain
  `depfile` rule re-reads every .d file at startup on every build.
- Bazel: --jobs (default auto; e.g. HOST_CPUS*.5) and --local_resources=cpu=...,memory=HOST_RAM*.5.
  --build_event_json_file=<file> holds actions_created, actions_executed, packages_loaded,
  targets_configured, outputArtifactCount and num_analyses; peak_post_gc_heap_size needs
  --memory_profile=<file> (forces a full GC).
- Bazel caches: --disk_cache=<dir> (GC with --disk_cache_gc_max_size and/or --disk_cache_gc_max_age;
  default off); --remote_cache=<uri>, --remote_upload_local_results=false for read-only clients. The
  INFO line ('11 processes: 6 remote cache hit, 3 internal, 2 remote.') does not count local hits;
  same-machine check: build, `bazel clean`, rebuild, expect mostly 'remote cache hit'.
- Bazel miss causes: record --execution_log_compact_file for two builds; from a Bazel source
  checkout, `bazel build //src/tools/execlog:parser`, then `bazel-bin/src/tools/execlog/parser
  --log_path=a.log --log_path=b.log --output_path=a.txt --output_path=b.txt` (sorts b to match a)
  and diff the text files. Without a Bazel checkout, record --execution_log_json_file (sorted by
  default) and diff those.
- CMake: -DCMAKE_CXX_COMPILER_LAUNCHER=ccache (or sccache; Makefile and Ninja generators only).
  CMAKE_LINKER_TYPE = LLD, MOLD, WILD, GOLD or BFD; no option translation, so the linker must accept
  the default linker's options. Link memory (Ninja):
  `set_property(GLOBAL PROPERTY JOB_POOLS link=2)` plus `set(CMAKE_JOB_POOL_LINK link)` (or
  per-target JOB_POOL_LINK) caps concurrent links while compiles keep full -j; JOB_POOL_COMPILE does
  the same for compiles.
- Cargo/rustc jobs: -j/--jobs (upper limit for the rest), --jobs-frontend (default 1 = off),
  --jobs-backend (default 32), --jobs-linker (LLD only); each takes 0-255 (0 = all CPUs) or 'sync'
  (1 job, for benchmarking).
- Cargo profiles: dev = opt-level 0, debug, incremental, 256 codegen-units; release = opt-level 3,
  no debug, no incremental, 16 units; CARGO_INCREMENTAL or build.incremental overrides incremental.
  More codegen-units = more parallelism, maybe slower code; 1 = best code, slowest compile.
- Cargo dependency levers: [profile.*.build-override] builds proc macros and build scripts at
  opt-level 0 by default; raise it for heavy proc macros. `[profile.dev.package."*"] opt-level = 2`
  optimizes non-workspace deps once, then the cache amortizes it.
- Rust debug info: try debug = "line-tables-only" (backtraces only) or 1 (limited) against full
  (2/true) in dev builds; split-debuginfo off (ELF default), unpacked (*.dwo) or packed (*.dwp).
- Rust rebuild debugging: `CARGO_LOG=cargo::compiler::fingerprint=info cargo build` on the build
  that rebuilds (nightly: `cargo report rebuilds`).
- Rust linking: x86_64-linux defaults to rust-lld (opt out: -C linker-features=-lld). mold in
  .cargo/config.toml: `[target.'cfg(target_os = "linux")'] linker = "clang"` plus
  `rustflags = ["-C", "link-arg=-fuse-ld=/path/to/mold"]` (with GCC: drop the linker line and use
  link-arg=-fuse-ld=mold); a user -fuse-ld wins over rustc's lld.
- C/C++ linkers: -fuse-ld=lld or mold (older GCC needs -B/usr/local/libexec/mold). GCC takes names
  only (bfd, gold, lld, mold, wild), Clang also a path. `mold -run make` LD_PRELOADs over any ld.
  Verify with `readelf -p .comment <exe>` (mold's string or 'Linker: LLD'). lld: --threads=N
  (default all), --thinlto-jobs, --thinlto-cache-dir, --build-id=fast vs sha1,
  --compress-debug-sections=zlib or zstd.
- ThinLTO (Clang): -flto=thin at compile and link. Backend jobs default to the core count; cap with
  -Wl,--thinlto-jobs=N (lld) or -Wl,-plugin-opt,jobs=N (gold); 0 = physical cores, all = logical.
  Cache with -Wl,--thinlto-cache-dir=<dir> (lld) or -Wl,-plugin-opt,cache-dir=<dir> (gold).
- GCC LTO: -flto=auto uses make's jobserver, else all CPU threads. Incremental:
  -flto-incremental=<existing dir> plus -flto-partition=cache; -flto-incremental-cache-size=n is a
  soft cap.
- Rust LTO: try lto="thin" at default codegen-units before fat plus codegen-units=1; thin is much
  faster with similar gains and can beat fat on large projects.
- Clang PCH: `clang -c -x c++-header foo.h -o foo.h.pch`, used only via -include-pch (never
  via #include or -include). -fpch-instantiate-templates; -fpch-codegen and -fpch-debuginfo move
  codegen and type debug info into one PCH object instead of every TU.
- CMake PCH: target_precompile_headers force-includes a generated cmake_pch.h into every source;
  REUSE_FROM shares one PCH build; SKIP_PRECOMPILE_HEADERS excludes a source;
  PCH_INSTANTIATE_TEMPLATES defaults ON.
- Unity: -DCMAKE_UNITY_BUILD=ON on the command line; UNITY_BUILD_BATCH_SIZE default 8 (0 = all).
  Sources with their own COMPILE_OPTIONS, COMPILE_DEFINITIONS or INCLUDE_DIRECTORIES and
  module-scanned sources are left out; SKIP_UNITY_BUILD_INCLUSION opts one out;
  UNITY_BUILD_UNIQUE_ID fixes anonymous-namespace clashes. Unity can surface ODR and static-name
  clashes, so the build must still compile and pass tests.
- C++20 modules: a Ninja generator, sources in a CXX_MODULES FILE_SET, no header units. With CMP0155
  NEW, CMake scans every C++20 source; module-free projects set `set(CMAKE_CXX_SCAN_FOR_MODULES 0)`
  near the top of the top-level CMakeLists.txt (not in the cache).
- ccache: `ccache -z`, build, `ccache -s` (-v/-vv show the Uncacheable counters); --print-stats is
  parsable; stats_log records per-build stats. Direct mode (default on) skips the preprocessor;
  depend mode (default off) uses -MD/-MMD output instead. max_size defaults to 5GiB. compiler_check
  'mtime' (default) vs 'content' (safer across compiler upgrades). Misses: CCACHE_DEBUG=1 writes a
  diffable <obj>.<ts>.ccache-input-text per object; diff two builds' files to find the input that
  breaks hits.
- sccache: RUSTC_WRAPPER=sccache or build.rustc-wrapper (Rust), the CMake launcher vars (C/C++);
  SCCACHE_CACHE_SIZE (default 10G); `sccache --show-stats`. The server exits after 10 minutes idle
  unless SCCACHE_IDLE_TIMEOUT=0. Debug with SCCACHE_LOG=debug plus SCCACHE_ERROR_LOG=<file>.
- Go: `go env GOCACHE`; GODEBUG=gocachehash=1 prints cache-key inputs, gocacheverify=1 rebuilds and
  checks against the cache; GOCACHEPROG plugs in an external cache; `go clean -cache` = cold;
  `go build -p n` (default GOMAXPROCS).
- Gradle: org.gradle.parallel=true, org.gradle.caching=true and org.gradle.configuration-cache=true
  in gradle.properties; the daemon heap defaults to 512MB, raise with org.gradle.jvmargs=-Xmx2048M.

## Metrics that matter

| Metric | Read |
|---|---|
| parse vs codegen time (time-trace) | parse-heavy: PCH, unity, includes; codegen-heavy: -O, debug info, LTO |
| -fproc-stat-report time + peak mem | few TUs or the link dominate: focus there; peak RSS ranks links |
| GCC -ftime-report per pass | one pass dominates at high -O: lower opt for dev builds |
| cargo --timings Inactive (blue) / Waiting (red) | high Inactive = dependency-chain-bound; high Waiting = CPU-bound |
| Bazel BEP counts | stable counts + falling time = real win; clean builds only |
| Bazel peak_post_gc_heap_size | rising = bigger graph; with heavy GC, JVM memory is the lever |
| ccache uncacheable counters (-sv) | high = an 'enabled' build may not be cached at all |
| hyperfine time_cpu (threads + children) | total work, not speedup |
| hyperfine memory_peak_resident | largest single process, not the tree: ranks one link or TU, not -j N |
| .ninja_log / trace spans | serial tails or idle gaps = scheduling, pools, critical path |

## Symptoms and levers

- Parse dominates a clean C++ build → headers included many times (ClangBuildAnalyzer header report)
  → PCH, unity builds, include pruning.
- Same sources recompiled across checkouts or CI → ccache/sccache launcher; prove it with hit stats.
- Link time dominates (-fproc-stat-report or GCC -time shows ld) → lld or mold. Rust on x86_64-linux
  is already on lld, so 'switch to lld' is a no-op: configure mold.
- Release build slow from fat LTO → ThinLTO plus its cache; Rust lto="thin"; GCC -flto=auto,
  -flto-incremental.
- Long Inactive line in cargo --timings → split the slow crate on the chain; more -j will not help.
- Rust dev loop slow in proc macros or build scripts → raise build-override opt-level;
  dev.package."*".
- Cargo incremental rebuilds too much → rerun-if-changed on a file that never exists, differing
  feature sets, odd timestamps, an IDE or rust-analyzer touching artifacts → CARGO_LOG fingerprint
  build; fix the cause before trusting incremental numbers.
- Ninja no-op rebuild runs commands → `ninja -d explain`; anything listed is the bug.
- Bazel slow in loading/analysis → slow macros, depset flattening, too many targets, recursive globs
  → --starlark_cpu_profile.
- One slow Bazel critical-path action → large action or big transitive deps, or high
  REMOTE_SETUP/FETCH time → split it or trim its deps.
- Low remote-cache hit rate → PATH or --action_env drift, no-cache tags, --noremote_accept_cached,
  non-hermetic actions → diff two execution logs.
- High -j links OOM or swap → JOB_POOLS plus CMAKE_JOB_POOL_LINK; make/ninja -l.
- ccache hits preprocessed, not direct → -Xpreprocessor/-Wp,* options,
  __TIME__/__DATE__/__TIMESTAMP__, headers newer than ccache startup → sloppiness=time_macros when
  safe; CCACHE_DEBUG diff for the rest.
- PCH on but no speedup → GCC silently fell back → -H markers or -Winvalid-pch; Clang needs
  -include-pch.
- Unity on but compile count flat (C++20 target) → module scanning excludes sources → if no modules,
  turn scanning off (CMAKE_CXX_SCAN_FOR_MODULES 0).
- Configure step dominates → profile it with google-trace.
- Gradle slow → parallel, caching or configuration cache off, or 512MB heap → gradle.properties
  switches.
- Go rebuild misses a C change → the cache ignores cgo C libraries → -a or `go clean -cache`.

## Target and yardstick

- Split scenarios like rustc-perf: full, incr-full (empty incremental cache), incr-unchanged (no
  edits), incr-patched (small edit); measure each, never average.
- Inner loop: replay the 1-3 slowest TUs from compile_commands.json; confirm on the full build.
- `cargo check` isolates frontend work (macros, type checking); codegen levers (opt-level,
  codegen-units, LTO, debug info) need `cargo build`.
- Low-noise signal: instructions:u, the least-variation metric (rustc-perf default); rustc-perf
  counts a change only outside an interquartile-range fence of historical noise. It misses
  parallelism and I/O or cache wins, so pair it with wall clock at a pinned -j.
- Pin parallelism everywhere (make/ninja -j, Bazel --jobs and --local_resources, rustc --jobs flags,
  lld --threads); defaults follow the host.
- Cold and warm cache are separate yardsticks. CCACHE_DISABLE=1 bypasses ccache (per file:
  'ccache:disable' in a comment in the first 4096 bytes); fresh cache dir for sccache;
  `go clean -cache` for Go. Run `ccache -z` first so hit rates are reportable. A cache-hit 'speedup'
  does not carry to a clean-cache grader.
- Keep mtimes stable: Cargo rebuilds on mtime, so a git checkout or cp that resets them forces
  rebuilds (nightly -Zchecksum-freshness uses content). Incremental state is in
  <build-dir>/<profile>/incremental.
- Bazel: BEP counts from clean builds are a noise-free yardstick; num_analyses <= 1 means a clean
  build. Gradle: gradle-profiler benchmark.json, with scenario, warm-ups and daemon mode fixed.
- Do not script on cargo --timings output (human-only); the machine source is nightly
  -Zbuild-analysis (`cargo report timings`, `cargo report rebuilds`).

## Pitfalls

- ClangBuildAnalyzer --stop loads only traces newer than --start; --all mixes in stale JSONs.
  Bracket a clean build or delete old *.json first.
- ninjatracing shows only the last build; --showall overlays builds and overstates parallelism.
  Clean build on a fresh .ninja_log, or at least `ninja -t recompact`.
- rustc -C embed-bitcode=no helps only for direct rustc calls without LTO (rules_rust, scripts):
  Cargo already passes it, and with -C lto rustc aborts.
- rustc incremental inhibits optimizations; never compare release numbers with incremental on.
- Threaded-linker gains shrink with fewer cores; measure at the grader's core count.
- Bazel --incompatible_strict_action_env=true gives a static PATH and no inherited LD_LIBRARY_PATH;
  pass --action_env. Host tools outside the workspace are untracked: false cache hits across
  toolchains, misses from PATH drift.
- Offline Gradle: --scan publishes to gradle.com, so use --profile. gradle-profiler puts
  --gradle-user-home in the project dir, so the first build re-downloads deps (pass an existing
  one), and its async-profiler mode downloads async-profiler unless ASYNC_PROFILER_HOME or
  --async-profiler-home is set.
- GCC uses one PCH per compile, only before the first C token, and only if built by the same
  compiler binary for the same language with matching (safest: identical) options; otherwise it is
  silently ignored. GCC looks for <header>.gch next to each include candidate.
- ccache does not support C++20 modules. PCH caching needs sloppiness=pch_defines,time_macros plus
  -include, -include-pch (Clang) or -fpch-preprocess (GCC); Clang also -fno-pch-timestamp.
- ccache across directories: compiles in different directories miss each other by default. Set
  base_dir to the checkouts' parent (never /); -g builds also hash the CWD, so add
  -fdebug-prefix-map or hash_dir=false.
- sccache cannot cache Rust crates that link (bin, dylib, cdylib, proc-macro) or incremental ones,
  and the dev profile is incremental: CARGO_INCREMENTAL=0, and move bin code into a lib with a thin
  bin wrapper.
- sccache needs absolute paths to match unless SCCACHE_BASEDIRS (':'-separated) strips them.
  Preprocessor cache mode is local GCC/Clang only, disabled by -MP, -Xpreprocessor, -Wp, time macros
  or a just-modified header.
- GCC defaults to -fno-fat-lto-objects: IR-only static libraries need gcc-ar, gcc-nm and gcc-ranlib;
  LTO bytecode does not work across GCC versions.

## Sources

- Clang Users Manual (-ftime-trace, PCH, ThinLTO): https://clang.llvm.org/docs/UsersManual.html
- ClangBuildAnalyzer: https://github.com/aras-p/ClangBuildAnalyzer
- Cargo book (profiles, --timings): https://doc.rust-lang.org/cargo/
- rustc-perf docs: https://github.com/rust-lang/rustc-perf
- Bazel docs: https://bazel.build/
- Ninja manual: https://ninja-build.org/manual.html
- CMake docs: https://cmake.org/cmake/help/latest/
- ccache manual: https://ccache.dev/manual/latest.html
- sccache: https://github.com/mozilla/sccache
- Gradle performance guide: https://docs.gradle.org/current/userguide/performance.html
