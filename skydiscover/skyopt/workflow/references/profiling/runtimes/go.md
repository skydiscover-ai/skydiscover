---
name: go
description: >-
  Go (gc toolchain) profiling and tuning: pprof, execution traces, benchmarks with benchstat,
  escape, inlining and bounds-check diagnostics, GC and GOMAXPROCS knobs, PGO. Read when the graded
  code or service is Go.
---
# Go profiling

Go programs, libraries and services built with the gc toolchain (supported lines Go 1.26 and 1.27)
on Linux.

## Tools and access

- Run `go version` and read the `go` directive in go.mod first: container-aware GOMAXPROCS and
  traceback labels key off the directive, not the installed toolchain.
- Standard distribution, in-process, no capabilities: `runtime/pprof` and `net/http/pprof`,
  `go tool pprof`, `runtime/trace` + `go tool trace`, `testing` benchmarks, `-gcflags` compiler
  diagnostics, `GODEBUG` telemetry, and `runtime/metrics` (stable string-keyed metrics, more general
  than `runtime.ReadMemStats`). cgo/SWIG and kernel cost: Linux `perf` (hardware/cpu.md). Load and
  tail latency: runtimes/services.md.
- benchstat (A/B significance): `go install golang.org/x/perf/cmd/...@latest` needs network, so look
  for an existing `benchstat` first.
- `testing/synctest` (Go 1.25+) runs concurrency tests in a bubble whose virtual clock jumps forward
  when every goroutine in it is blocked: deterministic correctness checks for concurrency rewrites.
  Debugger: Delve.
- `go tool pprof -http` and `go tool trace` are browser UIs; without a browser, use pprof text
  reports and `go tool trace -pprof`.

## Capture

- Collect one profile at a time: precise memory profiling skews CPU profiles, and block profiling
  skews the scheduler trace. Turn block, mutex and extra heap sampling off for timed runs.
- Benchmarks are the simplest capture (repeatable, no profiling code):
  `go test -run='^$' -bench='^BenchmarkParse$' -benchmem -count=10 -cpuprofile=cpu.out ./parser`.
- Other `go test` flags: `-memprofile`, `-blockprofile`, `-mutexprofile`, `-trace`,
  `-outputdir dir`; rates `-memprofilerate n`, `-blockprofilerate n`, `-mutexprofilefraction n`.
  Profile flags keep the test binary as `pkg.test` for symbolized analysis.
- Program CPU: `pprof.StartCPUProfile(f)` then `pprof.StopCPUProfile()`, which returns only after
  all writes finish (Start errors if one is already running). `os.Exit` does not run deferred calls,
  so call `StopCPUProfile` explicitly before every exit path.
- Program heap: `runtime.GC()` then `pprof.Lookup("heap").WriteTo(f, 0)` (shorthand
  `pprof.WriteHeapProfile(f)`); `Lookup("allocs")` matches `go test -memprofile`.
- Heap sampling: `runtime.MemProfileRate` defaults to 512*1024 (about one sample per 512 KiB
  allocated). Set it once, at the start of main; 1 records every allocation and is expensive.
- Block profile (off by default): `runtime.SetBlockProfileRate(rate)` samples about one event per
  `rate` ns spent blocked; 1 records every event, <=0 turns it off.
- Mutex profile (off by default): `runtime.SetMutexProfileFraction(rate)` reports about 1/rate
  contention events; 0 turns it off, <0 only reads the rate.
- Services: `import _ "net/http/pprof"` registers GET-only handlers under /debug/pprof/ on
  DefaultServeMux: profile (CPU), heap, allocs, block, mutex, goroutine, goroutineleak (Go 1.27+),
  threadcreate, trace, symbol, cmdline. A custom mux must register them itself.
- Labels: `pprof.Do(ctx, pprof.Labels("op", "decode"), func(ctx context.Context) { ... })` tags
  samples. Only CPU and goroutine profiles carry labels. Filter with `-tagfocus`, list with `-tags`.
  With a go 1.27+ directive, traceback headers print goroutine labels (`GODEBUG=tracebacklabels=0`
  opts out).
- Execution trace: `trace.Start(f)` / `trace.Stop()`, `go test -trace=trace.out`, or
  `curl -o trace.out 'http://localhost:$PORT/debug/pprof/trace?seconds=5'`.
- Trace annotations: `ctx, task := trace.NewTask(ctx, "req")` + `task.End()` follows one operation
  across goroutines; `trace.WithRegion(ctx, "parse", fn)` times an interval in one goroutine;
  `trace.Log(ctx, cat, msg)` marks an event. The trace tool can then slice by task and region.
- Flight recorder (Go 1.25+): `trace.NewFlightRecorder(cfg)` with `trace.FlightRecorderConfig`
  fields `MinAge` and `MaxBytes`; `Start()`, then `WriteTo(w)` on a latency spike snapshots the
  recent window. Zero fields are implementation-defined (10 s and 10 MiB in go1.27.2). Only one
  flight recorder may be active at a time.
- Runtime telemetry on stderr, no code change: `GODEBUG=gctrace=1` (one line per GC),
  `gcpacertrace=1` (pacer internals), `schedtrace=1000` (scheduler state every 1000 ms),
  `inittrace=1` (time and allocations per package init).

## Commands

- Top functions: `go tool pprof -text -nodecount=25 parser.test cpu.out` (binary first, for symbols;
  `-cum` sorts by cumulative). Hot lines: `-list='Parse$'` (flat/cum per source line),
  `-disasm='Parse$'`; `-noinlines` charges inlined callees to the calling line. Context:
  `-peek='Parse$'`, `-tree`, `-traces`. Shape: `-lines` / `-files`; `-focus` / `-ignore` keep or
  drop samples; `-show` / `-hide` keep or drop entries.
- Memory: heap and allocs profiles both hold inuse_space, inuse_objects, alloc_space and
  alloc_objects and differ only in the default: heap shows inuse_space (live at the last GC), allocs
  shows alloc_space (all bytes allocated since start). Switch with `-sample_index=alloc_space`.
- Compare: `go tool pprof -text -diff_base=old.pprof new.pprof` shows deltas as percent of the base
  (`-normalize` scales totals first). `-base=early.pprof` subtracts an earlier cumulative profile of
  the same process.
- Live: `go tool pprof 'http://localhost:$PORT/debug/pprof/profile?seconds=30'` and `.../heap`.
  `?seconds=N` on allocs, block, goroutine, heap, mutex or threadcreate returns a delta over N s.
  `?gc=1` on heap forces a GC first; `?debug=1` returns text; `goroutine?debug=2` prints full
  stacks.
- Trace without a browser: `go tool trace -pprof=sched trace.out > sched.pprof` (also `net`, `sync`,
  `syscall`), then read it with the pprof text reports above.
- Escapes and inlining: `go build -gcflags=-m ./pkg` prints "escapes to heap", "moved to heap", "can
  inline", "inlining call to". `-m=2` (or `-m -m`) adds detail; `-gcflags=all=-m` covers
  dependencies too.
- Bounds checks: `go build -gcflags=-d=ssa/check_bce/debug=1 ./pkg` lists each surviving check
  ("Found IsInBounds", "Found IsSliceInBounds"). `-S` prints assembly.
- PGO: save a representative CPU profile as `default.pgo` in the main package directory (the default
  `-pgo=auto` picks it up; `-pgo=off` disables it). Merge inputs with
  `go tool pprof -proto a.pprof b.pprof > merged.pprof`, only when all have the same duration
  (otherwise the weighting is skewed).
- GOGC (default 100): new heap memory = (live heap + GC roots) * GOGC / 100 before the next GC. Set
  with `GOGC=200` or `debug.SetGCPercent(200)`.
- GOMEMLIMIT (Go 1.19+): soft limit, default off; set with `GOMEMLIMIT=900MiB` or
  `debug.SetMemoryLimit`. It counts `/memory/classes/total:bytes` minus
  `/memory/classes/heap/released:bytes`. `GOGC=off` stops GC unless a memory limit is set, in which
  case the limit still applies.
- A/B: `benchstat old.txt new.txt`; reshape with `-table`, `-row`, `-col`, `-filter`.

## Metrics that matter

| Metric | How to read it |
|---|---|
| `ns/op` (wall time per iteration) | trust a change only when benchstat gives a delta with p, not `~` |
| benchstat `1.718µ ± 1%` (median ± 95% CI), `-17.20% (p=0.000 n=10)` (Mann-Whitney U p, runs per side) | p < 0.05 with n >= 10 = real; `~` = no detectable change; wide ± = noisy box |
| `B/op`, `allocs/op` (`-benchmem` or `b.ReportAllocs`; C allocations not counted) | 0 allocs/op in a steady hot loop is the goal; a rise after an edit = a new heap allocation, often an escape |
| `MB/s` (`b.SetBytes(n)`) | compare to a memcpy-class floor for byte-bound code |
| pprof `flat` / `cum` (the function itself / including callees) | high flat = fix the body; high cum, low flat = look at callees or call count |
| `inuse_space` / `alloc_space` (live at the last GC / all allocated since start) | high alloc, low inuse = churn (GC CPU); inuse rising across snapshots = retention or leak |
| gctrace `#%` (share of time in GC since start) | small and flat = fine; large = GC is a lever (GOGC, allocation rate) |
| `/cpu/classes/gc/total:cpu-seconds` / `/cpu/classes/total:cpu-seconds` | GC share of the CPU GOMAXPROCS allows; read like gctrace `#%`; near 50% = GC CPU limiter territory |
| `/gc/limiter/last-enabled:gc-cycle` | 0 = never on; non-zero = GC hit its CPU cap (memory limit too low for the live heap) |
| `/gc/heap/allocs:bytes` (cumulative) | its rate drives GC frequency; lower per unit of work is better |
| `/gc/heap/live:bytes` vs `/gc/heap/goal:bytes` | goal tracks live via GOGC; live climbing without bound = retention |
| `/sched/latencies:seconds` (wait of runnable goroutines) | long tail = CPU starvation, low GOMAXPROCS or cgroup throttling |
| `/sched/pauses/total/gc:seconds` (stop-the-world pauses) | long tail hurts request tail latency |
| `/sync/mutex/wait/total:seconds` | fast growth vs wall time = contention; take a mutex profile |
| `/sched/goroutines:goroutines`, `/sched/goroutines/{running,runnable,waiting,not-in-go}:goroutines` (Go 1.26+) | steady under steady load; monotonic growth = leak |
| `/sched/gomaxprocs:threads`, `/sched/threads/total:threads` | gomaxprocs should equal the grade's CPUs; thread growth: read the threadcreate profile |

## Symptoms and levers

| Symptom | Likely cause | Lever |
|---|---|---|
| `runtime.mallocgc*`, `runtime.gcBgMarkWorker`, `runtime.gcAssistAlloc` high; high allocs/op | allocation churn from heap escapes | `-gcflags=-m` on the hot package, remove "escapes to heap" / "moved to heap"; preallocate; reuse buffers; `sync.Pool` for shared temporary buffers |
| allocations at interface or string conversions | boxing: word-sized non-pointer values allocate in interfaces | concrete types on hot paths; `m[string(b)]` lookups and compare-only `string(b)` do not allocate; zero-width types in interfaces are free |
| GC share high with memory to spare | GOGC too low for the memory available | raise GOGC (doubling it roughly halves GC CPU and doubles heap overhead); in a container add GOMEMLIMIT with 5-10% headroom |
| GC share near 50%, up to 2x slower, near the memory limit | limit too tight; CPU limiter engaged | more memory or a lower GOGC; never use GOMEMLIMIT as an OOM band-aid |
| hot small function not inlined; interface calls in a hot loop | over the 80-node budget, or defer / go / recover / `//go:noinline` | read the reason with `-m=2`; split cold paths out; PGO inlines hot call sites (budget up to 2000) and devirtualizes the common callee |
| `check_bce` reports checks in the hot loop | compiler cannot prove the index is in range | one early hint such as `_ = b[7]` (the encoding/binary idiom); re-run the check |
| latency poor but the CPU profile is thin | goroutines blocked on channels, locks, network or syscalls | execution trace; `go tool trace -pprof=sync` (or net, syscall, sched); block profile |
| mutex profile or `/sync/mutex/wait/total:seconds` growing | lock contention | shorter critical sections; shard the state; `sync.Map` for disjoint keys |
| long `/sched/latencies` tail; GOMAXPROCS above the CPU quota | go directive <=1.24 (container default off) or a manual GOMAXPROCS | raise the directive to 1.25+ if allowed (other defaults also key off it), or set GOMAXPROCS to the quota |
| goroutine count only grows | leaked goroutines | `goroutineleak` profile (Go 1.27+); `goroutine?debug=2` stacks |
| time in cgo calls or the kernel | native (cgo/SWIG) or kernel work | perf per hardware/cpu.md; fewer, larger cgo calls (Go 1.26 cut cgo call overhead ~30%) |
| maps, small allocations, GC, `io.ReadAll` or JSON decode dominate on an old toolchain | missing runtime and library gains | if the grade builds with your toolchain: Go 1.24 maps, allocator and mutex (2-3% less CPU); Go 1.26 Green Tea GC (10-40% less GC overhead), `io.ReadAll` ~2x; Go 1.27 small malloc (up to 30% on <80 B), v2-backed `encoding/json` (faster unmarshal) |

## Target and yardstick

- Target: flat shares by function or package from a CPU profile of the graded workload; for
  allocation-bound code alloc_space shares; for latency targets the trace-derived `sched` / `sync`
  profiles.
- Yardstick: one focused benchmark that runs the graded inputs through the target.
- Use `for b.Loop() { ... }` (Go 1.24+): setup outside the loop runs once per `-count`, the timer
  resets on the first call, and arguments and results stay alive so the body is not optimized away.
  Use Loop or a b.N loop, not both.
- Fixed work: `-benchtime=2000x` gives A and B identical iteration counts; add `-count=10 -benchmem`
  and the grade's GOMAXPROCS via `-cpu`.
- Interleave A and B: build one test binary per version (`go test -c -o old.test ./parser` on the
  base, `-o new.test` on the candidate), then alternate `./old.test -test.run='^$'
  -test.bench='^BenchmarkParse$' -test.benchtime=2000x -test.benchmem >> old.txt` with the same for
  new.test. Direct test-binary runs need the `-test.` prefix. Then run `benchstat old.txt new.txt`.
- Countable signal: when the lever is allocation, use B/op and allocs/op. If they are identical over
  10 runs of unchanged code, they are a noise-free yardstick.
- Custom counts: `b.ReportMetric(n, "rows/op")` adds a per-op metric that benchstat compares like
  the others.
- Concurrency: `b.RunParallel(func(pb *testing.PB) { for pb.Next() { ... } })` splits b.N across
  GOMAXPROCS goroutines (`b.SetParallelism(p)` uses p*GOMAXPROCS); `-cpu=1,4,8` sweeps GOMAXPROCS.
- GC lever: gctrace `#%` or the `/cpu/classes/gc` share over a fixed workload.
- Map to the grade: same inputs and sizes, same GOMAXPROCS, same build (PGO file, GOEXPERIMENT,
  tags) and same GOGC/GOMEMLIMIT environment as the grader.
- PGO gains are about 2-14% (2-7% in Go 1.21). The profile must come from the graded workload, and
  it only counts if the grader builds with your `default.pgo`.

## Pitfalls

- The CPU profiler samples at a hard-coded 100 Hz, about 100 samples per CPU-second. Short runs give
  coarse shares; lengthen the run or use `-count` before trusting a small percentage.
- Blocked goroutines produce no CPU samples. Use a trace for blocking and latency and the CPU
  profile for hot code; the tracer is not good at finding hot spots.
- Trace overhead is about 1-2% CPU for many programs, but `go tool trace` loads the whole trace into
  memory.
- b.N loops: call `b.ResetTimer()` after setup (it zeroes time and allocation counters). Unused
  results can be optimized away; `b.Loop` keeps them alive.
- Before Go 1.26, `b.Loop` blocked inlining in its body, so such benchmarks could allocate more and
  run slower than production code.
- benchstat: idle machine, interleaved A/B, at least 10 runs per side. Do not re-run until
  significant: at the 0.05 threshold expect ~5% false positives across many benchmarks.
- Never benchmark `-gcflags=all="-N -l"` builds; that form disables optimization and inlining for
  debuggers.
- Inliner in go1.27.2: base budget 80 nodes (PGO-hot call sites up to 2000); defer, go statements,
  recover and `//go:noinline` block inlining; closures and select do not. The wiki lags, so verify
  with `-m=2` on the toolchain in use.
- Go 1.25/1.26 put more `make` slice backing stores on the stack, so escape output differs across
  toolchains. To debug a change: `-gcflags=all=-d=variablemakehash=n`, or the bisect tool with
  `-compile=variablemake`.
- PGO: the first build with a profile rebuilds every dependency and the binary grows slightly. Edits
  inside hot functions, renames or moves to another package break profile matching until you collect
  a fresh profile.
- GOMAXPROCS default (go directive 1.25+): min(logical CPUs, CPU affinity count, cgroup quota
  rounded up), re-checked at most once per second, never below 2 unless CPUs or affinity are below
  2.
- That default is off (`containermaxprocs=0`, `updatemaxprocs=0`) when the go directive is 1.24 or
  lower. A manual GOMAXPROCS disables both; `runtime.SetDefaultGOMAXPROCS()` restores them.
- `sync.Pool` items can vanish at any GC, and a Pool must not be copied after first use. It is wrong
  for a free list inside short-lived objects (the overhead does not amortize); give those their own
  free list.
- The GC CPU limiter caps GC near 50% over a 2*GOMAXPROCS CPU-second window, so a too-low memory
  limit slows the program up to 2x (and overshoots the limit) instead of spiraling.
- Memory limit: use it where you control the environment (containers) with 5-10% headroom; avoid it
  for CLI tools. Do not run GOGC=off with a limit when the process shares limited memory with
  unrelated programs.
- A GOGC-derived heap target below 4 MiB is rounded up to 4 MiB.
- `/cpu/classes/*` values are overestimates; compare them only with each other. The thread metric
  key is `/sched/threads/total:threads` (the Go 1.26 notes wrongly say `/sched/threads:threads`).
- `debug.WriteHeapDump` suspends all goroutines while it writes.
- `goroutineleak` relies on GC reachability: it can miss goroutines blocked on primitives reachable
  from globals or from locals of runnable goroutines.
- The blank `net/http/pprof` import serves /debug/pprof/ from any server on DefaultServeMux. Keep it
  on a localhost listener.
- Exact-output graders and toolchain bumps: Go 1.26 `image/jpeg` output can differ bit-for-bit; Go
  1.27 `encoding/json` (now v2-backed) can change error text (`GOEXPERIMENT=nojsonv2` restores v1).
- SIMD is experimental behind `GOEXPERIMENT=simd`, API not stable: `simd/archsimd` (Go 1.26 amd64;
  Go 1.27 adds arm64 Neon and WebAssembly 128-bit) and the portable `simd` package (Go 1.27).

## Sources

- Go diagnostics: https://go.dev/doc/diagnostics
- Go GC guide: https://go.dev/doc/gc-guide
- Profile-guided optimization: https://go.dev/doc/pgo
- runtime/pprof: https://pkg.go.dev/runtime/pprof
- runtime/metrics: https://pkg.go.dev/runtime/metrics
- runtime/trace: https://pkg.go.dev/runtime/trace
- testing: https://pkg.go.dev/testing
- benchstat: https://pkg.go.dev/golang.org/x/perf/cmd/benchstat
- Go release notes (1.24-1.27): https://go.dev/doc/devel/release
