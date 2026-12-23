---
name: jvm
description: >-
  HotSpot JVM (JDK 21-27) profiling and tuning: async-profiler, JFR, GC, JIT, JMH, virtual threads,
  AOT cache, GraalVM native image. Read when the graded code runs on a JVM.
---
# JVM profiling

Java and other JVM languages on HotSpot (JDK 21 and 25 LTS, 26, 27) on Linux, plus GraalVM native
image.

## Tools and access

- Check the real JDK and flags first: `java -version`, `jcmd <pid> VM.flags`. Defaults shift (JDK
  27: G1 everywhere, compact object headers on).
- async-profiler 4.5 (`asprof --version`; `--nativelock` needs 4.3+, `jfrconv --diff` 4.4+). jfrconv
  sits next to asprof, needs a JRE, and writes html, collapsed, pprof or otlp.
- JMH 1.37: generate from `jmh-java-benchmark-archetype` (its annotation processor generates the
  benchmark code), `mvn clean verify`, run `java -jar target/benchmarks.jar`. Never measure in an
  IDE.
- asprof must run as the target JVM's user and group. Kernel stacks as non-root need
  `kernel.perf_event_paranoid` <= 1 and `kernel.kptr_restrict` = 0.
- perf_events takes one fd and an 8 KB locked buffer per thread: with many threads raise `ulimit -n`
  and `ulimit -l` (`kernel.perf_event_mlock_kb` is the machine owner's), or native stacks go
  missing.
- Containers: seccomp often blocks perf_event_open: use `-e ctimer`, which needs no perf events.
  `--security-opt seccomp=unconfined`, `--cap-add SYS_ADMIN`, `asprof --fdtransfer` and asprof as
  root on the host are the machine owner's.
- perf and hardware counters: hardware/cpu.md. For perf to name JIT frames, run
  `jcmd <pid> Compiler.perfmap` after warmup and add `-XX:+PreserveFramePointer`. Service load and
  tail latency: runtimes/services.md.

## Capture

- `asprof -d 30 -f flamegraph.html <pid>`: 30 s of CPU at 10 ms intervals; the extension picks the
  format. Or `asprof start|dump|stop <pid>`.
- Prefer the start-time agent
  (`java -agentpath:/path/libasyncProfiler.so=start,event=cpu,file=profile.html`): a runtime attach
  loses inlined frames.
- Start the JVM with `-XX:+UnlockDiagnosticVMOptions -XX:+DebugNonSafepoints`, or inlined methods
  drop out of async-profiler and JFR stacks.
- `-e cpu` uses perf_events (the only engine with kernel stacks) and silently falls back to ctimer,
  which is jiffy-capped (10 ms at HZ=100, 4 ms at HZ=250). JFR output records the engine used: check
  it.
- Wall (`-e wall`) samples all threads, running or blocked (latency, startup, I/O):
  `asprof -e wall -t -i 50ms -f out.html <pid>`. With CPU:
  `asprof -e cpu --wall 100ms -f both.jfr <pid>`.
- Allocation (`-e alloc`) sees only heap allocations that survive escape analysis. `--total` sums
  bytes; `--live` keeps objects alive at the end (leaks). Pass the same `--alloc 500k` in A and B
  (default: one sample per 512 KiB); `--tlab` switches to the TLAB engine and records every TLAB
  event unless `--alloc` is set.
- Lock (`-e lock`, `--lock TIME`, default 10 µs): time entering contended monitors and j.u.c. locks.
  `--nativelock TIME` covers pthread mutexes and rwlocks.
- `--all` records every event at once; split it with
  `jfrconv --cpu|--alloc|--lock|--wall profile.jfr out.html`, since a mixed flame graph is
  meaningless.
- `--jfrsync profile` merges async-profiler samples and a full JDK JFR recording into one file.
- `--ttsp` samples only time-to-safepoint windows: finds code delaying safepoints (counted loops
  without polls).
- Native-function events: `-e G1CollectedHeap::humongous_obj_allocate`, `-e JVM_StartThread`,
  `-e Java_java_lang_ClassLoader_defineClass1`.
- JFR: `java -XX:StartFlightRecording:filename=rec.jfr,settings=profile,duration=60s ...` (add
  `report-on-exit=<view>` to print a view at JVM exit), or live
  `jcmd <pid> JFR.start settings=profile duration=60s filename=rec.jfr`. `JFR.dump filename=x.jfr`
  writes a snapshot; `JFR.stop` without filename= discards the data.
- jcmd JFR options are space-separated, StartFlightRecording options comma-separated; mixing fails
  quietly.
- JDK 25 CPU-time sampling (Linux, off by default): `jdk.CPUTimeSample#enabled=true` charges native
  CPU to the calling Java method; `throttle=10ms` (per-thread CPU) or `500/s` (default). Read with
  `jfr view cpu-time-hot-methods` or `jfrconv --cpu-time`. jdk.CPUTimeSamplesLost counts drops:
  non-zero means lower the rate.
- JDK 25 exact method timing, no agent:
  `'-XX:StartFlightRecording:method-timing=::<clinit>,filename=t.jfr'`, then
  `jfr view method-timing t.jfr`; `method-trace=` records each call with a stack (read with
  `jfr print --events jdk.MethodTrace --stack-depth 20`). Filters: class, class::method, ::method or
  @annotation, joined by ';'. These events have no overhead cap: instrument few methods.
- GC logs: `-Xlog:gc*:file=gc.log:time,uptime,level,tags:filecount=5,filesize=10m`; change live with
  `jcmd <pid> VM.log`.

## Commands

- asprof output: `-o flat=N`, `-o traces=N`, `-o collapsed`, `-o tree`. `-a` marks frames `_[j]`
  JIT, `_[i]` inlined, `_[0]` interpreted, `_[1]` C1. Filters: `-I`/`-X` globs, `--reverse`, `-t`
  per thread, `--minwidth 0.5`. `--cstack vmx` interleaves Java and native frames.
- Depth: kernel stacks cap at 127 (`kernel.perf_event_max_stack`); Java stacks at 2048 (`-j`).
- Diff: `jfrconv --cpu --diff baseline.jfr new.jfr diff.html`: red = more than baseline, blue =
  fewer, yellow = new. Baseline-only frames are invisible; swap the inputs to see them.
- `jfr view <view> rec.jfr` or live `jcmd <pid> JFR.view <view>`: hot-methods, allocation-by-site,
  contention-by-site, gc-pauses, safepoints, deoptimizations-by-reason, longest-compilations,
  pinned-threads, memory-leaks-by-site, container-cpu-throttling; `all-views` lists every view.
- `jfr print --json --events jdk.GarbageCollection rec.jfr` (5 stack frames unless
  `--stack-depth N`).
- Heap leaks: record with `path-to-gc-roots=true settings=profile`, then read memory-leaks-by-site.
- `-XX:+PrintCompilation`: one line per compile with tier (0 interpreter, 1-3 C1, 4 C2) and `%` for
  OSR; 'made not entrant: <reason>' is a deopt.
- `-XX:+UnlockDiagnosticVMOptions -XX:+PrintInlining` shows each decision and reason. C2 limits:
  MaxInlineSize 35 bytecode bytes (cold sites), FreqInlineSize for hot sites (e.g. 325),
  InlineSmallCode (callee machine-code size).
- `-XX:CompileCommand=exclude|dontinline|compileonly,pkg.Class::method` isolates JIT effects for
  A/B.
- `-XX:+UnlockDiagnosticVMOptions -XX:+PrintAssembly` and JMH perfasm (with `-f 1`) need hsdis:
  build it from JDK source with configure `--with-hsdis=capstone` (apt libcapstone-dev),
  `make build-hsdis install-hsdis`.
- Code cache (240 MB default, 2 GB max, `-XX:ReservedCodeCacheSize`):
  `jcmd <pid> Compiler.codecache`.
- Native memory: `-XX:NativeMemoryTracking=summary`, then `jcmd <pid> VM.native_memory summary`.
  Leaks outside it: `asprof start -e nativemem -f app.jfr <pid>`, then
  `jfrconv --total --nativemem --leak app.jfr leak.html`.
- JMH CLI: `-f` forks, `-wi`/`-w` warmup count/time, `-i`/`-r` measurement count/time,
  `-bm thrpt|avgt|sample|ss`, `-tu ns`, `-p name=v1,v2`, `-jvmArgsAppend '...'`,
  `-rf json -rff out.json`, `-foe true`.
- JMH profilers: gc, async, comp (JIT time), perfnorm, perfasm, safepoints, perfc2c (false sharing).
- `-prof 'async:libPath=/path/libasyncProfiler.so;output=flamegraph;dir=scratch/prof'` profiles
  measurement iterations only.

## Metrics that matter

| Metric | Meaning | Healthy vs bad |
|---|---|---|
| frame width, `-o flat=N` | sample share per method | few wide app frames = targets; wide GC or compiler threads = churn or warmup |
| `-a` suffix on hot frames | compile state | `_[j]` after warmup; `_[0]`/`_[1]` = never reached C2 |
| `gc.alloc.rate.norm` (-prof gc) | heap bytes per op | 0 B/op in a steady hot loop; boxing shows here |
| `gc.alloc.rate` (MB/s) | scales with speed | never use it to compare variants |
| GC pauses (gc-pauses, -Xlog:gc*) | stop-the-world time | within MaxGCPauseMillis (G1 default 200 ms); 'Pause Full' = out of space |
| jdk.ExecutionSample | JFR hot methods | odd frame (intrinsic samples land on the last Java frame): cross-check with async-profiler |
| 'made not entrant' | deopts | some in warmup; repeated on a hot method = unstable profiles |
| jdk.VirtualThreadPinned | carrier pins over 20 ms | rare; frequent pins throttle throughput |

## Symptoms and levers

| Symptom | Likely cause | Lever |
|---|---|---|
| GC threads wide, high alloc.rate.norm | allocation churn | `-e alloc --total` for sites; cut boxing; keep temporaries in inlined code so escape analysis removes them; `-XX:+UseCompactObjectHeaders` (JDK 25+) |
| latency poor, CPU profile thin | threads waiting | `-e wall -t`; lock mode; JFR settings=profile |
| G1 pauses long or frequent | pause goal vs heap | tune -XX:MaxGCPauseMillis; bigger heap; -Xms = -Xmx plus -XX:+AlwaysPreTouch; never -Xmn or NewRatio on G1 |
| G1 Full GC with free memory | humongous objects (>= half a region) | find via humongous_obj_allocate; larger power-of-2 -XX:G1HeapRegionSize (ergonomics stop at 32 MB, explicit allows up to 512 MB); fewer big arrays; System.gc() callers: -XX:+ExplicitGCInvokesConcurrent or -XX:+DisableExplicitGC |
| throughput grade, ~1 s pauses fine | G1 pause control costs throughput | A/B -XX:+UseParallelGC; relax the pause goal; raise G1MaxNewSizePercent (experimental) when gc+heap=info shows the young gen at its cap; -XX:+UseLargePages |
| latency grade, tuned G1 misses | collector | -XX:+UseZGC; -Xmx = live set + headroom; -XX:SoftMaxHeapSize; -Xms = -Xmx plus AlwaysPreTouch, or -XX:-ZUncommit |
| container on SerialGC | under 2 CPUs or 1792 MB (JDK 21-26) | set the GC explicitly; -XX:ActiveProcessorCount=N |
| startup or warmup graded | class loading, JIT warmup | JDK 25 AOT cache: train `-XX:AOTCacheOutput=app.aot`, run `-XX:AOTCache=app.aot`; GraalVM native image |
| 'too big' in PrintInlining | over FreqInlineSize | split so the hot path fits |
| repeated deopts on a hot method | type pollution, uncommon traps | read reasons in PrintCompilation; CompileCommand A/B |
| many waiting tasks cap throughput | small thread pool | Executors.newVirtualThreadPerTaskExecutor(); never pool virtual threads; limit with a Semaphore; no gain if CPU-bound |
| virtual threads stall on JDK 21 | synchronized around blocking I/O pins the carrier | ReentrantLock (fixed in 24+); diagnose with the pinned-threads view or -Djdk.tracePinnedThreads=full (21 only) |
| heap past ~32 GB, everything slower | compressed oops off | stay under ~32 GB, or raise -XX:ObjectAlignmentInBytes |
| RSS far above -Xmx | stacks, code cache, GC structures, direct buffers, native leaks | NMT by subsystem; unexplained remainder: asprof nativemem |
| hot numeric loop, scalar code | C2 did not vectorize | check perfasm for ymm/zmm ops first; then the Vector API |

## Target and yardstick

- Target: flat shares on the graded workload (`-e cpu`; latency: wall + lock; allocation:
  `-e alloc --total`).
- Yardstick: one focused JMH benchmark over the graded inputs. Defaults (5 forks, 5 x 10 s warmup, 5
  x 10 s measurement) take over 8 minutes per @Param point. Climb with e.g.
  `-f 3 -wi 5 -w 1s -i 5 -r 1s -bm avgt -tu ns` (at least 2 forks so JIT variance shows); confirm on
  defaults.
- Pass flags under test via `-jvmArgsAppend`; collect `-rf json -rff out.json`; `-foe true` fails
  loudly.
- gc.alloc.rate.norm (B/op) is the countable allocation yardstick; pair it with time.
- Bound GC headroom: a short run under `-XX:+UnlockExperimentalVMOptions -XX:+UseEpsilonGC` with a
  large -Xmx (no GC, no barriers) caps what any GC or allocation work can gain.
- Match the grade: same JDK vendor and version, GC and -XX flags, container limits, warmed up.
- Keep the JMH blackhole mode (printed in the run header) identical between A and B;
  `-Djmh.blackhole.mode=COMPILER|FULL_DONTINLINE|FULL` forces it.
- Native image: `-O3` peak (same as default `-O2` in Community), `-Ob` quick builds; `-march=native`
  when build and deploy machines match. PGO (Oracle GraalVM): `--pgo-instrument`, a representative
  run, rebuild with `--pgo`. Without PGO peak throughput is usually below a warm JIT.
- Native image reflection config: run once with
  `java -agentlib:native-image-agent=config-output-dir=<dir>` (flag before -jar) and put the output
  under META-INF/native-image/.

## Pitfalls

- Runtime-attached Java-method instrumentation (`-e com.foo.Bar.method`, `--trace`) can deoptimize
  ALL compiled methods once. Load the agent at start or re-warm before measuring.
- Attach fails on a user mismatch, a deleted /tmp/.java_pid<pid>, or -XX:+DisableAttachMechanism.
  The TARGET JVM writes the `-f` file (its cwd and permissions). A JVM stuck before a safepoint
  (long GC) cannot attach; `kill -3 <pid>` checks its health.
- default.jfc misses short events (lock waits under 20 ms, compilations under 1000 ms): diagnose
  with settings=profile or per-event `<event>#<setting>=<value>` overrides.
- JMH traps: dead code (return results or Blackhole.consume), constant folding (read inputs from
  non-final @State fields), manual loops in @Benchmark (unrolled and hoisted), @Fork(0) (JIT
  profiles mix). In per-element loops sink each result into a Blackhole and check cost grows
  linearly with size. Level.Invocation setup adds timestamp and sync overhead: avoid it for sub-ms
  payloads.
- ZGC is generational by default only on 23+; JDK 21 needs -XX:+ZGenerational. Note the mode when
  comparing.
- Oracle builds (including jdk.java.net) lack Shenandoah; Corretto, Zulu, Temurin and Red Hat ship
  it.
- THP: ZGC uses shmem huge pages, so `-XX:+UseTransparentHugePages` needs shmem_enabled=advise; with
  shmem_enabled=never every GC but ZGC gets THP.
- Default max heap is 1/4 of RAM (MaxRAMPercentage=25), container-aware. A MaxRAMPercentage that
  crosses ~32 GB silently disables compressed oops.
- Vector API is incubating: `--add-modules jdk.incubator.vector`, C2 only. Hold the species in a
  `static final` and loop to `SPECIES.loopBound(n)` with a scalar tail; masked tails are slow
  without AVX-512 or SVE.
- Virtual threads rebuild ThreadLocal caches per thread. Their scheduler is its own FIFO
  ForkJoinPool (-Djdk.virtualThreadScheduler.parallelism and .maxPoolSize) and does not add carriers
  to offset pinning. JDK 24+ still pins when native or FFM code calls back into Java that blocks,
  and when blocking in class loading or a class initializer.
- AOT cache: train on a workload like the graded one, with the same JDK release, architecture, OS
  and class path (JARs only). The one-step flow needs twice the -Xmx given; two-step
  `-XX:AOTMode=record` then `create` needs less. `-XX:AOTMode=on` (JDK 25-26) or `required` (JDK 27)
  fails loudly if the cache is unusable.

## Sources

- async-profiler docs (profiling modes, options, jfrconv):
  https://github.com/async-profiler/async-profiler/tree/v4.5/docs
- jcmd, jfr and java man pages (JDK 25): https://docs.oracle.com/en/java/javase/25/docs/specs/man/
- HotSpot GC tuning guide (G1, ZGC, ergonomics), JDK 25:
  https://docs.oracle.com/en/java/javase/25/gctuning/
- JEP 509 CPU-time profiling: https://openjdk.org/jeps/509
- JEP 483 AOT cache: https://openjdk.org/jeps/483
- JMH: https://github.com/openjdk/jmh
- GraalVM native image performance:
  https://www.graalvm.org/latest/reference-manual/native-image/optimizations-and-performance/
