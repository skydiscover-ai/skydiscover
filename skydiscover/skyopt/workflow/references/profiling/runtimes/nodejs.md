---
name: nodejs
description: >-
  Node.js profiling (Node 24 LTS; 22 and 26 behave the same unless noted): CPU profiles, JIT tiers,
  event loop, GC and heap, libuv threadpool, streams, workers, HTTP load. Read when the graded
  system runs JavaScript on Node.
---
# Node.js runtime profiling

Node 24 LTS on Linux, from scripts and CLIs to HTTP services; host-side cycles, caches and perf
access are in hardware/cpu.md.

## Tools and access

- Run `node -p process.versions` first.
- Built in, no install, no privilege, all readable as text: `--cpu-prof` (V8 sampling CPU profile),
  `--heap-prof` (sampling heap profile), `--prof` + `--prof-process` (tick profiler), heap
  snapshots, diagnostic reports (`--report-*`), `node:inspector`, `node:perf_hooks` (loop delay,
  ELU, `timerify`), V8 traces (`--trace-gc`, `--trace-deopt`, `--trace-opt`).
- Linux `perf` with `--perf-basic-prof` gives one flame graph across JS, C++ and libuv frames; when
  perf events are blocked, use `--cpu-prof`.
- npm tools, only if the task ships them or allows installs: 0x (flame graphs) and autocannon (HTTP
  load). Clinic.js is unmaintained and may be inaccurate on current Node.

## Capture

- Keep artifacts out of `work/`: `export P=<run>/workers/<id>/scratch/p; mkdir -p $P`, an absolute
  path because `NODE_OPTIONS` reaches child processes in other directories. `--diagnostic-dir=$P`
  sets the default for `--cpu-prof-dir`, `--heap-prof-dir`, `--redirect-warnings` and
  `--heapsnapshot-signal` files.
- Add flags to the launch command you own; when a supervisor or harness starts node, use
  `NODE_OPTIONS`. Command-line flags win over it but do not reach child processes; `NODE_OPTIONS` is
  inherited, so each child node process writes its own profile.
- `NODE_OPTIONS` accepts `--cpu-prof*`, `--heap-prof*`, `--heapsnapshot-signal`,
  `--heapsnapshot-near-heap-limit`, `--diagnostic-dir`, `--report-*`, `--require`, `--inspect*`,
  `--perf-basic-prof`, `--interpreted-frames-native-stack`, `--max-old-space-size`,
  `--max-semi-space-size`, `--stack-trace-limit`, `--expose-gc`, `--jitless`, `--zero-fill-buffers`.
  It rejects `--prof` and V8 trace flags (`--trace-gc`, `--trace-gc-nvp`, `--trace-deopt`) and exits
  9 without starting the app, which fails a grade run outright. Preload instead:
  `NODE_OPTIONS="--require $P/trace.cjs"`, where trace.cjs runs
  `require('v8').setFlagsFromString('--trace-gc')`.
- `--cpu-prof` and `--heap-prof` write only on a normal exit: an unhandled SIGINT or SIGTERM (exit
  130 or
  143) or any SIGKILL leaves no file. For servers, preload this as exit.cjs:
  `for (const s of ['SIGINT', 'SIGTERM']) process.on(s, () => process.exit(0));`
- The `--prof` log ignores `--diagnostic-dir`: use `--logfile=$P/v8.log --no-logfile-per-isolate`. A
  `--logfile` in a missing directory sends the whole tick log to stdout and corrupts stdout-parsed
  output.
- A running process you cannot restart: `kill -USR1 <pid>` activates the inspector; `perf record -p`
  works if it started with `--perf-basic-prof`. Signal dumps need their flag at startup:
  `--heapsnapshot-signal=SIGUSR2`, `--report-on-signal` (default SIGUSR2; one signal then writes
  both files).
- Profile under the graded load, not at startup: drive the server with the grade's request mix
  (autocannon `--on-port`, `0x -P`) and skip warm-up (`autocannon -W`, `0x --collect-delay`) so JIT
  tiers settle.

## Commands

CPU sampling:

```bash
node --cpu-prof --cpu-prof-dir=$P --cpu-prof-interval 100 app.js     # default interval 1000 us
NODE_OPTIONS="--cpu-prof --cpu-prof-dir=$P --require $P/exit.cjs" npm start   # npm is profiled too: pick by pid
```

- Default name `CPU.${yyyymmdd}.${hhmmss}.${pid}.${tid}.${seq}.cpuprofile`, one file per worker
  thread; `--cpu-prof-name 'CPU.${pid}.cpuprofile'` sets a template (single quotes keep the shell
  off `${pid}`).
- The file is DevTools `Profiler.Profile` JSON: `nodes[]` (`id`,
  `callFrame{functionName,url,lineNumber}` with 0-based lines, `hitCount`, `children`), `samples[]`
  (top node id per sample), `timeDeltas[]` (us). Pseudo-nodes: `(program)` native time not
  attributed to JS, `(idle)` the loop waiting, `(garbage collector)`.
- Self-time shares of one profile, headless:

```bash
python3 - $P/CPU.<...>.cpuprofile <<'EOF'
import json, sys, collections
p = json.load(open(sys.argv[1]))
c = collections.Counter()
for n in p["nodes"]:
    f = n["callFrame"]
    c[f'{f["functionName"] or "(anonymous)"} {f["url"]}:{f["lineNumber"] + 1}'] += n.get("hitCount", 0)
t = sum(c.values())
for k, v in c.most_common(15):
    print(f"{100 * v / t:5.1f}%  {k}")
EOF
```

In process, around one region, zero cost when idle:

```js
import { Session } from 'node:inspector/promises';
import fs from 'node:fs';
const s = new Session(); s.connect();
await s.post('Profiler.enable'); await s.post('Profiler.start');
// ... run the workload ...
const { profile } = await s.post('Profiler.stop');
fs.writeFileSync(`${process.env.P}/run.cpuprofile`, JSON.stringify(profile));
```

The same session takes a heap snapshot: listen for `HeapProfiler.addHeapSnapshotChunk`, then
`s.post('HeapProfiler.takeHeapSnapshot', null)`.

Tick profiler: `node --prof --logfile=$P/v8.log --no-logfile-per-isolate app.js`, then
`node --prof-process $P/v8.log > $P/processed.txt`. Read `[Summary]` first (JavaScript, C++, GC,
Shared libraries, Unaccounted), then `[Bottom up (heavy) profile]`, where the parent % is how often
the row above was called by the current row. JS frames carry a tier marker: `~` Ignition
(interpreted), `^` Sparkplug (baseline), `+` Maglev (mid-tier), `*` TurboFan (top tier); builtins
show as `Builtin: ...`.

Linux perf flame graph (JS and native frames together):

```bash
perf record -e cycles:u -g -- node --perf-basic-prof --interpreted-frames-native-stack app.js
perf record -F99 -p $(pgrep -n node) -g -- sleep 3  # running app; JS names need --perf-basic-prof at start
perf script > perfs.out
sed -i -r -e "/( __libc_start| LazyCompile | v8::internal::| Builtin:| Stub:| LoadIC:|\[unknown\]| LoadPolymorphicIC:)/d" \
  -e 's/ LazyCompile:[*~]?/ /' perfs.out
stackcollapse-perf.pl perfs.out > out.folded && flamegraph.pl --colors=js out.folded > flame.svg
```

- `--perf-basic-prof` writes `/tmp/perf-<pid>.map`; `--perf-basic-prof-only-functions` writes less,
  at the least overhead. `--interpreted-frames-native-stack` names JS frames at every tier (else
  `ByteCodeHandler:`).
- `out.folded` is text, one stack per line with a sample count: `grep` it instead of opening the
  SVG. Mangled `_ZN2v88internal...` frames mean local perf lacks demangling; if the filtered graph
  looks wrong, rebuild it without the `sed` filter.

0x (one-command flame graph):

```bash
0x app.js                                  # until SIGINT/SIGTERM; writes <pid>.0x/flamegraph.html
0x -P 'autocannon localhost:$PORT' app.js  # $PORT = first port the app opens; single quotes required
0x --collect-only app.js                   # render later with 0x --visualize-only <pid>.0x
0x --visualize-cpu-profile CPU.<...>.cpuprofile
0x -- node --zero-fill-buffers app.js      # custom node binary or flags
```

- `--collect-delay <ms>` skips warm-up; `--output-dir` (default `{pid}.0x`) takes `{pid}`,
  `{timestamp}`, `{name}`. `--kernel-tracing` uses perf for C++ and libuv frames but may lose JS
  frames of optimized code.

Heap and GC:

```bash
node --heap-prof --heap-prof-dir=$P app.js      # sampling; --heap-prof-interval default 512*1024 bytes
node --heapsnapshot-signal=SIGUSR2 app.js            # later: kill -USR2 <pid> writes a full snapshot
node --max-old-space-size=100 --heapsnapshot-near-heap-limit=3 index.js   # up to 3 snapshots before OOM
node --trace-gc app.js | grep -oE ' ms: (Scavenge|Mark-Compact)' | sort | uniq -c     # GC count by kind
node --trace-gc-nvp app.js | grep -oE ' ms: pause=[0-9.]+' | awk -F= '{s+=$2; n++} END {print n, s}'
for MiB in 16 32 64 128; do node --max-semi-space-size=$MiB index.js; done
```

- The `--trace-gc-nvp` pipeline prints GC count and total pause ms (per GC: `pause=` ms, `gc=s`
  scavenge or `gc=mc` mark-compact). A `--trace-gc` line
  `Scavenge 4.8 (5.5) -> 4.5 (6.5) MB, pooled: 0 MB, 4.30 / 0.00 ms` is a young-generation GC, used
  (committed) MB before -> after, then times; `Mark-Compact` lines are major GCs. More:
  `--trace-gc-verbose`, `--trace-gc-object-stats`.
- `--max-old-space-size` (MiB) caps old space. `--max-semi-space-size` (MiB) sizes the scavenger;
  the young generation is 3x it. Its default scales with the memory limit (1 MiB at 512 MiB; under
  16 MiB up to 2 GiB on 64-bit). `--max-heap-size` (MB) loses to both; V8's help says the three
  cannot be set together.
- .heapprofile JSON: a `head` tree of nodes (`callFrame`, `selfSize` = sampled allocation bytes
  excluding children, `children`) plus `samples[]`. Sum `selfSize` per `callFrame` to find
  allocation sites.

JIT tiers and deopts:

```bash
node --trace-deopt app.js | grep bailout      # one line per deopt with reason and tier
node --v8-options | grep -E -- '--trace-(opt|deopt|gc)|--log-deopt'   # what this build supports
```

- Example:
  `[bailout (kind: deopt-eager, reason: not a Smi): begin. deoptimizing <JSFunction f ...>`, then
  `<Code MAGLEV>, ...]` (the tier that bailed out). More: `--trace-opt`, `--trace-opt-verbose`,
  `--trace-opt-status`, `--trace-deopt-verbose`, `--log-deopt`.
- At runtime: `v8.setFlagsFromString('--trace-gc')`, later `'--notrace-gc'` (V8 says use with care).
  Other toggles: `--jitless`, `--optimize-for-size`, `--expose-gc` (global `gc()`),
  `--allow-natives-syntax`.

Event loop and utilization, as a preload (`NODE_OPTIONS="--require $P/loopstats.cjs"`):

```js
const { monitorEventLoopDelay, eventLoopUtilization } = require('node:perf_hooks');
const RES_MS = 10;
const h = monitorEventLoopDelay({ resolution: RES_MS });   // values are in nanoseconds
h.enable();
let last = eventLoopUtilization();
setInterval(() => {
  const now = eventLoopUtilization();
  const elu = eventLoopUtilization(now, last).utilization;  // delta over this window
  last = now;
  const p99 = h.percentile(99) / 1e6 - RES_MS;              // excess over resolution, ms
  process.stderr.write(JSON.stringify({ elu, p99_excess_ms: p99, max_ms: h.max / 1e6 }) + '\n');
  h.reset();
}, 1000).unref();
```

- Histogram fields: `min`, `max`, `mean`, `stddev`, `percentile(n)`, `percentiles` (Map); `reset()`.
  `monitorEventLoopDelay({ samplePerIteration: true })` measures each loop turn and ignores
  `resolution`.
- Per function: `timerify(fn, { histogram: createHistogram() })` records each call's runtime in ns.
  Per worker, from the parent: `worker.performance.eventLoopUtilization()` (same delta arguments).

Inspector: `node --inspect=$PORT app.js` (default 127.0.0.1:9229; `--inspect=0` picks a random
port), or `kill -USR1 <pid>` on a running process (`--inspect-port` presets the address);
`curl -s http://127.0.0.1:$PORT/json/list` gives `webSocketDebuggerUrl`. `--inspect-brk` stops
before user code, `--inspect-wait` waits for a client, `--disable-sigusr1` turns off USR1
activation.

Load generation (autocannon):

```bash
autocannon -c 100 -d 60 -W [ -c 10 -d 10 ] -j http://127.0.0.1:$PORT/path > run.json
autocannon -R 2000 -d 60 -j http://127.0.0.1:$PORT/path   # fixed rate; latency corrected (coordinated omission)
autocannon --on-port /path -- node server.js             # start the server, load once its port opens
```

- Defaults: `-c` 10 connections, `-d` 10 s, `-p` 1 pipelined request, `-t` 10 s timeout, GET. `-a N`
  sends a fixed request count; `-w N` fires from worker threads; `-r` caps rate per connection (wins
  over `-R`); `-S` targets a Unix socket.
- Output: latency at 2.5/50/97.5/99% (`-l` for all), Req/Sec and Bytes/Sec. `-j` exposes `p2_5`
  through `p99_999`, plus `errors`, `timeouts` and `non2xx`.

Diagnostic report: `node --report-on-signal app.js`, later `kill -USR2 <pid>` writes JSON with
`javascriptHeap` (`usedMemory`, `memoryLimit`, `heapSpaces`), `resourceUsage` (`maxRss` bytes,
`cpuConsumptionPercent`), `libuv` (open handles), `workers`. `--report-on-fatalerror` and
`--report-uncaught-exception` write one on a crash.

## Metrics that matter

| Metric | Healthy | Bad |
|---|---|---|
| Self-time share per function (`hitCount`, `--prof` bottom-up) | top rows are inherent work | one avoidable function dominates |
| `(garbage collector)` share; `[Summary]` GC row | small and flat with load | large or growing with load |
| `--trace-gc` Scavenge / Mark-Compact; `--trace-gc-nvp` `pause=` | Mark-Compact rare, heap drops | frequent Mark-Compact that frees little |
| `(idle)` share under load | near 0 at saturation: CPU-bound | high while slow: waiting on I/O or the threadpool |
| Tier marker on hot JS frames | `*` or `+` | stuck at `~` or `^`, or bouncing back |
| `--trace-deopt` bailout lines | a few during warm-up | the same function repeating in steady state |
| Event-loop delay p99 minus `resolution` | near 0 | about the longest sync block, rising with load |
| ELU `utilization` (0..1), main or per worker | headroom at target load | near 1.0: extra load only queues |
| autocannon Req/Sec, latency p50/p97.5/p99 | repeatable across warmed runs | wide stddev; nonzero `errors` or `non2xx` |
| Peak RSS: `process.resourceUsage().maxRSS` (KiB), report `maxRss` (bytes) | flat across input size | grows with stream volume (no backpressure) |
| Report `javascriptHeap.usedMemory` vs `memoryLimit` | well below the cap | near the cap: GC thrash, then OOM |

## Symptoms and levers

| Symptom | Likely cause | Lever |
|---|---|---|
| ELU near 1, loop-delay p99 high, a sync call (crypto, zlib, fs) tops self time | sync work on the main thread | the async API on the libuv threadpool (guide: async `pbkdf2` went 5.33 to 19.46 req/s) |
| CPU-heavy JS function, other cores idle | single main thread | worker_threads pool; Workers do not help I/O-bound work |
| fs, `dns.lookup`, zlib or async crypto slow, even unrelated calls; ELU low, `(idle)` high | libuv threadpool (default 4) saturated | set `UV_THREADPOOL_SIZE` > 4 in the environment before launch (setting it via `process.env` in the app is not guaranteed to work); move work off the pool |
| High GC share, many Scavenge lines | allocation churn; young generation too small | reuse objects and buffers on the hot path; benchmark `--max-semi-space-size` 16/32/64/128 |
| Hot function at `~`/`^`, or repeated bailouts | type or shape instability | keep argument types and object shapes stable; fix the `--trace-deopt` `reason:`; recheck the tier |
| RSS climbs with stream volume | `write()` returning false is ignored | wait for `'drain'`; use `stream/promises` `pipeline` (guide: 87.81 MB vs 1.52 GB max RSS, 9 GB gzip) |
| Heap grows across Mark-Compacts until OOM | leak: the live set keeps growing | `--heapsnapshot-near-heap-limit` or two signal snapshots, diffed; `--heap-prof` allocation sites |
| A Worker created per task shows in the profile | Worker startup costs more than the work | fixed pool; `AsyncResource` so diagnostics map tasks to outcomes |
| Large copies between threads | structured clone of big payloads | transfer `ArrayBuffer`s in `transferList` or share a `SharedArrayBuffer`; pooled Buffers cannot be transferred, so use `allocUnsafeSlow` |
| One pool worker at ELU near 1, others idle | uneven dispatch | check per-worker `worker.performance.eventLoopUtilization()`; rebalance the queue |
| One task's memory blowup kills the process | no per-worker heap cap | `resourceLimits` (`maxOldGenerationSizeMb`, `maxYoungGenerationSizeMb`) ends only that Worker |
| `Buffer.alloc` zero-fill in self time | zeroing memory that is overwritten anyway | `Buffer.allocUnsafe` only when every byte is written before use; `allocUnsafeSlow` for long-lived buffers |
| Error construction or stack capture is hot | stack trace capture (default 10 frames) | lower `Error.stackTraceLimit` or `--stack-trace-limit` on that path (0 disables) |
| Per-chunk stream overhead dominates | `highWaterMark` too small for the workload | raise it per stream or with `stream.setDefaultHighWaterMark`; watch RSS |
| Numeric kernel at `*` and still the top cost | JS ceiling | Node-API addon (`node-addon-api` for C++; the only ABI-stable API) or WebAssembly (Emscripten, wasm-pack, AssemblyScript) |

## Target and yardstick

- Target: self-time shares from the .cpuprofile (or `--prof` bottom-up) captured under the graded
  load.
- CPU-bound function: `timerify` histogram p50 (ns) over a fixed input set in a small harness, after
  warm-up so the function reaches `*` or `+`. Confirm the hot frame shows the same tier in the real
  run; a harness that feeds other types can JIT differently.
- Service CPU cost: ELU delta at a fixed offered rate (`autocannon -R N -d 60`), N below saturation
  (ELU < 1): a fixed rate measures cost per request without queueing.
- Event-loop blocking: loop-delay p99 minus `resolution`, in one sampling mode for the whole climb.
- GC pressure: GC count and summed `pause=` ms from `--trace-gc-nvp` on a fixed input. Deopt fixes:
  bailout lines for the target function in steady state, aiming at 0.
- Memory: `maxRSS` on a fixed input. For the live JS heap, call `gc()` (needs `--expose-gc`) first.
- Rerun the real grade with the same connections, duration and payloads; throughput gains need a
  long `-d`.

## Pitfalls

- `--heapsnapshot-signal` with a missing `--diagnostic-dir` crashes the process on the signal
  (ENOENT, exit 1). `--cpu-prof-dir` and `--heap-prof-dir` create their directory.
- Inlining moves callee self time into the caller in both profilers. For attribution only, rerun
  with `--no-turbo-inlining --no-maglev-inlining`; never time with them on.
- Idle loop-delay mean is about the resolution (20.25 ms at `resolution: 20`), not 0: subtract it.
  Timer mode and `samplePerIteration` give very different numbers; never compare across modes.
- ELU reads 0 on the main thread until bootstrap ends; on Worker threads it is available at once.
- autocannon samples Req/Sec once per second, so tails need a long `-d`. `-C` drops
  coordinated-omission correction and can hide slow requests. With `-w`, `-R` applies per worker (2
  workers at `-R 1000` send about 2000/s).
- A change that returns errors can look faster: gate every load result on `errors == 0` and
  `non2xx == 0`.
- Heap snapshots block the loop and need about twice the heap in memory (OOM-killer risk). A
  snapshot covers one isolate: main-thread snapshots omit workers.
- V8 options have no stability guarantee; check `node --v8-options` on the box.
- Old posts have stale defaults. Stream `highWaterMark` is 64 KiB for bytes (16 objects in object
  mode); `Buffer.poolSize` is 65536, and pooling applies below 32 KiB.
- `Buffer.allocUnsafe` can expose stale memory if bytes are left unwritten; `--zero-fill-buffers`
  costs measurable speed.
- Custom streams: in `_read`, stop when `push()` returns false; never write after `write()` returned
  false; pair every `.cork()` with an `.uncork()` (the guide defers it with `process.nextTick`).
- Never bind the inspector to 0.0.0.0 or a public IP: any client that reaches it can run code. Even
  127.0.0.1 is open to every local process.

## Sources

- Node v24.x API docs (cli, perf_hooks, inspector, v8, worker_threads, stream):
  https://github.com/nodejs/node/tree/v24.x/doc/api
- nodejs.org Learn guides (profiling, flame graphs, backpressure): https://nodejs.org/en/learn
- 0x: https://github.com/davidmarkclements/0x
- autocannon: https://github.com/mcollina/autocannon
