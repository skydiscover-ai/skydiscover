---
name: services
description: >-
  Load testing and latency profiling for networked request/response services (HTTP/1.1, HTTP/2,
  HTTP/3, gRPC, reverse proxies). Read when the grade is throughput or tail latency under load,
  before building a latency yardstick, or when p99 moves while server CPU does not.
---
# Network service profiling

Request/response services under load: open-loop load generation, latency histograms, tracing,
connection and transport tuning, and the pinning that makes a latency number repeatable.

## Tools and access

- Open-loop generators (fixed arrival rate; the only valid choice for latency):
  - `wrk2`: constant-throughput wrk fork (`-R`) with coordinated-omission-corrected latency; the
    binary is still named `wrk`.
  - k6 `constant-arrival-rate` and `ramping-arrival-rate` executors (open model).
  - `vegeta`: constant rate (`-rate`).
- Closed-loop: stock `wrk` (optional LuaJIT script for request generation, response processing and
  reporting). Use it for peak throughput only; its percentiles are optimistic once the server
  saturates.
- In-process histograms: HdrHistogram (Java plus C, C#, Python, JavaScript, Rust, Erlang and Go
  ports). Fixed memory (~185 KB for 1 us to 1 h at 3 significant digits), no allocation while
  recording, as low as 3-6 ns per value: cheap enough to record every request.
- Tracing: OpenTelemetry SDK (spans, samplers, Batch Span Processor) with W3C Trace Context
  propagation.
- Generators, histograms, tracing and `taskset` on your own processes run unprivileged. Clock state,
  ASLR and CPU profiling of the server process: hardware/cpu.md.

## Capture

- Name the grade's load model first: peak throughput, latency at a fixed rate, or max rate under a
  latency budget. The yardstick must use the same model and rate.
- Measure latency open-loop at a fixed rate: find the ceiling closed-loop, then run at the grade's
  rate (or below the ceiling).
- Warm up: wrk2 calibrates for its first 10 s, and runs under 10-20 s are not useful. Discard >=10
  s, measure >=20-30 s.
- Record full histograms (wrk2 `--latency`, vegeta `hdrplot`/`json`, HdrHistogram), not averages.
- Pin generator and server to disjoint cores so the generator never steals server CPU.
- Validate every run: k6 `dropped_iterations` 0, achieved rate = requested, errors 0, Little's law
  holds (see Metrics). Discard a run that fails a gate; never average it in.
- Tracing under load: set head sampling and size the span queue before trusting trace-derived
  latency.

## Commands

- wrk2, fixed rate, full histogram: `wrk -t2 -c100 -d30s -R2000 --latency http://127.0.0.1:$PORT/`.
  - `-R`/`--rate`: total requests/s across all threads (default 1000), not per thread.
  - `-L`/`--latency`: corrected histogram, accurate to the 99.9999th percentile on long runs.
    `--u_latency` also prints the uncorrected one.
- Stock wrk, peak throughput: `wrk -t12 -c400 -d30s --latency http://127.0.0.1:$PORT/index.html`.
  `-c` is total connections (each thread gets connections/threads); `--timeout` records a timeout
  when no response arrives.
- vegeta: `echo "GET http://127.0.0.1:$PORT/" | vegeta attack -rate=2000/s -duration=30s > r.bin`,
  then `vegeta report r.bin` (`Latencies [min, mean, 50, 95, 99, max]`), `-type=json` (ns
  durations), `-type='hist[0,2ms,4ms,6ms]'`, `-type=hdrplot`.
  - `-rate`: requests per time unit (default 50/1s; bare number = per 1s). `-workers` (default 10)
    auto-scales to hold the rate; `-max-workers` caps it. `-duration=0` runs forever.
  - `-rate=0` with `-max-workers` is a fixed set of serial users: closed-loop.
  - `-keepalive` defaults to true, `-connections` (max idle per host) to 10000; `-keepalive=false`
    measures cold-connection cost.
- k6 open model (`k6 run script.js`):
  ```js
  export const options = { scenarios: { s: { executor: 'constant-arrival-rate',
    rate: 2000, timeUnit: '1s', duration: '30s', preAllocatedVUs: 200, maxVUs: 400 } } };
  ```
  - Required: `rate` (iterations per `timeUnit`), `duration`, `preAllocatedVUs`. `timeUnit` defaults
    to "1s"; `maxVUs` defaults to `preAllocatedVUs`. Iteration starts are spread fractionally across
    the period.
  - Size VUs by Little's law: rate x mean iteration duration, with headroom in `maxVUs`.
- In-process: record every request in an HdrHistogram. If the measuring thread itself can stall
  (GC), use `recordValueWithExpectedInterval(value, expectedIntervalBetweenValueSamples)`: a value
  above the interval also records synthetic values stepping down linearly by it.
- Tracing environment (OTel SDK):
  - `OTEL_TRACES_SAMPLER=parentbased_traceidratio OTEL_TRACES_SAMPLER_ARG=0.01` (probability 0..1,
    1.0 if unset; ARG ignored unless SAMPLER is set; default sampler `parentbased_always_on`).
  - Batch Span Processor: `OTEL_BSP_MAX_QUEUE_SIZE` (2048), `OTEL_BSP_MAX_EXPORT_BATCH_SIZE` (512,
    must be <= queue size), `OTEL_BSP_SCHEDULE_DELAY` (5000 ms).
  - `parentbased_*` samplers follow the incoming sampled flag, so one decision at the edge holds end
    to end. A generator can send
    `traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01`
    (version-trace_id-parent_id-flags; 32 and 16 hex, all-zero ids forbidden; `-01` = sampled).
- Pinning, inside your own cores: run the server and the generator on disjoint ones
  (`taskset -c 2,3 ./server`, `taskset -c 6,7 wrk ...`), one thread per core, the SMT siblings idle
  (pairs in `/sys/devices/system/cpu/cpuN/topology/thread_siblings_list`).
  - `taskset -p pid` reads affinity; `taskset --cpu-list 0-10:2` = CPUs 0,2,4,6,8,10.

## Metrics that matter

| Metric | Meaning | Healthy vs bad |
|---|---|---|
| Corrected p50/p90/p99/p99.9 (wrk2 `-L`, vegeta, HdrHistogram) | latency from scheduled send time; client queueing counts | flat and within budget; rising through the run = queue building |
| Corrected vs uncorrected (wrk2 `--u_latency`) | coordinated-omission error size | close = no stalls; corrected far above = server stalled, closed-loop hides it |
| Achieved vs requested rate | was the load delivered | equal = valid; lower = saturated, latencies not comparable |
| k6 `dropped_iterations` | iterations not started for lack of VUs or time | 0; non-zero = rate not delivered |
| k6 `http_req_duration` | sending + waiting + receiving; no DNS or connect | compare only at equal delivered rate |
| k6 `http_req_waiting` | time to first byte | dominant = server; small = transfer (`http_req_receiving`) dominates |
| k6 `http_req_blocked`/`_connecting`/`_tls_handshaking` | connection-slot wait, TCP connect, TLS | near 0 with reuse; high = churn or exhausted pool |
| k6 `http_req_failed` | failure rate (per `setResponseCallback`) | 0; a faster error is not a win |
| Little's law: rate x mean latency vs in-flight | L = λW, any stationary system; mean, not p50 | match; mismatch = harness artifact |
| Fan-out tail: 1 - (1 - p)^N | share of requests hitting >=1 slow leaf | 1% slow at 100-way = 63% slow requests; 0.01% at 2,000-way = ~18% |

- Never climb a mean. Tail at Scale Table 1 (p50/p95/p99): one leaf 1/5/10 ms, 95% of leaves
  12/32/70 ms, all leaves 40/87/140 ms. Waiting for the slowest 5% of leaves is half the p99.
- Interactive budget: responses within 100 ms feel fluid to users (Tail at Scale).

## Symptoms and levers

| Symptom | Likely cause | Lever |
|---|---|---|
| p99 high, server idle | client queueing: HTTP/2 stream limit or saturated generator | gRPC: channel per high-load area, or a pool with distinct channel args (identical args coalesce to one connection); `SETTINGS_MAX_CONCURRENT_STREAMS` >= 100; check `dropped_iterations` |
| Connect/TLS paid on most requests | no connection reuse | keepalive; reuse gRPC stubs and channels; nginx upstream keepalive (see Pitfalls) |
| Small RPCs: delay steps unrelated to load | Nagle x delayed ACKs | `TCP_NODELAY`; re-apply `TCP_QUICKACK`; uncork `TCP_CORK` explicitly |
| Periodic p99 spikes, not load | GC, log compaction, daemons, SSD GC (reads up to 100x slower under modest writes), power-state changes, power-limit throttling | match spike times to events; move or throttle the service's own maintenance; note host causes |
| Tail grows with fan-out width | one slow leaf gates the request | hedged or tied requests, latency-induced probation, micro-partitioning, selective replication of hot items |
| First request after idle slow | idle connection closed, new one starts cold | gRPC keepalive pings (`GRPC_ARG_KEEPALIVE_TIME_MS`); keep warm; TLS 1.3 resumption |
| Large responses slow on high-BDP path | HTTP/2 initial flow-control window 65,535 octets | raise stream and connection windows on server and proxy |
| All streams stall under packet loss | TCP head-of-line blocking in HTTP/2 | HTTP/3: QUIC streams progress independently |
| New handshake on client network change | TCP tied to the address | QUIC connection IDs, connection migration |
| gRPC streaming slow or unbalanced | streams not load-balanced once started; Python streaming much slower than unary | unary unless streaming gains substantially |
| C++/Java gRPC thread-bound | sync API, blocking stubs | C++ callback API; Java non-blocking stubs, bounded custom executors |
| Throughput tops out early, generator busy or erroring | ephemeral ports, slow socket recycling, per-request Lua work | more generator cores or hosts, lighter scripts, keepalive |
| Large run-to-run variance | DVFS/turbo, SMT co-tenants, ASLR, shared cores | pinning above; interleaved CRN A/B |

- Hedged request: send to a second replica only after the first exceeds the expected p95 (caps added
  load near 5%). BigTable: hedging after 10 ms cut p99.9 from 1,800 to 74 ms for 2% more requests.
- Tied request: enqueue on two servers, each tagged with the other; the first to start cancels the
  twin. Delay the second enqueue by 2x the mean network delay (<=1 ms in a datacenter). BigTable:
  median -16%, p99.9 nearly -40%, redundant-read disk overhead <1%.
- Micro-partitioning: ~20 partitions per machine sheds load in ~5% steps, 20x faster than a 1:1
  mapping.
- Latency-induced probation: exclude a slow machine, keep sending shadow requests, re-add it on
  recovery.
- Large fan-outs: canary requests to 1-2 leaves before the full fan-out; accept "good-enough"
  results.
- TLS 1.3 and QUIC handshakes are 1-RTT. 0-RTT (needs prior communication or configuration) saves a
  round trip, but only for idempotent requests.

## Target and yardstick

- Target: the request class, span or phase dominating the graded number. Split it with k6 timing
  components (blocked/connecting/TLS vs waiting vs receiving), the span tree by duration and status
  Error, and a CPU profile of the server (hardware/cpu.md).
- Yardstick: the grade's percentile (usually corrected p99) at a fixed open-loop rate, from a full
  histogram, after >=10 s warmup and >=20-30 s measurement, with the Capture gates on every run.
  - Generator and server on disjoint pinned cores. On isolated cores at a fixed frequency (the
    machine owner's setup), LLVM reports <0.1% variation on CPU-bound runs (`perf stat -r 10` gives
    mean +- stddev).
  - Interleave A and B with common random numbers: same request sequence, payload sizes and arrival
    schedule. Check that paired differences really have lower variance than unpaired ones.
- Sub-millisecond effects: wrk2 resolves only +/- ~1 ms. Time the handler in-process with
  HdrHistogram, or count something deterministic (connections opened, handshakes, spans or upstream
  calls per request).
- Mapping to the real grade:
  - Latency at a fixed rate: use that rate and that percentile.
  - Max throughput under a budget: step the open-loop rate; report the highest rate where the graded
    percentile stays in budget and every gate passes.
  - Peak throughput only: closed-loop is acceptable if the generator is not the bottleneck.
- When yardstick and real grade disagree, check the load model (open vs closed), the delivered rate
  and the warmup before suspecting the change.

## Pitfalls

- Coordinated omission: closed-loop tools (stock wrk, k6 closed-model executors, vegeta `-rate=0`
  with `-max-workers`) send the next request only after the last response. Slow periods are
  under-sampled and the arrival rate tapers off under stress, so percentiles look best exactly when
  the system is worst.
- Never apply `recordValueWithExpectedInterval` to data from a tool that already corrects (wrk2).
- k6 arrival-rate executors: no `sleep()` at iteration end; it only burns VUs and drops iterations.
- k6 `http_req_duration` excludes DNS and connect, so a connection-setup regression is invisible
  there; read `http_req_connecting` and `http_req_tls_handshaking`.
- OTel: load-test traffic overflows the 2048-span queue, which drops spans and biases trace latency.
  Head sampling cannot guarantee keeping every error trace; tail sampling can, but is stateful and
  storage-hungry. Consider sampling at about 1000 or more traces/s.
- nginx before 1.29.7 without upstream `keepalive N;` plus `proxy_http_version 1.1;` and
  `proxy_set_header Connection "";` opens a new upstream TCP connection per request. Since 1.29.7
  the default is `keepalive 32 local;` (`local` = cached connections per location), HTTP/1.1
  upstream and no Connection header. `proxy_http_version 2` (1.29.4+, needs ngx_http_v2_module) also
  works. Check the version first.
- nginx upstream defaults: `keepalive_requests 1000` (100 before 1.19.10), `keepalive_time 1h`,
  `keepalive_timeout 60s`. `keepalive` caps idle cached connections per worker process; size it
  rather than holding unlimited idle connections, which consume server resources.
- `TCP_CORK` has a 200 ms ceiling, then sends anyway, so forgetting to uncork adds latency.
  `TCP_QUICKACK` is not permanent. `TCP_QUICKACK`, `TCP_CORK` and `TCP_DEFER_ACCEPT` are Linux-only.
- HTTP/1.1 pipelining is off by default and superseded by HTTP/2 multiplexing; domain sharding is
  deprecated. Load-test with parallel HTTP/1.1 connections or multiplexed HTTP/2 or HTTP/3.
- Do not rely on HTTP/2 priorities: RFC 9113 deprecates the RFC 7540 scheme.
- HTTP/3 is advertised via `Alt-Svc` (e.g. `Alt-Svc: h3=":50781"`); confirm the client negotiated h3
  before crediting a result.
- TLS 1.3 early data is not forward secret, and neither it nor QUIC 0-RTT protects against replay. A
  gain that needs 0-RTT on a non-idempotent endpoint is not shippable.
- `taskset` success only means the thread will not run outside the mask; it does not reserve the
  cores. Exclusive cores (`cset shield`, isolcpus) are the machine owner's setup.
- Hedged and tied requests add load; measure them at the real arrival rate, not on an idle system.

## Sources

- wrk2: https://github.com/giltene/wrk2
- vegeta: https://github.com/tsenart/vegeta
- k6 open vs closed models:
  https://grafana.com/docs/k6/latest/using-k6/scenarios/concepts/open-vs-closed/
- k6 built-in metrics: https://grafana.com/docs/k6/latest/using-k6/metrics/reference/
- HdrHistogram: https://github.com/HdrHistogram/HdrHistogram
- Dean and Barroso, The Tail at Scale, CACM 2013:
  https://www.barroso.org/publications/TheTailAtScale.pdf
- OpenTelemetry SDK environment variables:
  https://opentelemetry.io/docs/specs/otel/configuration/sdk-environment-variables/
- nginx upstream module: https://nginx.org/en/docs/http/ngx_http_upstream_module.html
- gRPC performance best practices: https://grpc.io/docs/guides/performance/
