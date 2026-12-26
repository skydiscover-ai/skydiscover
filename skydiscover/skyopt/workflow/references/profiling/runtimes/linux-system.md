---
name: linux-system
description: >-
  Linux kernel and OS profiling: PSI stalls, cgroup v2 limits, perf and BCC/bpftrace tracing,
  scheduler, block I/O, NUMA, THP, cpufreq and allocators. Read when a grade runs on a Linux host or
  in a container and the bottleneck may sit outside the process: throttling, reclaim, I/O stalls,
  placement, noise.
---
# Linux system profiling

Kernel-side stalls, cgroup v2 limits, scheduling, memory, block I/O, NUMA and allocators beneath the
language runtime; hardware-counter work lives in hardware/cpu.md.

## Tools and access

- `kernel.perf_event_paranoid` levels: hardware/cpu.md. Too high shows as user-only samples or a
  failing `perf record -a`. Ubuntu kernels may report 4, where even unprivileged per-process
  `perf stat -e task-clock -- true` fails: use root or CAP_PERFMON.
- BCC and bpftrace need root, or CAP_BPF plus CAP_PERFMON; EPERM: check
  `kernel.unprivileged_bpf_disabled` (0 allows). Docker's default seccomp blocks `bpf` and
  `perf_event_open` without those caps (`--cap-add PERFMON`, `--cap-add BPF`, or
  `--security-opt seccomp=unconfined`); perf_event_paranoid still applies inside.
- BCC tools compile at runtime and need linux-headers-$(uname -r) or CONFIG_IKHEADERS=y.
  Ubuntu/Debian ship them as bpfcc-tools with a -bpfcc suffix (opensnoop-bpfcc); others install to
  /usr/share/bcc/tools. libbpf-tools (CO-RE builds) need no headers but need kernel BTF
  (/sys/kernel/btf/vmlinux).
- bpftrace: write `args.field`, not `args->field`.
- perf flags differ by version (`record --off-cpu`, `trace --summary-mode`, `sched stats`): check
  `perf <cmd> -h` first.
- perf buffer budget: `kernel.perf_event_mlock_kb` per user per CPU, on top of RLIMIT_MEMLOCK and
  shared by all of one user's sessions; a second session can fail: split with `--mmap-pages`. perf
  record needs about (events x monitored CPUs) file descriptors: check `ulimit -n`.
- `kernel.perf_event_max_stack` (default 127) caps callchain depth: flame graphs cut off on deep JVM
  or Python stacks need `--call-graph fp,N` per session.
- Own cgroup in a container: take the /proc/self/cgroup line `0::$PATH` (often `0::/` under a cgroup
  namespace) and read /sys/fs/cgroup$PATH. Every v2 cgroup has cpu.pressure, memory.pressure and
  io.pressure (same format as /proc/pressure), plus irq.pressure.

## Capture

- Read the limits before trusting any number: `cpu.max` (`$MAX $PERIOD` in microseconds, default
  `max 100000`), `io.max` (`$MAJ:$MIN rbps= wbps= riops= wiops=`; a cap makes the disk look slow),
  `memory.max`, `memory.high`, and `cpuset.cpus.effective` (granted, versus requested
  `cpuset.cpus`).
- First pass: `vmstat -w -y 1`, `iostat -dxyz 1`, `pidstat -u -w -d -t -p PID 1` (-d adds iodelay);
  -y skips the since-boot first report (older vmstat rejects it: drop line 1 yourself).
  `sar -q ALL 1` adds PSI and run queue, `sar -B 1` paging (pgscank/s, pgscand/s, majflt/s); without
  an interval sar reads the stored daily file, not live counters.
- Diff cumulative counters across the run, not averages: `total` stall microseconds on the `some`
  and `full` lines of /proc/pressure/{cpu,memory,io}; cpu.stat nr_periods, nr_throttled,
  throttled_usec, nr_bursts, burst_usec; memory.events low/high/max/oom/oom_kill; /proc/vmstat
  thp_fault_alloc, thp_fault_fallback, thp_collapse_alloc; numastat. PSI avg10/avg60/avg300 are too
  coarse for short runs.
- Per-run peak memory: memory.peak; writing any non-empty string resets it to current usage for
  later reads through the same fd.
- PSI triggers for long runs: open the pressure file O_RDWR|O_NONBLOCK, write
  `<some|full> <stall_us> <window_us>`, then poll() for POLLPRI (`some 150000 1000000` on
  /proc/pressure/memory fires on 150 ms of partial stall within 1 s). Window 500 ms to 10 s
  (unprivileged: a multiple of 2 s); one trigger per fd; per-cgroup pressure files accept the same.
- Say cold or warm cache for every number. Cold cache: copy the input into `scratch/` and drop its
  pages with `dd if=<copy> iflag=nocache count=0`. Never `/proc/sys/vm/drop_caches` or
  `memory.reclaim`: they evict every process's cache on the host or in the cgroup.
- Read the box before timing: boost (`/sys/devices/system/cpu/cpufreq/boost`, or intel_pstate's
  `no_turbo`), scaling_governor, and `kernel.numa_balancing` (its hinting faults and page migrations
  add run-to-run variance).

## Commands

- Pin CPUs: `taskset -c 0-3 cmd` to launch; `taskset -a -pc <list> <pid>` for a running process
  (without -a only that TID moves). Pin by node: `numactl -N 0 -m 0 ./bench` (`-m` fails when the
  nodes run out, `-p` falls back, `-i` interleaves pages); `numactl -H` shows nodes and distances.
- Syscall summary, cheaper than strace: `perf trace -s -p PID -- sleep 10` or `perf trace -s -- cmd`
  (calls, errors, total/min/avg/max ms per thread and syscall); `--duration N.M` slow calls only,
  `--failure` failed calls only, `--pf=maj|min|all` page faults, `--errno-summary`.
- Scheduler latency: `perf sched record -- sleep 1; perf sched timehist` lists wait time, sch delay
  (runnable until running) and run time per event (-s summary, -w wakeups, -M migrations);
  `perf sched latency` gives average and max delay per task. `perf sched stats record|report|diff`
  needs kernel.sched_schedstats on.
- On- plus off-CPU in one file: `perf record --off-cpu` emits BPF `offcpu-time` samples whose period
  is nanoseconds slept; --off-cpu-thresh (default 500 ms) sets which stretches become direct
  samples; user stacks use frame pointers only.
- On-CPU stacks aggregated in kernel: BCC `profile -F 99 -f 30 > out.folded` (default 49 Hz; -p
  PIDs, -U/-K user or kernel stacks only). Unlike `perf record -F 99 -a` it writes no per-sample
  data. "WARNING: N stack traces could not be displayed": raise --stack-storage-size (default
  16384).
- Off-CPU by stack: BCC `offcputime -df -p PID 30 > out.stacks`, then
  `./flamegraph.pl --color=io --countname=us < out.stacks > out.svg`; `-m 1000` keeps blocks over 1
  ms (default min 1 us) and cuts overhead.
- Run-queue wait: BCC `runqlat -mT 1 10` (-P per PID, --pidnss one histogram per PID namespace).
- Block I/O latency: BCC `biolatency -mT 1` times issue to completion (the device); -Q adds OS queue
  time (what a synchronous app feels); -D per disk. Per I/O: `biosnoop` (-Q queue time, -P
  sequential or random).
- Filesystem latency: BCC `ext4slower 1` traces ext4 reads, writes, opens and fsyncs over 1 ms
  (default 10; 0 traces all), timing the VFS call, closer to what the app sees than block-level
  tools.
- Connection churn: BCC `tcplife` prints one line per closed TCP session (TX_KB, RX_KB, lifetime
  MS); many short sessions to one remote port suggest missing connection pooling
  (runtimes/services.md).
- Subprocess churn: BCC `execsnoop` traces execve() (-x include failed); it finds shell-outs in
  timed loops.
- bpftrace one-liners (`bpftrace -e '<prog>'`; 99 Hz, not 100, keeps sampling out of lockstep):
  - syscalls by process: `tracepoint:raw_syscalls:sys_enter { @[comm] = count(); }`
  - on-CPU kernel stacks: `profile:hz:99 { @[kstack] = count(); }` (`ustack` for user stacks)
  - off-CPU stacks (fires as a thread leaves the CPU):
    `tracepoint:sched:sched_switch { @[kstack] = count(); }`
  - block I/O sizes: `tracepoint:block:block_rq_issue { @ = hist(args.bytes); }`
  - function latency: `kprobe:vfs_read { @start[tid] = nsecs; } kretprobe:vfs_read /@start[tid]/
    { @ns[comm] = hist(nsecs - @start[tid]); delete(@start, tid); }`
- Allocator switch without a rebuild: glibc
  `GLIBC_TUNABLES=glibc.malloc.arena_max=2:glibc.malloc.tcache_count=0`
  (`/lib64/ld-linux-x86-64.so.2 --list-tunables` lists each with min and max); jemalloc
  `MALLOC_CONF='background_thread:true,metadata_thp:auto,abort_conf:true'`; mimalloc
  `LD_PRELOAD=/usr/lib/libmimalloc.so` (MIMALLOC_VERBOSE=1 confirms the override,
  MIMALLOC_SHOW_STATS=1 prints stats at exit; static override: link mimalloc.o as the first object).

## Metrics that matter

| Metric | Meaning | Healthy / bad |
|---|---|---|
| PSI `some` | share of time >=1 task stalled on the resource | ~0; rising `total` diff = contention |
| PSI `full` | share of time all non-idle tasks stalled | sustained = bad; system-wide CPU `full` is always 0 |
| cpu.stat nr_throttled, throttled_usec | throttling by this cgroup's own cpu.max | 0; rising = hidden p99 spikes |
| memory.events high / max | reclaim throttles over memory.high / hits on memory.max | 0; rising explains a slowdown |
| memory.stat workingset_refault_file | refaults of evicted file pages | ~0; high = working set does not fit |
| vmstat r | runnable tasks | <= CPU count; above = CPU saturation |
| vmstat st | CPU stolen by the hypervisor | 0; else noisy neighbors distort the run |
| vmstat si/so | swap in/out per second | 0 during a benchmark |
| sar -B pgscand/s | direct reclaim scans; the process stalls | 0 (pgscank/s is background kswapd) |
| runqlat tail | time runnable tasks wait for a CPU | sub-ms; multi-ms = saturation or throttling |
| iostat r_await / w_await | per-I/O queue + service time, ms | near device latency; grows with aqu-sz = queueing |
| iostat %util | time the device had I/O in flight | NOT saturation on NVMe/SSD/RAID |
| pidstat cswch/s | voluntary switches (blocked) | high = blocking; go off-CPU |
| pidstat nvcswch/s | involuntary switches (slice used up) | high with %wait = CPU contention |
| numastat other_node | pages placed here for a task on another node | ~0; rising = remote access |
| /proc/vmstat thp_fault_fallback | THP fault fell back to small pages | ~0 when THP is expected |

## Symptoms and levers

- p99 spikes in a container -> cpu.max quota throttling: diff cpu.stat nr_throttled and
  throttled_usec across the run and note it (the quota, cpu.max.burst and cpu.weight are the machine
  owner's). These count only this cgroup's own limit; cpu.stat.local throttled_usec adds throttling
  inherited from ancestors.
- Whole run slows while memory.events `high` rises -> direct reclaim over memory.high: memory.peak
  shows the real need; cut it, or note the limit. memory.high never calls the OOM killer; memory.max
  does.
- High workingset_refault_file -> working set over the limit. Page cache is charged to the cgroup
  that first read it and does not move with the process: shrink the working set, or note the limit.
- Disk slow only inside a container -> io.max cap: read io.max first; io.pressure shows the stall.
- Unreproducible single-thread results -> boost depends on package-wide load: interleave A/B runs;
  intel_pstate active mode offers only performance and powersave.
- Variance on multi-socket boxes -> NUMA auto-balancing plus first-touch placement: pin with numactl
  -N/-m; note kernel.numa_balancing and vm.zone_reclaim_mode.
- A big array sits on one node -> default policy allocates locally at first touch and is inherited
  across fork() and exec(): initialize buffers in the worker threads that use them, check
  /proc/<pid>/numa_maps, and use `numactl --interleave` for bandwidth-bound shared data.
- Latency spikes at page-fault time -> THP defrag=always stalls the faulting thread in reclaim and
  compaction: opt the process out (`prctl(PR_SET_THP_DISABLE)`), and note the host's
  /sys/kernel/mm/transparent_hugepage/defrag (defer, defer+madvise or madvise stall less).
- Want THP but counters stay flat -> check transparent_hugepage/enabled (always|madvise|never) and
  per-size hugepages-<size>kB/enabled (always|madvise|never|inherit). Verify with AnonHugePages in
  /proc/meminfo (PMD-sized only), FilePmdMapped for file THP, and the thp_* diffs.
- Writes fast at first, then stall -> dirty pages hit vm.dirty_ratio and the writer must do its own
  writeback (background flushing starts at vm.dirty_background_ratio): put an fsync in the measured
  path or run to steady state.
- High cswch/s with idle CPUs -> the workload blocks on locks, I/O or waits: offcputime flame graph.
  The blocked stack often does not show why; the waker's stack does (wakeuptime, offwaketime).
- High nvcswch/s plus %wait -> CPU contention: runqlat, cpu.pressure, then pin or shed threads.
- Many-threaded service slow in malloc -> arena lock contention: raise glibc.malloc.arena_max toward
  the thread count (fewer arenas use less memory) or LD_PRELOAD another allocator. The default cap
  varies by glibc release: check `ldd --version`.
- Repeated mmap/munmap or heap trims on large churning allocations -> glibc adapts mmap_threshold
  (default 131072 bytes) and trim_threshold (128 KiB) unless set, and setting one makes it static:
  pin both via GLIBC_TUNABLES. tcache_count is 16 per size class (0 disables tcache).
- Allocator-bound with THP in madvise mode -> glibc.malloc.hugetlb=1 madvises malloc memory
  MADV_HUGEPAGE; hugetlb=2 uses MAP_HUGETLB with reserved hugetlbfs pages. glibc.malloc.tcache_max
  adds a large-block tcache.
- Trying jemalloc -> TUNING.md recipes (expect a few percent):
  - CPU-first: `background_thread:true,metadata_thp:auto,dirty_decay_ms:30000,muzzy_decay_ms:30000`
  - memory-first: `background_thread:true,tcache_max:4096,dirty_decay_ms:5000,muzzy_decay_ms:5000`,
    plus fewer arenas (for example one per CPU)
  - low resource use: `narenas:1,tcache_max:1024,dirty_decay_ms:1000,muzzy_decay_ms:0`
  - rare-allocation minimum: `narenas:1,tcache:false,dirty_decay_ms:0,muzzy_decay_ms:0`
  - percpu_arena:percpu when threads rarely migrate; fewer narenas when allocator parallelism is
    low.
- jemalloc defaults: narenas 4 x CPUs, dirty_decay_ms 10 s, muzzy_decay_ms 0, background_thread off
  (on moves purging off app threads and improves tail latency). Heap profiling needs an
  --enable-prof build plus prof:true; read the jeprof.*.heap dumps with jeprof.
- Trying mimalloc -> MIMALLOC_PURGE_DELAY=N ms (default 1000; 0 immediate and slower, -1 never),
  MIMALLOC_ALLOW_THP (default 2 on Linux, which also sets a 2 MiB minimum purge so huge pages are
  not split), MIMALLOC_ALLOW_LARGE_OS_PAGES=1 (2 or 4 MiB) or MIMALLOC_RESERVE_HUGE_OS_PAGES=N (N 1
  GiB pages at startup; preferred; never both), MIMALLOC_USE_NUMA_NODES=N.
- Trying Google TCMalloc (not gperftools tcmalloc) -> per-CPU caches via rseq. MallocExtension:
  SetMaxPerCpuCacheSize (per CPU, so the total can be much larger), ReleaseCpuMemory,
  ProcessBackgroundActions; aggressive release breaks up hugepages and adds TLB misses. It is built
  and tested with THP enabled=always, defrag=defer+madvise, khugepaged/max_ptes_none=0 and
  vm.overcommit_memory=1.

## Target and yardstick

- Climb the counter diffs from Capture, not averages. Near-zero stall totals mean the yardstick
  tracks the grade; rising totals mean it measures contention, not your code.
- For syscall-heavy targets, `perf trace -s` summaries and `perf sched timehist` sch delay are
  low-noise per-thread signals that map to end-to-end latency once throttling and stalls are ruled
  out.
- Keep tracing off grade runs: off-CPU tracing cost scales with the context-switch rate (at 102k
  cswch/s, perf tracing every sched event cut throughput 9%; in-kernel eBPF aggregation 6%). Prefer
  offcputime-style aggregation, raise -m, test on a throwaway run. Sampling is cheap: BCC profile at
  49 Hz across all CPUs is negligible.

## Pitfalls

- scaling_cur_freq is usually the last P-state requested, not the real clock; read the real clock
  from cpuinfo_cur_freq (or cpuinfo_avg_freq where supported), both under
  /sys/devices/system/cpu/cpufreq/policyX/.
- Load average counts both R-state and D-state tasks: a high load can be I/O, not CPU.
- Off-CPU time includes run-queue latency when CPUs saturate, and involuntary-switch stacks look
  meaningless; `offcputime --state 2` (TASK_UNINTERRUPTIBLE) or `--state 1` (TASK_INTERRUPTIBLE)
  shows only real blocking.
- `[unknown]` frames mean no frame pointers: rebuild with -fno-omit-frame-pointer, Java with
  -XX:+PreserveFramePointer; JIT runtimes need /tmp/perf-PID.map (runtimes/jvm.md,
  runtimes/python.md, runtimes/nodejs.md). Get `perf record -F 49 -a -g -- sleep 1; perf script`
  working first.
- execsnoop misses workers that fork() without exec(). biosnoop's PID/COMM is whoever was on-CPU at
  issue, so writeback shows as kworker or a filesystem thread.
- THP `never` in every sysfs control does NOT fully disable THP: madvise(MADV_COLLAPSE) ignores it.
  prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) opts a process out fully.
- Read memory.stat by key, not position; `file` includes tmpfs and shm. memory.events is
  hierarchical; memory.events.local holds only this cgroup's own events.
- glibc tunables are not a stable ABI: verify on the target glibc.
- jemalloc ignores unknown MALLOC_CONF options by default (prints `<jemalloc>: Invalid conf pair` to
  stderr, often lost): set abort_conf:true; confirm_conf:true prints the effective options at
  startup.
- SIGPROF-based profilers interrupt TCMalloc's rseq fast paths and skew results; prefer perf when a
  per-CPU-cache allocator is loaded.
- After fork, mimalloc large or huge pages copy whole on first write (memory grows in 2 MiB or 1 GiB
  steps). Valgrind with mimalloc needs `--soname-synonyms=somalloc=*mimalloc*`.
- numastat prints pages by default but MB once any option is given (`numastat -c -z -m -n` for a
  compact view).

## Sources

- PSI docs: https://docs.kernel.org/accounting/psi.html
- Linux admin-guide (cgroup-v2, cpufreq, THP, NUMA policy, sysctl, perf-security):
  https://github.com/torvalds/linux/tree/master/Documentation/admin-guide
- perf docs: https://github.com/torvalds/linux/tree/master/tools/perf/Documentation
- BCC tools: https://github.com/iovisor/bcc
- bpftrace: https://github.com/bpftrace/bpftrace
- Brendan Gregg, Off-CPU Analysis: https://www.brendangregg.com/offcpuanalysis.html
- glibc tunables: https://sourceware.org/glibc/manual/latest/html_node/Tunables.html
- jemalloc TUNING.md: https://raw.githubusercontent.com/jemalloc/jemalloc/dev/TUNING.md
- mimalloc: https://github.com/microsoft/mimalloc
- google/tcmalloc tuning: https://raw.githubusercontent.com/google/tcmalloc/master/docs/tuning.md
