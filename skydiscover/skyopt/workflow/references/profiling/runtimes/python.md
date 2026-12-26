---
name: python
description: >-
  CPython and PyPy profiling: deterministic, sampling, line, memory and mixed native profilers,
  timeit and pyperf yardsticks, GIL and free-threading levers. Read when graded time is spent in
  Python code.
---
# Python profiling

CPython 3.10-3.15 (PyPy where noted). Native code under the interpreter is hardware/cpu.md; GPU work
launched from Python is hardware/nvidia-gpu.md, hardware/amd-gpu.md or hardware/tpu.md; servers are
runtimes/services.md.

## Tools and access

- Stdlib, always present: `cProfile` + `pstats` (deterministic), `tracemalloc` (memory), `timeit`,
  `sys.monitoring` (3.12+ event hooks), and on 3.15+ the Tachyon sampler
  `python -m profiling.sampling`.
- Use cProfile (a C extension), never the pure-Python `profile` module.
- Third-party tools depend on the install and there is no network: check
  `python -m pip show py-spy scalene memray line_profiler pyperf` and `which py-spy austin`, else
  use stdlib. py-spy and Austin sample a process without code changes; Scalene is a sampling line
  profiler that splits CPU time into Python, native and system plus per-line memory, copy volume and
  NVIDIA GPU time; Memray traces allocations with exact stacks, extensions included; line_profiler
  times chosen functions per line; pyperf runs multi-process benchmarks with statistics.
- Privilege: in-process tools and launching under a sampler (`py-spy record -- python prog.py`,
  `austin -o p.mojo python prog.py`) need none. Attaching to a PID does: py-spy usually needs root;
  Austin needs CAP_SYS_PTRACE; Tachyon needs root, CAP_SYS_PTRACE or a relaxed
  `/proc/sys/kernel/yama/ptrace_scope` (containers: Docker `--cap-add SYS_PTRACE`, Kubernetes
  SYS_PTRACE in `securityContext`). Without them, launch under the sampler instead. `perf` counters:
  hardware/cpu.md.

## Capture

- Record the runtime first: `python -VV` (exact patch; says "free-threading build" when it is one),
  `sys._is_gil_enabled()` after all imports, and perf readiness with
  `python -m sysconfig | grep -E 'HAVE_PERF_TRAMPOLINE|no-omit-frame-pointer'`.
- Profile on the interpreter build and patch the grade uses; GC behavior differs even between
  patches.
- Pick the tool by the question:
  - Exact call counts and call trees: cProfile.
  - Time shares, hot paths of tiny functions, live processes: a sampler (py-spy, Austin, Tachyon).
  - Which line inside a known-hot function: line_profiler; whether that line burns Python or native
    time: Scalene.
  - Allocation stacks, peaks, leaks: Memray (exact stacks) or tracemalloc (stdlib).
  - Python names inside native stacks: perf with `-X perf` (3.12+), `py-spy --native`,
    `memray run --native`, Scalene.
  - Hung process: `py-spy dump --pid PID` (one snapshot of every thread's stack).
- Drive the graded entry point with graded inputs; for a package use `-m module` (cProfile, Tachyon
  and Memray accept it).
- Exclude warm-up from anything timed: Numba compiles on the first call (0.33 s, then 6.7 µs per
  call); PyPy's JIT warms up slowly, so PyPy runs should last a few seconds.
- Write profiles to files (`-o`) and read them offline.
- Before timing: pin with `taskset -c <cpus>` and read the host's state with
  `python -m pyperf system show`.

## Commands

- cProfile: `python -m cProfile -s tottime script.py` (`-s` takes any `sort_stats()` key and is
  ignored with `-o`); save with `python -m cProfile -o prof.out script.py` or
  `python -m cProfile -o prof.out -m pkg.mod`.
- cProfile in code: `with cProfile.Profile() as pr: work()` then `pr.dump_stats('prof.out')`;
  `pr.enable()` / `pr.disable()` around a region; `pr.runcall(fn, *args)`.
- pstats: `python -c "import pstats;
  pstats.Stats('prof.out').strip_dirs().sort_stats('tottime').print_stats(25)"`.
  `print_callers('fn')` shows who calls it, `print_callees('fn')` what it calls. `sort_stats(*keys)`
  takes several keys, later ones break ties: `tottime`, `cumulative`, `ncalls`, `pcalls`, `name`,
  `file`, `line`.
- Tachyon (3.15+): `python -m profiling.sampling run --flamegraph -o prof.html script.py`;
  `run -m pkg.mod args`; `attach --flamegraph -d 30 -o prof.html PID`; `attach --live PID`;
  `dump PID`. Rate `-r 20khz` (default 1 kHz), `-d SECONDS`, `-a` all threads. `--mode wall`
  (default), `cpu`, `gil` (GIL-holding time) or `exception`. Outputs: `--pstats` (with `-o`),
  `--collapsed`, `--flamegraph`, `--gecko`, `--heatmap` (line-level HTML), `--live`. `--async-aware`
  rebuilds task-based async stacks; `--opcodes` adds bytecode with specialization info.
- py-spy: `py-spy record -o prof.svg -- python script.py` or `py-spy record -o prof.svg --pid PID`;
  `py-spy top --pid PID` (live, shows %GIL); `py-spy dump --pid PID --locals`. Defaults
  `--rate 100`, `--format flamegraph` (also `speedscope`, `raw`). `--native` C/C++/Cython frames,
  `--idle` idle threads, `--gil` only GIL-holding threads, `--subprocesses` child processes,
  `--nonblocking` do not pause the target, `-F` aggregate by function.
- Austin: `austin -o prof.mojo python script.py`; attach with `-p PID` (`-Cp PID` adds children);
  `-i` interval in µs (default 100), `-m` memory, `-g` GC state. Convert with austin-python:
  `mojo2austin` (collapsed stacks), `austin2speedscope`, `austin2pprof`.
- line_profiler: `from line_profiler import profile`, put `@profile` on the hot function, run
  `LINE_PROFILE=1 python script.py` (without the variable the decorator is a no-op). Legacy:
  `kernprof -lv script.py` writes `script.py.lprof`; view with
  `python -m line_profiler script.py.lprof`.
- Scalene: `scalene run prog.py --- --arg1 --arg2` writes `scalene-profile.json`; view with
  `scalene view --cli` (or `--html`, `-r` reduced). Flags: `--cpu-only` (faster), `--gpu`,
  `--memory`, `--profile-only PATH`, `--profile-exclude PATH`, `--use-virtual-time` (CPU time only),
  `--no-async`; a bare `@profile` (no import) targets functions. Report thresholds:
  `--cpu-percent-threshold` 1%, `--malloc-threshold` 100 allocations.
- Memray: `memray run -o out.bin script.py` (`-m pkg.mod` works);
  `memray flamegraph|table|stats|summary out.bin`; `--native` shows allocation stacks inside numpy,
  pandas and other extensions; `memray attach PID` for a live process; in code
  `with memray.Tracker('out.bin'):`; tests: `pytest --memray` with
  `@pytest.mark.limit_memory('24 MB')` as a per-test budget.
- tracemalloc: `python -X tracemalloc=25 script.py` or `PYTHONTRACEMALLOC=25` (also catches
  import-time allocations), or `tracemalloc.start(25)`; the default keeps 1 frame per allocation.
  Leaks: `s2.compare_to(s1, 'lineno')` gives `size_diff` and `count_diff`;
  `snapshot.statistics('lineno')` gives `size` and `count`; drop noise with
  `snapshot.filter_traces([tracemalloc.Filter(False, '<frozen importlib._bootstrap>')])`. Region
  peak: `tracemalloc.reset_peak()`, run the region, then `tracemalloc.get_traced_memory()` gives
  (current, peak).
- perf with Python names (Linux, 3.12+):
  `perf record -F 9999 -g -o perf.data python -X perf script.py`, then
  `perf report -g -i perf.data`. Also enabled by `PYTHONPERFSUPPORT=1` or
  `sys.activate_stack_trampoline('perf')`.
  - Build without frame pointers (the `PYTHON_PERF_JIT_SUPPORT` env var also enables this mode):
    `perf record -F 9999 -g -k 1 --call-graph dwarf -o perf.data python -X perf_jit script.py`;
    `perf inject -i perf.data --jit --output perf.jit.data`; `perf report -g -i perf.jit.data`.
- sys.monitoring (3.12+): a cheap custom counter, no overhead while no events are active. With
  `M = sys.monitoring`: `M.use_tool_id(M.PROFILER_ID, 'name')` claims an id (0-5; ValueError if
  taken); `M.register_callback(tool_id, M.events.PY_START, fn)`, then
  `M.set_events(tool_id, M.events.PY_START)` globally or `M.set_local_events(tool_id, code, ...)`
  for one code object. A callback that returns `M.DISABLE` switches that event off at that location;
  `M.restart_events()` re-enables everything.
- timeit: `python -m timeit -s 'SETUP' 'STMT'`; `-n` loops (calibrated until 0.2 s if omitted), `-r`
  repeats (default 5), `-p` process time instead of `perf_counter`, `-v` raw results. In code
  `timeit.Timer(stmt, setup).autorange()`.
- pyperf: `python3 -m pyperf timeit -s 'SETUP' -o base.json 'STMT'`;
  `python3 -m pyperf compare_to base.json new.json` (tests significance);
  `python3 -m pyperf stats base.json`; `python3 -m pyperf check base.json` (flags unstable results).
  `--track-memory` measures peak memory with less overhead than `--tracemalloc`.
  - `python3 -m pyperf system show` reports governor, Turbo, isolated CPUs and irqbalance; `tune`
    and `reset` change them host-wide. Workers pin to isolated CPUs automatically (`--affinity`
    overrides).
- Cython: `cython -a module.pyx` writes an HTML annotation; white lines are pure C, yellow lines
  call the Python C-API (darker means more calls).

## Metrics that matter

| Metric | Meaning | Healthy vs bad |
|---|---|---|
| `tottime` (cProfile) | time in the body, sub-calls excluded | spread out or in builtins = fine; one Python function with a big share = target |
| `cumtime` | time including sub-calls (recursion-safe) | high cumtime, low tottime = a dispatcher: look at its callees |
| `ncalls` | exact call count | millions of calls to a tiny function = call overhead and cProfile skew |
| `percall` (two columns) | tottime/ncalls; cumtime/primitive calls | 3 decimals, so sub-ms shows 0.000: divide yourself |
| self vs total samples | on top of the stack vs anywhere on it | trust over cProfile for hot tiny functions |
| `%GIL` (py-spy top) | current GIL usage | one thread holds it while others want to run = threads serialized |
| Tachyon wall / cpu / gil | elapsed, CPU-only, GIL-holding time | wall >> cpu = waiting (I/O, locks, sleep); cpu >> gil = work outside the GIL |
| Scalene Python / native / system % | where each line's CPU time goes | Python-heavy hot line = removable interpreter work; native = library time |
| Scalene copy volume | bytes copied per line | large on a hot line = inadvertent copies |
| line_profiler Hits / Per Hit / % Time | per-line count, cost, share | % is of the function, not the program; timer unit in the header varies |
| tracemalloc (current, peak); `size_diff`, `count_diff` | traced bytes now and at peak; growth between snapshots | growth across identical iterations = leak |
| Memray total / own / allocations | with callees, own, allocation count | high count on a hot path = churn; growing own memory = leak candidate |
| timeit best of N; pyperf mean +- std | minimum per-loop time; spread across worker processes | `pyperf check` warnings or a non-significant `compare_to` = no trustworthy delta |

## Symptoms and levers

| Symptom | Likely cause | Lever |
|---|---|---|
| Hot Python loop over elements; Scalene Python % high | interpreter cost per element | vectorize with NumPy (the loop runs in pre-compiled C); builtins, `map`, comprehensions |
| Huge ncalls on attribute or global lookups in a loop | lookup and call overhead | bind to locals before the loop (`append = out.append`); move the loop into a function |
| Numeric loop that will not vectorize | interpreter overhead | Numba `@njit` (`parallel=True` with `prange`, `fastmath=True`); Cython `cdef` types; mypyc on annotated code |
| String built with `+=` in a loop | copies of immutable strings | collect parts, then `''.join(parts)` (disputed for CPython: measure) |
| Threads flat on CPU work; `%GIL` saturated; Tachyon `--mode gil` | the GIL runs one thread's bytecode at a time | `ProcessPoolExecutor` / `multiprocessing`; 3.14 `InterpreterPoolExecutor`; free-threaded 3.14; Numba `nogil=True` |
| wall >> cpu; `py-spy --idle` shows parked threads | waiting on I/O or locks | overlap with threads or async; servers: runtimes/services.md |
| Mostly native frames (Scalene native %, `py-spy --native`) | work in C/C++ or on the GPU | Python is not the bottleneck: hardware/cpu.md, hardware/nvidia-gpu.md, hardware/amd-gpu.md, hardware/tpu.md |
| Peak memory high or growing | leak, churn, copies | tracemalloc snapshot diff or Memray `--native` to find the line; remove copies Scalene flags |
| Cython module only ~35% faster | variables still untyped | type loop indices and arithmetic first; drive the hot loop white in `cython -a` |
| Numba gives nothing on pandas code | Numba does not know `pd.DataFrame` | jit a kernel over `df.to_numpy()` arrays |
| Free-threaded build still serial | an extension re-enabled the GIL (a warning is printed) | check `sys._is_gil_enabled()` after imports; replace that extension or use processes |
| PyPy slower than CPython | cpyext extensions emulate refcounting; run too short for the JIT | pure Python or CFFI instead of the C extension; runs of a few seconds |
| `import` inside a hot function | the import runs on every call | import at module level |
| Interpreter is yours to ship | older or slower interpreter | 3.11 averaged 1.25x over 3.10; 3.14 tail-call build +3-5%; PyPy for pure-Python algorithmic code |

- Priors for ranking levers: Cython typed variables ~4x, a C-level function 150x; mypyc often 1.5x
  to 5x (5x to 10x on code tuned for it); PyPy 3.12 about 4x faster than CPython 3.11 on average.
  Python wiki timings (hoisted lookups 3.47 s → 2.45 s, plus the loop in a function 1.79 s) come
  from old interpreters: re-measure. Dict-counting idioms land within ~10% of each other: not a
  lever.
- Try blocks cost nothing when nothing raises: do not strip them for speed.
- hashlib releases the GIL while hashing more than 2047 bytes given at once, and I/O always releases
  it, so such work scales with threads even on GIL builds.
- Free-threaded detection and control: `sysconfig.get_config_var('Py_GIL_DISABLED') == 1` (build
  support); force with `PYTHON_GIL=0|1` or `-X gil=0|1`.

## Target and yardstick

- Target: take sampled self time (or cProfile `tottime`), pick the top function, then find the line
  with line_profiler or Scalene.
- Floor: the same operation done in pre-compiled C (a NumPy vectorized call, a builtin, a compiled
  kernel). Scalene's Python vs native split says how much interpreter work is left to remove.
- Micro yardstick: `timeit` on the hot function with fixed graded-like inputs. Read the minimum;
  higher values are interference. timeit turns GC off: add `-s 'gc.enable()'` when the graded
  workload pays GC.
- Countable yardstick (low noise): `ncalls` of the hot function (cProfile or a sys.monitoring
  counter), allocation count and peak bytes (Memray, tracemalloc `count_diff` or
  `get_traced_memory()` peak, pyperf `--track-memory`). Instruction counts of the interpreter
  process: hardware/cpu.md.
- Process-level yardstick: pyperf. CPython default is 20 processes x 3 values + 1 warmup (60
  values), with the loop count calibrated so one value takes >= 100 ms; PyPy default is 6 x 10 with
  10 warmups. `--rigorous` = 40 x 3, `--fast` = 10 x 2. Gate a change on `compare_to` significance
  and a clean `check`.
- Profilers distort (cProfile on tiny calls; Scalene typically 10-20%, 35% on pyperformance).

## Pitfalls

- cProfile times every call, return and exception: clock resolution (typically ~0.001 s) and
  per-event lag pile up on hot tiny functions. Confirm a hot leaf with a sampler before optimizing
  it.
- py-spy `--gil` misses activity in extensions that release the GIL while still running;
  `--nonblocking` raises the sampling error rate and can give partial stacks.
- py-spy's 100 Hz default gives ~100 samples per second of run: raise `--rate` or run longer before
  trusting small shares.
- Austin writes binary MOJO to stdout by default: always pass `-o`.
- tracemalloc sees only allocations made after `start()`; a deeper `nframe` costs more (check
  `get_tracemalloc_memory()`).
- perf JIT mode needs a recent perf and leaves `jitted-XXXX-N.so` files. The default DWARF stack
  dump is 8192 bytes; for -O0 builds use `--call-graph dwarf,65528` (the maximum).
- Numba `cache=True` does not detect changes in imported modules and treats globals as compile-time
  constants. `parallel=True` needs nopython mode (`@njit`). `nogil=True` brings the usual threading
  pitfalls.
- Cython `cdef` functions need exception modifiers (`except? -2`, `except *`) or errors do not
  propagate; `cdef` functions are invisible to Python, `cpdef` makes both entry points.
- mypyc enforces annotations at runtime (TypeError on mismatch) and cannot call C libraries
  directly.
- PyPy: cpyext C extensions are often much slower than in CPython (upstream numpy is infamously
  slow); test suites run each test once, so they do not show JIT gains.
- Free-threaded single-thread cost: roughly 5-10% (~8% on x86-64 Linux).
- Free-threaded safety: shared iterators may yield duplicate or missing items; cross-thread
  `frame.f_locals` access may crash; dict/list/set have internal locks, but compound operations need
  a `threading.Lock`.
- `InterpreterPoolExecutor`: interpreter startup is slow and each interpreter uses extra memory, so
  reuse one pool.
- The 3.14 tail-call interpreter is a build option (`--with-tail-call-interp`), not tail-call
  optimization of Python functions.

## Sources

- Python profilers (cProfile, pstats, Tachyon): https://docs.python.org/3/library/profile.html
- Python perf support HOWTO: https://docs.python.org/3/howto/perf_profiling.html
- Free-threading HOWTO: https://docs.python.org/3/howto/free-threading-python.html
- py-spy: https://github.com/benfred/py-spy
- Scalene: https://github.com/plasma-umass/scalene
- Memray: https://github.com/bloomberg/memray
- pyperf: https://pyperf.readthedocs.io/en/latest/
