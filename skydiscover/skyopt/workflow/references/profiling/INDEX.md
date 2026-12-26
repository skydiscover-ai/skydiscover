# Profiling References

Find where the cost lives, and what bounds it, before choosing a target or building a yardstick:
- If the task ships a profiler or profiling notes, use them first. Knowing what bounds you lets you
  build the target and the yardstick around the same bottleneck.
- Survey all scored cases. Profile where the time goes, top-down on a large codebase (module, then
  function, then line), or no-op a part to see its headroom.
- On a large codebase or with many processes, rank processes and binaries before functions
  (`perf report --sort comm,dso,symbol`, or a trace's per-op table). Then isolate the hot component
  in a standalone harness for the yardstick.
- Changes outside the files the grade consumes are invisible to it.
- Time components in isolation against their analytical floors: for bytes, one memcpy of those
  bytes; for FLOPs, an ideal-throughput op; for a parallel region, its Amdahl floor. Attack the part
  furthest above its floor, and re-measure after each win: the bottleneck shifts.
- With no counters available, isolated wall time against those floors still ranks honestly.
- Rank by score impact, not milliseconds. Equal-weight scores (mean, geomean) make cheap cases
  equal levers, and together they can dominate; only a cost-weighted score rewards absolute time.
  Roll the cost map up to region shares for profile.json.
- Choose a low-noise signal, set its noise floor, and check that it ranks real grades before you
  climb it (`references/yardstick.md`, sections 3 and 4). Confirm every kept win on the real grade
  with no profiler attached.
- Read the host state (clocks, governor, boost, NUMA balancing) and note it in notes.md. Never
  change host-wide settings: other agents share the machine.
- When the host refuses a privileged capture (counters, PC sampling, kernel tracing), note it in
  notes.md and fall back to timing and static reading. Do not retry in a loop or try to escalate.
- Write every profile, trace, and dump under `<run>/workers/<id>/scratch/`, the `scratch/` in these
  references, never in /tmp, which other agents share, or `work/`, which is graded.

Read the one reference for your hardware and the one for your runtime. Each names the tools, the
metrics that matter, and the low-noise yardstick signal. When the lead did research, fresher
task-specific notes are in `<run>/research/`.

Your brief names the knowledge skills the lead installed: KernelWiki, XProf, IntelliKit,
neuron-agentic-development, or the Hyperloom KernelForge wiki. Query them offline as your hardware
reference shows, and treat what they say as claims to re-measure.

| Reference | Read when |
|---|---|
| `hardware/nvidia-gpu.md` | the task runs CUDA, Triton, CuTe DSL, or PyTorch on an NVIDIA GPU (ncu, nsys, SASS, KernelWiki, levers) |
| `hardware/amd-gpu.md` | the task runs HIP, Triton, CK, or PyTorch on ROCm (rocprofv3, rocprof-compute, IntelliKit, Hyperloom parts, levers) |
| `hardware/tpu.md` | the graded code runs on a Cloud TPU with JAX/XLA or Pallas (XProf CLI, XLA dumps, HLO reading, per-generation roofs) |
| `hardware/trainium.md` | anything on Trn1/Inf2/Trn2/Trn3 (Neuron Explorer, NKI, nrtpy) |
| `hardware/cpu.md` | graded time is CPU compute (counters, topdown, memory roof) |
| `runtimes/python.md` | graded time is spent in Python code (profilers, timeit/pyperf, GIL levers) |
| `runtimes/native.md` | the graded program is a compiled C/C++/Rust binary (perf, -O/LTO/PGO/BOLT) |
| `runtimes/go.md` | the graded code or service is Go (pprof, traces, benchstat, GC knobs) |
| `runtimes/jvm.md` | the graded code runs on a JVM (async-profiler, JFR, JIT, GC) |
| `runtimes/nodejs.md` | the graded system runs JavaScript on Node (CPU profiles, event loop, GC) |
| `runtimes/databases.md` | the graded work is SQL, schema, loading, or DB config (plans, indexes, planner levers) |
| `runtimes/services.md` | the grade is throughput or tail latency under load, or before a latency yardstick |
| `runtimes/ml-systems.md` | the grade is a training step, model call, or serving benchmark (vLLM, SGLang, on CUDA or ROCm); move to a hardware reference once one kernel dominates |
| `runtimes/builds.md` | the grade is a build time or a compile step (compiler timing, caches, linkers) |
| `runtimes/linux-system.md` | the bottleneck may sit outside the process: throttling, reclaim, I/O stalls, placement, allocators |
| `techniques/kernels.md` | before writing or replacing a kernel (substrate per op class, code-generation paths, megakernels on every vendor, precision formats) |
| `<kit>/scripts/sglang-triage/README.md` | you profile SGLang, vLLM, or TensorRT-LLM serving: SGLang's analyzer gives kernel, overlap, and fuse tables per stage, and `triage_to_profile.py` turns them into profile.json (ROCm patch included) |
