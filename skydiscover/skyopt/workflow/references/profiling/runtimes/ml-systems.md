---
name: ml-systems
description: >-
  Framework-level profiling of ML training, inference and LLM serving (PyTorch eager and
  torch.compile, JAX, vLLM, SGLang, on CUDA and ROCm). Read when the grade is a training step, a
  model call or a serving benchmark; move to hardware/nvidia-gpu.md, hardware/amd-gpu.md or
  hardware/tpu.md once one kernel dominates.
---
# ML systems profiling

Where step or request time goes above the kernel: input pipeline, dispatch, compile, memory,
precision, sharding and the serving scheduler.

## Tools and access

- In-process, no privilege: `torch.profiler` (Kineto: per-op CPU and CUDA time, call counts, shapes,
  stacks, memory, FLOPs); CUDA allocator history (`torch.cuda.memory._record_memory_history` plus
  `_dump_snapshot`, a pickle); torch.compile diagnostics (`TORCH_LOGS`, `torch._dynamo.explain`,
  `TORCH_TRACE` plus `tlparse`).
- `nsys`: one timeline of CUDA, NVTX, cuDNN, cuBLAS, OS runtime, Python samples and sampled GPU
  metrics. Reports, expert rules and per-kernel ncu counters: hardware/nvidia-gpu.md.
- JAX: `jax.profiler` traces; device memory profiles are read with google/pprof. TPU side:
  hardware/tpu.md.
- Serving: `vllm bench serve`, `python3 -m sglang.bench_serving`, the vLLM Prometheus `/metrics`
  endpoint, and each server's `/start_profile` and `/stop_profile` endpoints. Generic HTTP load and
  tail latency: runtimes/services.md.
- ATOM (ROCm/ATOM): AMD's AITER-based engine; as a vLLM plugin (`rocm/atom-dev:vllm-latest`) it owns
  model code and attention while vLLM schedules (`ATOM_DISABLE_VLLM_PLUGIN=1` turns it off).
- Host Python or C++ hot spots outside the framework: hardware/cpu.md.
- TraceLens (AMD-AGI, MIT; torch.profiler, rocprofv3 and JAX traces):
  `TraceLens_generate_perf_report_pytorch --profile_json_path trace.json --output_csvs_dir rep/`
  writes `gpu_timeline` (compute, communication, memcpy, idle), `ops_summary_by_category` and
  `unified_perf_summary` (TFLOPS/s, TB/s, FLOPS/Byte per op and shape); `--gpu_arch_platform MI300X`
  (or `--gpu_arch_json_path`) adds `Roofline Bound`, `Pct Roofline`.
  `TraceLens_compare_perf_reports_pytorch base.xlsx cand.xlsx` diffs two runs (write
  `--output_xlsx_path` too). Graph-mode serving:
  `TraceLens_generate_perf_report_pytorch_inference --capture_folder <dir>`.
- You have no browser; TensorBoard, Perfetto and memory_viz are for humans. Read text instead:
  `key_averages().table`, the chrome-trace JSON, `nsys stats`, `nsys export --type=sqlite`,
  collapsed stacks, TORCH_LOGS output, `pprof -text`, tlparse's HTML files, and the snapshot pickle
  via `pickle.load`.

## Capture

- Find the regime first: over a steady window, compare GPU busy time to wall time. A busy GPU sends
  you to kernels; gaps send you to the host, the input pipeline, syncs or launch overhead.
- Training-loop recipe. `profile(...)` and `schedule(...)` take keyword arguments only;
  `schedule(1, 1, 3)` fails.
  ```python
  from torch.profiler import profile, schedule, ProfilerActivity
  def on_ready(p):
      print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
      p.export_chrome_trace(f"scratch/trace_{p.step_num}.json")
  with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
               schedule=schedule(skip_first=10, wait=5, warmup=1, active=3, repeat=1),
               on_trace_ready=on_ready) as prof:
      for _ in range(10 + 5 + 1 + 3):   # at least skip_first + wait + warmup + active steps
          train_step()
          prof.step()
  ```
- Schedule: skip `skip_first`, wait `wait`, warm up `warmup` (traced, then discarded), record
  `active`. `repeat=0` cycles until the end; `skip_first_wait=1` skips only the first wait. Make
  skip_first + wait cover the slow first torch.compile and cudnn.benchmark steps; warmup only drops
  profiler start-up samples.
- A dict in `activities` narrows event types:
  `{ProfilerActivity.CUDA: ["GPU_MEMCPY", "CUDA_RUNTIME"]}`; an empty list collects nothing; no
  group may appear twice.
- Optional, each adds cost: `record_shapes=True` (shape grouping), `with_stack=True` (file and line;
  use it instead of the deprecated `with_modules`), `profile_memory=True` (memory columns),
  `with_flops=True`. `acc_events=True` accumulates events across cycles.
- nsys window: wrap N steady steps in `torch.cuda.profiler.start()` and `stop()` (synchronize before
  stop) with `--capture-range=cudaProfilerApi`; or
  `--capture-range=nvtx --nvtx-capture=range@domain`; or `--delay <s> --duration <s>`.
  `--capture-range-end repeat[:N]` captures every range, not just the first.
- CUDA graphs: `--cuda-graph-trace=graph` traces whole graphs at low overhead and hides the kernels
  inside; `=node` traces each kernel at more overhead: use it to attribute kernels in graph-captured
  inference.
- Allocator history:
  ```python
  torch.cuda.memory._record_memory_history(max_entries=100000)
  run_steps()
  torch.cuda.memory._dump_snapshot("snap.pickle")
  torch.cuda.memory._record_memory_history(enabled=None)   # stop recording
  ```
- `_record_memory_history(stacks='all')` adds C++ frames;
  `_dump_snapshot(augment_with_fx_traces=True)` maps torch.compile code back to source.
- JAX: `with jax.profiler.trace("scratch/jax-trace"):` run `out = f(x); out.block_until_ready()`, or
  `jax.profiler.start_trace(dir)`/`stop_trace()`; label phases with `jax.profiler.TraceAnnotation`
  and `annotate_function`. Detail: `jax.profiler.ProfileOptions()` with `host_tracer_level` 0-3
  (default 2), `device_tracer_level` 0-1 (1), `python_tracer_level` 0-1 (0). On demand:
  `jax.profiler.start_server(port)` in the job, then
  `python -m jax.collect_profile <port> <duration_ms>`.
- vLLM torch-profiler capture:
  ```
  vllm serve <model> --port $PORT \
    --profiler-config '{"profiler": "torch", "torch_profiler_dir": "scratch/vllm_profile"}'
  curl -X POST http://localhost:$PORT/start_profile
  # send a few requests
  curl -X POST http://localhost:$PORT/stop_profile
  ```
  Optional start_profile JSON body: `profile_prefix`, `delay_iterations`, `max_iterations` (0 = no
  limit). `vllm bench serve --profile` drives the same capture; the server still needs
  `--profiler-config`.
- `--profiler-config` (v0.32.0): `profiler` torch, cuda or proton; `torch_profiler_with_stack` on
  (`false` cuts overhead), `torch_profiler_record_shapes` off, `torch_profiler_activities: ["CUDA"]`
  drops CPU events; delay/max iterations need `ignore_frontend: true`; `capture_torch_profiler`
  traces graph capture. Each rank writes `rank0.profiler_out.txt`, a text op table. Always
  `/stop_profile`: a second start returns HTTP 409.
- SGLang torch-profiler capture:
  ```
  export SGLANG_TORCH_PROFILER_DIR=<dir>      # in the server's environment
  curl -X POST http://127.0.0.1:$PORT/start_profile -H "Content-Type: application/json" -d '{"num_steps": 10}'
  ```
  Other fields: `start_step`, `output_dir`, `activities` (CPU, GPU; `MEM` allocator history,
  `CUDA_PROFILER` for nsys `--capture-range=cudaProfilerApi`, `RPD` on ROCm), `merge_profiles`,
  `detailed_annotations`. `sglang.bench_serving --profile` triggers it from the client.
  Graph-capture traces per batch size: `--enable-profile-cuda-graph` plus
  `SGLANG_GRAPH_BATCH_CAPTURE=1`.
- Reading a serving capture: `<kit>/scripts/sglang-triage/README.md` runs SGLang's own analyzer
  on a live server or an existing trace. It prints kernel, overlap and fuse tables per stage, with
  each kernel's launching Python line, and writes profile.json. On ROCm, apply its patch so
  hipBLASLt and RCCL kernels count as gemm and communication. Set its lengths from the slow
  scenario.

## Commands

- Op table: `prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20)` (`self_`
  excludes child ops; also `cpu_time_total`, `self_cpu_time_total`, and with profile_memory the
  `*_memory_usage` columns). Grouping: `key_averages(group_by_input_shape=True)` needs
  record_shapes; `group_by_stack_n=5` needs with_stack.
- Collapsed stacks: `prof.export_stacks("scratch/stacks.txt", "self_cuda_time_total")` (or
  `self_cpu_time_total`; needs with_stack) writes `frame;frame;... value` lines. Rank them:
  `awk '{print $NF"\t"$0}' scratch/stacks.txt | sort -nr | head -20`.
- Breaks and recompiles: `TORCH_LOGS="graph_breaks,recompiles" python app.py` (`recompiles_verbose`
  for detail). `output_code`, `kernel_code`, `schedule`, `fusion` and `recompiles_verbose` are off
  unless named; `+dynamo` raises a component to DEBUG. In-process: `torch._logging.set_logs(...)`.
- Break report: `ex = torch._dynamo.explain(fn)(*args); print(ex)` gives Graph Count, Graph Break
  Count, Break Reasons (reason plus user stack), Ops per Graph and Out Guards.
  `torch.compile(fn, fullgraph=True)` raises at the first break.
- Compile audit: `TORCH_TRACE=scratch/tt python app.py`, then
  `tlparse scratch/tt -o scratch/tl_out/ --latest`. Cold compile time:
  `TORCHINDUCTOR_FORCE_DISABLE_CACHES=1`.
- nsys capture:
  ```
  nsys profile --trace=cuda,nvtx,cudnn,cublas,osrt --capture-range=cudaProfilerApi -o step python train.py
  ```
- Add `--python-sampling=true` (`--python-sampling-frequency` 1-2000 Hz, default 1000) for Python
  stacks in GPU gaps; `python-gil` in `--trace` for GIL waits; `--gpu-metrics-devices=cuda-visible`
  (never `all`, which samples other agents' GPUs; `--gpu-metrics-frequency`, `--gpu-metrics-set`)
  for sampled SM and DRAM counters. If that fails on counter permission, drop the flag; the timeline
  still lands.
- nsys read: `nsys stats step.nsys-rep`, `nsys analyze --rule=all step.nsys-rep`, and
  `nsys export --type=sqlite step.nsys-rep` (SQL over kernel and NVTX tables).
- NVTX per autograd op, under nsys:
  ```python
  with torch.cuda.profiler.profile():
      with torch.autograd.profiler.emit_nvtx():
          model(x).sum().backward()
  ```
  Forward ranges carry `seq=<N>`, backward ranges `stashed seq=<M>`; M == N pairs a backward op with
  its forward op. Shapes are off unless you pass `record_shapes=True`.
- JAX memory: `jax.profiler.save_device_memory_profile("mem.prof")`, then `pprof -text mem.prof`;
  for leaks, `pprof -text -diff_base=mem1.prof mem9.prof`. Needs google/pprof
  (`go install github.com/google/pprof@latest`), not gperftools pprof.
- vLLM under nsys:
  ```
  VLLM_WORKER_MULTIPROC_METHOD=spawn nsys profile --trace-fork-before-exec=true --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end repeat \
    vllm serve <model> --port $PORT --profiler-config.profiler cuda
  vllm bench serve --port $PORT <load args> --profile
  ```
- SGLang under nsys (running server, time window):
  ```
  nsys profile --trace-fork-before-exec=true --cuda-graph-trace=node -o sglang.out --delay 60 --duration 70 \
    python3 -m sglang.launch_server --model-path <model> --port $PORT
  ```
  Server flags: `--enable-layerwise-nvtx-marker` (NVTX range per layer),
  `--enable-profile-cuda-graph` (profiles graph capture at startup).
- vLLM load (example values):
  ```
  vllm bench serve --model <model> --port $PORT --dataset-name random --seed 0 \
    --random-input-len 1024 --random-output-len 128 --num-prompts 200 --request-rate 8 \
    --max-concurrency 32 --goodput ttft:500 tpot:50 --save-result
  ```
- vllm bench defaults: `--num-prompts 1000`, `--request-rate inf` (all at t=0), `--burstiness 1.0`
  (Poisson; below 1 burstier), `--metric-percentiles 99`. Datasets: random (default, 1024 in, 128
  out), sharegpt, burstgpt, hf, custom, prefix_repetition, timed_trace (`--self-timed` replays its
  timing), and others.
- Flag sweeps: `vllm bench sweep serve --serve-cmd '<vllm serve ...>' --bench-cmd '<vllm bench serve
  ...>' --serve-params s.json --bench-params b.json`: Cartesian product, 3 runs each, prefix cache
  reset between. `vllm bench latency` turns prefix caching off and ignores EOS.
- Counters: `--cudagraph-metrics` (padded tokens, graph mode used),
  `--enable-logging-iteration-details`.
- SGLang load:
  ```
  python3 -m sglang.bench_serving --backend sglang --port $PORT --dataset-name random \
    --random-input-len 256 --random-output-len 32 --max-concurrency 16 --num-prompts 80
  ```
  Lower tiers: `sglang.bench_one_batch_server` (one batch over HTTP),
  `sglang.benchmark.offline_throughput` (in-process Engine), `sglang.benchmark.one_batch` (static
  batch, kernel level, bypasses the scheduler).
- Server metrics:
  ```
  curl -s http://localhost:$PORT/metrics | grep -E \
    '^vllm:(time_to_first_token|inter_token_latency|kv_cache_usage|num_requests_|num_preemptions|prefix_cache_)'
  ```

## Metrics that matter

| Signal | How to read it |
|---|---|
| GPU busy share: summed self CUDA time / wall time of the active steps | near 1: kernel-bound, go to the hardware reference; well below 1: host, input, sync or launch bound |
| `self_cuda_time_total` per op (children excluded) | matmul, conv, attention on top is normal; copies, casts, small elementwise near the top: fusion or dtype lever |
| `self_cpu_time_total` per op vs device time | CPU time per step above GPU time per step: launch-bound |
| `# of Calls` in the op table | countable and noise-free; falls when fusion or CUDA graphs work |
| Graph Count, Graph Break Count (`explain`) | goal is 1 and 0; many small graphs mean lost fusion and extra launches |
| recompiles (`TORCH_LOGS=recompiles`) | none after warmup; one per step means shape or constant churn |
| `recompile_limit` 8 (per guarded object), `accumulated_recompile_limit` 256 (global) | hitting them does not error unless `fail_on_recompile_limit_hit=True` |
| `self_cuda_memory_usage` (profile_memory=True) | large positive rows mark the activation peak |
| snapshot total vs `torch.cuda.device_memory_used(idx)` | the gap is memory outside the allocator (NCCL, direct cudaMalloc or cuMemCreate, cuda-python) |
| batch fetch time (timer around `next(it)`) | near 0 is healthy; a visible share of the step means DataLoader-bound |
| `vllm:time_to_first_token_seconds` p99 | queueing plus prefill; climbs with prefill load and queue depth |
| `vllm:inter_token_latency_seconds`, `vllm:request_time_per_output_token_seconds` p99 | decode cadence; spikes when prefill chunks share steps with decodes |
| `vllm:e2e_request_latency_seconds` | whole request time, the user-facing tail |
| `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds` | where request time goes; buckets start at 0.3 s: `--custom-histogram-buckets` for tighter SLOs |
| `vllm:kv_cache_usage_perc` (1.0 = 100%), `vllm:num_requests_waiting`, `vllm:num_preemptions` | waiting rising, usage near 1.0 and preemptions growing: KV-bound |
| `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries` (tokens) | hit rate; high only when prefixes repeat; helps prefill only |
| SGLang log `token usage`, `#queue-req` (or, with `--enable-metrics`, `sglang:token_usage`, `sglang:num_queue_reqs`, `sglang:cache_hit_rate`) | offline throughput wants usage > 0.9 and #queue-req 100-2000; #queue-req often 0 means the client is too slow |
| SGLang startup `available_gpu_mem` | memory left after weights and KV pool: 5-8 GB good; 10-20 GB means KV pool undersized; too low risks OOM |
| goodput (`--goodput`) | request throughput meeting every SLO; the serving score when the grade has SLOs |
| TPOT = (E2E - TTFT) / (output tokens - 1) per request; ITL = gap between streamed outputs | under speculative decoding ITL counts chunks, TPOT amortizes tokens; compare tools by formula |
| `vllm bench serve` acceptance rate and length | the speculation payoff |

## Symptoms and levers

| Symptom | Cause | Lever |
|---|---|---|
| GPU idle between steps; Python samples in data code | DataLoader in the main process (`num_workers=0` default), pageable copies | `num_workers>0`; `pin_memory=True` with `.to(device, non_blocking=True)`; `persistent_workers=True`; raise `prefetch_factor` (default 2 per worker) |
| many short kernels; CPU time per step >= GPU time | eager dispatch and launch overhead | `torch.compile`; `mode="reduce-overhead"` (CUDA graphs); larger batch |
| Graph Count > 1; reasons like `builtin: print`, `generic_jump TensorVariable()` | code Dynamo cannot trace (print, branching on a tensor value) | move it off the hot path; `torch.compiler.disable` on the offender; `fullgraph=True` keeps one graph |
| recompiles every few steps | guards fail on changing shapes or Python values | read `recompiles_verbose`; pad shapes to a few buckets; hold guarded Python values constant |
| fp32 matmul and conv dominate | no mixed precision | `torch.autocast` bf16 or fp16 (matmul, conv, linear go low precision; softmax, norms, sums stay fp32); fp16 training adds `torch.amp.GradScaler('cuda')` |
| DDP replica threads run fp32 (several GPUs per process) | autocast state is thread-local | enter autocast inside the model's `forward` |
| bf16 Linear layers still dominate a compiled training step | precision at bf16 | torchao `convert_to_float8_training(model, config=Float8LinearConfig.from_recipe_name(...))`: tensorwise fastest, rowwise for outliers, rowwise_with_gw_hp most accurate; `module_filter_fn` skips dims not divisible by 16 |
| OOM or activation peak in the snapshot | saved activations | `checkpoint(fn, use_reentrant=False)`; `preserve_rng_state=False` if the segment has no randomness; `checkpoint_sequential` |
| sharded model OOM, or bf16 compute wanted | full params or fp32 everywhere | FSDP2 `fully_shard(..., reshard_after_forward=True, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))` |
| exposed all-gather or reduce-scatter in the FSDP2 trace | no prefetch overlap | `set_modules_to_forward_prefetch`, `set_modules_to_backward_prefetch`; with accumulation, `set_requires_gradient_sync(False)` on non-final micro-steps; `set_reshard_after_backward(False)` trades memory for less communication |
| host RSS grows to about num_workers x parent | refcount copy-on-access of Python objects in forked workers | store data as NumPy, PyArrow or Pandas, not Python lists |
| vLLM p99 ITL high with long prompts | prefill chunks crowd decodes | smaller `--max-num-batched-tokens` (e.g. 2048) |
| vLLM TTFT high, ITL fine | too few prefill tokens per step | larger `--max-num-batched-tokens` (> 8192 for smaller models on large GPUs); equal to max_model_len is close to no chunking |
| vLLM preemptions; KV usage near 1.0 | KV cache full (default preemption mode RECOMPUTE) | raise `--gpu-memory-utilization` (default 0.92); lower `--max-num-seqs` or `--max-num-batched-tokens`; more tensor or pipeline parallelism |
| vLLM small-batch decode launch-bound | CUDA graphs reduced or off, or batch above the captured sizes | keep default `-O2` (FULL_AND_PIECEWISE; `-O1` piecewise, `-O0` none); check `--cudagraph-capture-sizes`, `--max-cudagraph-capture-size` (cap 512; 1024 on data-center Blackwell) |
| vLLM decode partly eager despite FULL_AND_PIECEWISE | the backend graphs only uniform batches (FA2, FlashMLA, AITER FA) or single-token decode (FlashInfer, CUTLASS MLA) | FA3 and TRITON_ATTN graph every batch; read `--cudagraph-metrics` |
| attention or MLA kernel slower than another backend | auto pick (vLLM SM100: FLASHINFER first, SM90: FLASH_ATTN; SGLang: fa3 on Hopper, trtllm_mha on Blackwell) | A/B vLLM `--attention-backend` (FLASH_ATTN is FA4 on SM100+; FLASHINFER, TRITON_ATTN, FLASHMLA, CUTLASS_MLA, FLASHINFER_MLA; `VLLM_ATTENTION_BACKEND` is gone) or SGLang `--attention-backend` (fa3, fa4, flashinfer, trtllm_mha, trtllm_mla, flashmla, triton, aiter; per phase `--decode-attention-backend`); confirm in the startup log |
| vLLM throughput below capacity at high load | defaults sized for latency | `--performance-mode throughput` doubles default max_num_batched_tokens and max_num_seqs (`interactivity` graphs batch 1-32); `--stream-interval 10` cuts host overhead |
| decode memory-bound at low or medium QPS | one token per weight pass | `--speculative-config '{"method": "eagle3", "model": "<draft>", "num_speculative_tokens": 3}'` (also mtp, ngram, draft_model); watch acceptance |
| weight or KV bytes bound decode | bf16 weights and cache | `--quantization fp8` (online `fp8_per_tensor`, `fp8_per_block`, `fp8_per_channel`); `--kv-cache-dtype fp8` (e4m3 only on ROCm); check accuracy |
| long shared prompts, prefill heavy | prefix cache off, or prompts differ inside early blocks | prefix caching is on by default (`enable_prefix_caching=True`); put shared text first (each block hash chains its parent; only full blocks cache); check hit rate |
| SGLang token usage < 0.9 while #queue-req > 0 | scheduler too conservative | `--schedule-conservativeness 0.3` |
| SGLang `KV cache pool is full. Retract requests.` more than about once a minute | scheduler too aggressive | `--schedule-conservativeness 1.3` |
| SGLang `available_gpu_mem` 10-20 GB | KV pool undersized | raise `--mem-fraction-static` in +0.01 steps |
| SGLang OOM in prefill / in decode | chunk too large / too many running requests | `--chunked-prefill-size 4096` or 2048 / lower `--max-running-requests` |
| SGLang rejects `--cuda-graph-max-bs` | v0.5.22 splits graphs per phase | `--cuda-graph-max-bs-decode`, `--cuda-graph-bs-decode`, `--cuda-graph-backend-decode full\|breakable\|disabled`; `--attn-dp-size N` replaces `--enable-dp-attention` |
| SGLang TTFT tail under mixed load | FCFS admission | `--schedule-policy hrrn` (mean TTFT -69% on one production trace); `--num-continuous-decode-steps` > 1 trades TTFT for throughput |
| vLLM on ROCm slow | AITER off by default; auto attention tries ROCM_ATTN first | `VLLM_ROCM_USE_AITER=1` (AITER linear, MoE, RMSNorm, MLA, MHA) plus `--attention-backend ROCM_AITER_FA` (AMD: 2.7–4.4x TPS over ROCM_ATTN), `ROCM_AITER_MLA` on MI355X; `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1` at >= 32 concurrent requests |
| SGLang on ROCm slow | AITER off in code (the ROCm image turns it on) | `SGLANG_USE_AITER=1`, `--attention-backend aiter`; GEMMs then read AITER's tuned CSVs (hardware/amd-gpu.md) |
| ROCm node throughput | one `-tp N` instance; NUMA balancing on | AMD: N single-GPU instances usually beat one `-tp N`; MoE TP+EP at low concurrency, DP+EP at high; NUMA balancing is a host setting: note it |
| compile time dominates a short job | cold Inductor compile, many graphs or recompiles | measure cold with `TORCHINDUCTOR_FORCE_DISABLE_CACHES=1`; cut graph count and recompiles |

## Target and yardstick

- Target: the op or region with the largest `self_cuda_time_total` share, or the idle share when
  gaps dominate.
- Training yardstick: `schedule(skip_first=K, wait=W, warmup=1, active=3..5, repeat=1)` with
  `prof.step()` each iteration, then the top-k rows of
  `key_averages().table(sort_by="self_cuda_time_total", row_limit=k)`. Pair it with clock-free
  counts: `# of Calls`, Graph Count, Graph Break Count, recompiles.
- The grade is usually step time or samples (tokens) per second at a quality bar. Op time maps to
  step time only while the GPU is the bottleneck; with gaps, kernel wins do not move wall time.
  Confirm with synchronized step time over many steady steps, then a real grade.
- Precision levers (autocast, fp8) change numerics: check loss or accuracy against the grade's
  tolerance first.
- Serving yardstick: `--dataset-name random --seed 0`, lengths matched to the grade, fixed
  `--request-rate` and/or `--max-concurrency`, modest `--num-prompts` (SGLang: at least 5 x
  max-concurrency for steady state).
- Read p99 TTFT, TPOT, ITL and goodput. `--goodput ttft:500 tpot:50` takes space-separated KEY:VALUE
  pairs in ms; keys are ttft, tpot, e2el.
- Confirm on the server's latency histograms (Metrics above), then on the grade's production-shaped
  run, with profiling off in both. Keep rate, burstiness, seed and lengths identical across A/B
  runs.
- The clients differ: `sglang.bench_serving` ignores EOS unless `--disable-ignore-eos`,
  `vllm bench serve` only with `--ignore-eos`; `--random-range-ratio r` draws [L(1-r), L(1+r)] in
  vLLM (0 = fixed) but [L·r, L] in SGLang (1.0 = fixed). Match the grade's client.
- A fixed seed replays the same prompts, so a rerun can hit the prefix cache: vary the seed or reset
  it (vLLM `/reset_prefix_cache` needs `VLLM_SERVER_DEV_MODE=1`; SGLang `--flush-cache`).
- Peak throughput: `--request-rate inf --max-concurrency N`, N at 80–90% of the startup line
  "Maximum concurrency for N tokens per request".

## Pitfalls

- CUDA and JAX dispatch asynchronously: synchronize (`block_until_ready()` in JAX) before stopping a
  timer or a trace, or device work is missed.
- `record_shapes=True` holds tensor references and can block optimizations; stacks and memory
  profiling add overhead. Keep them off for timing runs.
- With a schedule, `export_chrome_trace` holds only the last cycle.
- Allocator history is unbounded by default: set `max_entries`. Python stack traces cost about 2 us
  each, C++ frames about 50 ns.
- Snapshots miss NCCL buffers and direct CUDA allocations, so they undercount nvidia-smi.
- Warm Inductor and FX caches hide cold compile cost.
- `mode="reduce-overhead"` frees the previous iteration's outputs: call
  `torch.compiler.cudagraph_mark_step_begin()` when a compiled function runs more than once per step
  and you still hold earlier outputs.
- Do not run backward under autocast; it reuses the forward dtypes.
- Call `scaler.unscale_(optimizer)` once per optimizer per step, before gradient clipping. Use
  `torch.amp.GradScaler('cuda')`; `torch.cuda.amp.GradScaler` is deprecated.
- `checkpoint` without `use_reentrant` warns and falls back to reentrant: pass `use_reentrant=False`
  (`determinism_check` needs it).
- DataLoader `in_order=False` raises throughput but can skew data and hurt reproducibility.
- torchao fp8 needs torch.compile to be competitive. Published end-to-end gains (Llama3-8B
  pretraining on 8xH100, with torch.compile and FSDP2) are 25.03% tensorwise and 10.05% rowwise;
  measure your own step.
- vLLM forks workers (default fork): without `--trace-fork-before-exec=true` nsys misses them; set
  `VLLM_WORKER_MULTIPROC_METHOD=spawn`.
- From Blackwell on, nsys CUDA tracing uses hardware (HES) trace by default.
- `--nvtx-domain-include` and `--nvtx-domain-exclude`: use only one, and only with `--trace=nvtx`.
- Serving traces grow fast, so send only a few requests. Stopping the torch profiler flushes files,
  which took about 10 minutes for 100 requests (Llama-70B on H100).
- vLLM `--request-rate inf` sends every request at t=0: a saturation test, not a latency test.
- Prefix caching speeds up prefill only, never decode.
- `--prefix-caching-hash-algo`: default sha256 hashes Pickle-serialized keys; sha256_cbor is
  reproducible across languages; xxhash and xxhash_cbor are faster, non-cryptographic, and need the
  xxhash package.
- JAX device memory profiles attribute a jit-compiled function's internal allocations to the whole
  function.
- `jax.profiler.trace(create_perfetto_link=True)` blocks until the link is opened: never use it
  unattended.
- vLLM `-O3` currently equals `-O2`.
- vLLM `--enable-layerwise-nvtx-tracing` and SGLang `--enable-layerwise-nvtx-marker` emit nothing
  inside CUDA graphs: profile per layer with graphs off (`--enforce-eager`).
- AMD's vLLM guides still show flags vLLM removed (`VLLM_ALL2ALL_BACKEND`, now `--all2all-backend`;
  `--calculate-kv-scales`); v0.32.0 also dropped cascade attention. Check every flag with `--help`.

## Sources

- PyTorch docs (profiler, memory snapshots, TORCH_LOGS, torch.compile, AMP, FSDP2):
  https://docs.pytorch.org/docs/2.14/
- torchao fp8 training: https://docs.pytorch.org/ao/main/workflows/training.html
- Nsight Systems User Guide: https://docs.nvidia.com/nsight-systems/UserGuide/index.html
- vLLM docs (profiling, optimization, engine args, metrics, bench serve):
  https://docs.vllm.ai/en/latest/
- SGLang docs (benchmark and profiling, hyperparameter tuning): https://docs.sglang.io/
- AMD vLLM performance optimization: https://rocm.docs.amd.com/en/latest/how-to/rocm-for-ai/inference-optimization/vllm-optimization.html
- TraceLens: https://github.com/AMD-AGI/TraceLens
- JAX profiling: https://docs.jax.dev/en/latest/profiling.html
