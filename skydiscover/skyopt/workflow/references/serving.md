# Optimizing an Inference Server

Read this when the task serves a model (SGLang, vLLM, TensorRT-LLM) and a serving benchmark makes
the score. A **point** is one concurrency of the benchmark, measured over its full window. A **keep
bar** is the gain a change must show to be kept, written down before its test runs. Vendor notes
are in the hardware references, for example `profiling/hardware/amd-gpu.md`.

## The benchmark is the contract

- Run the benchmark's own client, at a pinned commit, against the engine's published image. Never
  edit the client, the traces, or the scoring.
- Start from the published recipe, the server arguments of every point, and layer your settings on
  top. List the arguments the benchmark fixes, and have the grader reject them.
- Measure each point over its full published window (InferenceX: 1 hour). Shorter windows read
  high, because throughput climbs over the window.
- Some benchmarks simulate speculative acceptance. Never change a setting chosen against that
  simulation, such as the draft-token count, and never let code read the simulation variables.
- Parallel layout and backend can change from point to point, so code that runs at one point may
  not run at another. A gain counts only at the points that run it, and a kernel meant for several
  points must take every layout they use.

## Score the curve, not one number

- A serving result is a curve of throughput against interactivity (tokens per second per user),
  one point per concurrency.
- Score each point as `your throughput / rival throughput at your interactivity - 1`, with the
  rival's curve interpolated between its published points.
- Where the rival's curve is steep, a small interactivity gap shows up as a large throughput gap.
  Compute both "throughput needed at the same interactivity" and "interactivity needed at the same
  throughput". A few percent of faster decode can flip a point that looks 10 to 20% behind.
- Report every point with TTFT p50, p99, and max, and the request count.

## Settings that matter

- **Running-request cap**, with a matching CUDA-graph batch size: a cap raises interactivity and
  moves queue time into TTFT, as published recipes often do.
- **Prefill-decode interleave**: re-tune it per point; an inherited value can be far off.
- **KV offload**: no offload often wins at low concurrency.
- **Schedule policy**: shortest-prefill-first helps when requests wait behind long prefills. First
  check that its sort key is identical on every rank.
- Short open-loop checks overstate gains. Confirm every setting on a full point.

## Keep every rank in step

Every rank of a multi-GPU server must make the same decisions. A rank that decides differently
hangs the next collective. Common causes, with their fixes:
- a per-rank random draw, such as a simulated acceptance length: rank 0 draws and shares the value
  in an existing per-step exchange;
- a scheduler sort key built on a per-rank count, such as a cache match: sort on a rank-invariant
  key;
- two syncs sharing one communication channel: separate them.

When a collective times out, compare the per-rank sizes in the watchdog lines. A rank with a
different size, or one missing from the list, points to the divergent decision.

Check determinism too: serve the same requests twice and compare the outputs bit for bit, also with
one rank delayed. This catches cross-rank races in sharded kernels that other tests miss.

## Price before you build

- Find where GPU time goes first: profile a live server, per stage (`profiling/INDEX.md`).
- Take the batch size, context length, and prefill share from a real full-window log, never a guess.
- Convert a kernel saving into a decode-step saving, then into interactivity, then into the gap at
  that point. That conversion sets the keep bar.
- Check register pressure before a kernel restructure that adds live state.

## Running points safely

These rules are for points of a benchmark client run outside a grade. A task's own persistent
engines, as in the hotswap tasks `benchmarks/serving/vllm-pr` and `benchmarks/serving/sglang-pr`,
run on GPUs outside the run's devices. They are not points and follow the task's README.

- Run every point outside a grade through `lease` on all the devices it uses, so it never overlaps
  a grade or another point. Start each point from one place only.
- Wait until every GPU's memory is nearly free before starting a server: teardown can take minutes.
- Run a hang guard beside every point: the task's own if it ships one, else a watchdog that voids
  the point once the client's output count and the server log both stop moving.
- A void point (hang, crash, collision) is logged as void, never as a number.
