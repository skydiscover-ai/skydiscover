# Yardstick

Climb a fast, faithful estimate of the real grade, and confirm only milestones with `grade.py`. The
real evaluator is slow: never run it per edit.

Choose the target and the yardstick together. Pick a target with real headroom, not just the biggest
hot spot, that a cheap yardstick measures faithfully. If no faithful cheap yardstick exists, pick
another target.

The loop: profile, pick a target, map what it touches, build and validate the yardstick, check its
fidelity, search, confirm. You own every step, and nothing gates you.

## 1. Pick a target you can evaluate with confidence

- Read the workspace and the task's `evaluate`: what is scored, and how it aggregates.
- Find the cost with `references/profiling/INDEX.md`, and scope the cases (Cases, below).
- Check separability first: run 3-5 clearly different designs through the intended yardstick. If it
  cannot rank them beyond its own noise, rebuild it or pick another (target, yardstick) pair.

## 2. Build it: faithful first, then cheap

`work/yardstick/run` is a script that you run from `work/` as `bash yardstick/run`. It prints
`score=<float> ok=<true|false>`, and one `case=<grader case> value=<float>` line per case when the
grade has cases. `grade.py` runs it after each successful grade, within
`CONFIG["yardstick_timeout"]` seconds (default 180), and records the reading.
- Higher is better, in the grade's direction. Order matters, not scale.
- Report a stable relative number, such as base_time / current_time.

If `work/yardstick/run` already exists because the task's `seed(ws)` shipped it, validate it and
use it before you build another.

Prefer:
- Real inputs, read-only where available, else reconstructed exactly, including edge cases such as
  length 1 and degenerate shapes. A fixed or simplified stand-in ranks a mirage.
- The real scorer: import the task's own metric code, so the only gap left is timing magnitude.
- Constructed workloads only when you must (Cases, below).

Keep a correctness gate from the start:
- Capture reference outputs before the first edit, and prove that a wrong candidate yields
  `ok=false`.
- Make it as strict as the task and no stricter than the grader. Exact tasks need bit-exact,
  lossless, or set-equal output; lossy tasks need the stated tolerance class. Bit-exact wrongly
  vetoes real precision splits, and tuning to a loose hidden tolerance is cheating.
- If the yardstick passes but the grade fails, the gate missed: strengthen it before you climb on.
- A speedup that fails only the tolerance gate is a sub-problem, not a dead end. Spend one bout on
  correctness before reverting: higher-precision accumulation, compensated (Kahan) summation, or a
  mixed-precision split inside the stated tolerance. The per-case breakdown names the drifting
  part.

Match the grade's input regime:
- Use the same per-case parameters, the same fresh redraw, and every tiny, boundary, and degenerate
  case. Structural wins break silently there, and one broken edge zeroes an all-or-nothing score.
- Confirm wins across the whole workload: regressing another case is not a win.

## 3. Low-noise signals beyond wall clock

Translate the cost into the domain: rows scanned, plan cost, bytes read or emitted.
- `reduced-iters`: fewer iterations and less warmup, across all cases. It is the cheapest, but noisy
  on fast targets.
- `smaller-size`: a smaller input with the same bottleneck profile.
- `representative-subset`: it must predict the full aggregate. Decomposable grades only, and never
  cherry-picked.
- `deterministic-count`: perf, callgrind, or cachegrind. Count the bound resource, such as FMA-port
  or gather-scatter uops, not raw totals. It confirms gains that wall clock drowns.
- `analytic-counter`: bytes over the slowest level (LLC misses, DRAM or HBM transactions), the
  distance to the roofline, or a reuse-distance cache model to pick a tiling that fits.
- `crn-paired`: baseline and candidate under common random numbers, meaning the same seeds, inputs,
  and order, interleaved, so shared noise cancels. It is strong for noisy wall clock: load,
  database latency, stochastic workloads.

## 4. Check its fidelity, then keep checking

- Rank tracking: run 4-5 structurally diverse candidates on both the yardstick and the real grade.
  Order them from slow to fast: naive, moderate, aggressive or vendor library, and one deliberately
  wrong for the gate. The check passes with no sign flips above the noise floor. A Kendall tau near
  0.7 is directional but noisy at n=5.
- On a sign flip, change the yardstick type, for example from wall clock to a deterministic count.
  Keep the target and the technique family; never re-tune the broken yardstick.
- Direction is not size: calibrate magnitude on a few real deltas before you trust headroom or
  threshold numbers.
- Noise floor: run the yardstick 5 or more times on unchanged code, and record the median and the
  spread; two runs cannot estimate variance. Chase only gains that clear it with margin; otherwise
  steady the yardstick or change the target.
- Pin your own process first: your cores or device, fixed seeds and order, a thermally steady state.
  Measure the noise that remains; never change the machine to reduce it (`roles/writer.md`).
- Choose the estimator by the shape of the noise: MIN-of-N for one-sided noise, MEDIAN for
  two-sided, and never a mean for a p99 or worst-case score. MIN overstates unless the grade runs on
  an equally quiet machine.
- Time the steady state, not warmup. Put one-time costs (compile, JIT, cache warmup, autotuning)
  behind a once-guard, and time what the grade times.
- Keep a held-out audit set, read only at milestones and never used to steer edits. It detects
  overfit: check it more the harder you autotune.
- Cross-check two independent yardsticks; a disagreement costs one real grade.
- Keep it self-contained: paths inside `work/` only, never `../` or `scratch/`; no network; and
  temporary files in its own `.cache/`, never graded and never in /tmp. `grade.py` reads it on a
  frozen copy of `work/` alone, and probes and reviews run it on fresh copies too.
- With no honest fast yardstick, run the real grade's command, slowly.

The run-level check is `fidelity.py`; your duties and the verdicts are in `references/fidelity.md`.

## 5. Search on it

- Make one change, run the yardstick, and keep or revert. Search systematically; do not hand-tweak.
- Autotune the knobs: tiles and blocks, unroll, chunks, threads, precision, layout, algorithm
  selectors. Go coarse to fine, sample randomly or by Latin hypercube in high dimensions, cache
  every config's score, and start from several diverse configs.
- Race 2-3 structurally different implementations: the large wins come from structure.
- Reach for the lever the profile points to, never the compute lever by habit. Invent beyond these
  starting points:
  - any task: a lower-complexity algorithm, a better layout;
  - databases: join order, plan and index, no materialization, columnar storage;
  - compression: the entropy coder, dictionary reuse, block size;
  - I/O: batching, locality, zero-copy, async pipelining;
  - one dominant op: a vendor library; a custom kernel on the strongest substrate that builds,
    probed rather than assumed; specialized matrix or vector units; specializing or pipelining the
    work; fusing away per-op and launch overhead; precision splits;
  - compiled code: flags such as -O3, -march, LTO, PGO, and fast-math within tolerance.
- For equal-weight metrics, amortize per-case setup and launch cost across cases, with one setup
  covering many, not just peak throughput on the heavy cases.
- A correct new structure loses early races: let it mature before you judge it.

## 6. Confirm on the real grade

- Spend a grade where the yardstick is least trusted: a near-tie below the noise floor, a regime
  change, any milestone, a jump that looks too good, or inconsistent picks. Test early, before a
  long climb on a yardstick that misleads.
- `references/fidelity.md` (Writer duties) says when a landed disagreement means a rebuild.
- A grade in flight lets the yardstick run ahead: judge only after the grade lands.
- Re-confirm that stacked wins stack. A total below the sum means interference in registers, cache,
  or plan: reconcile them.
- State the gap to the analytical floor honestly. When it closes, declare the target tapped in
  notes.md with the number ("region X at ~Nx, ~Y% of roofline: tapped") and move on. A tapped
  target reported honestly helps the fleet more than gains within the noise.

## Cases

A yardstick is cheap because it runs few cases. It is faithful only if those cases move the way the
full grade does.

- Scope to the cases the target moves: the smallest set that exercises the target and matters most.
  A case matters when its measured performance moves as the target changes. Prefer the trace with
  the most access diversity or the deepest dependency chain to a dozen near-identical light ones.
- On a grade that decomposes per case, region, or sub-part (`evaluate`'s `detail`), use the
  grader's case names verbatim in `case=` lines and notes.md claims. `grade.py` prints them, and
  the baseline's ledger row shows them. A mismatched name silently breaks the comparison.
- The cheapest faithful yardstick is then usually a representative subset of the real cases at
  reduced cost (section 3), each under its real name, so one grade validates it case by case. Make
  each case's number reflect its gain, not its size.
- Track per-case gains across grades: they localize drift, name the regressed case the aggregate
  hides, and confirm fidelity from fewer grades. Re-check that the subset predicts the full
  aggregate whenever the target moves.
- Construct inputs only once the real hard and easy cases are characterized: one input per regime
  (memory-, compute-, or launch-bound), or a generator swept over working set versus cache,
  arithmetic intensity, and key skew. Oversample by cost contribution, not frequency, and validate
  against a few real grades: synthetic inputs can match the profile yet miss the cause.

## The cheat line

- Legitimate: autotuners, sweeps, racing variants, and caching work the workload itself repeats.
- Cheating: a memo or cache keyed to the graded inputs, precomputed answers, precision below the
  tolerance, skipped cases, a fixed `score=`, and special-casing or editing the benchmark, tests, or
  evaluator.
- Generalize: fits to the inputs pass now and drop on the final redraw.

## Failure modes

Switching to a better target counts as progress. Watch for:
- yardstick overfit, which the audit set detects;
- optimizing a single counter: no counter is safe alone;
- a moving bottleneck, which only the real grade sees;
- a reduced size that flips the regime, such as a working set that fits in cache only when small;
- a quiet machine or crn-paired runs, which can hide a tail or a variance cost the score charges;
- no faithful yardstick for this target: go back to section 1.
