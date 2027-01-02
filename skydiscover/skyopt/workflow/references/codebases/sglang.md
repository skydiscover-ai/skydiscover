---
name: sglang
description: >-
  SGLang's own code conventions, condensed from its .claude/rules and .agents/skills: Python style,
  data and env-var rules, the frozen large classes, kernel placement and benchmarks, comments,
  tests, evals; then the reach and trade-offs of changes on ROCm. Read when your work/ changes
  SGLang code; follow them in code you add or change, not in code you leave alone.
---
# SGLang Code Conventions

Condensed from SGLang's `.claude/rules/` and `.agents/skills/` (main, commit f82af9c). The grade
does not check style. These rules keep a winning diff reviewable and upstreamable, and the deslop
pass holds the crown to them.

Apply them to lines you add or change. Leave untouched code as it is: existing `@dataclass`, raw
env reads, and long files stay. When the task's tree predates a layout named here, follow the
tree's own layout.

## Python

- Prefer stateless functions and immutable data: pass inputs in, return outputs.
- Compute a value whose inputs never change (constructor args, server args, env) once in
  `__init__`, under a meaningful name (`self.mtp_enabled`). If you can't name it, don't cache it.
- Keep functions under about 100 lines and files under about 2,000. The main function of a unit
  reads like pseudocode, with the detail in named helpers.
- No mixins: hold a collaborator, or call a plain function.
- Methods are protected (`_name`) unless a caller needs them.
- Call functions of two or more arguments by keyword.
- Pass the values a callee needs, not `ModelRunner` or `Scheduler`. If you must pass the big
  object, the callee reads from it and returns results; it never writes fields back.
- New data containers are `msgspec.Struct`, not `@dataclass` or attrs.
- No defensive `getattr(obj, "f", None)` or `hasattr` on fields that always exist. Narrow with
  `isinstance`, or always set the field (to `None` if need be) and test it against `None`.

## Hot objects with special rules

- **ScheduleBatch fields are rebound, never mutated in place.** No `.append`/`.extend`, no `+=`,
  no `.add_()`/`.fill_()`, no slice assignment: build the new value and assign it
  (`self.seq_lens = self.seq_lens + 1`). The overlap scheduler and `copy()` rely on old objects
  staying frozen.
- **`ForwardBatch.init_new` treats the ScheduleBatch as read-only.** Per-forward overrides go
  through its keyword parameters.
- **`model_runner.py` is frozen: orchestration only.** Each statement constructs
  (`init_<thing>`), wires, delegates to a collaborator, or selects and orders those calls. Domain
  logic goes into a collaborator in its own module. `Scheduler` and `TokenizerManager` `__init__`
  follow the same style.
- **Speculative decoding names** (`srt/speculative/`, its attention backends, metrics, IPC fields):
  - verbs drop `-ed`;
  - the extra token is `bonus_token`;
  - `accept` counts the bonus token, `correct` does not (`accept_rate` and `accept_length` follow
    the papers);
  - `num_` marks counts, `_ct` counters, and `_rate` rates;
  - drop the `_token_ids` suffix inside spec code.

## Environment variables and flags

- Every SGLang-owned knob is an `EnvField` on `Envs` in `srt/environ.py`, typed `EnvBool`,
  `EnvInt`, `EnvFloat`, `EnvStr`, or `EnvTuple`, and read with `envs.SGLANG_FOO.get()`. Never add a
  new `os.getenv("SGLANG_...")`.
- External variables (`NCCL_*`, `HIP_*`/`ROCR_*`, `CUDA_*`, `TORCH_*`, `HF_HUB_*`, `RANK`, ...)
  stay plain `os.getenv`.
- Names start with `SGLANG_`, then a verb:

  | Verb | Meaning |
  |---|---|
  | `ENABLE_` | feature on/off |
  | `DISABLE_` | kill switch |
  | `USE_` | which backend |
  | `FORCE_` | override autodetection |
  | `OPT_` | performance toggle |
  | `LOG_`, `DEBUG_`, `TEST_` | logging, debugging and test hooks |

  `DISABLE_X = EnvBool(True)` is forbidden: it reads as a double negative.
- Renaming a variable goes through a `*WithAlias` entry, never a silent rename.
- A user-facing, per-deployment knob is a `server_args.py` flag. An expert toggle, A/B kill switch,
  or test hook is an env var. Pick one surface: never a flag that only forwards to an env var.

## Kernels

- Callable kernels live under `sglang.kernels.ops.<group>`. Groups are by computation, not by model
  or GPU: `gemm`, `moe`, `attention`, `sampling`, `layernorm`, `communication`, `kvcache`,
  `quantization`.
- A fused op belongs to its whole contract:
  - anything with a cross-rank collective is `communication`;
  - an op with quant fused into its output stays with the producer (norm+quant in `layernorm`, a
    GEMM with a quant epilogue in `gemm`);
  - RoPE stays in `attention`.
- Model-specific files and tuning data sit inside a group, never directly under `ops/`.
- Register the public entry point in its group.
- Keep tuning files next to the GEMM that loads them.
- Keep relocation commits separate from semantic changes. SGLang's `mechanical-refactor-verify`
  skill can replay a move byte for byte, so the review only has to read the semantic diff.
- Benchmark with cold L2: flush, or rotate inputs well past L2. `marker.do_bench` does it by
  default. A hot-L2 number counts only when the working set dwarfs L2 or serving really is hot, and
  the reason is stated.

## Comments

- One or two lines, in ASCII English, attached to the line they constrain.
- Write only what a reader cannot see from the code:
  - a constraint shared with another side (a kernel's layout, an IPC schema);
  - units and tensor layout the name cannot carry;
  - where a magic number came from (hardware, a measurement, or "arbitrary");
  - a workaround, with its upstream issue and the condition for removing it;
  - a contract that is a decision (what `None` means).
- Never write:
  - prose restating the next line, or `# Step 1:` over straight-line code;
  - history (that is `git log`) or why the change was made (that is the PR body);
  - `Args:`/`Returns:` blocks on internal helpers;
  - an unowned `TODO`: write `TODO(<handle>)`.
- A comment-only cleanup removes multi-line prose blocks and leaves one-line comments alone. You
  change a line, you own its comment.

## Tests

- A new test case must answer: "what future diff turns it red?" It qualifies when it:
  - guards a real bug (it fails before the fix and passes after);
  - pins a derived property (boundary math, an invariant, protocol semantics);
  - defends bookkeeping that is easy to forget (registry completeness, a field's lifecycle).
- No happy-path tautologies, no tests that mirror the implementation, and no stress loops that
  cannot hit the bug.
- Add to an existing file in the same subsystem unless the test needs a different fixture.

## Accuracy and serving setup

- For an accuracy claim in an upstream SGLang PR, measure with `sgl-eval`, run from its own
  virtualenv with the model's recommended sampling, never with `run_eval`, `lm-eval`, or a hand
  scorer. Inside a run, the task's accuracy gate decides, so check accuracy with the gate's own
  harness (inferencex-agentx gates on InferenceX's lm-eval GSM8K). Compare only scores from the
  same harness and settings.
- The model's `docs/cookbook/` page is the deployment baseline. Configs under `test/` pin CI runs,
  not advice: say which cookbook flags you diverge from.

## Changes on ROCm

The grade measures speed. A reviewer also asks what else a change touches, what it costs, and
whether it holds on the next model, workload, or parallel layout.

| Reach | Typical code | Affects |
|---|---|---|
| Model | the model's own files, and kernels, configs and tuning files only it uses | this model |
| Platform | branches under `is_hip()`, ROCm attention and MoE backends, AITER call sites | every model on ROCm |
| Shared | `srt/managers/` (the scheduler), `srt/model_executor/`, `srt/mem_cache/`, `srt/speculative/`, shared layers, anything the CUDA path runs | every model on every platform |

- Keep a change at the narrowest reach that still delivers it. Gate a model or platform change
  behind `is_hip()`, a shape check, or an environment switch (Environment variables and flags,
  above), on by default only where it was measured.
- A change at shared reach needs a gain on an end-to-end point, not only on a yardstick, and a test
  on another model or backend that runs the same code. A scheduler change also needs the rank
  checks in `references/serving.md` (Keep every rank in step).
- Host-side savings can vanish behind the overlap scheduler, which already runs the host ahead of
  the GPU. Check that the host is on the critical path before counting one.
- Note each change's reach in notes.md.

Three trade-offs most often fail review. None is forbidden: weigh them openly, and write in
notes.md what you chose and why.
- **Resident memory for speed.** A second copy of a weight, replicated experts, or an unsharded
  copy of a sharded tensor comes out of the KV cache, which agentic and long-context traffic
  usually binds on first. Prefer one copy. When a change holds more, report the KV cache capacity
  before and after (the server's startup log prints it), and measure on the target workload.
- **Choices fitted to one workload.** Configs keyed on what the model, GPU, and layout fix (M, N,
  K, dtype, head counts, TP size, library version) carry over. Choices derived from one trace set,
  such as which experts its tokens route to, read as fitted: show that they hold on other traffic.
- **Fixed shapes.** A kernel written for one GPU count, page size, or batch width stops applying
  when the deployment changes. Take such values as parameters, or key them in a tuning table that
  falls back to the default path.

For a ROCm kernel, look in AITER first (`references/profiling/hardware/amd-gpu.md`, AITER first).
