# Task

A task is a directory in the plain Python evaluator layout of `skydiscover optimize`
(`benchmarks/README.md`). SkyOpt does not take the containerized `evaluator/` layout or Harbor
tasks. `start.py` takes the task's path.

```
<task>/
    evaluator.py           evaluate(path) grades the code and returns its metrics
    config.yaml            prompt.system_message states the goal
    initial_program.<ext>  the starting code, when the task is one file
```

A single-file task also runs under every `--search` algorithm. A codebase task runs under
`/skyopt`, and under `skydiscover optimize` only when its `evaluate` also grades one file, as
hotloop's does.

## A minimal evaluator

This one grades `initial_program.py`: the score is runs per second, and the output must match
`expected.txt`.

```python
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = {"timeout": 600}  # seconds one grade may take


def evaluate(program_path):
    t0 = time.perf_counter()
    run = subprocess.run([sys.executable, program_path], capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    if run.returncode != 0 or run.stdout != (HERE / "expected.txt").read_text():
        return {"combined_score": 0.0, "error": "wrong output"}
    return {"combined_score": 1 / seconds, "seconds": seconds}
```

`config.yaml` states the goal:

```yaml
prompt:
  system_message: Make initial_program.py faster. Its output must not change.
```

A task that is a whole codebase keeps its code in the task directory, here `code/`, and defines
`seed(ws)`, which copies that code into the workspace `ws`. With the imports above and `shutil`:

```python
def seed(ws):
    shutil.copytree(HERE / "code", ws, dirs_exist_ok=True)


def evaluate(ws):
    t0 = time.perf_counter()
    run = subprocess.run(["make", "bench"], cwd=ws, capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    if run.returncode != 0:
        return {"combined_score": 0.0, "error": run.stderr[-2000:]}
    return {"combined_score": 1 / seconds, "seconds": seconds}
```

When `evaluator.py` defines `seed(ws)`, it wins: `evaluate` gets the workspace, and an
`initial_program` file beside it is only what `skydiscover optimize` passes. A fuller example, with
a seed, a pregate, per-case detail, perturbed inputs, and coverage regions, is `benchmarks/hotloop`.

## Rules

- The starting code is the `initial_program` file, or what `seed(ws)` copies into `ws`. Writers
  edit copies of it.
- `evaluate(path)` grades the code and returns a dict of metrics, or an `EvaluationResult`;
  anything else fails the grade. `path` is the workspace's copy of the `initial_program` file, or
  the workspace itself when the task has a `seed(ws)`.
- `combined_score` is the score. The other keys are the grade's `detail`, so a key `ok` is
  `detail.ok` in the ledger and in this kit. `ok: false` fails the grade. With no `ok` key, the
  grade fails on `validity` 0 or -1, on `timeout: true`, or on an `error` other than None or an
  empty string, so `error: false` fails too. Return `combined_score` 0 on any failure, because
  `skydiscover optimize` counts an error as a failure only at score 0.
- Higher must be better, and the score must be strictly positive: report base/latency (a speedup)
  or a throughput, never -latency. Fidelity, the noise model, and the overfit check all work in
  ratios.
- A compiled or installable codebase builds and imports from `ws` itself, as in
  `PYTHONPATH=<ws> python -m <module>`, never through a console script or an installed copy. The
  copy has no .git, so set `SETUPTOOLS_SCM_PRETEND_VERSION`.
- Each grade runs on a fresh copy at a new path, with its own `$TMPDIR` that is removed with it.
  Keep build caches under `$SKYOPT_CACHE`, one directory per device that lasts the run, never in
  `ws` or a temp dir. For example: `CCACHE_DIR=$SKYOPT_CACHE/ccache` with `CCACHE_BASEDIR=<ws>` and
  `CCACHE_NOHASHDIR=1`, or `bazel --output_base=$SKYOPT_CACHE/bazel`.
- `$SKYOPT_STATE` is one run-scoped directory the grader may keep its own state in, such as the
  seed's reference outputs, recorded on the seed's grade. Every device shares it, and it is kept for
  the run. Only grades of the seed write it; every other grade gets a fresh copy, removed with it.
  Finalize starts its own, empty, and grades the seed first to fill it.
- A grade inherits the environment `start.py` recorded, so set the build's own variables (`CFLAGS`,
  `MAKEFLAGS`) explicitly. On CPU, a grade runs on its slot's core set.
- An exact grader, such as one that counts instructions, also builds and runs at fixed-length paths
  it owns. The length of a path or of the environment shifts the count.
- Time the steady state: run the measured workload once, untimed, first. A first-run compile, JIT,
  or autotune inside the timed part makes one grade slow and inflates the run's noise past any gain.
- A server grade, such as an inference engine, a database, or a web service, binds a free port by
  binding to port 0. It passes the port to both server and client, and checks that its own server
  answers. Never use a fixed port: parallel grades, finalize's lanes, and writers' servers share the
  host.
- Processes a grade starts die with it, even ones that leave its process group: SIGTERM first, then
  SIGKILL 10 seconds later, so a server runs its own cleanup.
- Containers do not: `evaluate` stops each one it starts, in a `finally`, before the timeout.
- A grade runs `evaluator.py` under `python -I`: it imports from its own directory and
  site-packages, not from `PYTHONPATH`, which reaches only the processes it starts.
- Run the graded code in its own process, as the minimal evaluator does. Code that `evaluate`
  imports runs inside the grade and can print a result of its own.
- `evaluate` never writes the task directory: `grade.py` and `finalize.py` refuse to run once it
  changes.

## On GPUs, TPUs, and Trainium

- `start.py` finds the accelerators itself: NVIDIA (`nvidia-smi`), AMD (`amd-smi`, else
  `rocm-smi`), AWS Neuron, or TPU. There is nothing to configure.
- Each slot gets its own device, and its grades are pinned with the vendor's own variables, by
  UUID where the GPU has one: `CUDA_VISIBLE_DEVICES`; `ROCR_VISIBLE_DEVICES` and
  `HIP_VISIBLE_DEVICES`; `NEURON_RT_VISIBLE_CORES`; or TPU's per-process chip bounds.
- A grade that starts a container passes its pin through: every GPU device goes in, and so do the
  pin variables in its environment (`docker run -e CUDA_VISIBLE_DEVICES`, or `-e
  ROCR_VISIBLE_DEVICES -e HIP_VISIBLE_DEVICES`). Never map the `gpus` ids yourself: runtimes number
  GPUs in their own order, and on AMD, HIP's order is not amd-smi's.
- Writers profile with their vendor's tools: `references/profiling/hardware/`.

## Optional parts

A CONFIG key this table does not list draws a warning: nothing reads it.

| Part | Read by | Meaning |
|---|---|---|
| `CONFIG["timeout"]` | every grade | seconds one grade may take (default: `config.yaml`'s `evaluator.timeout`, else 600) |
| `CONFIG["yardstick_timeout"]` | grade.py, fidelity.py | seconds one yardstick reading may take (default 180); raise it when readings queue for a shared engine |
| `CONFIG["noise_threshold"]` | start.py, grade.py, fidelity.py, status.py, finalize.py | the metric's relative noise, measured before the run; the default is 1%; for an exact grader, how far a no-op edit moves the score; the crown ignores smaller gains, and `start.py` grades no replicate when it is set |
| `CONFIG["reverify_n"]` | finalize.py | grades of the pick and of the control's best (default 3, never fewer) |
| `CONFIG["reverify_topk"]` | finalize.py | top fleet states it considers for the pick; with a control, its near-tie scan re-grades the close ones (default 1) |
| `CONFIG["snapshot"]` | grade.py | `max_bytes` caps one state (default 2 GiB; all retained states, 10 times that); `ignore` globs are skipped, and a leading `/` anchors one to the root; `keep` globs are copied and hashed whatever else excludes them, even inside an excluded dir (anchor one, as in `/lib/*.so`, to leave a venv's files out); VCS, venv, and cache dirs, a top-level `build/`, `_build/`, or `dist/`, and build outputs (`.so`, `.o`, ...) are never part of a state unless kept, so a seed that ships compiled files needs a `keep` glob for them; a link that leaves the tree is hashed by its target path and, for a file, the file's size and mtime, never its contents |
| `CONFIG["fidelity"]` | fidelity.py | the keys below |
| `CONFIG["diffs"]` | finalize.py | `{file: directory}`: beside `patch.diff`, publish each directory's changes as `file`, with paths relative to it, for example one pull request per repository the state holds |
| a `profiling/` folder | the lead | profiling notes the lead hands each writer |
| a `yardstick/` that `seed(ws)` writes | writers | a ready-made yardstick writers validate and start from; fidelity still checks it |
| `pregate(path)` | every grade | a cheap check before `evaluate`: `{"ok": false, "detail": ...}` fails the grade at once; it cannot share `evaluate`'s build, so give it one only when its own build is cheap |
| `evaluate(path, fresh=True)` | finalize.py | redraws random inputs and reports `detail.input_seed` or `detail.input_sig`; without it, finalize grades the inputs the fleet saw |
| `evaluate(path, gpus=...)` | every grade | the accelerator ids the grade is pinned to, several when one grade needs several devices (SKILL.md, Step 2); absent on CPU core sets and for `start.py`'s baseline, which sees every device; `pregate` gets them too |
| `perturbed_inputs()` | finalize.py | 2+ `{name, env}` transforms for the overfit check; without it, there is no overfit check. Under a transform, score the state against the seed measured under the same transform, as hotloop does: finalize compares it with the seed's normal grades |
| `detail.perturbed` | finalize.py | `evaluate` sets it to true under a transform; a candidate that fails a transform returns `ok: true` with `combined_score` 0, since `ok: false` reads as the transform never reaching the grader |
| `detail.per_case` | fidelity.py, status.py | one `{case, value}` row per graded case, higher is better |
| `detail.gamed` | grade.py, finalize.py | true when the evaluator caught gaming; that state never holds the crown and is never reported |
| `COVERAGE_REGIONS`, or `coverage_regions()` returning it | status.py | `[{"key": "<subsystem or case>", "weight": <cost share or None>}]`, keyed by the grader's case names when the grade decomposes; writers key profile.json and their signal.json `region` on them, and status.py lists the unprofiled ones; a large tree needs them |

`CONFIG["fidelity"]` keys:
- `deterministic: true` declares an exact grader: one grade is all a state needs. `start.py`
  grades no replicate, and one grade confirms a win. With inputs that never redraw, one finalize
  grade of each state is final.
- `weight_field`: the per-case cost key, such as `base_time`. It weights coverage and the top-1
  aggregator.
- `confounder_field`: the per-case size key that the per-case lens controls for.
- `case_alias`: `{yardstick case: grader case}` when the names differ.
- `aggregator`, with `trim`: how per-case values make the score, when the fit is ambiguous.
- `tau_floor`, `tau_min_states`, `tau_alpha`: the tau gate's bar (defaults 0.5, 6, 0.05).
