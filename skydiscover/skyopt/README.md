# SkyOpt

**Point a team of coding agents at a system you already have and its benchmark, and they make it
faster.** One true evaluation of a real system can take minutes or hours, so SkyOpt
runs the [DuoDiscover](https://arxiv.org/abs/2610.17184) method: each agent picks a target, builds a
cheap yardstick for it, and climbs the yardstick instead of the slow benchmark. A fidelity test
checks every yardstick against real grades, and only gains that hold up when re-measured are
reported.

It suits a GPU kernel, an inference engine, a database, or a compiler: any code whose evaluator you
trust and whose grade is slow enough that a yardstick saves most of the waiting.

## 🚀 Quick Start

You need Linux, Python 3.10 to 3.13, [uv](https://docs.astral.sh/uv/), and Claude Code. The demo
task also needs at least 4 CPU cores, `cc`, `make`, and `valgrind`.

```bash
uv sync --extra skyopt                   # adds SciPy for the statistics
uv run skydiscover init --agent claude   # wires /skyopt (and /skysynth) into .claude/
```

Restart Claude Code in the same directory, then:

```
/skyopt benchmarks/hotloop for 30 minutes
```

The agents run many shell commands, and Claude Code asks you to approve each one unless your
permission settings allow it. To run without prompts, start Claude Code with
`--dangerously-skip-permissions` in a container or as a separate user (see
[Trust Model](#-trust-model)).

Setup grades the starting code once, which takes about two minutes on the demo. The agents then work
until the deadline, and the run ends by it. Writers wind down early to leave room for the deslop
pass and for finalize to re-grade the best states. On the demo that is about 15 minutes before the
deadline, so give it an hour for a fuller run. If the session ends early, `/skyopt resume <run>`
continues from the run directory.

The result lands in `outputs/skyopt/<slug>_<timestamp>/`, where `<slug>` is the task directory's
name and `<timestamp>` is the run's start time. Finalize prints the folder as `published`. It holds:

| Path | What it is |
|:---|:---|
| `result.json` | The verdict, every re-measured grade, the overfit check, and any alarms, with a `summary` first |
| `best/` | The reported code; absent on VOID |
| `patch.diff` | Its changes against the starting code |
| `candidate.diff` | The changes of the fleet's pick when it is not reported, for debugging only |
| `ledger.jsonl`, `decisions.md`, `learnings.md`, `notes/` | Every grade, the lead's log, the fleet's lessons, and each writer's notes |

## ⚙️ How It Works

The session you prompt becomes the **lead**, the paper's orchestrator. It creates a run
directory, grades the starting code (the baseline), and launches background subagents:

- **Writers** profile the code and each pick a target and a yardstick together. A yardstick is a
  script, `work/yardstick/run`, that estimates the grade quickly. A writer climbs it (edit, run,
  keep or revert) and sends milestones to a real grade.
- The **control** works on the task alone, with no references, skills, or help from the fleet. Its
  best state sets the floor the fleet must beat.
- The **critic** reviews one writer on request, and the **analyst** diagnoses the fleet when a
  trigger fires. Both run once and report to the lead.

Every 5 to 15 minutes the lead reads the digest from `status.py` and acts on it. It spawns, briefs,
and retires writers, hands a confirmed win to another writer to build on (a cross-seed), and seats
a combiner to merge disjoint wins. Writers choose their own targets: the lead never splits the
problem from the top down.

Only scripts record scores. `grade.py` grades a frozen copy of a worker's code in a separate
process, appends one row to the ledger, and reads the worker's yardstick on the same state. Each
device has a grade lock, so grades on one device take turns and grades on different devices run in
parallel. `fidelity.py` compares each writer's yardstick readings with its real grades, by Kendall's
tau among other tests, and gives a fidelity verdict: TRUST (certified), TRUST (provisional),
DISTRUST, or UNKNOWN. A writer whose yardstick stops ranking states like the grade is told to
rebuild it.

At the wind-down, a deslop pass cuts the diff of the crown, the best graded state, to the smallest
clean change that keeps its speed. Then `finalize.py` re-grades the pick, the control's best, and
the seed, and publishes the result with its verdict. The reported number is always finalize's,
never a yardstick reading.

In the `summary`, `verdict` is OK when the fleet's pick beats the floor beyond the 95% confidence
intervals and by more than the task's noise (CONFIG `noise_threshold`, 1% when undeclared). It is
FLOOR when the pick does not, was caught gaming, or collapsed under perturbed inputs, and VOID when
no floor could be graded. The floor is the control's best, or the seed's when higher. `score` is the
reported state's median grade (the floor's on FLOOR, null on VOID), `seed` and `control` are the
medians of the starting code and the control's best, and `vs_control` is WIN, TIE, LOSS, or n/a for
the pick against the control's best.
[`workflow/references/artifacts.md`](workflow/references/artifacts.md) has more on each file.

## 🧩 Writing a Task

A task is a directory in the plain Python evaluator layout of `skydiscover optimize`:

- `evaluator.py`: `evaluate(path)` grades the code and returns its metrics. `combined_score` is the
  score: it must be positive, and higher must be better, such as a speedup or a throughput.
  `"ok": false` or a non-empty `error` fails the grade.
- `config.yaml`: `prompt.system_message` states the goal, in a sentence or two.
- `initial_program.<ext>`: the starting code, when the task is one file. A task that is a whole
  codebase defines `seed(ws)` in `evaluator.py`, which copies the starting code into a workspace.
  Then `seed(ws)` wins: `evaluate` gets the workspace, and an `initial_program` file beside it is
  only what `skydiscover optimize` passes.

A single-file task also runs under every `--search` algorithm of `skydiscover optimize`. A codebase
task runs there only when its `evaluate` also grades one file, as hotloop's does.

[`workflow/references/task.md`](workflow/references/task.md) has a minimal evaluator and the
optional parts: `CONFIG` keys for the timeout, the noise, and finalize's re-grades; a cheap
`pregate`; fresh inputs for finalize; perturbed inputs for the overfit check; per-case detail; and
coverage regions. [`hotloop`](../../benchmarks/hotloop/) is a fuller example. Name anything else,
such as a benchmark command, and the lead wraps it in a task under `.skydiscover/tasks/<slug>/`.

A result is only as good as its task. Check correctness before measuring speed, use the benchmark
owner's own client and settings at a pinned version, and keep fixed everything that defines the
benchmark. A serving task adds rules of its own:
[`workflow/references/serving.md`](workflow/references/serving.md).

## 📦 Included Tasks

| Task | What it optimizes | Needs |
|:---|:---|:---|
| [`hotloop`](../../benchmarks/hotloop/) | The instruction count of four C kernels under callgrind, with bit-identical output. It tests SkyOpt end to end; its scores mean nothing else | `cc`, `make`, `valgrind` |
| [`inferencex-agentx`](../../benchmarks/serving/inferencex-agentx/README.md) | An inference engine serving one model on the AgentX benchmark of [InferenceX](https://github.com/SemiAnalysisAI/InferenceX), graded as InferenceX publishes it: an accuracy gate, then throughput per GPU. The task is a template: one model, engine, and machine go in `config/`, and the worked example serves Muse Spark with SGLang on 8x AMD MI355X | A GPU node, Docker, and the engine's published image |
| [`vllm-pr`](../../benchmarks/serving/vllm-pr/README.md), [`sglang-pr`](../../benchmarks/serving/sglang-pr/README.md) | A model served by vLLM or SGLang, through edits to the engine's own source (and to aiter's, for SGLang), so the diff is a pull request. The grade is prefill and decode throughput over the seed's on a fresh production engine, behind NLL, greedy-decode, and KV-cache gates. Both are templates that `hotswap.newtask` copies for another model | GPUs for the model and the engine; `sglang-pr` needs AMD GPUs and an aiter checkout |

The InferenceX README covers its setup, and its `scripts/launch.sh` starts the lead inside the
engine's container. One grade there holds every GPU, so a control would take grades from the
writers: the launcher runs without one unless you ask for it.

The vLLM and SGLang tasks come with a ready-made yardstick, the experimental
[hotswap](hotswap/README.md). It keeps one engine running and swaps each edit into it, so a writer
reads an edit in seconds instead of waiting for a cold start.

## ⏳ Long Runs

For a run of hours or days, start the lead in tmux on the grading machine:

```bash
prompt='/skyopt <task> with <N> writers and a control for <H> hours'
tmux new-session -d -s skyopt -n lead "claude --dangerously-skip-permissions '$prompt'"
```

- **Keep it alive.** The lead starts `keepalive.sh` only when the run may outlive its session and
  you allowed it at setup. It relaunches `/skyopt resume <run>` whenever no lead runs, and runs
  finalize past the deadline if no session did. It logs to `<run>/keepalive.log`.
- **Watch it.** `bash <kit>/scripts/unattended/digest.sh <run>` prints the latest grades, the
  crown, each writer's stage, and the latest decisions without touching the run. `<kit>` is the
  skill's folder, `.claude/skills/skyopt` after `skydiscover init`.
- **Steer it.** Open a second Claude Code session on your own machine and paste the prompt at the
  end of [`workflow/roles/steerer.md`](workflow/roles/steerer.md), with the host, run directory,
  tmux session, kit path, and goal filled in. Every 10 minutes the steerer clears blocked prompts
  after reading them, keeps the hardware busy, catches hangs, and reports to you.
- **Change course.** Tell the lead a new budget or pool. It runs
  `python -m skydiscover.skyopt.start --run <run> --budget <hours from start> --pool <N>` and
  re-briefs the writers.

Plan the budget in grades, not hours: when one grade takes hours, a short budget lands only a few
grades and is a smoke test. A run costs about the pool size times the budget in agent hours, plus
the control and the lead. The grades run on your own hardware.

| Setting | Default |
|:---|:---|
| Budget | 4 hours (`start.py --budget`) |
| Writers | One per device, less the control's; 3 on a CPU-only machine (`--pool`) |
| Control | On (`--control 1`) |
| Grade timeout | 600 s (`CONFIG["timeout"]`, else `config.yaml`'s `evaluator.timeout`) |
| Noise | Measured from replicate grades, at least 1% unless the task declares `CONFIG["noise_threshold"]` |
| Re-grades in finalize | 3 per state (`CONFIG["reverify_n"]`) |
| Yardstick bar | Kendall's tau of 0.5 over at least 6 graded states (`CONFIG["fidelity"]`) |

## 🖥️ On a GPU Machine

- SkyOpt finds NVIDIA and AMD GPUs, AWS Neuron cores, and TPUs itself. It pins each agent's grades
  to its own devices, by UUID where the GPU has one, with CPUs from the same NUMA node. To keep a
  run to some GPUs of a shared machine, set `CUDA_VISIBLE_DEVICES`, or `ROCR_VISIBLE_DEVICES` or
  `HIP_VISIBLE_DEVICES`, before you start Claude Code.
- Each agent gets as many GPUs as one grade needs. One 8-GPU node runs 7 one-GPU writers and a
  control, or 3 two-GPU writers and a control. When one grade needs the whole node, every agent
  shares it and grades take turns; other GPU work goes through `lease.py`, which holds the same
  locks.
- When the stack ships as a container image, run Claude Code and SkyOpt inside one long-lived
  container of that image with every GPU passed in, so grades use the image's own libraries. As
  root, Claude Code needs `IS_SANDBOX=1` to run without permission prompts.

## 🔒 Trust Model

Scripts own the trusted record, `<run>/trusted/`, and grade a frozen copy of the code. `grade.py`
and `finalize.py` refuse to run once the task directory changes. The guard hooks stop common
mistakes, such as an agent writing the trusted record, the task, or SkyOpt itself. They are not a
sandbox: the agents and the graded code run as your user. A plain finalize grades every state it
reports itself, on copies checked against their recorded hashes, with task state of its own.
`finalize.py --resume` also trusts the grades a killed finalize logged, so use it only for a stop
you caused. Graded code built to tamper, such as a process that outlives its grade, can still forge
a result, and `keepalive.sh` restarts Claude Code with its permission prompts turned off: run
untrusted code and unattended runs in a container or as a separate user that can write only the
project.

The guards stay on while a run is live, which lasts until finalize.py publishes its result. To
release a run you abandoned, resume it (`/skyopt resume <run>`), finalize it with the run's
interpreter (`run.json`'s `python`, usually `uv run python -m skydiscover.skyopt.finalize <run>`),
or delete its directory from a terminal outside Claude Code. The guard blocks that delete inside
Claude Code.

## 🤖 Claude Code

SkyOpt runs only in Claude Code, because the lead needs background subagents it can message and
the hooks that keep them working. `skydiscover init --agent claude`, or plain `skydiscover init`
with Claude Code on PATH, links `.claude/skills/skyopt` and wires the hooks into
`.claude/settings.local.json`. You can also install it as a Claude Code plugin:

```
/plugin marketplace add skydiscover-ai/skydiscover
/plugin install skyopt
```

The plugin does not install the Python package whose scripts grade and finalize. Also run
`uv pip install 'skydiscover[skyopt] @ git+https://github.com/skydiscover-ai/skydiscover'`, or
`uv sync --extra skyopt` in a checkout.

## 🗂️ Repository Layout

| Path | What it is |
|:---|:---|
| [`workflow/`](workflow/) | The `/skyopt` skill: [`SKILL.md`](workflow/SKILL.md) (the lead's procedure and its terms), `roles/` (one brief per agent), `references/`, `hooks/`, `scripts/`, and `adapters/` (the plugin's `/skyopt` command) |
| `start.py`, `seed.py`, `grade.py`, `lease.py`, `fidelity.py`, `status.py`, `finalize.py` | The scripts the agents run as `python -m skydiscover.skyopt.<name>` |
| [`core/`](core/) | The modules those scripts share, listed below |
| `core/ledger.py`, `snapshot.py`, `task.py`, `proc.py`, `devices.py`, `_runner.py` | The run record and how a grade runs: the ledger, frozen states and their diffs, the task's evaluator, child processes, device pinning, and the grade child |
| `core/instrument.py`, `stats.py`, `lenses.py`, `rank.py` | Yardstick fidelity: a yardstick's readings, the statistics, and the lenses that compare readings with real grades |
| `core/triggers.py` | The lead's digest: the fleet triggers `status.py` prints |
| `core/superset.py`, `publish.py` | Finalize's output: the WIN, TIE, or LOSS against the control, and the published folder |
| `core/install.py` | What `skydiscover init` does for `/skyopt` |
| [`hotswap/`](hotswap/README.md) | The persistent-engine yardstick for vLLM and SGLang, with its correctness gates, `selftest`, `newtask`, continual compilation, `prcheck`, and `aiter_swap` |
| [`../../benchmarks/`](../../benchmarks/) | The tasks: `hotloop/`, `serving/`, and every benchmark with a plain Python evaluator |

A run lives in `.skydiscover/skyopt-<slug>-<timestamp>/`, or under `$SKYDISCOVER_RUNS` when set:

| Path | What it is |
|:---|:---|
| `run.json` | The task, budget, pool, devices, deadline, interpreter, and package path |
| `decisions.md` | The lead's log, one line per decision; read its tail first |
| `learnings.md`, `research/` | The fleet's lessons and the lead's research notes |
| `workers/<id>/` | One writer: `brief.md`, `notes.md`, `signal.json`, and its code in `work/` |
| `control/` | The control's code |
| `trusted/` | Written only by scripts: the ledger, the crown, the seed tree, graded states, and the grade locks |

## ✍️ Citation

If you use SkyOpt, please cite:

```bibtex
@misc{agarwal2026duodiscover,
  author        = {Shubham Agarwal and Akshat Gupta and Mike Heddes and Dilara Soylu and Rui Meng and Patrick Tser Jern Kon and Jiefeng Chen and Mert Cemri and Shu Liu and Abe Gonzalez and Akanksha Jain and Bhavana Dalvi Mishra and Linfeng Song and Vilobh Meshram and Xiangru Tang and Jinsung Yoon and Aditya Parameswaran and Ion Stoica and Vahab Mirrokni and Burak Gokturk and Parthasarathy Ranganathan and Tomas Pfister and Nanyun Peng and Chun-Liang Li},
  title         = {DuoDiscover: Scaling Autonomous Discovery Beyond the Evaluation Bottleneck},
  year          = {2026},
  eprint        = {2610.17184},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.17184}
}
```
