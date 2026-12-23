# SkyOpt Tasks

Tasks for [SkyOpt](../../skydiscover/skyopt/README.md), which speeds up an existing system against its
own trusted evaluator with a fleet of coding agents. Run a task from Claude Code with
`/skyopt <task dir>`, not with `skydiscover optimize`.

| Task | What it speeds up | Score | Needs |
|---|---|---|---|
| [`cpu-smoke/hotloop/`](cpu-smoke/hotloop/) | four C kernels, with bit-identical output | geomean of frozen / candidate instruction count under callgrind | `cc`, `make`, `valgrind` |
| [`inferencex-agentx/`](inferencex-agentx/) (template) | an inference engine serving one model | geomean throughput per GPU on InferenceX AgentX, behind an accuracy gate | GPUs for the model, Docker |

`cpu-smoke/hotloop` is the demo that the SkyOpt quickstart runs for 30 minutes. `inferencex-agentx` is a
template: copy its worked example config, `examples/muse-spark-mi355x/`, and edit it for your model,
engine, and GPUs.

## Layout

```
<task>/
    adapter.py     seed(ws) copies the starting code into a workspace; evaluate(ws) grades it
    prompt.txt     the goal, in a sentence or two
    ...            whatever the grader needs
```

[`skydiscover/skyopt/workflow/references/task.md`](../../skydiscover/skyopt/workflow/references/task.md)
has a minimal adapter and lists the optional hooks.
