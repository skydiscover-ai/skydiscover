# Serving

Tasks that speed up a model server, graded on a serving benchmark. Run one from Claude Code with
`/skyopt <task dir>` ([SkyOpt](../../skydiscover/skyopt/README.md)).

| Task | What it speeds up | Score | Needs |
|---|---|---|---|
| [`inferencex-agentx/`](inferencex-agentx/) (template) | an inference engine serving one model | geomean throughput per GPU on InferenceX AgentX, behind an accuracy gate | GPUs for the model, Docker |

`inferencex-agentx` is a template: copy its worked example config, `examples/muse-spark-mi355x/`,
and edit it for your model, engine, and GPUs.

## Layout

A serving task uses the plain Python evaluator layout (see [`../README.md`](../README.md)). It is a
whole codebase, so its `evaluator.py` defines `seed(ws)` in place of an `initial_program` file:

```
<task>/
    evaluator.py   seed(ws) copies the engine into a workspace; evaluate(ws) grades it
    config.yaml    prompt.system_message: the goal
    ...            whatever the grader needs
```

The [task reference](../../skydiscover/skyopt/workflow/references/task.md) has a minimal
evaluator and lists the optional hooks.
