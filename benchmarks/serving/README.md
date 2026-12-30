# Serving

Tasks that speed up a model server, graded on a serving benchmark. Run one from Claude Code with
`/skyopt <task dir>` ([SkyOpt](../../skydiscover/skyopt/README.md)).

| Task | What it speeds up | Score | Needs |
|---|---|---|---|
| [`inferencex-agentx/`](inferencex-agentx/) (template) | an inference engine serving one model | geomean throughput per GPU on InferenceX AgentX, behind an accuracy gate | GPUs for the model, Docker |
| [`vllm-pr/`](vllm-pr/) (template) | a model served by vLLM, through edits to vLLM's own source | geomean of prefill and decode throughputs over the seed's on a fresh production engine, behind NLL, greedy-decode, and KV-cache gates | GPUs for the model, vLLM |
| [`sglang-pr/`](sglang-pr/) (template) | the same for SGLang, with the aiter kernels it runs | the same, on SGLang | AMD GPUs, SGLang, an aiter checkout |

`inferencex-agentx` is a template: copy its worked example config, `examples/muse-spark-mi355x/`,
and edit it for your model, engine, and GPUs.

`vllm-pr` and `sglang-pr` are templates for the experimental
[hotswap](../../skydiscover/skyopt/hotswap/README.md): writers check each edit in seconds on a
persistent engine, and the result is a pull-request diff.
`python -m skydiscover.skyopt.hotswap.newtask` copies one for another model. Each README lists the
setup steps.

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
