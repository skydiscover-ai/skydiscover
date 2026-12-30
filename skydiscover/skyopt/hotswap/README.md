# hotswap

**Experimental.** hotswap has not been run on GPUs since its latest cleanup. [VALIDATION.md](VALIDATION.md) holds the earlier evidence, from AMD MI355X GPUs.

hotswap is an open-source take on the continual compilation of Together AI's
[Together Compiler](https://www.together.ai/blog/together-compiler-continual-compilation-for-ai-inference)
(TKCC). It keeps one vLLM or SGLang engine running and swaps each edit of the engine's source into
it, so a SkyOpt writer checks an idea in seconds instead of waiting for a cold start. Correctness
gates check every reading. A selftest measures whether hot swaps can be trusted on a new model,
engine version, or GPU. `continual` re-optimizes the engine's code whenever the traffic shape
changes. Every result is a clean diff of vLLM or SGLang, ready to open as a pull request.

Use it when the system you optimize is a vLLM or SGLang deployment. The gain grows with what a cold
start costs. On the trusted full-model rows of [VALIDATION.md](VALIDATION.md), a grade costs 3.9 to
11.7 submits on vLLM and 2.5 to 3.2 on SGLang.

## Day 1: a new model, engine version, or GPU

Run these from the repository root in the engine's environment, with SciPy installed there for
SkyOpt's statistics (`pip install scipy`). Start Claude Code for `/skyopt` there too: every grade
starts the production engine with the Python the lead picks. When the engine ships as an image, run
them inside one long-lived container of it with every GPU passed in ("On a GPU Machine" in the
[SkyOpt guide](../README.md)). Pin each command's GPUs with `CUDA_VISIBLE_DEVICES`, or
`ROCR_VISIBLE_DEVICES` on AMD. Arguments after `--` go to the engine's server, such as its
tensor-parallel size; give both commands the same ones. Replace each capitalized path with an
absolute one: the yardstick runs from the workspace.

```bash
# 1. Can hot swaps be trusted here? Starts a persistent and a fresh engine; exits 1 if not.
python3 -m skydiscover.skyopt.hotswap.selftest /tmp/hs-check --engine vllm --model MODEL
# 2. A SkyOpt task for the model, with the limits the report measured.
python3 -m skydiscover.skyopt.hotswap.newtask vllm-mymodel --engine vllm --model MODEL \
    --selftest /tmp/hs-check/selftest/report.json
```

`newtask` copies [`vllm-pr`](../../../benchmarks/serving/vllm-pr/README.md), or
[`sglang-pr`](../../../benchmarks/serving/sglang-pr/README.md) with `--engine sglang`, to
`benchmarks/serving/vllm-mymodel` and prints the next steps. The template's README explains them:
copy the installed package for the agents to edit, run the task's setup, start the persistent
engine, and run `/skyopt` on the task with the remaining GPUs visible. `--engine sglang` needs AMD
GPUs and aiter installed from a source checkout.

When the verdict is "does not start" or not trusted, or with `--no-yardstick`, newtask makes a
grades-only task. It has no yardstick, and every reading is a grade, as plain SkyOpt runs it.

When the verdict is trusted, newtask's task checks edits on the full engine and grades them. The
templates were built for Qwen3-30B-A3B-Instruct-2507 on an AMD MI355X, and their fast engine serves
16 of Qwen3-30B-A3B's 48 layers. [VALIDATION.md](VALIDATION.md#fast-tier-depth) calibrated that
depth for that model only, by Kendall tau over 10 vLLM and 12 SGLang candidates. No shipped tool
calibrates another model. To add a fast engine of `N` layers, start it on its own copy of the
pristine tree (`TREE_FAST`) with the task's workload file (`W`), as the template's README does:

```bash
python3 -m skydiscover.skyopt.hotswap.engine start STATE_FAST --tree TREE_FAST --model MODEL \
    --layers N --capture-for W
export HOTSWAP_STATE_FAST=STATE_FAST
```

`work/yardstick/run fast` then uses it; without one, it says so. `selftest --layers N` checks that
swaps on that engine can be trusted. It does not check that the engine ranks ideas as the full
model does.

## How a swap works

A candidate is an edited copy of the engine's source tree, as a pull request changes it
(`diffpatch.py`), or one Python file whose `PATCHES` list the attributes it replaces (`patch.py`).
A submit swaps it in on every tensor-parallel rank, captures the CUDA graphs again, and reads the
workload between two readings of the seed, so drift cancels. Weights, the KV cache, and compiled
kernels stay loaded. It prints candidate over seed for each case (`prefill_<tokens>` or
`decode_c<users>`), then their geometric mean:

```
case=decode_c1 value=RATIO
score=GEOMEAN ok=true
```

With `ok=false`, a line above the score says why: `refused:` for a gate it failed, `error:` for an
edit no swap reaches or a failed submit. Python edits swap in place, and so do the engine's
tuned-config files and new modules, which a swap writes into the live tree with a journal that the
next start uses to undo a crashed swap. No swap reaches these edits, so a submit prints `error:`
with the reason, and only a grade measures them:

- non-Python sources (C++, CUDA, HIP), except aiter's JIT modules on SGLang;
- a changed class header (bases or decorators);
- a new decorated class;
- a changed or removed statement that does more than bind names, at the top level or in a class
  body;
- a field of a class that a decorator, metaclass, or NamedTuple base builds when the class is
  made, such as an Enum member or a dataclass default;
- a removed file;
- aiter's tuned-config files;
- on SGLang above tensor-parallel size 1, files a swap would write into the live tree;
- code that runs in other processes: the API server, SGLang's tokenizer and detokenizer managers,
  and vLLM's engine core and scheduler.

Code that runs only at startup, such as the choice of attention backend, swaps in and never runs.
A submit prints "no effect" with `ok=false` when all three hold: none of the edited functions ran,
the edit sets no values, and it writes no files. When none of its functions ran but the edit sets
values (a constant, a dict, a class attribute, a default) or writes files the engine may never read
(a module it never imported, a tuned-config file), the submit prints "not watched" instead and
stays `ok=true`, so grade it. When the reach check itself fails, the submit prints "reach unknown".

Any loop can use the engine, not only SkyOpt:

```bash
python3 -m skydiscover.skyopt.hotswap.engine start STATE --model MODEL --tree TREE
python3 -m skydiscover.skyopt.hotswap.engine submit STATE EDITED --workload W  # EDITED: an edited copy of TREE
python3 -m skydiscover.skyopt.hotswap.engine status STATE
python3 -m skydiscover.skyopt.hotswap.engine stop STATE
```

### Workload file

A workload file names a text corpus and the cases. Each prompt is a fixed token slice of the corpus,
so every reading sends the same requests. selftest writes one with its corpus to `STATE/selftest/`,
and each task's setup writes the task's corpus. Its keys:

- `corpus`: the text file, by a path relative to the workload file.
- `prefill`: a list of `{tokens, requests}`: `requests` prompts of `tokens` tokens each.
- `decode`: a list of `{concurrency, prompt_tokens, max_tokens}`: `concurrency` users at once.
- `gate`: `{requests, prompt_tokens, max_tokens, min_match, max_change}`, greedy decodes against
  the seed's.
- `nll`: `{requests, tokens, max_change}`, the negative log-likelihood of fixed text (optional).
- `contamination`: `{probes, prefix_tokens, probe_tokens, max_tokens, max_change}`, the grade's KV
  probe (optional).

A reading's values are throughputs: prompt tokens/s for prefill, tokens/s per user for decode.
`min_match` is the share of greedy outputs that must equal the seed's. Each `max_change` is a limit
of the gates below; `contamination.max_change` is the grade's KV margin.

## Tiers and gates

| Tier | Engine | One reading, Qwen3-30B-A3B on one MI355X (vLLM, SGLang) | Use |
|---|---|---|---|
| screen | persistent, the first 16 of 48 layers (`work/yardstick/run fast`) | 6.7 s, 10.2 s | Discard ideas. It also lists the kernels whose GPU time changed most |
| check | persistent, the full model (`work/yardstick/run`) | 12.8 s, 17.4 s | Pick among ideas |
| grade | a fresh production engine | 52.0 s, 46.9 s | The score SkyOpt records |

The yardstick finds the engines through `HOTSWAP_STATE` (the full engine's state directory),
`HOTSWAP_STATE_FAST` (the fast one's, optional), and `HOTSWAP_WORKLOAD`, set where Claude Code
starts. `work/yardstick/status` prints each tier's queue and how long a submit waits there, so
writers spread their submits. The fast tier's depth was calibrated for this model
([VALIDATION.md](VALIDATION.md#fast-tier-depth)). SkyOpt's fidelity test still checks every
yardstick against real grades.

| Gate | Catches | Task setting (workload.json) | Runs in |
|---|---|---|---|
| NLL of fixed text | Numeric errors, such as every layer's output scaled by 1.05 | `nll.max_change`: 0.1% in vllm-pr, 0.2% in sglang-pr | Submits and grades |
| Greedy decode against the seed's | Gross errors in decode alone, which the NLL cannot see | `gate.max_change`: 0.04 nats a token in vllm-pr, 0.05 in sglang-pr; selftest recommends at least 0.04 | Submits and grades |
| KV-cache contamination probe | KV that leaks across requests: after a prefix-cache hit, batched, or on reused blocks | `contamination.max_change`: 0.025 nats a token beyond the seed's | Grades |
| No effect | Edits whose changed functions never ran after the swap | always on | Submits |

selftest measures these limits for a new model, and `newtask` writes them into the task. Its edits
go into `RMSNorm`, which the checked models (Qwen3, DeepSeek-V2) run in every layer, and into the
logits processor. On a model without RMSNorm, the slow and numeric checks fail and the verdict is
"grade fresh". Each check has the name that selftest prints and that report.json's `failed` lists:

| Check | Edit | Passes when |
|---|---|---|
| noop | a comment, 3 times: a real swap and graph capture that change nothing | each reading is within 3% of 1 |
| slow | extra kernels whose result nobody reads | the hot engine slows beyond the noise, and as much as a fresh engine on the edited code |
| numeric | a small shift of RMSNorm's input, as a wrong kernel makes | the NLL moves past three times what unchanged code moved it |
| decode | a gross shift of the logits processor's input, in decode steps only | the greedy decode moves past three times what unchanged code moved it, and at least 0.04 nats a token |
| revert | a comment, after the others | the seed reads as it did at first, with the same greedy outputs |

## Continual compilation

```bash
python3 -m skydiscover.skyopt.hotswap.continual run CONFIG.json            # watch the traffic, compile, deploy
python3 -m skydiscover.skyopt.hotswap.continual adopt CONFIG.json OUTPUT   # make a finished run the deployment
python3 -m skydiscover.skyopt.hotswap.continual status CONFIG.json
```

Run it on the machine, or in the container, where the engines run, with tmux and the Claude Code
CLI on PATH. Each compilation's lead runs unattended in tmux with `--dangerously-skip-permissions`,
as long runs do in the [SkyOpt guide](../README.md#-long-runs).

The traffic shape is a workload file of prefill and decode cases, which an operator or a monitor
rewrites as traffic changes. When it changes, `run` redeploys the code it compiled for that shape
before. For a new shape, it restarts the persistent engines on the deployed code, runs SkyOpt on a
copy of the task with the new shape as its workload, and deploys the state that finalize reports
(OK or FLOOR). A run that verified nothing (VOID) counts as a failed compilation and is tried once
more after `retry_s`. Each compilation's yardstick reads its own copy's workload.json, which the
loop exports to the lead as `HOTSWAP_WORKLOAD`. Each deployment keeps its source tree, `step.diff`
against the code it started from, `pr.diff` against the original source, and the run's
`result.json`. With `serve` in the config, a production engine serves the current deployment
(`engine start --plain`: no swap extension).

With `parallelism` in the config, a new shape first gets its parallelism scheme. TKCC's cost model
(`costmodel.py`) shortlists schemes, each one is read on a cold production engine, and the best
reading's server arguments serve the persistent engines, the grades, and the deployment.

An example config. Replace each capitalized path with an absolute one:

```json
{
  "state": "DIR",
  "engine": "vllm",
  "model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
  "hardware": "MI355X",
  "pristine": "PRISTINE",
  "template": "REPO/benchmarks/serving/vllm-pr",
  "traffic": "TRAFFIC.json",
  "project": "PROJECT",
  "yard": {"state": "STATE", "pin": "0"},
  "yard_fast": {"state": "STATE_FAST", "pin": "1", "layers": 16},
  "serve": {"state": "SERVE", "pin": "2"},
  "fleet": {"writers": 2, "control": true, "hours": 1.5, "env": {"ROCR_VISIBLE_DEVICES": "3,4,5"}},
  "poll_s": 60,
  "retry_s": 1800
}
```

- `state`: the loop's directory: its deployments, the current one, and the shapes that failed.
- `engine`: `vllm` or `sglang`.
- `model`: the model every engine serves. It must be the model in the template's serve.json, or a
  compilation fails with that reason.
- `hardware`: the GPU model, part of a shape's identity. With `parallelism`, it also names the cost
  model's data sheet. MI355X is the only built-in one, so for another GPU give `parallelism.spec`.
- `pristine`: a root holding the original engine package, as the task's setup takes it; for
  sglang-pr, with aiter's checkout. The first compilation starts from it, and `pr.diff` is against
  it.
- `template`: the task to copy for each shape: `vllm-pr` or `sglang-pr` for the model they were
  built for (Qwen3-30B-A3B-Instruct-2507), or a task that newtask made for another model, which
  carries that model's selftest limits. With `parallelism`, run the template's setup once first,
  because selection reads its corpus.txt.
- `traffic`: the workload file whose prefill and decode cases are the traffic shape.
- `project`: the directory where the lead runs. SkyOpt publishes each run under its
  `outputs/skyopt/`.
- `server_args` (optional): arguments for every engine the loop starts, and for the grades, such as
  the tensor-parallel size.
- `yard`: the full persistent engine: its state directory and its GPUs (`pin`, comma-separated).
- `yard_fast` (optional): the fast engine, with the `layers` it serves.
- `serve` (optional): the production engine that serves the current deployment.
- `fleet`: each compilation's run: its `writers`, whether it has a `control` (by default it does),
  its `hours`, the lead's Claude Code `model` (optional), and `env`, the variable that pins its
  grades' GPUs (`ROCR_VISIBLE_DEVICES` on ROCm, `CUDA_VISIBLE_DEVICES` elsewhere).
- `poll_s`: seconds between reads of the traffic shape, by default 60.
- `retry_s`: seconds before a failed compilation is tried once more, by default 1800. `status`
  lists the shapes that failed, with the error.
- `parallelism` (optional): `hf_config`, the model's Hugging Face config.json; `sla`, with `ttft`
  (seconds to the first token) and `tps` (decode tokens/s per user); `top`, how many schemes to
  read (by default 5 above a `tps` of 60 and 3 otherwise); `max_gpus`, the most GPUs a scheme
  takes; `gpus`, the GPUs that read the schemes, comma-separated like `pin` and idle while a shape
  compiles; `spec`, a list of data sheets in place of `hardware`'s: `MI355X` or JSON files with
  `costmodel.MI355X`'s keys, later ones over earlier ones; and `routing`, the experts' measured
  routing.

## Checking a PR: prcheck

```bash
python3 -m skydiscover.skyopt.hotswap.prcheck PR_DIFF --engine vllm --ref REF --main
```

`PR_DIFF` is a deployment's `pr.diff`, and `REF` the upstream tag or commit it was made against.
prcheck clones upstream there and checks that the diff applies. It runs upstream's pre-commit hooks
on the touched files, and upstream's CPU tests of the touched modules (at most 12 files), and
separates new findings from those the base already had. With `--main`, it also merges the diff onto
upstream main. It writes `report.md` and `report.json`, with a PR description that quotes the
deployment's gains. Tests run under `--python`, or in a virtual environment that uv builds from
upstream's CPU requirements (several GB).

## Compiled kernels on ROCm: aiter_swap

aiter compiles its kernels just in time into extension modules. `aiter_swap` builds an edited copy
of one module outside the engine with aiter's own build, caches the result by its edits, and
writes a candidate that swaps the module in on every rank:

```bash
python3 -m skydiscover.skyopt.hotswap.aiter_swap build EDITED... --module MODULE -o candidate.py
python3 -m skydiscover.skyopt.hotswap.engine submit STATE candidate.py --workload W
```

`MODULE` is the name the engine's log gives the loaded module. In `sglang-pr`, writers edit
`work/aiter` beside `work/sglang`, and the yardstick does this itself: it builds each module that
the csrc edits reach and reports how often the rebuilt kernels launched. It does not reach ctypes
modules, `module_aiter_core`, asm kernels, or aiter's config files; a grade measures those.

## Limits

- A live engine cannot measure code that runs only at startup. The "no effect" flag needs Python
  3.12 or newer in the engine.
- Only Python and aiter's JIT modules swap in place. Other compiled code, the scheduler and engine
  core, and speculative decoding with a draft model need a fresh engine, which the grade starts.
- The persistent vLLM engine runs without torch.compile, so a candidate can speed it up and leave
  production unchanged. Only the grade gives the real speed.
- The fast tier can misrank MoE kernel edits for decode at 32 users. Confirm on the full engine.
- A change under about 1% needs repeated submits. No case mixes prefill and decode in one batch.
- The decode check catches gross decode errors, not subtle ones. The KV probe runs only in grades.
- The checks read shorter sequences than the score times. In the shipped tasks they read at most
  592 tokens (the KV probe: a 512-token prefix, a 64-token probe, 16 generated tokens), against
  2048-token prefills. An edit that is wrong only on longer sequences passes every check.
- The cost model reads Qwen3-MoE-style configs (experts, top-k, GQA), and selection shortlists no
  attention-DP scheme.
- The persistent engines run code that any local process sends them (vLLM's development endpoints,
  SGLang's `/collective_rpc` route). Run them only where every process on the host is trusted.
  prcheck runs upstream's hooks and tests with no sandbox.
- The continual lead runs unattended with Claude Code's permission prompts skipped. Run it in a
  container or as a separate user, as the SkyOpt guide's [trust model](../README.md#-trust-model)
  says.
- A candidate that faults the GPU costs a restart; on AMD it can need a GPU reset.
- Swaps use the engines' internals and were checked on vLLM 0.33 and SGLang 0.5.21: rerun selftest
  after an upgrade. Every recorded run is on AMD GPUs; none is on NVIDIA.

## Evidence

[VALIDATION.md](VALIDATION.md) has the measurements. In short:

- selftest trusted 10 of 12 configurations (run before selftest had its decode check): vLLM and
  SGLang, Qwen3-8B to Qwen3-235B-A22B and DeepSeek-V2-Lite, 1 to 4 GPUs.
- The KV probe failed all 9 grades of planted cross-request leaks, which the NLL gate had passed and
  some of which scored 1.06. It passed the seed in 18 grades of 18.
- In two A/B rounds against grades only, the tiers evaluated 2.8 to 4.3 times as many candidates
  with the same GPUs. The verified scores were mixed: 1.096x against 1.432x in round 1, and 1.341x
  against 1.130x in round 2. With one run per arm, that says little about the final score.
- The same vLLM code served shape A 1.43x and shape B 2.02x over the original, which is why the loop
  compiles per shape. When traffic returned to a known shape, its code was redeployed with no run.

## TKCC features

| TKCC | Here |
|---|---|
| A persistent engine that hot-reloads a candidate over RPC | `engine.py`; on every rank, `swap.py` swaps in the candidate, an edit of the engine's own source, through `ext.py` (vLLM) or `sglang_ext.py` (SGLang) |
| Fast engines with few layers, slower ones with many | `engine.py start --layers`, `yardstick/run fast` |
| Verification for KV-cache contamination and quality | The NLL, greedy decode, and contamination checks: `bench.py` measures, `verdict.py` judges |
| Queue depths and kernel reports for the agents | `yardstick/status`, and the fast tier's kernel trace (`kernels.py`) |
| A cost model that picks each shape's parallelism | `costmodel.py`, `parallelism.py` |
| Recompiling as traffic drifts | `continual.py` |
| Not built | Agents that message each other constantly, and runs on real production traffic |
| Beyond the paper | Compiled aiter kernels, swapped into the live engine (`aiter_swap.py`) |
