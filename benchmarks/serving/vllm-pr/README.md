# vllm-pr

A SkyOpt task template: agents make a model serve faster by editing vLLM's own source, and the
result is a diff ready to open as a pull request to vLLM. Writers check each edit in seconds on a
persistent engine that stays up between edits
([hotswap](../../../skydiscover/skyopt/hotswap/README.md)), and a grade measures it on a fresh
production engine.

## Files

| File | What it is |
|---|---|
| `evaluator.py` | `seed()` copies `pristine/vllm` into the workspace, `evaluate()` grades it, and `setup` prepares the task |
| `config.yaml` | The goal, as `prompt.system_message` |
| `serve.json` | The model and its server args |
| `workload.json` | The cases, the correctness gates and the KV-cache probe, with their limits |
| `seed/yardstick/` | `run` submits the workspace to the full engine, `run fast` to the fast one, `status` prints their queues, and `README.md` tells the writers what they measure |
| `pristine`, `corpus.txt`, `golden.json` | Written by setup on each machine. Not in git |

## The grade

A grade starts a cold production engine (torch.compile on, no swap extension) that imports vllm
from the workspace, reads the workload, runs the KV-cache contamination probe, and stops. The score
is the geometric mean of each case's throughput over the seed's in `golden.json`. The grade fails
when, against the seed's:

- the mean negative log-likelihood of fixed text moves by more than the fraction
  `nll.max_change`, either way;
- the greedy decode of fixed prompts moves more than `gate.max_change` nats a token;
- the probes' logprobs move more than `contamination.max_change` nats a token after a prefix-cache
  hit, batched with other requests, or on KV blocks other requests just wrote.

`workload.json` holds these limits.
[`VALIDATION.md`](../../../skydiscover/skyopt/hotswap/VALIDATION.md) shows how the seed and planted
errors read against the templates' limits on Qwen3-30B-A3B, the model they were calibrated for.
For another model, run `selftest`, then `newtask`, which copies the template with the limits
selftest measured and prints the steps below for the copy (see the hotswap README).

## Set it up

Run each step in vLLM's environment, from the repository root, after `pip install scipy` (SkyOpt's
statistics need it) and `export PYTHONPATH=$PWD`. Give each engine and the setup grade GPUs of
their own with `CUDA_VISIBLE_DEVICES` (NVIDIA) or `ROCR_VISIBLE_DEVICES` (AMD), as many as the
tensor-parallel size in `serve.json`'s server args.

1. Copy the installed package into a directory of your choice, `PRISTINE`:
   ```bash
   PKG=$(python3 -c 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])')
   mkdir -p PRISTINE && cp -a "$PKG" PRISTINE/
   ```
2. Link `pristine/`, write the corpus from vLLM's source, and grade the seed into `golden.json`:
   `python3 benchmarks/serving/vllm-pr/evaluator.py setup PRISTINE`.
3. Start the persistent engines, each on its own copy of `PRISTINE`, since a swap writes into its
   tree. `STATE` and `STATE_FAST` must be absolute paths: the yardstick runs `engine submit` from
   the workspace, so a relative path points into `work/`, and every submit fails with
   `no engine serves from .../work/STATE`. `MODEL` is `serve.json`'s model; put its server args
   after `--`. The fast engine serves only the model's first `N` layers. `N` is 16 for
   Qwen3-30B-A3B, 16 of its 48 layers
   ([`VALIDATION.md`](../../../skydiscover/skyopt/hotswap/VALIDATION.md#fast-tier-depth)). For
   another model, leave the fast engine out until a depth is checked (`selftest --layers N` checks
   such an engine). A task that `newtask` makes starts no fast engine, and `run fast` then says
   that none runs. To add one later, start it as shown and export `HOTSWAP_STATE_FAST`.
   ```bash
   W=$PWD/benchmarks/serving/vllm-pr/workload.json
   cp -a PRISTINE TREE && cp -a PRISTINE TREE_FAST
   python3 -m skydiscover.skyopt.hotswap.engine start STATE --tree TREE --model MODEL \
       --capture-for $W
   python3 -m skydiscover.skyopt.hotswap.engine start STATE_FAST --tree TREE_FAST --model MODEL \
       --layers N --capture-for $W
   export HOTSWAP_STATE=STATE HOTSWAP_STATE_FAST=STATE_FAST HOTSWAP_WORKLOAD=$W
   ```
4. Start Claude Code with only the remaining GPUs visible, since a grade refuses a GPU another
   process holds, and run `/skyopt benchmarks/serving/vllm-pr`. Start it from vLLM's environment,
   so that the Python the lead picks imports vLLM: every grade starts the production engine with
   it. When a grade needs more than one GPU, say how many in the request.

To run without the fast engine, leave `HOTSWAP_STATE_FAST` unset. The run's `patch.diff` is the
pull request.
