# sglang-pr

The SGLang twin of [`vllm-pr`](../vllm-pr/README.md): agents make a model serve faster by editing
SGLang's own source and the source of aiter, the ROCm kernel library SGLang runs. The result is
two diffs, one pull request to each. Writers check each edit in seconds on a persistent server
([hotswap](../../../skydiscover/skyopt/hotswap/README.md)); a grade measures it on a fresh
production server. It needs AMD GPUs, SGLang, and aiter installed from a source checkout, so that
its `csrc/` sits beside the package.

## Files

As in `vllm-pr`, with two differences:

- `seed()` copies `pristine/sglang` and `pristine/aiter` (aiter's package and `csrc/`, its built
  modules linked) into the workspace. A submit builds each aiter module that the `csrc/` edits
  reach, and a grade reuses those builds.
- A run publishes `sglang.diff` and `aiter.diff` (paths below aiter's root) beside `patch.diff`.

The grade is `vllm-pr`'s, on a production SGLang server: SGLang's defaults and `serve.json`'s
server args.

## Set it up

Follow `vllm-pr`'s steps in SGLang's environment, with these changes:

1. Copy `sglang` instead of `vllm`:
   ```bash
   PKG=$(python3 -c 'import importlib.util as u; print(u.find_spec("sglang").submodule_search_locations[0])')
   mkdir -p PRISTINE && cp -a "$PKG" PRISTINE/
   ```
2. `python3 benchmarks/serving/sglang-pr/evaluator.py setup PRISTINE`. Setup also copies the
   installed aiter's checkout into `PRISTINE/aiter` when it has none.
3. Copy `PRISTINE` for the engines after setup, so the copies hold `aiter/`, and start each with
   `--engine sglang`. `STATE` and `STATE_FAST` must be absolute paths: the yardstick runs
   `engine submit` from the workspace, so a relative path points into `work/`, and every submit
   fails with `no engine serves from .../work/STATE`. `N` is 16 for Qwen3-30B-A3B, 16 of its 48
   layers ([`VALIDATION.md`](../../../skydiscover/skyopt/hotswap/VALIDATION.md#fast-tier-depth)).
   For another model, leave the fast engine out until a depth is checked. A task that `newtask`
   makes starts none, as in `vllm-pr`.
   ```bash
   W=$PWD/benchmarks/serving/sglang-pr/workload.json
   cp -a PRISTINE TREE && cp -a PRISTINE TREE_FAST
   python3 -m skydiscover.skyopt.hotswap.engine start STATE --engine sglang --tree TREE \
       --model MODEL --capture-for $W
   python3 -m skydiscover.skyopt.hotswap.engine start STATE_FAST --engine sglang --tree TREE_FAST \
       --model MODEL --layers N --capture-for $W
   export HOTSWAP_STATE=STATE HOTSWAP_STATE_FAST=STATE_FAST HOTSWAP_WORKLOAD=$W
   ```
4. Run `/skyopt benchmarks/serving/sglang-pr`.
