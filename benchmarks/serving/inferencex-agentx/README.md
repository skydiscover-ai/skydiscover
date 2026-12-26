# inferencex-agentx

A SkyOpt task template for any model on [InferenceX](https://github.com/SemiAnalysisAI/InferenceX)'s
AgentX benchmark. It grades an inference-engine tree exactly as InferenceX publishes its AgentX
results. The code is generic; everything about one model, engine, and machine lives in `config/`.
The worked example, `examples/muse-spark-mi355x/`, is Muse Spark served by SGLang on 8x AMD MI355X.
How to launch and steer a run:
[`skydiscover/skyopt/README.md`](../../../skydiscover/skyopt/README.md).

## Files

| File | What it is |
|---|---|
| `evaluator.py` | The grader: `seed()` and `evaluate()` (see Evals) |
| `harness/` | Runs InferenceX as `config/` sets it up: `run.sh` (`setup`, `point <conc>`, `all`, `image <state>`), `render.py`, `plan_point.py` |
| `agentx.sh` | Runs one AgentX point with InferenceX's own client |
| `serve.py` | Serves a workspace by hand, the same way a grade does |
| `config.yaml` | The writers' goal, as `prompt.system_message` |
| `config/` | Your task: `task.json`, `recipe/<shape>.json`, `points/c<N>.env`, `harness.env`, optional `recipes/*.yaml` and `client-freeze.txt`. Not shipped: copy an example |
| `examples/muse-spark-mi355x/` | The worked example config |
| `pristine/<package>` | The starting code, copied from the published image by `scripts/make_pristine.sh`. Not in git |
| `scripts/` | Machine setup (`setup.sh`, `tunnel.sh`, `launch.sh`), task setup (`make_pristine.sh`, `make_recipe.py`), and tools for a live run: `run_leased.sh` runs a point under the run's GPU locks, `hang_guard.sh` voids a hung harness point, and `gpu_mem.sh` prints the GPU memory in use. `run_leased.sh` and `hang_guard.sh` call docker, so the user or the steerer runs them on the GPU machine, beside the harness. Agents in the container cannot use them |

## config/task.json

Grader keys:

| Key | Meaning |
|---|---|
| `model`, `snapshot` | The served model name and its checkpoint path inside the container |
| `result_prefix` | The prefix of InferenceX's result file for this model |
| `harness`, `client_python`, `client_runtime` | The harness working dir (from `harness/run.sh setup`), the client venv's python (from `scripts/setup.sh inside`), and the client's runtime cache |
| `engine` | How to start and probe the engine (table below) |
| `points`, `window_s` | The scored `[shape, concurrency]` pairs and the measured window per point. A shape is `kvnone`, or `benchmark.offload.backend` for a point that offloads KV |
| `fixed_args` | Server arguments the benchmark fixes. `serve.json` may not set them, and its values may not contain `/`: a path loads files the grade never sees |
| `gate_shape`, `gate_args`, `accuracy_passes` | The accuracy gate's shape, its extra server arguments (they must set the engine's `context_flag`), and its GSM8K passes `[name, concurrency, subset or null]` |
| `exactness` | Optional bitwise check: `{"prompts": N, "max_tokens": M, "threshold": share}` (see Evals) |
| `timeout_s`, `noise_threshold` | SkyOpt's grade timeout and the score noise |

`benchmark` keys, read by `harness/run.sh`:

| Key | Meaning |
|---|---|
| `inferencex_commit` | The pinned InferenceX commit; `inferencex_repo` overrides the official URL |
| `image` | The engine's published image, digest-pinned |
| `vendor` | `amd` or `nvidia`: the GPU flags for `docker run` |
| `env_file` | The variables InferenceX's CI sets for this model (its `benchmark-tmpl.yml`), written to the harness as `ci_env.sh` |
| `recipe_dir`, `override` | The recipe directory inside InferenceX and the per-point override key, with `{conc}` |
| `concurrencies` | The points `run.sh all` runs |
| `offload` | From which concurrency KV offloads, and how: `min_concurrency`, `kv`, `backend`, `metadata`, `dram_gb` |
| `routing` | Ordered recipe rules; the first match wins. A rule: `recipe`, and optional `concurrencies`, `min`, `max`, `if_serve_json_has` (a key the pushed `serve.json` must hold, with `{conc}`), `offload: false` |
| `pins` | The Hugging Face repos to pin: `{repo, revision, type}` |

The `engine` block, for each engine:

| Key | SGLang | vLLM |
|---|---|---|
| `package` | `sglang` | `vllm` |
| `launch` | `["-m", "sglang.launch_server"]` | `["-m", "vllm.entrypoints.openai.api_server"]` |
| `model_flag`, `name_flag` | `--model-path`, `--served-model-name` | `--model`, `--served-model-name` |
| `context_flag` | `context-length` | `max-model-len` |
| `health_path` | `/health` | `/health` |
| `flush_path` | `/flush_cache` | `/reset_prefix_cache` |
| `simulate_env_prefix` | `SGLANG_SIMULATE_` | The prefix your build uses, or empty |
| `accept_len_regex` | `accept len: ([\d.]+)` | A regex over the server log, or empty to skip that check |

For another engine that InferenceX supports, fill in the same keys from its launch command and
endpoints.

## Evals

**Correctness.** The accuracy gate runs first in every grade:

| Check | Fails when | Keys |
|---|---|---|
| InferenceX's GSM8K per pass | below the seed's accuracy minus its tolerance (2 binomial SE, at least 1.5 points) | `accuracy_passes`, `gate_shape`, `gate_args` |
| Real draft acceptance length | below 95% of the seed's | `accept_len_regex` |
| Workspace layout | `work/` holds a link, or anything beside `<package>/`, `serve.json`, and `yardstick/` | always on |
| Simulation code untouched | any line of `<package>/` or `serve.json` that differs from the seed and mentions the acceptance simulation, in any case | `simulate_env_prefix` |
| Exactness (optional, off when absent) | with simulation off, fewer than `threshold` (default 1.0) of N fixed greedy outputs match the seed's bit for bit | `exactness` |
| During the points | a point generates under 95% of the seed's output tokens, or loses over 1% of requests to errors | always on |

Exactness catches races between ranks, which show up as greedy outputs that differ from the seed's.

**Performance.** One AgentX point per entry in `points`, each over `window_s`, with InferenceX's
client and traces. The score is the geometric mean of throughput per GPU. To read a point against a
rival's published frontier, interpolate the rival's curve at your interactivity
(`skydiscover/skyopt/workflow/references/serving.md`).

**Search vs final.** Every published point at `window_s` 3600 is the faithful setting: throughput
climbs early in a window, so a shorter one reads high. A faster search config, with fewer points or
a shorter window, biases the score. Keep it inside the task dir (for example `config-search/`, with
`INFX_CONFIG` set before `start.py`), and confirm the result with a separate run on `config/`.

## Recipes

InferenceX publishes a recipe per model, GPU, and engine: the server arguments and environment of
every point it measures. `recipe_dir` in `config/task.json` is its directory under `inferencex-e2e/`
at `inferencex_commit`, and the `routing` rules pick the recipe file for each point. A recipe's
`base` holds what every point shares. Each override key, named by `override` (here
`override_tp8_c{conc}`), changes it for one concurrency: the parallel layout, the backend, KV
offload, and the scheduler's limits. Steps 2-3 below build the points from it, so a result compares
code with code, not one deployment with another.

Tuning the config is part of the work. When a point departs from the recipe, record what differs and
why in notes.md, so the result can be reproduced and a change that holds can go back to InferenceX.
Before choosing a target, list the points whose layout and backend run it, and profile at that
point's layout. To seed from an upstream branch instead of the image's engine, copy the checkout's
package into `pristine/<package>` in place of step 4's copy. `config.yaml`'s prompt can say where
the result goes: the fork and branch.

## Use it for a new model, engine, or machine

0. On the GPU machine, pick two directories and clone this repository:
   `export ROOT=/srv/skyopt HARNESS=/srv/infx-harness` (the paths the example `task.json` uses),
   then `git clone https://github.com/skydiscover-ai/skydiscover $ROOT/src`. Every command below
   runs from `$ROOT/src/benchmarks/serving/inferencex-agentx`.
1. `cp -r examples/muse-spark-mi355x config`, then edit every value in `config/task.json` and
   `config/harness.env` (your model's InferenceX CI variables). Delete `config/recipe/` and
   `config/points/`; step 3 rewrites them. If InferenceX has no recipe for your model and engine,
   put yours in `config/recipes/`; optional: `config/client-freeze.txt` to pin the harness's client environment.
2. `harness/run.sh setup`
3. Run the stock benchmark once per shape: `harness/run.sh point <conc>`. Then
   `python3 scripts/make_recipe.py $HARNESS/points config hicache:64` writes `config/recipe/` and
   `config/points/`.
4. `scripts/make_pristine.sh .`
5. Start the container: `scripts/setup.sh container` (named `skyopt-serving`; set `BOX` to change
   it), then `docker exec -it skyopt-serving bash -c "cd $PWD && scripts/setup.sh inside"`. Export
   `ANTHROPIC_API_KEY` before `setup.sh container` and the lead calls the API directly. Without it,
   run a model-API proxy on your own machine and keep `scripts/tunnel.sh <host>` running there (it
   needs key-based ssh to the GPU machine). The header of `scripts/setup.sh` lists every option.
6. Check by hand, inside the container (`docker exec -it skyopt-serving bash`, then `cd` to this
   folder): seed a workspace with
   `mkdir -p /tmp/ws && python3 -c "import evaluator; evaluator.seed('/tmp/ws')"`, then
   `python3 serve.py /tmp/ws <shape> -- bash -c 'curl -s "$URL/health"'`.
7. Back on the GPU machine, launch: `scripts/launch.sh $PWD [writers] [hours] [control]`. The
   defaults are 10 writers, 24 hours, and no control (`0`): one grade holds every GPU, so a control
   takes grades from the writers.
8. Start the steerer with the prompt in `skydiscover/skyopt/workflow/roles/steerer.md`.

On NVIDIA, set `"vendor": "nvidia"` in `config/task.json`.
