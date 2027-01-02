#!/usr/bin/env bash
# setup.sh container|inside: one long-lived container of the engine's published image, with Claude Code and /skyopt.
#   ROOT=... HARNESS=... ./setup.sh container   on the GPU machine: start the container with every GPU
#   ./setup.sh inside                           in the container: the InferenceX client, GSM8K data, the skill
# Required: ROOT (project, client venv, runs; this repository cloned at $ROOT/src), HARNESS (the harness working
# dir from harness/run.sh setup: checkout, ci_env.sh with IMAGE, hf/ model cache). Optional: BOX (container name,
# default skyopt-serving), CLAUDE_BIN, API_PORT (the tunnel's port on this machine). The GPU flags follow
# benchmark.vendor in config/task.json. With ANTHROPIC_API_KEY set, the lead calls the API directly; without it,
# it reaches a model-API proxy you run through tunnel.sh.
set -euo pipefail
ROOT=${ROOT:?set ROOT} HARNESS=${HARNESS:?set HARNESS}
BOX=${BOX:-skyopt-serving} CLAUDE_BIN=${CLAUDE_BIN:-$(command -v claude || true)}
API_PORT=${API_PORT:-18888}
CONFIG=${INFX_CONFIG:-$(cd "$(dirname "$0")/.." && pwd)/config}
E2E=$HARNESS/InferenceX/inferencex-e2e
LM_EVAL=b315ef3b05176acc9732bb7fdec116abe1ecc476  # InferenceX's lm-eval pin (infx/bench/eval/lm_eval.py)
case ${1:-} in
container)
  . "$HARNESS/ci_env.sh"  # IMAGE: the engine's published image, digest-pinned
  vendor=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["benchmark"]["vendor"])' "$CONFIG/task.json")
  case $vendor in
    amd) GPUS=(--device=/dev/kfd --device=/dev/dri --group-add=video) ;;
    nvidia) GPUS=(--gpus=all) ;;
    *) echo "benchmark.vendor in $CONFIG/task.json must be amd or nvidia"; exit 2 ;;
  esac
  if [ -n "${ANTHROPIC_API_KEY:-}" ]; then
    AUTH=(-e ANTHROPIC_API_KEY)  # by name, so the key stays out of the process list
  else
    AUTH=(-e "ANTHROPIC_BASE_URL=http://127.0.0.1:$API_PORT")
  fi
  mkdir -p "$ROOT/proj"
  docker run -d --init --name "$BOX" --network=host --ipc=host --shm-size=32G "${GPUS[@]}" \
    --cap-add=SYS_PTRACE --cap-add=PERFMON --security-opt=seccomp=unconfined \
    -v "$HARNESS:$HARNESS" -v "$HARNESS/hf:/hf" -v "$ROOT:$ROOT" -v "${CLAUDE_BIN:?set CLAUDE_BIN}:/usr/local/bin/claude:ro" \
    -e HF_HOME=/hf -e HF_HUB_CACHE=/hf/hub -e HF_HUB_OFFLINE=1 -e IS_SANDBOX=1 -e PYTHONPATH="$ROOT/src" -e ROOT="$ROOT" -e HARNESS="$HARNESS" \
    "${AUTH[@]}" -w "$ROOT/proj" "$IMAGE" sleep infinity
  ;;
inside)
  export VIRTUAL_ENV=$ROOT/venv-client UV_PYTHON_INSTALL_DIR=$ROOT/uv-python
  cp "$HARNESS/bin/uv" /usr/local/bin/uv  # InferenceX's AgentX wrapper finds uv on PATH
  [ -x "$VIRTUAL_ENV/bin/python" ] || uv venv -q --python 3.12 "$VIRTUAL_ENV"
  uv pip install -q -r "$E2E/infx/bench/agentic/requirements.txt" -e "$E2E" "lm-eval[api]"
  uv pip install -q --no-deps --reinstall "git+https://github.com/EleutherAI/lm-evaluation-harness.git@$LM_EVAL"
  uv pip install -q --index-url https://download.pytorch.org/whl/cpu "torch==2.14.0+cpu"  # lm-eval imports it
  HF_HUB_OFFLINE=0 "$VIRTUAL_ENV/bin/python" -c "import datasets; datasets.load_dataset('openai/gsm8k', 'main')"
  python3 -m skydiscover.main init --agent claude --path "$ROOT/proj" | tail -1  # links /skyopt and its hooks
  ;;
*) sed -n 2,9p "$0"; exit 1 ;;
esac
