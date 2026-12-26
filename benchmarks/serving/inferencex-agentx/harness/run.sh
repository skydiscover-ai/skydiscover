#!/usr/bin/env bash
# run.sh: build and run InferenceX's AgentX benchmark for the task in config/, on any model and engine.
# Everything model-specific comes from config/task.json ("benchmark" and "engine") and the files beside it.
#   HARNESS=<work dir> ./run.sh setup          clone and pin InferenceX, the client, the image, and the models
#   HARNESS=<work dir> ./run.sh point <conc>   serve and benchmark one concurrency
#   HARNESS=<work dir> ./run.sh all            every concurrency in the config, one after another
#   HARNESS=<work dir> ./run.sh image <state>  the submission: the published image with the state's tree and serve.json
#   PUSHED=<dir> ./run.sh point|all            the same method on that image (dir from `image`; results in <dir>/points)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
CONFIG=${INFX_CONFIG:-$here/../config}
D=${HARNESS:?set HARNESS to the harness working directory}
eval "$(python3 - "$CONFIG/task.json" <<'PY'
import json, shlex, sys
t = json.load(open(sys.argv[1])); b, e = t["benchmark"], t["engine"]
default_repo = "https://github.com/SemiAnalysisAI/InferenceX.git"
for k, v in {"COMMIT": b["inferencex_commit"], "REPO": b.get("inferencex_repo", default_repo),
             "IMAGE_REF": b["image"], "VENDOR": b["vendor"], "ENV_FILE": b["env_file"],
             "RECIPE_DIR": b["recipe_dir"], "OVERRIDE": b["override"], "PKG": e["package"],
             "HEALTH": e.get("health_path", "/health"),
             "CONCS": " ".join(str(c) for c in b["concurrencies"])}.items():
    print(f'{k}={shlex.quote(str(v))}')
PY
)"
E2E=$D/InferenceX/inferencex-e2e
PY=$D/venv/bin/python
export HF_HOME=$D/hf HF_HUB_CACHE=$D/hf/hub HF_HUB_DISABLE_TELEMETRY=1
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$D/harness.log"; }

setup() {
  mkdir -p "$D" && log "setup start"
  [ -d "$D/InferenceX" ] || git clone -q "$REPO" "$D/InferenceX"
  git -C "$D/InferenceX" fetch -q origin && git -C "$D/InferenceX" checkout -q "$COMMIT"
  git -C "$D/InferenceX" submodule update -q --init inferencex-e2e/utils/srt-slurm
  [ -x "$D/bin/uv" ] || { mkdir -p "$D/bin"; curl -sSL "https://github.com/astral-sh/uv/releases/download/${UV_VERSION:-0.13.5}/uv-x86_64-unknown-linux-gnu.tar.gz" | tar -xz -C "$D/bin" --strip-components=1; }
  [ -x "$PY" ] || "$D/bin/uv" venv -q --python "${PYVER:-3.12}" "$D/venv"
  if [ -f "$CONFIG/client-freeze.txt" ]; then  # the pinned client env, then the two editable InferenceX packages
    VIRTUAL_ENV=$D/venv "$D/bin/uv" pip install -q -r "$CONFIG/client-freeze.txt"
    VIRTUAL_ENV=$D/venv "$D/bin/uv" pip install -q --no-deps -e "$E2E/utils/srt-slurm" -e "$E2E"
  else
    VIRTUAL_ENV=$D/venv "$D/bin/uv" pip install -q -e "$E2E/utils/srt-slurm" -e "$E2E"
  fi
  if ls "$CONFIG"/recipes/*.yaml > /dev/null 2>&1; then  # the task's extra recipes beside InferenceX's own
    cp "$CONFIG"/recipes/*.yaml "$E2E/$RECIPE_DIR/"
  fi
  { echo "# written by run.sh setup from $CONFIG"; echo "export IMAGE=\"$IMAGE_REF\""; cat "$CONFIG/$ENV_FILE"; } > "$D/ci_env.sh"
  # the pinned revisions; refs/main is pinned too, since the server resolves repos via "main"
  pin() { "$D/venv/bin/hf" download -q "$1" --revision "$2" --max-workers 16 $([ "$3" = dataset ] && echo "--repo-type dataset")
          local kind=models; [ "$3" = dataset ] && kind=datasets
          mkdir -p "$HF_HUB_CACHE/$kind--${1//\//--}/refs" && echo -n "$2" > "$HF_HUB_CACHE/$kind--${1//\//--}/refs/main"; }
  python3 -c 'import json, sys
for p in json.load(open(sys.argv[1]))["benchmark"].get("pins", []):
    print(p["repo"], p["revision"], p.get("type", "model"))' "$CONFIG/task.json" |
    while read -r repo rev type; do pin "$repo" "$rev" "$type"; done
  log "setup done: InferenceX $(git -C "$D/InferenceX" rev-parse --short HEAD), image pull below"
  docker pull -q "$IMAGE_REF" >/dev/null && log "image ready"
}

image() {
  . "$D/ci_env.sh"
  local state=$1 out=$D/pushed/$(basename "$1") site tag
  tag=infx-$MODEL_PREFIX-pushed:$(cd "$state" && find "$PKG" serve.json -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-12)
  site=$(docker run --rm --workdir /tmp --entrypoint python3 "$IMAGE" -c "import os, $PKG; print(os.path.dirname(os.path.dirname($PKG.__file__)))")
  printf 'FROM %s\nRUN rm -rf %s/%s\nCOPY %s %s/%s\n' "$IMAGE" "$site" "$PKG" "$PKG" "$site" "$PKG" \
    | docker build -q -t "$tag" -f - "$state" >/dev/null
  mkdir -p "$out" && cp "$state/serve.json" "$out/serve.json" && echo "$tag" > "$out/IMAGE"
  log "image $tag from $state ($PKG at $site/$PKG)"
  echo "$out"
}

point() {
  local conc=$1
  eval "$(python3 "$here/plan_point.py" "$CONFIG/task.json" "$conc" ${PUSHED:+"$PUSHED/serve.json"})"
  local kvname=none; [ "$PLAN_KV" != none ] && kvname=$PLAN_KV-$PLAN_BACKEND
  local plan=${PUSHED:-$D}/points/c$conc && rm -rf "$plan" && mkdir -p "$plan/result"
  cd "$E2E"
  . benchmarks/runtime_settings.sh
  . "$D/ci_env.sh"
  [ -z "${PUSHED:-}" ] || IMAGE=$(cat "$PUSHED/IMAGE")
  export CONC=$conc KV_OFFLOADING=$PLAN_KV KV_OFFLOAD_BACKEND=$PLAN_BACKEND KV_OFFLOAD_BACKEND_METADATA=$PLAN_META
  export TOTAL_CPU_DRAM_GB=$PLAN_DRAM EXP_NAME=${MODEL_PREFIX}_tp${TP}_conc${conc}_kv${kvname}_spec-${SPEC_DECODING}
  export RESULT_FILENAME_BASE="${EXP_NAME}_${PRECISION}_${FRAMEWORK}_tp${TP}-pp${PP_SIZE}-dcp${DCP_SIZE}-pcp${PCP_SIZE}-ep${EP_SIZE}-dpa${DP_ATTENTION}_disagg-${DISAGG}_spec-${SPEC_DECODING}_conc${CONC}_a1_$(hostname)"
  export RESULT_FILENAME=$("$PY" -m infx.results.result_filename)
  "$PY" -m infx.srt_slurm.single_node prepare "$RECIPE_DIR/$PLAN_RECIPE:${OVERRIDE//\{conc\}/$conc}" "$plan/args.bin" --fabric '{}'
  INFX_CONFIG=$CONFIG "$PY" "$here/render.py" "$plan" > "$plan/server_command.txt"
  local box=infx-$MODEL_PREFIX-c$conc
  INFX_CONFIG=$CONFIG "$PY" - "$plan" "$box" "$IMAGE" "$E2E" "$D/hf" "${PUSHED:-}" "$PLAN_SHAPE" "$VENDOR" "$here/.." <<'PYEOF'
import json, sys
plan, box, image, e2e, hf, pushed, shape, vendor, task_dir = sys.argv[1:]
sys.path.insert(0, task_dir)
import evaluator  # serve_parts and flag_args: the grade's own merge, guards, and argv
spec = json.load(open(f"{plan}/server.json"))
if pushed:  # the state's serve.json on top of InferenceX's own args, as the grade served it
    serve = json.load(open(f"{pushed}/serve.json"))
    argv = spec["argv"]
    conc = box.rsplit("-c", 1)[-1]  # per-concurrency entries ("hicache_c64") apply last, like InferenceX per-point recipes
    for part_args, part_env in evaluator.serve_parts(serve, shape, conc):
        for key, value in part_args.items():
            flag = f"--{key}"
            if flag in argv:  # drop the flag with all its values, up to the next flag
                i = argv.index(flag)
                del argv[i : next((j for j in range(i + 1, len(argv)) if argv[j].startswith("--")), len(argv))]
            if value is not None and value is not False:
                argv += evaluator.flag_args({key: value})
        spec["env"].update(part_env)
    json.dump(spec, open(f"{plan}/server.json", "w"), indent=1)
env = [f"--env={k}={v}" for k, v in {**spec["env"], "HF_HOME": "/hf", "HF_HUB_CACHE": "/hf/hub"}.items()]
gpus = {"amd": ["--device=/dev/kfd", "--device=/dev/dri", "--group-add=video"], "nvidia": ["--gpus=all"]}[vendor]
json.dump(["docker", "run", "-d", f"--name={box}", "--network=host", "--ipc=host", "--shm-size=32G",
           *gpus, "--cap-add=SYS_PTRACE", "--security-opt=seccomp=unconfined",
           f"--volume={hf}:/hf", f"--volume={e2e}:/infmax-workspace",
           "--workdir=/infmax-workspace", *env, image, *spec["argv"]], open(f"{plan}/docker_run.json", "w"), indent=1)
PYEOF
  # A stopped server's GPU memory can take many minutes to free; a server started meanwhile stalls in init.
  until [ "$("$here/../scripts/gpu_mem.sh")" -lt 4 ]; do sleep 30; done
  docker rm -f "$box" >/dev/null 2>&1 || true
  log "c$conc server start"
  "$PY" -c 'import json, subprocess, sys; subprocess.run(json.load(open(sys.argv[1])), check=True, stdout=subprocess.DEVNULL)' "$plan/docker_run.json"
  trap "docker logs $box > $plan/server.log 2>&1; docker rm -f $box >/dev/null 2>&1 || true" RETURN
  until curl -sf "http://127.0.0.1:$PORT$HEALTH" >/dev/null; do
    docker inspect -f '{{.State.Running}}' "$box" | grep -q true || { log "c$conc server exited"; return 1; }
    sleep 10
  done
  log "c$conc server ready"
  ( . "$plan/bench.env"; "$PY" -m infx.bench agentic ) > "$plan/bench.log" 2>&1 && log "c$conc benchmark done" || { log "c$conc benchmark FAILED (see points/c$conc/bench.log)"; return 1; }
}

case ${1:-} in
  setup) setup ;;
  point) point "$2" ;;
  all) rc=0; for c in $CONCS; do point "$c" || rc=1; done; exit $rc ;;
  image) image "$2" ;;
  *) sed -n 2,9p "$0"; exit 1 ;;
esac
