#!/usr/bin/env bash
# make_pristine.sh <task dir>: copy the published image's engine package into <task>/pristine/<package>, the task's
# starting code. Run once before the first grade. Required: HARNESS (its ci_env.sh sets IMAGE). The package name
# comes from <task>/config/task.json ("engine": {"package": ...}).
set -euo pipefail
T=${1:?usage: make_pristine.sh <task dir>}
. "${HARNESS:?set HARNESS}/ci_env.sh"
PKG=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['engine']['package'])" "$T/config/task.json")
SITE=$(docker run --rm --entrypoint python3 "$IMAGE" -c "import os, $PKG; print(os.path.dirname(os.path.dirname($PKG.__file__)))")
rm -rf "${T:?}/pristine" && mkdir -p "$T/pristine"
# -h copies what each link names: a grade refuses links
docker run --rm --entrypoint tar "$IMAGE" -C "$SITE" -chf - "$PKG" | tar -C "$T/pristine" -xf -
find "$T/pristine" -name __pycache__ -type d -prune -exec rm -rf {} +
echo "pristine: $PKG from $IMAGE"
