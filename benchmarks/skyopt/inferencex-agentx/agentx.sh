#!/usr/bin/env bash
# agentx.sh <conc> <url> <out> [seconds]: run one AgentX point exactly as InferenceX publishes it.
# The grader sets HARNESS (InferenceX checkout + ci_env.sh), CLIENT_PYTHON, CLIENT_RUNTIME, and POINTS_DIR from
# config/. The point's whole client environment comes from $POINTS_DIR/c<conc>.env. A window shorter than the
# published one (at least 900 s) gives a quicker, unofficial reading.
set -euo pipefail
conc=$1 url=$2 out=$3
cd "${HARNESS:?}/InferenceX/inferencex-e2e"
. benchmarks/runtime_settings.sh
. "$HARNESS/ci_env.sh"
. "${POINTS_DIR:?}/c$conc.env"
export DURATION=${4:-$DURATION} RESULT_DIR=$out/result AGENTIC_OUTPUT_DIR=$out
export AIPERF_SERVER_URL=$url AIPERF_SERVER_METRICS_URLS=$url/metrics
export AIPERF_RUNTIME_DIR=${CLIENT_RUNTIME:?}  # the client's runtime and uv cache, kept between points
exec "${CLIENT_PYTHON:?}" -m infx.bench agentic
