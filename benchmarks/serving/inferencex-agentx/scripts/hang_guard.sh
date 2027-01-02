#!/usr/bin/env bash
# hang_guard.sh <harness dir>: void a hung serving-benchmark point in minutes instead of an hour.
# Run it in the background beside your points. It only reads logs until it declares a hang.
# It finds the running point by its container (BOX_RE) and its `run.sh point <conc>` process (PUSHED=<dir>/<name>),
# then watches <harness>/pushed/<name>/points/c<conc>/bench.log and the server's batch log lines.
#
# A point is hung when, during the measured window, the client's output-token count has not moved for S1_MAX
# seconds AND the server printed no batch line for S2_MAX seconds; or when, during warm-up, the server printed
# no batch line for W_MAX seconds. On a hang it writes VOID + a log snapshot, then stops that run's process tree
# (PID-exact) and removes its container, so the caller moves on. DRY=1 only logs. ONCE=1 checks once and exits.
set -u
cd "${1:?usage: hang_guard.sh <harness dir>}" || exit 2
S1_MAX=${S1_MAX:-180} S2_MAX=${S2_MAX:-120} W_MAX=${W_MAX:-300} DRY=${DRY:-0} ONCE=${ONCE:-0}
# BOX_RE: the point's container, as the harness's run.sh names it (infx-<prefix>-c<conc>).
# BATCH_RE: one server progress line. SGLang (default): rank 0's "Decode batch" / "Prefill batch" lines.
#   vLLM: BATCH_RE='Avg prompt throughput'. Another engine: any line it prints every few seconds while serving.
BOX_RE=${BOX_RE:-'^infx-[a-z0-9-]+-c[0-9]+$'}
BATCH_RE=${BATCH_RE:-'TP0[^]]*\] (Decode|Prefill) batch'}
LOG=$(pwd)/hang_guard.log
say() { echo "$(date -u +%FT%TZ) hang_guard: $*" | tee -a "$LOG"; }
tree() { local p=$1; echo "$p"; for c in $(pgrep -P "$p"); do tree "$c"; done; }
batches() { docker logs --since "${1}s" "$box" 2>&1 | grep -cE "$BATCH_RE"; }
say "start: S1>=${S1_MAX}s S2>=${S2_MAX}s warm-up>=${W_MAX}s DRY=$DRY in $(pwd)"
key="" last_out="" t_s1=0
while :; do
  box=$(docker ps --format '{{.Names}}' | grep -E "$BOX_RE" | head -1)
  [ -n "$box" ] || { key=""; [ "$ONCE" = 1 ] && { say "no point container"; exit 0; }; sleep 20; continue; }
  c=${box##*-c}
  rp=$(pgrep -f "run.sh point ${c}\$" | sort -n | tail -1)
  name=$([ -n "$rp" ] && tr '\0' '\n' < /proc/"$rp"/environ 2>/dev/null | sed -n 's|^PUSHED=.*/||p' | head -1)
  [ -n "$name" ] || { [ "$ONCE" = 1 ] && { say "$box has no run.sh point"; exit 0; }; sleep 20; continue; }
  B=pushed/$name/points/c$c/bench.log
  if [ "$key" != "$name/c$c" ]; then key="$name/c$c"; last_out=""; t_s1=$(date +%s); say "watching $key ($box)"; fi
  if [ ! -f "$B" ] || grep -q "Phase profiling (profiling) sending complete" "$B"; then sleep 20; continue; fi
  out=$(grep -E 'INFO +tot +in=' "$B" | tail -1 | sed -n 's/.*out=\([0-9,]*\).*/\1/p')
  hung=""
  if [ -z "$out" ]; then  # warm-up: the client is sending, so the server must be logging batches
    grep -q "Phase warmup (warmup) started" "$B" && [ "$(batches "$W_MAX")" -eq 0 ] && hung="warm-up: no batch line for ${W_MAX}s"
  else                    # measured window: both the client's counter and the server's log are frozen
    now=$(date +%s)
    [ "$out" != "$last_out" ] && { last_out=$out; t_s1=$now; }
    [ $((now - t_s1)) -ge "$S1_MAX" ] && [ "$(batches "$S2_MAX")" -eq 0 ] && hung="client frozen $((now - t_s1))s, server silent ${S2_MAX}s"
  fi
  [ "$ONCE" = 1 ] && { say "$key: ${hung:-healthy}"; exit 0; }
  if [ -n "$hung" ]; then
    msg="HANG_GUARD VOID $name c$c at $(date -u +%FT%TZ): $hung"
    say "$msg"
    [ "$DRY" = 1 ] && { sleep 20; continue; }
    P=pushed/$name/points/c$c
    echo "$msg" > "pushed/$name/VOID"; echo "$(date -u +%FT%TZ) $msg" >> harness.log
    docker logs "$box" > "$P/server_hang.log" 2>&1
    pids=$(tree "$rp")  # the run.sh point tree, client included, computed once
    kill -TERM $pids 2>/dev/null; sleep 5; kill -KILL $pids 2>/dev/null
    docker rm -f "$box" > /dev/null 2>&1
    say "stopped $key"
    key=""
  fi
  sleep 20
done
