#!/usr/bin/env bash
# Usage: keepalive.sh <run-dir>: detach; relaunch `/skyopt resume <run>` until the deadline; then
# run finalize.py if no session did. SKYOPT_KEEPALIVE_FG=1 keeps it in the foreground.
set -uo pipefail
# Its sessions start clean, without the Claude session variables of the session that ran it.
unset CLAUDECODE CLAUDE_PID CLAUDE_CODE_SESSION_ID CLAUDE_CODE_CHILD_SESSION \
  CLAUDE_CODE_ENTRYPOINT CLAUDE_CODE_MESSAGING_SOCKET CLAUDE_CODE_MESSAGING_TOKEN \
  CLAUDE_CODE_SSE_PORT CLAUDE_CODE_SESSION_ATTENDED

RUN="${1:?usage: keepalive.sh <run-dir>}"
# Resolve the run dir now, so the resume prompt names it absolutely whatever the session's cwd.
RUN="$(cd "$RUN" 2>/dev/null && pwd)" || { echo "keepalive: no such run dir: ${1}" >&2; exit 2; }
if [ ! -f "$RUN/run.json" ]; then
  echo "keepalive: $RUN has no run.json; start the run first" >&2
  exit 2
fi
SELF="$(cd "$(dirname "$0")" && pwd)/keepalive.sh"
HOOKS="$(dirname "$SELF")/../../hooks"  # loop_guard.py: whether finalize.py published the run
# A run.json field: `project` (where /skyopt is installed), `python` (start.py's), `deadline`.
meta(){
  python3 - "$RUN/run.json" "$1" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))[sys.argv[2]])
PY
}

MIN_WAIT="${SKYOPT_KEEPALIVE_MIN_WAIT:-30}"  # seconds before relaunching after a quick exit
MAX_WAIT=1800                                # backoff cap
QUICK=600                                    # a session shorter than this counts as a quick exit
STALE="${SKYOPT_KEEPALIVE_STALE:-1800}"      # gone: a lead this quiet with no pid on record
LOG="$RUN/keepalive.log"
say(){ echo "[$(date +%F' '%T)] $*" >> "$LOG"; }

# One keepalive per run: two would race two leads over the same workers.
exec 9>"$RUN/keepalive.lock"
if command -v flock >/dev/null 2>&1 && ! flock -n 9; then
  echo "keepalive: another keepalive already drives $RUN" >&2
  exit 1
fi

if ! PROJECT="$(meta project 2>/dev/null)" || ! cd "$PROJECT"; then
  echo "keepalive: $RUN/run.json names no project dir" >&2
  exit 2
fi

# Sessions here skip permission prompts: only a guard hook whose file exists keeps agents out.
guarded(){
  local f p
  for f in .claude/settings.local.json .claude/settings.json "${HOME:-}/.claude/settings.json"; do
    grep -qsE '"skyopt@[^"]*": *true' "$f" && return 0
    while read -r p; do
      p="${p//\$\{CLAUDE_PROJECT_DIR\}/$PWD}"
      p="${p//\$CLAUDE_PROJECT_DIR/$PWD}"
      [ -f "$p" ] && return 0
    done < <(  # the path as a quoted string, which may hold spaces, or as a bare word
      grep -ohsE '[^"]*/hooks/trusted_guard\.py' "$f"
      grep -ohsE '[^" ]*/hooks/trusted_guard\.py' "$f"
    )
  done
  return 1
}
# Checked before every launch, not just once: the wiring can change while the run lives.
need_guard(){
  [ -n "${SKYOPT_NO_HOOKS_OK:-}" ] || guarded || {
    say "no skyopt guard hook is wired in $PWD; not launching"
    echo "keepalive: no skyopt guard hook is wired in $PWD; run skydiscover init" \
      "(or set SKYOPT_NO_HOOKS_OK=1)" >&2
    exit 2
  }
}
need_guard

# Detach, so neither a shell timeout nor the end of the session it outlives takes it down.
if [ -z "${SKYOPT_KEEPALIVE_FG:-}" ]; then
  exec 9>&-  # the detached copy takes the lock itself
  SKYOPT_KEEPALIVE_FG=1 $(command -v setsid) nohup bash "$SELF" "$RUN" \
    </dev/null >>"$LOG" 2>&1 &
  echo "keepalive: detached as pid $!; it logs to $LOG"
  exit 0
fi

# Seconds until the run.json deadline, which start.py writes in Unix seconds.
left(){ local d; d="$(meta deadline)"; echo $(( ${d%.*} - $(date +%s) )); }
finalized(){
  python3 - "$HOOKS" "$RUN" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from loop_guard import finalized
sys.exit(not finalized(Path(sys.argv[2])))
PY
}
# Seconds to wait for another lead: the one that last ran status.py (trusted/lead.json), in a
# session this keepalive did not launch, while its Claude process runs however quiet it is; with
# no process on record, until its last status.py (else the run's start) is STALE old. 0: none.
other_lead(){
  python3 - "$RUN" "$STALE" "$MIN_WAIT" $ours <<'PY'
import json, sys, time
run, stale, poll, ours = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
def load(name):
    try:
        data = json.load(open(f"{run}/{name}"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}
lead = load("trusted/lead.json")
if lead.get("session") in ours:
    print(0)  # a session this keepalive launched has ended
elif lead.get("pid"):
    try:  # mirrors status.lead_lives
        alive = b"claude" in open(f"/proc/{int(lead['pid'])}/cmdline", "rb").read()
    except (OSError, TypeError, ValueError):
        alive = False
    print(max(1, poll) if alive else 0)
else:
    seen = max(float(lead.get("ts") or 0), float(load("run.json").get("start") or 0))
    print(max(0, int(seen) + stale - int(time.time())))
PY
}
# Never two leads: wait while another one lives.
await_lead(){
  local w said=""
  while ! finalized && w=$(other_lead) && [ "$w" -gt 0 ]; do
    [ -n "$said" ] || say "another lead is alive; waiting until it is gone"
    said=1
    sleep "$w"
  done
}
# One lead session under an id this keepalive records; leaves `took` set.
session(){
  local sid t0 rc
  await_lead
  finalized && return
  need_guard
  sid="$(python3 -c 'import uuid; print(uuid.uuid4())')"
  ours="$ours $sid"
  say "launching session $sid: /skyopt resume $RUN"
  t0=$(date +%s)
  claude --dangerously-skip-permissions --session-id "$sid" -p "/skyopt resume $RUN" \
    </dev/null >> "$LOG" 2>&1
  rc=$?
  took=$(( $(date +%s) - t0 ))
  say "session ended (exit $rc after ${took}s)"
}

ours=""  # the session ids this keepalive launched
wait_s="$MIN_WAIT"
while ! finalized && [ "$(left)" -gt 0 ]; do
  session
  finalized && break
  if [ "$took" -lt "$QUICK" ] && [ "$(other_lead)" -eq 0 ]; then  # a quick exit, not a stand-down
    rest=$(left)
    nap=$(( wait_s < rest ? wait_s : rest ))
    say "quick exit; waiting ${nap}s"
    [ "$nap" -gt 0 ] && sleep "$nap"
    wait_s=$(( wait_s * 2 > MAX_WAIT ? MAX_WAIT : wait_s * 2 ))
  else
    wait_s="$MIN_WAIT"
  fi
done

await_lead  # never finalize under a live lead
if ! finalized; then
  say "deadline passed with no result published; running finalize.py"
  "$(meta python)" -m skydiscover.skyopt.finalize "$RUN" >> "$LOG" 2>&1
fi
if finalized; then
  say "run finalized; keepalive done"
else
  say "finalize.py failed (above); fix the cause, then rerun it:" \
    "$(meta python) -m skydiscover.skyopt.finalize $RUN"
fi
