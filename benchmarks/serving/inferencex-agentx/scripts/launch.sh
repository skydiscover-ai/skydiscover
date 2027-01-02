#!/usr/bin/env bash
# launch.sh <task dir> [writers] [hours] [control]: start the SkyOpt lead inside the serving container, in tmux.
# Defaults: 10 writers, 24 hours, control 0. One grade holds every GPU, so a control takes grades from the
# writers; pass 1 to run one. Required: ROOT (as in setup.sh). Optional: BOX (default skyopt-serving),
# SESSION (default skyopt), LEAD_MODEL (default opus). Window 0 is the lead, window 1 a digest of the run.
# Watch with: tmux attach -t skyopt. How to steer the run: skydiscover/skyopt/README.md.
set -euo pipefail
TASK=${1:?usage: launch.sh <task dir> [writers] [hours] [control]} WRITERS=${2:-10} HOURS=${3:-24}
case ${4:-0} in 0) CONTROL="no control" ;; 1) CONTROL="a control" ;; *) echo "control must be 0 or 1"; exit 2 ;; esac
ROOT=${ROOT:?set ROOT} BOX=${BOX:-skyopt-serving} SESSION=${SESSION:-skyopt} LEAD_MODEL=${LEAD_MODEL:-opus}
REQUEST="/skyopt $TASK with $WRITERS writers and $CONTROL for $HOURS hours"
X="docker exec -it -w $ROOT/proj $BOX"
tmux new-session -d -s "$SESSION" -n lead "$X claude --dangerously-skip-permissions --model $LEAD_MODEL '$REQUEST'"
tmux new-window -t "$SESSION" -n digest "watch -n 300 'docker exec $BOX bash $ROOT/proj/.claude/skills/skyopt/scripts/unattended/digest.sh'"
echo "lead started: tmux attach -t $SESSION"
