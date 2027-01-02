#!/usr/bin/env bash
# tunnel.sh <host>: run on YOUR machine. Forwards the GPU machine's 127.0.0.1:$REMOTE_PORT to your local model-API
# proxy on 127.0.0.1:$LOCAL_PORT, so the lead reaches the model with no credentials on the GPU machine.
# Defaults: REMOTE_PORT 18888 (setup.sh's API_PORT), LOCAL_PORT 18889. Reconnects when the link drops.
HOST=${1:?usage: tunnel.sh <host>} REMOTE_PORT=${REMOTE_PORT:-18888} LOCAL_PORT=${LOCAL_PORT:-18889}
while true; do
  ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4 \
    -N -R "127.0.0.1:$REMOTE_PORT:127.0.0.1:$LOCAL_PORT" "$HOST"
  sleep 15
done
