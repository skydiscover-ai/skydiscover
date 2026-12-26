#!/usr/bin/env bash
# gpu_mem.sh: print the most memory in use on any GPU of this machine, in GiB. Works on AMD and NVIDIA.
# Scripts wait until it is below 4 before starting a server, because a stopped server's memory can take minutes to free.
if ls /sys/class/drm/card*/device/mem_info_vram_used > /dev/null 2>&1; then
  echo $(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | sort -n | tail -1) >> 30 ))  # AMD
elif command -v nvidia-smi > /dev/null; then
  echo $(( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) >> 10 ))  # NVIDIA, MiB
else
  echo 0
fi
