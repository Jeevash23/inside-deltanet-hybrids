#!/bin/bash
set -u; cd "$(dirname "$0")/.."
while systemctl --user is-active -q olmicro-r22; do sleep 20; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for M in 275m qwen-0.8B 450m 810m 1.4b qwen-2B 2.7b; do .venv/bin/python src/r23_wipe_check.py $M || echo "FAILED r23 $M"; done
echo ROUND23_DONE
