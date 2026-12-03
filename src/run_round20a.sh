#!/bin/bash
set -u; cd "$(dirname "$0")/.."
while systemctl --user is-active -q olmicro-r19c; do sleep 20; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for M in 275m qwen-0.8B 810m; do .venv/bin/python src/r20_horizon.py $M explore || echo "FAILED r20 $M"; done
echo ROUND20A_DONE
