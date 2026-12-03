#!/bin/bash
set -u; cd "$(dirname "$0")/.."
while systemctl --user is-active -q olmicro-r20b; do sleep 20; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for M in 275m qwen-0.8B 810m; do .venv/bin/python src/r21_where_reach.py $M || echo "FAILED r21 $M"; done
echo ROUND21_DONE
