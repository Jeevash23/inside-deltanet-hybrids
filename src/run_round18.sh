#!/bin/bash
set -u; cd "$(dirname "$0")/.."
while systemctl --user is-active -q olmicro-r17; do sleep 15; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for M in qwen-0.8B qwen-2B 450m 2.7b; do .venv/bin/python src/r18_confirm_stages.py $M || echo "FAILED r18 $M"; done
echo ROUND18_DONE
