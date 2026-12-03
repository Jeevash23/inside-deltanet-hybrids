#!/bin/bash
set -u; cd "$(dirname "$0")/.."
while systemctl --user is-active -q olmicro-r16; do sleep 20; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for M in qwen-0.8B qwen-2B 450m 2.7b; do .venv/bin/python src/r17_second_carrier.py $M || echo "FAILED r17 $M"; done
echo ROUND17_DONE
