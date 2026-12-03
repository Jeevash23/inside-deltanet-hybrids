#!/bin/bash
set -u; cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for M in qwen-0.8B qwen-2B 450m 2.7b; do .venv/bin/python src/r18b_fresh.py $M || echo "FAILED r18b $M"; done
echo ROUND18B_DONE
