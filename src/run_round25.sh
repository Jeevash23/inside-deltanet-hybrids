#!/bin/bash
set -u; cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for M in 450m qwen-0.8B 275m 810m 1.4b qwen-2B 2.7b; do .venv/bin/python src/r25_format.py $M confirm || echo "FAILED r25 $M"; done
echo ROUND25_DONE
