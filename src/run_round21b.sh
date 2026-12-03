#!/bin/bash
set -u; cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "REGRESSION (exploration text, must match round 21)"; .venv/bin/python src/r21_where_reach.py 275m || { echo "FAILED regression"; exit 1; }
for M in 275m 810m qwen-0.8B 450m 1.4b qwen-2B 2.7b; do .venv/bin/python src/r21_where_reach.py $M confirm || echo "FAILED r21b $M"; done
echo ROUND21B_DONE
