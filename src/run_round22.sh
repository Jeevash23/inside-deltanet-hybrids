#!/bin/bash
set -u; cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FAILED=""
for M in 275m qwen-0.8B 450m 810m 1.4b qwen-2B 2.7b; do .venv/bin/python src/r22_new_text.py $M || FAILED="$FAILED $M"; done
for M in $FAILED; do echo "RETRY $M"; sleep 120; .venv/bin/python src/r22_new_text.py $M || echo "FAILED r22 $M"; done
echo ROUND22_DONE
