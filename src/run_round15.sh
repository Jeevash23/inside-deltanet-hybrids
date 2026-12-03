#!/bin/bash
# Round 15 exploration: Qwen3.5 0.8B then 2B.
set -u; cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python src/r15_qwen.py 0.8B explore && .venv/bin/python src/r15_qwen.py 2B explore && echo ROUND15_EXPLORE_DONE
