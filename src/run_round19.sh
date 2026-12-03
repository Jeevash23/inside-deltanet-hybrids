#!/bin/bash
# Round 19 pilots, one model at a time.
set -u; cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=.venv/bin/python
for M in 275m qwen-0.8B; do $P src/r19a_memory_use.py $M || echo "FAILED r19a $M"; done
echo R19A_DONE
for M in 810m qwen-0.8B; do $P src/r19b_loop.py $M || echo "FAILED r19b $M"; done
echo R19B_DONE
for M in 275m 450m 810m qwen-0.8B 1.4b qwen-2B 2.7b; do $P src/r19c_plato_feats.py $M || echo "FAILED r19c $M"; done
for R in $(ls bulk/models/olmicro-275m-base | grep stage); do $P src/r19c_plato_feats.py 275m $R || echo "FAILED r19c 275m $R"; done
$P src/r19c_plato_align.py || echo "FAILED r19c align"
echo ROUND19_DONE
