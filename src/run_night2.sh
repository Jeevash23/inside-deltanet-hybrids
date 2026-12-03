#!/bin/bash
# Night of 1 to 2 Dec: round 20 step A, then the round 19c Plato pilot. One model at a time.
set -u; cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=.venv/bin/python
for M in 275m qwen-0.8B 810m; do $P src/r20_horizon.py $M explore || echo "FAILED r20 $M"; done
echo ROUND20A_DONE
for M in 275m 450m 810m qwen-0.8B 1.4b qwen-2B 2.7b; do $P src/r19c_plato_feats.py $M || echo "FAILED r19c $M"; done
for R in $(ls bulk/models/olmicro-275m-base | grep stage); do $P src/r19c_plato_feats.py 275m $R || echo "FAILED r19c 275m $R"; done
$P src/r19c_plato_align.py || echo "FAILED r19c align"
echo ROUND19C_DONE
