#!/bin/bash
# Round 14: wait for the 2.7B weights, then explore (r7), pick the key head (r11), confirm (r8 at L=256, r12, r13).
set -u; cd "$(dirname "$0")/.."
while [ ! -f bulk/models/olmicro-2.7b-base/main/.done ]; do sleep 30; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=.venv/bin/python
$P src/r7_sizes.py 2.7b && $P src/r11_weights_heads.py 2.7b && $P src/r12_one_head.py 2.7b && \
$P src/r8_confirm_sizes.py 2.7b 256 && $P src/r13_one_head_confirm.py 2.7b && echo ROUND14_DONE
