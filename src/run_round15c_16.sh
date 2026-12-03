#!/bin/bash
# After round 15 exploration: round 15 confirmation (fresh strings, carriers fixed from exploration), then round 16 (Cheng's probe).
set -u; cd "$(dirname "$0")/.."
while systemctl --user is-active -q olmicro-r15; do sleep 20; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=.venv/bin/python
for S in 0.8B 2B; do
  read CI CC < <($P -I -c "import json; c=json.load(open('results/r15_qwen_${S}_explore.json'))['carrier']; print(c[0], c[1])")
  echo "confirm $S carrier $CI $CC"; $P src/r15_qwen.py $S confirm $CI $CC || echo "FAILED r15 confirm $S"
done
$P src/r16_cheng_probe.py 275m full || echo "FAILED r16 275m"
$P src/r16_cheng_probe.py qwen-0.8B full || echo "FAILED r16 qwen-0.8B"
for M in 450m 810m 1.4b 2.7b qwen-2B; do $P src/r16_cheng_probe.py $M || echo "FAILED r16 $M"; done
echo ROUND15C_16_DONE
