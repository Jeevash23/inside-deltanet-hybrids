#!/bin/zsh
# Round 27b exploration on all seven models. Waits for round 27a to finish first (one GPU).
cd "$(dirname "$0")/.."
until grep -q ROUND27_DONE logs/r27.log 2>/dev/null; do sleep 30; done
for n in 450m qwen-0.8B 275m 810m 1.4b qwen-2B 2.7b; do
  .venv/bin/python src/r27b_transplant.py $n 2>&1 | grep -v -E "Loading weights|TRITON|warn_once"
done
echo ROUND27B_DONE
