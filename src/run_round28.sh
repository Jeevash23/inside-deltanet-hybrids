#!/bin/zsh
# Round 28 on all seven models. Usage: run_round28.sh <explore|confirm>. Waits for round 27a to finish first (one GPU).
cd "$(dirname "$0")/.."
until grep -q ROUND27_DONE logs/r27.log 2>/dev/null; do sleep 30; done
for n in 450m qwen-0.8B 275m 810m 1.4b qwen-2B 2.7b; do
  .venv/bin/python src/r28_transplant.py $n $1 2>&1 | grep -v -E "Loading weights|TRITON|warn_once|fast path"
done
echo ROUND28_${1}_DONE
