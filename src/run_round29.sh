#!/bin/zsh
# Round 29 on all seven models. Usage: run_round29.sh <explore|confirm> <marker to wait for> <log to watch>
cd "$(dirname "$0")/.."
until grep -q "$2" "$3" 2>/dev/null; do sleep 30; done
for n in 450m qwen-0.8B 275m 810m 1.4b qwen-2B 2.7b; do
  .venv/bin/python src/r29_component.py $n $1 2>&1 | grep -v -E "Loading weights|TRITON|warn_once|fast path"
done
echo ROUND29_${1}_DONE
