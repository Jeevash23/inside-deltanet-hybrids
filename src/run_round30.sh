#!/bin/zsh
# Round 30 on all seven models. Usage: run_round30.sh <explore|confirm> <unit to wait for>
cd "$(dirname "$0")/.."
while systemctl --user is-active -q $2; do sleep 30; done
for n in 450m qwen-0.8B 275m 810m 1.4b qwen-2B 2.7b; do
  .venv/bin/python src/r30_generate.py $n $1 2>&1 | grep --line-buffered -v -E "Loading weights|TRITON|warn_once|fast path"
done
echo ROUND30_${1}_DONE
