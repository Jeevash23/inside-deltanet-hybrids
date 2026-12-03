#!/bin/zsh
cd "$(dirname "$0")/.."
for n in 450m qwen-0.8B 275m 810m 1.4b qwen-2B 2.7b; do
  .venv/bin/python src/r30_generate.py $n confirm 2>&1 | grep --line-buffered -v -E "Loading weights|TRITON|warn_once|fast path"
done
echo ROUND30_confirm_DONE
