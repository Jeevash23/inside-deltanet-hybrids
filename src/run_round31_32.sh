#!/bin/zsh
# Closing rounds 31 and 32. Usage: run_round31_32.sh <explore|confirm>
cd "$(dirname "$0")/.."
F="Loading weights|TRITON|warn_once|fast path"; mode=$1
if [[ $mode == explore ]]; then
  .venv/bin/python src/r31_groups.py 2.7b rehearse 2>&1 | grep --line-buffered -v -E "$F" | tail -5
  .venv/bin/python src/r32_quotes.py 2.7b rehearse 2>&1 | grep --line-buffered -v -E "$F" | tail -5
fi
for n in 450m qwen-0.8B 275m 810m 1.4b qwen-2B; do .venv/bin/python src/r32_quotes.py $n $mode 2>&1 | grep --line-buffered -v -E "$F"; done
.venv/bin/python src/r31_groups.py 2.7b $mode 2>&1 | grep --line-buffered -v -E "$F"
.venv/bin/python src/r32_quotes.py 2.7b $mode 2>&1 | grep --line-buffered -v -E "$F"
echo ROUND31_32_${mode}_DONE
