#!/bin/zsh
# Confirmation chain for rounds 28 and 29. Waits for the 2.7B exploration rerun to finish (one GPU).
cd "$(dirname "$0")/.."
while systemctl --user is-active -q olmicro-r29x || systemctl --user is-active -q olmicro-r28x27; do sleep 30; done
F='Loading weights|TRITON|warn_once|fast path'
R29_TAG=_check .venv/bin/python src/r29_component.py 275m explore 2>&1 | grep --line-buffered -v -E "$F"
echo R29_CHECK_DONE
for n in 450m qwen-0.8B 275m 810m 1.4b qwen-2B 2.7b; do .venv/bin/python src/r28_transplant.py $n confirm 2>&1 | grep --line-buffered -v -E "$F"; done
echo ROUND28_confirm_DONE
for n in 450m qwen-0.8B 275m 810m 1.4b qwen-2B 2.7b; do .venv/bin/python src/r29_component.py $n confirm 2>&1 | grep --line-buffered -v -E "$F"; done
echo ROUND29_confirm_DONE
