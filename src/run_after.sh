#!/bin/zsh
# Usage: run_after.sh <unit to wait for> <end marker> <command...>. Waits until the unit is no longer active, then runs the command.
cd "$(dirname "$0")/.."
u=$1; mk=$2; shift 2
while systemctl --user is-active -q $u; do sleep 30; done
"$@" 2>&1 | grep --line-buffered -v -E "Loading weights|TRITON|warn_once|fast path"
echo $mk
