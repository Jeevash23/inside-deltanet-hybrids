#!/bin/bash
# Fetch weights + config for chosen 275M pretraining checkpoints into bulk/. Code/tokenizer files are copied from main.
set -u
cd "$(dirname "$0")/.."
SIZE=${SIZE:-275m}
for step in "$@"; do
  rev=$step; d=bulk/models/olmicro-$SIZE-base/$rev; mkdir -p $d
  [ -s $d/model.safetensors ] && [ -s $d/.done ] && continue
  for f in config.json model.safetensors; do
    curl -sfL --retry 5 -o $d/$f "https://huggingface.co/allenai/olmicro-$SIZE-base/resolve/$rev/$f" || echo "FAIL $rev $f"
  done
  for f in configuration_olmicro.py modeling_olmicro.py tokenizer.json tokenizer_config.json; do cp bulk/models/olmicro-$SIZE-base/main/$f $d/ 2>/dev/null; done
  touch $d/.done; echo "done $rev $(du -sh $d | cut -f1)"
done
