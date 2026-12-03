#!/bin/bash
set -u; cd "$(dirname "$0")/.."
for SIZE in "$@"; do
  d=bulk/models/olmicro-$SIZE-base/main; mkdir -p $d; [ -f $d/.done ] && continue
  for f in README.md SHA256SUMS config.json configuration_olmicro.py modeling_olmicro.py tokenizer.json tokenizer_config.json model.safetensors; do
    curl -sfL --retry 5 -o $d/$f "https://huggingface.co/allenai/olmicro-$SIZE-base/resolve/main/$f" || echo "FAIL $SIZE $f"
  done
  (cd $d && grep model.safetensors SHA256SUMS | sha256sum -c -) && touch $d/.done; echo "done $SIZE"
done
