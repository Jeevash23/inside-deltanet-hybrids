#!/bin/bash
# Round 14 downloads: Olmicro 2.7B (last size) and Qwen3.5 0.8B/2B base (RoPE GDN hybrids, for the Cheng contrast)
set -u; cd "$(dirname "$0")/.."
bash src/fetch_main.sh 2.7b
.venv/bin/python -I - <<'PY'
from huggingface_hub import snapshot_download
for r in ["Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-2B-Base"]:
    p = snapshot_download(r, local_dir=f"bulk/models/{r.split('/')[1]}",
                          allow_patterns=["*.json", "*.safetensors", "*.py", "*.txt", "*.model", "*.md"])
    print("done", r, p, flush=True)
PY
