#!/bin/bash
# Reruns the main numbers from scratch on the three smallest models.
#   ./reproduce.sh              finding 1 (the copy circuit) on Olmicro 275M, 450M and 810M
#   MEMORY=1 ./reproduce.sh     also finding 3 (state transplant, free writing, curly quotes) on the same three models
#   QWEN=1 ./reproduce.sh       also finding 1 on Qwen3.5 0.8B
# Needs Linux, an NVIDIA GPU with 6 GB, uv, about 3 GB of model downloads (5 GB with QWEN=1) and about 6 GB for the environment. bulk/ holds the models and data and may be a
# link to another disk. Where systemd is present every step runs under a memory limit. Set NOCAGE=1 to switch that off.
# The scripts write their outputs into results/ again, so "git diff --stat results" afterwards shows what moved. The 275M and 450M
# models run in float32 and repeat closely. The 810M model runs in bfloat16 and may move in the third decimal.
# Tested from an empty folder on 3 Dec 2026: 19 minutes for the default run, 97 more with MEMORY=1.
set -euo pipefail
cd "$(dirname "$0")"
if command -v systemd-run >/dev/null && [ "${NOCAGE:-0}" != 1 ]; then CAGE="systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=1G -p TasksMax=512 --"; else CAGE=""; fi
PY=".venv/bin/python -I"; QUIET="Loading weights|TRITON|warn_once|fast path"
# 1. Environment. flash-linear-attention is deliberately NOT installed (see RESEARCH_LOG.md, round 0), so the plain PyTorch kernel runs.
[ -d .venv ] || { uv venv -q -p 3.12 .venv && uv pip install -q -p .venv/bin/python -r requirements.txt; }
# 2. Models (pinned commits, see MODELS.md) and data
mkdir -p bulk/models bulk/data logs
fetch() { # size commit
  d=bulk/models/olmicro-$1-base/main; mkdir -p $d
  for f in SHA256SUMS config.json configuration_olmicro.py modeling_olmicro.py tokenizer.json tokenizer_config.json model.safetensors; do
    [ -s $d/$f ] || curl -sfL --retry 5 -o $d/$f "https://huggingface.co/allenai/olmicro-$1-base/resolve/$2/$f"; done
  (cd $d && grep model.safetensors SHA256SUMS | sha256sum -c -)
}
fetch 275m 04437a6ce781aa9fbd3063f74d372cf7e1999c06
fetch 450m 24b0186980af347b9bad0ffc5b43363fef50892b
fetch 810m 20b0f7e2f60945e1c301a59587f093e934395854
for f in texts/*.json; do [ -s bulk/data/$(basename $f) ] || cp $f bulk/data/; done
[ -s bulk/data/wikitext103_test.txt ] || $PY -c "
import urllib.request, io, pandas as pd
b=urllib.request.urlopen('https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/test-00000-of-00001.parquet').read()
open('bulk/data/wikitext103_test.txt','w').write(''.join(pd.read_parquet(io.BytesIO(b)).text.tolist()))"
# 3. Finding 1 on 275M: round 1 means, then the confirmation round
$CAGE $PY src/r1_who_copies.py > logs/repro_r1.log 2>&1
$CAGE $PY src/r4_confirm.py > logs/repro_r4.log 2>&1
# 4. Finding 1 across sizes
for s in 275m 450m 810m; do $CAGE $PY src/r7_sizes.py $s > logs/repro_r7_$s.log 2>&1; done
grep -E "L3_vconv_now|keep_t-1|no_memory|patch_" logs/repro_r4.log
grep -E "carrier|patch|keep_t1|no_memory" logs/repro_r7_*.log
# 5. Optional. Finding 3 on the same three models: the transplant on the 24 passages of round 28, free writing (round 30)
#    and the curly-quote transplant (round 32).
if [ "${MEMORY:-0}" = 1 ]; then
  for s in 275m 450m 810m; do
    $CAGE $PY src/r28_transplant.py $s confirm 2>&1 | grep -v -E "$QUIET" > logs/repro_r28_$s.log
    $CAGE $PY src/r30_generate.py $s confirm 2>&1 | grep -v -E "$QUIET" > logs/repro_r30_$s.log
    $CAGE $PY src/r32_quotes.py $s confirm 2>&1 | grep -v -E "$QUIET" > logs/repro_r32_$s.log
  done
  grep -h "share of the A-B gap moved" logs/repro_r28_*.log | cut -c1-400
  grep -h -E "^[0-9a-z.]+ (A|B|B<-A last_group|B<-cross_plain last_group) " logs/repro_r30_*.log
  grep -h -E "all B<-A last_group|all B<-cross_straight last_group|writing B<-A last_group" logs/repro_r32_*.log
fi
# 6. Optional. Rounds 15, 16 and 18b on Qwen3.5 0.8B (RoPE attention), about 25 minutes and 1.7 GB.
if [ "${QWEN:-0}" = 1 ]; then
  [ -s bulk/models/Qwen3.5-0.8B-Base/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-0.8B-Base', revision='dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68', local_dir='bulk/models/Qwen3.5-0.8B-Base', allow_patterns=['*.json','*.safetensors','*.txt','*.md'])"
  $CAGE $PY src/r15_qwen.py 0.8B explore > logs/repro_r15.log 2>&1
  $CAGE $PY src/r15_qwen.py 0.8B confirm 14 v >> logs/repro_r15.log 2>&1
  $CAGE $PY src/r16_cheng_probe.py qwen-0.8B > logs/repro_r16.log 2>&1
  $CAGE $PY src/r18b_fresh.py qwen-0.8B > logs/repro_r18.log 2>&1
  grep -E "all_gdn|carrier|patch_" logs/repro_r15.log; grep -E "clean margin|all_q|all_v_history kept|carrier" logs/repro_r16.log; grep -E "_off own|late_" logs/repro_r18.log
fi
