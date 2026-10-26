#!/bin/bash
# The forgetting bench on a GPU (operator, 2026-10-22: "take the time to put the benchmark on the gpu").
#
# Same tasks, limits, item order and fp32 weights as bench_forgetting_cpu.sh, run with lm-eval in
# ~/venvs/lmeval-cuda: torch 2.14.1+cu130, every other package pinned to the CPU venv's versions (uv pip freeze
# diff: identical). Results go to bench/gpu/<name>/ -- never mixed with bench/cpu/, because GPU and CPU fp32 can
# flip near-tie items: pair a checkpoint only against a base measured on the same device class.
#
#   dev/rock_olmo/bench_forgetting_gpu.sh cuda:0 base=~/models/OLMo-2-0425-1B p22a-c6-xml1-r7-s0a=~/models/rock-olmo/p22a-c6-xml1-r7-s0a
#
# Names are registry names (models or bases). Re-running skips what is done.
set -u
DEV=$1; shift
OUT=${OUT:-$(cd "$(dirname "$0")" && pwd)/bench/gpu}
TOK=$HOME/models/OLMo-2-0425-1B
LM=$HOME/venvs/lmeval-cuda/bin/lm_eval
BATCH=${BATCH:-8}  # the CPU bench's batch; 32 runs out of memory on fp32 100k-vocab logits over long windows
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# name | tasks | extra args | batch (blank = $BATCH). wikitext runs alone at batch 1: its rolling 4,096-token windows
# at fp32 x 100k vocab need ~13 GB of logits per 8 (the CPU bench, with RAM to spare, packed it into "full").
TASK_GROUPS=(
  "full|lambada_openai,piqa,winogrande,arc_easy,arc_challenge,sciq||"
  "wikitext|wikitext||1"
  "hellaswag|hellaswag|--limit 2000|"
  "mmlu|mmlu|--limit 40|"
)
for spec in "$@"; do
  name=${spec%%=*}; path=${spec#*=}; path=${path/#\~/$HOME}
  [ -f "$path/config.json" ] || { echo "[$(date -u +%H:%M:%SZ)] $name: no model at $path -- skipped"; continue; }
  for g in "${TASK_GROUPS[@]}"; do
    IFS='|' read -r gname tasks extra gbatch <<<"$g"
    dest="$OUT/$name/$gname"
    if ls "$dest"/*/results_*.json >/dev/null 2>&1; then
      echo "[$(date -u +%H:%M:%SZ)] $name/$gname done -- skipped"; continue
    fi
    mkdir -p "$dest"
    echo "[$(date -u +%H:%M:%SZ)] $name $gname on $DEV: $tasks $extra"
    # shellcheck disable=SC2086
    "$LM" --model hf \
      --model_args "pretrained=$path,tokenizer=$TOK,dtype=float32" \
      --device "$DEV" --batch_size "${gbatch:-$BATCH}" --tasks "$tasks" $extra \
      --output_path "$dest" --log_samples > "$dest/lm_eval.log" 2>&1 \
      || echo "[$(date -u +%H:%M:%SZ)] $name/$gname FAILED (see $dest/lm_eval.log)"
  done
done
echo "[$(date -u +%H:%M:%SZ)] ALL DONE ($DEV)"
