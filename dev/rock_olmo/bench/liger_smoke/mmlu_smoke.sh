#!/bin/bash
# Full MMLU on the Liger smoke's 100-step arms (a, a2 = plain; e = Liger + micro-batch 4): the single-variable read on the infrastructure.
cd /home/lah-rb/Repos/ouroboros/dev/rock_olmo || exit 1
DENSE=bench/p27_s0_dense
run() { local d=$DENSE/mmlu_full/$1; mkdir -p "$d"
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/lah-rb/venvs/lmeval-cuda/bin/lm_eval --model hf \
    --model_args "pretrained=$2,tokenizer=/home/lah-rb/models/OLMo-2-0425-1B,dtype=float32" --device "$3" --batch_size 8 \
    --tasks mmlu --output_path "$d" --log_samples > "$d/lm_eval.log" 2>&1
  echo "[$(date +%H:%M:%S)] $1 exit $? $(python3 -c "import json,glob;print(round(100*json.load(open(sorted(glob.glob('$d/*/results_*.json'))[-1]))['results']['mmlu']['acc,none'],2))" 2>&1 | tail -n 1)"; }
( run smoke-liger-a /home/lah-rb/models/rock-olmo/_smoke-liger-a/final cuda:0; run smoke-liger-a2 /home/lah-rb/models/rock-olmo/_smoke-liger-a2/final cuda:0 ) &
( run smoke-liger-e /home/lah-rb/models/rock-olmo/_smoke-liger-e/final cuda:1 ) &
wait; echo "[$(date +%H:%M:%S)] MMLU_SMOKE_DONE"
