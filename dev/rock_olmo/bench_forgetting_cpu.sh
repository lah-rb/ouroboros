#!/bin/bash
# What does a replay-loss rise cost in general ability? (operator, 2026-10-12; replay_control.py's threshold)
#
# Standard benchmarks on the base model and on checkpoints whose replay (forgetting) loss rose by a KNOWN
# amount in their own runs, on CPU (lm-eval in ~/venvs/lmeval, an isolated venv: the training venv is not
# touched) while the GPUs serve the mission. Identical items for every checkpoint, so differences are
# PAIRED: --log_samples keeps each item's log-likelihoods for paired bootstrap intervals.
#
#   general ability, sensitive to forgetting : lambada_openai (full), hellaswag (first 2,000), piqa (full),
#                                              winogrande (full)
#   science, near our domain (transfer)      : arc_easy, arc_challenge, sciq (full)
#   knowledge breadth                        : mmlu, 0-shot, 40 per subject (2,280)
#   ONE common general-loss axis             : wikitext word perplexity (the runs' replay sets differ:
#                                              v4 base 2.118 vs v6 base 2.177, so each run's % is local)
#
# ~2 h a checkpoint at 16 threads, nice 15. Re-running skips what is done.
#   setsid nohup dev/rock_olmo/bench_forgetting_cpu.sh > ~/tmp/cpu_bench/run.log 2>&1 & disown
set -u
OUT=${OUT:-$HOME/tmp/cpu_bench}
M=$HOME/models
TOK=$M/OLMo-2-0425-1B
LM=$HOME/venvs/lmeval/bin/lm_eval
export OMP_NUM_THREADS=${THREADS:-16} MKL_NUM_THREADS=${THREADS:-16} TOKENIZERS_PARALLELISM=false

# name | model dir | replay rise in its own run (eval_replay_loss vs that run's step 0)
CKPTS=(
  "base|$TOK|0"
  "v4_s1_e093|$M/olmo2-1b-spectra-full/stage1_epoch1|+2.84% (v4 set)"
  "v3_s1_final|$M/olmo2-1b-spectra-full/v3_stage1/final|+3.45% (v6 set)"
  "v4_s1_final|$M/olmo2-1b-spectra-full/stage1/final|+4.42% (v4 set)"
  "v4_s2_final|$M/olmo2-1b-spectra-full/stage2/final|+6.6% (v4 set)"
  "v3_s2b_final|$M/olmo2-1b-spectra-full/v3_stage2b/final|stage 2 (v6 set)"
  "v3_s2l_final|$M/olmo2-1b-spectra-full/v3_stage2l/final|stage 2, best model (v6 set)"
)
TASK_GROUPS=(
  "full|lambada_openai,piqa,winogrande,arc_easy,arc_challenge,sciq,wikitext|"
  "hellaswag|hellaswag|--limit 2000"
  "mmlu|mmlu|--limit 40"
)

for c in "${CKPTS[@]}"; do
  IFS='|' read -r name path rise <<<"$c"
  for g in "${TASK_GROUPS[@]}"; do
    IFS='|' read -r gname tasks extra <<<"$g"
    dest="$OUT/$name/$gname"
    if ls "$dest"/*/results_*.json >/dev/null 2>&1; then
      echo "[$(date -u +%H:%M:%SZ)] $name/$gname done -- skipped"; continue
    fi
    mkdir -p "$dest"
    echo "[$(date -u +%H:%M:%SZ)] $name ($rise) $gname: $tasks $extra"
    # shellcheck disable=SC2086
    nice -n 15 "$LM" --model hf \
      --model_args "pretrained=$path,tokenizer=$TOK,dtype=float32" \
      --device cpu --batch_size 8 --tasks "$tasks" $extra \
      --output_path "$dest" --log_samples > "$dest/lm_eval.log" 2>&1 \
      || echo "[$(date -u +%H:%M:%SZ)] $name/$gname FAILED (see $dest/lm_eval.log)"
  done
done
echo "[$(date -u +%H:%M:%SZ)] ALL DONE"
