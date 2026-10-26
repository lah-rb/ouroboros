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
#                                              c4 base 2.118 vs c6 base 2.177, so each run's % is local)
#
# Checkpoints by registry name (dev/rock_olmo/MODELS.md; renamed 2026-10-14 -- results moved with them).
#
# ~2 h a checkpoint at 16 threads, nice 15. Re-running skips what is done.
#   setsid nohup dev/rock_olmo/bench_forgetting_cpu.sh >> dev/rock_olmo/bench/cpu/run.log 2>&1 & disown
#
# Outputs live IN the repo tree (gitignored), not under ~/tmp: base/ is the pairing reference for every
# later checkpoint, and a tmp reaper or crash must not be able to take it (moved 2026-10-14).
set -u
OUT=${OUT:-$(cd "$(dirname "$0")" && pwd)/bench/cpu}
M=$HOME/models
TOK=$M/OLMo-2-0425-1B
R=$M/rock-olmo  # one symlink per registry name (dev/rock_olmo/registry.py link)
LM=$HOME/venvs/lmeval/bin/lm_eval
export OMP_NUM_THREADS=${THREADS:-16} MKL_NUM_THREADS=${THREADS:-16} TOKENIZERS_PARALLELISM=false

# name | model dir | replay rise in its own run (eval_replay_loss vs that run's step 0)
CKPTS=(
  "base|$TOK|0"
  "p19-c4-cpt1-r3-s1-e093|$R/p19-c4-cpt1-r3-s1-e093|+2.84% (c4 replay set)"
  "p22a-c6-xml1-r7-s0a|$R/p22a-c6-xml1-r7-s0a|stage 0 FIM primer, the init of p22c and p23 (c6 replay set = its 2.177)"
  "p22c-c6-xml1-r9-s1|$R/p22c-c6-xml1-r9-s1|+3.45% (c6 replay set)"
  "p23-c7-xml1-r17-s1|$R/p23-c7-xml1-r17-s1/final|+0.65% (same replay val file; p23 final, §23)"
  "p23-c7-xml1-r17-s1-e164|$R/p23-c7-xml1-r17-s1/keep-checkpoint-7700|+0.56% (p23 kept step 7700)"
  "p19-c4-cpt1-r3-s1|$R/p19-c4-cpt1-r3-s1|+4.42% (c4 replay set)"
  "p19-c4-cpt1-r3-s2|$R/p19-c4-cpt1-r3-s2|+6.6% (c4 replay set)"
  "p22j-c6-xml1-r14-s2|$R/p22j-c6-xml1-r14-s2|stage 2 (c6 replay set)"
  "p22l-c6-xml1-r16-s2|$R/p22l-c6-xml1-r16-s2|stage 2, best identifier (c6 replay set)"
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
