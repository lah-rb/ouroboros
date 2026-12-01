#!/bin/bash
# step 43 gate, part 1: OLMoE on both cards (-sm tensor), 4 chunks of 512 tokens, each one micro-batch.
# The per-wave exchange (WAVE_SUMK) against the deferred one (WAVE_DEFER), both against no streaming on both cards;
# no streaming on one card against no streaming on both shows what the cards' bf16 exchange alone does.
cd "$(dirname "$0")"
M=/home/lah-rb/models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
L=/home/lah-rb/build/moe_stream/llama.cpp/build/bin
T=/home/lah-rb/tmp/moe_stripe/lean_quality/wikitext2_test_head.txt
P=(-m "$M" -f "$T" -ngl 99 -c 512 -b 512 -ub 512 --chunks 4)
summ() { echo "$1: exit $2 $(grep -o 'Final estimate: PPL = [0-9.]*' "$1.log") | KLD $(grep -E '^Mean +KLD' "$1.log" | awk '{print $3, $4, $5}') | max $(grep -E '^Maximum KLD' "$1.log" | awk '{print $3}') | same top $(grep -E '^Same top p' "$1.log" | awk '{print $4, $5, $6}') | $(grep -c 'waves keep a layer' "$1.log") defer lines"; }
timeout 600 "$L/llama-perplexity" "${P[@]}" -sm tensor -ts 1,1 --kl-divergence-base base_tp.bin > base_tp.log 2>&1; summ base_tp $?
CUDA_VISIBLE_DEVICES=1 timeout 600 "$L/llama-perplexity" "${P[@]}" --kl-divergence-base base_tp.bin --kl-divergence > nostream_1card.log 2>&1; summ nostream_1card $?
S=(--moe-stream-io-threads 8 -sm tensor -ts 1,1 -lv 4)
for slots in 16 14; do
  LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_STATS_AT_EXIT=1 timeout 600 "$L/llama-perplexity" "${P[@]}" "${S[@]}" --moe-stream-cache ${slots}s \
      --kl-divergence-base base_tp.bin --kl-divergence > sumk_${slots}.log 2>&1; summ sumk_${slots} $?
  LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_WAVE_DEFER=1 LLAMA_MOE_STREAM_STATS_AT_EXIT=1 timeout 600 "$L/llama-perplexity" "${P[@]}" "${S[@]}" --moe-stream-cache ${slots}s \
      --kl-divergence-base base_tp.bin --kl-divergence > defer_${slots}.log 2>&1; summ defer_${slots} $?
done
echo "GATE1 DONE"
