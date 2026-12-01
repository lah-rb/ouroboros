#!/bin/bash
# step 45 gate: the waves' slot op on the host (CPU op) against the same op served through the routing mailbox
# (GPU_WAVES), both with the routing on the cards and eager loading. 1) OLMoE on one card, 4 x 512 tokens, each one
# micro-batch in waves at 16 slots: the logits must be identical. 2) MiMo on both cards (the arrival barrier at
# work), 2 x 512 tokens at 15 slots with the deferred exchange: the same.
cd "$(dirname "$0")"
L=/home/lah-rb/build/moe_stream/llama.cpp/build/bin
export LD_LIBRARY_PATH=$L CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_MAX_CONNECTIONS=32 GGML_CUDA_DISABLE_GRAPHS=1 LLAMA_MOE_STREAM_STATS_AT_EXIT=1
summ() { echo "$1: exit $2 $(grep -o 'Final estimate: PPL = [0-9.]*' "$1.log") | KLD $(grep -E '^Mean +KLD' "$1.log" | awk '{print $3, $4, $5}') | max $(grep -E '^Maximum KLD' "$1.log" | awk '{print $3}') | same top $(grep -E '^Same top p' "$1.log" | awk '{print $4, $5, $6}') | $(grep -o 'served [0-9]* routing requests and [0-9]* waves' "$1.log") | $(grep -o 'prompt eval time = *[0-9.]* ms' "$1.log" | head -1)"; }
# --- OLMoE, one card
M=/home/lah-rb/models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
T=/home/lah-rb/tmp/moe_stripe/lean_quality/wikitext2_test_head.txt
O=(-m "$M" -f "$T" -ngl 99 -c 512 -b 512 -ub 512 --chunks 4 --moe-stream-cache 16s --moe-stream-io-threads 8 -lv 4)
OE=(LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_GPU_ROUTE=1 LLAMA_MOE_STREAM_PREFETCH=2 LLAMA_MOE_STREAM_HINT_ONECOPY=1 LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_RAM_CACHE_GB=0.3)
env CUDA_VISIBLE_DEVICES=1 "${OE[@]}" timeout 600 "$L/llama-perplexity" "${O[@]}" --kl-divergence-base olmoe_cpuwaves.bin > olmoe_cpuwaves.log 2>&1; summ olmoe_cpuwaves $?
env CUDA_VISIBLE_DEVICES=1 "${OE[@]}" LLAMA_MOE_STREAM_GPU_WAVES=1 timeout 600 "$L/llama-perplexity" "${O[@]}" --kl-divergence-base olmoe_cpuwaves.bin --kl-divergence > olmoe_gpuwaves.log 2>&1; summ olmoe_gpuwaves $?
# --- MiMo, both cards (step 43's gate configuration, the deferred exchange, 15 slots)
source <(sed -n '/^L=/,/^summ()/p' ../gate_20261201_wave_defer/kld_mimo.sh | grep -v '^summ()')
export LLAMA_MOE_STREAM_WAVE_DEFER=1 LLAMA_MOE_STREAM_GPU_ROUTE=1 CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_MAX_CONNECTIONS=32 GGML_CUDA_DISABLE_GRAPHS=1
timeout 1200 "$L/llama-perplexity" "${P[@]}" --moe-stream-cache 15s --kl-divergence-base mimo_cpuwaves.bin > mimo_cpuwaves.log 2>&1; summ mimo_cpuwaves $?
LLAMA_MOE_STREAM_GPU_WAVES=1 timeout 1200 "$L/llama-perplexity" "${P[@]}" --moe-stream-cache 15s --kl-divergence-base mimo_cpuwaves.bin --kl-divergence > mimo_gpuwaves.log 2>&1; summ mimo_gpuwaves $?
echo "GATE45 DONE"
