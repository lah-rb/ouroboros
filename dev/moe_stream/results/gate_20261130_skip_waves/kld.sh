#!/bin/bash
# step 39 GPU gate, logits: OLMoE, 4 chunks of 512 tokens each one batch; every streamed configuration against no streaming
M=/home/lah-rb/models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
L=/home/lah-rb/build/moe_stream/llama.cpp/build/bin
T=/home/lah-rb/tmp/moe_stripe/lean_quality/wikitext2_test_head.txt
export CUDA_VISIBLE_DEVICES=1
base() { # name ub
    "$L/llama-perplexity" -m "$M" -f "$T" -ngl 99 -c 512 -b 512 -ub "$2" --chunks 4 --kl-divergence-base "$1.bin" > "$1.log" 2>&1
    echo "$1: exit $? $(grep -o 'Final estimate: PPL = [0-9.]*' "$1.log")"
}
cmp() { # name ub skip slots base
    LLAMA_MOE_STREAM_SKIP_WAVES=$3 "$L/llama-perplexity" -m "$M" -f "$T" -ngl 99 -c 512 -b 512 -ub "$2" --chunks 4 \
        --moe-stream-cache "$4"s --moe-stream-io-threads 8 --kl-divergence-base "$5.bin" --kl-divergence > "$1.log" 2>&1
    echo "$1: exit $? KLD $(grep -E '^Mean +KLD' "$1.log" | awk '{print $3, $4, $5}') | max $(grep -E '^Maximum KLD' "$1.log" | awk '{print $3}') | same top $(grep -E '^Same top p' "$1.log" | awk '{print $4, $5, $6}')"
}
base base_ub512 512
cmp s64 512 0 64 base_ub512
cmp park24 512 0 24 base_ub512
cmp skip24 512 1 24 base_ub512
cmp skip16 512 1 16 base_ub512
cmp skip12 512 1 12 base_ub512
base base_ub4 4
cmp skip16_ub4 4 1 16 base_ub4
