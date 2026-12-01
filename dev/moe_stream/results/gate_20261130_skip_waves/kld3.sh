#!/bin/bash
M=/home/lah-rb/models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
L=/home/lah-rb/build/moe_stream/llama.cpp/build/bin
T=/home/lah-rb/tmp/moe_stripe/lean_quality/wikitext2_test_head.txt
export CUDA_VISIBLE_DEVICES=1
base() { "$L/llama-perplexity" -m "$M" -f "$T" -ngl 99 -c 512 -b 512 -ub "$2" --chunks 4 --kl-divergence-base "$1.bin" > "$1.log" 2>&1; echo "$1: exit $?"; }
cmp() { # name ub skip slots base [env...]
    env LLAMA_MOE_STREAM_SKIP_WAVES=$3 "${@:6}" "$L/llama-perplexity" -m "$M" -f "$T" -ngl 99 -c 512 -b 512 -ub "$2" --chunks 4 \
        --moe-stream-cache "$4"s --moe-stream-io-threads 8 --kl-divergence-base "$5.bin" --kl-divergence > "$1.log" 2>&1
    echo "$1: exit $? KLD $(grep -E '^Mean +KLD' "$1.log" | awk '{print $3}') | max $(grep -E '^Maximum KLD' "$1.log" | awk '{print $3}') | same top $(grep -E '^Same top p' "$1.log" | awk '{print $4}')"
}
cmp skip16_nographs 512 1 16 base_ub512 GGML_CUDA_DISABLE_GRAPHS=1
base base_ub64 64
cmp skip16_ub64 64 1 16 base_ub64
cmp skip17_ub64 64 1 17 base_ub64
base base_ub128 128
cmp skip16_ub128 128 1 16 base_ub128
cmp skip17_ub128 128 1 17 base_ub128
