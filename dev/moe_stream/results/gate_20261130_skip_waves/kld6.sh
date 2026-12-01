#!/bin/bash
M=/home/lah-rb/models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
L=/home/lah-rb/build/moe_stream/llama.cpp/build/bin
T=/home/lah-rb/tmp/moe_stripe/lean_quality/wikitext2_test_head.txt
export CUDA_VISIBLE_DEVICES=1
ref() { "$L/llama-perplexity" -m "$M" -f "$T" -ngl 99 -c 512 -b 512 -ub "$2" --chunks 4 --kl-divergence-base "$3.bin" --kl-divergence > "$1.log" 2>&1
    echo "$1: exit $? KLD $(grep -E '^Mean +KLD' "$1.log" | awk '{print $3}') | median $(grep -E '^Median +KLD' "$1.log" | awk '{print $3}') | max $(grep -E '^Maximum KLD' "$1.log" | awk '{print $3}') | same top $(grep -E '^Same top p' "$1.log" | awk '{print $4}')"; }
ref nostream_ub128_vs_ub64 128 base_ub64
ref nostream_ub32_vs_ub64 32 base_ub64
ref nostream_ub512_vs_ub64 512 base_ub64
