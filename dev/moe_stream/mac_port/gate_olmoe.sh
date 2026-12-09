#!/bin/bash
# The read-ahead / lean gate on Metal (2026-12-09): OLMoE Q4_K_M (64 experts, 8 used; its builder carries the
# lookahead hint, as MiMo's does). Streamed + read-ahead + upload-ahead must stay EXACT; a routing lean must not.
B=$HOME/build/moe_stream_ds41/llama.cpp/build/bin
M=$HOME/models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
T=$HOME/tmp/moe_stream_mac/texts/text_code.txt
O=$HOME/tmp/moe_stream_mac/gate_olmoe; mkdir -p $O
COMMON=(-m $M -f $T -ngl 99 -c 512 -b 512 -fa on --chunks 3 --no-warmup)
AHEAD=(LLAMA_MOE_STREAM_READ_CHUNK_KB=1024 LLAMA_MOE_STREAM_READ_THREADS=16 LLAMA_MOE_STREAM_OVERLAP=1
       LLAMA_MOE_STREAM_RAM_CACHE_GB=2 LLAMA_MOE_STREAM_PREFETCH=2 LLAMA_MOE_STREAM_UPLOAD_AHEAD=1
       LLAMA_MOE_STREAM_HINT_ONECOPY=1 LLAMA_MOE_STREAM_STATS_AT_EXIT=1)
run() { local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  echo "== $name $(date +%T)"
  env "${envs[@]}" $B/llama-perplexity "${COMMON[@]}" "$@" > $O/$name.log 2>&1; echo "   exit $?"
  grep -E "Mean    KLD|Same top p|Final estimate|error|GGML_ASSERT|failed|not supported|unsupported" $O/$name.log | head -5 | cut -c1-170 | sed 's/^/   /'
  grep -iE "read-ahead|upload-ahead|guess|prefetch|lean" $O/$name.log | tail -3 | cut -c1-190 | sed 's/^/   /'
}
run base_ub1 -- -ub 1 --kl-divergence-base $O/base_ub1.bin
run s16_ub1 -- -ub 1 --moe-stream-cache 16s --moe-stream-io-threads 8 --kl-divergence-base $O/base_ub1.bin --kl-divergence
run s16_ub1_ahead "${AHEAD[@]}" -- -ub 1 --moe-stream-cache 16s --moe-stream-io-threads 8 --kl-divergence-base $O/base_ub1.bin --kl-divergence
run s16_ub1_lean05 "${AHEAD[@]}" LLAMA_MOE_STREAM_ROUTE_LEAN=0.5 LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=0.25 -- -ub 1 --moe-stream-cache 16s --moe-stream-io-threads 8 --kl-divergence-base $O/base_ub1.bin --kl-divergence
run s16_ub1_lean1 "${AHEAD[@]}" LLAMA_MOE_STREAM_ROUTE_LEAN=1 LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=1 -- -ub 1 --moe-stream-cache 16s --moe-stream-io-threads 8 --kl-divergence-base $O/base_ub1.bin --kl-divergence
run base_ub512 -- -ub 512 --kl-divergence-base $O/base_ub512.bin
run s32_ub512 -- -ub 512 --moe-stream-cache 32s --moe-stream-io-threads 8 --kl-divergence-base $O/base_ub512.bin --kl-divergence
echo "GATE DONE $(date +%T)"
