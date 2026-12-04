#!/bin/bash
# Exactness gate for the MoE-streaming port onto upstream e5cd6e34b (2026-12-04): gpt-oss-20b MXFP4 under -sm tensor,
# streamed against resident logits on the same text (llama-perplexity --kl-divergence). Exact = KLD 0, same top 100 %.
B=/home/lah-rb/build/moe_stream_ds41/llama.cpp/build/bin
M=/mnt/rockolmo/models/moe_stream/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf
T=/home/lah-rb/tmp/moe_stripe/lean_quality/text_code.txt
O=/home/lah-rb/build/moe_stream_ds41/gate
COMMON=(-m $M -f $T -ngl 99 -sm tensor -ts 1,1 -c 512 -b 512 -fa on --chunks 3 --no-warmup)
PROD=(LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 LLAMA_MOE_STREAM_PINNED=1
      LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 GGML_META_PARALLEL_SET=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=8 LLAMA_MOE_STREAM_PREFETCH=2
      LLAMA_MOE_STREAM_UPLOAD_AHEAD=1 LLAMA_MOE_STREAM_HINT_ONECOPY=1 LLAMA_MOE_STREAM_HINT_TOPK=1 GGML_META_GRAPH_CACHE=1
      LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_CHUNK_KB=1024 LLAMA_MOE_STREAM_WAVE_AHEAD=4 LLAMA_MOE_STREAM_WAVE_NOCACHE=1
      LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_WAVE_DEFER=1)
run() { # name, env..., -- args...
  local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  echo "== $name $(date +%T)"
  env "${envs[@]}" $B/llama-perplexity "${COMMON[@]}" "$@" > $O/$name.log 2>&1; echo "   exit $?"
  grep -E "Mean    KLD|Same top p|Final estimate|PPL ratio|expert cache|streaming with" $O/$name.log | head -6 | sed 's/^/   /'
}
run base_ub512 -- -ub 512 --kl-divergence-base $O/base_ub512.bin
run s16_ub512 -- -ub 512 --moe-stream-cache 16s --moe-stream-io-threads 8 --moe-stream-direct --kl-divergence-base $O/base_ub512.bin --kl-divergence
run s16_ub512_prod "${PROD[@]}" -- -ub 512 --moe-stream-cache 16s --moe-stream-io-threads 8 --moe-stream-direct --kl-divergence-base $O/base_ub512.bin --kl-divergence
run base_ub1 -- -ub 1 --kl-divergence-base $O/base_ub1.bin
run s8_ub1 -- -ub 1 --moe-stream-cache 8s --moe-stream-io-threads 8 --moe-stream-direct --kl-divergence-base $O/base_ub1.bin --kl-divergence
run s8_ub1_prod "${PROD[@]}" -- -ub 1 --moe-stream-cache 8s --moe-stream-io-threads 8 --moe-stream-direct --kl-divergence-base $O/base_ub1.bin --kl-divergence
echo "GATE DONE $(date +%T)"
