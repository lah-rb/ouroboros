#!/bin/bash
# The streaming exactness gate on Metal (2026-12-09): gpt-oss-20b MXFP4, streamed against resident logits on the
# same text (llama-perplexity --kl-divergence). Exact = KLD 0 and 100 % same top token. After ds41_port/gate.sh,
# without the two-card split and without the CUDA-only paths (pinned buffers, packed decode, skip-waves).
B=$HOME/build/moe_stream_ds41/llama.cpp/build/bin
M=$HOME/models/moe_stream/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf
T=$HOME/tmp/moe_stream_mac/texts/text_code.txt
O=$HOME/tmp/moe_stream_mac/gate; mkdir -p $O
COMMON=(-m $M -f $T -ngl 99 -c 512 -b 512 -fa on --chunks 3 --no-warmup)
AHEAD=(LLAMA_MOE_STREAM_READ_CHUNK_KB=1024 LLAMA_MOE_STREAM_READ_THREADS=16 LLAMA_MOE_STREAM_OVERLAP=1
       LLAMA_MOE_STREAM_RAM_CACHE_GB=4 LLAMA_MOE_STREAM_PREFETCH=2 LLAMA_MOE_STREAM_UPLOAD_AHEAD=1
       LLAMA_MOE_STREAM_HINT_ONECOPY=1)
run() { local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  echo "== $name $(date +%T)"
  env "${envs[@]}" $B/llama-perplexity "${COMMON[@]}" "$@" > $O/$name.log 2>&1; echo "   exit $?"
  grep -E "Mean    KLD|Same top p|Final estimate|expert cache|streaming with|streaming uses|O_DIRECT|error|GGML_ASSERT|failed" $O/$name.log | head -7 | cut -c1-170 | sed 's/^/   /'
}
run base_ub512 -- -ub 512 --kl-divergence-base $O/base_ub512.bin
run s16_ub512 -- -ub 512 --moe-stream-cache 16s --moe-stream-io-threads 8 --kl-divergence-base $O/base_ub512.bin --kl-divergence
run base_ub1 -- -ub 1 --kl-divergence-base $O/base_ub1.bin
run s8_ub1 -- -ub 1 --moe-stream-cache 8s --moe-stream-io-threads 8 --kl-divergence-base $O/base_ub1.bin --kl-divergence
run s8_ub1_direct -- -ub 1 --moe-stream-cache 8s --moe-stream-io-threads 8 --moe-stream-direct --kl-divergence-base $O/base_ub1.bin --kl-divergence
run s8_ub1_ahead "${AHEAD[@]}" -- -ub 1 --moe-stream-cache 8s --moe-stream-io-threads 8 --kl-divergence-base $O/base_ub1.bin --kl-divergence
run s8_ub1_lean05 "${AHEAD[@]}" LLAMA_MOE_STREAM_ROUTE_LEAN=0.5 LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=0.25 -- -ub 1 --moe-stream-cache 8s --moe-stream-io-threads 8 --kl-divergence-base $O/base_ub1.bin --kl-divergence
echo "GATE DONE $(date +%T)"
