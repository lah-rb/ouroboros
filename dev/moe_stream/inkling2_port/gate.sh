#!/bin/bash
# Exactness gate for the per-slot scale (2026-12-17): Inkling 2 Mini, unsloth UD-Q4_K_XL (arch inkling2_loop, 128
# experts with 8 used; the experts of 20 layers are NVFP4 with a per-expert .scale, the other 4 layers Q8_0),
# streamed against resident logits on the same text (llama-perplexity --kl-divergence). Exact = KLD 0, same top 100 %.
# Layer split: upstream refuses tensor split for the Inkling architectures. Both cards must be free.
#   bash dev/moe_stream/inkling2_port/gate.sh [out-dir]
B=${MOE_STREAM_BIN:-/home/lah-rb/build/moe_stream_ds41/llama.cpp/build/bin}
M=${GATE_MODEL:-/mnt/rockolmo2/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf}
T=/home/lah-rb/Repos/ouroboros/dev/moe_stream/results/lean_quality_texts_20261129/text_code.txt
O=${1:-/home/lah-rb/tmp/inkling2_small_check/gate_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$O"
export LD_LIBRARY_PATH=$B:$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
COMMON=(-m "$M" -f "$T" -ngl 99 -sm layer -ts 1,1 -c 512 -b 512 -fa on --chunks 3 --no-warmup)
PROD=(LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 LLAMA_MOE_STREAM_PINNED=1
      LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=8 LLAMA_MOE_STREAM_PREFETCH=2
      LLAMA_MOE_STREAM_UPLOAD_AHEAD=1 LLAMA_MOE_STREAM_HINT_ONECOPY=1 LLAMA_MOE_STREAM_HINT_TOPK=1
      LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_CHUNK_KB=1024 LLAMA_MOE_STREAM_WAVE_AHEAD=4 LLAMA_MOE_STREAM_WAVE_NOCACHE=1
      LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_WAVE_DEFER=1)
run() { # name, env..., -- args...
  local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  echo "== $name $(date +%T)"
  env "${envs[@]}" "$B/llama-perplexity" "${COMMON[@]}" "$@" > "$O/$name.log" 2>&1; echo "   exit $?"
  grep -E "Mean    KLD|Same top p|Final estimate|PPL ratio|expert cache size|per-slot scale|GGML_ABORT|error" "$O/$name.log" | head -8 | sed 's/^/   /'
}
STREAM=(--moe-stream-io-threads 8 --moe-stream-direct)
for ub in 512 4 1; do
  slots=$([ $ub = 1 ] && echo 16 || echo 32)
  run base_ub$ub -- -ub $ub --kl-divergence-base "$O/base_ub$ub.bin"
  run s${slots}_ub$ub -- -ub $ub --moe-stream-cache ${slots}s "${STREAM[@]}" --kl-divergence-base "$O/base_ub$ub.bin" --kl-divergence
  run s${slots}_ub${ub}_prod "${PROD[@]}" -- -ub $ub --moe-stream-cache ${slots}s "${STREAM[@]}" --kl-divergence-base "$O/base_ub$ub.bin" --kl-divergence
done
echo "GATE DONE $(date +%T) -> $O"
