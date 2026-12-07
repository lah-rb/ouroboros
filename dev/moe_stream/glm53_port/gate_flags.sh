#!/bin/bash
# GLM-5.3-Flash: do flash attention and TF32 move the logits? (2026-12-06)
#
# unsloth's llama.cpp PR for this model (#27754, closed unmerged) names two flags "required for correct output":
# NVIDIA_TF32_OVERRIDE=0 (cuBLAS runs fp32 GEMMs at 10 mantissa bits otherwise: top-1 agreement 0.896 -> 0.9995 on
# their fixture) and -fa off (the F32 MLA latent is cast to F16 before flash attention). Our tree carries UPSTREAM's
# implementation (src/models/glm5-next.cpp), not that PR, so measure it: logits of each setting against the
# conservative one (TF32 off, FA off, one token at a time), on the same 3 x 512 tokens, all streamed.
B=/home/lah-rb/build/moe_stream_ds41/llama.cpp/build/bin
M=${GLM_MODEL:-/mnt/rockolmo2/glm-5.3-flash/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf}
T=/home/lah-rb/tmp/moe_stripe/lean_quality/text_code.txt
O=${OUT:-/home/lah-rb/tmp/glm53_gate}; mkdir -p $O
SLOTS=${SLOTS:-24}
PROD=(LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 LLAMA_MOE_STREAM_PINNED=1
      LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 GGML_META_PARALLEL_SET=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=64
      LLAMA_MOE_STREAM_UPLOAD_AHEAD=1 GGML_META_GRAPH_CACHE=1
      LLAMA_MOE_STREAM_SKIP_WAVES=1 LLAMA_MOE_STREAM_WAVE_CHUNK_KB=1024 LLAMA_MOE_STREAM_WAVE_AHEAD=4 LLAMA_MOE_STREAM_WAVE_NOCACHE=1
      LLAMA_MOE_STREAM_WAVE_SUMK=1 LLAMA_MOE_STREAM_WAVE_DEFER=1)
run() {  # name, "env...", split, fa, ub, [base]
  local name=$1 envs=$2 sm=$3 fa=$4 ub=$5 base=$6
  local C=(-m $M -f $T -ngl 99 -c 512 -b 512 -ub $ub -fa $fa --chunks 3 --no-warmup -sm $sm -ts 1,1
           --moe-stream-cache ${SLOTS}s --moe-stream-io-threads 8 --moe-stream-direct)
  local t0=$(date +%s)
  if [ -z "$base" ]; then
    env LLAMA_MOE_STREAM_RAM_CACHE_GB=64 $envs $B/llama-perplexity "${C[@]}" --kl-divergence-base $O/$name.bin > $O/$name.log 2>&1
  else
    env LLAMA_MOE_STREAM_RAM_CACHE_GB=64 $envs $B/llama-perplexity "${C[@]}" --kl-divergence-base $O/$base.bin --kl-divergence > $O/$name.log 2>&1
  fi
  printf "%s %-26s exit %s %4ss | %s\n" "$(date +%T)" $name $? $(( $(date +%s) - t0 )) \
    "$(grep -E 'Final estimate|Mean PPL\(Q\)|Mean    KLD|Maximum KLD|Same top p' $O/$name.log | tr -s ' ' | sed 's/^ //' | tr '\n' ' ' | cut -c1-260)"
}
# Tensor split refuses -fa off ("SPLIT_MODE_TENSOR requires flash_attn to be enabled"), so the conservative
# reference is LAYER split. The last two rows are the production shape (tensor split, FA on, TF32 as cuBLAS sets it).
BASE=A_layer_tf32off_faoff_ub1
run $BASE                       "NVIDIA_TF32_OVERRIDE=0" layer  off 1
run A2_repeat                   "NVIDIA_TF32_OVERRIDE=0" layer  off 1   $BASE
run B_layer_tf32on_faoff_ub1    ""                       layer  off 1   $BASE
run C_layer_tf32off_faon_ub1    "NVIDIA_TF32_OVERRIDE=0" layer  on  1   $BASE
run E_tensor_tf32on_faon_ub1    ""                       tensor on  1   $BASE
run D_tensor_prod_ub512         "${PROD[*]}"             tensor on  512 $BASE
echo "GLM FLAGS GATE DONE $(date +%T)"
