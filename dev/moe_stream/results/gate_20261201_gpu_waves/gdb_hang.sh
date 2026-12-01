#!/bin/bash
# step 45: the two-card waves run (MiMo, 15 slots, deferred exchange, routing and waves on the cards) under gdb as its
# parent; after 150 s gdb stops it and prints every thread's stack
cd "$(dirname "$0")"
source <(sed -n '/^L=/,/^summ()/p' ../gate_20261201_wave_defer/kld_mimo.sh | grep -v '^summ()')
export LLAMA_MOE_STREAM_WAVE_DEFER=1 LLAMA_MOE_STREAM_GPU_ROUTE=1 LLAMA_MOE_STREAM_GPU_WAVES=1 CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_MAX_CONNECTIONS=32 GGML_CUDA_DISABLE_GRAPHS=1
timeout -s INT 150 gdb -q -batch -ex 'set pagination off' -ex run -ex 'thread apply all bt 30' --args "$L/llama-perplexity" "${P[@]}" --moe-stream-cache 15s > gdb_hang.log 2>&1
echo "gdb done: $(grep -c '^Thread ' gdb_hang.log) threads"
