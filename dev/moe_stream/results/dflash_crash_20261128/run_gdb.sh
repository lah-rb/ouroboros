#!/bin/bash
# The dflash1 arm's llama-server under gdb, one chat request, a backtrace on the crash. 2026-11-28
BIN=/home/lah-rb/build/moe_stream/llama.cpp/build/bin
OUT=/home/lah-rb/tmp/moe_stripe/dflash_dbg/${1:-gdb}.log
shift
export LD_LIBRARY_PATH=$BIN LLAMA_MOE_STREAM_READ_CHUNK_KB=128 LLAMA_MOE_STREAM_READ_THREADS=32 LLAMA_MOE_STREAM_OVERLAP=1 LLAMA_MOE_STREAM_PINNED=1 \
  LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 GGML_META_PARALLEL_SET=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=${RAM_GB:-96} LLAMA_MOE_STREAM_STATS_AT_EXIT=1
gdb -batch -ex "handle SIGPIPE nostop noprint pass" -ex run -ex "bt -30" -ex "p $_siginfo._sifields._sigfault.si_addr" -ex "info frame" --args $BIN/llama-server \
  -m /mnt/stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf -ngl 99 -sm tensor -ts 1,1 -c 8192 -fa on -ub 2 -b 512 \
  --moe-stream-cache 16s --moe-stream-io-threads 8 --moe-stream-direct --jinja --port 8093 -np 1 --no-webui -lv 4 \
  --spec-type draft-dflash -md /home/lah-rb/models/moe_stream/mimo-v2.6-pro-rl/dflash-MiMo-V2.6-Pro-RL-Q8_0.gguf --spec-draft-n-max 1 "$@" > "$OUT" 2>&1 &
GDB=$!
for i in $(seq 1 300); do curl -s -m 2 http://127.0.0.1:8093/health 2>/dev/null | grep -q '"ok"' && break; kill -0 $GDB 2>/dev/null || break; sleep 1; done
curl -s -m 1800 http://127.0.0.1:8093/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"You are a mineralogist. A Raman spectrum of an unknown white mineral shows strong bands at 1086, 712, 282 and 155 cm-1, and the sample effervesces in dilute HCl. Identify the mineral, explain which band belongs to which vibrational mode, and say how you would distinguish it from aragonite."}],"max_tokens":12,"temperature":0,"top_k":1,"seed":1,"cache_prompt":false,"stream":false}' > "${OUT%.log}.response.json" 2>&1
sleep 2
pkill -TERM -P $GDB 2>/dev/null
wait $GDB 2>/dev/null
echo "gdb done"
