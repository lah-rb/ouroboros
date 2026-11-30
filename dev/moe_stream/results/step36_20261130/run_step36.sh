#!/bin/bash
# step 36: after step 35 (PID in $1): nsys traces of the frozen setup (48 tokens), then a speed window
tail --pid="$1" -f /dev/null
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe/step36
PK=/mnt/stream/mimo-v2.6-pro-rl-pack3
S=/mnt/stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf
cd "$D" || exit 1
C="--model $S --slots 17 --io-threads 8 --n-predict 48 --sm tensor --read-chunk-kb 128 --read-threads 32 --overlap --pinned --direct-chunked --parallel-upload --ram-cache-gb 8 --route-lean 1000 --build-dir build-hint"
NS="nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true -o"
G="--prefetch 2 --upload-ahead 1 --lookahead-lean 1000"
"$P" -u measure_mimo.py $C --tag nsys-f0u --wrap "$NS $T/f0u" > "$T/f0u.out" 2>&1
"$P" -u measure_mimo.py $C --packed $PK --tag nsys-f0 --wrap "$NS $T/f0" > "$T/f0.out" 2>&1
"$P" -u measure_mimo.py $C --packed $PK $G --tag nsys-f1 --wrap "$NS $T/f1" > "$T/f1.out" 2>&1
"$P" -u measure_mimo.py $C --packed $PK $G --env LLAMA_MOE_STREAM_HINT_ONECOPY=1 --tag nsys-f2 --wrap "$NS $T/f2" > "$T/f2.out" 2>&1
for f in f0u f0 f1 f2; do
    nsys stats --report cuda_api_sum --report cuda_gpu_kern_sum --report cuda_gpu_mem_time_sum --format csv -o "$T/$f" "$T/$f.nsys-rep" > "$T/$f.stats.out" 2>&1
done
R="stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pf=2@ua=1@pack=3"
E1="$R@build=hint"; E2="$E1@env.LLAMA_MOE_STREAM_HINT_ONECOPY=1"
W="stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@build=hint"
F0u="$W@lean=1000"; F0="$W@pack=3@lean=1000"; F1="$W@pack=3@pf=2@ua=1@lean=1000@lalean=1000"; F2="$F1@env.LLAMA_MOE_STREAM_HINT_ONECOPY=1"
L1="$E1@lean=1@lalean=1"; L2="$L1@env.LLAMA_MOE_STREAM_HINT_ONECOPY=1"
"$P" -u stripe_window.py --order "$R,$E1,$E2,$E2,$E1,$F0u,$F0,$F1,$F2,$F2,$F1,$F0,$F0u,$L1,$L2,$L2,$L1" > "$T/window_step36.log" 2>&1
echo "ALL DONE $(date +%T)"
