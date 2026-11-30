#!/bin/bash
# step 36b: after step 36's chain (PID in $1): traces of 512 frozen tokens captured from 20 s for 6 s (generation only:
# nothing loads then, so the loader's threads make no CUDA calls and the old nsys's importer keeps its event order)
tail --pid="$1" -f /dev/null
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe/step36
PK=/mnt/stream/mimo-v2.6-pro-rl-pack3
S=/mnt/stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf
IMP=/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter
cd "$D" || exit 1
C="--model $S --slots 17 --io-threads 8 --n-predict 512 --sm tensor --read-chunk-kb 128 --read-threads 32 --overlap --pinned --direct-chunked --parallel-upload --ram-cache-gb 8 --route-lean 1000 --build-dir build-hint"
NS="nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --delay=20 --duration=6 --kill=none --force-overwrite=true -o"
G="--prefetch 2 --upload-ahead 1 --lookahead-lean 1000"
"$P" -u measure_mimo.py $C --tag nsys-d-f0u --wrap "$NS $T/d_f0u" > "$T/d_f0u.out" 2>&1
"$P" -u measure_mimo.py $C --packed $PK --tag nsys-d-f0 --wrap "$NS $T/d_f0" > "$T/d_f0.out" 2>&1
"$P" -u measure_mimo.py $C --packed $PK $G --tag nsys-d-f1 --wrap "$NS $T/d_f1" > "$T/d_f1.out" 2>&1
"$P" -u measure_mimo.py $C --packed $PK $G --env LLAMA_MOE_STREAM_HINT_ONECOPY=1 --tag nsys-d-f2 --wrap "$NS $T/d_f2" > "$T/d_f2.out" 2>&1
for f in d_f0u d_f0 d_f1 d_f2; do
    "$IMP" -i "$T/$f.qdstrm" -o "$T/$f.nsys-rep" > "$T/$f.import.log" 2>&1 && \
        nsys export --type sqlite --force-overwrite true -o "$T/$f.sqlite" "$T/$f.nsys-rep" > "$T/$f.export.log" 2>&1
    echo "$f: import/export exit $?"
done
echo "ALL DONE $(date +%T)"
