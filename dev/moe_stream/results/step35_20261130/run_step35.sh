#!/bin/bash
# step 35: is the dip at lean 1.7 real? (a) 1.6/1.7/1.8 twice more on the old reasoning text; (b) a new MiMo answer,
# generated exact; (c) three new texts, each its exact base then leans 1.5-1.9 (routing lean only, format 3)
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe/lean_quality
PK=/mnt/stream/mimo-v2.6-pro-rl-pack3
cd "$D" || exit 1
for i in 1 2; do
    "$P" -u lean_quality.py --text "$T/text_reasoning.txt" --label reasoning --chunks 2 --leans 1.6,1.7,1.8 \
        --packed "$PK" --base "$T/base_logits_lean_quality_reasoning_20261129_202006.bin" || exit 1
done
"$P" -u measure_mimo.py --model /mnt/stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf --slots 17 \
    --io-threads 8 --n-predict 3400 --sm tensor --read-chunk-kb 128 --read-threads 32 --overlap --pinned --cold \
    --direct-chunked --parallel-upload --ram-cache-gb 96 --packed "$PK" --upload-ahead 1 --prefetch 2 \
    --prompt-file "$T/prompt_reasoning2.txt" --tag gen-reasoning2 || exit 1
G=$(ls -td "$D"/results/mimo_measure_*_gen-reasoning2 | head -1)
"$P" -c "import json,sys; a=json.load(open(sys.argv[1]))['answer']; assert a and len(a) > 4000, len(a or ''); open(sys.argv[2],'w').write(a)" \
    "$G/summary.json" "$T/text_reasoning2.txt" || exit 1
for spec in reasoning2:6 code2:8 prose2:8; do
    label=${spec%%:*}; chunks=${spec##*:}
    "$P" -u lean_quality.py --text "$T/text_$label.txt" --label "$label" --chunks "$chunks" --leans 1.5,1.6,1.7,1.8,1.9 \
        --packed "$PK" || exit 1
done
echo "ALL DONE $(date +%T)"
