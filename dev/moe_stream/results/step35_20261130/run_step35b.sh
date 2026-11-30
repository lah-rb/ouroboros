#!/bin/bash
# step 35b: after step 36's chain (PID in $1): leans 1.6, 1.7, 1.8 twice more on code2, against its saved exact logits
tail --pid="$1" -f /dev/null
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe/lean_quality
cd "$D" || exit 1
B=$(ls "$T"/base_logits_lean_quality_code2_*.bin | head -1)
for i in 1 2; do
    "$P" -u lean_quality.py --text "$T/text_code2.txt" --label code2 --chunks 8 --leans 1.6,1.7,1.8 \
        --packed /mnt/stream/mimo-v2.6-pro-rl-pack3 --base "$B" || exit 1
done
echo "ALL DONE $(date +%T)"
