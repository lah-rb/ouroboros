#!/bin/bash
# step 33b: routing leans 1.1-1.9 on step 27's three texts, once, against step 27's saved exact logits;
# starts when step 33's sweep (PID in $1) has finished
tail --pid="$1" -f /dev/null
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe/lean_quality
cd "$D" || exit 1
for spec in reasoning:2:202006 code:3:190045 prose:3:194029; do
    IFS=: read -r label chunks stamp <<< "$spec"
    "$P" -u lean_quality.py --text "$T/text_$label.txt" --label "$label" --chunks "$chunks" --leans 1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9 \
        --packed /mnt/stream/mimo-v2.6-pro-rl-pack3 --base "$T/base_logits_lean_quality_${label}_20261129_${stamp}.bin"
done
echo "ALL DONE $(date +%T)"
