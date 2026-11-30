#!/bin/bash
# step 33: routing leans 0.6-0.9 on step 27's three texts, twice, against step 27's saved exact logits
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe/lean_quality
PACK=${PACK:-/mnt/stream/mimo-v2.6-pro-rl-pack3}
cd "$D" || exit 1
for pass in 1 2; do
    for spec in reasoning:2:202006 code:3:190045 prose:3:194029; do
        IFS=: read -r label chunks stamp <<< "$spec"
        day=20261129
        "$P" -u lean_quality.py --text "$T/text_$label.txt" --label "$label" --chunks "$chunks" --leans 0.6,0.7,0.8,0.9 --packed "$PACK" \
            --base "$T/base_logits_lean_quality_${label}_${day}_${stamp}.bin"
    done
    echo "PASS $pass DONE $(date +%T)"
done
echo "ALL DONE $(date +%T)"
