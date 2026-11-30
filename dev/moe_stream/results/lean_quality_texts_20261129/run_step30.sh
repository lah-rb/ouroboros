#!/bin/bash
# step 30: the lean + lookahead settings on step 27's three texts, against step 27's saved exact logits
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe/lean_quality
cd "$D" || exit 1
L=0.5:0.25,0.5:0.5,1:1,1:0.5,0.5,1
"$P" -u lean_quality.py --text "$T/text_reasoning.txt" --label reasoning --chunks 2 --leans "$L" --packed /mnt/stream/mimo-v2.6-pro-rl-pack2 \
    --base "$T/base_logits_lean_quality_reasoning_20261129_202006.bin" --exact-control
for spec in code:3:190045 prose:3:194029; do
    IFS=: read -r label chunks stamp <<< "$spec"
    "$P" -u lean_quality.py --text "$T/text_$label.txt" --label "$label" --chunks "$chunks" --leans "$L" --packed /mnt/stream/mimo-v2.6-pro-rl-pack2 \
        --base "$T/base_logits_lean_quality_${label}_20261129_${stamp}.bin"
done
echo "ALL DONE $(date +%T)"
