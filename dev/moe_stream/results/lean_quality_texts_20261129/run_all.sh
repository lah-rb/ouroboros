#!/bin/bash
# step 27: the three unseen texts, each: exact (base logits), the NCCL build against them, then every lean
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe/lean_quality
cd "$D" || exit 1
for spec in code:3 prose:3 reasoning:2; do
    label=${spec%%:*}; chunks=${spec##*:}
    "$P" -u lean_quality.py --text "$T/text_$label.txt" --label "$label" --chunks "$chunks" --leans 0.2,0.5,1,2,4 \
        --packed /mnt/stream/mimo-v2.6-pro-rl-pack2 --reference-build build-nccl
done
echo "ALL DONE $(date +%T)"
