#!/bin/bash
# Liger smoke (operator, 2026-10-31: "Go ahead with the smoke"; PROCEDURE §28 "Training on the Ampere cards"):
# the §28 budget arm's exact command (p27b's hot stage-1 endpoint + moments, v7/stage2zb, held 2.13757e-5, accum 8)
# for 100 steps, four arms in turn on both cards:
#   a  the path as it runs today (fp32 master + bf16 autocast, sdpa, activation checkpointing, micro-batch 1)
#   b  --liger                        (RoPE, RMSNorm, SwiGLU, fused linear cross-entropy: no logits in training)
#   c  --liger --no-grad-checkpoint   (the memory the fused loss frees spent on no recompute)
#   d  --liger --micro-batch 2        (half the forwards a step, the same 8 blocks)
# Read afterwards: s/step between the step-10 and step-100 log rows, peak memory, the step-0 and step-100 eval losses
# (the step-0 eval is the same weights under the two kernel sets; the step-100 eval is the equivalence test).
LOG=/home/lah-rb/tmp/liger_smoke.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
cd /home/lah-rb/Repos/ouroboros/dev/rock_olmo || exit 1
R=/home/lah-rb/corpora/rock-olmo-training; V7=$R/v7; RO=/home/lah-rb/models/rock-olmo; LR=2.13757e-5; S1=p27b-c7-xml4-r44-s1
BLK=$(python3 -c "import json;print(json.load(open('$V7/stage2zb/manifest.json'))['train']['blocks'])")
EP=$(python3 -c "print(100.5/($BLK/8))")   # int(steps_per_epoch * epochs) = 100
say "START pid $$; zb $BLK blocks = $((BLK/8)) steps an epoch; 100 steps = --epochs $EP"
BASE="--stage 2 --hold-rate --corpus $V7/stage2zb --init $RO/$S1/final_fp32 --init-optimizer $RO/$S1/final_moments.safetensors --lr $LR --warmup-frac 0 --epochs $EP --accum 8 --eval-steps 100 --save-steps 100000 --save-total-limit 1 --decay-norms"

arm() {  # name args...
    local name=$1; shift
    local out=$RO/_smoke-liger-$name log=/home/lah-rb/tmp/liger_smoke_$name.log
    [ -e "$out" ] && { say "arm $name: $out exists, skipping"; return; }
    say "arm $name start ($*) -> $log"
    PYTHONUNBUFFERED=1 ./.venv/bin/torchrun --nproc_per_node 2 train_full.py $BASE "$@" --out "$out" > "$log" 2>&1
    local rc=$?
    say "arm $name exit $rc ($(grep -E 'DONE stage|out of memory|OutOfMemory|Error' "$log" | tail -1 | cut -c1-200))"
}

arm a
arm b --liger
arm c --liger --no-grad-checkpoint
arm d --liger --micro-batch 2
say "ALL DONE"
