#!/bin/bash
# The headroom smoke (operator, 2026-11-01: "make sure that our sequence length and batch sizes are optimal with the extra
# space available on the cards"), 100-step arms from p27b's stage-1 end on stage2zb, the Liger smoke's BASE, against arm e on file:
#   f2  --liger --micro-batch 4 --eval-batch 2      the eval rounds batched (a speed lever; the loss must agree with e)
#   f4  --liger --micro-batch 4 --eval-batch 4      the same, further (the eval logits over the 100k vocab bound it)
#   g   --liger --micro-batch 8 --accum 16          the GLOBAL batch doubled (65,536 tokens a step, 50 steps for e's tokens):
#                                                   a throughput read; adopting it is a recipe ruling (§24: a 4x batch removed the FIM learning)
# Sequence length is not an arm: the model's positions and the packed blocks are 4,096; longer blocks are a re-pack plus a context extension.
# Waits for the p28b demo (both cards) to finish first.
LOG=/home/lah-rb/tmp/headroom_smoke.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
cd /home/lah-rb/Repos/ouroboros/dev/rock_olmo || exit 1
until grep -q "ALL DONE" /home/lah-rb/tmp/p28b_demo.log 2>/dev/null; do sleep 30; done
say "HEADROOM SMOKE START pid $$ (the demo is done)"
R=/home/lah-rb/corpora/rock-olmo-training; V7=$R/v7; RO=/home/lah-rb/models/rock-olmo; LR=2.13757e-5; S1=p27b-c7-xml4-r44-s1
BLK=$(python3 -c "import json;print(json.load(open('$V7/stage2zb/manifest.json'))['train']['blocks'])")
EP=$(python3 -c "print(100.5/($BLK/8))")
BASE="--stage 2 --hold-rate --corpus $V7/stage2zb --init $RO/$S1/final_fp32 --init-optimizer $RO/$S1/final_moments.safetensors --lr $LR --warmup-frac 0 --epochs $EP --eval-steps 100 --save-steps 100000 --save-total-limit 1 --decay-norms --liger"

arm() {  # name args...
    local name=$1; shift
    local out=$RO/_smoke-headroom-$name log=/home/lah-rb/tmp/headroom_smoke_$name.log
    [ -e "$out" ] && { say "arm $name: $out exists, skipping"; return 0; }
    say "arm $name start ($*) -> $log"
    PYTHONUNBUFFERED=1 ./.venv/bin/torchrun --nproc_per_node 2 train_full.py $BASE "$@" --out "$out" > "$log" 2>&1
    local rc=$?
    say "arm $name exit $rc ($(grep -E 'DONE stage|OutOfMemory|out of memory' "$log" | tail -1 | cut -c1-200))"
    return $rc
}

arm f2 --accum 8 --micro-batch 4 --eval-batch 2
arm f4 --accum 8 --micro-batch 4 --eval-batch 4
arm g  --accum 16 --micro-batch 8 --eval-steps 50
say "HEADROOM SMOKE ALL DONE"
