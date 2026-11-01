#!/bin/bash
# Liger smoke, second set (2026-10-31, after arms a-d): the run-to-run noise floor and what the headroom buys.
#   e   --liger --micro-batch 4   (one forward a step on each rank: accum 8 over 2 ranks; the fewest all-gathers)
#   a2  the baseline again        (the noise floor for the step-100 evals and the loss rows)
#   then a repeat of the candidate: e2 if e ran, else d2 (--liger --micro-batch 2)
LOG=/home/lah-rb/tmp/liger_smoke.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
cd /home/lah-rb/Repos/ouroboros/dev/rock_olmo || exit 1
R=/home/lah-rb/corpora/rock-olmo-training; V7=$R/v7; RO=/home/lah-rb/models/rock-olmo; LR=2.13757e-5; S1=p27b-c7-xml4-r44-s1
BLK=$(python3 -c "import json;print(json.load(open('$V7/stage2zb/manifest.json'))['train']['blocks'])")
EP=$(python3 -c "print(100.5/($BLK/8))")
say "SET 2 START pid $$"
BASE="--stage 2 --hold-rate --corpus $V7/stage2zb --init $RO/$S1/final_fp32 --init-optimizer $RO/$S1/final_moments.safetensors --lr $LR --warmup-frac 0 --epochs $EP --accum 8 --eval-steps 100 --save-steps 100000 --save-total-limit 1 --decay-norms"

arm() {  # name args...
    local name=$1; shift
    local out=$RO/_smoke-liger-$name log=/home/lah-rb/tmp/liger_smoke_$name.log
    [ -e "$out" ] && { say "arm $name: $out exists, skipping"; return 0; }
    say "arm $name start ($*) -> $log"
    PYTHONUNBUFFERED=1 ./.venv/bin/torchrun --nproc_per_node 2 train_full.py $BASE "$@" --out "$out" > "$log" 2>&1
    local rc=$?
    say "arm $name exit $rc ($(grep -E 'DONE stage|OutOfMemory|out of memory' "$log" | tail -1 | cut -c1-200))"
    return $rc
}

arm e --liger --micro-batch 4; E_RC=$?
arm a2
if [ $E_RC -eq 0 ] && grep -q "DONE stage" /home/lah-rb/tmp/liger_smoke_e.log; then arm e2 --liger --micro-batch 4; else arm d2 --liger --micro-batch 2; fi
say "SET 2 ALL DONE"
