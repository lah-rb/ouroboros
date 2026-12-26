#!/bin/bash
# kv_rows on the box with muse-glimmer (2026-12-11): the draft-scheme tool (plain and drafter, by streams writing
# and draft block) on the production config (bundle fork-b11372: no kv_rows in that tree), and on a newer tree
# (upstream-b12902) with kv_rows as llama.cpp defaults it and with it off. Code: the committed tree (abf35840).
D=~/tmp/kvrows_muse; cd ~/Repos/ouroboros-forkdrop-baseline/llmvp
say() { echo "$(date +%T) $*"; }
# 2026-12-26: the two b12902 arms' configs and the bundle upstream-b12902 are gone (the default bundle moved to a newer
# tree, plain-b13358, which this measurement had recommended); this script is the record of what ran, and no longer runs.
for cfg in muse-glimmer-30b-cuda muse-glimmer-30b-cuda-b12902 muse-glimmer-30b-cuda-b12902-kvrows-off; do
  say "start $cfg"
  .venv/bin/python llmvp.py --draft-scheme $cfg --streams 1,2,4,6,8,12 --blocks 0,1,2,3 --rounds 2 --max-tokens 300 \
      --out $D/$cfg > $D/$cfg.log 2>&1
  say "done $cfg rc=$? $(ls $D/$cfg 2>/dev/null | tr '\n' ' ')"
done
say "KVROWS DONE"
