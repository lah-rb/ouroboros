#!/bin/bash
# The three builds, one after another so that each one's time is its own (2026-12-19).
OUT=/home/lah-rb/ouroboros-runs/frontier_cc_20261219
for pair in "haiku55 claude-haiku-5-5" "sonnet55 claude-sonnet-5-5" "opus55 claude-opus-5-5"; do
  set -- $pair
  echo "$(date +%T) START $1 ($2)"
  /bin/bash $OUT/run_one.sh $1 $2 $OUT/PROMPT.txt
done
echo "$(date +%T) CHAIN DONE"
