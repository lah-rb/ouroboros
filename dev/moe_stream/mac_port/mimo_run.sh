#!/bin/bash
# One MiMo-V2.6-Pro generation run on the Mac's Metal streaming tree, after the box's measure_mimo.py line.
#   mimo_run.sh <tag> <slots> <n_predict> [ENV=VALUE ...]
B=$HOME/build/moe_stream_ds41/llama.cpp/build/bin
M=$HOME/models/moe_stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf
O=$HOME/tmp/moe_stream_mac/runs; mkdir -p $O
tag=$1; slots=$2; n=$3; shift 3
CTX=${CTX:-8192}; UB=${UB:-1}; IOT=${IOT:-8}
PROMPT="You are a mineralogist. A Raman spectrum of an unknown white mineral shows strong bands at 1086, 712, 282 and 155 cm-1, and the sample effervesces in dilute HCl. Identify the mineral, explain which band belongs to which vibrational mode, and say how you would distinguish it from aragonite."
( while kill -0 $$ 2>/dev/null; do echo "$(date +%T) $(vm_stat | awk '/Pages free|Pages wired|occupied by compressor|File-backed/{gsub("\\.","",$NF); printf "%s=%.1fG ", $2 $3, $NF*16384/2^30}') $(memory_pressure 2>/dev/null | tail -1 | awk '{print "free%=" $NF}')"; sleep 5; done ) > $O/$tag.mem 2>/dev/null &
MEMPID=$!
T0=$(date +%s)
env "$@" $B/llama-completion -m $M -ngl 99 -c $CTX -fa on -ub $UB -b 512 --moe-stream-cache ${slots}s \
  --moe-stream-io-threads $IOT -cnv -st --jinja -p "$PROMPT" -n $n --temp 0 --top-k 1 --seed 1 --no-warmup -lv 4 \
  > $O/$tag.log 2>&1 < /dev/null
rc=$?
kill $MEMPID 2>/dev/null
echo "== $tag slots=$slots n=$n ctx=$CTX ub=$UB env: $* | exit $rc, wall $(( $(date +%s) - T0 )) s"
grep -E "prompt eval time|\beval time|moe stream: (remap|load stall|io per load|stall split|route lean|read-ahead|upload-ahead|ram cache|guess)" $O/$tag.log | cut -c1-230 | sed 's/^/   /'
grep -iE "error|GGML_ASSERT|failed to|out of memory|not usable|kIOGPU" $O/$tag.log | head -4 | cut -c1-200 | sed 's/^/   !! /'
echo "   peak wired: $(awk '{for(i=1;i<=NF;i++) if ($i ~ /^wired/) {split($i,a,"="); v=a[2]+0; if (v>m) m=v}} END {print m "G"}' $O/$tag.mem)"
