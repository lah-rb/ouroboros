#!/bin/bash
# step 34: 17 against 18 slots at a context of 4096, exact (A B B A), then the pair at lean 0.8; VRAM sampled
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe
cd "$D" || exit 1
A="stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pf=2@ua=1@pack=3@ctx=4096"
B="stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=18@pf=2@ua=1@pack=3@ctx=4096"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.reserved --format=csv,noheader -lms 500 > "$T/step34_vram.csv" 2>&1 &
SM=$!
"$P" -u stripe_window.py --order "$A,$B,$B,$A,$B@lean=0.8@lalean=0.8,$A@lean=0.8@lalean=0.8" > "$T/window_step34.log" 2>&1
kill -TERM $SM; wait $SM 2>/dev/null
echo "ALL DONE $(date +%T)"
