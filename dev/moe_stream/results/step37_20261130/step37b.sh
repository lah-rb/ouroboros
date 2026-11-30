#!/bin/bash
# step 37b: after step 37 (PID in $1): 17, 18 and 18 with the guess slot at a lean of 0.8, context 4096
tail --pid="$1" -f /dev/null
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
cd /home/lah-rb/Repos/ouroboros/dev/moe_stream || exit 1
B="stripe@dchunk=1@chunk=128@pup=1@ram=96@pf=2@ua=1@pack=3@onecopy=1@topk=1@gcache=1@ctx=4096@lean=0.8@lalean=0.8"
"$P" -u stripe_window.py --order "$B@slots=17,$B@slots=18,$B@slots=18@gslot=1,$B@slots=18@gslot=1,$B@slots=18,$B@slots=17" > /home/lah-rb/tmp/moe_stripe/window_step37b.log 2>&1
echo "ALL DONE $(date +%T)"
