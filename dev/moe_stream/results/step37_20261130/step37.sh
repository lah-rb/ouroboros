#!/bin/bash
# step 37: the guess slot's window (context 4096), then DFlash at a lean of 1
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python
D=/home/lah-rb/Repos/ouroboros/dev/moe_stream
T=/home/lah-rb/tmp/moe_stripe
cd "$D" || exit 1
B="stripe@dchunk=1@chunk=128@pup=1@ram=96@pf=2@ua=1@pack=3@onecopy=1@topk=1@gcache=1@ctx=4096"
S17="$B@slots=17"; S18="$B@slots=18"; G18="$B@slots=18@gslot=1"; L="@lean=1@lalean=1"
"$P" -u stripe_window.py --order "$S17,$S18,$G18,$G18,$S18,$S17,$S17$L,$S18$L,$G18$L,$G18$L,$S18$L,$S17$L" > "$T/window_step37_gslot.log" 2>&1
E="--env LLAMA_MOE_STREAM_PACKED=/mnt/stream/mimo-v2.6-pro-rl-pack3 --env LLAMA_MOE_STREAM_PREFETCH=2 --env LLAMA_MOE_STREAM_UPLOAD_AHEAD=1"
E="$E --env LLAMA_MOE_STREAM_ROUTE_LEAN=1 --env LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=1 --env LLAMA_MOE_STREAM_HINT_ONECOPY=1"
E="$E --env LLAMA_MOE_STREAM_HINT_TOPK=1 --env GGML_META_GRAPH_CACHE=1"
"$P" -u measure_spec.py --arms base17,ub2_17,dflash1_17,dflash3_17,dflash1_17,base17 $E > "$T/window_step37_dflash.log" 2>&1
echo "ALL DONE $(date +%T)"
