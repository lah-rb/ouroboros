#!/bin/bash
# The Mac's comparison arms against the box's record (256 greedy tokens after the 89-token reference prompt, -ub 1,
# 8,192 context): exact, lean 0.5 (lookahead 0.25) and lean 1 (lookahead 1), as the box's 3.45 / 6.03 / 8.22 tok/s.
cd ~/tmp/moe_stream_mac
R="LLAMA_MOE_STREAM_READ_CHUNK_KB=1024 LLAMA_MOE_STREAM_READ_THREADS=16 LLAMA_MOE_STREAM_OVERLAP=1"
A="LLAMA_MOE_STREAM_PREFETCH=2 LLAMA_MOE_STREAM_UPLOAD_AHEAD=1 LLAMA_MOE_STREAM_HINT_ONECOPY=1 LLAMA_MOE_STREAM_RAM_CACHE_GB=4"
./mimo_run.sh f_exact 60 256 $R $A 2>/dev/null
./mimo_run.sh f_lean05 60 256 $R $A LLAMA_MOE_STREAM_ROUTE_LEAN=0.5 LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=0.25 2>/dev/null
./mimo_run.sh f_lean1 60 256 $R $A LLAMA_MOE_STREAM_ROUTE_LEAN=1 LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=1 2>/dev/null
./mimo_run.sh f_lean2 60 256 $R $A LLAMA_MOE_STREAM_ROUTE_LEAN=2 LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=2 2>/dev/null
echo "FINAL DONE $(date +%T)"
