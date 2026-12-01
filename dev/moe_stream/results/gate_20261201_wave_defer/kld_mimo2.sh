#!/bin/bash
# step 43 gate, part 3: a reordering reference that is one. 14 and 15 slots both make waves of 7 (n_slots/2), so they
# ran identical sums; 12 slots make waves of 6. The deferred exchange at 15 slots as a second base; the deferred one at
# 12 against it (the same total, its wave sums grouped and added in another order in f32, rounded to bf16 once);
# the per-wave one at 12 against the per-wave base (each wave's sum rounded to bf16 in the exchange, other waves)
cd "$(dirname "$0")"
source <(sed -n '/^L=/,/^summ()/p' kld_mimo.sh)
LLAMA_MOE_STREAM_WAVE_DEFER=1 timeout 1200 "$L/llama-perplexity" "${P[@]}" --moe-stream-cache 15s --kl-divergence-base mimo_defer15.bin > mimo_defer15_base.log 2>&1; summ mimo_defer15_base $?
LLAMA_MOE_STREAM_WAVE_DEFER=1 timeout 1200 "$L/llama-perplexity" "${P[@]}" --moe-stream-cache 12s --kl-divergence-base mimo_defer15.bin --kl-divergence > mimo_defer12_vs_defer15.log 2>&1; summ mimo_defer12_vs_defer15 $?
timeout 1200 "$L/llama-perplexity" "${P[@]}" --moe-stream-cache 12s --kl-divergence-base mimo_sumk15.bin --kl-divergence > mimo_sumk12_vs_sumk15.log 2>&1; summ mimo_sumk12_vs_sumk15 $?
echo "GATE3 DONE"
