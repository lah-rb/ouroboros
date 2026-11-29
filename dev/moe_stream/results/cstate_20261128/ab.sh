#!/bin/bash
# The best configuration once as it is and once with every CPU kept out of its idle states. No root.
cd /home/lah-rb/Repos/ouroboros/dev/moe_stream
P=/home/lah-rb/Repos/ouroboros/.venv/bin/python; D=/home/lah-rb/tmp/moe_stripe/cstate
ARM="stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17"
$P $D/idle_stats.py snap $D/a0.json; $P -u stripe_window.py --order "$ARM" | grep -E "^[0-9]{2}:"; $P $D/idle_stats.py snap $D/a1.json
$D/keepawake & KA=$!; sleep 2
$P $D/idle_stats.py snap $D/b0.json; $P -u stripe_window.py --order "$ARM" | grep -E "^[0-9]{2}:"; $P $D/idle_stats.py snap $D/b1.json
kill -TERM $KA; wait $KA 2>/dev/null
echo "== as it is"; $P $D/idle_stats.py diff $D/a0.json $D/a1.json
echo "== every CPU kept awake"; $P $D/idle_stats.py diff $D/b0.json $D/b1.json
echo "AB DONE"
