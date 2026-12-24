#!/bin/bash
# The card gate of a build of the split: what has to hold before its bundle and its member serve. One command, five parts, each its own
# process with its own log; a part that fails does not keep the next from running, and the last lines say how each ended.
#
#   systemd-run --user --scope -q split_gate.sh <mac.sh>             about 42 GPU minutes, 123 at most (the first four took 22)
#
#   ab      5 / 25   rung4.py 4a, 4b: the member's sum joins once under tensor split; the switch off is the live tree's text
#   short   6 / 14   follow_cards.py: the fixed set and the one that follows on one turn, following twice, bit for bit
#   packs   4 / 10   the single-copy pack's own gate, on this bundle (single_copy/card_gate.sh)
#   serve  10 / 28   serve_cards.py: LLMVP on mimo-v2.6-pro-split-lean05, sessions, a rewind, the read-back, health after each
#   variant 19 / 46  variant_cards.py: the same on a model with another always-on part (VARIANT names its config); first that
#                    each model's member refuses the other's rig by name; then the slots that fit and the first MoE layer
#
# PARTS="short serve" before it runs some. The cards must be free and LLMVP stopped (each part checks); the Mac's lock free and its
# port 8008 silent. SIGTERM stops the running part, which stops its member and its server.
cd "$(dirname "$0")" || exit 1
MAC=${1:?the ssh wrapper to the Mac}
PY=${PY:-$HOME/Repos/ouroboros/llmvp/.venv/bin/python}
OUT=${OUT:-$HOME/tmp/rig_mac_split_20261222/merged}
SINGLE_COPY=${SINGLE_COPY:-../single_copy/card_gate.sh}
RUN=gate_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT/$RUN"
trap 'echo "told to stop"; kill -TERM "$child" 2>/dev/null; wait "$child"; exit 1' TERM INT
declare -A said
for part in ${PARTS:-ab short packs serve variant}; do
    log=$OUT/$RUN/$part.log
    # each part pins 96 GiB and wants them free, not merely available
    "$PY" drop_cache.py ${MODELS:-/mnt/rockolmo/models/moe_stream /mnt/rockolmo2/single_copy_test /mnt/stream}
    echo "$(date +%H:%M:%S) $part: $log"
    case $part in
    ab) "$PY" -u rung4.py window --steps 4a,4b --tag "$RUN-ab" --mac-sh "$MAC" > "$log" 2>&1 & ;;
    short) "$PY" -u follow_cards.py window --steps short --tag "$RUN-short" --mac-sh "$MAC" > "$log" 2>&1 & ;;
    packs) OUT="$OUT/$RUN" bash "$SINGLE_COPY" > "$log" 2>&1 & ;;
    serve) "$PY" -u serve_cards.py window --tag "$RUN-serve" --mac-sh "$MAC" > "$log" 2>&1 & ;;
    variant) "$PY" -u variant_cards.py window --tag "$RUN-variant" --mac-sh "$MAC" --config "${VARIANT:-mimo-v2.6-pro-split-iq4xs-lean05}" > "$log" 2>&1 & ;;
    *) echo "no part $part"; exit 2 ;;
    esac
    child=$!
    wait $child
    said[$part]="exit $?: $(tail -1 "$log")"
    echo "$(date +%H:%M:%S) $part ends, ${said[$part]}"
    sleep 15 # the cards and the Mac's memory settle
done
bad=0
for part in ${PARTS:-ab short packs serve variant}; do
    echo "$part: ${said[$part]}"
    [[ ${said[$part]} == "exit 0:"* ]] || bad=1
done
[ $bad = 0 ] && echo "SPLIT GATE PASS" || echo "SPLIT GATE FAIL"
exit $bad
