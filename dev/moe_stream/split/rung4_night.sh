#!/bin/bash
# Rung 4's second window and the lean stage, back to back: 4c, then the three lean texts, each a window of its own with its own
# console log (--out/window2-<step>-<n>.log) and record (.json). A step that fails is tried once more (a lean step goes on after its last
# finished arm) and never keeps the next from running.
#
#   systemd-run --user --scope -q rung4_night.sh <mac.sh>
#
# Told to stop (SIGTERM), it stops the window that is running, which stops its member and frees the Mac's lock.
cd "$(dirname "$0")" || exit 1
MAC=${1:?the ssh wrapper to the Mac}
PY=${PY:-$HOME/Repos/ouroboros/llmvp/.venv/bin/python}
OUT=${OUT:-$HOME/tmp/rig_mac_split_20261222/rung4}
SUM=$OUT/night.log
say() { echo "$(date '+%H:%M:%S') $*" | tee -a "$SUM"; }
trap 'say "told to stop"; kill -TERM "$child" 2>/dev/null; wait "$child"; exit 1' TERM INT
for step in ${STEPS:-4c lean-code2 lean-prose2 lean-reasoning2}; do
    for try in 1 2; do
        if grep -qs '^all passed' "$OUT"/window2-"$step"-*.log; then say "$step: done"; break; fi
        n=1; while [ -e "$OUT/window2-$step-$n.json" ] || [ -e "$OUT/window2-$step-$n.log" ]; do n=$((n + 1)); done
        tag=window2-$step-$n
        say "$tag starts"
        "$PY" -u rung4.py --mac-sh "$MAC" window --tag "$tag" --steps "$step" > "$OUT/$tag.log" 2>&1 &
        child=$!
        wait $child; code=$?
        say "$tag ends, exit $code: $(tail -1 "$OUT/$tag.log")"
        [ $code = 0 ] && break
        [ $try = 1 ] && sleep 20 # the cards and the Mac's memory settle
    done
done
say "the night's steps are over"
