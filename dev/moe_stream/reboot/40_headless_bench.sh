#!/bin/bash
# OPTIONAL, from a text console only: the copy benchmark with no desktop on the cards (step 20 in README.md).
#
# Card 0's link carries 6.5 % less than card 1's, and card 0 is the card with the desktop. This stops the display
# manager, runs upload_bench on both cards at the default read request size and at 4096 bytes, puts the size back
# and starts the display manager again. IT ENDS EVERY GRAPHICAL SESSION, so run it right after a restart, BEFORE
# logging in to the desktop: at the login screen press Ctrl+Alt+F3, log in on the text console, then
#
#   sudo dev/moe_stream/reboot/40_headless_bench.sh
#
# About 40 seconds. The numbers go to ~/tmp/moe_reboot/headless_bench_<time>.txt. Ctrl+Alt+F1 (or F2) goes back.
. "$(dirname "$(readlink -f "$0")")/common.sh"
need_root
U=${SUDO_USER:-lah-rb}
EXE=/home/lah-rb/tmp/moe_stripe/upload_bench/upload_bench
MRRS="$(dirname "$(readlink -f "$0")")/10_mrrs.sh"
[ -x "$EXE" ] || die "$EXE is missing (python dev/moe_stream/upload_bench.py builds it)"
case "$(tty)" in /dev/tty[0-9]*) ;; *) die "this is not a text console ($(tty)): it would end the session you are running it from" ;; esac
open_desktop=0
for s in $(loginctl list-sessions --no-legend 2>/dev/null | awk '{print $1}'); do
    t=$(loginctl show-session "$s" -p Type --value 2>/dev/null); c=$(loginctl show-session "$s" -p Class --value 2>/dev/null)
    case "$c:$t" in user:wayland|user:x11) open_desktop=1 ;; esac
done
if [ "$open_desktop" = 1 ]; then
    echo "A desktop session is open. Stopping the display manager ENDS it and closes everything in it. Type yes to go on:"
    read -r a; [ "$a" = yes ] || exit 1
fi
OUT="$LOGDIR/headless_bench_$(date +%Y%m%d_%H%M%S).txt"
restore() { "$MRRS" 512 >> "$OUT" 2>&1; systemctl start gdm; own_logs; }
trap restore EXIT
systemctl stop gdm || die "could not stop gdm"
sleep 5
CFG="--cfg 1,3342336,1,2d --cfg 1,3342336,1,2d --cfg 1,3342336,0,1d --cfg 1,200540160,1,1d"
{
    echo "headless upload_bench, $(date '+%F %T'); command line: $(cat /proc/cmdline)"
    for c in $(cards); do echo "card $c: IOMMU group type $(iommu_type "$c")"; done
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
    for size in 512 4096; do
        "$MRRS" "$size"
        for mem in malloc huge; do
            echo "== read request $size bytes, memory $mem"
            sudo -u "$U" "$EXE" --mem "$mem" --devs 01 --total-gb 20 $CFG
        done
    done
} > "$OUT" 2>&1
say "headless bench written: $OUT"
cat "$OUT"
