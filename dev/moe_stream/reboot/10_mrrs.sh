#!/bin/bash
# The cards' PCIe maximum read request size (step 20 in README.md). Needs root; goes back to 512 at the next boot.
#
#   sudo dev/moe_stream/reboot/10_mrrs.sh show    what each card has now
#   sudo dev/moe_stream/reboot/10_mrrs.sh 4096    set both cards to 4096 bytes
#   sudo dev/moe_stream/reboot/10_mrrs.sh 512     back to the default
#
# A copy from host memory to a card is the card READING that memory, in requests of at most this size. It is 512
# bytes on both (the PCIe default); 4096 is the largest the standard allows and any root port must serve it.
# It is bits 14:12 of the Device Control register: 2 = 512 bytes, 5 = 4096.
. "$(dirname "$(readlink -f "$0")")/common.sh"
need_root
command -v setpci >/dev/null || die "setpci is missing (package pciutils)"
C=$(cards); [ -n "$C" ] || die "no NVIDIA card found on the PCI bus"
show() {
    for c in $C; do
        v=$(setpci -s "$c" CAP_EXP+8.w) || die "could not read $c"
        say "card $c: Device Control 0x$v, maximum read request $((128 << ((0x$v >> 12) & 7))) bytes"
    done
}
case "${1:-show}" in
    show) show ;;
    4096) for c in $C; do setpci -s "$c" CAP_EXP+8.w=5000:7000 || die "could not write $c"; done; show ;;
    512)  for c in $C; do setpci -s "$c" CAP_EXP+8.w=2000:7000 || die "could not write $c"; done; show ;;
    *) echo "usage: $0 show|4096|512"; exit 1 ;;
esac
own_logs
