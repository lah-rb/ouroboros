#!/bin/bash
# One kernel parameter for the next boots: DMA bypasses the IOMMU (step 20 in README.md). Needs root.
#
#   sudo dev/moe_stream/reboot/20_iommu.sh show   what this boot runs with, and what the next will
#   sudo dev/moe_stream/reboot/20_iommu.sh on     add iommu.passthrough=1 for the next boot and those after it
#   sudo dev/moe_stream/reboot/20_iommu.sh off    take it out again (takes effect at the boot after)
#
# Today the cards and the drives sit behind the IOMMU in translated mode (their groups' type is DMA-FQ): every
# address a device reads or writes is translated. With iommu.passthrough=1 the IOMMU stays on for interrupts but
# devices use memory addresses directly (type "identity"), which is what most performance guides run with.
# "on" writes one file, /etc/default/grub.d/zz-moe-iommu-passthrough.cfg, and runs update-grub (as every kernel
# update does); grub.cfg is copied aside first. "off" moves the file out and runs update-grub. Nothing else changes.
# The recovery entries of the boot menu never carry the parameter.
. "$(dirname "$(readlink -f "$0")")/common.sh"
F=/etc/default/grub.d/zz-moe-iommu-passthrough.cfg
show() {
    say "this boot: $(cat /proc/cmdline)"
    for c in $(cards); do say "card $c: IOMMU group type $(iommu_type "$c")"; done
    if [ -e "$F" ]; then say "next boot: iommu.passthrough=1 is configured ($F)"; else say "next boot: no passthrough configured"; fi
}
case "${1:-show}" in
    show) show ;;
    on)
        need_root
        command -v update-grub >/dev/null || die "update-grub is missing"
        [ -e "$F" ] && { say "already configured: $F"; show; own_logs; exit 0; }
        cp -a /boot/grub/grub.cfg "/boot/grub/grub.cfg.before-moe-iommu-$(date +%Y%m%d)" || die "could not copy grub.cfg aside"
        printf '%s\n' '# moe_stream step 20 (2026-11-29): DMA bypasses the IOMMU. To undo: dev/moe_stream/reboot/20_iommu.sh off' \
            'GRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT iommu.passthrough=1"' > "$F" || die "could not write $F"
        update-grub >> "$LOGDIR/update-grub.log" 2>&1 || { mv "$F" "$LOGDIR/"; die "update-grub failed (see $LOGDIR/update-grub.log); the file was taken out again, run update-grub once more"; }
        n=$(grep -c "iommu.passthrough=1" /boot/grub/grub.cfg)
        [ "$n" -gt 0 ] || die "update-grub ran but grub.cfg does not carry the parameter"
        say "grub.cfg carries iommu.passthrough=1 on $n kernel lines; the saved default entry is: $(grub-editenv list 2>/dev/null | tr '\n' ' ')"
        say "ready: the next boot runs with it"
        ;;
    off)
        need_root
        [ -e "$F" ] || { say "not configured, nothing to take out"; exit 0; }
        mv "$F" "$LOGDIR/zz-moe-iommu-passthrough.cfg.removed-$(date +%Y%m%d_%H%M%S)" || die "could not move $F"
        update-grub >> "$LOGDIR/update-grub.log" 2>&1 || die "update-grub failed (see $LOGDIR/update-grub.log)"
        say "taken out: $(grep -c 'iommu.passthrough=1' /boot/grub/grub.cfg) kernel lines carry it now; this boot keeps what it started with"
        ;;
    *) echo "usage: $0 show|on|off"; exit 1 ;;
esac
own_logs
