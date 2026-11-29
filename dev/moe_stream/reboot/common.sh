# Shared by the step 20 scripts (2026-11-29). Sourced, not run.
LOGDIR=/home/lah-rb/tmp/moe_reboot
mkdir -p "$LOGDIR" 2>/dev/null
say() { echo "$*"; echo "$(date '+%F %T') $*" >> "$LOGDIR/steps.log" 2>/dev/null; }
die() { say "FAILED: $*"; exit 1; }
need_root() { [ "$(id -u)" = 0 ] || { echo "run this one with sudo"; exit 1; }; }
own_logs() { [ -n "${SUDO_UID:-}" ] && chown -R "$SUDO_UID:${SUDO_GID:-$SUDO_UID}" "$LOGDIR" 2>/dev/null; return 0; }
# the two cards: every NVIDIA display function on the PCI bus, by address (the addresses hold between boots, the check is cheap)
cards() {
    for d in /sys/bus/pci/devices/*; do
        [ "$(cat "$d/vendor" 2>/dev/null)" = 0x10de ] || continue
        case "$(cat "$d/class" 2>/dev/null)" in 0x0300*) basename "$d" | sed 's/^0000://';; esac
    done
}
iommu_type() { # of the group a PCI device sits in: DMA-FQ / DMA = translated, identity = passed through
    g=$(basename "$(readlink "/sys/bus/pci/devices/0000:$1/iommu_group" 2>/dev/null)" 2>/dev/null)
    [ -n "$g" ] && cat "/sys/kernel/iommu_groups/$g/type" 2>/dev/null || echo "no group"
}
