#!/bin/bash
# After the restart: is everything back, and with what settings? (step 20 in README.md) No root.
#
#   dev/moe_stream/reboot/30_after_boot.sh
. "$(dirname "$(readlink -f "$0")")/common.sh"
ok=1
H=/home/lah-rb  # not $HOME: under sudo that is root's
bad() { say "NOT AS EXPECTED: $*"; ok=0; }
say "== after boot, $(date '+%F %T'), up since $(uptime -s)"
say "kernel $(uname -r); command line: $(cat /proc/cmdline)"
[ "$(uname -r)" = 7.0.0-44-generic ] || bad "another kernel than before the restart (7.0.0-44-generic)"
grep -q "iommu.passthrough=1" /proc/cmdline && say "IOMMU: passthrough asked for" || say "IOMMU: no passthrough on the command line"
for c in $(cards); do say "card $c: IOMMU group type $(iommu_type "$c"), link up to $(cat /sys/bus/pci/devices/0000:$c/max_link_speed) x$(cat /sys/bus/pci/devices/0000:$c/current_link_width)"; done
for n in /sys/class/nvme/nvme*; do a=$(basename "$(readlink -f "$n/device")" | sed 's/^0000://'); say "drive $(cat "$n/serial" | tr -d ' ') at $a: IOMMU group type $(iommu_type "$a"), link $(cat "$n/device/current_link_speed") x$(cat "$n/device/current_link_width")"; done
[ "$(cards | wc -l)" = 2 ] || bad "not two NVIDIA cards on the bus"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>&1 | while read -r l; do say "nvidia-smi: $l"; done
nvidia-smi >/dev/null 2>&1 || bad "nvidia-smi does not answer (the driver is not loaded?)"
say "md: $(grep -A1 '^md' /proc/mdstat | tr -s ' ' | tr '\n' ' ')"
md=$(ls /sys/block | grep '^md' | head -1)
[ -n "$md" ] && [ "$(cat /sys/block/$md/md/uuid 2>/dev/null)" = 13dac2a4-5537-3342-bece-9f6e9266c40e ] && [ "$(cat /sys/block/$md/md/raid_disks)" = 3 ] || bad "the three-member array is not assembled (expected UUID 13dac2a4-..., 3 members)"
for m in /mnt/stream /mnt/rockolmo /mnt/rockolmo2 /home; do
    if mountpoint -q "$m"; then say "mounted $m: $(df -h --output=source,size,pcent "$m" | tail -1 | tr -s ' ')"; else bad "$m is not mounted (try: sudo mount $m)"; fi
done
n=$(ls /mnt/stream/mimo-v2.6-pro-rl/*.gguf 2>/dev/null | wc -l); [ "$n" = 7 ] && say "the MiMo set on the stripe: 7 parts, $(du -sh /mnt/stream/mimo-v2.6-pro-rl 2>/dev/null | cut -f1)" || bad "the MiMo set on the stripe has $n parts, not 7"
[ -e "$H/models/moe_stream/mimo-v2.6-pro-rl" ] && say "~/models resolves" || bad "~/models/moe_stream/mimo-v2.6-pro-rl does not resolve"
[ -x "$H/build/moe_stream/llama.cpp/build/bin/llama-completion" ] && say "the llama.cpp build is there" || bad "the llama.cpp build is missing"
say "transparent huge pages: $(cat /sys/kernel/mm/transparent_hugepage/enabled); perf_event_paranoid $(cat /proc/sys/kernel/perf_event_paranoid)"
say "GPU processes: $(nvidia-smi --query-compute-apps=name --format=csv,noheader 2>/dev/null | tr '\n' ';' | cut -c1-160)"
if [ "$ok" = 1 ]; then say "READY: tell Claude the machine is back (the log is $LOGDIR/steps.log)"; else say "NOT READY: see the lines above"; fi
