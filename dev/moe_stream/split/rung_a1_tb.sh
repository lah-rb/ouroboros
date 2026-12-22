#!/bin/bash
# Rung A1's Thunderbolt arm: every arm of rung_a1.py over the Thunderbolt link, the one link fast
# enough behind the chipset to probe the DMI ceiling (plan section 3.5). It configures nothing:
# bringing the link up and addressing it (thunderbolt_net on the rig needs sudo; the Mac's
# Thunderbolt Bridge needs admin) is the operator's step. This only checks that it is up, then runs.
#
#   dev/moe_stream/split/rung_a1_tb.sh <the Mac's IPv4 on the link> [rig interface] [Mac interface]
#
# defaults: rig thunderbolt0, Mac bridge0. The Mac is reached through mac.sh ($A1_MAC_SH, default the
# session scratchpad's). Records: ~/tmp/rig_mac_split_20261222/rungA1/tb_<stamp>/ (summary.md there).
# About 13 minutes: 21 arms of 22 s, each waiting for the link and the drives to be quiet first.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
MAC_ADDR=${1:?usage: rung_a1_tb.sh <the Mac IPv4 on the link> [rig interface] [Mac interface]}
RIG_IF=${2:-thunderbolt0}
MAC_IF=${3:-bridge0}
MAC_SH=${A1_MAC_SH:-/tmp/claude-1000/s/965339193835/scratchpad/mac.sh}
export A1_MAC_SH=$MAC_SH

fail() { echo "NOT READY: $*" >&2; exit 1; }

peers=$(ls /sys/bus/thunderbolt/devices 2>/dev/null | grep -vE '^(domain[0-9]+|[0-9]+-0)$' | tr '\n' ' ')
[ -n "$peers" ] || fail "no Thunderbolt peer under /sys/bus/thunderbolt/devices (only the host's own router and domain)"
echo "Thunderbolt peers: $peers"
ip -br link show dev "$RIG_IF" >/dev/null 2>&1 || fail "no interface $RIG_IF on the rig (is thunderbolt_net loaded?)"
ip -br link show dev "$RIG_IF" | grep -q 'LOWER_UP' || fail "$RIG_IF has no carrier: $(ip -br link show dev "$RIG_IF")"
RIG_ADDR=$(ip -4 -o addr show dev "$RIG_IF" | awk '{print $4}' | cut -d/ -f1 | head -1)
[ -n "$RIG_ADDR" ] || fail "$RIG_IF has no IPv4 address"
echo "rig $RIG_IF $RIG_ADDR, speed $(cat /sys/class/net/"$RIG_IF"/speed 2>/dev/null || echo ?) Mb/s"
ping -c 3 -W 1 -I "$RIG_IF" "$MAC_ADDR" >/dev/null 2>&1 || fail "no ping reply from $MAC_ADDR on $RIG_IF"
[ -x "$MAC_SH" ] || fail "no Mac access script at $MAC_SH (set A1_MAC_SH)"
mac_if_state=$("$MAC_SH" 'bash -s' <<EOF
ifconfig $MAC_IF 2>/dev/null | grep -E 'status:|inet '
EOF
)
echo "$mac_if_state" | grep -q 'status: active' || fail "the Mac's $MAC_IF is not active: $mac_if_state"
echo "$mac_if_state" | grep -q "inet $MAC_ADDR " || fail "the Mac's $MAC_IF does not hold $MAC_ADDR: $mac_if_state"
echo "Mac $MAC_IF active with $MAC_ADDR"

exec python3 -u "$HERE/rung_a1.py" run --link tb --mac-addr "$MAC_ADDR" --rig-if "$RIG_IF" --mac-if "$MAC_IF" \
    --conns 1,4,8,16 --max-life 3000
