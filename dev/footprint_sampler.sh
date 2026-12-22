#!/bin/bash
# Persistent process-footprint sampler (survives reboot, unlike /tmp). Logs the
# OWNED memory (phys_footprint + graphics-owned) that RSS/Activity-Monitor hide,
# every 120s, for ONE process: the pid in <pid-file>, read again at every sample
# (a server restarted under the same pid file is followed). Until 2026-12-21 it
# took the first process whose command line held api/main.py (pgrep), on the Mac
# possibly the website's LLMVP; no process is looked up by name. LLMVP's own
# server registers in /tmp/llmvp.pid; start_model.sh's in llmvp/logs/dev_server.pid.
# Usage: footprint_sampler.sh <pid-file> [out.csv]
PIDFILE=${1:?usage: footprint_sampler.sh <pid-file> [out.csv]}
OUT=${2:-/tmp/thrash_footprint.csv}
echo "ts,iso,rss_gb,phys_footprint,graphics_owned,server_pid" > "$OUT"
while true; do
  pid=$(cat "$PIDFILE" 2>/dev/null)
  kill -0 "$pid" 2>/dev/null || pid=""
  if [ -z "$pid" ]; then echo "$(date +%s),$(date +%H:%M:%S),,,,gone" >> "$OUT"; sleep 20; continue; fi
  fp=$(footprint "$pid" 2>/dev/null)
  phys=$(echo "$fp" | grep -iE "^[[:space:]]*phys_footprint:" | head -1 | sed -E 's/.*phys_footprint:[[:space:]]*//')
  gfx=$(echo "$fp" | grep -iE "graphics" | head -1 | grep -oE "[0-9.]+ ?[KMG]?B" | head -1)
  rss=$(ps -o rss= -p "$pid" 2>/dev/null | awk '{printf "%.2f",$1/1048576}')
  echo "$(date +%s),$(date +%H:%M:%S),$rss,${phys:-?},${gfx:-?},$pid" >> "$OUT"
  sleep 120
done
