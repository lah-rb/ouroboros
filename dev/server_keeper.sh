#!/bin/bash
# Server-keeper — keep the LLMVP daemon alive for an overnight sweep. If the
# server PROCESS dies, relaunch it (+ re-warm the flow cache); tb is resilient to
# a server disconnect (the in-flight task fails, tb moves on), so keeping the
# server up is enough to finish all 80 tasks. CONSERVATIVE: restarts only on
# actual process death, never on a busy/slow health response, so it can't
# disrupt a live generation. Exits cleanly when the sweep (tb) finishes, or after
# too many restarts (a real, persistent failure worth a human look).
#
# By pid, never by name (2026-12-21; it found both with pgrep until then): the
# server it keeps is the one start_model.sh or this keeper started
# (dev/llmvp_dev_server.sh), and the sweep is the pid it is given. A server it
# did not start on port 8008 stops it with a message instead of a kill.
#   usage: dev/server_keeper.sh <config-name> <sweep-pid>
set -u
CONFIG="${1:?usage: server_keeper.sh <config> <sweep-pid>}"
SWEEP_PID="${2:?usage: server_keeper.sh <config> <sweep-pid>}"
ROOT=/Users/lah-rb/Repos/ouroboros
LLMVP=$ROOT/llmvp
cd "$ROOT"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
. "$ROOT/dev/llmvp_dev_server.sh"

health1(){ curl -s -m 5 -X POST http://localhost:8008/graphql -H 'Content-Type: application/json' \
  -d '{"query":"{ health { availableInstances } }"}' 2>/dev/null \
  | python3 -c "import json,sys;print(json.load(sys.stdin)['data']['health']['availableInstances'])" 2>/dev/null; }

restarts=0
log "keeper started for $CONFIG, sweep pid $SWEEP_PID"
while true; do
  # Exit once the sweep is gone (finished).
  if ! kill -0 "$SWEEP_PID" 2>/dev/null; then
    log "sweep finished — keeper exiting"; exit 0
  fi

  if ! dev_server_pid >/dev/null; then
    if port_8008_answers; then
      log "port 8008 answers, but not from the server this keeper keeps — needs a human"; exit 1
    fi
    restarts=$((restarts + 1))
    log "SERVER DOWN — relaunch #$restarts"
    printf '%s' "$CONFIG" > "$LLMVP/active_config.txt"
    dev_server_start
    ready=0
    for i in $(seq 1 120); do
      [ "$(health1)" = "1" ] && { log "  ready (~$((i*3))s); warming flow cache"; \
        .venv/bin/python dev/warm_flows.py >/dev/null 2>&1; ready=1; break; }
      sleep 3
    done
    [ "$ready" = "1" ] || log "  WARN: server did not report ready within ~6min"
    if [ "$restarts" -ge 10 ]; then
      log "max relaunches (10) reached — giving up, needs a human"; exit 1
    fi
  fi
  sleep 30
done
