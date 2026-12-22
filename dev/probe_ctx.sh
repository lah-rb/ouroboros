#!/bin/bash
# Launch the LLMVP context-ceiling probe, detached, from anywhere.
#
#   bash dev/probe_ctx.sh <config>[,<config>...] [extra --probe-* flags]
#   bash dev/probe_ctx.sh active
#
# WHY A WRAPPER FOR A ONE-LINE COMMAND. `api/main.py` resolves ./configs,
# ./data and ./logs relative to the CWD, so it must be started from llmvp/.
# Every ad-hoc invocation of the form
#
#     daemonize.py LOG bash -c "exec .venv/bin/python api/main.py --probe-context X"
#
# inherits the caller's directory instead, fails with
# "can't open file '.../api/main.py'", and — because it is detached — reports
# success while writing that error to a log nobody reads. That happened three
# times on 2026-07-29, and twice it was mistaken for a probe that had started.
#
# So: the cd lives here, the launch is verified before returning, and a failure
# is a non-zero exit rather than a silent one.
set -u
ROOT=/Users/lah-rb/Repos/ouroboros
LLMVP=$ROOT/llmvp
RUNS=$HOME/ouroboros-runs
# The probe this launcher started last, by its pid (the probe's own process: the
# launched shell writes its pid and execs the probe). Until 2026-12-21 this script
# found probes and servers with `pgrep -f`, by name; the machines' rule is that no
# process is looked up by name. The probe itself refuses a rung whose port already
# answers and stops only the servers it starts, so a server on the machine is not
# this launcher's to check.
PIDFILE=$RUNS/ctx_probe.pid

[ $# -ge 1 ] || { echo "usage: bash dev/probe_ctx.sh <configs> [--probe-* flags]"; exit 2; }
CONFIGS=$1; shift
mkdir -p "$RUNS"

running() {  # the pid in PIDFILE is still a context probe (read by pid)
  [ -s "$PIDFILE" ] || return 1
  case "$(ps -o command= -p "$(cat "$PIDFILE")" 2>/dev/null)" in
    *--probe-context*) return 0 ;;
  esac
  return 1
}

if running; then
  echo "a context probe is already running: pid $(cat "$PIDFILE")"
  ps -o command= -p "$(cat "$PIDFILE")" | cut -c1-100
  exit 1
fi
rm -f "$PIDFILE"

STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$RUNS/ctx_sweep_console_$STAMP.log
python3 "$ROOT/dev/daemonize.py" "$LOG" \
  bash -c "echo \$\$ > '$PIDFILE'; cd '$LLMVP' && exec .venv/bin/python api/main.py --probe-context '$CONFIGS' $*"

# VERIFY, do not assume. A detached launch that dies immediately still returns 0.
for _ in $(seq 1 15); do
  if running; then
    echo "probe running: pid $(cat "$PIDFILE")"
    echo "console: $LOG"
    exit 0
  fi
  sleep 1
done
echo "PROBE DID NOT START — console tail:"
tail -5 "$LOG" 2>/dev/null
exit 1
