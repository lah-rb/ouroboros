# Sourced by dev/start_model.sh and dev/server_keeper.sh (set LLMVP first): the LLMVP server those scripts
# start, tracked by the pid they record when they start it.
#
# Until 2026-12-21 both found "the server" with `pgrep -f api/main.py` and cleared port 8008 with
# `lsof -ti:8008 | xargs kill -9`, which reach any LLMVP on the machine (the Mac's website server among them).
# The machines' rule is that no process is looked up by name, and a script signals only what it started: a
# server these scripts did not start is left alone, and a port it holds stops them with a message.

DEV_SERVER_PIDFILE=$LLMVP/logs/dev_server.pid

# The pid of the server these scripts started, if that pid is still an LLMVP server (read by pid, so a pid the
# system has given to another program since is not taken for it).
dev_server_pid() {
  [ -s "$DEV_SERVER_PIDFILE" ] || return 1
  local p
  p=$(cat "$DEV_SERVER_PIDFILE")
  case "$(ps -o command= -p "$p" 2>/dev/null)" in
    *api/main.py*) echo "$p"; return 0 ;;
  esac
  return 1
}

# Launch on the active config (llmvp/active_config.txt), detached, and record its pid.
dev_server_start() {
  mkdir -p "$LLMVP/logs"
  # The background job is nohup alone (not "cd && nohup"), so $! is the server's own pid: nohup execs it.
  ( cd "$LLMVP" || exit 1
    nohup .venv/bin/python api/main.py >> logs/llmvp_server.log 2>&1 < /dev/null &
    echo $! > "$DEV_SERVER_PIDFILE" )
}

# Stop the server these scripts started, if it is up: SIGTERM (a hard kill leaks the pool), up to 20 s, then
# SIGKILL for a wedged one. Nothing else is signalled.
dev_server_stop() {
  local p
  if ! p=$(dev_server_pid); then rm -f "$DEV_SERVER_PIDFILE"; return 0; fi
  echo "SIGTERM the dev server, pid $p"
  kill -TERM "$p" 2>/dev/null
  for _ in $(seq 1 20); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
  if kill -0 "$p" 2>/dev/null; then echo "  stuck -> SIGKILL"; kill -KILL "$p" 2>/dev/null; sleep 2; fi
  rm -f "$DEV_SERVER_PIDFILE"
}

# Whether anything accepts connections on port 8008 (curl's exit 7: could not connect).
port_8008_answers() {
  curl -s -m 3 -o /dev/null http://localhost:8008/ 2>/dev/null
  [ $? -ne 7 ]
}
