#!/bin/bash
# One Claude Code run of the tier mission statement (2026-12-19).  $1 = tag, $2 = model id, $3 = prompt file
# Stock Claude Code 2.1.301 in print mode: no user, project or local settings, no MCP servers, no auto-memory;
# file edits accepted inside the working directory; Bash runs in Claude Code's own sandbox (writes confined to
# the working directory, network to PyPI only, no read of the home directory or the data drives); nobody answers
# a prompt, so anything that would ask is denied. The prompt is the mission statement and nothing else.
set -u
TAG=$1; MODEL=$2; PROMPT=$3
OUT=/home/lah-rb/ouroboros-runs/frontier_cc_20261219
S=/tmp/claude-1000/s/965339193835/scratchpad/cc/$TAG
W=$S/project; BIN=$S/bin; O=$OUT/$TAG
mkdir -p "$W" "$BIN" "$O"
[ -e "$BIN/uv" ] || cp /home/lah-rb/.local/bin/uv "$BIN/uv"
[ -e "$BIN/python" ] || ln -s /usr/bin/python3 "$BIN/python"
SETTINGS='{"permissions":{"blockReadsOutsideWorkingDirectories":true},"sandbox":{"enabled":true,"failIfUnavailable":true,"autoAllowBashIfSandboxed":true,"allowUnsandboxedCommands":false,"filesystem":{"denyRead":["~/.claude/.credentials.json"]},"network":{"allowedDomains":["pypi.org","files.pythonhosted.org"],"strictAllowlist":true}}}'
cd "$W"
date -u +%Y-%m-%dT%H:%M:%SZ > "$O/started_utc"
t0=$(date +%s.%N)
timeout --signal=INT --kill-after=120 ${WALL:-3h} env -i \
  HOME=/home/lah-rb USER=lah-rb LOGNAME=lah-rb LANG=C.UTF-8 SHELL=/bin/bash TERM=dumb \
  PATH="$BIN:/usr/local/bin:/usr/bin:/bin" \
  DISABLE_AUTOUPDATER=1 CLAUDE_CODE_DISABLE_AUTO_MEMORY=1 \
  UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 \
  GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=builder GIT_AUTHOR_EMAIL=builder@localhost GIT_COMMITTER_NAME=builder GIT_COMMITTER_EMAIL=builder@localhost \
  /home/lah-rb/.local/bin/claude -p "$(cat "$PROMPT")" \
    --model "$MODEL" \
    --setting-sources "" --settings "$SETTINGS" --strict-mcp-config \
    --permission-mode acceptEdits --permission-prompts none \
    --disallowedTools "WebFetch,WebSearch" \
    --max-budget-usd ${BUDGET:-60} \
    --output-format stream-json --verbose --no-session-persistence \
    > "$O/stream.jsonl" 2> "$O/stderr.log"
rc=$?
t1=$(date +%s.%N)
date -u +%Y-%m-%dT%H:%M:%SZ > "$O/ended_utc"
python3 - "$O" "$TAG" "$MODEL" "$rc" "$t0" "$t1" <<'P'
import json, sys, os
o, tag, model, rc, t0, t1 = sys.argv[1:]
init = result = None
n = 0
for line in open(os.path.join(o, "stream.jsonl"), errors="replace"):
    line = line.strip()
    if not line:
        continue
    try:
        ev = json.loads(line)
    except Exception:
        continue
    n += 1
    if ev.get("type") == "system" and ev.get("subtype") == "init" and init is None:
        init = ev
    if ev.get("type") == "result":
        result = ev
keep_init = {k: init.get(k) for k in ("model", "permissionMode", "tools", "mcp_servers", "slash_commands", "skills", "plugins", "agents", "claude_code_version", "apiKeySource", "output_style", "cwd")} if init else None
keep_res = {k: result.get(k) for k in ("subtype", "is_error", "duration_ms", "duration_api_ms", "num_turns", "total_cost_usd", "usage", "modelUsage", "permission_denials", "stop_reason", "terminal_reason", "errors")} if result else None
json.dump({"tag": tag, "model_asked": model, "exit_code": int(rc), "wall_s": round(float(t1) - float(t0), 1), "events": n, "init": keep_init, "result": keep_res}, open(os.path.join(o, "run.json"), "w"), indent=1)
print(tag, "rc", rc, "wall_s", round(float(t1) - float(t0), 1), "events", n, "result", (keep_res or {}).get("subtype"), "turns", (keep_res or {}).get("num_turns"), "cost", (keep_res or {}).get("total_cost_usd"))
P
rm -rf "$O/artifact_raw"; cp -a "$W" "$O/artifact_raw"
echo "$(date +%T) $TAG done rc=$rc"
