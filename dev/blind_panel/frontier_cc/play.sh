#!/bin/bash
# play.sh <dir> <tail-lines> <launch command...> : commands on stdin, one a line; a fresh save-free copy each time
D=$1; N=$2; shift 2
T=$(mktemp -d /tmp/claude-1000/s/965339193835/scratchpad/play.XXXXXX)
cp -a "$D/." "$T/"
( cd "$T" && PYTHONDONTWRITEBYTECODE=1 timeout 60 "$@" 2>&1 | tail -n "$N" | cut -c1-170 )
echo "[rc=${PIPESTATUS[0]}]"
rm -rf "$T"
