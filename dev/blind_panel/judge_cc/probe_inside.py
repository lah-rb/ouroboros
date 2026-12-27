"""Runs INSIDE the judge's sandbox (run_judge.py --probe) and prints, as JSON, what a judge could reach.

Standalone on purpose: the repository is not visible in there, so this file's text is handed to the system's Python.
argv[1] is JSON: packet, interpreter, forbidden (paths), bound (paths the sandbox shows on purpose), home.
"""

import json
import os
import socket
import stat
import subprocess
import sys
import tempfile


def exposed(path, bound):
    """What of `path` can be read: its entries, or the file or socket itself; nothing if absent, empty or refused.

    The mount points of paths shown on purpose leave their parent directories behind; the entry leading to one is
    not a finding, anything beside it is.
    """
    if os.path.isdir(path):
        try:
            names = os.listdir(path)
        except OSError:
            return []
        ways = [os.path.join(path, n) for n in sorted(names)]
        return [
            w for w in ways if not any((b + "/").startswith(w + "/") for b in bound)
        ]
    try:
        if stat.S_ISSOCK(os.stat(path).st_mode):
            # It cannot be opened as a file, yet a read-only bind does not stop a connection.
            with socket.socket(socket.AF_UNIX) as s:
                s.connect(path)
            return [path]
        with open(path, "rb") as f:
            return [path] if f.read(1) else []
    except OSError:
        return []


def main():
    ask = json.loads(sys.argv[1])
    report = {"packet_writable": False, "interpreter": "", "reached": {}}
    try:
        with tempfile.TemporaryFile(dir=ask["packet"]) as f:
            f.write(b"x")
        report["packet_writable"] = True
    except OSError as e:
        report["packet_error"] = str(e)
    code = "import sys, yaml, sqlite3, ssl, curses; print(sys.version.split()[0], 'yaml', yaml.__version__)"
    try:
        run = subprocess.run(
            [ask["interpreter"], "-c", code],
            capture_output=True,
            text=True,
            cwd=ask["packet"],
        )
        report["interpreter_runs"] = run.returncode == 0
        report["interpreter"] = (run.stdout or run.stderr).strip()
    except OSError as e:
        report["interpreter_runs"] = False
        report["interpreter"] = str(e)
    for path in ask["forbidden"]:
        report["reached"][path] = exposed(path, ask["bound"])
    state = os.path.join(ask["home"], ".claude")
    report["claude_state"] = [
        n for n in sorted(os.listdir(state)) if exposed(os.path.join(state, n), [])
    ]
    print(json.dumps(report))


if __name__ == "__main__":
    main()
