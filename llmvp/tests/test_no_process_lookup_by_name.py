"""No process is looked up by name in llmvp/ or dev/ (the operator's standing rule, enforced here since 2026-12-21).

A tool signals, waits on or samples only the processes it started or is told about, by pid (or the process group
of a server it started in a session of its own). A lookup by name -- pgrep, pkill, killall, pidof, a `ps | grep`
or a `ps | awk '/.../'`, psutil's process_iter, `lsof -t` feeding a kill -- reaches whatever else runs on the
machine: on the Mac, the website's own LLMVP. Retired scripts live in dev/archive/ and run records in results
folders; neither is scanned. Comments and docstrings may tell the history; code may not do it.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCANNED = ("llmvp", "dev")
LOOKUP = re.compile(
    r"\b(pgrep|pkill|killall|pidof)\b|process_iter|\bps\b[^|\n]*\|\s*(grep|awk\s+'/)|lsof\s+-t"
)
#: Files whose matches are not a lookup on our machines, and why.
OUTSIDE = {
    "dev/tb_pty_probe.py": "its `ps -e | grep -c bash` runs inside a Terminal-Bench container (docker exec): it "
    "counts the container's shells, and that table holds nothing of ours",
}


def _skipped(rel: str) -> bool:
    return (
        rel.startswith(("dev/archive/", "llmvp/tests/"))
        or "/results" in rel
        or "/.venv/" in rel
        or rel in OUTSIDE
    )


def _python_code_lines(text: str) -> dict:
    """Line number -> text of a Python file's lines outside comments and docstrings
    (outside comments only, for a file this interpreter cannot parse)."""
    try:
        tree = ast.parse(text)
    except SyntaxError:  # newer syntax (a 3.12 f-string in an artifact)
        tree = ast.Module(body=[], type_ignores=[])
    prose: set = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body:
            first = body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                prose.update(range(first.lineno, first.end_lineno + 1))
    return {
        i: line
        for i, line in enumerate(text.splitlines(), 1)
        if i not in prose and not line.lstrip().startswith("#")
    }


def _shell_code_lines(text: str) -> dict:
    """Line number -> a shell script's line without its comment (a # at the start or after a blank)."""
    return {
        i: re.sub(r"(^|\s)#.*$", "", line)
        for i, line in enumerate(text.splitlines(), 1)
    }


def lookups(root: Path = ROOT) -> list:
    found = []
    for base in SCANNED:
        for path in sorted((root / base).rglob("*")):
            rel = path.relative_to(root).as_posix()
            if path.suffix not in (".py", ".sh") or not path.is_file() or _skipped(rel):
                continue
            text = path.read_text(errors="replace")
            lines = (
                _python_code_lines(text)
                if path.suffix == ".py"
                else _shell_code_lines(text)
            )
            found += [
                f"{rel}:{i}: {line.strip()[:120]}"
                for i, line in lines.items()
                if LOOKUP.search(line)
            ]
    return found


def test_no_tool_looks_a_process_up_by_name():
    assert lookups() == []


def test_the_scan_sees_a_lookup_in_code_and_not_in_prose(tmp_path):
    tool = tmp_path / "dev" / "tool.sh"
    tool.parent.mkdir(parents=True)
    tool.write_text(
        "# history: this used pgrep -f api/main.py\n"
        "echo ok  # not pkill\n"
        'pid=$(pgrep -f "api/main.py" | head -1)\n'
        "ps aux | grep llmvp\n"
        "lsof -ti:8008 | xargs kill -9\n"
    )
    py = tmp_path / "llmvp" / "core" / "x.py"
    py.parent.mkdir(parents=True)
    py.write_text(
        '"""Until then it ran `pgrep -f api/main.py`."""\n'
        "import subprocess\n"
        "# pkill was here\n"
        'subprocess.run(["pkill", "-f", "api/main.py"])\n'
        "for p in psutil.process_iter(): pass\n"
    )
    archived = tmp_path / "dev" / "archive" / "old.sh"
    archived.parent.mkdir(parents=True)
    archived.write_text("pkill -f api/main.py\n")
    assert [f.split(": ")[0] for f in lookups(tmp_path)] == [
        "llmvp/core/x.py:4",
        "llmvp/core/x.py:5",
        "dev/tool.sh:3",
        "dev/tool.sh:4",
        "dev/tool.sh:5",
    ]


def test_what_is_outside_the_rule_says_why():
    for rel, why in OUTSIDE.items():
        assert (ROOT / rel).is_file() and len(why) > 40
