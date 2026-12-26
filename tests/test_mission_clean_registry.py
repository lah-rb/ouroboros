"""Every store that keeps something for a mission is registered with `mission clean` (agent/cleanup/holders.py).

A store that is not registered leaves its files behind, where nothing lists them (the operator asked for one canonical
removal, 2026-12-25). So the source is read for the two places stores write by name: under a workspace's .agent, and
under the server's logging.directory. A name found there and not in the registry fails here.
"""

from __future__ import annotations

import ast
import functools
import importlib
from pathlib import Path

import pytest

from agent.cleanup.holders import AGENT_ENTRIES, HOLDERS, SERVER_STORES

REPO = Path(__file__).resolve().parents[1]
#: Where ``agent_dir`` is the agent's own SOURCE directory (agent/paths.py agent_dir), not a workspace's .agent.
SOURCE_READERS = {"agent/blueprint/analyzer.py", "agent/flow_lint.py"}


def _sources(*tops: str):
    for top in tops:
        root = REPO / top
        for path in [root] if root.is_file() else sorted(root.rglob("*.py")):
            if not {".venv", "tests", "models"} & set(path.relative_to(REPO).parts):
                yield path, ast.parse(path.read_text(encoding="utf-8"))


def _module_constants(path: Path) -> dict:
    """The module's own globals, for a name used in a path; {} for a file that is no importable module (a tool that
    runs in its own venv): only its literals are read."""
    rel = path.relative_to(REPO).with_suffix("")
    if rel.parts[0] not in ("agent", "mcp_servers") or rel.name == "__main__":
        return {}
    try:
        return vars(importlib.import_module(".".join(rel.parts)))
    except ImportError:
        return {}


def _text(node: ast.AST, names: dict) -> str | None:
    """A path expression as text ("\\0" for a part that is not a constant), or None when it is no path expression."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(_text(v, names) or "\0" for v in node.values)
    if isinstance(node, ast.FormattedValue):
        return _text(node.value, names)
    if isinstance(node, ast.Name):
        if node.id == "agent_dir":
            return "\0/.agent"
        value = names.get(node.id)
        return str(value) if isinstance(value, (str, Path)) else "\0"
    if isinstance(node, ast.Attribute):
        return "\0/.agent" if node.attr in ("agent_dir", "_agent_dir") else "\0"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        parts = (_text(node.left, names), _text(node.right, names))
        return "/".join(p if p is not None else "\0" for p in parts)
    if isinstance(node, ast.Call):
        name = ast.unparse(node.func)
        if name.endswith("agent_dir_path"):
            return "\0/.agent"
        if name.endswith("_file_path") and node.args:
            return "\0/.agent/" + (_text(node.args[0], names) or "\0")
        if name.endswith("path.join") or name in ("Path", "pathlib.Path"):
            return "/".join(_text(a, names) or "\0" for a in node.args)
    return "\0"


def _agent_names() -> dict[str, set[str]]:
    """{name under .agent: the files whose source builds it}."""
    found: dict[str, set[str]] = {}
    for path, tree in _sources(
        "agent", "tools", "mcp_servers", "adapters", "ouroboros.py"
    ):
        rel = path.relative_to(REPO).as_posix()
        if rel.startswith("agent/cleanup/") or rel in SOURCE_READERS:
            continue
        names = _module_constants(path)
        prose = {
            id(n.value)
            for n in ast.walk(tree)
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
        }
        texts = [
            _text(n, names)
            for n in ast.walk(tree)
            if id(n) not in prose
            and isinstance(n, (ast.Constant, ast.JoinedStr, ast.BinOp, ast.Call))
        ]
        texts += [str(v) for v in names.values() if isinstance(v, (str, Path))]
        for text in texts:
            if not text or " " in text or "\n" in text or ".agent/" not in text:
                continue  # a sentence is not a path
            before, _, rest = text.partition(".agent/")
            name = rest.split("/")[0].rstrip(").,:;`'\"")
            if before.strip("\0")[-1:] in ("", "/") and name and "\0" not in name:
                if "*" not in name and name != "...":
                    found.setdefault(name, set()).add(rel)
    return found


@functools.lru_cache(maxsize=1)
def _found() -> dict[str, set[str]]:
    return _agent_names()


def test_every_name_the_source_writes_under_agent_is_registered():
    unknown = {n: sorted(w) for n, w in _found().items() if n not in AGENT_ENTRIES}
    assert not unknown, f"register in agent/cleanup/holders.py AGENT_ENTRIES: {unknown}"


def test_the_scan_sees_each_way_a_store_builds_its_path():
    """One name for each idiom, so the scan above cannot pass by seeing nothing: a constant, an f-string over AGENT_DIR,
    Path(".agent") / x, os.path.join(AGENT_DIR, x), the manager's _file_path(x), a / chain, agent_dir_path.
    """
    seen = set(_found())
    assert {
        "charters.yaml",
        "quarantine",
        "ocr_loop_restore",
        "balancer.jsonl",
        "events.json",
        "swarm_perf.jsonl",
        "shell_history",
        "history",
        "archive",
    } <= seen


def test_no_name_is_registered_that_nothing_writes():
    """`traces` is the retired layout the importer still reads."""
    assert set(AGENT_ENTRIES) <= set(_found()) | {"traces"}


def _log_names() -> dict[str, set[str]]:
    """{name joined onto the server's logging.directory: files}, through one assignment."""
    found: dict[str, set[str]] = {}
    for path, tree in _sources("llmvp"):
        constants = {
            t.id: n.value.value
            for n in tree.body
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
            for t in n.targets
            if isinstance(t, ast.Name) and isinstance(n.value.value, str)
        }
        imported = {"DIRECTORY": "token_records", "CAPTURE_FILE": "captured_raw.jsonl"}
        for scope in ast.walk(tree):
            if not isinstance(scope, ast.FunctionDef):
                continue
            alias = {"logs_dir"}
            for n in ast.walk(scope):
                if isinstance(n, ast.Assign) and "logging.directory" in ast.unparse(
                    n.value
                ):
                    alias |= {ast.unparse(t) for t in n.targets}

            def is_logs(node: ast.AST) -> bool:
                text = ast.unparse(node)
                for wrap in ("str(", "Path("):
                    if text.startswith(wrap) and text.endswith(")"):
                        text = text[len(wrap) : -1]
                return text.endswith("logging.directory") or text in alias

            for n in ast.walk(scope):
                pair = None
                if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
                    pair = (n.left, n.right)
                elif (
                    isinstance(n, ast.Call)
                    and ast.unparse(n.func).endswith("path.join")
                    and len(n.args) > 1
                ):
                    pair = (n.args[0], n.args[1])
                if pair is None or not is_logs(pair[0]):
                    continue
                right = pair[1]
                name = (
                    right.value
                    if isinstance(right, ast.Constant)
                    else {**imported, **constants}.get(ast.unparse(right))
                )
                found.setdefault(str(name), set()).add(
                    path.relative_to(REPO).as_posix()
                )
    return found


def test_every_name_the_server_writes_beside_its_logs_is_accounted_for():
    found = _log_names()
    unknown = {n: sorted(w) for n, w in found.items() if n not in SERVER_STORES}
    assert not unknown, f"say in SERVER_STORES whose it is: {unknown}"
    assert set(found) == set(SERVER_STORES), "the scan sees each of them"


def test_a_server_store_said_to_have_a_holder_has_one():
    held = [w.removeprefix("holder: ") for w in SERVER_STORES.values() if w.startswith("holder: ")]  # fmt: skip
    assert held and set(held) <= {h.name for h in HOLDERS}


@pytest.mark.parametrize("name", ["mission.json", "history"])
def test_what_the_others_are_found_by_goes_last(name):
    assert name in list(AGENT_ENTRIES)[-2:]
    assert HOLDERS[-1].name == "agent state"
