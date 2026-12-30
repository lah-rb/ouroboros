"""What crosses between steps outside the declared context, counted.

Each carrier is counted at the places that write it and read it in agent/
(the effects layer, the runtime and the persistence layer excluded: they
carry, they do not decide)."""

from __future__ import annotations

import ast
import functools
from collections import Counter
from dataclasses import dataclass

from dev.flow_contract.fields import REPO
from dev.flow_contract.table import Step

INFERENCE = {"run_inference", "session_inference", "run_vision"}
_CARRYING = ("agent/effects/", "agent/persistence/", "agent/history/")
_FILE_CALLS = {"write_file": "write", "append_file": "write", "read_file": "read"}


@dataclass(frozen=True)
class Site:
    where: str
    function: str
    what: str
    config: tuple[str, ...] = ()
    repeated: bool = False  # inside a loop or a worker function


@functools.cache
def _trees() -> dict[str, ast.Module]:
    out = {}
    for path in sorted((REPO / "agent").rglob("*.py")):
        name = str(path.relative_to(REPO))
        if not name.startswith(_CARRYING):
            out[name] = ast.parse(path.read_text(encoding="utf-8"))
    return out


def _repeated(top: ast.AST) -> set[ast.AST]:
    """Nodes of ``top`` inside a loop, a comprehension or a nested function."""
    loops = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.GeneratorExp)
    nested = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
    return {
        inner
        for node in ast.walk(top)
        if isinstance(node, loops) or (isinstance(node, nested) and node is not top)
        for inner in ast.walk(node)
    }


def _calls(names: set[str]) -> list[tuple[str, str, ast.Call, str]]:
    """(file, enclosing top-level function, call, called name)."""
    found = []
    for file, tree in _trees().items():
        for top in tree.body:
            for node in ast.walk(top):
                if isinstance(node, ast.Call):
                    called = getattr(node.func, "attr", getattr(node.func, "id", ""))
                    if called in names:
                        found.append((file, getattr(top, "name", ""), node, called))
    return found


def model_calls() -> list[Site]:
    """Model calls made inside actions, with the request keys each states."""
    out = []
    again = {
        n for tree in _trees().values() for top in tree.body for n in _repeated(top)
    }
    for file, function, node, called in _calls(INFERENCE):
        if not file.startswith("agent/actions/"):
            continue
        keys: list[str] = []
        for arg in [*node.args, *(k.value for k in node.keywords)]:
            if isinstance(arg, ast.Dict):
                keys += [k.value for k in arg.keys if isinstance(k, ast.Constant)]
        out.append(
            Site(
                f"{file}:{node.lineno}",
                function,
                called,
                tuple(sorted(keys)),
                node in again,
            )
        )
    return out


def notes() -> list[Site]:
    """Notes written, with their category where it is a constant."""
    out = []
    for file, function, node, called in _calls({"push_note", "NoteRecord"}):
        words = {k.arg: k.value for k in node.keywords}
        category = words.get("category")
        value = category.value if isinstance(category, ast.Constant) else "(computed)"
        out.append(Site(f"{file}:{node.lineno}", function, str(value)))
    return out


def workspace_files() -> list[Site]:
    out = []
    for file, function, node, called in _calls(set(_FILE_CALLS)):
        if file.startswith("agent/actions/"):
            out.append(Site(f"{file}:{node.lineno}", function, _FILE_CALLS[called]))
    return out


def agent_files() -> Counter:
    """Names under .agent/ that code outside storage spells out."""
    out: Counter = Counter()
    for tree in _trees().values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                text = node.value
                if text.startswith(".agent/") and " " not in text and len(text) > 7:
                    out[text] += 1
    return out


def databank_writes() -> list[Site]:
    """Rows booked through the databank's own writers."""
    names = {
        "append_records",
        "append_extraction_records",
        "update_papers_row",
        "update_extraction_row",
    }
    return [Site(f"{f}:{n.lineno}", fn, c) for f, fn, n, c in _calls(names)]


def record_traffic(steps: dict[tuple[str, str], Step], prefix: str) -> dict:
    """Fields under ``prefix`` written by one step and read by another."""
    writers: dict[str, set] = {}
    readers: dict[str, set] = {}
    for at, step in steps.items():
        for path in step.reads:
            readers.setdefault(path, set()).add(at)
        for write in step.access.writes:
            writers.setdefault(write.path, set()).add(at)
    out = {}
    for path in sorted({*writers, *readers}):
        if path.startswith(prefix) and not path.endswith("*"):
            made, used = writers.get(path, set()), readers.get(path, set())
            out[path] = (len(made), len(used), bool(made and used - made))
    return out
