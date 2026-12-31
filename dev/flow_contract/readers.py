"""Which stored fields of a mission some code reads: the scan's half of the
guard in tests/test_stored_fields_have_readers.py."""

from __future__ import annotations

import ast
import functools
import json
from pathlib import Path

from dev.flow_contract.fields import REPO, field_path, record_paths
from dev.flow_contract.table import Step, build_steps, flows_file


def stored() -> dict[str, str]:
    """``Record.field`` -> its path in the mission, for every stored field."""
    return {
        f"{cls.__name__}.{name}": field_path(cls, name)
        for cls in record_paths()
        for name in cls.model_fields
    }


@functools.cache
def _statements(file: str) -> list[ast.stmt]:
    tree = ast.parse((REPO / file).read_text(encoding="utf-8"))
    return [n for n in ast.walk(tree) if isinstance(n, ast.stmt)]


def _is_log(stmt: ast.stmt) -> bool:
    call = stmt.value if isinstance(stmt, ast.Expr) else None
    func = call.func if isinstance(call, ast.Call) else None
    return isinstance(func, ast.Attribute) and ast.unparse(func.value) == "logger"


def _writes_itself(stmt: ast.stmt, name: str) -> bool:
    if isinstance(stmt, ast.Assign):
        targets = stmt.targets
    else:
        targets = [stmt.target] if isinstance(stmt, ast.AugAssign) else []
    return any(isinstance(t, ast.Attribute) and t.attr == name for t in targets)


def is_idle(where: str, name: str) -> bool:
    """Whether the read of ``name`` at ``file:line`` only feeds a log line, or the
    field itself (``x.count = x.count + 1``)."""
    file, _, line = where.rpartition(":")
    if not file.endswith(".py"):
        return False  # a flow's reference or a template
    at = int(line)
    around = [s for s in _statements(file) if s.lineno <= at <= (s.end_lineno or 0)]
    if not around:
        return False
    stmt = min(around, key=lambda s: (s.end_lineno or 0) - s.lineno)
    return _is_log(stmt) or _writes_itself(stmt, name)


def read_paths(steps: dict[tuple[str, str], Step]) -> set[str]:
    """The fields some step or projection reads for more than a log or itself."""
    out = set()
    for step in steps.values():
        for path, places in step.access.read_at.items():
            name = path.rsplit(".", 1)[-1]
            if not all(is_idle(w, name) for w in places):
                out.add(path)
    return out


@functools.cache
def read_in_the_repository() -> set[str]:
    return read_paths(build_steps(json.loads(Path(flows_file()).read_text())))
