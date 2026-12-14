"""llmvp's own formatter gate — the sibling of tests/test_code_style.py —
and the suite's one structural rule: no test module imports another.

llmvp is a separate package with its own venv and its own suite, so it
polices itself here rather than being swept up by the agent-side check.
37 of its files were unformatted before 2026-08-05.

Its black floor was also raised from >=25.11.0 to >=26.3.1 to match the
agent package. The two trees are edited in the same sessions, and a 25.x
here against a 26.x there would have the two venvs fighting over the same
files.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

LLMVP = Path(__file__).resolve().parent.parent
TARGETS = ["api", "core", "inference", "formats", "ouro_llama", "tests"]


@pytest.mark.parametrize("target", TARGETS)
def test_target_is_black_clean(target):
    path = LLMVP / target
    assert (
        path.is_dir()
    ), f"llmvp/{target} is a tracked package: missing fails, never skips"
    proc = subprocess.run(
        [sys.executable, "-m", "black", "--check", "--quiet", str(path)],
        cwd=LLMVP,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"llmvp/{target} is not black-formatted. Run:\n"
        f"    cd llmvp && .venv/bin/python3 -m black {target}\n\n"
        f"{proc.stdout}{proc.stderr}"
    )


TESTS = LLMVP / "tests"


def _imported_test_modules(tree: ast.AST, test_modules: set) -> list:
    """(line, module) for every import in *tree* that names one of
    *test_modules*: ``import test_x``, ``from test_x import ...``,
    ``from tests.test_x import ...``, ``from . import test_x``."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.module is None:  # from . import test_x
                names = [alias.name for alias in node.names]
            else:
                names = [node.module]
        else:
            continue
        for name in names:
            parts = name.split(".")
            if parts[0] == "tests":
                parts = parts[1:]
            if parts and parts[0] in test_modules:
                found.append((node.lineno, name))
    return found


def test_no_test_module_imports_another():
    """Shared doubles live in conftest.py (TESTING.md). Until 2026-12-13
    eleven test files imported helpers from other test files, so an edit made
    for one file changed what several others ran, and a ``tests.``-prefixed
    import loaded a second copy of the module it named."""
    modules = {p.stem for p in TESTS.glob("test_*.py")}
    hits = [
        f"tests/{path.name}:{line}: {name}"
        for path in sorted(TESTS.glob("*.py"))
        for line, name in _imported_test_modules(ast.parse(path.read_text()), modules)
    ]
    assert not hits, (
        "a test module imports another; move what it needs to conftest.py:\n"
        + "\n".join(hits)
    )


@pytest.mark.parametrize(
    "source,found",
    [
        ("from test_a import helper", True),
        ("from tests.test_a import helper", True),
        ("import test_a", True),
        ("def f():\n    from test_a import helper", True),
        ("from . import test_a", True),
        ("from conftest import helper", False),
        ("from core.test_a import x", False),
    ],
    ids=[
        "from",
        "tests-prefix",
        "import",
        "inside-a-function",
        "relative",
        "conftest",
        "other-package",
    ],
)
def test_the_import_rule_reads_every_form(source, found):
    assert bool(_imported_test_modules(ast.parse(source), {"test_a"})) is found
