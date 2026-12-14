"""The formatter gate that did not exist.

black has been a declared dependency all along and `black --check` was run
by hand, so the tree drifted quietly: 136 files were unformatted before
2026-08-05, ten of them tests that had been that way across many commits.
Nothing failed, because nothing checked.

This is that check. It runs in the suite everyone already runs, which is
the only always-on gate this repo has — there is no CI and no pre-commit
hook.

SCOPE: the production surface. `dev/` is deliberately excluded — it is
experiment residue where one-shot scripts land and are deleted once their
conclusion is banked, and gating it would put a formatter step in front of
throwaway work. It was formatted in the same pass; it is simply not
policed. `llmvp/` polices itself in its own suite, under its own venv.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ["agent", "tests", "adapters", "tools", "ouroboros.py"]


@pytest.mark.parametrize("target", TARGETS)
def test_target_is_black_clean(target):
    path = ROOT / target
    if not path.exists():
        pytest.skip(f"{target} not present")
    proc = subprocess.run(
        [sys.executable, "-m", "black", "--check", "--quiet", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"{target} is not black-formatted. Run:\n"
        f"    .venv/bin/python3 -m black {target}\n\n"
        f"{proc.stdout}{proc.stderr}"
    )


def test_the_configured_line_length_is_what_black_actually_uses():
    """pyproject pins line-length so a future black default cannot silently
    reformat the tree. If the pin is dropped, this fails rather than the
    whole repo quietly restyling on the next dependency bump."""
    import tomllib

    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert cfg["tool"]["black"]["line-length"] == 88


# ── no test module imports another ────────────────────────────────────

TESTS = ROOT / "tests"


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
    thirteen test files imported helpers from other test files, so an edit
    made for one file changed what several others ran, and a
    ``tests.``-prefixed import loaded a second copy of the module it named."""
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
        ("from tests.conftest import helper", False),
        ("from agent.test_a import x", False),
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
