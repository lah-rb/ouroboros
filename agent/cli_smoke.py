"""CLI smoke test: every ouroboros.py command parses, and every handler imports.

Both checks walk the parser itself (``ouroboros.build_parser``), so there is
no command list to drift from it:

  1. ``ouroboros.py --help`` runs in a fresh interpreter (the entry point
     starts), and every command's parser in the tree formats its help.
  2. Every handler a command names (``"module:function"``) imports and
     exists, and every import statement inside the handler function, and
     anywhere in ouroboros.py, resolves. Handlers load their modules lazily,
     so ``--help`` alone never imports them: a handler importing a deleted
     module would otherwise fail only when its command runs.

Run from the repo root:
    ouroboros.py cli-smoke        (or: python -m agent.cli_smoke)

Exits non-zero on any failure.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import subprocess
import sys
import textwrap
from pathlib import Path

from agent.paths import repo_root

ENTRY_MODULE = "ouroboros"


def command_parsers(
    parser: argparse.ArgumentParser, path: tuple[str, ...] = ()
) -> dict[tuple[str, ...], argparse.ArgumentParser]:
    """Every parser in the tree by command path (aliases not repeated);
    the root parser is ``()``."""
    found = {path: parser}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            names = [a.dest for a in action._choices_actions]
            for name in names:
                found.update(command_parsers(action.choices[name], path + (name,)))
    return found


def handler_specs(
    parsers: dict[tuple[str, ...], argparse.ArgumentParser],
) -> dict[str, list[tuple[str, ...]]]:
    """Each handler spec ("module:function") → the command paths that name it."""
    specs: dict[str, list[tuple[str, ...]]] = {}
    for path, p in parsers.items():
        spec = p._defaults.get("handler")
        if spec:
            specs.setdefault(spec, []).append(path)
    return specs


def local_imports(source: str) -> list[tuple[str, str | None]]:
    """The absolute imports in ``source``: ``(module, name)`` for
    ``from module import name``, ``(module, None)`` for ``import module``."""
    found: list[tuple[str, str | None]] = []
    for node in ast.walk(ast.parse(textwrap.dedent(source))):
        if isinstance(node, ast.Import):
            found += [(alias.name, None) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found += [(node.module, alias.name) for alias in node.names]
    return found


def import_error(module: str, name: str | None) -> str | None:
    """Why ``from module import name`` (or ``import module``) fails, or None."""
    try:
        mod = importlib.import_module(module)
    except Exception as e:  # any import-time failure is the rot we look for
        return f"import {module}: {type(e).__name__}: {e}"
    if name is None or name == "*" or hasattr(mod, name):
        return None
    try:
        importlib.import_module(f"{module}.{name}")  # a submodule
    except ImportError:
        return f"from {module} import {name}: no such name"
    return None


def check_handler(spec: str) -> list[str]:
    """Failures of one handler spec: its module, its function, and every
    import statement inside the function."""
    module, _, name = spec.partition(":")
    err = import_error(module, name)
    if err:
        return [err]
    fn = getattr(importlib.import_module(module), name)
    return [
        f"{spec}: {err}"
        for mod, imported in local_imports(inspect.getsource(fn))
        if (err := import_error(mod, imported))
    ]


def _entry_help(entry: Path) -> str | None:
    """Run ``ouroboros.py --help`` in a fresh interpreter; the failure, or None."""
    try:
        result = subprocess.run(
            [sys.executable, str(entry), "--help"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return "timed out"
    if result.returncode != 0:
        return f"exited {result.returncode}: {(result.stdout + result.stderr)[:300]}"
    return None


def main() -> int:
    entry = Path(repo_root()) / f"{ENTRY_MODULE}.py"
    if not entry.exists():
        print(f"ERROR: {entry} not found", file=sys.stderr)
        return 2

    cli = importlib.import_module(ENTRY_MODULE)
    parsers = command_parsers(cli.build_parser())
    specs = handler_specs(parsers)

    failures: list[str] = []
    checks = 1
    err = _entry_help(entry)
    if err:
        failures.append(f"`ouroboros.py --help` {err}")

    for path, p in sorted(parsers.items()):
        checks += 1
        try:
            p.format_help()
        except Exception as e:
            failures.append(f"`ouroboros.py {' '.join(path)} --help`: {e}")

    for spec in sorted(specs):
        checks += 1
        failures += check_handler(spec)

    for module, name in local_imports(inspect.getsource(cli)):
        checks += 1
        err = import_error(module, name)
        if err:
            failures.append(f"{ENTRY_MODULE}.py: {err}")

    print(
        f"CLI smoke: {checks - len(failures)}/{checks} passed "
        f"({len(parsers)} parsers, {len(specs)} handlers)"
    )
    for failure in failures:
        print(f"  FAIL: {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
