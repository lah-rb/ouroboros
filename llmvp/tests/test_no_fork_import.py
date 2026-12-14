"""Nothing in LLMVP imports the llama-cpp-python fork (2026-12-11).

The fork left LLMVP in stage 4 of the fork-drop plan (dev/llama_bindings/
RESULTS.md); the package itself stays installed until stage 5 drops it from
pyproject.toml, so an import that slipped back in would still WORK -- and load
a second libggml beside ouro_llama's. This scans the source for the statement
(conftest.py's guard catches a test that imports it at run time). llmvp/dev/
is scanned too since 2026-12-13, when its last probes that needed the fork
were removed.
"""

from __future__ import annotations

import ast
from pathlib import Path

LLMVP = Path(__file__).resolve().parents[1]
SKIP = {".venv", "__pycache__", "node_modules"}


def _sources() -> list[Path]:
    out = []
    for path in sorted(LLMVP.rglob("*.py")):
        rel = path.relative_to(LLMVP)
        if SKIP & set(rel.parts[:-1]) or any(p.startswith(".") for p in rel.parts):
            continue
        out.append(path)
    return out


def _fork_imports(path: Path, root: Path = LLMVP) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or ""]
        else:
            continue
        for name in names:
            if name == "llama_cpp" or name.startswith("llama_cpp."):
                found.append(f"{path.relative_to(root)}:{node.lineno}: {name}")
    return found


def test_the_scan_sees_llmvp():
    files = {str(p.relative_to(LLMVP)) for p in _sources()}
    assert "inference/llama_compat.py" in files and "core/config.py" in files
    assert "tests/test_no_fork_import.py" in files
    assert any(f.startswith("dev/") for f in files), "llmvp/dev is scanned too"
    assert not any(f.startswith(".venv/") for f in files)


def test_no_module_of_llmvp_imports_the_fork():
    found = [hit for path in _sources() for hit in _fork_imports(path)]
    assert found == [], "an import of the llama-cpp-python fork: " + "; ".join(found)


def test_the_scan_finds_the_statement_in_every_form(tmp_path):
    src = tmp_path / "x.py"
    src.write_text(
        "import os\nimport llama_cpp\nfrom llama_cpp import Llama\n"
        "from llama_cpp._internals import LlamaBatch\nimport llama_cpp.llama_cpp as C\n"
        "def f():\n    from llama_cpp import mtmd_cpp as M\n"
        "s = 'import llama_cpp'  # a string is not an import\n"
    )
    hits = [h.split(": ", 1)[1] for h in _fork_imports(src, tmp_path)]
    assert hits == [
        "llama_cpp",
        "llama_cpp",
        "llama_cpp._internals",
        "llama_cpp.llama_cpp",
        "llama_cpp",
    ]
