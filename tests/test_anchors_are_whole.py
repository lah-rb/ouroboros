"""A frozen anchor in the repository is the whole artifact, not the part of it git was willing to keep.

Artifacts ship their own `.gitignore`, and git obeys one wherever it lies. The FLOOR anchor's own file ignores
`*.yaml`, so its `world.yaml` was never committed: the anchor promoted on 2026-08-20 was whole on the machine that
made it and could not start on any checkout (found 2026-12-27, when the first flight against it on the rig met
`FileNotFoundError` before dispatch). The world file is in the repository now, added past that ignore rule.

The rule held here: a world data file an anchor's code opens by name is in the repository. JSON names are left
out: in these artifacts they are saves the program writes for itself.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ANCHORS = ROOT / "dev" / "blind_panel" / "anchors"
OPENED_BY_NAME = re.compile(r"""["']([A-Za-z0-9_./-]+\.(?:yaml|yml))["']""")


def _artifact_roots() -> list[Path]:
    roots = []
    for anchor in sorted(p for p in ANCHORS.glob("v2.0/*") if p.is_dir()):
        alpha = anchor / "alpha"
        roots.append(alpha if alpha.is_dir() else anchor)
    return roots


def _tracked(root: Path) -> set[str]:
    out = subprocess.run(
        ["git", "ls-files", "--", str(root.relative_to(ROOT))],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return {Path(line).name for line in out.stdout.splitlines()}


def test_there_are_anchors_to_check():
    assert len(_artifact_roots()) >= 5


@pytest.mark.parametrize(
    "root", _artifact_roots(), ids=lambda p: p.relative_to(ANCHORS).as_posix()
)
def test_the_data_files_an_anchor_opens_by_name_are_in_the_repository(root: Path):
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout: what is tracked cannot be asked")
    tracked = _tracked(root)
    named = set()
    for source in root.rglob("*.py"):
        if "tests" in source.relative_to(root).parts:
            continue
        named |= {
            Path(name).name
            for name in OPENED_BY_NAME.findall(source.read_text(errors="replace"))
        }
    missing = sorted(named - tracked)
    assert not missing, (
        f"{root.relative_to(ROOT)} opens {missing} and the repository does not hold "
        f"{'it' if len(missing) == 1 else 'them'}: look for a .gitignore inside the artifact"
    )
