"""A recursive listing skips the directories the history never versions.

LocalEffects.list_directory and the workspace snapshotter share one exclude
list (agent/history/excludes.py), so what the agent cannot see is also what
the history does not carry -- fnmatch patterns (``*.egg-info``) included.
"""

from __future__ import annotations

import asyncio

from agent.effects.local import LocalEffects


def test_a_recursive_listing_prunes_every_shared_exclude(tmp_path):
    for d in ("pkg.egg-info", ".hypothesis", ".ipynb_checkpoints", ".venv", "src"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "inner.py").write_text("x = 1\n")
    fx = LocalEffects(str(tmp_path), history_mode="off")

    listing = asyncio.run(fx.list_directory(".", recursive=True))

    paths = {e.path for e in listing.entries}
    assert "src/inner.py" in paths
    for d in ("pkg.egg-info", ".hypothesis", ".ipynb_checkpoints", ".venv"):
        assert not any(p.startswith(d + "/") for p in paths), (d, sorted(paths))
