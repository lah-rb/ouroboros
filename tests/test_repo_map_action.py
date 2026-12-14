"""build_and_query_repomap: the file index and schema context the planning
prompts trust (research_actions.action_build_and_query_repomap).

The decompose and diagnose prompts treat the index as complete ("a path not in
this list does not exist"), so every source file must be in it, and on a
repo-scale tree it is cut at a path boundary with a note that it is only a
strong prior. The schema block is fitted like the map: whole sections while
they fit, the rest named, never a section cut in the middle (the 107 KB schema
block of 2026-09-26). The action ran in no test (2026-12-13 audit).
"""

from __future__ import annotations

import pytest

from agent.actions.research_actions import action_build_and_query_repomap
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.schema_extract import build_schema_sections


def _yaml(i: int) -> str:
    return "\n".join(f"room_{i}_{j}:\n  name: hall\n  exits: [n, s]" for j in range(20))


async def _map(files: dict, **params):
    out = await action_build_and_query_repomap(
        StepInput(
            context={},
            params=params,
            meta=FlowMeta(flow_name="design_and_plan", step_id="repomap"),
            effects=MockEffects(files=files),
        )
    )
    return out.context_updates


@pytest.mark.asyncio
async def test_the_index_lists_every_source_file_and_schemas_fit_whole():
    files = {
        "main.py": "from engine import run\n\nrun()\n",
        "engine.py": "def run():\n    return 1\n",
        "README.md": "not a source file",
        **{f"data/world{i}.yaml": _yaml(i) for i in range(3)},
    }
    ctx = await _map(files, max_chars=1000)
    assert ctx["repo_file_index"].splitlines() == sorted(
        p for p in files if not p.endswith(".md")
    )
    schemas = ctx["repo_map_formatted"].split("## Data Schemas\n", 1)[1]
    # one 785-character section fits a 1,000 budget; the next two are named
    assert schemas.count(" schema:\n") == 1
    assert schemas.rstrip().endswith(
        "… schemas for 2 more files not shown (read the file): "
        "data/world1.yaml, data/world2.yaml"
    )
    whole = dict(build_schema_sections(files))["data/world0.yaml"]
    assert schemas.startswith(whole + "\n\n… schemas for 2 more")


@pytest.mark.asyncio
async def test_a_repo_scale_index_is_cut_at_a_path_with_its_note():
    files = {f"pkg/module_{i:05d}_with_a_long_name.py": "x = 1\n" for i in range(2000)}
    ctx = await _map(files)
    index = ctx["repo_file_index"]
    *paths, note = index.splitlines()
    assert len(index) - len(note) <= 60_000
    assert paths == sorted(files)[: len(paths)], "whole paths, in order"
    assert note.startswith(f"… ({len(files) - len(paths)} more files not shown")
    assert "strong prior" in note
