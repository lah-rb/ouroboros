"""Both prompt renderers read the prompts/ directory the loop is handed.

`run_agent(prompts_dir=...)` used to point only the legacy PromptRenderer at
the directory; every turn step rendered through a TurnRenderer that probed
the cwd for prompts/ instead. Unset, both now read the repository's prompts/
whatever the cwd.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import agent.runtime as runtime
from agent import paths


@pytest.fixture
def fresh_renderers(monkeypatch):
    monkeypatch.setattr(runtime, "_prompt_renderer", None)
    monkeypatch.setattr(runtime, "_turn_renderer", None)


def test_init_points_both_renderers_at_the_directory(tmp_path, fresh_renderers):
    runtime.init_renderers(tmp_path)
    assert runtime._get_prompt_renderer().prompts_dir == tmp_path
    assert runtime._get_turn_renderer().prompts_dir == tmp_path


def test_unset_both_read_the_repository_prompts_from_any_cwd(
    tmp_path, monkeypatch, fresh_renderers
):
    (tmp_path / "prompts").mkdir()
    monkeypatch.chdir(tmp_path)
    repo_prompts = Path(paths.prompts_dir())
    assert runtime._get_prompt_renderer().prompts_dir == repo_prompts
    assert runtime._get_turn_renderer().prompts_dir == repo_prompts
