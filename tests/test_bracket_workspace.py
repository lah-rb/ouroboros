"""A workspace whose name holds glob characters is a directory, not a pattern.

Tier arms are named after their config and league (``mimo-v2.6-pro-lean1[c]``,
``glm-5.3-flash-lean1[g]``). Code that built a glob pattern by joining the
workspace path to a wildcard read ``[c]`` as a character class and matched
nothing: the history of every such arm read as empty, the agent's own file
search found no file, and the "is anything installed in this venv" check said
no. ``agent.paths.glob_in`` takes the directory literally.
"""

from __future__ import annotations

import asyncio
import os

import pytest

from agent.effects.local import LocalEffects
from agent.history import reader
from agent.history.store import HistoryStore
from agent.paths import glob_in
from agent.trace import CycleStart, InferenceCall

_LOOP = asyncio.new_event_loop()


@pytest.fixture(autouse=True, scope="module")
def _close_the_loop():
    """The module's one event loop, closed after its last test."""
    yield
    _LOOP.close()


def _run(coro):
    return _LOOP.run_until_complete(coro)


@pytest.fixture(params=["arm[c]", "arm[g]", "a*b", "what?"])
def ws(tmp_path, request):
    root = tmp_path / request.param
    (root / ".agent").mkdir(parents=True)
    return str(root)


def test_glob_in_takes_the_directory_literally(ws):
    open(os.path.join(ws, "main.py"), "w").close()
    assert glob_in(ws, "*.py") == [os.path.join(ws, "main.py")]
    os.makedirs(os.path.join(ws, "pkg"))
    open(os.path.join(ws, "pkg", "deep.py"), "w").close()
    found = sorted(glob_in(ws, "**/*.py", recursive=True))
    assert found == [os.path.join(ws, "main.py"), os.path.join(ws, "pkg", "deep.py")]


def test_the_history_of_a_bracketed_workspace_is_readable(ws):
    store = HistoryStore(ws, "m1", "full")
    store.ingest(CycleStart(mission_id="m1", cycle=0, flow="mission_control"))
    store.ingest(
        InferenceCall(
            mission_id="m1",
            cycle=0,
            flow="create",
            step="write",
            tokens_in=10,
            tokens_out=20,
            wall_ms=5.0,
            purpose="step_inference",
            prompt_content="p",
            response_content="r",
        )
    )
    _run(store.close())
    agent_dir = os.path.join(ws, ".agent")
    assert len(reader.list_runs(agent_dir)) == 1
    events = reader.load_events(agent_dir)
    assert [e["event_type"] for e in events] == ["cycle_start", "inference_call"]


def test_the_agents_file_search_works_in_a_bracketed_workspace(ws):
    with open(os.path.join(ws, "engine.py"), "w") as fh:
        fh.write("def run():\n    return 1\n")
    fx = LocalEffects(working_directory=ws)
    res = _run(fx.search_files("*.py"))
    assert [m.file_path for m in res.matches] or res.files_searched >= 1
    res = _run(fx.search_files("*.py", content_pattern="def run"))
    assert any("engine.py" in str(m.file_path) for m in res.matches)


def test_an_installed_venv_is_seen_in_a_bracketed_workspace(ws):
    site = os.path.join(ws, ".venv", "lib", "python3.13", "site-packages")
    os.makedirs(os.path.join(site, "rich-13.0.dist-info"))
    assert LocalEffects._venv_has_distributions(os.path.join(ws, ".venv")) is True
