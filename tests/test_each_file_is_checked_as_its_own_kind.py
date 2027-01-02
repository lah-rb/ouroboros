"""After an edit every file it changed is formatted and checked by the commands of its own
kind (.agent/env.json), never by those of the file the edit was sent for. ``ruff format`` on
a data file puts a comma after the last entry of each list: the file was no JSON any more,
and the program did not start. Six rounds of the stored runs ended so."""

from __future__ import annotations

import asyncio
import json
import sys

import pytest

from agent.actions.pipeline_actions import action_run_validation_checks_from_env
from agent.effects.local import LocalEffects
from agent.models import StepInput

# What a formatter for Python makes of a list that is spread over lines.
COMMA = "import sys; p = sys.argv[1]; s = open(p).read(); open(p, 'w').write(s.replace('\\n]', ',\\n]'))"
RAN = "import sys; open('ran.log', 'a').write(' '.join(sys.argv[1:]) + '\\n')"
ENV = {
    "py": {
        "formatter": [sys.executable, "-c", COMMA, "{file}"],
        "syntax": [sys.executable, "-m", "py_compile", "{file}"],
        "lint": [sys.executable, "-c", RAN, "py", "{file}"],
    },
    "sh": {"syntax": [sys.executable, "-c", RAN, "sh", "{file}"]},
}
FILES = {
    "garden.py": "BEDS = [\n    1\n]\n",
    "beds.json": '[\n    "beans"\n]\n',
    "water.sh": "echo on\n",
    "NOTES.md": "# Beds\n",
    "stock.lua": "return {}\n",
}


@pytest.fixture
def work(tmp_path):
    for path, text in FILES.items():
        (tmp_path / path).write_text(text)
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "env.json").write_text(json.dumps(ENV))
    return tmp_path


def _checked(work, *files: str):
    """file_ops' step after an edit sent for garden.py that changed ``files``."""
    step = StepInput(
        effects=LocalEffects(str(work), history_mode="off"),
        context={"validation_commands": ENV["py"]},
        params={"target": "garden.py", "files": list(files)},
    )
    return asyncio.run(action_run_validation_checks_from_env(step))


def test_a_data_file_changed_beside_the_target_stays_what_it_is(work):
    out = _checked(work, "garden.py", "beds.json")
    assert (work / "beds.json").read_text() == FILES["beds.json"]
    assert (work / "garden.py").read_text() == "BEDS = [\n    1,\n]\n"
    assert out.result["all_passing"]
    rows = out.context_updates["validation_results"]
    assert [r["name"] for r in rows] == [
        "syntax: garden.py",
        "lint: garden.py",
        "syntax: beds.json",
    ]


def test_a_data_file_the_edit_broke_is_a_syntax_error(work):
    """As it is when the edit was sent for it (action_check_data_file)."""
    (work / "beds.json").write_text('["beans"')
    out = _checked(work, "garden.py", "beds.json")
    assert out.result["syntax_failed"] and not out.result["all_passing"]
    assert "[FAIL] syntax: beds.json" in out.context_updates["validation_output"]


def test_a_file_has_the_commands_of_its_kind_or_none(work):
    out = _checked(work, "water.sh", "NOTES.md", "stock.lua", "garden.py")
    assert out.result["all_passing"]
    assert (work / "ran.log").read_text().splitlines() == [
        "sh water.sh",
        "py garden.py",
    ]
    for path in ("water.sh", "NOTES.md", "stock.lua"):
        assert (work / path).read_text() == FILES[path]
