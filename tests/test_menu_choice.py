"""extract_choice (agent/menu_choice.py): which option of a menu a model's
JSON reply names, i.e. what the agent does next. Only the reply's "choice"
key counts, matched exactly, then case- and separator-tolerantly; anything
else is None, never a guess."""

from __future__ import annotations

import pytest

from agent.menu_choice import extract_choice

OPTIONS = ["file_ops", "create", "src/a-b.py"]

_CHOICES = [
    pytest.param('{"choice": "file_ops"}', OPTIONS, "file_ops", id="exact"),
    pytest.param('{"choice": "FILE_OPS"}', OPTIONS, "file_ops", id="case"),
    pytest.param('{"choice": "file-ops"}', OPTIONS, "file_ops", id="hyphen"),
    pytest.param('{"choice": " file ops "}', OPTIONS, "file_ops", id="space"),
    # The loosest rule: separators dropped on both sides.
    pytest.param('{"choice": "fileops"}', OPTIONS, "file_ops", id="no_separators"),
    # A raw match keeps hyphens, dots and slashes in ids and paths.
    pytest.param('{"choice": "SRC/A-B.PY"}', OPTIONS, "src/a-b.py", id="path_key"),
    # A raw match beats an earlier option that only normalises alike ...
    pytest.param(
        '{"choice": "file_ops"}', ["file-ops", "file_ops"], "file_ops", id="raw_first"
    ),
    # ... and among options that normalise alike, the first listed wins.
    pytest.param(
        '{"choice": "File Ops"}', ["file_ops", "file-ops"], "file_ops", id="first_wins"
    ),
    pytest.param('{"choice": "delete"}', OPTIONS, None, id="no_match"),
    pytest.param('{"choice": "file"}', OPTIONS, None, id="no_prefix_match"),
    pytest.param('{"choice": ""}', OPTIONS, None, id="empty_choice"),
    # Another key naming an option is not a choice (the a85 "action" class).
    pytest.param('{"action": "file_ops"}', OPTIONS, None, id="no_choice_key"),
    pytest.param('{"choice": ["file_ops"]}', OPTIONS, None, id="choice_not_a_string"),
    pytest.param('["file_ops"]', OPTIONS, None, id="not_an_object"),
    pytest.param("I pick file_ops.", OPTIONS, None, id="prose_not_json"),
    pytest.param('{"choice": "file_ops"}', [], None, id="no_options"),
]


@pytest.mark.parametrize("reply, options, expected", _CHOICES)
def test_extract_choice(reply, options, expected) -> None:
    assert extract_choice(reply, options) == expected
