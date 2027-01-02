"""A queued symbol is rewritten where it stands NOW, not where it stood before
an earlier rewrite of the same file moved it.

Incident (found 2026-12-13 by the test-suite audit, reproduced before the
fix): a patch that rewrote a method and then a class attribute of the same
class left the file corrupted and reported success twice. After each splice
the rewrite turn looked the queued symbols up again, but only functions,
methods and classes; a class attribute or a module-level assignment (kind
"variable", patchable since 2026-08-22) was "not found" and kept its old line
range. The method had grown by three lines, so the attribute's new body was
spliced over the method's last lines: the method lost its ``return``, the new
map landed inside it, the old map stayed, and the file still parsed, so the
post-splice parse gate let it through.

The class, not the instance: every kind the symbol table can queue is found
again after a splice, and a queued symbol that is no longer in the file is
dropped and reported, never spliced at its old lines.
"""

from __future__ import annotations

import pytest

from agent.actions.ast_actions import (
    _build_symbol_table,
    action_prepare_next_rewrite,
    action_rewrite_symbol_turn,
)
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput

_META = FlowMeta(flow_name="patch", step_id="rewrite_symbol")
_PATH = "mod.py"


def _fenced(code: str) -> str:
    return f"```python\n{code}```"


async def _run_batch(source: str, target: str, related: list[str], replies: list[str]):
    """Prepare the batch and drain it turn by turn, as patch.cue's
    begin_rewrite -> rewrite_symbol loop does. Returns the final context and
    the number of model replies consumed."""
    effects = MockEffects(inference_responses=[_fenced(r) for r in replies])
    session_id = await effects.start_inference_session()
    prepared = await action_prepare_next_rewrite(
        StepInput(
            context={
                "symbol_table": _build_symbol_table(_PATH, source),
                "target_symbol": target,
            },
            params={"file_path": _PATH, "related_symbols": related},
            meta=_META,
            effects=effects,
        )
    )
    context = {
        "edit_session_id": session_id,
        "file_content": source,
        **prepared.context_updates,
    }
    results = []
    while context.get("current_symbol"):
        out = await action_rewrite_symbol_turn(
            StepInput(
                context=context,
                params={"file_path": _PATH},
                meta=_META,
                effects=effects,
            )
        )
        results.append(out.result)
        context.update(out.context_updates)
    return context, results, len(effects._mock_sessions[session_id])


_PARSER = (
    "class Parser:\n"
    "    def parse(self, text):\n"
    "        return text\n"
    "\n"
    "    def reset(self):\n"
    "        self.seen = []\n"
    "\n"
    "    ACTION_MAP = {\n"
    '        "go": "go",\n'
    "    }\n"
    "\n"
    "\n"
    "LIMIT = 3\n"
)
_LONGER_PARSE = (
    "def parse(self, text):\n"
    "    text = text.strip()\n"
    "    text = text.lower()\n"
    "    text = text.replace('  ', ' ')\n"
    "    return text\n"
)
_PARSE_IN_PLACE = (
    "    def parse(self, text):\n"
    "        text = text.strip()\n"
    "        text = text.lower()\n"
    "        text = text.replace('  ', ' ')\n"
    "        return text\n"
)

_CASES = {
    # The incident: a class attribute queued behind a method that grew.
    "class attribute": (
        ["Parser.ACTION_MAP"],
        ['ACTION_MAP = {\n    "go": "go",\n    "look": "look",\n}\n'],
        _PARSER.replace(
            "    def parse(self, text):\n        return text\n", _PARSE_IN_PLACE
        ).replace(
            '        "go": "go",\n', '        "go": "go",\n        "look": "look",\n'
        ),
    ),
    # The same for a module-level assignment below the class.
    "module constant": (
        ["LIMIT"],
        ["LIMIT = 4\n"],
        _PARSER.replace(
            "    def parse(self, text):\n        return text\n", _PARSE_IN_PLACE
        ).replace("LIMIT = 3\n", "LIMIT = 4\n"),
    ),
    # The kind that was always looked up again: the shared behaviour.
    "method": (
        ["Parser.reset"],
        ["def reset(self):\n    self.seen = []\n    self.count = 0\n"],
        _PARSER.replace(
            "    def parse(self, text):\n        return text\n", _PARSE_IN_PLACE
        ).replace(
            "        self.seen = []\n",
            "        self.seen = []\n        self.count = 0\n",
        ),
    ),
    # All three behind the one rewrite that moves them.
    "every kind at once": (
        ["Parser.reset", "Parser.ACTION_MAP", "LIMIT"],
        [
            "def reset(self):\n    self.seen = []\n    self.count = 0\n",
            'ACTION_MAP = {\n    "go": "go",\n    "look": "look",\n}\n',
            "LIMIT = 4\n",
        ],
        _PARSER.replace(
            "    def parse(self, text):\n        return text\n", _PARSE_IN_PLACE
        )
        .replace(
            "        self.seen = []\n",
            "        self.seen = []\n        self.count = 0\n",
        )
        .replace(
            '        "go": "go",\n', '        "go": "go",\n        "look": "look",\n'
        )
        .replace("LIMIT = 3\n", "LIMIT = 4\n"),
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_CASES))
async def test_a_symbol_queued_behind_a_rewrite_that_grew_is_rewritten_in_place(case):
    related, replies, expected = _CASES[case]
    context, results, turns = await _run_batch(
        _PARSER, "Parser.parse", related, [_LONGER_PARSE, *replies]
    )
    assert context["file_content_updated"] == expected
    assert [r["rewrite_success"] for r in results] == [True] * (1 + len(related))
    assert turns == 1 + len(related)
    assert not context.get("dropped_rewrites")


@pytest.mark.asyncio
async def test_a_queued_symbol_the_earlier_rewrite_removed_is_dropped_and_reported():
    """The class is rewritten without its `reset` method while `Parser.reset`
    waits in the queue: there is nowhere left to splice it. It is recorded as
    a dropped rewrite that is gone (finalize reports it, and no later edit is
    sent for it), no model turn is spent on it, and the file is exactly the
    class rewrite."""
    new_class = (
        "class Parser:\n"
        "    def parse(self, text):\n"
        "        return text.strip()\n"
        "\n"
        "    ACTION_MAP = {}\n"
    )
    context, results, turns = await _run_batch(
        _PARSER,
        "Parser",
        ["Parser.reset", "LIMIT"],
        [new_class, "LIMIT = 4\n", "def reset(self):\n    self.seen = None\n"],
    )
    # `LIMIT` is still there and is rewritten where it now stands; `reset`
    # is gone and nothing is written in its old place.
    assert context["file_content_updated"] == new_class + "\n\nLIMIT = 4\n"
    assert turns == 2
    assert [r["rewrite_success"] for r in results] == [True, True]
    (dropped,) = context["dropped_rewrites"]
    assert (dropped["symbol"], dropped["gone"]) == ("Parser.reset", True)


@pytest.mark.asyncio
async def test_the_batch_names_each_symbol_once():
    """A symbol entry's name is already qualified: the record of what the
    batch changed (shown to the later turns of the batch and used to
    attribute the write) says `Parser.parse`, not `Parser.Parser.parse`."""
    context, _results, _turns = await _run_batch(
        _PARSER,
        "Parser.parse",
        ["Parser.reset"],
        [_LONGER_PARSE, "def reset(self):\n    pass\n"],
    )
    assert sorted(context["already_rewritten"]) == [
        f"{_PATH}:Parser.parse",
        f"{_PATH}:Parser.reset",
    ]
