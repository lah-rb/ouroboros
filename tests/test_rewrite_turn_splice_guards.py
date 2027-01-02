"""The guards between a model's symbol rewrite and the file it is spliced into.

``action_rewrite_symbol_turn`` asks the model for ONE symbol's new body and
splices it over that symbol's lines. Four guards stand in the way of a reply
that would corrupt the file, and each is driven here through the real turn
with scripted replies (found unrun by the whole suite in the 2026-12-13
test-suite audit, whose two "splice" files tested copies of the code):

- the KIND gate: a function where a class stood (or the reverse) is asked for
  again once, then refused;
- a reply that parses and DEFINES NOTHING (a JSON object, a bare statement, a
  comment) is refused at once. It is no wrong kind and not too many definitions,
  and the spliced file parses without the symbol: three functions went that way
  in one edit, and the program could not start (gpt-oss, 2027-01-02);
- the SCOPE gate (88c audit): a reply holding several top-level definitions
  is a whole file or several symbols, and splicing it into one symbol's lines
  leaves duplicate definitions that still parse, so the post-splice parse
  cannot see them. Asked for again once, then refused;
- the POST-SPLICE PARSE gate: a splice that breaks a file that parsed is
  refused and the file stays as it was. For a file that was already broken
  (gemma-4-31b, 2026-07-31: 51 repair attempts, fourteen of which fixed their
  symbol, all thrown away because another symbol's error remained), a splice
  is refused only when the error lies inside the body it wrote.

A refused symbol of a batch is recorded in ``dropped_rewrites``, so a batch
that landed only some of its symbols does not report the same success as one
that landed all of them (the 2026-08-09 rule; found missing on these three
refusals by this file).
"""

from __future__ import annotations

import ast
import textwrap

import pytest

from agent.actions.ast_actions import (
    _build_symbol_table,
    action_prepare_next_rewrite,
    action_rewrite_symbol_turn,
)
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput

_META = FlowMeta(flow_name="patch", step_id="rewrite_symbol")
_PATH = "room.py"

_SOURCE = (
    "class Room:\n"
    "    def __init__(self, name):\n"
    "        self.name = name\n"
    "\n"
    "    def describe(self):\n"
    "        return self.name\n"
    "\n"
    "\n"
    "def helper(x):\n"
    "    return x + 1\n"
)

_HELPER = "def helper(x):\n    return x + 2\n"
_OTHER = "def other():\n    return 0\n"
_ROOM = (
    "class Room:\n"
    "    def __init__(self, name):\n"
    "        self.name = name.title()\n"
    "\n"
    "    def describe(self):\n"
    "        return self.name\n"
)


def _fenced(code: str, language: str = "python") -> str:
    return f"```{language}\n{code}```"


async def _rewrite(
    source: str, target: str, replies: list[str], related=(), language="python"
):
    """Prepare the batch and drain it, as patch.cue's begin_rewrite ->
    rewrite_symbol loop does. Returns the final context, each turn's result
    and the number of model replies the batch consumed."""
    effects = MockEffects(inference_responses=[_fenced(r, language) for r in replies])
    session_id = await effects.start_inference_session()
    prepared = await action_prepare_next_rewrite(
        StepInput(
            context={
                "symbol_table": _build_symbol_table(_PATH, source),
                "target_symbol": target,
            },
            params={"file_path": _PATH, "related_symbols": list(related)},
            meta=_META,
            effects=effects,
        )
    )
    assert prepared.context_updates.get("current_symbol"), "the target must resolve"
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
    return context, results, effects.call_count("session_inference")


def _content(context: dict) -> str:
    return context.get("file_content_updated", context["file_content"])


# ── the kind and scope gates: one retry, then refuse ─────────────────

_ACCEPTED = {
    # A function where the class stood, then the class: the retry lands.
    "kind: a class, second time": ("Room", [_HELPER, _ROOM], _ROOM),
    # Two definitions where one was asked for, then one: the retry lands.
    "scope: one definition, second time": (
        "helper",
        [_HELPER + "\n\n" + _OTHER, _HELPER],
        _HELPER,
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_ACCEPTED))
async def test_a_wrong_reply_is_asked_for_once_more_and_the_answer_lands(case):
    target, replies, new_body = _ACCEPTED[case]
    context, results, turns = await _rewrite(_SOURCE, target, replies)
    old_body = next(
        s["body"] for s in _build_symbol_table(_PATH, _SOURCE) if s["name"] == target
    )
    assert _content(context) == _SOURCE.replace(old_body, new_body)
    assert results == [{"rewrite_success": True, "has_next": False}]
    assert turns == 2
    assert not context.get("dropped_rewrites")


_REFUSED = {
    # The kind gate: a function for a class, twice.
    "kind: a function twice": ("Room", [_HELPER, _HELPER]),
    # The scope gate: two definitions, twice (the whole-file reply).
    "scope: two definitions twice": ("helper", [_HELPER + "\n\n" + _OTHER] * 2),
    # The scope gate: the retry has one definition, of the wrong kind.
    "scope: the retry is a class": ("helper", [_HELPER + "\n\n" + _OTHER, _ROOM]),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_REFUSED))
async def test_a_wrong_reply_twice_is_refused_and_the_file_is_untouched(case):
    target, replies = _REFUSED[case]
    context, results, turns = await _rewrite(_SOURCE, target, replies)
    assert _content(context) == _SOURCE
    assert results == [{"rewrite_success": False, "has_next": False}]
    assert turns == 2
    assert not context.get("already_rewritten")


# ── a reply that defines nothing ─────────────────────────────────────

_ASKS_FOR_A_FILE = '{\n  "action": "read_file",\n  "path": "shed.py"\n}\n'
_DEFINES_NOTHING = {
    # As the model wrote it: it wanted to read a file first.
    "a request in JSON": _ASKS_FOR_A_FILE,
    "the same at the method's column": textwrap.indent(_ASKS_FOR_A_FILE, "    "),
    "a comment": "# unchanged\n",
    "a bare string": '"""Names the room."""\n',
    "a call": "describe(room)\n",
    "the body without its def": "if self.name:\n    return self.name\n",
}
_TARGETS = {
    "a function": ("helper", "helper"),
    "a class": ("Room", "Room"),
    "a method, by its class": ("Room.describe", "Room.describe"),
    "a method, without its class": ("describe", "Room.describe"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("target", list(_TARGETS))
@pytest.mark.parametrize("reply", list(_DEFINES_NOTHING))
async def test_a_reply_that_defines_nothing_never_reaches_the_file(reply, target):
    """It is not asked for again in this session: the symbol is left over, for the
    goal's next edit."""
    named, symbol = _TARGETS[target]
    language = "json" if "JSON" in reply else "python"
    context, results, turns = await _rewrite(
        _SOURCE, named, [_DEFINES_NOTHING[reply]] * 2, language=language
    )
    assert _content(context) == _SOURCE
    assert results == [{"rewrite_success": False, "has_next": False}]
    assert turns == 1
    assert not context.get("already_rewritten")
    (dropped,) = context["dropped_rewrites"]
    assert (dropped["symbol"], dropped["gone"]) == (symbol, False)


@pytest.mark.asyncio
async def test_nor_does_it_as_the_second_answer_to_a_wrong_kind():
    context, results, turns = await _rewrite(
        _SOURCE, "Room", [_HELPER, _ASKS_FOR_A_FILE]
    )
    assert _content(context) == _SOURCE and turns == 2
    assert results == [{"rewrite_success": False, "has_next": False}]


@pytest.mark.asyncio
async def test_the_next_symbol_of_the_batch_is_not_shown_it():
    """It was shown as the code the batch had settled on, and the next two replies
    had its shape."""
    context, results, _turns = await _rewrite(
        _SOURCE, "Room.describe", [_ASKS_FOR_A_FILE, _HELPER], related=["helper"]
    )
    assert [r["rewrite_success"] for r in results] == [False, True]
    assert list(context["already_rewritten"]) == [f"{_PATH}:helper"]


@pytest.mark.asyncio
async def test_a_definition_of_another_name_is_written_in_the_symbols_place():
    """What the gates ask is a definition of the symbol's kind, not its name."""
    context, results, turns = await _rewrite(_SOURCE, "helper", [_OTHER])
    assert _content(context) == _SOURCE.replace(
        "def helper(x):\n    return x + 1\n", _OTHER
    )
    assert results == [{"rewrite_success": True, "has_next": False}] and turns == 1


# ── the post-splice parse gate ───────────────────────────────────────

# Parses on its own as nothing (an unclosed bracket), so the kind and scope
# gates let it through; only the parse of the spliced file can refuse it.
_BROKEN_HELPER = "def helper(x):\n    return (x + 2\n"


@pytest.mark.asyncio
async def test_a_splice_that_breaks_a_working_file_is_refused():
    context, results, turns = await _rewrite(_SOURCE, "helper", [_BROKEN_HELPER])
    assert _content(context) == _SOURCE
    assert results == [{"rewrite_success": False, "has_next": False}]
    assert turns == 1


# Two broken functions: rewriting the first one leaves the second's error.
_TWO_BROKEN = (
    "def first(x):\n"
    "    return (x +\n"
    "\n"
    "\n"
    "def second(y):\n"
    "    return y +\n"
)


@pytest.mark.asyncio
async def test_an_already_broken_file_keeps_a_splice_whose_error_lies_elsewhere():
    """The 2026-07-31 rule: `first` is repaired, the file still fails to parse
    at `second` (outside the new body), and the repair is kept."""
    fixed = "def first(x):\n    return x + 1\n"
    context, results, _turns = await _rewrite(_TWO_BROKEN, "first", [fixed])
    assert _content(context) == _TWO_BROKEN.replace(
        "def first(x):\n    return (x +\n", fixed
    )
    assert results == [{"rewrite_success": True, "has_next": False}]
    with pytest.raises(SyntaxError) as err:
        ast.parse(_content(context))
    assert err.value.lineno >= 5  # inside `second`, which this edit never touched


_PROCESS_FIXED = "def process(self):\n    x = self.get(1)\n    return x\n"
# gemma-4-31b's game_engine.py in small: the edited method holds an error,
# and a sibling's `def` line is unnameable (an identifier that starts with a
# digit), so no symbol-scoped edit can ever repair it.
_GEMMA = {
    # As in the run: the sibling stands after the edited method.
    "sibling after": (
        "class E:\n"
        "    def process(self):\n"
        "        x = self.8_get(1)\n"
        "        return x\n"
        "    def 8_get(self, i): return i\n"
    ),
    # The remaining error stands above the body the splice wrote.
    "sibling before": (
        "class E:\n"
        "    def 8_get(self, i): return i\n"
        "\n"
        "    def process(self):\n"
        "        x = self.8_get(1)\n"
        "        return x\n"
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_GEMMA))
async def test_a_repaired_method_is_kept_beside_an_unnameable_broken_sibling(case):
    """The gemma run (2026-07-31): fourteen attempts repaired
    `GameEngine.process_command` and all were reverted because a sibling's
    broken `def` line still failed the parse. The repair is kept, at the
    method's indentation, wherever the sibling stands."""
    source = _GEMMA[case]
    context, results, _turns = await _rewrite(source, "E.process", [_PROCESS_FIXED])
    assert _content(context) == source.replace("self.8_get(1)", "self.get(1)")
    assert results == [{"rewrite_success": True, "has_next": False}]
    with pytest.raises(SyntaxError) as err:
        ast.parse(_content(context))
    assert "8_get" in err.value.text  # the sibling, which this edit never touched


@pytest.mark.asyncio
async def test_an_already_broken_file_refuses_a_splice_whose_own_body_is_broken():
    context, results, _turns = await _rewrite(
        _TWO_BROKEN, "first", ["def first(x):\n    return [x +\n"]
    )
    assert _content(context) == _TWO_BROKEN
    assert results == [{"rewrite_success": False, "has_next": False}]


# ── the reply's indentation (a12 cycle 15) ───────────────────────────

_LOADER = (
    '"""Sample loader."""\n'
    "\n"
    "\n"
    "class WorldLoader:\n"
    "    @staticmethod\n"
    "    def _load_yaml(path):\n"
    "        return {}\n"
    "\n"
    "    @staticmethod\n"
    "    def _build_rooms(raw_rooms):\n"
    '        """Create Room instances from raw YAML dictionaries."""\n'
    "        rooms = []\n"
    "        for rm in raw_rooms:\n"
    "            rooms.append(rm)\n"
    "        return rooms\n"
    "\n"
    "    def load_world(self, path):\n"
    "        return self._build_rooms([])\n"
)
# The reply of cycle 15: the method at the class's column, decorator first.
_BUILD_ROOMS = (
    "    @staticmethod\n"
    "    def _build_rooms(\n"
    "        raw_rooms,\n"
    "        items_by_id,\n"
    "    ):\n"
    "        rooms = []\n"
    "\n"
    "        for rm in raw_rooms:\n"
    "            rooms.append(rm)\n"
    "        return rooms\n"
)
_REPLY_COLUMNS = {
    # As the model wrote it in cycle 15. The extraction then stripped the
    # first line only, which left the decorator at column 0 above a `def`
    # at column 4: an IndentationError on disk for the remaining 35 cycles.
    "at the class's column": _BUILD_ROOMS,
    # The same method written at column 0 (nested body, a blank line): it is
    # shifted into the class as a whole.
    "at column 0": textwrap.dedent(_BUILD_ROOMS),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_REPLY_COLUMNS))
async def test_a_decorated_method_lands_at_its_classs_indentation(case):
    """a12 cycle 15: `WorldLoader._build_rooms` keeps its decorator, both
    arguments and its place in the class, and the written file parses."""
    context, results, _turns = await _rewrite(
        _LOADER, "WorldLoader._build_rooms", [_REPLY_COLUMNS[case]]
    )
    old_body = next(
        s["body"]
        for s in _build_symbol_table(_PATH, _LOADER)
        if s["name"] == "WorldLoader._build_rooms"
    )
    assert _content(context) == _LOADER.replace(old_body, _BUILD_ROOMS)
    assert results == [{"rewrite_success": True, "has_next": False}]
    method = next(
        node
        for node in ast.walk(ast.parse(_content(context)))
        if isinstance(node, ast.FunctionDef) and node.name == "_build_rooms"
    )
    assert [d.id for d in method.decorator_list] == ["staticmethod"]
    assert [a.arg for a in method.args.args] == ["raw_rooms", "items_by_id"]


# ── a refused symbol of a batch is reported, not silently lost ───────

_DESCRIBE = "def describe(self):\n    return self.name.upper()\n"
_BATCH_REFUSALS = {
    # A class where the method stood, twice.
    "kind": [_ROOM, _ROOM],
    # The method and a stray function, twice.
    "scope": [_DESCRIBE + "\n\n" + _OTHER] * 2,
    # An unclosed bracket in the method.
    "parse": ["def describe(self):\n    return (self.name\n"],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", list(_BATCH_REFUSALS))
async def test_a_batch_that_lands_only_part_records_the_refused_symbol(gate):
    """`Room.describe` is refused by one gate, `helper` queued behind it
    lands: the file holds only the helper's change, and the refused symbol is
    in ``dropped_rewrites`` (the goal's next edit is for those)."""
    context, results, _turns = await _rewrite(
        _SOURCE,
        "Room.describe",
        [*_BATCH_REFUSALS[gate], _HELPER],
        related=["helper"],
    )
    assert _content(context) == _SOURCE.replace(
        "    return x + 1\n", "    return x + 2\n"
    )
    assert [r["rewrite_success"] for r in results] == [False, True]
    (dropped,) = context["dropped_rewrites"]
    assert (dropped["symbol"], dropped["gone"]) == ("Room.describe", False)


# ── an import the reply puts above a METHOD ──────────────────────────

_ENGINE = (
    "class Engine:\n"
    "    def __init__(self):\n"
    "        self.combat = None\n"
    "\n"
    "    def _flee(self):\n"
    "        if not self.combat:\n"
    '            return "You are not in combat."\n'
    "        self.combat = None\n"
    '        return "You flee from combat."\n'
)

# The reply as the model sent it, three times running, on 2026-12-19: the
# import at column 0 and the method at its indentation in the file, which is
# what the rewrite prompt asks for.
_FLEE_REPLY = (
    "import random\n"
    "\n"
    "    def _flee(self):\n"
    "        if not self.combat:\n"
    '            return "You are not in combat."\n'
    "        if random.random() < 0.5:\n"
    "            self.combat = None\n"
    '            return "You slip away."\n'
    '        return "It blocks your escape."\n'
)


@pytest.mark.asyncio
async def test_a_method_rewrite_that_brings_an_import_lands_and_the_import_is_handed_on():
    """The splice refused this reply as "unexpected indent" and dropped the
    method: the import was not taken off it, because an import at column 0
    above an indented method does not parse as one module. The goal it was
    written for failed three repairs on that."""
    context, results, turns = await _rewrite(_ENGINE, "Engine._flee", [_FLEE_REPLY])
    assert results == [{"rewrite_success": True, "has_next": False}]
    assert turns == 1
    assert not context.get("dropped_rewrites")
    written = _content(context)
    ast.parse(written)
    assert "import random" not in written
    assert written == _ENGINE[: _ENGINE.index("    def _flee")] + textwrap.indent(
        textwrap.dedent(_FLEE_REPLY.split("\n", 2)[2]), "    "
    )
    assert context["needed_imports"] == [{"file": _PATH, "statement": "import random"}]
