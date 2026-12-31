"""Every site that reads a fence in model output, on the same realistic replies.

One table per site: what the site returns for each reply. The replies cover one
block, several blocks, a tagless fence, a ``~~~`` fence, an unclosed fence, a
longer fence nesting a shorter one, a JSON header followed by a code block, a
fence inside the code body, and an indented first line.
"""

from __future__ import annotations

import pytest

from agent.actions.authored_test_actions import _parse_candidate
from agent.actions.operations_actions import _strip_probe_fence
from agent.actions.polish_actions import _fenced_json
from agent.markdown_fence import (
    ends_inside_fence,
    extract_code,
    extract_first_text_content,
    text_outside_fences,
    unwrap_fence,
)

REPLIES = {
    "one": "Here is the code:\n\n```python\ndef f():\n    return 1\n```\n",
    "several": "```python\na = 1\n```\n\nand\n\n```python\nb = 2\nc = 3\n```\n",
    "tagless": "```\nx = 1\n```",
    "tilde": "~~~python\nx = 1\n~~~",
    "unclosed": "```python\nx = 1\ny = 2\n",
    "nested": "````markdown\n# T\n\n```bash\nls\n```\n````",
    "json_header": (
        '```json\n{"path": "tests/test_x.py"}\n```\n\n'
        "```python\ndef test_x():\n    assert 0\n```\n"
    ),
    "fence_in_body_inline": '```python\nmd = "```json"\nprint(md)\n```',
    "fence_in_body_line": '```python\ns = """\n```\n"""\nprint(s)\n```',
    "indented_first": "```python\n    def method(self):\n        return 1\n```",
    "bash_then_python": "```bash\npip install x\n```\n\n```python\nimport x\n```",
    "no_fence": "def f():\n    return 1\n",
    "prose_wrapped": "Sure!\n```python\nx = 1\n```\nHope this helps.",
    "empty_fence": "```python\n```",
    "tag_with_space": "``` python\nx = 1\n```",
    "tag_with_attrs": "```python title=a.py\nx = 1\n```",
    "indented_fence": "1. Code:\n\n   ```python\n   x = 1\n   ```\n",
    "json_list": 'Questions:\n```json\n["a?", "b?"]\n```\n',
    "json_obj": '```json\n{"questions": ["a?"]}\n```',
    "close_inline": "```python\nx = 1```",
}


def _cases(expected: dict[str, str]):
    assert set(expected) == set(REPLIES), set(REPLIES) ^ set(expected)
    return [pytest.param(REPLIES[k], v, id=k) for k, v in expected.items()]


# ── extract_code (rewrite, frame and swarm editors) ──────────────────────

# The CommonMark parse decides; where the two-regex version answered
# differently, its answer is noted ("regex:") with why it was an accident.
EXTRACT_CODE = {
    "one": "def f():\n    return 1",
    # regex: everything from the first opener to the last closer, fence lines
    # and prose included (a reply that starts and ends with a fence was taken
    # as ONE block).
    "several": "b = 2\nc = 3",
    "tagless": "x = 1",
    "tilde": "x = 1",  # regex: the raw reply (no ~~~ support)
    "unclosed": "x = 1\ny = 2",  # regex: the raw reply, opener line included
    "nested": "# T\n\n```bash\nls\n```",  # regex: "# T" (cut at the inner fence)
    # The larger block (by one character); regex: both blocks and the fence
    # lines between them, as in "several".
    "json_header": '{"path": "tests/test_x.py"}',
    "fence_in_body_inline": 'md = "```json"\nprint(md)',
    # CommonMark closes a ``` fence at a bare ``` line, so a body holding one
    # needs a longer fence (````). regex: the whole reply, by the same
    # first-opener-to-last-closer pairing that breaks "several".
    "fence_in_body_line": 's = """',
    "indented_first": "    def method(self):\n        return 1",
    "bash_then_python": "pip install x",  # the larger block; regex: as "several"
    "no_fence": "",  # prose until a fence says otherwise
    "prose_wrapped": "x = 1",
    "empty_fence": "",
    "tag_with_space": "x = 1",  # regex: the raw reply
    "tag_with_attrs": "x = 1",  # regex: the raw reply
    # The list item's indentation is not the code's; regex: "   x = 1".
    "indented_fence": "x = 1",
    "json_list": '["a?", "b?"]',
    "json_obj": '{"questions": ["a?"]}',
    # A ``` glued to the last code line is not a closing fence: the block is
    # unclosed (parse_file_blocks reads it the same way). regex: "x = 1".
    "close_inline": "x = 1```",
}


@pytest.mark.parametrize("reply, expected", _cases(EXTRACT_CODE))
def test_extract_code(reply, expected):
    assert extract_code(reply) == expected


# ── the authored test's body (authored_test_actions._parse_candidate) ────

# The last block that is not JSON. regex (```[a-zA-Z]*\s*\n(.*?)```) answers
# noted where they differ.
AUTHORED_BODY = {
    "one": "def f():\n    return 1",
    "several": "b = 2\nc = 3",
    "tagless": "x = 1",
    "tilde": "x = 1",  # regex: "" (no ~~~ support): a good test dropped as empty
    # A body cut off before its closer is taken; the compile check and the red
    # probe judge it. regex: "".
    "unclosed": "x = 1\ny = 2",
    "nested": "# T\n\n```bash\nls\n```",  # regex: "# T"
    "json_header": "def test_x():\n    assert 0",
    # regex: 'md = "' (the inline ``` in the code closed the block).
    "fence_in_body_inline": 'md = "```json"\nprint(md)',
    "fence_in_body_line": 's = """',
    "indented_first": "def method(self):\n        return 1",
    "bash_then_python": "import x",
    "no_fence": "",
    "prose_wrapped": "x = 1",
    "empty_fence": "",
    "tag_with_space": "x = 1",  # regex: ""
    "tag_with_attrs": "x = 1",  # regex: ""
    "indented_fence": "x = 1",
    "json_list": "",
    "json_obj": "",
    "close_inline": "x = 1```",  # unclosed (see EXTRACT_CODE); regex: "x = 1"
}


@pytest.mark.parametrize("reply, expected", _cases(AUTHORED_BODY))
def test_authored_test_body(reply, expected):
    assert _parse_candidate(reply)["content"] == expected


# ── the property probe's script (operations_actions._strip_probe_fence) ──

# The first block tagged python, py or nothing, else the whole reply. The old
# regex (```(?:python|py)?\s*\n(.*?)```) answers noted where they differ.
PROBE_SCRIPT = {
    "one": "def f():\n    return 1",
    "several": "a = 1",
    "tagless": "x = 1",
    "tilde": "x = 1",  # regex: the raw reply
    "unclosed": "x = 1\ny = 2",  # regex: the raw reply, opener included
    # No python block: the whole reply, as for json_obj. regex: "" (a closer
    # paired with the next line as an opener).
    "nested": REPLIES["nested"],
    # regex: "" (the json block's closer paired with the python opener); the
    # python block is the script.
    "json_header": "def test_x():\n    assert 0",
    "fence_in_body_inline": 'md = "```json"\nprint(md)',  # regex: 'md = "'
    "fence_in_body_line": 's = """',
    "indented_first": "def method(self):\n        return 1",
    "bash_then_python": "import x",  # regex: "" (as json_header)
    "no_fence": "def f():\n    return 1",
    "prose_wrapped": "x = 1",
    "empty_fence": "",
    "tag_with_space": "x = 1",  # regex: the raw reply
    "tag_with_attrs": "x = 1",  # regex: the raw reply
    "indented_fence": "x = 1",
    "json_list": 'Questions:\n```json\n["a?", "b?"]\n```',
    "json_obj": '```json\n{"questions": ["a?"]}\n```',
    "close_inline": "x = 1```",  # unclosed (see EXTRACT_CODE); regex: "x = 1"
}


@pytest.mark.parametrize("reply, expected", _cases(PROBE_SCRIPT))
def test_probe_script(reply, expected):
    assert _strip_probe_fence(reply) == expected


# ── a content worker's data file (contract_swarm: unwrap_fence, stripped) ──

# A wrapper is dropped line by line (first line opens, last line closes it);
# the lines between stay verbatim, so "several" keeps its inner fence lines.
CONTENT_FILE = {
    "one": "Here is the code:\n\n```python\ndef f():\n    return 1\n```",
    "several": "a = 1\n```\n\nand\n\n```python\nb = 2\nc = 3",
    "tagless": "x = 1",
    "tilde": "x = 1",  # old line-based stripper: unchanged (``` only)
    "unclosed": "x = 1\ny = 2",
    "nested": "# T\n\n```bash\nls\n```",
    "json_header": '{"path": "tests/test_x.py"}\n```\n\n```python\ndef test_x():\n    assert 0',
    "fence_in_body_inline": 'md = "```json"\nprint(md)',
    "fence_in_body_line": 's = """\n```\n"""\nprint(s)',
    "indented_first": "def method(self):\n        return 1",
    "bash_then_python": "pip install x\n```\n\n```python\nimport x",
    "no_fence": "def f():\n    return 1",
    "prose_wrapped": "Sure!\n```python\nx = 1\n```\nHope this helps.",
    "empty_fence": "",
    "tag_with_space": "x = 1",
    "tag_with_attrs": "x = 1",
    "indented_fence": "1. Code:\n\n   ```python\n   x = 1\n   ```",
    "json_list": 'Questions:\n```json\n["a?", "b?"]\n```',
    "json_obj": '{"questions": ["a?"]}',
    "close_inline": "x = 1```",
}


@pytest.mark.parametrize("reply, expected", _cases(CONTENT_FILE))
def test_content_file(reply, expected):
    assert unwrap_fence(reply).strip() == expected


# ── the polish questionnaire / findings JSON (polish_actions._fenced_json) ─

POLISH_JSON = {
    "one": REPLIES["one"],
    "several": REPLIES["several"],
    "tagless": REPLIES["tagless"],
    "tilde": REPLIES["tilde"],
    "unclosed": REPLIES["unclosed"],
    "nested": REPLIES["nested"],
    "json_header": '{"path": "tests/test_x.py"}',
    "fence_in_body_inline": REPLIES["fence_in_body_inline"],
    "fence_in_body_line": REPLIES["fence_in_body_line"],
    "indented_first": REPLIES["indented_first"],
    "bash_then_python": REPLIES["bash_then_python"],
    "no_fence": REPLIES["no_fence"],
    "prose_wrapped": REPLIES["prose_wrapped"],
    "empty_fence": REPLIES["empty_fence"],
    "tag_with_space": REPLIES["tag_with_space"],
    "tag_with_attrs": REPLIES["tag_with_attrs"],
    "indented_fence": REPLIES["indented_fence"],
    "json_list": '["a?", "b?"]',
    "json_obj": '{"questions": ["a?"]}',
    "close_inline": REPLIES["close_inline"],
}


@pytest.mark.parametrize("reply, expected", _cases(POLISH_JSON))
def test_polish_json(reply, expected):
    assert _fenced_json(reply) == expected


# ── a translation (unwrap_fence against a source without a fence) ──

TRANSLATION = {
    "one": REPLIES["one"],
    "several": "a = 1\n```\n\nand\n\n```python\nb = 2\nc = 3",
    "tagless": "x = 1",
    "tilde": "x = 1",  # old regex: unchanged (``` only)
    "unclosed": "x = 1\ny = 2\n",
    # A longer wrapper is a wrapper too; old regex: unchanged (``` only).
    "nested": "# T\n\n```bash\nls\n```",
    "json_header": '{"path": "tests/test_x.py"}\n```\n\n```python\ndef test_x():\n    assert 0',
    "fence_in_body_inline": 'md = "```json"\nprint(md)',
    "fence_in_body_line": 's = """\n```\n"""\nprint(s)',
    "indented_first": "    def method(self):\n        return 1",
    "bash_then_python": "pip install x\n```\n\n```python\nimport x",
    "no_fence": REPLIES["no_fence"],
    "prose_wrapped": REPLIES["prose_wrapped"],
    "empty_fence": "",  # old regex: "```" (the opener took the closer's newline)
    "tag_with_space": "x = 1",  # old regex: unchanged (letters-only tag)
    "tag_with_attrs": "x = 1",  # old regex: unchanged (letters-only tag)
    "indented_fence": REPLIES["indented_fence"],
    "json_list": REPLIES["json_list"],
    "json_obj": '{"questions": ["a?"]}',
    "close_inline": "x = 1```",
}


@pytest.mark.parametrize("reply, expected", _cases(TRANSLATION))
def test_translation(reply, expected):
    assert unwrap_fence(reply, source="Hola") == expected


# ── the first substantive line of a model's prose (diagnostic summaries) ─


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "The root cause: parser.py line 42 drops the token.",
            "The root cause: parser.py line 42 drops the token.",
        ),
        (
            "## Root cause\n\nThe parser drops the trailing token (parser.py:42).",
            "The parser drops the trailing token (parser.py:42).",
        ),
        ("- fix the loader in loader.py", "fix the loader in loader.py"),
        ("**Fix**\n\nAdd a guard to load_world().", "Add a guard to load_world()."),
        ("Error location", "Error location"),
        # Nothing substantive in the prose: the first non-empty line. (The
        # removed line-scanning fallback read "foo.bar()" out of the fence.)
        ("Label\n\n```\nfoo.bar()\n```", "Label"),
    ],
)
def test_first_text_content(text, expected):
    assert extract_first_text_content(text) == expected


# ── unwrap_fence's own cases ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "reply, source, expected",
    [
        pytest.param(
            "````markdown\n# README\n\n```bash\nls\n```\n\n## Run\n\n```bash\nrun\n```\n````",
            "",
            "# README\n\n```bash\nls\n```\n\n## Run\n\n```bash\nrun\n```",
            id="inner_fences_of_a_wrapped_file_stay",
        ),
        pytest.param(
            "```markdown\n# README\n\n```bash\nls\n```\n```",
            "",
            "# README\n\n```bash\nls\n```",
            id="same_length_inner_fence_stays",
        ),
        pytest.param(
            "\n\n```json\n{}\n```\n\n",
            "",
            "{}",
            id="blank_lines_around_the_wrapper_go",
        ),
        pytest.param(
            "````markdown\nx\n```",
            "",
            "x\n```",
            id="a_shorter_fence_does_not_close_the_wrapper",
        ),
        pytest.param("```markdown", "", "", id="an_opener_alone"),
        pytest.param(
            "```python\nprint(1)\n```",
            "```python\nprint(1)\n```",
            "```python\nprint(1)\n```",
            id="the_source_opens_with_a_fence",
        ),
        pytest.param(
            "```\nTexto\n```python\nx\n```",
            "Text\n```python\nx\n```",
            "Texto\n```python\nx\n```",
            id="the_source_ends_with_a_fence_line",
        ),
        pytest.param("Hello ``` world", "Hola", "Hello ``` world", id="no_wrapper"),
    ],
)
def test_unwrap_fence(reply, source, expected):
    assert unwrap_fence(reply, source=source) == expected


@pytest.mark.parametrize(
    "reply, expected",
    [
        # The old split on ``` cut a JSON string holding inline backticks.
        pytest.param(
            '```json\n{"q": "use ```code``` here"}\n```',
            '{"q": "use ```code``` here"}',
            id="inline_backticks_in_a_json_value",
        ),
        # The old split dropped only a lowercase "json" tag.
        pytest.param("```JSON\n[1]\n```", "[1]", id="uppercase_tag"),
        pytest.param('~~~json\n["a?"]\n~~~', '["a?"]', id="tilde_json"),
        # JSON outside any fence is not a fenced block: the whole text comes
        # back (the old split returned the unfenced part before the fence).
        pytest.param(
            '{"findings": []}\n\n```python\nx\n```',
            '{"findings": []}\n\n```python\nx\n```',
            id="unfenced_json_before_a_fence",
        ),
    ],
)
def test_polish_json_cases(reply, expected):
    assert _fenced_json(reply) == expected


# ── a batch reply's deliberation and truncation (batch_structural) ───────

BATCH_PROSE = (
    "I will plan first.\n\n```python\n# === FILE: a.py ===\nx = 1\n```\n\n"
    "Now b, which uses ```inline``` code.\n\n"
    "~~~python\n# === FILE: b.py ===\ny = 2\n~~~\n"
)
# Cut off inside the README's second inner block: the README is severed.
BATCH_CUT_IN_INNER_BLOCK = (
    "```python\n# === FILE: a.py ===\nx = 1\n```\n\n"
    "```markdown\n# === FILE: README.md ===\n# T\n\n```bash\npip install .\n```\n\n"
    "## Run\n\n```bash\npython main.py\n"
)
BATCH_FOUR_WRAP = (
    "````markdown\n# === FILE: README.md ===\n# T\n\n```bash\nls\n```\n````\nDone."
)

# The prose between blocks (the batch's deliberation_chars counts it). The old
# two regexes (````.*?```` then ```.*?```) answers noted where they differ.
OUTSIDE = [
    ("one", REPLIES["one"], "Here is the code:"),
    ("several", REPLIES["several"], "and"),
    ("nested", REPLIES["nested"], ""),
    ("four_wrap", BATCH_FOUR_WRAP, "Done."),
    ("tilde", REPLIES["tilde"], ""),  # old: the whole ~~~ block counted
    ("unclosed", REPLIES["unclosed"], ""),  # old: the cut-off file counted
    # old: 'json"\nprint(md)\n```' (the inline ``` in the code closed it)
    ("fence_in_body_inline", REPLIES["fence_in_body_inline"], ""),
    # old: the ~~~ file counted and the prose's inline ```inline``` dropped
    (
        "prose",
        BATCH_PROSE,
        "I will plan first.\n\n\nNow b, which uses ```inline``` code.",
    ),
    # old: the README's inner block bodies counted as prose
    ("cut_in_inner_block", BATCH_CUT_IN_INNER_BLOCK, "## Run"),
]


@pytest.mark.parametrize(
    "text, expected", [pytest.param(t, e, id=i) for i, t, e in OUTSIDE]
)
def test_text_outside_fences(text, expected):
    assert text_outside_fences(text).strip() == expected


# Does the reply end inside a fence that never closed (the batch then drops
# its last file)? Old rule: an odd count of lines starting with ```.
OPEN_AT_END = [
    ("closed", REPLIES["several"], False),
    ("unclosed", REPLIES["unclosed"], True),
    ("close_inline", REPLIES["close_inline"], True),
    ("four_wrap", BATCH_FOUR_WRAP, False),
    ("tilde_closed", REPLIES["tilde"], False),
    ("tilde_unclosed", "~~~python\nx = 1\n", True),  # old: False (``` only)
    # old: False (six fence lines, even) -- the severed README was written.
    ("cut_in_inner_block", BATCH_CUT_IN_INNER_BLOCK, True),
    ("prose_after_closed_block", "```python\nx\n```\nDone.", False),
]


@pytest.mark.parametrize(
    "text, expected", [pytest.param(t, e, id=i) for i, t, e in OPEN_AT_END]
)
def test_ends_inside_fence(text, expected):
    assert ends_inside_fence(text) is expected
