"""A wrapper fence that never closed: the fence lines at each file's end are
the reply's punctuation, never the file's content.

A model wraps a README in FOUR backticks, because the README has a
three-backtick block of its own, and closes the wrapper with THREE. A closer
must be at least as long as its opener, so the wrapper never closes: it runs
to the end of the reply, over every later file's own fence. The parser then
cuts that one block at its FILE markers, and each file kept the closer of its
own fence and the opener of the next.

Shipped twice (muse-glimmer-30b-cuda's scaffolding reply, 2026-12-15 and
2026-12-19): a README ending "```" + "```gitignore", a `.gitignore` ending in
two fence lines, a `.python-version` reading "3.11" + "```". A blind judge
charged the second (dev/blind_panel/records/
flight_20261219_muse_polish_vs_frontier.md). No other model's artifact on the
rig showed it.
"""

import agent.markdown_fence as mf
from agent.markdown_fence import extract_fenced_blocks, parse_file_blocks

# The reply of 2026-12-19, in shape: the files and their tails are the
# shipped ones.
REPLY_20261219 = """Here are the files.

````markdown
# === FILE: README.md ===
# Text Adventure

## Run

```bash
python main.py
```

The program loads world data from `data/world.yaml`.
```
```gitignore
# === FILE: .gitignore ===
__pycache__/
.vscode/
*.log
```
```
# === FILE: .python-version ===
3.11
```
"""

README_20261219 = """# Text Adventure

## Run

```bash
python main.py
```

The program loads world data from `data/world.yaml`.
"""


def _files(reply: str) -> dict[str, str]:
    return dict(parse_file_blocks(reply))


def test_the_wrapper_of_the_shipped_reply_never_closes():
    """The typed signal the guard reads: one block, and it is not closed."""
    blocks = extract_fenced_blocks(REPLY_20261219)
    assert [b.closed for b in blocks] == [False]
    closed = extract_fenced_blocks("```python\nprint(1)\n```\n")
    assert [b.closed for b in closed] == [True]


def test_each_file_of_the_shipped_reply_ends_where_its_content_does():
    files = _files(REPLY_20261219)
    assert list(files) == ["README.md", ".gitignore", ".python-version"]
    assert files["README.md"] == README_20261219
    assert files[".gitignore"] == "__pycache__/\n.vscode/\n*.log\n"
    assert files[".python-version"] == "3.11\n"


def test_three_fence_lines_between_two_files_all_go():
    """The reply of 2026-12-15: the README ended "```", "```", "```text"."""
    reply = (
        "````markdown\n# === FILE: README.md ===\n# Text Adventure\n\n```bash\n"
        "python main.py\n```\n\nThe program writes save files.\n```\n```\n```text\n"
        "# === FILE: requirements.txt ===\npyyaml>=6.0\n```\n"
    )
    files = _files(reply)
    assert files["README.md"] == (
        "# Text Adventure\n\n```bash\npython main.py\n```\n\n"
        "The program writes save files.\n"
    )
    assert files["requirements.txt"] == "pyyaml>=6.0\n"


def test_a_readme_that_ends_on_its_own_block_keeps_that_blocks_closer():
    """The run of fence lines at a markdown file's end holds its last block's
    closer when the file ends on a block: one closer stays, so the block the
    file opened is the block it closes."""
    reply = (
        "````markdown\n# === FILE: README.md ===\n# Game\n\nRun it:\n\n```bash\n"
        "python main.py\n```\n```\n```python\n# === FILE: main.py ===\nprint('hi')\n```\n"
    )
    files = _files(reply)
    assert files["README.md"] == "# Game\n\nRun it:\n\n```bash\npython main.py\n```\n"
    assert files["main.py"] == "print('hi')\n"


def test_the_cut_itself_gives_a_markdown_file_its_last_closer_back():
    """The unit, without the pass that runs after it: the §20 re-stitch
    (tests/test_markdown_fence_md_restitch.py) would mend a markdown file left
    inside an open block from the raw reply, so the reply-level test above
    cannot tell whether the cut returned the file whole. It does, and only a
    markdown file gets a closer back."""
    tail = ["# Game", "", "```bash", "python main.py", "```", "```", "```python"]
    assert mf._without_fence_tail("README.md", tail) == [
        "# Game",
        "",
        "```bash",
        "python main.py",
        "```",
    ]
    assert mf._without_fence_tail("notes.txt", tail) == [
        "# Game",
        "",
        "```bash",
        "python main.py",
    ]
    # nothing to take: the same list comes back
    whole = ["print('hi')", ""]
    assert mf._without_fence_tail("main.py", whole) is whole


def test_one_file_in_a_wrapper_that_never_closed_loses_its_stray_closer():
    reply = (
        "````markdown\n# === FILE: README.md ===\n# Game\n\n```bash\n"
        "python main.py\n```\n\nHave fun.\n```\n"
    )
    assert _files(reply)["README.md"] == (
        "# Game\n\n```bash\npython main.py\n```\n\nHave fun.\n"
    )


def test_a_wrapper_that_closed_is_left_exactly_as_it_was():
    """The guard reads the wrapper's state, not the lines: the same files in
    a wrapper closed at its own length keep every line, a markdown file's
    last block included, and so does a single fence carrying several files
    that ends on a fence line of the file's own."""
    closed = (
        "````markdown\n# === FILE: README.md ===\n# Game\n\n```bash\n"
        "python main.py\n```\n````\n\n```python\n# === FILE: main.py ===\nprint('hi')\n```\n"
    )
    files = _files(closed)
    assert files["README.md"] == "# Game\n\n```bash\npython main.py\n```\n"
    assert files["main.py"] == "print('hi')\n"

    one_fence = (
        "````\n# === FILE: notes.md ===\nUse a fence:\n```\n"
        "# === FILE: main.py ===\nprint('hi')\n````\n"
    )
    files = _files(one_fence)
    assert files["notes.md"] == "Use a fence:\n```\n"
    assert files["main.py"] == "print('hi')\n"


def test_a_reply_cut_off_inside_its_block_keeps_what_it_had():
    """A wrapper that never closed because the reply was cut: no fence line
    ends the file, and nothing is taken from it."""
    reply = "```python\n# === FILE: main.py ===\ndef main():\n    print('hi')\n"
    assert _files(reply)["main.py"] == "def main():\n    print('hi')\n"
