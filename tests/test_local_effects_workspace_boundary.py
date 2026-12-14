"""LocalEffects never reads, writes or runs outside its working directory.

Paths reach the effects from model output (a diagnosis's target, a file
block's label, a command's working directory). ``_resolve_path`` resolves each
one, links included, and refuses any that lands outside the workspace; every
file and command method turns that refusal into its ordinary failure value
(a missing file, a failed write, a command that did not run), never an
exception into the step and never a touched file outside. Found untested by
the whole suite in the 2026-12-13 test-suite audit; this is the module whose
untested timeout branch cost a 72-minute hang (TESTING.md).
"""

from __future__ import annotations

import os

import pytest

from agent.effects.local import LocalEffects


def _snapshot(root) -> dict[str, str | None]:
    """Every path under ``root`` with its content (None for a directory)."""
    out: dict[str, str | None] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for d in dirnames:
            out[os.path.relpath(os.path.join(dirpath, d), root)] = None
        for f in filenames:
            p = os.path.join(dirpath, f)
            out[os.path.relpath(p, root)] = open(p).read()
    return out


@pytest.fixture()
def tree(tmp_path):
    """``ws`` is the workspace. Beside it: ``outside`` (holding a file),
    ``ws-evil`` (a sibling whose name starts with the workspace's), and inside
    the workspace a link that points out of it."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.txt").write_text("secret\n")
    (tmp_path / "ws-evil").mkdir()
    (ws / "link").symlink_to(tmp_path / "outside")
    return tmp_path


# (call, refused): each call names a path outside the workspace; ``refused``
# reads the method's own failure value.
_ESCAPES = {
    "read: ../": (
        lambda fx, root: fx.read_file("../outside/secret.txt"),
        lambda r: r.exists is False and r.content == "",
    ),
    "read: absolute": (
        lambda fx, root: fx.read_file(str(root / "outside" / "secret.txt")),
        lambda r: r.exists is False and r.content == "",
    ),
    "read: through a link": (
        lambda fx, root: fx.read_file("link/secret.txt"),
        lambda r: r.exists is False and r.content == "",
    ),
    "write: overwrite ../": (
        lambda fx, root: fx.write_file("../outside/secret.txt", "gone\n"),
        lambda r: r.success is False and r.error,
    ),
    "write: a new file through a link": (
        lambda fx, root: fx.write_file("link/new.txt", "x\n"),
        lambda r: r.success is False and r.error,
    ),
    "write: a sibling sharing the name's prefix": (
        lambda fx, root: fx.write_file("../ws-evil/new.txt", "x\n"),
        lambda r: r.success is False and r.error,
    ),
    "append: ../": (
        lambda fx, root: fx.append_file("../outside/secret.txt", "more\n"),
        lambda r: r.success is False and r.error,
    ),
    "makedirs: ../": (
        lambda fx, root: fx.makedirs("../outside/made"),
        lambda r: r is None,
    ),
    "file_exists: an existing file outside": (
        lambda fx, root: fx.file_exists("../outside/secret.txt"),
        lambda r: r is False,
    ),
    "run_command: working_dir outside": (
        lambda fx, root: fx.run_command(["touch", "ran"], working_dir="../outside"),
        lambda r: r.return_code == -1 and r.stderr,
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_ESCAPES))
async def test_a_path_outside_the_workspace_is_refused_and_nothing_outside_changes(
    case, tree
):
    call, refused = _ESCAPES[case]
    fx = LocalEffects(working_directory=str(tree / "ws"))
    outside_before = {d: _snapshot(tree / d) for d in ("outside", "ws-evil")}
    result = await call(fx, tree)
    assert refused(result), result
    assert {d: _snapshot(tree / d) for d in ("outside", "ws-evil")} == outside_before


@pytest.mark.asyncio
async def test_the_same_calls_inside_the_workspace_work(tree):
    """The control for the table above: the refusals come from the boundary,
    not from a fixture the methods cannot use."""
    fx = LocalEffects(working_directory=str(tree / "ws"))
    assert (await fx.write_file("sub/a.txt", "one\n")).success
    assert (await fx.append_file("sub/a.txt", "two\n")).success
    assert (await fx.read_file("sub/a.txt")).content == "one\ntwo\n"
    await fx.makedirs("made/deep")
    assert await fx.file_exists("made/deep")
    ran = await fx.run_command(["touch", "ran"], working_dir="sub")
    assert ran.return_code == 0 and (tree / "ws" / "sub" / "ran").exists()


@pytest.mark.asyncio
async def test_a_command_that_cannot_start_is_a_failed_result_not_an_exception(tree):
    fx = LocalEffects(working_directory=str(tree / "ws"))
    result = await fx.run_command(["no-such-binary-xyz"])
    assert result.return_code == -1
    assert result.timed_out is False
    assert "no-such-binary-xyz" in result.stderr
