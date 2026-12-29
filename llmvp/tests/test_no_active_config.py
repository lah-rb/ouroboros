"""A machine that names no model is told so; nothing chooses one for it.

Until 2026-12-29 a checkout without ``llmvp/active_config.txt`` fell back to a
model named in a tracked template, with a warning, in every tool that imported
core.config (the import loaded the active config). The operator, that day:
"[This] is inappropriate since it assumes we ship a model which we do not. This
should be a polite rejection instead of a loud fallback." So a command that
needs the machine's model refuses by name, and one that does not need it never
asks.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

LLMVP = Path(__file__).resolve().parents[1]

import llmvp  # noqa: E402
from api import main as server  # noqa: E402
from conftest import make_config  # noqa: E402
from core import config as C  # noqa: E402

MISSING = (
    "LLMVP does not know which model this machine serves: "
    "llmvp/active_config.txt does not exist.\n"
    "To choose one, write the name of a config under llmvp/configs/ into that "
    "file:\n"
    "  echo NAME > llmvp/active_config.txt"
)


@pytest.fixture
def pointer(tmp_path, monkeypatch) -> Path:
    """This test's pointer file; it does not exist until the test writes it."""
    path = tmp_path / "active_config.txt"
    monkeypatch.setattr(C, "POINTER_FILE", path)
    return path


# ── the refusal ──────────────────────────────────────────────────────


def test_a_machine_with_no_pointer_is_refused_by_name(pointer):
    with pytest.raises(C.NoActiveConfig) as refusal:
        C.active_config_path()
    assert str(refusal.value) == MISSING


def test_an_empty_pointer_is_refused_by_name(pointer):
    pointer.write_text("  \n")
    with pytest.raises(C.NoActiveConfig, match="active_config.txt is empty"):
        C.active_config_path()


def test_a_pointer_to_no_config_is_refused_with_the_name_it_gives(pointer):
    pointer.write_text("no-such-model\n")
    with pytest.raises(C.NoActiveConfig, match="names 'no-such-model'"):
        C.active_config_path()


def test_a_pointer_that_names_a_config_resolves_to_it(pointer):
    known = C.kind_configs("")[0]
    pointer.write_text(f"{known.stem}\n")
    assert C.active_config_path() == known.resolve()


@pytest.mark.parametrize("load", [C.load_config, C.init_config])
def test_loading_the_active_config_passes_the_refusal_on_unlogged(
    pointer, caplog, load
):
    """The refusal is the whole message: no error lines are logged round it."""
    with pytest.raises(C.NoActiveConfig):
        load()
    assert caplog.records == []


# ── the commands that need the machine's model ───────────────────────


@pytest.fixture
def nothing_starts(monkeypatch):
    def started(*a, **k):
        raise AssertionError("a refused command started something")

    monkeypatch.setattr(subprocess, "Popen", started)
    monkeypatch.setattr(subprocess, "run", started)
    monkeypatch.setattr(server, "run_server", started)
    monkeypatch.setattr(server, "_register_foreground_pid", started)


@pytest.mark.parametrize(
    "argv",
    [[], ["--backend"], ["--restart"], ["--log-training"], ["--probe-context", "active"]],
    ids=" ".join,
)  # fmt: skip
def test_a_command_that_serves_the_machines_model_refuses(
    pointer, nothing_starts, monkeypatch, capsys, argv
):
    """`--restart` too, before it stops the server that is up: the relaunch
    would have been refused, and the machine left with no server."""
    monkeypatch.setattr(sys, "argv", ["llmvp.py", *argv])
    assert llmvp.main() == 2
    out = capsys.readouterr()
    assert (out.out, out.err) == ("", MISSING + "\n")


def test_the_training_collection_refuses(pointer, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["llmvp.py", "--collect-training"])
    assert llmvp.main() != 0
    out = capsys.readouterr()
    assert (out.out, out.err) == ("", MISSING + "\n")


def test_preprocessing_refuses(pointer, capsys):
    from preprocessing import cli

    assert cli.main() == 2
    out = capsys.readouterr()
    assert (out.out, out.err) == ("", MISSING + "\n")


def test_prep_shows_its_childs_refusal_as_it_was_said(monkeypatch, capsys):
    def run(cmd, **kw):
        raise subprocess.CalledProcessError(2, cmd, stderr=MISSING + "\n")

    monkeypatch.setattr(llmvp.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["llmvp.py", "--prep"])
    assert llmvp.main() != 0
    out = capsys.readouterr()
    assert (out.out, out.err) == ("", MISSING + "\n")


def test_a_server_start_loads_the_config_before_its_application(tmp_path):
    """In a process of its own, as at a start: api/graphql_api.py is built from
    the active config, so that has to be loaded by the time it is imported.
    This suite installs a config of its own and would hide it."""
    named = C.resolve_config_path("gpt-oss-120b-a5-swarm-524k")
    pointer = tmp_path / "active_config.txt"
    pointer.write_text(f"{named.stem}\n")
    script = (
        "import sys, pathlib, core.config as C, api.main as m\n"
        "assert 'api.graphql_api' not in sys.modules\n"
        f"C.POINTER_FILE = pathlib.Path({str(pointer)!r})\n"
        "m._register_foreground_pid = m._release_foreground_pid = lambda: None\n"
        "def serve(**kw):\n"
        "    import api.graphql_api\n"
        "    print('serves', C.get_config()._file_stem)\n"
        "m.run_server = serve\n"
        "sys.argv = ['api/main.py']\n"
        "sys.exit(m.main())\n"
    )
    r = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script],
        cwd=LLMVP,
        capture_output=True,
        text=True,
    )
    assert (r.returncode, r.stdout) == (0, f"serves {named.stem}\n"), r.stderr


# ── the commands that do not ─────────────────────────────────────────


@pytest.fixture
def never_asked(monkeypatch):
    def asked():
        raise AssertionError("a command that needs no active config asked for it")

    monkeypatch.setattr(C, "active_config_path", asked)
    monkeypatch.setattr(server, "active_config_path", asked)


def test_importing_a_tool_loads_no_config():
    """core.config loaded the active config when it was imported, so every tool
    that imports it asked which model the machine serves."""
    modules = [
        *llmvp.TOOL_FLAGS.values(),
        *("onboarding.card_fit", "core.context_probe"),
        *("api.main", "preprocessing.cli"),  # they load it when they run
    ]
    script = (
        "import importlib, core.config as C\n"
        f"for name in {modules!r}: importlib.import_module(name)\n"
        "assert not hasattr(C.get_config, '_config'), 'a config was loaded'\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", script], cwd=LLMVP, capture_output=True, text=True
    )
    assert (r.returncode, r.stdout, r.stderr) == (0, "", "")


def test_the_config_check_needs_no_active_config(never_asked, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["llmvp.py", "--check-configs"])
    llmvp.main()
    out = capsys.readouterr()
    assert "active_config" not in out.out + out.err


def test_stop_needs_no_active_config(never_asked, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "PID_FILE", str(tmp_path / "llmvp.pid"))
    monkeypatch.setattr(sys, "argv", ["llmvp.py", "--stop"])
    assert llmvp.main() == 1  # no server is up


def test_help_needs_no_active_config(never_asked, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["llmvp.py", "--help"])
    with pytest.raises(SystemExit) as end:
        llmvp.main()
    assert end.value.code == 0
    assert "--probe-context" in capsys.readouterr().out


def test_a_probe_of_named_configs_needs_no_active_config(never_asked, monkeypatch):
    from core import context_probe

    asked = []

    def probe(args):
        asked.append(args.configs)
        return SimpleNamespace(run=lambda: 0)

    monkeypatch.setattr(context_probe, "Probe", probe)
    monkeypatch.setattr(sys, "argv", ["llmvp.py", "--probe-context", "a,b"])
    assert llmvp.main() == 0
    assert asked == [["a", "b"]]


def test_preprocessing_a_named_config_builds_that_config(
    never_asked, monkeypatch, tmp_path
):
    """`--config` was loaded and then replaced by the active one."""
    from preprocessing import cli

    built = []
    named = make_config()
    monkeypatch.setattr(cli, "load_config", lambda path: named)
    monkeypatch.setattr(cli, "build_and_write", lambda cfg, emit: built.append(cfg))
    assert cli.main(tmp_path / "named.yaml") == 0
    assert built == [named]


# ── what was found is what is put back ───────────────────────────────


@pytest.mark.parametrize("found", [None, "", "qwen3-next-80b-a3\n"])
def test_a_borrowed_pointer_is_put_back_as_it_was_found(pointer, found):
    if found is not None:
        pointer.write_text(found)
    held = C.pointer_text()
    pointer.write_text("a-borrower\n")
    C.set_pointer(held)
    assert (pointer.read_text() if pointer.exists() else None) == found
