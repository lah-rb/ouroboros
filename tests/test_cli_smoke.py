"""cli-smoke walks the real parser and imports every handler.

`--help` exits inside argparse before a command's handler module is ever
imported, so a smoke test that only runs `--help` cannot see a handler that
imports a deleted module. These pin that cli-smoke derives its commands from
`ouroboros.build_parser()` and imports each handler and the modules its body
imports.
"""

from __future__ import annotations

import sys

import ouroboros
from agent import cli_smoke


def _paths():
    return cli_smoke.command_parsers(ouroboros.build_parser())


def test_every_command_in_the_parser_is_walked():
    paths = set(_paths())
    for path in [
        ("tier", "run"),
        ("history", "ls"),
        ("cli-smoke",),
        ("mission", "fleet", "show"),
        ("mission", "set-top-phase"),
        ("mission", "reopen"),
        ("mission", "clean"),
        ("llmvp", "peek"),
    ]:
        assert path in paths, path


def test_every_leaf_command_names_a_handler_that_imports():
    parsers = _paths()
    leaves = [
        path
        for path, p in parsers.items()
        if path and not any(other[:-1] == path for other in parsers if other)
    ]
    specs = cli_smoke.handler_specs(parsers)
    named = {path for paths in specs.values() for path in paths}
    assert set(leaves) <= named, sorted(set(leaves) - named)
    for spec in specs:
        assert cli_smoke.check_handler(spec) == [], spec


def test_a_handler_that_imports_a_missing_module_fails(tmp_path, monkeypatch):
    (tmp_path / "rotten_cli.py").write_text(
        "def cmd_rotten(args):\n"
        "    from agent.no_such_module import thing\n"
        "    return thing(args)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        failures = cli_smoke.check_handler("rotten_cli:cmd_rotten")
    finally:
        sys.modules.pop("rotten_cli", None)
    assert len(failures) == 1 and "agent.no_such_module" in failures[0]


def test_a_handler_naming_a_missing_function_fails():
    failures = cli_smoke.check_handler("ouroboros:cmd_no_such_command")
    assert failures == ["from ouroboros import cmd_no_such_command: no such name"]
