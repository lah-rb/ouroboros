"""The dependency claim is checkable where it is made.

THE FAILURE: `plan_setup` emits config-file BODIES as fences — correct, since
TOML inside JSON means escaped newlines and a second parse — but the same step
also decides DEPENDENCIES, and that is structured data smuggled inside a file
it happens to write. One run emitted `requires = []` alongside the claim
"PyYAML is stdlib". Both halves were file content, so nothing could validate
either.

`yaml` is not in `sys.stdlib_module_names`. That makes the claim a fact rather
than an opinion, so the check costs no inference call.

Split by KIND, not wholesale: bodies stay fences, the claim gets cross-checked
against the code. ADVISORY — import-name to distribution-name is genuinely
ambiguous (`import yaml` <- PyYAML, `import bs4` <- beautifulsoup4), so a
mismatch is reported, never used to fail a phase.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.actions.pipeline_actions import (
    _declare_dependencies,
    _declared_names,
    _undeclared_imports,
)
from tests.conftest import REPO_ROOT, compiled_flow


class TestTheOriginalFalsehood:
    def test_pyyaml_is_stdlib_is_caught(self):
        """The exact shape that shipped: an empty requires list plus a claim
        that a third-party module is stdlib."""
        sources = {"main.py": "import yaml\nimport os\n\nprint(yaml, os)\n"}
        manifest = '[project]\nname = "game"\nrequires = []\n'
        assert _undeclared_imports(sources, manifest, set()) == ["yaml"]

    def test_declaring_it_clears_the_finding(self):
        sources = {"main.py": "import yaml\n"}
        manifest = '[project]\ndependencies = ["PyYAML>=6"]\n'
        assert _undeclared_imports(sources, manifest, set()) == []


class TestNoFalseAlarms:
    """Every finding costs an operator a note; the bar is real coverage."""

    def test_stdlib_never_reported(self):
        sources = {
            "a.py": "import os, sys, json, sqlite3, dataclasses\nfrom pathlib import Path\n"
        }
        assert _undeclared_imports(sources, "[project]\n", set()) == []

    def test_local_modules_never_reported(self):
        sources = {
            "engine.py": "from models import Room\nimport parser\n",
            "models.py": "class Room: pass\n",
            "parser.py": "def parse(): pass\n",
        }
        local = {"engine", "models", "parser"}
        assert _undeclared_imports(sources, "[project]\n", local) == []

    def test_relative_imports_never_reported(self):
        sources = {"pkg/a.py": "from . import sibling\nfrom .deep import thing\n"}
        assert _undeclared_imports(sources, "[project]\n", set()) == []

    @pytest.mark.parametrize(
        "imported,declared",
        [
            ("yaml", "PyYAML"),
            ("dateutil", "python-dateutil"),
            ("dotenv", "python_dotenv"),
            ("requests", "requests==2.31.0"),
        ],
    )
    def test_distribution_name_variants_resolve(self, imported, declared):
        """Normalized substring match in EITHER direction — the naming gap is
        real and a false alarm here is noise on every run."""
        sources = {"a.py": f"import {imported}\n"}
        assert (
            _undeclared_imports(sources, f"dependencies = ['{declared}']", set()) == []
        )

    def test_syntax_error_file_is_skipped(self):
        sources = {"bad.py": "def (:\n", "ok.py": "import yaml\n"}
        assert _undeclared_imports(sources, "[project]\n", set()) == ["yaml"]

    def test_non_python_sources_ignored(self):
        sources = {"app.js": "import yaml from 'yaml'\n"}
        assert _undeclared_imports(sources, "[project]\n", set()) == []


class TestDeclaredNames:
    def test_normalizes_and_splits(self):
        got = _declared_names('dependencies = ["PyYAML>=6.0", "python-dateutil"]')
        assert "pyyaml" in got
        assert "pythondateutil" in got

    def test_empty_manifest_declares_nothing(self):
        assert _declared_names("") == set()


# ── the three recorded project_ops defects ────────────────────────────


class TestWriteFilesParseFailure:
    """A fence-parse failure used to be indistinguishable from success: the
    resolver was `{condition: "true"}` and both cases leave files_written at 0.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reply, parse_failed, written",
        [
            ("I would write a pyproject.toml with requires = [].", True, 0),
            ('```toml\n# === FILE: pyproject.toml ===\n[project]\nname = "game"\n```\n',
             False, 1),
        ],
        ids=["no_fence", "one_fence"],
    )  # fmt: skip
    async def test_the_action_tells_a_parse_failure_from_a_write(
        self, reply, parse_failed, written
    ):
        """The success path sets the flag too: a resolver testing `== true`
        must not read a missing key on the happy path."""
        from agent.actions.file_ops_actions import action_apply_multi_file_changes
        from agent.effects.mock import MockEffects
        from agent.models import FlowMeta, StepInput

        fx = MockEffects()
        out = await action_apply_multi_file_changes(
            StepInput(context={"integration_code": reply}, params={}, inputs={},
                      meta=FlowMeta(flow_name="project_ops", step_id="write_files"),
                      effects=fx)  # fmt: skip
        )
        assert out.result["parse_failed"] is parse_failed
        assert out.result["files_written"] == written
        assert ("pyproject.toml" in fx.written_files) is bool(written)

    def test_flow_routes_parse_failure_to_failure(self):
        rules = compiled_flow("project_ops")["steps"]["write_files"]["resolver"][
            "rules"
        ]
        assert rules[0]["condition"] == "result.parse_failed == true"
        assert rules[0]["transition"] == "build_report_failure"

    def test_zero_written_alone_does_not_fail_the_phase(self):
        """protect_existing: true means a legitimate re-run writes zero files;
        routing on the count would fail the phase for doing nothing wrong."""
        rules = compiled_flow("project_ops")["steps"]["write_files"]["resolver"][
            "rules"
        ]
        assert not any("files_written" in r.get("condition", "") for r in rules)


def test_phantom_setup_complete_return_is_gone():
    """`returns.setup_complete` read context.setup_result, whose only publisher
    was the deleted run_setup_commands step — so it could never be present."""
    assert "setup_complete" not in (compiled_flow("project_ops").get("returns") or {})


def test_test_install_command_is_no_longer_forbidden_by_its_own_schema():
    """collect_test_installs reads the field and detect_tooling_rules asks for
    it at length, but LanguageCommands set additionalProperties: false — so a
    schema-conforming response could never contain it and the step always fell
    through."""
    import json

    schema = json.loads(
        (REPO_ROOT / "schemas" / "validation_env_config.json").read_text()
    )
    lang = schema["$defs"]["LanguageCommands"]
    assert lang["additionalProperties"] is False, "the closed shape is the point"
    assert "test_install_command" in lang["properties"]


def test_the_new_step_is_registered_and_reachable():
    from agent.actions.registry import build_action_registry

    assert build_action_registry().get("check_declared_dependencies") is not None
    steps = compiled_flow("project_ops")["steps"]
    assert steps["check_declared_deps"]["action"] == "check_declared_dependencies"
    assert (
        steps["write_files"]["resolver"]["rules"][-1]["transition"]
        == "check_declared_deps"
    )


# ── the claim repairs the manifest, it does not merely note it ────────
#
# The check that finds an undeclared import was ADVISORY for good reason:
# import-name to distribution-name is genuinely ambiguous. That reasoning was
# sound about the mapping and wrong about the cost: measured 2026-08-14, the
# note it wrote had no consumer anywhere in agent/ or flows/, while the install
# step downstream derives its command from the very manifest the note says is
# wrong.


def _manifest_fx(content: str):
    """Effects holding one pyproject.toml with `content`; returns (effects,
    the paths read, {path: what was written}). A double that raised on a
    forbidden read or write proved nothing: the helper swallows both."""
    read: list[str] = []
    written: dict[str, str] = {}

    class FX:
        async def read_file(self, path):
            read.append(path)
            return SimpleNamespace(exists=True, content=content)

        async def write_file(self, path, text):
            written[path] = text

    return FX(), read, written


@pytest.mark.asyncio
async def test_undeclared_dependency_is_declared_not_just_noted():
    """Measured 2026-08-14: an arm imported `yaml` with no dependencies block.
    This check fired correctly and said exactly what was wrong — and nothing
    read it. `undeclared_dependencies` had no consumer anywhere, and the
    install step derives its command FROM the manifest, so it installed
    nothing. The model then diagnosed the true cause twice ("Declare PyYAML as
    a project dependency"), was unheard, and spent nine cycles moving the
    import between files until the wall."""
    fx, _, written = _manifest_fx('[project]\nname = "g"\nversion = "0.1.0"\n')
    got = await _declare_dependencies(fx, ["pyproject.toml", "main.py"], ["yaml"])
    assert got == ["PyYAML"], "import name must map to the distribution name"
    assert 'dependencies = [\n    "PyYAML",\n]' in written["pyproject.toml"]
    assert 'name = "g"' in written["pyproject.toml"], "must not clobber the manifest"


@pytest.mark.asyncio
async def test_existing_dependencies_key_is_never_overwritten():
    """A populated dependencies list is a STATEMENT. Rewriting it needs a TOML
    parse this action deliberately does not do, and silently replacing one is
    how a correct manifest gets clobbered."""
    fx, _, written = _manifest_fx('[project]\nname = "g"\ndependencies = ["rich"]\n')
    assert await _declare_dependencies(fx, ["pyproject.toml"], ["yaml"]) == []
    assert written == {}


@pytest.mark.asyncio
async def test_unknown_import_falls_back_to_its_own_name():
    """The import->distribution map is genuinely ambiguous, which is why this
    was advisory for so long. The fallback is right more often than not, and a
    wrong guess fails LOUDLY at `uv pip install` in the very next step — where
    silence failed quietly and forever."""
    fx, _, written = _manifest_fx('[project]\nname = "g"\n')
    got = await _declare_dependencies(fx, ["pyproject.toml"], ["httpx"])
    assert got == ["httpx"]
    assert '"httpx"' in written["pyproject.toml"]


@pytest.mark.asyncio
async def test_no_pyproject_stays_advisory():
    fx, read, written = _manifest_fx('[project]\nname = "g"\n')
    assert await _declare_dependencies(fx, ["main.py"], ["yaml"]) == []
    assert (read, written) == ([], {})
