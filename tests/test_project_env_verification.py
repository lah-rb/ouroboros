"""project_ops must verify its own work, not report success on exit 0.

"The install commands exited 0" is not "the dependencies are installed". The
empty-venv run reported success on EVERY cycle while nothing was installed, and
that false success propagated into the workspace ledger ("[provision] … —
success") where the next diagnosis read it as settled
(dev/POOLSIDE_TRAP_ROOTCAUSE.md).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.actions.pipeline_actions import (
    _declared_distributions,
    action_verify_project_env,
)
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.models import FlowMeta, StepInput

COMPILED = Path(__file__).resolve().parents[1] / "flows" / "compiled.json"


def _si(effects):
    return StepInput(
        context={},
        params={},
        meta=FlowMeta(flow_name="project_ops", step_id="verify_env", attempt=1),
        effects=effects,
    )


_PRESENT = "ouro-probe-present"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "declared, missing",
    [
        ([_PRESENT], []),
        (
            [_PRESENT, "nosuchdist-xyz", "nosuchdist-abc"],
            ["nosuchdist-xyz", "nosuchdist-abc"],
        ),
    ],
    ids=["all installed", "two missing"],
)
async def test_the_probe_itself_runs_in_the_projects_interpreter(
    tmp_path, monkeypatch, declared, missing
):
    """The probe is a Python program in a string, run as `python -c`. Every
    other test of the action returns canned stdout, so a typo in the probe
    would make every project's environment unverifiable, unseen. Here it runs
    for real (no .venv: the ambient interpreter), against a distribution this
    test installs on its PYTHONPATH and one that exists nowhere."""
    from agent.effects.local import LocalEffects

    site = tmp_path / "site"
    meta = site / "ouro_probe_present-1.0.dist-info"
    meta.mkdir(parents=True)
    (meta / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {_PRESENT}\nVersion: 1.0\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(site))
    project = tmp_path / "project"
    project.mkdir()
    deps = ", ".join(f'"{d}"' for d in declared)
    (project / "pyproject.toml").write_text(
        f'[project]\nname = "x"\ndependencies = [{deps}]\n'
    )
    out = await action_verify_project_env(
        _si(LocalEffects(working_directory=str(project)))
    )
    assert out.result == {"env_verified": not missing, "missing": missing}


class TestDeclaredDistributions:
    def test_reads_pyproject_dependencies(self):
        toml = '[project]\nname = "x"\ndependencies = ["PyYAML>=6.0", "rich"]\n'
        assert _declared_distributions(toml, "") == ["PyYAML", "rich"]

    def test_strips_specifiers_extras_and_markers(self):
        toml = (
            '[project]\nname = "x"\n'
            "dependencies = [\"requests[socks]>=2 ; python_version>'3.8'\"]\n"
        )
        assert _declared_distributions(toml, "") == ["requests"]

    def test_reads_requirements_and_skips_flags_and_comments(self):
        req = "PyYAML>=6.0\n# a comment\n-r other.txt\n--index-url http://x\n\nrich\n"
        assert _declared_distributions("", req) == ["PyYAML", "rich"]

    def test_deduplicates_across_both_sources(self):
        toml = '[project]\nname = "x"\ndependencies = ["PyYAML"]\n'
        assert _declared_distributions(toml, "PyYAML>=6.0\n") == ["PyYAML"]

    def test_malformed_manifest_is_not_our_error(self):
        assert _declared_distributions("this is not toml {{{", "") == []

    def test_distribution_names_not_module_names(self):
        """Deliberate: PyYAML->yaml, beautifulsoup4->bs4. A manifest declares
        the DISTRIBUTION, and importlib.metadata resolves exactly that, so no
        name-mapping guesswork is needed."""
        toml = '[project]\nname = "x"\ndependencies = ["PyYAML", "beautifulsoup4"]\n'
        assert _declared_distributions(toml, "") == ["PyYAML", "beautifulsoup4"]


class TestVerifyAction:
    @pytest.mark.asyncio
    async def test_nothing_declared_verifies_trivially(self):
        eff = MockEffects(files={})
        out = await action_verify_project_env(_si(eff))
        assert out.result["env_verified"] is True
        assert out.result["missing"] == []

    @pytest.mark.asyncio
    async def test_all_present_verifies(self):
        eff = MockEffects(
            files={"pyproject.toml": '[project]\nname="x"\ndependencies=["PyYAML"]\n'},
            commands={
                "python": CommandResult(
                    return_code=0, stdout="", stderr="", command="python"
                )
            },
        )
        out = await action_verify_project_env(_si(eff))
        assert out.result["env_verified"] is True

    @pytest.mark.asyncio
    async def test_declared_but_absent_fails_verification(self):
        eff = MockEffects(
            files={"pyproject.toml": '[project]\nname="x"\ndependencies=["PyYAML"]\n'},
            commands={
                "python": CommandResult(
                    return_code=0, stdout="PyYAML", stderr="", command="python"
                )
            },
        )
        out = await action_verify_project_env(_si(eff))
        assert out.result["env_verified"] is False
        assert out.result["missing"] == ["PyYAML"]

    @pytest.mark.asyncio
    async def test_a_probe_that_cannot_RUN_is_unverified_not_a_pass(self):
        """A broken interpreter is exactly what this is looking for, so a failed
        probe must never be read as success."""
        eff = MockEffects(
            files={"pyproject.toml": '[project]\nname="x"\ndependencies=["PyYAML"]\n'},
            commands={
                "python": CommandResult(
                    return_code=1, stdout="", stderr="boom", command="python"
                )
            },
        )
        out = await action_verify_project_env(_si(eff))
        assert out.result["env_verified"] is False


# project_ops' install leg, resolved on the compiled graph: (step, result,
# context) -> next step. "The install commands exited 0" is not "the
# dependencies are installed": an empty venv reported success on every cycle
# while installing nothing, so a successful install is verified before it is
# believed, and an escalation's own "resolved" is verified again.
_INSTALL_LEG = {
    "installs found": (
        "collect_installs",
        {"commands_found": True},
        {},
        "run_installs",
    ),
    # No main installs: the test dependencies are still checked.
    "no installs": (
        "collect_installs",
        {"commands_found": False},
        {},
        "collect_test_installs",
    ),
    "installs exit 0": ("run_installs", {}, {"all_passed": True}, "verify_env"),
    "an install fails": ("run_installs", {}, {"all_passed": False}, "escalate_env"),
    "env verified": ("verify_env", {"env_verified": True}, {}, "collect_test_installs"),
    "env not verified": ("verify_env", {"env_verified": False}, {}, "escalate_env"),
    "escalation resolved": (
        "escalate_env",
        {"status": "resolved"},
        {},
        "verify_env_after_escalation",
    ),
    "escalation deferred": (
        "escalate_env",
        {"status": "deferred"},
        {},
        "build_report_failure",
    ),
    "re-verified": (
        "verify_env_after_escalation",
        {"env_verified": True},
        {},
        "collect_test_installs",
    ),
    # A persistently missing dependency ends the flow, never escalate ->
    # verify -> escalate forever.
    "still missing": (
        "verify_env_after_escalation",
        {"env_verified": False},
        {},
        "build_report_failure",
    ),
    "test installs found": (
        "collect_test_installs",
        {"commands_found": True},
        {},
        "run_test_installs",
    ),
    "no test installs": (
        "collect_test_installs",
        {"commands_found": False},
        {},
        "build_report_success",
    ),
    # Best effort: a failed test install does not fail the flow.
    "test installs fail": (
        "run_test_installs",
        {"status": "failed"},
        {},
        "build_report_success",
    ),
}


@pytest.mark.parametrize("case", list(_INSTALL_LEG))
def test_the_install_leg_routes(case):
    from agent.resolvers.rule import resolve_rule
    from tests.conftest import StubStepOutput

    step, result, context, expected = _INSTALL_LEG[case]
    steps = json.loads(COMPILED.read_text())["project_ops"]["steps"]
    resolver = steps[step]["resolver"]
    assert (
        resolve_rule(
            resolver, step_output=StubStepOutput(result), context=context, meta={}
        )
        == expected
    )


def test_the_test_install_leg_reads_its_own_field_and_never_stops_the_run():
    steps = json.loads(COMPILED.read_text())["project_ops"]["steps"]
    assert steps["collect_test_installs"]["params"]["field"] == "test_install_command"
    assert steps["run_test_installs"]["input_map"]["stop_on_error"] is False
