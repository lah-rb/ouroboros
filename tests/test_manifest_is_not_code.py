"""A declarative manifest has no module frame, and parsing is not the bar.

TWICE, SAME SHAPE, DIFFERENT FILES — a diagnosis that correctly said
"environment/config, not code" was routed into the module-frame editor,
whose whole vocabulary is "add a module-level line":

  2026-08-03  "ensure the environment provides python and ruff"
              → `assert shutil.which('python')` spliced into parser.py
  2026-08-10  a Poetry dependency
              → `pytest = "^7.4"` appended after [project.optional-dependencies]
                in a PEP 621 pyproject.toml

The second parses as TOML, so the scaffold floor passed it, and it declares
nothing. It broke every `uv` invocation for the rest of the run.

Routing was taught to prefer project_ops (structural 08-03, functional b75,
quality 08-10) — and the full 08-10 trace shows why a preference was not
enough. project_ops CANNOT EDIT AN EXISTING FILE: its only writer runs with
protect_existing, and verify_env probes only the DECLARED dependencies, so the
one dependency missing from the declaration is exactly the one it cannot see.
It reported success, having changed nothing, twice — and then the model
itself rerouted to file_ops, which is when the frame editor got its chance:

  08:49:24  uv sync: "Resolved 1 package, Checked 1 package"   (manifest CLEAN)
  08:50:39  diagnose: kind=module_fix, statement=`pytest = "^7.4"`, flow=file_ops
  08:50:55  patch_module spliced it in                          (manifest BROKEN)
  08:53:02  uv: "TOML parse error at line 21"                   — and every run after

So there are four floors here, not one: never frame-edit a manifest; never
route a file edit to a flow that cannot write files; never let a flow that
changed nothing count as a fix; and never let a manifest that declares nothing
pass the gate that exists to check declarations.
"""

from __future__ import annotations

import pytest

from agent.actions.file_ops_actions import scaffold_parse_error
from agent.actions.frame_actions import action_check_module_fix
from agent.models import FlowMeta, StepInput

# Mirrors the real artifact: [project.optional-dependencies] is LAST, which
# is where TOML folds a trailing appended key.
_PEP621 = """[project]
name = "text-adventure"
dependencies = ["PyYAML>=6.0"]

[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project.optional-dependencies]
dev = ["ruff>=0.4.0"]
"""


def _si(target: str, stmt: str) -> StepInput:
    return StepInput(
        context={
            "diagnosis_kind": "module_fix",
            "target_file_path": target,
            "module_statement": stmt,
            "file_content": _PEP621,
        },
        params={},
        meta=FlowMeta(flow_name="file_ops", step_id="check_module_fix"),
        effects=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target",
    [
        "pyproject.toml",
        "config.json",
        "world.yaml",
        "settings.yml",
        "setup.cfg",
        "tox.ini",
        "uv.lock",
        "README.md",
    ],
)
async def test_a_declarative_config_never_reaches_the_frame_editor(target):
    out = await action_check_module_fix(_si(target, 'pytest = "^7.4"'))
    assert out.result["is_module_fix"] is False
    assert "declarative config" in out.observations


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["main.py", "run.sh", "Dockerfile"])
async def test_code_and_shell_still_take_the_frame_path(target):
    """Shell/Dockerfile are deliberately NOT config: a shebang, `source` or
    `set -e` IS a frame line, which is what module_fix was extended for."""
    out = await action_check_module_fix(_si(target, "import os"))
    assert "declarative config" not in out.observations


def test_a_stray_top_level_key_is_rejected_even_though_it_parses():
    """The exact bytes that shipped: valid TOML, meaningless as a manifest."""
    broken = _PEP621 + '\npytest = "^7.4"\n'
    err = scaffold_parse_error("pyproject.toml", broken, _PEP621)
    assert err is not None
    # TOML folds a trailing key into the LAST OPEN TABLE, so this does NOT
    # become a top-level key — it becomes an extras group "pytest" whose
    # value is a string. My first version of this check looked at the root
    # and missed it; the bytes below are the ones that actually shipped.
    assert "optional-dependencies" in err and "pytest" in err


def test_the_same_stray_key_is_caught_when_build_system_is_last():
    """The landing table depends on file order, so both placements must be
    covered — the first version of this check caught neither."""
    reordered = """[project]
name = "x"

[project.optional-dependencies]
dev = ["ruff"]

[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"
"""
    err = scaffold_parse_error(
        "pyproject.toml", reordered + '\npytest = "^7.4"\n', reordered
    )
    assert err is not None
    assert "build-system" in err and "pytest" in err


def test_a_poetry_pep621_hybrid_is_rejected():
    hybrid = _PEP621 + '\n[tool.poetry.dependencies]\npytest = "^7.4"\n'
    err = scaffold_parse_error("pyproject.toml", hybrid, _PEP621)
    assert err is not None
    assert "poetry" in err.lower()


def test_a_correct_manifest_still_writes():
    good = _PEP621.replace(
        'dependencies = ["PyYAML>=6.0"]',
        'dependencies = ["PyYAML>=6.0", "pytest>=7.4"]',
    )
    assert scaffold_parse_error("pyproject.toml", good, _PEP621) is None


def test_an_already_incoherent_manifest_does_not_block_a_repair():
    """Same stand-down the parse floor uses: if the file on disk is already
    broken, a write that is merely no worse must not be blocked."""
    broken = _PEP621 + '\npytest = "^7.4"\n'
    assert scaffold_parse_error("pyproject.toml", broken, broken) is None


def test_other_toml_files_are_untouched_by_the_coherence_check():
    assert scaffold_parse_error("ruff.toml", "line-length = 100\n", None) is None


# ── shape is not the bar either ───────────────────────────────────────
#
# LIVE, 2026-08-10, on the resumed run. The check above told the model only
# that the value had to be a LIST, and that sentence went to it as the repair
# brief. It complied exactly:  pytest = "^7.4"  ->  pytest = ["^7.4"]
# — a list, which passed this check, and which uv still refuses:
#     configuration error: `project.optional-dependencies.pytest[0]`
#     must be pep508.  GIVEN VALUE: "^7.4"
# A necessary condition stated as if it were sufficient is an instruction to
# do the minimum.


def test_a_well_shaped_group_of_non_requirements_is_rejected():
    """The bytes the model actually wrote when told 'must be a LIST'."""
    listed = _PEP621 + '\npytest = ["^7.4"]\n'
    err = scaffold_parse_error("pyproject.toml", listed, _PEP621)
    assert err is not None, "shape-only checking accepted this and uv did not"
    assert "PEP 508" in err and '"^7.4"' in err


def test_the_message_names_the_whole_rule_not_just_the_shape():
    """Regression on the BRIEF, not just the check: a model that complies
    literally with this sentence must end up with a working manifest."""
    from agent.actions.file_ops_actions import _pyproject_coherence_error

    err = _pyproject_coherence_error("pyproject.toml", _PEP621 + '\npytest = "^7.4"\n')
    assert err and "PEP 508" in err  # not merely "must be a list"
    assert '"pytest>=7.4"' in err  # an example that IS the repair
    assert "DELETE the pytest group" in err  # what to do with the mangled one
    # and the literal-compliance escape is closed off by name
    assert "do not merely wrap the version in a list" in err


def test_the_suggested_requirement_is_itself_valid_pep508():
    """The message hands the model a string to copy. If that string were not a
    valid requirement the brief would be teaching the next defect."""
    from packaging.requirements import Requirement

    from agent.actions.file_ops_actions import _suggest_req

    for name, ver in [("pytest", "^7.4"), ("ruff", "~=0.4.0"), ("x", "1.0")]:
        Requirement(_suggest_req(name, ver).strip('"'))
    assert _suggest_req("pytest", "*") == '"pytest"'  # unparseable → bare name
    Requirement(_suggest_req("pytest", "*").strip('"'))


def test_bad_requirements_in_the_main_dependency_list_are_rejected():
    bad = _PEP621.replace(
        'dependencies = ["PyYAML>=6.0"]', 'dependencies = ["PyYAML ^6.0"]'
    )
    err = scaffold_parse_error("pyproject.toml", bad, None)
    assert err is not None and "PEP 508" in err


def test_real_requirement_syntax_is_accepted():
    from agent.actions.file_ops_actions import _pyproject_coherence_error

    ok = _PEP621.replace(
        'dependencies = ["PyYAML>=6.0"]',
        'dependencies = ["PyYAML>=6.0", "requests[security]>=2,<3", "tomli; '
        "python_version < '3.11'\"]",
    )
    assert _pyproject_coherence_error("pyproject.toml", ok) is None


def test_the_defect_message_names_the_file_exactly_once():
    """It shipped as "pyproject.toml: pyproject.toml optional-dependencies…"
    because the gate added a prefix the message already carried."""
    from agent.actions.file_ops_actions import _pyproject_coherence_error

    for content in (
        _PEP621 + '\npytest = "^7.4"\n',
        _PEP621 + '\npytest = ["^7.4"]\n',
        _PEP621 + '\n[tool.poetry.dependencies]\npytest = "^7.4"\n',
    ):
        err = _pyproject_coherence_error("pyproject.toml", content)
        assert err and err.count("pyproject.toml") == 1, err


# ══════════════════════════════════════════════════════════════════════
# Floor 2: a file edit goes to the flow that can edit files
# ══════════════════════════════════════════════════════════════════════


def _diag(**over) -> dict:
    d = {
        "recommended_flow": "project_ops",
        "summary": "tests/ import pytest but pyproject.toml does not declare it",
        "target_file": "pyproject.toml",
        "change_spec": "Add pytest to the project's declared dependencies.",
        "diagnosis_kind": "module_fix",
        "module_statement": 'pytest = "^7.4"',
    }
    d.update(over)
    return d


@pytest.mark.parametrize(
    "target", ["pyproject.toml", "package.json", "world.yaml", "setup.cfg", "Pipfile"]
)
def test_a_named_manifest_routes_to_the_flow_that_can_write_it(target):
    from agent.actions.mission_actions import _fileops_dispatch_from_quality_diagnosis

    cfg = _fileops_dispatch_from_quality_diagnosis(
        _diag(target_file=target), goal_id="g1", goal_description="undeclared pytest"
    )
    assert cfg["flow"] == "file_ops", "project_ops cannot edit an existing file"
    assert cfg["target_file_path"] == target
    assert cfg["change_spec"]


@pytest.mark.parametrize("recommended", ["project_ops", "file_ops"])
def test_the_manifest_route_withholds_the_frame_editors_vocabulary(recommended):
    """diagnosis_kind/module_statement are what produced `pytest = "^7.4"`.
    The floor above stops the splice; this stops the suggestion reaching a
    flow that has no use for it — whichever flow the model named. On the live
    run it named both within four minutes for the same file."""
    from agent.actions.mission_actions import _fileops_dispatch_from_quality_diagnosis

    cfg = _fileops_dispatch_from_quality_diagnosis(
        _diag(recommended_flow=recommended), goal_id="g1"
    )
    assert cfg["flow"] == "file_ops"
    assert "module_statement" not in cfg
    assert "diagnosis_kind" not in cfg
    assert "schema" in cfg["flow_directive"] or "format" in cfg["flow_directive"]


def test_a_fileless_environment_finding_still_goes_to_project_ops():
    """Install/tooling/detect is project_ops' actual job — unchanged."""
    from agent.actions.mission_actions import _fileops_dispatch_from_quality_diagnosis

    cfg = _fileops_dispatch_from_quality_diagnosis(
        _diag(target_file="", summary="ruff is not installed"), goal_id="g1"
    )
    assert cfg["flow"] == "project_ops"
    assert cfg["target_file_path"] == ""


def test_a_code_target_is_unaffected_by_the_manifest_route():
    from agent.actions.mission_actions import _fileops_dispatch_from_quality_diagnosis

    cfg = _fileops_dispatch_from_quality_diagnosis(
        _diag(target_file="game.py", recommended_flow="file_ops"), goal_id="g1"
    )
    assert cfg["flow"] == "file_ops"
    assert cfg["module_statement"] == 'pytest = "^7.4"'  # code keeps the frame path


# ══════════════════════════════════════════════════════════════════════
# Floor 3: success without effect is not success
# ══════════════════════════════════════════════════════════════════════
#
# The live-lock. action_quality_sweep_next branched on file_ops and
# diagnose_issue only; a project_ops report matched neither, fell through to
# the "fresh goal" default, and re-diagnosed — forever, with failed_attempts
# empty the whole time, so the reopen ceiling, the attempt ceiling and the
# harvester were all blind. 28 cycles, 6 no-op successes, 0 recorded attempts.


def _quality_goal(reports):
    from agent.persistence.models import GoalRecord

    return GoalRecord(
        description="Quality gate failed: undeclared dependencies — pytest",
        type="quality",
        status="incomplete",
        origin="quality_gate",
        reports=reports,
    )


async def _sweep(goal):
    from agent.actions.mission_actions import action_quality_sweep_next
    from agent.effects.mock import MockEffects
    from agent.persistence.models import MissionConfig, MissionState

    m = MissionState(
        objective="t",
        status="active",
        goals=[goal],
        config=MissionConfig(working_directory="/tmp/x"),
    )
    return await action_quality_sweep_next(
        StepInput(
            context={"mission": m},
            params={},
            meta=FlowMeta(flow_name="mission_control", step_id="quality_sweep_next"),
            effects=MockEffects(),
        )
    )


@pytest.mark.asyncio
async def test_project_ops_changing_nothing_records_a_failed_attempt():
    from agent.persistence.models import DirectiveReport

    goal = _quality_goal(
        [
            DirectiveReport(
                flow="project_ops",
                status="success",
                summary="project_ops completed with status: success",
                files_affected=[],
            )
        ]
    )
    await _sweep(goal)
    assert len(goal.failed_attempts) == 1, "no-op success used to record nothing"
    assert "changed no files" in goal.failed_attempts[0].reason
    assert goal.status == "complete", "the gate re-reports if it is not really fixed"


@pytest.mark.asyncio
async def test_project_ops_that_did_change_something_also_records_the_attempt():
    """Same as the file_ops route: 'the commands exited 0' is not 'the goal is
    fixed'. The record is discarded with the goal when the fix holds."""
    from agent.persistence.models import DirectiveReport

    goal = _quality_goal(
        [
            DirectiveReport(
                flow="project_ops",
                status="success",
                summary="wrote setup.sh",
                files_affected=["setup.sh"],
            )
        ]
    )
    out = await _sweep(goal)
    assert len(goal.failed_attempts) == 1
    assert "changed no files" not in goal.failed_attempts[0].reason
    assert goal.status == "complete"
    assert not out.result.get("needs_fix")


@pytest.mark.asyncio
async def test_a_project_ops_report_never_falls_through_to_re_diagnosis():
    """The live-lock itself: the old default re-diagnosed, so the pair
    alternated with nothing accumulating anywhere."""
    from agent.persistence.models import DirectiveReport

    goal = _quality_goal(
        [DirectiveReport(flow="project_ops", status="success", summary="s")]
    )
    out = await _sweep(goal)
    assert not out.result.get("needs_fix"), "re-dispatching here is the spin"


# ══════════════════════════════════════════════════════════════════════
# Floor 4: the gate checks the manifest, not just an LLM's reading of it
# ══════════════════════════════════════════════════════════════════════
#
# The write floor STANDS DOWN on an already-incoherent file, deliberately, so a
# broken manifest never becomes unfixable. That leaves a false-success path: a
# repair that adds the right line without removing the wrong one is accepted by
# the floor, satisfies the artifact's own `tomllib.load` syntax check, and
# contains the substring the dep-coverage LLM is looking for. Nothing in the
# loop runs a packaging tool, so the mission would complete over a manifest
# `uv` cannot read.

_BROKEN = _PEP621 + '\npytest = "^7.4"\n'


async def _dep_parse(defects, llm='{"missing_dependencies": []}'):
    from agent.actions.pipeline_actions import action_parse_dep_check_result

    return await action_parse_dep_check_result(
        StepInput(
            context={"inference_response": llm, "dep_manifest_defects": defects},
            params={},
            meta=FlowMeta(flow_name="quality_gate", step_id="parse_dep_result"),
            effects=None,
        )
    )


@pytest.mark.asyncio
async def test_an_incoherent_manifest_fails_the_gate_whatever_the_llm_says():
    """`pytest = "^7.4"` IS the string the coverage prompt hunts for, so the
    read verdict is 'covered'. The deterministic verdict outranks it."""
    err = scaffold_parse_error("pyproject.toml", _BROKEN, _PEP621)
    assert err, "precondition: the coherence checker sees this file"

    out = await _dep_parse([f"pyproject.toml: {err}"])
    assert out.result["deps_ok"] is False
    reason = out.context_updates["gate_failure_reason"]
    assert "declaration set" in reason and "optional-dependencies" in reason


@pytest.mark.asyncio
async def test_the_defect_veto_survives_an_unparseable_llm_answer():
    """The 'could not parse — assuming OK' fail-open is the other way a broken
    manifest reached a passing gate. The veto is checked ahead of it."""
    out = await _dep_parse(["pyproject.toml: bad"], llm="not json at all")
    assert out.result["deps_ok"] is False


@pytest.mark.asyncio
async def test_a_coherent_manifest_is_unaffected():
    assert (await _dep_parse([])).result["deps_ok"] is True
    assert (await _dep_parse(None)).result["deps_ok"] is True
    # and a real missing dependency still fails the way it always did
    out = await _dep_parse([], llm='{"missing_dependencies": ["pyyaml"]}')
    assert out.result["deps_ok"] is False
    assert "undeclared dependencies" in out.context_updates["gate_failure_reason"]


@pytest.mark.asyncio
async def test_the_repair_that_only_adds_is_still_caught():
    """THE false-success path, end to end. Adding pytest to [project]
    dependencies without removing the stray key satisfies every other check."""
    from agent.actions.file_ops_actions import _pyproject_coherence_error
    from agent.data_ops import DataOp, Fmt, patch_text

    half = patch_text(
        _BROKEN,
        Fmt.TOML,
        [DataOp(op="add", path="/project/dependencies/-", value="pytest>=7.4")],
    )
    assert half.ok
    assert (
        scaffold_parse_error("pyproject.toml", half.text, _BROKEN) is None
    )  # accepted
    out = await _dep_parse(
        [f"x: {_pyproject_coherence_error('pyproject.toml', half.text)}"]
    )
    assert out.result["deps_ok"] is False, "a half-repair must not pass the gate"

    # The WHOLE repair passes.
    whole = patch_text(
        _BROKEN,
        Fmt.TOML,
        [
            DataOp(op="remove", path="/project/optional-dependencies/pytest"),
            DataOp(op="add", path="/project/dependencies/-", value="pytest>=7.4"),
        ],
    )
    assert whole.ok
    assert _pyproject_coherence_error("pyproject.toml", whole.text) is None
    assert (await _dep_parse([])).result["deps_ok"] is True


# The floor from its first end: the gatherer (quality_gate's gather_dep_info)
# reads the manifest from the project and publishes its defects; the parse step
# above only consumes them. An LLM answer of "covered" rides along to show it
# cannot overrule the gatherer's verdict.
_GATHERED = {
    "broken at the root": ("pyproject.toml", _BROKEN, False),
    "broken in a subdirectory": ("app/pyproject.toml", _BROKEN, False),
    "coherent": ("pyproject.toml", _PEP621, True),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_GATHERED))
async def test_the_gatherer_reads_the_manifest_the_gate_vetoes_on(case):
    from agent.actions.pipeline_actions import action_check_dependency_coverage
    from agent.effects.mock import MockEffects

    path, manifest, deps_ok = _GATHERED[case]
    fx = MockEffects(files={path: manifest, "game.py": "import yaml\n"})
    gathered = await action_check_dependency_coverage(
        StepInput(
            context={"project_manifest": {path: "", "game.py": ""}},
            params={},
            meta=FlowMeta(flow_name="quality_gate", step_id="gather_dep_info"),
            effects=fx,
        )
    )
    assert gathered.result["dep_check_skipped"] is False
    out = await _dep_parse(gathered.context_updates["dep_manifest_defects"])
    assert out.result["deps_ok"] is deps_ok


# The neighbour on the authoring side (project_ops check_declared_deps): an
# import the manifest does not mention is declared, not merely noted, because
# the install step derives its command from the manifest (2026-08-14: an arm
# imported `yaml` with no dependencies block, the note said so, nothing read
# it, and the model moved the import between files for nine cycles).
_NO_DEPENDENCIES = '[project]\nname = "text-adventure"\n'
_DECLARED = {
    "an undeclared import is declared": (
        _NO_DEPENDENCIES,
        ["yaml"],
        '[project]\ndependencies = [\n    "PyYAML",\n]\nname = "text-adventure"\n',
    ),
    "a declared import is left alone": (_PEP621, [], _PEP621),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_DECLARED))
async def test_the_dependency_claim_is_checked_against_the_imports(case):
    from agent.actions.pipeline_actions import action_check_declared_dependencies
    from agent.effects.mock import MockEffects

    manifest, undeclared, written = _DECLARED[case]
    fx = MockEffects(
        files={
            "pyproject.toml": manifest,
            "game.py": "import os\nimport yaml\n\nimport rooms\n",
            "rooms.py": "ROOMS = {}\n",
        }
    )
    out = await action_check_declared_dependencies(
        StepInput(
            context={
                "project_manifest": {
                    "pyproject.toml": "",
                    "game.py": "",
                    "rooms.py": "",
                }
            },
            params={},
            meta=FlowMeta(flow_name="project_ops", step_id="check_declared_deps"),
            effects=fx,
        )
    )
    assert out.context_updates["undeclared_dependencies"] == undeclared
    assert (await fx.read_file("pyproject.toml")).content == written


# ── every defect, not merely the first ────────────────────────────────
#
# The artifact carried two at once — a non-PEP-508 extras entry AND a
# [tool.poetry] table — against a reopen ceiling of 3. Naming one defect
# invites a fix for one defect, and the gate re-reports the leftover as new.

_TWO_DEFECTS = (
    _PEP621 + '\npytest = ["^7.4"]\n\n[tool.poetry.dependencies]\npytest = "^7.4"\n'
)


def test_all_defects_are_reported_together():
    from agent.actions.file_ops_actions import _pyproject_defects

    ds = _pyproject_defects("pyproject.toml", _TWO_DEFECTS)
    assert len(ds) == 2, ds
    joined = " ".join(ds)
    assert "PEP 508" in joined and "tool.poetry" in joined


def test_the_write_floor_still_takes_the_first_defect():
    """One reason is enough to refuse a write; the gate is the one that needs
    the full list."""
    from agent.actions.file_ops_actions import _pyproject_coherence_error

    err = _pyproject_coherence_error("pyproject.toml", _TWO_DEFECTS)
    assert err and err == _pyproject_defects_first(_TWO_DEFECTS)


def _pyproject_defects_first(content: str) -> str:
    from agent.actions.file_ops_actions import _pyproject_defects

    return _pyproject_defects("pyproject.toml", content)[0]


def test_a_clean_manifest_reports_nothing():
    from agent.actions.file_ops_actions import _pyproject_defects

    good = _PEP621.replace(
        'dependencies = ["PyYAML>=6.0"]',
        'dependencies = ["PyYAML>=6.0", "pytest>=7.4"]',
    )
    assert _pyproject_defects("pyproject.toml", good) == []


@pytest.mark.asyncio
async def test_the_gate_reason_names_every_defect():
    from agent.actions.file_ops_actions import _pyproject_defects

    ds = _pyproject_defects("pyproject.toml", _TWO_DEFECTS)
    out = await _dep_parse(ds)
    reason = out.context_updates["gate_failure_reason"]
    assert "(2 defect(s))" in reason
    assert "(1)" in reason and "(2)" in reason
    assert "tool.poetry" in reason, "the second defect must survive into the brief"

    # and into the goal the harvester files from it, whose description IS the
    # diagnosis brief (200, then 900 characters once cut the second defect).
    from agent.actions.mission_actions import action_harvest_quality_findings
    from agent.effects.mock import MockEffects
    from agent.persistence.models import MissionConfig, MissionState

    m = MissionState(
        objective="t", status="active", config=MissionConfig(working_directory="/x")
    )
    await action_harvest_quality_findings(
        StepInput(
            context={"mission": m, "gate_failure_reason": reason},
            params={},
            meta=FlowMeta(flow_name="mission_control", step_id="harvest"),
            effects=MockEffects(mission=m),
        )
    )
    (goal,) = [g for g in m.goals if g.origin == "quality_gate"]
    assert all(d in goal.description for d in ds), goal.description
