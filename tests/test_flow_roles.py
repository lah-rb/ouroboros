"""Flow roles: what a flow does for the mission is declared in its CUE `role`
(flows/shared/flow.cue), and every reader of goal reports, notes and history
commits asks the role instead of matching flow names.

The readers used to keep their own name lists, and the lists disagreed: the
revert walk counted file_ops's writers but not `create`, the structural
completion counted build_structure's reports but not the other batch
builders', and only two sites counted diagnose_batch as a diagnosis.
"""

from __future__ import annotations

import pytest

from agent.actions.mission_actions import _fix_round_parent
from agent.actions.reporting_actions import _maybe_complete_goal
from agent.flow_facts import flow_role
from agent.loader import load_compiled
from agent.paths import flows_dir
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from agent.projections import _recent_issues

ROLES = {
    "edit": {
        "file_ops",
        "create",
        "rewrite",
        "patch",
        "add_symbol",
        "patch_module",
        "data_patch",
    },
    "environment": {"project_ops"},
    "play_test": {"interact", "survey"},
    "diagnose": {"diagnose_issue", "diagnose_batch"},
    "build": {
        "build_structure",
        "build_structure_session",
        "build_contracts",
        "build_structure_contracted",
        "build_structure_integrated",
        "create_content_batch",
    },
}


def test_the_flows_declare_these_roles_and_no_other_flow_has_one():
    declared: dict[str, set[str]] = {}
    for name, flow in load_compiled(flows_dir()).items():
        if flow.role:
            declared.setdefault(flow.role, set()).add(name)
    assert declared == ROLES


@pytest.mark.parametrize("name", ["", "fix_target_resolution", "create_file"])
def test_a_name_that_is_no_compiled_flow_has_no_role(name):
    assert flow_role(name) == ""


def test_a_create_commit_is_part_of_the_fix_round():
    commits = [
        {"commit_sha": "c0", "parent_sha": "p0", "flow": "interact"},
        {"commit_sha": "c1", "parent_sha": "c0", "flow": "create"},
        {"commit_sha": "c2", "parent_sha": "c1", "flow": "patch"},
    ]
    for row in commits:
        row["workspace_changed"] = True
    assert _fix_round_parent(commits) == "c0"


@pytest.mark.parametrize("flow", sorted(ROLES["edit"] | ROLES["build"]))
def test_a_successful_writer_report_completes_its_structural_goal(flow):
    goal = GoalRecord(description="loads world", type="structural")
    goal.reports.append(DirectiveReport(flow=flow, status="success", summary=""))
    _maybe_complete_goal(goal)
    assert goal.status == "complete"


@pytest.mark.parametrize("flow", ["interact", "diagnose_issue", "project_ops"])
def test_a_report_from_a_flow_that_wrote_no_file_completes_nothing(flow):
    goal = GoalRecord(description="loads world", type="structural")
    goal.reports.append(DirectiveReport(flow=flow, status="success", summary=""))
    _maybe_complete_goal(goal)
    assert goal.status == "incomplete"


@pytest.mark.parametrize("flow", sorted(ROLES["diagnose"]))
def test_every_diagnosis_reads_as_one_in_the_recent_issues(flow):
    mission = MissionState(objective="x", config=MissionConfig(working_directory="/w"))
    goal = GoalRecord(description="the door opens", type="functional")
    goal.reports.append(DirectiveReport(flow=flow, status="failed", summary="no"))
    mission.goals.append(goal)
    assert _recent_issues(mission) == [
        "Diagnosis of 'the door opens' gave no conclusion: no"
    ]
