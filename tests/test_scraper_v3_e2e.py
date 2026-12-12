"""Flat scraper (scraper_v3) end to end under mock effects: bootstrap, lanes,
supervision.

One mission with a fleet block (a discover and a catalog lane on the network
host) and an active charter file (one charter, at least one accepted paper)
runs with canned inference and HTTP:

  1. bootstrap -- research_control_v3 plans once (plan_research) and the run's
     cycle budget parks it;
  2. supervision -- the controller syncs one milestone goal per charter,
     measures it (0 accepted), sets the intake lanes, and yields to the lanes;
  3. lanes -- the pool a pooled mission gets (lifecycle.worker_pool_for) runs
     one unit of each lane: discover searches for the charter's aspect (both
     APIs find the same paper, DOI dedup, booked in the discovery state), then
     catalog acquires its OA PDF and tags it exact;
  4. supervision again -- the paper is cataloged and owed downstream.

What v3 does differently from the v1 test this replaces (research_control
driving discover -> catalog -> gate to a COMPLETED mission), asserted here as
v3's behaviour:
  * the controller dispatches no discovery or catalog work: the lanes do, and
    the test steps them one unit each instead of letting their timers run;
  * the goals are milestones over the ACCEPTED corpus (curation's verdict), not
    discovery/extraction goals over tagged candidates, so a cataloged, tagged
    paper does not meet them;
  * the research gate is admitted only once every milestone is met and nothing
    is owed downstream, so the mission does not complete: it stays active with
    the milestone open and the paper owed to OCR, and parks at the run budget
    (no databank/links.json, which only the gate writes).
"""

from __future__ import annotations

import asyncio
import json
import os

import pytest

from agent.actions import scholarly_actions
from agent.databank import read_databank
from agent.effects.mock import MockEffects
from agent.effects.protocol import HttpResult
from agent.loop import run_agent
from agent.persistence.models import MissionConfig, MissionState
from tests.conftest import REPO_ROOT

_ASPECT = "gb segregation"

_CHARTERS = f"""\
schema: charters/v1
mission: hea-e2e
milestones:
  accepted_total: 1
  per_charter_min: 1
corpus: |
  Papers on grain boundary segregation in high entropy alloys.
shared_rules: |
  Judge the paper you have read.
transfer_definition: |
  A transfer paper teaches a method that carries over.
charters:
  - id: gbs
    aspect: {_ASPECT}
    title: Grain boundary segregation
    data_bar: measured
    scope: Measured segregation at grain boundaries in HEAs.
    transfer: Segregation measured in other alloys.
    out: Bulk properties alone.
"""

_FLEET = {
    "hosts": {"network": {}},
    "lanes": {"discover": {"network": 1}, "catalog": {"network": 1}},
}

_PLAN_JSON = json.dumps(
    {
        "aspects": [
            {
                "name": _ASPECT,
                "description": "Grain boundary segregation in HEAs",
                "seed_queries": ["grain boundary segregation high entropy alloy"],
                "coverage_target": 1,
            }
        ],
        "notes": "single-aspect smoke",
    }
)

_QUERIES_JSON = json.dumps(["gb segregation CoCrFeNi"])

_PAPER_ABSTRACT = (
    "We study grain boundary segregation in a CoCrFeNi high entropy alloy."
)

_KEY = "doi_10.1000_hea.1"

_TAGS_JSON = json.dumps(
    {
        _KEY: [
            {
                "aspect": _ASPECT,
                "relevance": "exact",
                "justification": (
                    "we study grain boundary segregation in a CoCrFeNi "
                    "high entropy alloy"
                ),
            }
        ]
    }
)

_S2_HIT = {
    "paperId": "s2abc",
    "title": "GB segregation in CoCrFeNi",
    "abstract": _PAPER_ABSTRACT,
    "year": 2024,
    "venue": "Acta Mat",
    "authors": [{"name": "A. Smith"}],
    "externalIds": {"DOI": "10.1000/hea.1"},
    "openAccessPdf": {"url": "https://oa.org/hea1.pdf"},
}

_OPENALEX_HIT = {
    "id": "https://openalex.org/W1",
    "doi": "https://doi.org/10.1000/hea.1",
    "title": "GB segregation in CoCrFeNi",
    "abstract_inverted_index": None,
    "publication_year": 2024,
    "primary_location": {"source": {"display_name": "Acta Mat"}},
    "authorships": [],
    "best_oa_location": {"pdf_url": ""},
    "ids": {"openalex": "W1"},
}


def _effects(workdir: str) -> tuple[MissionState, MockEffects]:
    mission = MissionState(
        objective="Survey grain boundary segregation in high entropy alloys.",
        config=MissionConfig(
            working_directory=workdir, flow_set="scraper_v3", fleet=_FLEET
        ),
    )
    fx = MockEffects(
        mission=mission,
        files={".agent/charters.yaml": _CHARTERS},
        inference_responses=[
            f"```json\n{_PLAN_JSON}\n```",  # plan_research.design_plan
            f"```json\n{_QUERIES_JSON}\n```",  # discover_round.refine_queries
            f"```json\n{_TAGS_JSON}\n```",  # catalog_drain.tag_papers
        ],
        http_responses={
            "https://api.semanticscholar.org/graph/v1/paper/search": HttpResult(
                status=200, url="s2", json_data={"data": [_S2_HIT]}
            ),
            "https://api.semanticscholar.org/graph/v1/paper/": HttpResult(
                status=200, url="refs", json_data={"data": []}
            ),
            "https://api.openalex.org/works": HttpResult(
                status=200, url="oa", json_data={"results": [_OPENALEX_HIT]}
            ),
        },
    )
    # What LocalEffects carries for a pooled mission: the workspace the lanes'
    # state files live in, and the fleet block the pool reads its lanes from.
    fx.working_directory = workdir
    fx._fleet = mission.config.fleet
    return mission, fx


async def _controller_pass(fx, mission, caplog, **budget) -> list[str]:
    """One run of the controller until the run's budget parks it (a resume
    first: the previous pass left the mission paused). Returns what the loop
    and the runtime logged; a step that raised fails the test."""
    fx._state["mission"].status = "active"
    caplog.clear()
    with caplog.at_level("INFO", logger="agent"):
        with pytest.raises(RuntimeError, match="parked as paused"):
            await run_agent(
                mission_id=mission.id,
                effects=fx,
                flows_dir=str(REPO_ROOT / "flows"),
                prompts_dir=str(REPO_ROOT / "prompts"),
                entry_flow="research_control_v3",
                **budget,
            )
    logged = [r.getMessage() for r in caplog.records]
    assert not [m for m in logged if "aborted by exception" in m], logged
    return logged


_STAND_DOWN = (
    "Flow 'research_control_v3': step 'await_lanes' triggers tail call to "
    "'research_control_v3'"
)


async def _lane_units(fx, monkeypatch, names):
    """One unit of each named lane, in order, on the pool the mission gets;
    its timer loops are not started."""
    from agent.scheduler.lifecycle import worker_pool_for
    from agent.scheduler.worker_pool import WorkerPool

    monkeypatch.setattr(WorkerPool, "start", lambda self: None)
    async with worker_pool_for(fx, flows_dir=str(REPO_ROOT / "flows")) as pool:
        assert pool is not None
        lanes = {ln.name: ln for ln in pool.lanes}
        assert set(lanes) == {"discover", "catalog"}
        for name in names:
            assert await pool._one_unit(lanes[name], pool.state[name]), name
        return {n: s.units_done for n, s in pool.state.items()}


def test_a_v3_mission_plans_runs_its_lanes_and_supervises(
    tmp_path, monkeypatch, caplog
):
    from agent import intake_control
    from agent.actions import intake_actions

    workdir = str(tmp_path)
    mission, fx = _effects(workdir)

    async def _sleepless(_s):
        return None

    monkeypatch.setattr(scholarly_actions.asyncio, "sleep", _sleepless)
    monkeypatch.setattr(intake_actions, "_DISCOVER_CLAIMS", {})
    monkeypatch.setattr(intake_actions, "_CATALOG_CLAIMS", {})

    def milestones():
        goals = fx._state["mission"].goals
        return {g.finding_signature: g for g in goals if g.type == "milestone"}

    async def _run():
        # 1. bootstrap: plan once, then the cycle budget parks the mission
        logged = await _controller_pass(fx, mission, caplog, max_cycles=1)
        assert (
            "Tail call: 'research_control_v3' → 'plan_research' (delay=None)" in logged
        )
        plan = fx._state["mission"].research_plan
        assert [a.name for a in plan.aspects] == [_ASPECT]

        # 2. supervision: a goal per milestone, both short; the controller
        # yields to the lanes (not admitted to the gate)
        logged = await _controller_pass(fx, mission, caplog, max_wall_clock_s=0)
        assert _STAND_DOWN in logged
        assert set(milestones()) == {
            "milestone:accepted_total",
            "milestone:charter:gbs",
        }
        assert all(g.status != "complete" for g in milestones().values())

        # 3. the lanes: discover finds the paper, catalog acquires and tags it
        done = await _lane_units(fx, monkeypatch, ["discover", "catalog"])
        assert done == {"discover": 1, "catalog": 1}

        # 4. supervision again: cataloged and owed downstream, milestones still
        # short, so the controller yields again
        logged = await _controller_pass(fx, mission, caplog, max_wall_clock_s=0)
        assert _STAND_DOWN in logged

    asyncio.run(_run())

    saved = fx._state["mission"]
    assert saved.status == "paused"  # parked by the run budget, never completed
    assert all(g.status != "complete" for g in milestones().values())

    bank = asyncio.run(read_databank(fx))
    (rec,) = bank.values()
    assert rec["paper_key"] == _KEY
    assert rec["status"] == "cataloged"
    assert rec["access_status"] == "oa_pdf"
    assert rec["pdf_path"] in fx._files  # the mock download wrote it
    assert (rec["tags"][0]["aspect"], rec["tags"][0]["relevance"]) == (
        _ASPECT,
        "exact",
    )
    assert "databank/links.json" not in fx._files  # the gate never ran

    rounds = intake_control.discovery_state(workdir)["aspects"][_ASPECT]
    assert (rounds["rounds"], rounds["last_new"], rounds["dry"]) == (1, 1, 0)
    with open(os.path.join(workdir, intake_control.STATE_PATH)) as f:
        intake = json.load(f)
    assert intake["catalog_waiting"] == 0
    # Intake moved the lanes through fleet events the controller applied:
    # discovery stays open while the milestones are short, cataloguing closed
    # once nothing waited, recovery and citation mining opened at one each.
    assert intake["lanes"] == {"discover": 1, "catalog": 0, "recover": 1, "biblio": 1}
    assert saved.config.fleet["lanes"] == {
        "discover": {"network": 1},
        "catalog": {"network": 0},
        "recover": {"network": 1},
        "biblio": {"network": 1},
    }


def test_supervision_without_an_accepted_total_milestone(tmp_path, monkeypatch):
    """supervise_corpus formatted the accepted count with `:,` and crashed when the
    charter set no accepted_total milestone (milestones then report accepted=None);
    the controller looped on the error until the livelock guard parked it."""
    from agent import intake_control, milestones
    from agent.actions import intake_actions
    from agent.models import StepInput

    mission, fx = _effects(str(tmp_path))

    async def no_total(effects, mission, manage_intake=False):
        return {"all_met": False, "measures": [], "intake": None, "accepted": None}

    async def no_lanes(*a, **k):
        return None

    monkeypatch.setattr(milestones, "cycle", no_total)
    monkeypatch.setattr(intake_control, "cycle", no_lanes)
    out = asyncio.run(
        intake_actions.action_supervise_corpus(
            StepInput(effects=fx, context={"mission": mission}, inputs={})
        )
    )
    assert out.observations.startswith("supervise: milestones short;")
    assert out.result["milestones"] == {"all_met": False, "accepted": None}
