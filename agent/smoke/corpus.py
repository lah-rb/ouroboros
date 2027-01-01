"""The made-up corpus the smoke runs on: a few papers on how fast lichens grow,
each at another stage of the intake, and the missions that work on it."""

from __future__ import annotations

import json
from typing import Any

from agent.persistence.models import (
    AspectSpec,
    GoalRecord,
    MissionConfig,
    MissionState,
    ResearchPlanState,
)
from agent.smoke.project import state

ASPECT = "lichen growth"
DOC = (
    "# Lichens on slate\n\n"
    "Lichen growth on slate was 0.5 mm per year over 12 years, measured on the "
    "same 40 stones each spring.\n\n"
    "| stone | growth (mm) |\n|---|---|\n| slate | 0.5 |\n| marble | 0.9 |\n"
)
ABSTRACT = "We measure lichen growth on slate and on marble over twelve years."

_CHARTERS = f"""\
schema: charters/v1
mission: lichens
milestones:
  accepted_total: 1
  per_charter_min: 1
corpus: |
  Papers on how fast lichens grow.
shared_rules: |
  Judge the paper you have read.
transfer_definition: |
  A transfer paper teaches a method that carries over.
charters:
  - id: growth
    aspect: {ASPECT}
    title: Lichen growth
    data_bar: measured
    scope: Measured growth on stone.
    transfer: Growth measured on bark.
    out: Species lists alone.
"""


def _paper(key: str, **more: Any) -> dict:
    return {
        "paper_key": key,
        "title": f"Lichens on slate, part {key[-1]}",
        "doi": f"10.1000/{key}",
        "abstract": ABSTRACT,
        "year": 2020,
        "license": "cc-by",
        "source_aspects": [ASPECT],
        **more,
    }


_TAG = {"aspect": ASPECT, "relevance": "exact", "justification": ABSTRACT[:40]}
#: One whose reason the abstract does not hold, so a judge is asked.
_LOOSE = {**_TAG, "justification": "Something about moss in general."}
_HELD = {
    "status": "cataloged",
    "access_status": "oa_pdf",
    "tags": [_TAG],
}
_READ = {"extraction_status": "extracted", "figure_count": 0}


def _bank(*papers: dict) -> dict[str, str]:
    from agent.databank import DATABANK_PATH, EXTRACTION_OWNED_FIELDS, EXTRACTION_PATH

    kept = {DATABANK_PATH: "", EXTRACTION_PATH: ""}
    files = {}
    for paper in papers:
        key = {"paper_key": paper["paper_key"]}
        own = {k: v for k, v in paper.items() if k in EXTRACTION_OWNED_FIELDS}
        rest = {k: v for k, v in paper.items() if k not in own}
        kept[DATABANK_PATH] += json.dumps({**key, **rest}) + "\n"
        if len(own) > 1:
            kept[EXTRACTION_PATH] += json.dumps(own) + "\n"
        for field, text in (("md_path", DOC), ("pdf_path", "%PDF-1.4 lichens")):
            if paper.get(field):
                files[paper[field]] = text
    return {**kept, **files, ".agent/charters.yaml": _CHARTERS}


def _read(key: str, **more: Any) -> dict:
    return _paper(key, **_HELD, **_READ, md_path=f"databank/markdown/{key}.md", **more)


def _corpus_mission(flow_set: str, goals: tuple = (), **more: Any) -> MissionState:
    return MissionState(
        id="lichens",
        objective="Collect what is measured of how fast lichens grow.",
        config=MissionConfig(working_directory=".", flow_set=flow_set),
        goals=list(goals),
        **more,
    )


def _plan() -> ResearchPlanState:
    aspect = AspectSpec(
        name=ASPECT,
        description="Measured growth",
        seed_queries=["lichen growth rate slate"],
        coverage_target=2,
    )
    return ResearchPlanState(aspects=[aspect])


@state(files=_bank())
def corpus_unplanned() -> MissionState:
    return _corpus_mission("scraper_v3")


@state(
    files=_bank(
        _paper("lichen1", status="candidate", oa_url="https://oa.example/1.pdf"),
        _paper("lichen2", status="needs_retag"),
        _read("lichen3"),
    )
)
def corpus_growing() -> MissionState:
    return _corpus_mission("scraper_v3", (_sought(),), research_plan=_plan())


_DONE = {"review_status": "accepted", "pack_status": "packed"}


def _sought() -> GoalRecord:
    return GoalRecord(description=f"Find {ASPECT}", type="discovery")


@state(files=_bank(_read("lichen3", **_DONE), _read("lichen8", **_DONE)))
def corpus_grown() -> MissionState:
    return _corpus_mission("scraper_v3", (_sought(),), research_plan=_plan())


@state(
    files=_bank(
        {**_read("lichen3", **_DONE), "tags": [_LOOSE]},
        {**_read("lichen8", **_DONE), "tags": [_LOOSE]},
    )
)
def corpus_doubted() -> MissionState:
    return _corpus_mission("scraper_v3", (_sought(),), research_plan=_plan())


@state(
    files=_bank(
        _paper("lichen4", **_HELD, pdf_path="databank/pdfs/lichen4.pdf"),
        _paper("lichen5", **_HELD, pdf_path="databank/pdfs/lichen5.pdf"),
    )
)
def corpus_unread() -> MissionState:
    return _corpus_mission("extractor")


@state(
    files=_bank(
        _read("lichen3"),
        {**_read("lichen6"), "figure_count": 2},
        _read("lichen7", review_status="accepted"),
    )
)
def corpus_unjudged() -> MissionState:
    return _corpus_mission("curator")


@state(files=_bank(_read("lichen3")))
def corpus_late_paper() -> MissionState:
    """Both goals were met before this paper came."""
    from agent.actions import curation_actions as curation

    done = [
        GoalRecord(description=d, type=t, status="complete", finding_signature=s)
        for d, t, s in (
            ("Read the figures", "fig_review", curation.FIG_GOAL_SIGNATURE),
            ("Review the papers", "curate", curation.CURATE_GOAL_SIGNATURE),
        )
    ]
    return _corpus_mission("curator", tuple(done))


@state(
    files=_bank(_paper("lichen4", **_HELD, pdf_path="databank/pdfs/lichen4.pdf")),
)
def corpus_late_pdf() -> MissionState:
    from agent.actions.extraction_actions import CORPUS_GOAL_SIGNATURE

    done = GoalRecord(
        description="Extract every paper",
        type="pdf_extract",
        status="complete",
        finding_signature=CORPUS_GOAL_SIGNATURE,
    )
    return _corpus_mission("extractor", (done,))


#: A spec of two cells for the template bank.
SPEC = {
    "version": 1,
    "kinds": {
        "growth": {
            "describe": "species -> growth a year",
            "slots": {
                "species": {
                    "type": "entity",
                    "describe": "the lichen's name",
                    "example": "Map lichen",
                },
                "growth": {
                    "type": "number-list",
                    "describe": "millimetres a year",
                    "example": "0.5 mm",
                },
            },
            "subject_slots": ["species"],
            "answer_slots": {"forward": ["growth"], "backward": ["species"]},
            "sample_fills": [{"species": "Map lichen", "growth": "0.5 mm"}],
            "families": {
                "report": {
                    "brief": "a measurement told",
                    "directions": ["forward"],
                    "forms": ["statement"],
                    "target": 1,
                }
            },
        }
    },
    "forbidden_signatures": {"growth": []},
    "forbidden_openings": {"growth": []},
    "known_entities": ["map lichen"],
}


@state(files={"spec/spec.json": json.dumps(SPEC)})
def template_bank() -> MissionState:
    return _corpus_mission("synth")


@state(files={"stones.csv": "stone,growth\nslate,0.5\n"})
def chore() -> MissionState:
    mission = _corpus_mission("ops")
    mission.objective = "Write the mean growth of stones.csv to mean.txt."
    return mission


@state(files={"flip.py": "def flip(row): return row[::-1]\n"})
def chore_by_example() -> MissionState:
    """A chore whose rule is given by examples, and its checks."""
    from agent.persistence.models import TaskState

    task = GoalRecord(description="Write flip.py", type="task_exec")
    mission = _corpus_mission("ops", (task,))
    mission.objective = (
        "Write the function flip(row) in flip.py. Example: [1, 2] -> [2, 1]."
    )
    checks = [{"command": "test -s flip.py", "description": "flip.py is there"}]
    mission.task_definition = TaskState(
        completion_criteria=checks, completion_criteria_grounded=True
    )
    return mission


@state()
def unrouted() -> MissionState:
    return _corpus_mission("auto")
