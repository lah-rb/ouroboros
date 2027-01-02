"""The served checks of PLAN.md section 4 (dev/flow_contract), as lists of segments: its
six, and the two of the operator's rulings."""

from __future__ import annotations

from dataclasses import dataclass

TIER = "game_challenge_tier"


@dataclass(frozen=True)
class Segment:
    """One run of the real controller for a fixed time.

    It starts a fresh ``mission``, or from a stored run's state: the last one the
    controller had booked at least ``lead`` minutes before the flow ``before`` first ran.
    ``files_only`` takes the program of that state without its mission."""

    name: str
    why: str
    #: Its time when it has the server to itself; its clock stops it then.
    minutes: int
    mission: str = TIER
    before: str = ""
    lead: int = 0
    files_only: bool = False
    max_cycles: int | None = None
    #: How often it is stopped in the middle of a step and started again.
    stops: int = 0
    #: What it is expected to take when that is less than its clock; for the price.
    usual: int | None = None

    @property
    def expected_minutes(self) -> int:
        return self.usual or self.minutes

    @property
    def from_state(self) -> bool:
        return bool(self.before)


@dataclass(frozen=True)
class Check:
    number: int
    title: str
    #: The stages whose changed steps it is to reach.
    stages: tuple[str, ...]
    segments: tuple[Segment, ...]
    #: How many segments it wants to run at once, seats allowing.
    at_once: int
    note: str = ""


LADDER = (
    Segment("fresh", "design, build, set-up, the first play tests", 45),
    Segment(
        "repair", "diagnosis, repair and re-test", 45, before="diagnose_issue", lead=1
    ),
    Segment(
        "gate",
        "the quality gate, its harvest and the sweep after it",
        45,
        before="quality_gate",
        lead=5,
    ),
    Segment(
        "polish",
        "the consumer's round, its triage and the replan",
        45,
        before="polish_gate",
        lead=5,
    ),
    Segment(
        "escalation", "the escalation of a stuck goal", 20, before="escalate", lead=10
    ),
)

DESIGNS = tuple(
    Segment(
        f"design{n}",
        "a fresh design, held to the invariants",
        40,
        max_cycles=1,
        usual=18,
    )
    for n in range(1, 7)
)

INGEST = Segment(
    "ingest",
    "a program without a mission is taken in",
    15,
    before="quality_gate",
    lead=5,
    files_only=True,
)

CHECKS = {
    c.number: c
    for c in (
        Check(
            1,
            "the baseline, when S1a and the effort branch are in",
            ("S1a",),
            LADDER,
            5,
        ),
        Check(2, "after S2, for S1b, S1c and S2", ("S1b", "S2"), LADDER, 5),
        Check(
            3,
            "after S4, for S3, S3b and S4",
            ("S3b", "S4"),
            (*LADDER, *DESIGNS, INGEST),
            5,
        ),
        Check(4, "after S5, both merges", ("S5",), LADDER, 5),
        Check(
            5,
            "after S6",
            ("S6",),
            (
                Segment(
                    "whole",
                    "a mission from nothing into the polish phase, stopped twice",
                    440,
                    stops=2,
                ),
                Segment("ops", "the small operations mission", 20, mission="ops_demo"),
            ),
            1,
        ),
        Check(
            6,
            "after S7",
            ("S7",),
            (),
            1,
            "Not made of segments: it runs corpus lanes on a copy of a databank, and "
            "nothing of S7 is settled yet. This tool cannot run it.",
        ),
        # Between checks 2 and 3: the same segments, so check 2 is its baseline.
        Check(7, "after the rulings of 2027-01-01", ("rulings",), LADDER, 5),
        # The segments of the ladder that plan or come to a gate. Which of the two
        # later ones comes to a gate is the model's.
        Check(
            8,
            "after the second rulings of 2027-01-01",
            ("rulings2",),
            tuple(s for s in LADDER if s.name in ("fresh", "gate", "polish")),
            3,
        ),
    )
}
