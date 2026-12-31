"""The 159 hand-off faults of the git history, matched to the plan's stages.

survey.tsv: the commit that repaired it; the survey's kind and its verdict on
a required input/output contract (Y outright, P partly, N not); whether the
value travelled outside a declared channel (X); the earliest stage of PLAN.md
that would have caught it, how far, and why. The stage was judged from the
commit messages, against the code as it stood before each repair: all 69 Y and
P cases and the 16 N cases marked X were read again; the other 74 N cases were
not and stay `none`."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STAGES = {
    "today": "the linter and the compile checks that exist now",
    "S0": "absences declared (branch fail-on-absence)",
    "S1a": "undeclared reads and outputs refused",
    "S1b": "declared outputs arrive, or say why not",
    "S2": "typed flow endings",
    "S3": "the mission table, checked by the linter",
    "S3b": "mission states and record invariants",
    "S4": "model calls declared",
    "S5": "read views",
    "S6": "writes as declared operations",
    "S7": "the databank and notes under the same rules",
    "none": "no stage",
}
FAR = ("outright", "partly", "")


@dataclass(frozen=True)
class Case:
    commit: str
    kind: str
    survey: str
    outside: str
    stage: str
    far: str
    why: str


def load() -> list[Case]:
    with Path(__file__).with_name("survey.tsv").open(encoding="utf-8") as f:
        return [Case(**row) for row in csv.DictReader(f, delimiter="\t")]


def by_stage(rows: list[Case]) -> dict[str, Counter]:
    return {s: Counter(r.far for r in rows if r.stage == s) for s in STAGES}
