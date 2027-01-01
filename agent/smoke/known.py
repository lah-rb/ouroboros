"""What the smoke finds and lets pass, each with what settles it."""

from __future__ import annotations

#: (flow, step) that end their flow with an exception no step states.
BREAKS: dict[tuple[str, str], str] = {
    ("curate_paper", "ingest_review"): (
        "no session opens: the action raises, and the loop books a failed cycle"
    ),
    ("research_gate", "coverage_check"): (
        "no mission: load_mission fails and its one rule goes on without it"
    ),
    ("interact", "evaluate_deterministic"): (
        "run_commands broke: interact goes on to judge an output there is none of"
    ),
    ("project_ops", "declare_artifacts"): (
        "prepare_context broke: the setup goes on without the file list it needs"
    ),
}
