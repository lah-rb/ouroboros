"""The one way code_core creates goals — creation-time contract enforcement.

Twelve creation sites, twelve field subsets, and every gap had a measured
cost on the qwen3.8 polish campaign: goals invisible to their own dedup
(no finding_signature), invisible to the sibling-constraint context (no
associated_files), and 8/15 polish goals closing on an LLM verdict alone.
The factory makes each consumer's implicit contract fail at CREATION time,
loudly, instead of at consumption time, silently.
"""

from __future__ import annotations

import pytest

from agent.goal_factory import (
    HARVEST_ORIGINS,
    KNOWN_ORIGINS,
    PASS_CRITERIA_KEY,
    functional_goal,
    pass_criteria_of,
    pass_description_rules,
    quality_goal,
    structural_goal,
)


def test_functional_defaults_match_the_consumer_contract():
    g = functional_goal(description="death warns before restarting", origin="design")
    assert g.type == "functional"
    assert g.status == "incomplete"
    assert g.origin == "design"
    # explicit, not None: every read site tests only for "deterministic",
    # so this is behaviour-identical — but nobody has to re-prove that.
    assert g.interaction_mode == "exploratory"


def test_deterministic_passes_through():
    g = functional_goal(
        description="Program starts cleanly and exits without errors",
        origin="design",
        interaction_mode="deterministic",
    )
    assert g.interaction_mode == "deterministic"


def test_quality_goals_carry_no_interaction_mode():
    g = quality_goal(
        description="prose is warm", origin="quality_gate", finding_signature="q:prose"
    )
    assert g.type == "quality"
    assert g.interaction_mode is None


def test_empty_description_refused():
    with pytest.raises(ValueError, match="description"):
        functional_goal(description="   ", origin="design")


def test_unknown_origin_refused():
    """More likely a typo than a new pipeline stage — new stages register
    in the factory, which doubles as the audit trail of goal creators."""
    with pytest.raises(ValueError, match="unknown goal origin"):
        functional_goal(description="x", origin="qality_gate", finding_signature="s")


@pytest.mark.parametrize("origin", sorted(HARVEST_ORIGINS - {"create_backfill"}))
def test_harvest_origins_require_a_signature(origin):
    """Idempotency, reopen, and the coverage-equivalence check all key on
    finding_signature — a harvest goal without one is invisible to its own
    dedup, which is how duplicates were minted."""
    with pytest.raises(ValueError, match="finding_signature"):
        functional_goal(description="x", origin=origin)


def test_design_origin_needs_no_signature():
    g = functional_goal(description="player can drop items", origin="design")
    assert g.finding_signature == ""


def test_structural_goals_must_name_their_deliverable():
    """The structural gate, the sibling-constraint context and fix-target
    resolution all key on associated_files."""
    with pytest.raises(ValueError, match="associated_files"):
        structural_goal(description="x", associated_files=[])
    g = structural_goal(description="Implement engine", associated_files=["engine.py"])
    assert g.associated_files == ["engine.py"]


def test_multiline_descriptions_survive_unnormalized():
    """The directive planner appends a Placement paragraph — internal
    whitespace is content, only the ends are stripped."""
    desc = "build the thing\n\nPlacement: near the gate"
    g = functional_goal(description=f"  {desc}  ", origin="directive")
    assert g.description == desc


def test_pass_criteria_are_kept_beside_the_headline():
    g = functional_goal(
        description="Player can flee from combat",
        origin="design",
        pass_criteria="  the monster still guards its room afterwards  ",
    )
    assert g.description == "Player can flee from combat"
    assert g.pass_criteria == "the monster still guards its room afterwards"
    assert functional_goal(description="x", origin="design").pass_criteria == ""


def test_a_goal_without_criteria_states_its_headline_alone():
    for g in (
        functional_goal(description="Player can look around", origin="design"),
        quality_goal(
            description="prose is warm",
            origin="quality_gate",
            finding_signature="q:prose",
        ),
        structural_goal(description="Implement engine", associated_files=["e.py"]),
    ):
        assert g.statement() == g.description


def test_a_goal_with_criteria_states_its_headline_then_its_criteria():
    criteria = (
        "After `flee`, the guarded item cannot be taken.\nThe room stays guarded."
    )
    g = functional_goal(
        description="Player can flee from combat",
        origin="design",
        pass_criteria=criteria,
    )
    text = g.statement()
    assert text.startswith(g.description + "\n")
    assert criteria in text
    # the criteria are a labelled block: something stands between headline
    # and criteria, and the block closes after them
    assert text.index(criteria) > len(g.description) + 1
    assert not text.endswith(criteria)


# ── the pass description every writer shares ─────────────────────────
#
# Three models write pass descriptions (the design derivation, the directive
# planner, polish triage). They read one statement of what a pass description
# is and their replies are read by one reader, so the rules and the field
# cannot drift between them.


@pytest.mark.parametrize(
    "value, expected",
    [
        ("  the program answers  ", "the program answers"),
        (["first part ", "", " second"], "first part\nsecond"),
        (None, ""),
    ],
)
def test_a_replys_pass_description_is_read_as_the_goal_stores_it(value, expected):
    assert pass_criteria_of({PASS_CRITERIA_KEY: value}) == expected


def test_an_entry_without_a_pass_description_reads_as_none_written():
    assert pass_criteria_of({"description": "x"}) == ""


@pytest.mark.parametrize("value", [{"not": "text"}, 3, ["text", 4]])
def test_a_pass_description_that_is_not_text_is_left_for_the_caller_to_refuse(
    value,
):
    assert pass_criteria_of({PASS_CRITERIA_KEY: value}) is None


def test_the_rules_say_what_the_description_is_written_from():
    text = pass_description_rules(basis="the BASIS here", source="the SOURCE")
    assert "according to the BASIS here." in text
    assert "unless the SOURCE fixes the wording" in text
    assert "{" not in text and "}" not in text


@pytest.mark.parametrize("basis, source", [("", "the plan"), ("the plan", " ")])
def test_the_rules_refuse_to_render_without_their_source(basis, source):
    with pytest.raises(ValueError):
        pass_description_rules(basis=basis, source=source)


def test_repro_commands_are_cleaned_not_dropped():
    g = functional_goal(
        description="Fix failing test: tests/test_x.py::test_y",
        origin="test_gate",
        finding_signature="test-gate:tests/test_x.py::test_y",
        repro_commands=["python -m pytest -q tests/test_x.py::test_y", "  "],
    )
    assert g.repro_commands == ["python -m pytest -q tests/test_x.py::test_y"]


def test_the_origin_registry_is_the_expected_set():
    """A new origin is a deliberate act: this pin makes adding one touch the
    factory (and this test), not just a call site."""
    assert KNOWN_ORIGINS == {
        "design",
        "directive",
        "quality_gate",
        "polish_gate",
        "test_gate",
        "create_backfill",
    }
