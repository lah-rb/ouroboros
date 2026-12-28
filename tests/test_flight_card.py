"""The judges' card is stated once and carried, not retyped.

TIER_RUBRIC_v2.md owns the instrument; FLIGHT_PROMPT.md and SINGLE_MODEL_FLIGHT_PROMPT.md carry it to a judge, and
make_judge_packet.py writes the packet's INSTRUCTIONS.md. METHODS.md records how often two files answering one
question drifted apart (a version named in two places, a prompt composed in chat). These tests hold the pieces
together: the version, the main job that replaced the completability class (v2.2, 2026-12-27), the five margin
steps, the gate line and its rule.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "dev" / "blind_panel"
RUBRIC = PANEL / "TIER_RUBRIC_v2.md"
PAIRWISE = PANEL / "FLIGHT_PROMPT.md"
N_WAY = PANEL / "SINGLE_MODEL_FLIGHT_PROMPT.md"

# What each margin step turns on. The rubric speaks of "the judge" and the prompt of "you", so the clause that
# carries the meaning is what has to agree, not the whole sentence.
MARGIN_STEPS = {
    "equal": "name no difference on this axis",
    "near": "could finish without noticing it",
    "significant": "would notice it, and the weaker side still does this axis's job",
    "far": "the weaker side fails a main part of this axis's job",
    "total": "the weaker side fails this axis's job entirely, or has nothing to set against the winner",
}
# Each state and the words the card defines it by. A state's NAME also occurs in the gate's rule and in the
# card's last block, so its presence somewhere proves nothing: the definition line is what is held.
COMPLETION_STATES = {
    "COMPLETES": "every step done as shipped",
    "COMPLETES WITH WORKAROUNDS": "every step done, at least one only by a workaround",
    "NOT CARRIED THROUGH": "a way through exists and you did not finish it",
    "BLOCKED": "at least one step cannot be done by any play as shipped",
}
STATES_IN_ORDER = " / ".join(COMPLETION_STATES)
RETIRED = ("WINNABLE-NOT-WON", "NO-TERMINAL-STATES", "completability class (")


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _judge_block(path: Path) -> str:
    """The part of a prompt file that is sent to a judge: everything after its rule line."""
    head, rule, block = path.read_text().partition("\n---\n")
    assert rule, f"{path.name} has no rule line before its judge block"
    return block


def _packet_instructions() -> str:
    spec = importlib.util.spec_from_file_location(
        "make_judge_packet", PANEL / "make_judge_packet.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.INSTRUCTIONS


def _rubric_version() -> str:
    found = re.search(r"TIER_RUBRIC v\d+\.\d+", RUBRIC.read_text().splitlines()[0])
    assert found, "the rubric's first line states no version"
    return found.group()


def test_both_prompts_name_the_version_the_rubric_states():
    version = _rubric_version()
    for path in (PAIRWISE, N_WAY):
        named = set(re.findall(r"TIER_RUBRIC v\d+\.\d+", _judge_block(path)))
        assert named == {
            version
        }, f"{path.name} tells a judge {sorted(named)}, the rubric is {version}"


def test_no_text_a_judge_receives_asks_for_the_completability_class():
    for name, text in (
        (PAIRWISE.name, _judge_block(PAIRWISE)),
        (N_WAY.name, _judge_block(N_WAY)),
        ("INSTRUCTIONS.md", _packet_instructions()),
    ):
        for phrase in RETIRED:
            assert (
                phrase not in text
            ), f"{name} still asks for the retired class: {phrase!r}"


def test_every_judge_is_given_the_main_job_and_its_four_states():
    card = _flat(_judge_block(PAIRWISE))
    assert "THE MAIN JOB" in card
    for state, meaning in COMPLETION_STATES.items():
        assert (
            f"{state} {meaning}" in card
        ), f"the card no longer defines {state} as: {meaning}"
    n_way = _flat(_judge_block(N_WAY))
    assert "THE MAIN JOB" in n_way
    assert (
        STATES_IN_ORDER in n_way
    ), "the N-way prompt names other completion states than the card"
    assert "main job" in _flat(_packet_instructions())
    assert f"`{STATES_IN_ORDER}`" in _flat(
        RUBRIC.read_text()
    ), "the rubric names other completion states than the card"


def test_the_margin_steps_mean_the_same_in_the_rubric_and_on_the_card():
    rubric, card = _flat(RUBRIC.read_text()), _flat(_judge_block(PAIRWISE))
    for step, clause in MARGIN_STEPS.items():
        assert re.search(
            rf"\*\*{step}\*\* — [^*]*{re.escape(clause)}", rubric
        ), f"the rubric's {step!r} moved"
        assert re.search(
            rf"\b{step}\s+— [^—]*{re.escape(clause)}", card
        ), f"the card's {step!r} moved"


def test_the_card_carries_the_gate_line_and_its_rule():
    card = _flat(_judge_block(PAIRWISE))
    for phrase in (
        "THE GATE LINE",
        "BOTH COMPLETE / ONLY A / ONLY B / NEITHER",
        "an artifact that is BLOCKED does not take the overall from one that completes",
        "THE GATE DECIDES",
        "is not CLOSE on that ground",
        "decided by:",
        "END CARD",
    ):
        assert phrase in card, f"the card lost: {phrase!r}"
    rubric = _flat(RUBRIC.read_text())
    assert (
        "An artifact that is BLOCKED does not take the overall from one that completes"
        in rubric
    )


def test_the_n_way_prompt_carries_the_rule_in_its_own_form():
    assert (
        "An artifact that is BLOCKED does not rank above one that completes"
        in _flat(_judge_block(N_WAY))
    )


def test_the_pairwise_block_has_only_the_two_placeholders_the_dispatcher_fills():
    assert set(re.findall(r"\{[^}\s]*\}", _judge_block(PAIRWISE))) == {
        "{PACKET_ROOT}",
        "{INTERPRETER}",
    }
