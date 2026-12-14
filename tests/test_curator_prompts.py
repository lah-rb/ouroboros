"""Curator prompt contracts, checked by structure: every template renders with
each reference filled, its sections in the yaml's order, and each `when:`
section present exactly when its key is set; the verdict objects it shows the
model are the ones the code parses; and the values the code compares (the deny
categories, the non-paper document forms) are offered to the model. (Salvaged
from the retired bake-off harness tests, 2026-07-16. The phrase checks went in
the 2026-12-13 audit: a reword broke them and a changed behaviour did not.)
"""

from __future__ import annotations

import json
import re

import pytest
import yaml

from agent.actions import charters as ch
from agent.loader import REF_PATTERN, PromptRenderer
from tests.conftest import REPO_ROOT

PROMPTS = REPO_ROOT / "prompts"
TEMPLATES = ("curator/review_paper", "curator/review_data", "curator/pack_data")


def _sections(template: str) -> list[dict]:
    return yaml.safe_load((PROMPTS / f"{template}.yaml").read_text())["sections"]


def _render(template: str, context: dict) -> str:
    ns = {"input": {}, "context": context, "meta": {}}
    return PromptRenderer(PROMPTS).render(template, ns)


def _anchor(section: dict) -> str:
    """The section's first line that holds no reference: where it sits in a render."""
    return next(
        line.strip()
        for line in section["content"].splitlines()
        if line.strip() and not REF_PATTERN.search(line)
    )


def _refs(section: dict) -> list[str]:
    return [m.removeprefix("context.") for m in REF_PATTERN.findall(section["content"])]


@pytest.mark.parametrize("when_set", [True, False], ids=["when_set", "when_unset"])
@pytest.mark.parametrize("template", TEMPLATES)
def test_a_template_renders_its_sections_in_order(template, when_set):
    sections = _sections(template)
    when_keys = {s["when"].removeprefix("context.") for s in sections if "when" in s}
    assert when_keys, f"{template}: no `when:` section to check"
    refs = {r for s in sections for r in _refs(s)}
    context = {
        r: f"<<{r}>>" for r in refs | when_keys if when_set or r not in when_keys
    }
    out = _render(template, context)
    shown = [s for s in sections if when_set or "when" not in s]
    positions = [out.index(_anchor(s)) for s in shown]
    assert positions == sorted(positions), "the sections render in the yaml's order"
    for s in sections:
        assert (_anchor(s) in out) is (s in shown), s["id"]
    for r in {r for s in shown for r in _refs(s)}:
        assert f"<<{r}>>" in out, f"{template}: {{context.{r}}} was not filled"
    assert not REF_PATTERN.search(out)


#: The context each template gets from the code (curation_actions: the review's
#: corpus_subject, the pack's key_registry_block, prior_keys and gate_feedback;
#: charters.record_context for the data review), the section the value fills,
#: and whether that section is left out when the value is empty.
_S = "<<from the code>>"
CODE_CONTEXT = [
    ("curator/review_paper", {"corpus_subject": _S}, "corpus", True),
    ("curator/review_data", ch.record_context({"title": _S}), "record", True),
    ("curator/pack_data", {"key_registry_block": _S}, "key_registry", False),
    ("curator/pack_data", {"prior_keys": _S}, "prior_keys", True),
    ("curator/pack_data", {"gate_feedback": _S}, "gate_feedback", True),
]


@pytest.mark.parametrize(
    "template, context, section_id, conditional",
    CODE_CONTEXT,
    ids=[f"{t.split('/')[1]}.{sid}" for t, _, sid, _ in CODE_CONTEXT],
)
def test_the_codes_context_fills_its_section(
    template, context, section_id, conditional
):
    """A subject left out of the review made the model guess a field (the
    "not materials science" denials below); a retry notice on a first pack
    attempt would tell the model it failed when it did not."""
    section = next(s for s in _sections(template) if s["id"] == section_id)
    filled = _render(template, context)
    assert _S in filled[filled.index(_anchor(section)) :]
    empty = _render(template, {k: "" for k in context})
    assert (_anchor(section) in empty) is not conditional


def _exemplars(template: str) -> list[tuple[bool, object]]:
    """(shown as correct, parsed object) for each fenced JSON exemplar."""
    out = _render(template, {})
    blocks = re.findall(r"(✅|❌)[^\n]*\n```json\n(.*?)\n```", out, re.DOTALL)
    assert blocks, f"{template}: no exemplar found"
    return [(mark == "✅", json.loads(body)) for mark, body in blocks]


def test_the_review_exemplars_are_verdicts_the_code_reads():
    for correct, obj in _exemplars("curator/review_paper"):
        # action_curate_ingest_review takes a verdict of accept or deny
        assert (obj.get("verdict") in ("accept", "deny")) is correct, obj
    for correct, obj in _exemplars("curator/review_data"):
        assert (ch.parse_data_review(obj) is not None) is correct, obj


def test_the_review_offers_the_categories_and_forms_the_code_compares():
    """A denial is kept with its deny_category (the code acts on corpus_fit and
    extraction_damage); a non-paper form is denied whatever the verdict
    (NON_PAPER_FORMS)."""
    out = _render("curator/review_paper", {})
    for category in ("corpus_fit", "extraction_damage", "data_not_in_text",
                     "no_usable_data", "implausible"):  # fmt: skip
        assert f'"{category}"' in out, category
    assert "newsletter" in out and "magazine" in out


@pytest.mark.parametrize("template", TEMPLATES)
def test_a_curator_prompt_names_no_domain_of_its_own(template):
    """A hardcoded field in the system role IS the bug: it silently becomes the
    fit criterion for every corpus. On a spectroscopy corpus three of four
    denials were "not materials science" (a planetary Raman database, a
    powder-diffraction methods review, an IR study of gallstones)."""
    out = _render(template, {}).lower()
    assert "materials-science" not in out and "materials science" not in out


@pytest.mark.parametrize("template", ("curator/review_paper", "curator/review_data"))
def test_both_reviews_count_a_derived_value_as_data(template):
    """The owner's rule (2026-09-05: 120 of the qwen curator's 139 corpus_fit
    denials named an in-scope technique in their own summary; it denied peak
    and composition tables for not printing the raw trace). No gate can see
    whether a reviewer counted a derived value as data, so the rule lives only
    in the review prompts, and this checks it is in both."""
    assert "A DERIVED value is still a value" in _render(template, {})
