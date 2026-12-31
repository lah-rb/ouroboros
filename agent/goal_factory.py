"""The one way code_core creates goals.

Before this module, GoalRecord was constructed at twelve call sites with
twelve different field subsets, and every gap had a measured cost on the
qwen3.8 polish campaign (2026-08-22..26):

  * polish goals carried no ``interaction_mode`` and no files — the
    sibling-constraint context (built after the 17<->19 bossgame oscillation)
    keys on ``associated_files`` and was blind to two goals in contention on
    the same death path;
  * polish goals landed without the verification fields, and 8 of 15 closed
    on an LLM verdict alone — every goal the next consumer entry re-reported
    came from those eight, and none came from the seven that carried checks;
  * coverage findings keyed into a different signature space than the design
    goals covering the same behaviour, so their duplicates survived every
    lexical dedup by construction.

The factory does not invent policy: each rule below is a contract some
consumer already enforces implicitly (the reopen path keys on
``finding_signature``; the sibling context keys on ``associated_files``; the
sweeps branch on ``interaction_mode``). It makes the contract fail at
CREATION time, loudly, instead of at consumption time, silently.

Every goal made here says who filed it, when and from what (GoalRecord.filed):
``round`` is the consumer round behind it, ``finding`` the finding in its own
words where the goal's sentence rewords it.

Phrasing is the creators' half of the bargain and cannot be enforced here:
a goal description is read downstream as the TARGET STATE (diagnose renders
it under "THE GOAL:"), so it must state what the product should do, never
the complaint. Design goals always did this; polish goals do since triage
(be0be9c); quality-gate findings are defect reports by design and their
consumers polarity-correct per origin (``_functional_retest_directive``).

A functional goal written by a model also carries a PASS DESCRIPTION
(GoalRecord.pass_criteria): the design derivation writes it from the plan,
the directive planner from the direction and the architecture, polish
triage from the consumer's session. They share one statement of what a
pass description is (``pass_description_rules``) and one reader of the
field a reply carries it in (``pass_criteria_of``). The goals no model
writes carry none: the startup goal (a zero-inference exit-code check),
test-gate goals (the play-test cannot observe a pytest run) and the
operator's own goal messages (nothing to write one from).

Scraper-side goal types (discovery, extraction, curate, ...) are out of
scope on purpose — that pipeline has its own conventions and may be moving
off goals entirely.
"""

from __future__ import annotations

from typing import Any, get_args

from agent.loader import load_prompt_text
from agent.persistence.models import Filed, GoalOrigin, GoalRecord, _now_iso

# The field a model's reply carries a goal's pass description in, in every
# reply that has one (the design derivation's goals, the directive planner's
# capabilities, polish triage's findings). The prompts spell it out; each
# prompt's own example is fed to its reader in the tests, so the spelling
# cannot drift from this.
PASS_CRITERIA_KEY = "pass_criteria"

# The shared rules (prompts/goals/pass_description.yaml).
_PASS_DESCRIPTION_RULES = "goals/pass_description"


def pass_description_rules(*, basis: str, source: str) -> str:
    """What a pass description is, for a prompt that asks for one.

    basis: what this writer draws the description from, in full ("the
    architectural plan above and the mission objective"); source: the same
    in short, as the rules refer back to it ("the plan"). One text for every
    writer, so the rules cannot drift between them."""
    basis, source = str(basis or "").strip(), str(source or "").strip()
    if not basis or not source:
        raise ValueError(
            "pass_description_rules needs a basis and a source — the rules "
            "say what the description is written from"
        )
    return load_prompt_text(_PASS_DESCRIPTION_RULES).format(basis=basis, source=source)


def pass_criteria_of(entry: dict[str, Any]) -> str | None:
    """The pass description a reply entry carries, as the goal stores it.

    A string, stripped; a list of strings, kept line by line; absent or
    null, "" (the caller decides whether a goal without one is acceptable).
    Anything else is not a pass description: None, for the caller to refuse
    loudly."""
    criteria = entry.get(PASS_CRITERIA_KEY)
    if criteria is None:
        return ""
    if isinstance(criteria, list) and all(isinstance(c, str) for c in criteria):
        return "\n".join(c.strip() for c in criteria if c.strip())
    if isinstance(criteria, str):
        return criteria.strip()
    return None


# Origins code_core is allowed to mint. An unknown origin is far more likely
# a typo than a new pipeline stage.
KNOWN_ORIGINS = frozenset(get_args(GoalOrigin))

# Origins whose goals are harvested from FINDINGS rather than planned.
# Idempotency (don't re-file a finding), reopen (re-file one whose fix did
# not hold) and the coverage-equivalence check all key on finding_signature,
# so a harvest-origin goal without one is invisible to its own dedup.
HARVEST_ORIGINS = frozenset(
    {"quality_gate", "polish_gate", "test_gate", "create_backfill"}
)


def _validate(description: str, origin: str, finding_signature: str) -> str:
    # Strip, never collapse: multi-line descriptions are legitimate (the
    # directive planner appends a Placement paragraph) and no prior site
    # normalized internal whitespace.
    text = str(description or "").strip()
    if not text:
        raise ValueError("a goal needs a description — refusing an empty one")
    if origin not in KNOWN_ORIGINS:
        raise ValueError(
            f"unknown goal origin {origin!r} — code_core origins are "
            f"{sorted(KNOWN_ORIGINS)}; new pipeline stages register in "
            f"GoalOrigin (agent/persistence/models.py)"
        )
    if origin in HARVEST_ORIGINS and not str(finding_signature or "").strip():
        raise ValueError(
            f"a {origin!r} goal is harvested from a finding and MUST carry "
            f"its finding_signature — without it the goal cannot dedup, "
            f"reopen, or be seen by the coverage-equivalence check"
        )
    return text


def _filed(origin: str, round: int | None, finding: str | None) -> Filed:
    """The goal's provenance (GoalRecord.filed), stamped as it is made."""
    return Filed(by=origin, at=_now_iso(), round=round, finding=finding)


def functional_goal(
    *,
    description: str,
    origin: str,
    finding_signature: str = "",
    interaction_mode: str | None = "exploratory",
    associated_files: list[str] | None = None,
    repro_commands: list[str] | None = None,
    verification_evidence: str = "",
    capability_absent: bool = False,
    pass_criteria: str = "",
    docs_remedy: bool = False,
    round: int | None = None,
    finding: str | None = None,
) -> GoalRecord:
    """A user-facing behaviour to verify (or, capability_absent, to build).

    interaction_mode defaults to "exploratory" explicitly: every read site
    tests only for "deterministic", so None and "exploratory" are the same
    behaviour — but an explicit value keeps the next reader from having to
    prove that again. Pass "deterministic" only for goals the interact flow
    should route to run_commands (the startup goal).

    description is the headline; pass_criteria what a session must show for
    the goal to count as passed (GoalRecord.pass_criteria). The design
    derivation, the directive planner and polish triage write both;
    GoalRecord.statement() renders them for a model. docs_remedy: polish
    triage's "docs" route, a change to what the product tells its user
    rather than to what it does (GoalRecord.docs_remedy).
    """
    text = _validate(description, origin, finding_signature)
    return GoalRecord(
        description=text,
        pass_criteria=str(pass_criteria or "").strip(),
        type="functional",
        status="incomplete",
        origin=origin,
        filed=_filed(origin, round, finding),
        finding_signature=str(finding_signature or ""),
        interaction_mode=interaction_mode,
        associated_files=list(associated_files or []),
        repro_commands=[str(c) for c in (repro_commands or []) if str(c).strip()],
        verification_evidence=str(verification_evidence or ""),
        capability_absent=bool(capability_absent),
        docs_remedy=bool(docs_remedy),
    )


def quality_goal(
    *,
    description: str,
    origin: str,
    finding_signature: str = "",
    associated_files: list[str] | None = None,
    repro_commands: list[str] | None = None,
    verification_evidence: str = "",
    round: int | None = None,
    finding: str | None = None,
) -> GoalRecord:
    """A matter of feel, wording or polish — completes on patch, no interact
    re-test, so it never carries an interaction_mode."""
    text = _validate(description, origin, finding_signature)
    return GoalRecord(
        description=text,
        type="quality",
        status="incomplete",
        origin=origin,
        filed=_filed(origin, round, finding),
        finding_signature=str(finding_signature or ""),
        associated_files=list(associated_files or []),
        repro_commands=[str(c) for c in (repro_commands or []) if str(c).strip()],
        verification_evidence=str(verification_evidence or ""),
    )


def structural_goal(
    *,
    description: str,
    associated_files: list[str],
    origin: str = "design",
    finding_signature: str = "",
    round: int | None = None,
    finding: str | None = None,
) -> GoalRecord:
    """A file/module deliverable. Files are REQUIRED: the structural gate,
    the sibling-constraint context and the fix-target resolution all key on
    associated_files, so a structural goal without them is unreachable by
    the machinery that exists to verify it."""
    text = _validate(description, origin, finding_signature)
    files = [str(f).strip() for f in (associated_files or []) if str(f).strip()]
    if not files:
        raise ValueError(
            "a structural goal names its deliverable — associated_files "
            "must not be empty (the structural gate and sibling context "
            "key on it)"
        )
    return GoalRecord(
        description=text,
        type="structural",
        status="incomplete",
        origin=origin,
        filed=_filed(origin, round, finding),
        finding_signature=str(finding_signature or ""),
        associated_files=files,
    )
