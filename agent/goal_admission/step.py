"""The goal admission step: one proposal, two turns.

    nominate  the model reads the headline of every goal and names those closest
    decide    it reads those goals in full, and the proposal's evidence, and gives
              its verdict, quoting the goal it rests on

WHY TWO TURNS. The candidates are chosen by the model from the whole list, so nothing
is left out by a rule that never read the proposal: the signature match this replaces
missed near-verbatim repeats. The headlines of a grown mission take under a third of
the room of its pass descriptions, and the second turn reads only what is compared.

WHY TWO SEPARATE PROMPTS, not one session. The second shows the named goals and no
others, so a verdict can only name a goal the model has read in full.

Each turn's reply is asked for again once when contract.py refuses it. Nothing here
changes a mission (obligations.py does), and nothing is ever shortened to fit.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

from agent.context_fit import OUTPUT_RESERVE, measure, serving_window
from agent.effects.protocol import FailureKind, InferenceResult
from agent.goal_admission import contract, view
from agent.goal_admission.contract import Cause, New, ReplyRefused, Verdict
from agent.goal_admission.proposal import nameable
from agent.loader import PromptRenderer
from agent.paths import prompts_dir
from agent.persistence.models import DirectiveReport, GoalRecord, Proposal
from agent.trace import flow_cache_key

ATTEMPTS = 2


class Turn(str, Enum):
    NOMINATE = "nominate"
    DECIDE = "decide"

    @property
    def template(self) -> str:
        return f"goal_admission/{self.value}"


#: Naming the closest goals is a reading; the verdict decides what becomes work.
_CONFIG = {
    Turn.NOMINATE: {"effort": 25, "temperature": "t*0.2"},
    Turn.DECIDE: {"effort": 75, "temperature": "t*0.2"},
}


@dataclass(frozen=True)
class AdmissionRequest:
    """One call, as it is sent."""

    turn: Turn
    attempt: int
    static_prefix: str
    prompt: str

    @property
    def config_overrides(self) -> dict:
        return dict(_CONFIG[self.turn])

    @property
    def text(self) -> str:
        return self.static_prefix + self.prompt

    @property
    def digest(self) -> str:
        whole = json.dumps([self.text, self.config_overrides], sort_keys=True)
        return hashlib.sha256(whole.encode()).hexdigest()


Ask = Callable[[AdmissionRequest], Awaitable[InferenceResult]]
#: A goal's reports that are no longer on it, oldest first, by its id.
ReportsOf = Callable[[str], Awaitable[Sequence[DirectiveReport]]]


@dataclass(frozen=True)
class Admission:
    verdict: Verdict
    #: The goals the verdict was chosen among.
    candidates: tuple[str, ...]
    #: The replies that were refused on the way, and asked for again.
    refusals: tuple[ReplyRefused, ...] = ()


class PromptTooLarge(RuntimeError):
    """The serving window cannot hold the prompt beside its answer."""


class EndpointFailed(RuntimeError):
    """The server failed, not the model."""


class AdmissionFailed(RuntimeError):
    """A turn's replies were refused, the second asking included. The proposal is not
    decided: it is not new, and the caller has to say so."""

    def __init__(self, turn: Turn, refusals: Sequence[ReplyRefused]):
        super().__init__(f"{turn.value}: {refusals[-1]}")
        self.turn = turn
        #: Every refused reply, those of the turn before included; the last one ended it.
        self.refusals = tuple(refusals)
        self.refusal = refusals[-1]


def asker(effects: Any) -> Ask:
    """Ask through ``effects``, refusing a prompt that does not fit. Below this limit
    the effect's own backstop, which would shorten the prompt, never acts."""

    async def ask(request: AdmissionRequest) -> InferenceResult:
        window, _ = await serving_window(effects)
        (tokens,), how = await measure(effects, [request.text])
        if tokens > window - OUTPUT_RESERVE:
            raise PromptTooLarge(
                f"the {request.turn.value} prompt is {tokens} tokens ({how}) and the "
                f"window {window}, of which {OUTPUT_RESERVE} are the answer's"
            )
        return await effects.run_inference(
            prompt=request.prompt,
            config_overrides=request.config_overrides,
            static_prefix=request.static_prefix,
            flow_key=flow_cache_key(
                "goal_admission", request.turn.value, request.static_prefix
            ),
        )

    return ask


def nominate_request(
    proposal: Proposal, goals: Sequence[GoalRecord], refusal: ReplyRefused | None = None
) -> AdmissionRequest:
    return _request(
        Turn.NOMINATE,
        refusal,
        proposal=view.proposal(proposal),
        goals=view.goal_list(goals),
    )


def decide_request(
    proposal: Proposal,
    candidates: Sequence[GoalRecord],
    archived: Mapping[str, Sequence[DirectiveReport]],
    session: str = "",
    refusal: ReplyRefused | None = None,
) -> AdmissionRequest:
    return _request(
        Turn.DECIDE,
        refusal,
        proposal=view.wanted(proposal),
        evidence=view.evidence(proposal, session),
        candidates=view.candidate_details(candidates, archived),
    )


async def admit(
    ask: Ask,
    proposal: Proposal,
    goals: Sequence[GoalRecord],
    reports_of: ReportsOf,
    session: str = "",
) -> Admission:
    """What ``proposal`` is to ``goals``. ``session``: the consumer session it came
    from, whole. Raises AdmissionFailed when the model gives
    no usable reply, EndpointFailed and PromptTooLarge when it was not asked."""
    known = {g.id: g for g in nameable(goals)}
    if not known:
        nothing = New(
            about=proposal.description,
            verdict="new",
            why="The mission has no goal to compare it with.",
        )
        return Admission(nothing, ())
    refusals: list[ReplyRefused] = []
    named = await _turn(
        ask,
        lambda refusal: nominate_request(proposal, goals, refusal),
        lambda text: contract.read_nomination(text, known),
        refusals,
    )
    candidates = [known[i] for i in named]
    archived = {i: await reports_of(i) for i in named}
    asked = {g.id: view.asked_of(g) for g in candidates}
    evidence = f"{proposal.observed}\n{session}"
    verdict = await _turn(
        ask,
        lambda refusal: decide_request(
            proposal, candidates, archived, session, refusal
        ),
        lambda text: contract.read_verdict(text, asked, evidence),
        refusals,
    )
    return Admission(verdict, named, tuple(refusals))


T = TypeVar("T")


async def _turn(
    ask: Ask,
    build: Callable[[ReplyRefused | None], AdmissionRequest],
    read: Callable[[str], T],
    refusals: list[ReplyRefused],
) -> T:
    """The first usable reply, adding each refused one to ``refusals``."""
    refusal: ReplyRefused | None = None
    for _ in range(ATTEMPTS):
        request = build(refusal)
        result = await ask(request)
        try:
            return read(_text(result))
        except ReplyRefused as e:
            refusal = e
            refusals.append(e)
    raise AdmissionFailed(request.turn, refusals)


def _text(result: InferenceResult) -> str:
    if result.failure is FailureKind.DEGENERATE:
        raise ReplyRefused(Cause.DEGENERATE, "the reply broke down and was stopped")
    if result.error:
        raise EndpointFailed(result.error)
    if result.truncated:
        raise ReplyRefused(Cause.TRUNCATED, "the reply was too long and was cut off")
    return result.text


def _request(
    turn: Turn, refusal: ReplyRefused | None, **context: str
) -> AdmissionRequest:
    context["refusal"] = refusal.detail if refusal else ""
    static, prompt = PromptRenderer(prompts_dir()).render_with_cache_split(
        turn.template, {"context": context}
    )
    return AdmissionRequest(turn, 2 if refusal else 1, static, prompt)
