#!/usr/bin/env python3
"""Repairs of the content brief, measured against what production does today.

THE FAULT. The planning flow writes a design, then asks a short call for a "content
brief" of each data file and shows it only the objective and the file's structure. The
brief invents names, numbers and mechanics that differ from the design's, and later
prompts present both as binding.

THE ARMS, for one objective, model and sample:

    today     design from the objective -> brief from the objective and the data
              files' structure (production's own prompts)
    route_a   the SAME design -> a brief that is shown the design and told what the
              design owns and what the brief owns
    route_b   a content concept from the objective alone -> a design built on it (no
              second brief: the concept is the content authority)
    route_c   route_b's concept and design -> a brief that is shown both and carries
              the concept into the design's structure
    route_a2  route_a, with the identifiers of the design's data listed and fixed

The routes' wording is in texts.py. Everything else a call sends is production's: the
design step is read from flows/compiled.json and rendered by the runtime's own pieces,
the brief is mission_actions.content_brief_prompt, and the calls go through the agent's
InferenceEffect.

WHAT DIFFERS FROM A MISSION, in every arm alike:
  - No domain research. It needs a web search; the design gets the empty summary that a
    mission with web research off gives it.
  - No design gate. A mission may send a design back for repair before the brief is
    asked for; here the first design that parses is the design.
  - No chosen seed. LLMVP's completion takes none, so each sample is the server's own
    draw: the saved call holds ``"seed": null`` and the request id.

    P=dev/content_brief/routes.py
    python $P plan  --objective FILE --name NAME [...] --write-tps 80 [--read-tps 900] \\
                    [--out DIR --label MODEL]
    python $P run   --objective FILE --name NAME [...] --endpoint URL --label MODEL \\
                    --out DIR [--samples 4]
    python $P show  --out DIR
    python $P pairs --out DIR --pack PACK --key KEY.json --seed 1
    python $P pairs --out DIR --pack PACK2 --key KEY2.json --seed 1 \\
                    --judged KEY.json PACK/verdicts
    python $P tally --key KEY.json --verdicts PACK/verdicts [--key ... --verdicts ...]

DIR must lie outside the repository: it holds the objectives' text and every reply. One
DIR takes several models, each under its own label. ``run`` never repeats a finished
call, and ``plan`` with the DIR and label of a run prices only the calls it still lacks.

``pairs`` alone asks what the first run asked: today, route_a and route_b. With
``--judged`` it asks every question, of all five arms, that the packs named there have
no verdict for.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import paths, runtime  # noqa: E402
from agent.actions.mission_actions import (  # noqa: E402
    CONTENT_BRIEF_CONFIG,
    _norm_decl_path,
    action_parse_and_store_architecture,
    content_brief_prompt,
    data_file_lines,
    transient_exact_names,
)
from agent.actions.refinement_actions import action_scan_project  # noqa: E402
from agent.actions.research_actions import (  # noqa: E402
    action_build_and_query_repomap,
)
from agent.effects.inference import InferenceEffect  # noqa: E402
from agent.effects.mock import MockEffects  # noqa: E402
from agent.effects.protocol import FailureKind  # noqa: E402
from agent.effort import reasoning_off  # noqa: E402
from agent.llm_json import parse_llm_json  # noqa: E402
from agent.loader import PromptRenderer, load_compiled  # noqa: E402
from agent.mission_config import load_mission_config  # noqa: E402
from agent.models import FlowMeta, StepInput  # noqa: E402
from agent.persistence.models import (  # noqa: E402
    ArchitectureState,
    MissionConfig,
    MissionState,
)
from agent.reasoning_router import resolve_effort  # noqa: E402
from agent.trace import flow_cache_key  # noqa: E402
from dev.content_brief import measures  # noqa: E402
from dev.content_brief.texts import (  # noqa: E402
    ROUTE_A2_BRIEF_PROMPT,
    ROUTE_A_BRIEF_PROMPT,
    ROUTE_B_CONCEPT_PROMPT,
    ROUTE_B_DESIGN_ADDITION,
    ROUTE_C_BRIEF_PROMPT,
    fill,
)

FLOW = "design_and_plan"
DESIGN_STEP = "design_initial"
#: design_initial's resolver asks again after a generation with no tokens while
#: ``meta.attempt <= 2``, so a third is the last.
DESIGN_ATTEMPTS = 3


class RouteError(RuntimeError):
    """The tool cannot go on: a bad argument, a call that failed, or saved calls that
    do not belong to what was asked for."""


class NotAskable(Exception):
    """An earlier reply of the sample leaves a call nothing to ask about; the message
    says what is wrong with it. The run goes on without the call."""


class Arm(str, Enum):
    TODAY = "today"
    ROUTE_A = "route_a"
    ROUTE_B = "route_b"
    ROUTE_C = "route_c"
    ROUTE_A2 = "route_a2"


class Step(str, Enum):
    """The calls of a sample, in the order they are made."""

    DESIGN = "design"
    BRIEF = "brief"
    QUALIFIED_BRIEF = "qualified_brief"
    CONCEPT = "concept"
    CONCEPT_DESIGN = "concept_design"
    RECONCILED_BRIEF = "reconciled_brief"
    FIXED_ID_BRIEF = "fixed_id_brief"


#: The (design, content) call of each arm.
ARM_STEPS = {
    Arm.TODAY: (Step.DESIGN, Step.BRIEF),
    Arm.ROUTE_A: (Step.DESIGN, Step.QUALIFIED_BRIEF),
    Arm.ROUTE_B: (Step.CONCEPT_DESIGN, Step.CONCEPT),
    Arm.ROUTE_C: (Step.CONCEPT_DESIGN, Step.RECONCILED_BRIEF),
    Arm.ROUTE_A2: (Step.DESIGN, Step.FIXED_ID_BRIEF),
}
DESIGNS = (Step.DESIGN, Step.CONCEPT_DESIGN)
#: The briefs whose reply holds ``proposals`` beside the briefs.
WITH_PROPOSALS = (Step.QUALIFIED_BRIEF, Step.RECONCILED_BRIEF, Step.FIXED_ID_BRIEF)
#: The call whose reply a call is built from (which may itself have one).
BUILT_ON = {
    Step.BRIEF: Step.DESIGN,
    Step.QUALIFIED_BRIEF: Step.DESIGN,
    Step.CONCEPT_DESIGN: Step.CONCEPT,
    Step.RECONCILED_BRIEF: Step.CONCEPT_DESIGN,
    Step.FIXED_ID_BRIEF: Step.DESIGN,
}


class Outcome(str, Enum):
    OK = "ok"
    #: The server ended every attempt with no text (a degenerate generation).
    BARREN = "barren"


# ── The requests ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class Request:
    """What a call sends: the arguments of ``run_inference``."""

    prompt: str
    config_overrides: dict
    static_prefix: str | None = None
    flow_key: str | None = None

    @property
    def text(self) -> str:
        return (self.static_prefix or "") + self.prompt

    @property
    def digest(self) -> str:
        whole = json.dumps([self.text, self.config_overrides], sort_keys=True)
        return hashlib.sha256(whole.encode()).hexdigest()


def new_mission(objective: str) -> MissionState:
    return MissionState(
        objective=objective,
        status="active",
        config=MissionConfig(working_directory="."),
    )


def _step_input(step: str, context: dict, effects: Any, params: dict) -> StepInput:
    return StepInput(
        context=context,
        params=params,
        effects=effects,
        meta=FlowMeta(flow_name=FLOW, step_id=step),
    )


class _ConceptRenderer(PromptRenderer):
    """Production's prompts, with route B's section after the design's objective."""

    def load_template(self, template_id: str) -> dict:
        template = super().load_template(template_id)
        ids = [s.get("id") for s in template["sections"]]
        if ids.count("objective") != 1:
            raise RouteError(f"{template_id} has no single `objective` section: {ids}")
        at = ids.index("objective") + 1
        section = {"id": "content_concept", "content": ROUTE_B_DESIGN_ADDITION}
        sections = [*template["sections"][:at], section, *template["sections"][at:]]
        return {**template, "sections": sections}


async def design_context(objective: str) -> dict:
    """What has been published by the time a mission in an empty workspace reaches its
    first design, by the flow's own actions, with an empty research summary."""
    steps = load_compiled(paths.flows_dir())[FLOW].steps
    empty = MockEffects(supports_host_tools=False)
    context: dict = {"mission": new_mission(objective), "research_summary": ""}
    for name, action in (
        ("scan_workspace", action_scan_project),
        ("build_repomap", action_build_and_query_repomap),
    ):
        out = await action(_step_input(name, {}, empty, steps[name].params))
        context.update({k: out.context_updates[k] for k in steps[name].publishes})
    return context


async def design_request(objective: str, concept: str | None = None) -> Request:
    """The design step's call, as runtime._execute_inference_action makes it (a test
    holds the two equal). With ``concept``, route B's section is in the prompt."""
    flow = load_compiled(paths.flows_dir())[FLOW]
    step = flow.steps[DESIGN_STEP]
    step_input = runtime._build_step_input(
        step, DESIGN_STEP, flow, await design_context(objective), {}
    )
    spaces = runtime._namespaces({}, dict(step_input.context), flow.flow, DESIGN_STEP)
    runtime._run_step_pre_compute(step, step_input, spaces)
    if concept is None:
        renderer = PromptRenderer(paths.prompts_dir())
    else:
        renderer = _ConceptRenderer(paths.prompts_dir())
        spaces["context"]["content_concept"] = concept
    static, dynamic = renderer.render_with_cache_split(
        step.prompt_template.template, spaces
    )
    overrides = {
        k: step_input.config[k]
        for k in runtime._SAMPLING_KEYS
        if k in step_input.config
    }
    effort = resolve_effort(DESIGN_STEP, dict(step_input.config))
    if effort is not None:
        overrides["effort"] = effort
    return Request(
        dynamic, overrides, static, flow_cache_key(FLOW, DESIGN_STEP, static)
    )


def brief_request(objective: str, arch: ArchitectureState) -> Request:
    prompt = content_brief_prompt(objective, data_files_of(arch))
    return Request(prompt, dict(CONTENT_BRIEF_CONFIG))


def qualified_brief_request(objective: str, arch: ArchitectureState) -> Request:
    prompt = fill(
        ROUTE_A_BRIEF_PROMPT,
        OBJECTIVE=objective,
        DESIGN=design_text(arch),
        DATA_FILES=data_file_lines(data_files_of(arch)),
    )
    return Request(prompt, dict(CONTENT_BRIEF_CONFIG))


def fixed_id_brief_request(objective: str, arch: ArchitectureState) -> Request:
    """Raises measures.UnreadableExample when the identifiers cannot be read."""
    prompt = fill(
        ROUTE_A2_BRIEF_PROMPT,
        OBJECTIVE=objective,
        DESIGN=design_text(arch),
        IDENTIFIERS=measures.identifier_table(design_view(arch)),
        DATA_FILES=data_file_lines(data_files_of(arch)),
    )
    return Request(prompt, dict(CONTENT_BRIEF_CONFIG))


def concept_request(objective: str) -> Request:
    prompt = fill(ROUTE_B_CONCEPT_PROMPT, OBJECTIVE=objective)
    return Request(prompt, dict(CONTENT_BRIEF_CONFIG))


def reconciled_brief_request(
    objective: str,
    concept: str,
    arch: ArchitectureState,
    decisions: list[ConceptDecision],
) -> Request:
    lines = [
        f"- {d.decision.value}: {d.idea}"
        f" ({d.owner if d.decision is Decision.KEPT else d.reason})"
        for d in decisions
    ]
    prompt = fill(
        ROUTE_C_BRIEF_PROMPT,
        OBJECTIVE=objective,
        CONCEPT=concept.strip(),
        DESIGN=design_text(arch),
        DECISIONS="\n".join(lines),
        DATA_FILES=data_file_lines(data_files_of(arch)),
    )
    return Request(prompt, dict(CONTENT_BRIEF_CONFIG))


async def step_request(
    step: Step, objective: str, replies: dict[Step, str | None]
) -> Request:
    """A step's call, from the replies of the steps before it (None for a barren one).
    Raises NotAskable when they leave nothing to ask about."""
    if step is Step.DESIGN:
        return await design_request(objective)
    if step is Step.CONCEPT:
        return concept_request(objective)
    reply = replies.get(BUILT_ON[step])
    if step is Step.CONCEPT_DESIGN:
        if not reply:
            raise NotAskable("the concept is empty")
        return await design_request(objective, reply)
    arch = await stored_design(objective, reply) if reply else None
    if arch is None:
        raise NotAskable("the design does not parse")
    if not data_files_of(arch):
        raise NotAskable("the design has no data file to brief")
    if step is Step.BRIEF:
        return brief_request(objective, arch)
    if step is Step.QUALIFIED_BRIEF:
        return qualified_brief_request(objective, arch)
    if step is Step.FIXED_ID_BRIEF:
        try:
            return fixed_id_brief_request(objective, arch)
        except measures.UnreadableExample as e:
            raise NotAskable(str(e)) from e
    decisions = read_decisions(reply)
    if decisions is None:
        raise NotAskable("the design has no readable concept_decisions")
    return reconciled_brief_request(objective, replies[Step.CONCEPT], arch, decisions)


# ── Reading the replies ───────────────────────────────────────────────


async def planned_mission(objective: str, reply: str) -> MissionState | None:
    """The mission as the parse step leaves it, with the design and its note; None when
    it stores no design."""
    mission = new_mission(objective)
    context = {"mission": mission, "inference_response": reply}
    out = await action_parse_and_store_architecture(
        _step_input("parse_architecture", context, MockEffects(mission=mission), {})
    )
    return mission if out.result["architecture_parsed"] else None


async def stored_design(objective: str, reply: str) -> ArchitectureState | None:
    """The design as the parse step stores it; None when it stores none."""
    mission = await planned_mission(objective, reply)
    return mission.architecture if mission else None


def data_files_of(arch: ArchitectureState) -> list[dict]:
    """The files pass 1b asks a brief for: every declared data file that is not
    runtime state (a test holds this equal to goal derivation's own list)."""
    transient = transient_exact_names(arch)
    return [
        {"file_path": d.file, "consumed_by": d.consumed_by, "structure": d.structure}
        for d in arch.data_shapes
        if d.file and _norm_decl_path(d.file) not in transient
    ]


def design_view(arch: ArchitectureState) -> dict:
    """What a design decides about the program, without how it is launched. The one
    form in which a design is shown to route A's brief, the measures and the judge."""
    keep = {"modules", "interfaces", "data_shapes", "state_shapes", "notes"}
    view = arch.model_dump(include=keep)
    for shape in view["data_shapes"]:
        del shape["content_brief"]
    return view


def design_text(arch: ArchitectureState) -> str:
    return json.dumps(design_view(arch), indent=2, ensure_ascii=False)


@dataclass(frozen=True)
class BriefReading:
    """The briefs of a reply by file, and why any of it could not be read."""

    briefs: dict[str, str]
    proposals: list[dict]
    problems: list[str]

    @property
    def text(self) -> str:
        return "\n\n".join(self.briefs.values())


def read_briefs(step: Step, reply: str, files: list[dict]) -> BriefReading:
    """Pass 1b's reading of its reply (an object of path to brief, exact paths). A
    reply WITH_PROPOSALS holds that object under ``briefs``, beside ``proposals``."""
    data = parse_llm_json(reply)
    problems: list[str] = []
    proposals: list[dict] = []
    if step in WITH_PROPOSALS and isinstance(data, dict):
        listed = data.get("proposals")
        if isinstance(listed, list) and all(isinstance(p, dict) for p in listed):
            proposals = listed
        else:
            problems.append("no readable list of proposals")
        data = data.get("briefs")
    if not isinstance(data, dict):
        return BriefReading({}, proposals, [*problems, "no object of briefs"])
    wanted = [f["file_path"] for f in files]
    briefs = {p: str(data[p] or "") for p in wanted if p in data}
    briefs = {p: text for p, text in briefs.items() if text.strip()}
    problems += [f"no brief for {p}" for p in wanted if p not in briefs]
    return BriefReading(briefs, proposals, problems)


class Decision(str, Enum):
    KEPT = "kept"
    DECLINED = "declined"


@dataclass(frozen=True)
class ConceptDecision:
    """One line of a route B design's own account of the concept."""

    idea: str
    decision: Decision
    owner: str
    reason: str


def read_decisions(reply: str) -> list[ConceptDecision] | None:
    """The design's ``concept_decisions``; None when the reply has no readable list."""
    data = parse_llm_json(reply)
    listed = data.get("concept_decisions") if isinstance(data, dict) else None
    if not isinstance(listed, list) or not listed:
        return None
    try:
        return [
            ConceptDecision(
                str(d["idea"]),
                Decision(d["decision"]),
                str(d.get("owner") or ""),
                str(d.get("reason") or ""),
            )
            for d in listed
        ]
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


# ── The saved calls ───────────────────────────────────────────────────

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _checked_name(name: str, what: str) -> str:
    if not _NAME.fullmatch(name):
        raise RouteError(f"{what} {name!r}: use letters, digits, '.', '_' and '-'")
    return name


def write_json(path: Path, data: Any) -> None:
    """Whole or not at all: a run stopped mid-write leaves no half call."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(partial, path)


@dataclass(frozen=True)
class Cell:
    """One sample of every arm: a model's label, an objective's name, a number."""

    label: str
    objective: str
    sample: int

    def __str__(self) -> str:
        return f"{self.label}/{self.objective}/s{self.sample}"


class Store:
    """The run directory: objectives/<name>.json, models/<label>.json and
    calls/<label>/<objective>/s<k>/<step>.json."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        if self.root.is_relative_to(ROOT):
            raise RouteError(
                f"{self.root} is inside the repository; the saved calls hold the "
                "objectives' text, so keep them outside it"
            )

    def _agree(self, path: Path, data: dict, what: str, write: bool = True) -> None:
        if path.exists():
            if json.loads(path.read_text()) != data:
                raise RouteError(f"{what} differs from the one saved in {path}")
        elif write:
            write_json(path, data)

    def put_objective(self, name: str, text: str, write: bool = True) -> None:
        """Saves the objective; without ``write`` only holds it to a saved one."""
        self._agree(
            self.root / "objectives" / f"{name}.json",
            {"name": name, "text": text},
            f"the objective {name!r}",
            write,
        )

    def put_model(self, label: str, served: str) -> None:
        self._agree(
            self.root / "models" / f"{label}.json",
            {"label": label, "served_model": served},
            f"the model served for {label!r} ({served})",
        )

    def served_model(self, label: str) -> str:
        path = self.root / "models" / f"{label}.json"
        if not path.exists():
            raise RouteError(f"no saved calls of {label!r} in {self.root}")
        return json.loads(path.read_text())["served_model"]

    def objective(self, name: str) -> str:
        path = self.root / "objectives" / f"{name}.json"
        return json.loads(path.read_text())["text"]

    def call_path(self, cell: Cell, step: Step) -> Path:
        where = self.root / "calls" / cell.label / cell.objective / f"s{cell.sample}"
        return where / f"{step.value}.json"

    def call(self, cell: Cell, step: Step) -> dict | None:
        path = self.call_path(cell, step)
        return json.loads(path.read_text()) if path.exists() else None

    def finished(self, cell: Cell, step: Step, request: Request) -> dict | None:
        """The saved call, if there is one. Raises RouteError when it asked something
        else than ``request``."""
        saved = self.call(cell, step)
        if saved is not None and saved["digest"] != request.digest:
            raise RouteError(
                f"{self.call_path(cell, step)} was made with another prompt or "
                "other settings; use a new run directory"
            )
        return saved

    def cells(self) -> list[Cell]:
        found = {
            Cell(p.parts[-3], p.parts[-2], int(p.name[1:]))
            for p in (self.root / "calls").glob("*/*/s*")
        }
        if not found:
            raise RouteError(f"no saved calls in {self.root}")
        return sorted(found, key=lambda c: (c.label, c.objective, c.sample))


# ── run ───────────────────────────────────────────────────────────────


async def make_call(client: Any, what: str, request: Request, tries: int) -> dict:
    """The call, asked again after a barren generation until it was tried ``tries`` times.
    Raises RouteError when the endpoint, not the model, is what failed."""
    kwargs: dict = {}
    if request.static_prefix is not None:
        kwargs = {"static_prefix": request.static_prefix, "flow_key": request.flow_key}
    attempts: list[dict] = []
    for _ in range(tries):
        started = time.monotonic()
        result = await client.run_inference(
            prompt=request.prompt,
            config_overrides=dict(request.config_overrides),
            **kwargs,
        )
        if result.error and result.failure is not FailureKind.DEGENERATE:
            raise RouteError(f"the {what} call failed: {result.error}")
        attempts.append(
            {
                "seconds": round(time.monotonic() - started, 2),
                "prompt_tokens": result.prompt_tokens,
                "generated_tokens": result.generated_tokens
                or result.degenerate_tokens
                or 0,
                "reasoning_tokens": result.reasoning_tokens,
                "answer_tokens": result.generated_tokens - result.reasoning_tokens,
                "prefill_ms": result.prefill_ms,
                "decode_ms": result.decode_ms,
                "temperature_used": result.temperature,
                "truncated": result.truncated,
                "degenerate_reason": result.degenerate_reason,
                "request_id": result.request_id,
                "seed": None,
            }
        )
        if result.tokens_generated > 0:
            return {
                "outcome": Outcome.OK.value,
                "reply": result.text,
                "attempts": attempts,
            }
    return {"outcome": Outcome.BARREN.value, "reply": "", "attempts": attempts}


def reply_of(call: dict) -> str | None:
    """A saved call's reply; None when it is barren."""
    return call["reply"] if call["outcome"] == Outcome.OK.value else None


class Runner:
    """Makes the calls a run directory does not hold yet."""

    def __init__(self, store: Store, client: Any, concurrency: int = 1) -> None:
        self.store = store
        self.client = client
        self.concurrency = concurrency
        self._seats = asyncio.Semaphore(concurrency)
        self._failure: RouteError | None = None

    async def _reply(self, cell: Cell, step: Step, request: Request) -> str | None:
        """The step's reply, saved or made now; None when it is barren."""
        saved = self.store.finished(cell, step, request)
        if saved is None:
            tries = DESIGN_ATTEMPTS if step in DESIGNS else 1
            made = await make_call(self.client, step.value, request, tries)
            saved = {
                "label": cell.label,
                "objective": cell.objective,
                "sample": cell.sample,
                "step": step.value,
                "digest": request.digest,
                "request": asdict(request),
                "concurrency": self.concurrency,
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                **made,
            }
            write_json(self.store.call_path(cell, step), saved)
            last = saved["attempts"][-1]
            print(
                f"{cell} {step.value}: {saved['outcome']}, "
                f"{last['reasoning_tokens']:,} + {last['answer_tokens']:,} tokens, "
                f"{last['seconds']:.0f} s",
                flush=True,
            )
        return reply_of(saved)

    async def _cell(self, cell: Cell) -> None:
        objective = self.store.objective(cell.objective)
        replies: dict[Step, str | None] = {}
        for step in Step:
            try:
                request = await step_request(step, objective, replies)
            except NotAskable as e:
                print(f"{cell} {step.value}: not asked: {e}", flush=True)
                continue
            replies[step] = await self._reply(cell, step, request)

    async def _seated(self, cell: Cell) -> None:
        async with self._seats:
            if self._failure is not None:
                return
            try:
                await self._cell(cell)
            except RouteError as e:
                # The cells already running finish and are saved; no other starts.
                self._failure = self._failure or RouteError(f"{cell}: {e}")

    async def run(self, cells: list[Cell]) -> None:
        await asyncio.gather(*(self._seated(c) for c in cells))
        if self._failure is not None:
            raise self._failure


async def run(
    store: Store,
    client: Any,
    label: str,
    objectives: dict[str, str],
    samples: int,
    concurrency: int = 1,
) -> None:
    if reasoning_off():
        raise RouteError("OURO_REASONING_OFF is set: no call would carry its effort")
    served = await client.active_model()
    if not served:
        raise RouteError("the endpoint reports no active model")
    store.put_model(_checked_name(label, "--label"), served)
    for name, text in objectives.items():
        store.put_objective(name, text)
    cells = [Cell(label, n, k) for k in range(1, samples + 1) for n in objectives]
    await Runner(store, client, concurrency).run(cells)


# ── Reading a run back ────────────────────────────────────────────────


@dataclass(frozen=True)
class ArmReading:
    """One arm of one cell: its design and its content text (a brief, or the
    concept). ``unusable`` says why there is nothing to compare."""

    arch: ArchitectureState | None
    content: str
    brief: BriefReading | None
    decisions: list[ConceptDecision] | None
    unusable: str


async def read_arm(store: Store, cell: Cell, arm: Arm) -> ArmReading:
    """Raises RouteError when the run has not reached the arm's calls yet."""
    objective = store.objective(cell.objective)
    design_step, content_step = ARM_STEPS[arm]

    def saved(step: Step) -> dict:
        call = store.call(cell, step)
        if call is None:
            raise RouteError(f"{cell} has no {step.value} call yet; finish `run` first")
        return call

    def unusable(why: str, arch: ArchitectureState | None = None) -> ArmReading:
        return ArmReading(arch, "", None, None, why)

    concept = ""
    if design_step is Step.CONCEPT_DESIGN:
        concept = saved(Step.CONCEPT)["reply"].strip()
        if not concept:
            return unusable("the concept is empty")
    design = saved(design_step)
    arch = await stored_design(objective, design["reply"])
    if arch is None:
        return unusable("the design does not parse")
    decisions = None
    if design_step is Step.CONCEPT_DESIGN:
        decisions = read_decisions(design["reply"])
    if content_step is Step.CONCEPT:
        return ArmReading(arch, concept, None, decisions, "")
    files = data_files_of(arch)
    if not files:
        return unusable("the design has no data file to brief", arch)
    if store.call(cell, content_step) is None:
        replies = {s: reply_of(c) for s in Step if (c := store.call(cell, s))}
        try:
            await step_request(content_step, objective, replies)
        except NotAskable as e:
            return unusable(str(e), arch)
    brief = read_briefs(content_step, saved(content_step)["reply"], files)
    if not brief.briefs:
        return ArmReading(arch, "", brief, decisions, "no brief could be read")
    return ArmReading(arch, brief.text, brief, decisions, "")


# ── show ──────────────────────────────────────────────────────────────

LEXICAL_NOTE = (
    "Names are matched by spelling only: a rename that shares no word reads as one name "
    "dropped and one new,\nand a name in plain lower case is not seen. Use these numbers "
    "to find what to read, not as a verdict."
)


def _listed(values: list) -> str:
    return ", ".join(str(v) for v in values) or "-"


def arm_measures(objective: str, arm: Arm, reading: ArmReading) -> dict:
    """The automatic measures of a usable arm. The names looked up are the design's in
    the brief, and for route B the concept's in the design."""
    view = design_view(reading.arch)
    names = measures.design_names(view)
    said = measures.names_in(reading.content)
    known = names.names | names.code_symbols
    if arm is Arm.ROUTE_B:
        design_words = design_text(reading.arch)
        fixed = {n for n in said if measures.only_in({n}, objective)}
        compared = measures.compare_names(fixed, design_words, known)
    else:
        compared = measures.compare_names(names.names, reading.content, said)
    renamed_to = {new for _, new in compared.renamed}
    known_text = objective + "\n" + design_text(reading.arch)
    return {
        "kept": compared.kept,
        "renamed": compared.renamed,
        "dropped": compared.dropped,
        "only_content": [
            n for n in measures.only_in(said, known_text) if n not in renamed_to
        ],
        "numbers": measures.number_differences(view, reading.content),
        "words": measures.words(reading.content),
        "design_words": measures.words(design_text(reading.arch)),
        "unreadable_examples": names.unreadable_examples,
    }


async def show(store: Store) -> str:
    lines = [LEXICAL_NOTE]
    totals: dict[tuple[str, Arm], list[dict]] = {}
    for cell in store.cells():
        objective = store.objective(cell.objective)
        lines += ["", f"== {cell}"]
        for step in Step:
            call = store.call(cell, step)
            if call is None:
                continue
            tries = call["attempts"]
            lines.append(
                f"   {step.value:16} {call['outcome']:7}"
                f" reasoning {sum(t['reasoning_tokens'] for t in tries):6,}"
                f"  answer {tries[-1]['answer_tokens']:6,}"
                f"  {sum(t['seconds'] for t in tries):7.1f} s"
                + (f"  {len(tries)} attempts" if len(tries) > 1 else "")
                + ("  TRUNCATED" if tries[-1]["truncated"] else "")
            )
        for arm in Arm:
            try:
                reading = await read_arm(store, cell, arm)
            except RouteError as e:
                lines.append(f"   [{arm.value}] unfinished: {e}")
                continue
            if reading.unusable:
                lines.append(f"   [{arm.value}] not measured: {reading.unusable}")
                continue
            m = arm_measures(objective, arm, reading)
            totals.setdefault((cell.label, arm), []).append(m)
            concept = arm is Arm.ROUTE_B
            whose, text = (
                ("concept names the design", "concept")
                if concept
                else ("design names the brief", "brief")
            )
            verbs = ("adopts", "leaves out") if concept else ("keeps", "drops")
            pairs = [f"{a} -> {b}" for a, b in m["renamed"]]
            lines += [
                f"   [{arm.value}] {text}: {m['words']} words",
                f"      {whose} {verbs[0]} ({len(m['kept'])}): {_listed(m['kept'])}",
                f"      {whose} may rename ({len(pairs)}): {_listed(pairs)}",
                f"      {whose} {verbs[1]} ({len(m['dropped'])}):"
                f" {_listed(m['dropped'])}",
            ]
            if not concept:
                lines.append(
                    f"      names only the brief has ({len(m['only_content'])}):"
                    f" {_listed(m['only_content'])}"
                )
            for d in m["numbers"]:
                lines.append(
                    f"      number differs: {d.about}: design {_listed(d.design)},"
                    f" {text} {_listed(d.brief)}"
                )
            for name in m["unreadable_examples"]:
                lines.append(f"      the example of {name} is not data; not read")
            if reading.brief is not None:
                for problem in reading.brief.problems:
                    lines.append(f"      PROBLEM: {problem}")
                for p in reading.brief.proposals:
                    lines.append(
                        f"      proposal: {p.get('idea')} (needs: {p.get('needs')})"
                    )
            if concept and reading.decisions is None:
                lines.append("      PROBLEM: the design has no readable decisions")
            # Route C has the same design as route B: its decisions are listed once.
            for d in (reading.decisions or []) if concept else []:
                why = d.owner if d.decision is Decision.KEPT else d.reason
                lines.append(
                    f"      the design says {d.decision.value}: {d.idea} ({why})"
                )
    lines += [
        "",
        "== Means per sample",
        "   model / arm: samples, content words, names",
    ]
    lines[-1] += " kept / maybe renamed / dropped, numbers that differ"
    for (label, arm), rows in totals.items():

        def mean(key: str) -> float:
            return statistics.mean(
                r[key] if isinstance(r[key], int) else len(r[key]) for r in rows
            )

        lines.append(
            f"   {label} {arm.value:8} n={len(rows)}  {mean('words'):6.0f}"
            f"  {mean('kept'):5.1f} / {mean('renamed'):.1f} / {mean('dropped'):.1f}"
            f"  {mean('numbers'):.1f}"
        )
    lines.append(
        "   (route_b: the concept's names in the design; the others: the reverse)"
    )
    return "\n".join(lines)


# ── plan ──────────────────────────────────────────────────────────────

#: Tokens a call writes, reasoning included, from the tier runs of December 2026: 29
#: first designs had a median of 7,500 and a mean of 13,100 (a few ran past 30,000),
#: 4,400 of the median being reasoning; briefs had a median near 750. There is no
#: record of a concept: it is taken to be as long as a brief.
DESIGN_TOKENS = 7_500
LONG_DESIGN_TOKENS = 13_100
DESIGN_ANSWER_TOKENS = 3_100
BRIEF_TOKENS = 750
CHARS_PER_TOKEN = 4


#: A call this model has not made yet is priced as the saved calls of its own kind, or
#: of the kind named here.
PRICED_AS = {
    Step.RECONCILED_BRIEF: Step.QUALIFIED_BRIEF,
    Step.FIXED_ID_BRIEF: Step.QUALIFIED_BRIEF,
}


async def _expected_reading(step: Step, objective: str, brief_tokens: int) -> float:
    """The tokens a call reads when the reply it is built on does not exist yet."""
    blank = ArchitectureState()
    request, extra = {
        Step.BRIEF: (brief_request(objective, blank), 0),
        Step.QUALIFIED_BRIEF: (
            qualified_brief_request(objective, blank),
            DESIGN_ANSWER_TOKENS,
        ),
        Step.CONCEPT_DESIGN: (await design_request(objective, ""), brief_tokens),
        Step.RECONCILED_BRIEF: (
            reconciled_brief_request(objective, "", blank, []),
            DESIGN_ANSWER_TOKENS + brief_tokens,
        ),
        Step.FIXED_ID_BRIEF: (
            fixed_id_brief_request(objective, blank),
            DESIGN_ANSWER_TOKENS,
        ),
    }[step]
    return len(request.text) / CHARS_PER_TOKEN + extra


def _saved_writing(store: Store, label: str, step: Step) -> list[int]:
    """The tokens each saved call of a step wrote, over a model's whole store."""
    calls = (store.call(c, step) for c in store.cells() if c.label == label)
    return [sum(a["generated_tokens"] for a in c["attempts"]) for c in calls if c]


async def plan(
    objectives: dict[str, str],
    samples: int,
    write_tps: float,
    read_tps: float | None,
    design_tokens: int | None = None,
    long_design_tokens: int | None = None,
    brief_tokens: int | None = None,
    saved: tuple[Store, str] | None = None,
) -> str:
    """The calls ``run`` would make and their price. With ``saved``, a run directory
    and a model's label in it, the calls it holds are left out, and a call is priced at
    the mean of what that model wrote, unless its tokens are given."""
    store, label = saved or (None, "")
    brief_estimate = brief_tokens or BRIEF_TOKENS
    read: dict[Step, list[float]] = {step: [] for step in Step}
    held, skipped = Counter(), Counter()
    for name, objective in objectives.items():
        if store is not None:
            store.put_objective(name, objective, write=False)
        for sample in range(1, samples + 1):
            cell = Cell(label, name, sample)
            replies: dict[Step, str | None] = {}
            to_make: set[Step] = set()
            for step in Step:
                if BUILT_ON.get(step) in to_make:
                    to_make.add(step)
                    read[step].append(
                        await _expected_reading(step, objective, brief_estimate)
                    )
                    continue
                try:
                    request = await step_request(step, objective, replies)
                except NotAskable:
                    skipped[step] += 1
                    continue
                call = store.finished(cell, step, request) if store else None
                if call is None:
                    to_make.add(step)
                    read[step].append(len(request.text) / CHARS_PER_TOKEN)
                else:
                    held[step] += 1
                    replies[step] = reply_of(call)
    design_config = (await design_request("x")).config_overrides

    lines = [f"{len(objectives)} objectives x {samples} samples, one model"]
    totals = {"typical": 0.0, "long": 0.0}
    for step in Step:
        calls = len(read[step])
        design_given = design_tokens or long_design_tokens
        given = design_given if step in DESIGNS else brief_tokens
        own = []
        if store is not None and given is None:
            own = _saved_writing(store, label, step) or _saved_writing(
                store, label, PRICED_AS.get(step, step)
            )
        if own:
            typical = long = statistics.mean(own)
        elif step in DESIGNS:
            typical = design_tokens or DESIGN_TOKENS
            long = long_design_tokens or LONG_DESIGN_TOKENS
        else:
            typical = long = brief_estimate
        totals["typical"] += calls * typical
        totals["long"] += calls * long
        c = design_config if step in DESIGNS else CONTENT_BRIEF_CONFIG
        notes = [f"{held[step]} saved"] if held[step] else []
        notes += [f"{skipped[step]} cannot be asked"] if skipped[step] else []
        if calls and own:
            notes.append(f"{typical:,.0f} a call, the mean of {len(own)} saved")
        lines.append(
            f"  {step.value:16} {calls:3} calls  effort {c['effort']:3}"
            f"  temperature {c['temperature']}  reads ~{sum(read[step]):9,.0f}"
            f"  writes ~{calls * typical:9,.0f}"
            + (f"  ({'; '.join(notes)})" if notes else "")
        )
    reading = sum(sum(r) for r in read.values())
    lines.append(
        f"  {sum(map(len, read.values()))} calls, reading ~{reading:,.0f} tokens"
    )
    if totals["typical"] == totals["long"]:
        priced = {"": totals["typical"]}
    else:
        priced = {
            f"typical  (a design writes {design_tokens or DESIGN_TOKENS:,}): ": totals[
                "typical"
            ],
            "long     (a design writes "
            f"{long_design_tokens or LONG_DESIGN_TOKENS:,}): ": totals["long"],
        }
    for name, written in priced.items():
        seconds = written / write_tps + (reading / read_tps if read_tps else 0)
        lines.append(
            f"  {name}{written:,.0f} tokens written,"
            f" {seconds / 3600:.2f} h at {write_tps:g} tok/s"
        )
    lines.append(
        "  One call at a time. Reading is "
        + (f"counted at {read_tps:g} tok/s." if read_tps else "NOT counted.")
        + " The model's own system head is not counted."
    )
    return "\n".join(lines)


# ── Command line ──────────────────────────────────────────────────────


def load_objective(path: Path) -> str:
    """A mission file's objective as `mission create` reads it, or a text file whole."""
    if path.suffix in (".yaml", ".yml"):
        text = load_mission_config(str(path)).objective
    else:
        text = path.read_text().strip()
    if not text or not text.strip():
        raise RouteError(f"{path} states no objective")
    return text


def _objectives(args: argparse.Namespace) -> dict[str, str]:
    if len(args.objective) != len(args.name):
        raise RouteError("give one --name for each --objective, in the same order")
    if len(set(args.name)) != len(args.name):
        raise RouteError(f"a --name is given twice: {args.name}")
    return {
        _checked_name(n, "--name"): load_objective(p)
        for n, p in zip(args.name, args.objective)
    }


def _paired(keys: list[Path], verdicts: list[Path]) -> list[tuple[Path, Path]]:
    if len(keys) != len(verdicts):
        raise RouteError("give one --verdicts for each --key, in the same order")
    return list(zip(keys, verdicts))


def _saved_run(args: argparse.Namespace) -> tuple[Store, str] | None:
    if (args.out is None) != (args.label is None):
        raise RouteError("a saved run is named by both --out and --label")
    if args.out is None:
        return None
    return Store(args.out), _checked_name(args.label, "--label")


def _positive(kind: type) -> Any:
    def parse(text: str) -> Any:
        value = kind(text)
        if value <= 0:
            raise argparse.ArgumentTypeError(f"{text} is not above 0")
        return value

    return parse


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    count, speed = _positive(int), _positive(float)

    def command(name: str, help: str, objectives: bool = False):
        p = sub.add_parser(name, help=help)
        if objectives:
            p.add_argument("--objective", type=Path, action="append", required=True)
            p.add_argument("--name", action="append", required=True)
            p.add_argument("--samples", type=count, default=4)
        return p

    p = command("plan", "print the calls and what they would cost", objectives=True)
    p.add_argument("--write-tps", type=speed, required=True)
    p.add_argument("--read-tps", type=speed)
    p.add_argument("--design-tokens", type=count)
    p.add_argument("--long-design-tokens", type=count)
    p.add_argument("--brief-tokens", type=count)
    p.add_argument("--out", type=Path, help="a run whose saved calls are not priced")
    p.add_argument("--label", help="the model's name in that run")

    p = command("run", "make the calls that are not saved yet", objectives=True)
    p.add_argument("--endpoint", required=True, help="LLMVP's GraphQL URL")
    p.add_argument("--label", required=True, help="the model's name in the results")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--concurrency", type=count, default=1, help="cells at a time")

    p = command("show", "print the automatic measures")
    p.add_argument("--out", type=Path, required=True)

    p = command("pairs", "write the blind reading pack and its key")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True, help="outside the pack")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--judged",
        type=Path,
        nargs=2,
        action="append",
        default=[],
        metavar=("KEY", "VERDICTS"),
        help="an answered pack; ask every arm's questions that it does not answer",
    )

    p = command("tally", "count the verdicts of one or more packs together")
    p.add_argument("--key", type=Path, action="append", required=True)
    p.add_argument("--verdicts", type=Path, action="append", required=True)
    return ap


async def _run_command(args: argparse.Namespace) -> None:
    client = InferenceEffect(endpoint=args.endpoint)
    try:
        await run(
            Store(args.out),
            client,
            args.label,
            _objectives(args),
            args.samples,
            args.concurrency,
        )
    finally:
        await client.close()


def main(argv: list[str] | None = None) -> int:
    from dev.content_brief import judge_pack

    logging.basicConfig(level=logging.WARNING)
    args = _parser().parse_args(argv)
    try:
        if args.command == "plan":
            text = asyncio.run(
                plan(
                    _objectives(args),
                    args.samples,
                    args.write_tps,
                    args.read_tps,
                    args.design_tokens,
                    args.long_design_tokens,
                    args.brief_tokens,
                    _saved_run(args),
                )
            )
        elif args.command == "run":
            asyncio.run(_run_command(args))
            text = "every call is saved"
        elif args.command == "show":
            text = asyncio.run(show(Store(args.out)))
        elif args.command == "pairs":
            text = asyncio.run(
                judge_pack.write_pack(
                    Store(args.out), args.pack, args.key, args.seed, args.judged
                )
            )
        else:
            text = judge_pack.tally(_paired(args.key, args.verdicts))
    except RouteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    # judge_pack imports this module by its package name; run that one copy.
    from dev.content_brief.routes import main as _main

    sys.exit(_main())
