"""Core Pydantic models for flow definitions, step I/O, and execution state.

Flow definitions are loaded from CUE-compiled JSON (flows/compiled.json)
and validated into these models. Step I/O models (StepInput, StepOutput)
are constructed at runtime and not loaded from CUE.

Flow-definition models use extra="forbid" so that new CUE fields that
aren't mirrored in Pydantic cause a loud ValidationError instead of
being silently dropped.
"""

from __future__ import annotations

from typing import Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent.flow_facts import WORK_UNITS

# The step actions the runtime executes itself (runtime.execute_flow); every
# other action name is looked up in the ActionRegistry.
RUNTIME_ACTIONS: frozenset[str] = frozenset({"inference", "flow", "parallel"})

# Display categories for traces and the blueprint. "noop" is shown as its own
# category although it runs through the registry; "parallel" shows as "action".
_DISPLAY_ACTION_TYPES = {"inference", "flow", "noop"}


def action_type_for(action: str) -> str:
    """The display category of a step action: "inference", "flow", "noop",
    or "action" (runtime traces, trace_cli and the blueprint)."""
    if action in _DISPLAY_ACTION_TYPES:
        return action
    return "action"


# ── Ambient context keys ─────────────────────────────────────────────
#
# Keys in this whitelist bypass the per-step context filter (runtime
# _build_step_input) — they flow through every step of a flow execution
# without each step having to declare them in `context.optional`, and the
# flow linter counts them as declared. The mechanism is deliberately
# narrow: ambient context is for cross-step bookkeeping that is an
# implementation detail of a subsystem (session memory, etc.), not a
# substitute for declared data plumbing.
#
# Adding a key here is an explicit act — resist making this a dumping
# ground. The name should read as "this is infrastructure, not
# application data." Before adding, ask: does every consumer of this
# key know it's ambient, or does declaring it in CUE make the data
# flow clearer? When in doubt, declare it.
#
# Current ambient keys:
#
#   session_injections — per-session prompt-injection queue. Producers
#     (actions that want to feed text into a memoryful session without
#     wasting an inference turn) call `agent.session_injections.queue()`
#     which writes this key. Consumers (actions about to call
#     session_inference) call `consume()` which reads and clears it.
#     Ambient because it is a correctness-critical side channel for
#     the session memory protocol, not application data the flow
#     author reasons about. See agent/session_injections.py.
#
#   inference_session_id — handle for a memoryful inference session
#     started by an upstream action (start_diagnosis_session,
#     start_interactive_session, etc.). Ambient because runtime's
#     turn-inference dispatcher (_execute_turn_inference) uses it to
#     decide between stateless `run_inference` and memoryful
#     `session_inference`. Forcing every turn step in every flow to
#     redeclare this in `context.optional` was actively harmful: the
#     a85f381e trace showed 14 diagnose_issue cycles where pick_file
#     and pick_action each hit a 180s timeout because the filter
#     stripped inference_session_id, the turn went stateless, seed
#     injections never consumed, and the model sat thinking on a
#     bare menu. Ambient is the right treatment — like
#     session_injections, this is infrastructure plumbing for the
#     session protocol, not flow-author-visible data.

AMBIENT_CONTEXT_KEYS: frozenset[str] = frozenset(
    {"session_injections", "inference_session_id"}
)

#: The status of a flow that could not do its job. A step that ran one reports a
#: failure, as it does for a sub-flow that raised.
FAILED_STATUS = "failed"

# ── Keys the runtime publishes ──────────────────────────────────────
#
# Besides a step's own `publishes`, the runtime writes these into the
# context of an inference step (agent/runtime.py, the step's
# context_updates): INFERENCE_RUNTIME_KEYS after a prompt_template step,
# TURN_RUNTIME_KEYS after a runtime-owned turn step. A menu turn's
# `publish_selection: k` adds `k`, and on menu_compound `k_arg`. The flow
# linter counts all of these as published by such steps.

INFERENCE_RUNTIME_KEYS: frozenset[str] = frozenset(
    {"inference_response", "inference_error"}
)
TURN_RUNTIME_KEYS: frozenset[str] = INFERENCE_RUNTIME_KEYS | frozenset(
    {
        "inference_truncated",
        "inference_tokens_generated",
        "inference_degenerate",
        "inference_request_id",
        "inference_session_turn_id",
    }
)


def step_output_keys(
    publishes: Iterable[str],
    action: str,
    *,
    has_turn: bool,
    selection: str | None,
    compound: bool,
) -> frozenset[str]:
    """A step's ``publishes`` with what the runtime returns for it: the
    inference keys, and a menu's selection with its argument."""
    out = set(publishes)
    if action == "inference":
        out |= TURN_RUNTIME_KEYS if has_turn else INFERENCE_RUNTIME_KEYS
    if selection:
        out.add(selection)
        if compound:
            out.add(f"{selection}_arg")
    return frozenset(out)


def is_flow(value: Any) -> bool:
    """True for a flow definition among compiled.json's top-level values."""
    return isinstance(value, dict) and "flow" in value


# ══════════════════════════════════════════════════════════════════════
# Flow-definition models — loaded from compiled.json (CUE output).
# These use extra="forbid" so that a CUE field that isn't mirrored here
# fails validation loudly. `cue-compile` and `lint-flows` validate every
# compiled flow against them, so a flow CUE accepts and these reject
# never reaches compiled.json.
# ══════════════════════════════════════════════════════════════════════


class RuleCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    condition: str
    transition: str
    # A context key the Failure is kept under, where the rule takes one.
    cause: str = ""


class ResolverDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["rule"]
    rules: list[RuleCondition] = Field(default_factory=list)


class ContextRequirements(BaseModel):
    model_config = ConfigDict(extra="forbid")
    required: list[str] = Field(default_factory=list)
    optional: list[str] = Field(default_factory=list)


class PromptTemplateRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    template: str
    context_keys: list[str] = Field(default_factory=list)
    input_keys: list[str] = Field(default_factory=list)
    # Whether the step's output is parsed (flows/shared/flow.cue
    # #PromptTemplate); flow_lint reads it.
    output: Literal["parsed", "free_text"]


class PreComputeStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    formatter: str
    output_key: str
    params: dict[str, Any] = Field(default_factory=dict)


# ══════════════════════════════════════════════════════════════════════
# Turn schema models — mirror flows/shared/turn.cue primitives.
#
# A Turn is attached to an inference StepDefinition via the `turn` field.
# Non-inference steps (noop, flow, terminal) don't have a turn.
#
# Response contract is discriminated by response_shape. The dispatcher
# validator below reshapes raw dict input into the correct contract
# subclass before full validation runs.
# ══════════════════════════════════════════════════════════════════════


class Ref(BaseModel):
    """A `{"$ref": "..."}` reference to a namespaced context/input value."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    ref: str = Field(alias="$ref")


# An `absent_means` that starts so has not been settled: the section is left
# out when empty, and flow_lint warns until someone decides.
UNDECIDED_ABSENCE = "UNDECIDED:"


def section_label(type_: str, title: str | None) -> str:
    """A section as errors and lint findings name it."""
    return f"{type_} ({title!r})" if title else type_


def section_absence_fault(required: Any, absent_means: Any) -> str | None:
    """What is wrong with a section's declaration of its own absence, or None.

    The one statement of the rule (flows/shared/turn.cue #Section): exactly
    one of ``required: true`` and a non-empty ``absent_means``. The Section
    model refuses to load on it, and flow_lint reports it by section."""
    stated = isinstance(absent_means, str) and bool(absent_means.strip())
    if required is True and absent_means is not None:
        return "declares both `required` and `absent_means`: keep one"
    if required is not True and not stated:
        return (
            "declares neither `required: true` nor `absent_means`: say that an "
            "empty value fails the step, or what its absence means"
        )
    return None


class Section(BaseModel):
    """One section in a turn's rendered prompt.

    Content-bearing section types (everything except `options` and
    `envelope`) require exactly one of `ref`, `template`, or `literal`.
    Renderer-produced types (`options`, `envelope`) forbid those
    declarations. The CUE schema enforces that constraint at vet time;
    Pydantic accepts whatever CUE emits.

    Every section declares what an empty value is: ``required`` (the step
    fails) or ``absent_means`` (the section is left out, for the stated
    reason). There is no default.
    """

    model_config = ConfigDict(extra="forbid")
    type: str
    ref: Ref | None = None
    template: str | Ref | None = None
    literal: str | None = None
    title: str | None = None
    required: Literal[True] | None = None
    absent_means: str | None = None
    # The {context.x} / {input.x} placeholders of its text that may have no
    # value, each with what that means; they render as "". Any other one
    # without a value fails the step.
    may_lack: dict[str, str] = Field(default_factory=dict)
    # "tail": the runtime fits this ref-sourced section to the serving
    # model's window before rendering — keeps the most recent part that fits
    # beside the rest of the prompt (measured) and the output reserve, and
    # says what it left out. Unset: the section renders whole.
    fit: Literal["tail", "index"] | None = None

    @model_validator(mode="after")
    def declares_its_absence(self) -> "Section":
        fault = section_absence_fault(self.required, self.absent_means)
        if fault:
            raise ValueError(f"{self.label} {fault}")
        for key, reason in self.may_lack.items():
            if not reason.strip():
                raise ValueError(f"{self.label} gives no reason in may_lack for {key}")
        return self

    @property
    def label(self) -> str:
        """The section as errors name it: its type, and its title if any."""
        return section_label(self.type, self.title)

    @property
    def source_key(self) -> str:
        """Where the content comes from: a ref's path, a template's id, or the
        section type for a literal and what the renderer produces."""
        if self.ref is not None:
            return self.ref.ref
        if isinstance(self.template, Ref):
            return self.template.ref
        return self.template or self.type


class OptionArg(BaseModel):
    """Compound-option argument declaration.

    `optional`: a reply may leave the argument out, and it then reads as
    the empty string for that turn. A required argument (the default) left
    out makes the reply a rejected one."""

    model_config = ConfigDict(extra="forbid")
    name: str
    description: str
    optional: bool = False


class MenuOption(BaseModel):
    """One option in a menu_single or menu_compound turn."""

    model_config = ConfigDict(extra="forbid")
    key: str
    description: str
    arg: OptionArg | None = None


class OptionSource(BaseModel):
    """How a menu's options are sourced.

    `source` is one of:
      - "embedded"   — options listed inline on the turn
      - "context"    — options from a context key (context_key required)
      - "projection" — options from a projection slot (projection required)
    """

    model_config = ConfigDict(extra="forbid")
    source: str
    projection: str | None = None
    context_key: str | None = None


class MenuResponseContract(BaseModel):
    """Response contract for menu_single and menu_compound shapes."""

    model_config = ConfigDict(extra="forbid")
    options_from: OptionSource | None = None
    options: dict[str, MenuOption] | None = None
    publish_selection: str | None = None


class JsonDocumentResponseContract(BaseModel):
    """Response contract for json_document shape. `schema_id` references
    an entry in the schema registry."""

    model_config = ConfigDict(extra="forbid")
    schema_id: str


class CodeResponseContract(BaseModel):
    """Response contract for code shape. `language` is the fence tag
    (empty string permitted for multi-language multi-fence sites).

    `scope` distinguishes what the model is expected to produce inside
    the fence: ``"file"`` (default) means a complete file with a
    ``# === FILE: <path> ===`` marker — appropriate for the create and
    rewrite flows that write whole files to disk. ``"symbol"`` means
    just a single symbol body (function / class / method definition),
    used by patch.rewrite_symbol where the splicer places the output
    at AST-computed byte offsets. Mixing the two envelopes is the
    root cause of the 76d class-vs-function retry cluster: the
    full-file envelope told the model to output scaffolding that the
    splicer didn't want.
    """

    model_config = ConfigDict(extra="forbid")
    language: str
    scope: str | None = None


class ProseResponseContract(BaseModel):
    """Response contract for prose shape. No declared shape."""

    model_config = ConfigDict(extra="forbid")


class TurnTransitions(BaseModel):
    """Where each possible turn outcome routes.

    Both ``default`` and ``no_answer`` are required, so an empty response
    has an explicit route; they may name the same step (classify's explore
    and escalate's work do).
    """

    model_config = ConfigDict(extra="forbid")
    default: str
    no_answer: str
    options: dict[str, str] | None = None


# Type alias for response contract — the concrete type depends on shape.
ResponseContract = (
    MenuResponseContract
    | JsonDocumentResponseContract
    | CodeResponseContract
    | ProseResponseContract
)


# The response shapes (flows/shared/turn.cue's #Turn disjunction) and the
# contract each one takes.
_RESPONSE_CONTRACT_BY_SHAPE: dict[str, type[BaseModel]] = {
    "menu_single": MenuResponseContract,
    "menu_compound": MenuResponseContract,
    "json_document": JsonDocumentResponseContract,
    "code": CodeResponseContract,
    "prose": ProseResponseContract,
}

# The shapes whose reply is a choice among options.
MENU_SHAPES: frozenset[str] = frozenset({"menu_single", "menu_compound"})


class TurnDefinition(BaseModel):
    """A single inference turn's schema — sections, response contract,
    transitions, and config. Attached to an inference StepDefinition
    via `turn:`.

    The `response` field holds a shape-specific contract, dispatched
    at validation time based on `response_shape`.
    """

    model_config = ConfigDict(extra="forbid")
    response_shape: Literal[tuple(_RESPONSE_CONTRACT_BY_SHAPE)]  # type: ignore[valid-type]
    sections: list[Section]
    transitions: TurnTransitions
    config: dict[str, Any] = Field(default_factory=dict)
    retries: int = Field(default=3, ge=0, le=5)
    # Session turns: rewind the failed attempt before each retry (see
    # flows/shared/turn.cue #Turn.rewind_on_retry).
    rewind_on_retry: bool = False
    mode_banner: str | None = None
    response: ResponseContract

    @property
    def is_menu(self) -> bool:
        """A menu_single or menu_compound turn."""
        return self.response_shape in MENU_SHAPES

    @model_validator(mode="before")
    @classmethod
    def dispatch_response_contract(cls, data: Any) -> Any:
        """Reshape the `response` dict into the shape-specific contract
        model before inner validation runs. Without this, Pydantic would
        try every union variant and potentially accept a wrong one due
        to overlapping fields."""
        if not isinstance(data, dict):
            return data
        shape = data.get("response_shape")
        if shape is None:
            return data
        contract_cls = _RESPONSE_CONTRACT_BY_SHAPE.get(shape)
        if contract_cls is None:
            # Unknown shape — the response_shape Literal raises a clear error.
            return data
        raw_resp = data.get("response", {})
        if isinstance(raw_resp, dict):
            # Validate now; the outer Union would otherwise try each
            # variant and potentially miss shape-specific required fields.
            data = {**data, "response": contract_cls.model_validate(raw_resp)}
        return data


class BranchSpec(BaseModel):
    """One child flow of a parallel step: which flow, and how its inputs
    resolve from the parent's namespaces (same $ref semantics as a
    sub-flow step's input_map)."""

    model_config = ConfigDict(extra="forbid")
    flow: str
    input_map: dict[str, Any] | None = None


#: The condition of a resolver's last rule, for whatever no other rule took. It
#: never takes a failure.
CATCH_ALL = "true"


class OnFailed(BaseModel):
    """Where a flow goes on after a failure of the step, and what it does about
    it there (flows/shared/flow.cue #OnFailed)."""

    model_config = ConfigDict(extra="forbid")
    to: str
    because: str = Field(min_length=1)
    cause: str = ""  # as on RuleCondition


class MissionUse(BaseModel):
    """What a step reads and writes of the mission (flow.cue #MissionUse)."""

    model_config = ConfigDict(extra="forbid")
    reads: list[str] = Field(default_factory=list)
    writes: dict[str, list[str]] = Field(default_factory=dict)


class StepDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str
    description: str = ""
    context: ContextRequirements = Field(default_factory=ContextRequirements)
    params: dict[str, Any] = Field(default_factory=dict)
    prompt_template: PromptTemplateRef | None = None
    # Context keys a prompt_template sizes to the serving window before
    # rendering: "tail" (whole beside the prompt, else the most recent
    # part) or "index" (whole within the share, else saved + line index).
    fit: dict[str, Literal["tail", "index"]] = Field(default_factory=dict)
    # Of its action and its formatters, from mission_units.cue.
    mission: MissionUse | None = None
    turn: TurnDefinition | None = None
    pre_compute: list[PreComputeStep] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)
    resolver: ResolverDefinition | None = None
    on_failed: OnFailed | None = None
    publishes: list[str] = Field(default_factory=list)
    # An output that may be absent though the step did not fail -> why.
    may_publish: dict[str, str] = Field(default_factory=dict)
    terminal: bool = False
    status: str | None = None
    tail_call: dict[str, Any] | None = None
    flow: str | None = None
    input_map: dict[str, Any] | None = None
    # action == "parallel": child flows run concurrently under a bounded
    # gather; children get ChildEffects (whole-doc mission writes raise,
    # push_note rewrites to a mission op, traces stamp the branch).
    branches: list[BranchSpec] | None = None
    max_parallel: int = 3

    def cause_keys(self) -> frozenset[str]:
        """The context keys a Failure of this step is kept under."""
        rules = self.resolver.rules if self.resolver else []
        return frozenset({r.cause for r in (*rules, self.on_failed) if r} - {""})

    def context_keys(self) -> frozenset[str]:
        """Every context key the step may ask for: its ``context`` lists, what
        its own pre_compute makes, and the ambient keys."""
        made = (p.output_key for p in self.pre_compute)
        listed = (*self.context.required, *self.context.optional)
        return frozenset((*listed, *made)) | AMBIENT_CONTEXT_KEYS

    def output_keys(self) -> frozenset[str]:
        """Every context key the step may return: its ``publishes`` and
        ``may_publish``, what the runtime adds to an inference step's output (and a menu's selection),
        a parallel step's result slots, and the ambient keys."""
        response = self.turn.response if self.turn else None
        return (
            step_output_keys(
                (*self.publishes, *self.may_publish),
                self.action,
                has_turn=self.turn is not None,
                selection=getattr(response, "publish_selection", None),
                compound=self.turn is not None
                and self.turn.response_shape == "menu_compound",
            )
            | {f"{b.flow}_result" for b in self.branches or []}
            | AMBIENT_CONTEXT_KEYS
        )

    @model_validator(mode="after")
    def outputs_are_listed_once(self) -> "StepDefinition":
        for key, why in self.may_publish.items():
            if key in self.publishes:
                raise ValueError(f"{key!r} is in publishes and in may_publish")
            if not why.strip():
                raise ValueError(f"may_publish {key!r} gives no reason")
        return self

    @model_validator(mode="after")
    def an_ending_has_a_status(self) -> "StepDefinition":
        if (self.terminal or self.tail_call) and not self.status:
            raise ValueError("An ending must declare a 'status' value.")
        return self

    @model_validator(mode="after")
    def parallel_requires_branches(self) -> "StepDefinition":
        if self.action == "parallel" and not self.branches:
            raise ValueError("action 'parallel' requires a non-empty 'branches'.")
        return self


#: What the loop adds to the inputs of every flow it runs, declared by none.
RUNTIME_INPUTS: frozenset[str] = frozenset({"_trace_cycle"})


class FlowInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    required: list[str] = Field(default_factory=list)
    optional: list[str] = Field(default_factory=list)

    def undeclared(self, handed: Iterable[str]) -> list[str]:
        """The names among ``handed`` the flow does not declare."""
        return sorted({*handed} - {*self.required, *self.optional} - RUNTIME_INPUTS)


class Ending(BaseModel):
    """What a flow hands back when it ends with one status (flow.cue
    #Ending)."""

    model_config = ConfigDict(extra="forbid")
    returns: list[str] = Field(default_factory=list)
    may_return: dict[str, str] = Field(default_factory=dict)


class FlowDefaults(BaseModel):
    model_config = ConfigDict(extra="forbid")
    config: dict[str, Any] = Field(default_factory=dict)


class LaneBalance(BaseModel):
    """A balanced drain's queues and place in the balancer's order
    (flows/shared/flow.cue #LaneBalance)."""

    model_config = ConfigDict(extra="forbid")
    queues: list[str]
    order: int


class FlowLane(BaseModel):
    """A drain flow's lane shape (flows/shared/flow.cue #Lane)."""

    model_config = ConfigDict(extra="forbid")
    drain: str
    pool: str
    local_backoff_s: float = 20.0
    remote_backoff_s: float = 60.0
    est_kv: int = 0
    seats: int = 0
    dynamic_kv: bool = False
    intake: bool = False
    balance: LaneBalance | None = None
    balanced: bool = False


class FlowDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    flow: str
    version: int = 1
    description: str = ""
    # flows/shared/flow.cue states what each field means.
    role: str = ""
    max_steps: int = 200
    lane: FlowLane | None = None
    context_tier: str = "flow_directive"
    returns: dict[str, Any] = Field(default_factory=dict)
    ends: dict[str, Ending] = Field(default_factory=dict)
    projections: dict[str, Any] = Field(default_factory=dict)
    input: FlowInput = Field(default_factory=FlowInput)
    defaults: FlowDefaults = Field(default_factory=FlowDefaults)
    steps: dict[str, StepDefinition]
    entry: str

    def input_keys(self) -> frozenset[str]:
        """Every input a step of the flow may ask for: the declared ones, the
        projections built into them, and what the loop adds."""
        listed = (*self.input.required, *self.input.optional, *self.projections)
        return frozenset(listed) | RUNTIME_INPUTS

    @model_validator(mode="after")
    def entry_step_exists(self) -> "FlowDefinition":
        if self.entry not in self.steps:
            raise ValueError(
                f"Entry step {self.entry!r} not found in steps: "
                f"{list(self.steps.keys())}"
            )
        return self

    @model_validator(mode="after")
    def balanced_lane_returns_work_units(self) -> "FlowDefinition":
        """A balanced lane's flow returns the round's work units, and only a
        balanced lane's flow does (the worker pool records that return)."""
        balanced = self.lane is not None and self.lane.balanced
        if balanced and WORK_UNITS not in self.returns:
            raise ValueError(
                f"flow {self.flow!r}: its lane is balanced but it declares no "
                f"{WORK_UNITS!r} return (the round's work in the balancer's unit)"
            )
        if WORK_UNITS in self.returns and not balanced:
            raise ValueError(
                f"flow {self.flow!r} returns {WORK_UNITS!r} but declares no "
                "balanced lane: nothing records it"
            )
        return self


# ══════════════════════════════════════════════════════════════════════
# Runtime I/O models — constructed internally, not from CUE.
# These keep extra="ignore" (default) to avoid breaking internal usage.
# ══════════════════════════════════════════════════════════════════════


class BudgetInfo(BaseModel):
    context_tokens: int = 0
    generation_headroom: int = 0


class FlowMeta(BaseModel):
    flow_name: str = ""
    step_id: str = ""
    attempt: int = 1
    mission_id: str | None = None
    goal_id: str | None = None
    escalation_permissions: list[str] = Field(default_factory=list)


class StepInput(BaseModel):
    task: str = ""
    context: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    budget: BudgetInfo = Field(default_factory=BudgetInfo)
    meta: FlowMeta = Field(default_factory=FlowMeta)
    effects: Any = None
    # When the current step declares a #Turn and uses a custom action
    # wrapper (Sites #10 and #11 pattern), the runtime attaches the
    # turn here so the wrapper can render the prompt via
    # agent.runtime.render_turn_prompt(turn, namespaces) and drive
    # inference itself — the wrapper layers domain validation
    # (Site #10's kind check) or state accumulation (Site #11's
    # running selection) on top of the turn's inference result.
    turn: TurnDefinition | None = None
    # Flow-level inputs resolved from the step's parent invocation.
    # Populated by the runtime at custom-action dispatch sites so the
    # action can build a ``namespaces["input"]`` entry matching what
    # the generic inference-action path gets. 902 regression fix:
    # ``action_rewrite_symbol_turn`` was rendering its turn prompt
    # with ``"input": {}`` — flow inputs like ``change_spec`` never
    # reached the template, so ``## What must change`` stayed empty
    # under its rendered header on every rewrite attempt. The
    # diagnose CoT was producing good prescriptions; the rewrite
    # author never saw them.
    inputs: dict[str, Any] = Field(default_factory=dict)
    # What the step lists: the context keys it may ask for and the keys it may
    # return (StepDefinition.context_keys, output_keys). The runtime sets both;
    # None for an input built by hand, which lists nothing and refuses nothing.
    context_keys: frozenset[str] | None = None
    output_keys: frozenset[str] | None = None
    # The inputs the flow declares (FlowDefinition.input_keys), in the same way.
    input_keys: frozenset[str] | None = None
    model_config = {"arbitrary_types_allowed": True}

    def declares(self, key: str) -> bool:
        """Whether the step lists ``key`` among the context it reads. An action
        several flows share asks this before a key only some of them have."""
        return self.context_keys is None or key in self.context_keys

    def takes(self, key: str) -> bool:
        """Whether the flow declares ``key`` among its inputs. A shared action
        asks this before reading an input only some flows have."""
        return self.input_keys is None or key in self.input_keys

    def adding_inputs(self, **held: Any) -> "StepInput":
        """This input with more flow inputs, for a part of the action that
        reads inputs the flow itself does not declare."""
        add = getattr(self.inputs, "adding", None)
        inputs = add(held) if add else {**self.inputs, **held}
        keys = None if self.input_keys is None else self.input_keys | held.keys()
        return self.model_copy(update={"inputs": inputs, "input_keys": keys})

    def adding(self, **held: Any) -> "StepInput":
        """This input with more in its context, for a part of the action that
        takes one of its own."""
        add = getattr(self.context, "adding", None)
        context = add(held) if add else {**self.context, **held}
        return self.model_copy(update={"context": context})

    def publishes(self, key: str) -> bool:
        """Whether the step lists ``key`` among what it returns. A shared
        action asks this before returning a key only some flows use."""
        return self.output_keys is None or key in self.output_keys


class Failure(BaseModel):
    """Why a step could not do its job. ``kind``: ``contract`` (it was not
    given what it needs), ``no_answer`` (the model gave nothing usable),
    ``action`` (something it ran raised or was refused by the system),
    ``limit`` (a budget ran out), ``refused`` (a guard refused the result).

    ``key`` names what was missing or refused where a rule asks for it. The
    runtime adds the ``flow`` and ``step`` it happened in, and to ``via`` each
    step it passed through on its way up."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["contract", "no_answer", "action", "limit", "refused"]
    message: str = Field(min_length=1)
    key: str = ""
    flow: str = ""
    step: str = ""
    via: tuple[str, ...] = ()

    def at(self, flow: str, step: str) -> "Failure":
        """The failure as ``step`` reports it: where it happened, or one step
        further up."""
        if not self.flow:
            return self.model_copy(update={"flow": flow, "step": step})
        return self.model_copy(update={"via": (*self.via, f"{flow}.{step}")})


class StepOutput(BaseModel):
    """What a step returns. A step with a ``failure`` owes none of the outputs
    it lists, and its resolver reads ``result.failed``."""

    result: dict[str, Any] = Field(default_factory=dict)
    observations: str = ""
    context_updates: dict[str, Any] = Field(default_factory=dict)
    failure: Failure | None = None
    transition_hint: str | None = None
    effects_log: list[dict[str, Any]] = Field(default_factory=list)

    @classmethod
    def failed(
        cls,
        kind: str,
        message: str,
        *,
        key: str = "",
        result: dict[str, Any] | None = None,
        context_updates: dict[str, Any] | None = None,
    ) -> "StepOutput":
        """The return of a step that could not do its job (``Failure``); the
        message is its observation too."""
        return cls(
            result=result or {},
            observations=message,
            context_updates=context_updates or {},
            failure=Failure(kind=kind, message=message, key=key),
        )


class FlowResult(BaseModel):
    status: str
    result: dict[str, Any] = Field(default_factory=dict)
    context: dict[str, Any] = Field(default_factory=dict)
    steps_executed: list[str] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    tail_call: dict[str, Any] | None = None
    # What the ending brings of the flow's `returns`.
    returns: dict[str, Any] = Field(default_factory=dict)
    # Why the flow ended `failed`; None on any other ending.
    failure: Failure | None = None
    # What building the flow's own projections took, before its first step.
    projection_ms: float = 0.0


class FlowExecution(BaseModel):
    flow_name: str
    current_step: str
    accumulator: dict[str, Any] = Field(default_factory=dict)
    steps_executed: list[str] = Field(default_factory=list)
    step_count: int = 0
    max_steps: int = 100
    observations: list[str] = Field(default_factory=list)
    failure: Failure | None = None  # the last one a step reported
