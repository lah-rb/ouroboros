"""Pydantic models for persistence — mission state, goals, events, artifacts.

Tier Records Architecture (v5):
  - DirectiveReport: structured report from a flow_directive execution
  - GoalRecord: project goal with binary status and accumulated reports
  - MissionState: top-level state, goals are the plan

Every persisted JSON file includes schema_version for future migrations.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, get_args
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from agent.flow_sets import DEFAULT_FLOW_SET, DEFAULT_TOP_PHASE
from agent.paths import DEFAULT_LLMVP_ENDPOINT

#: Where a mission's effects land: the working directory, a git-managed tree,
#: or nowhere (dry run).
EffectsProfile = Literal["local", "git_managed", "dry_run"]
EFFECTS_PROFILES: tuple[str, ...] = get_args(EffectsProfile)

#: How much of each turn the history store records (agent/history/store.py):
#: the full content, metrics with the content blanked, or nothing.
HistoryMode = Literal["full", "metrics", "off"]
HISTORY_MODES: tuple[str, ...] = get_args(HistoryMode)


def _llm_str(v: Any) -> str:
    """A model-written value for a string field as a string: None -> "", a
    list joined with ", ", a mapping as JSON, anything else str()."""
    if v is None:
        return ""
    if isinstance(v, list):
        return ", ".join(str(x) for x in v) if v else ""
    if isinstance(v, dict):
        try:
            return json.dumps(v, default=str)
        except Exception:
            return str(v)
    return str(v)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid4().hex[:12]


# ── Mission Config ────────────────────────────────────────────────────


class MissionConfig(BaseModel):
    """Configuration for a mission."""

    working_directory: str
    # How this mission came to exist. "greenfield": created via `mission
    # create` to BUILD a project — an absent architecture always means design
    # is incomplete, never brownfield. "ingest": adopted a pre-existing repo.
    # "" (legacy missions): unknown — phase logic falls back to inference.
    # Stamped at creation; the requires_planning brownfield-skip consults it
    # (OLMo 2026-07-23: the inference misread a greenfield arch-parse failure
    # as brownfield and functional-tested an empty repo for 80 minutes).
    origin: str = ""
    # What the mission's directory held at the moment the mission was made in it
    # (manager.workspace_before): "empty", so every file in it since is the
    # mission's; "occupied", a project the mission was pointed at, whose files
    # are not. "" = not recorded (a mission made before 2026-12-25). `origin`
    # does not say it: `mission create` stamps "greenfield" on any directory.
    # `mission clean` decides by it what is the mission's to archive or delete.
    workspace_before: Literal["", "empty", "occupied"] = ""
    # Stackable-phase ceiling (a rung of flow_sets.TOP_PHASES): the highest
    # ladder phase to pursue before the mission earns 'complete'. The default
    # (DEFAULT_TOP_PHASE) is the full pipeline. Experiments set "structural"/"functional" to
    # stop cleanly at a phase boundary (replaces poll-and-pause orchestrator
    # hacks); raising it on a completed mission + `mission resume` reopens
    # and continues the ladder (see completed_at_phase).
    top_phase: str = DEFAULT_TOP_PHASE
    # How many times the polish gate may RUN on one mission. Each entry is a
    # full consumer session + questionnaire + reflection, and its findings
    # land as functional goals that reopen work — so the phase re-enters by
    # design and needs a bound, not a completion condition. 1 = one honest
    # consumer pass. See flow_sets.PhaseRule(kind="polish_pending").
    polish_max_entries: int = 1
    # The functional SURVEY (flows/code_core/survey.cue): before the
    # functional sweep tests its goals one per cycle, ONE play session runs a
    # route through the whole program and confirms every goal it shows
    # working, each by a quote of what the program printed. The goals it does
    # not confirm go to the one-by-one sweep as before. Measured on a live
    # run, the per-goal deliberation around each play test (charter,
    # evaluation, check derivation) took 264 minutes beside 47 minutes of
    # play. On by default since 2026-12-19 (the operator, after a guardian
    # model's run on it: "Make the survey step the default."); a mission YAML's
    # `functional_survey: false`, `mission create --functional-survey off` or
    # a tier batch's `--functional-survey off` turns it off.
    functional_survey: bool = True
    effects_profile: EffectsProfile = "local"
    escalation_budget_usd: float | None = None
    escalation_tokens_used: int = 0
    llmvp_endpoint: str = DEFAULT_LLMVP_ENDPOINT
    # Per-domain inference routing, e.g.
    #   {"curate_remote": {"endpoint": "http://10.0.0.9:8008/graphql",
    #                      "model": "muse-glimmer-30b-swarm"},
    #    "ocr":           {"endpoint": "http://10.0.0.9:8008/graphql",
    #                      "model": "paddle-ocr-vl-mac"}}
    # Empty = every lane uses llmvp_endpoint, which is the pre-existing
    # behaviour. Model is per-domain because registry names are host-local.
    # A lane is remote IFF its key exists: "ocr" present -> the ocr lane is
    # built as a remote lane and the OCR tool is handed that url + model.
    llmvp_domains: dict = Field(default_factory=dict)
    # The FLEET (agent/scheduler/fleet.py): which drains run on which hosts,
    # {"hosts": {...}, "lanes": {drain: {host: n}}}: the single source of the
    # lane set. Empty = no lanes (a pooled mission does not start without it).
    # Written by tools/fleet.py.
    fleet: dict = Field(default_factory=dict)
    # The run's KNOBS (agent/knobs.py): {name: value} for run-scoped knobs,
    # over the environment and the registry defaults. Set from the mission
    # YAML's `knobs:` and live with `mission knobs set` (a `knobs` event).
    knobs: dict = Field(default_factory=dict)
    # `synth` flow-set knobs (see MissionYAMLConfig.synth); {} = defaults.
    synth: dict = Field(default_factory=dict)
    # Which flow set runs this mission (agent/flow_sets.py registry).
    # Selects the controller flow and phase derivation; additive default
    # keeps pre-flow-set mission.json files loading unchanged.
    flow_set: str = DEFAULT_FLOW_SET
    # Capability profile (adapters/tb/task_judge): service | data_transform |
    # invertible | repair | answer | plain. Gates which completion oracle rung
    # fires (agent/actions/oracle_actions). "" disables profile-gated rungs.
    task_profile: str = ""
    # CORPUS LANGUAGES to discover in, beyond English. Empty (the default) is
    # today's behaviour exactly: English-only queries, no translation pass.
    #
    # A flag rather than a constant because the answer is per-corpus. Chinese
    # spectroscopy journals are worth a Chinese pass; a corpus of NIST reports
    # is not, and paying for query fan-out and a translation stage on a corpus
    # that has no foreign-language literature is pure waste.
    #
    # OpenAlex language codes ("zh", "es", "pt", "de", "fr", "ja"). English is
    # implicit and must never be listed: a mission that named it would run the
    # English pass twice and queue the corpus for translation into its own
    # language.
    corpus_languages: list[str] = Field(default_factory=list)
    # How the structural phase creates files. "batch" (named "parallel"
    # until 2026-07-23 — renamed because true parallelism now means the
    # swarm/batched-engine paths): one batch generation produces every file
    # in shared context (cross-file coherence), sliced and gated per-file,
    # failures diagnosed individually. "serial": the original
    # one-file-per-dispatch sweep, kept as the patch engine (its
    # stress-tester role is superseded by swarm). The old name is not
    # accepted (the seven stored missions that carried it were rewritten
    # once, 2026-12-14).
    # Missions persisted before this field existed default to batch on next
    # load, which is inert for them — batch creation only dispatches when no
    # structural goal has run yet.
    # "session" (2026-08-10): one file per TURN inside a single inference
    # session, checked between turns. Batch is one completion for every file,
    # so the cross-file contract is read once at token 0 and nothing
    # re-asserts it at file five — a contract with no checkpoint. Opt-in;
    # batch stays the default and the control arm.
    structural_mode: Literal["batch", "serial", "session"] = "batch"
    # Whether flows may reach the web for proactive grounding (the
    # `research` sub-flow — EXA-backed). Default on: greenfield design and
    # workspace ingest research the domain to stay grounded. Set False to
    # keep a run fully offline / hermetic (the terminal-bench adapter does
    # this so web access can't confound cross-model comparison). Degrades
    # gracefully when on but unreachable — the research step's failure
    # branch proceeds without a summary.
    web_research: bool = True
    # THE HISTORY STORE (agent/history). "full" (default): every inference
    # turn's full prompt, response and thinking, every trace event, every
    # workspace tree change and the per-turn metrics land as parquet rows
    # under .agent/history/, with the workspace versioned as git trees in a
    # bare dulwich store there — rollback and replay of any turn need all of
    # it. "metrics" keeps the rows but blanks the text (shared machines,
    # bench logging dirs that get copied around); "off" keeps only the
    # in-memory ledger. Recording is the DEFAULT and this is the opt-out:
    # the 2026-09-22/23 APEX runs could only be reconstructed by cross-
    # matching a server-global log by timestamp because capture was opt-in
    # and nobody had opted in.
    history: HistoryMode = "full"
    # Extra directory names / fnmatch patterns the workspace snapshotter
    # prunes, on top of agent/history/excludes.py (large generated trees a
    # particular project keeps in-tree).
    history_snapshot_excludes: list[str] = Field(default_factory=list)
    # TDD repair loop kill switch (2026-08-09). "auto" (default): on a repair
    # round, the diagnose session authors a regression test for the goal and
    # keeps it only if it probes RED against the still-broken code. "on" is
    # reserved for forcing the arm past future eligibility narrowing; "off"
    # disables authoring entirely and leaves the derived replay checks in
    # sole charge. A feature that WRITES INTO THE DELIVERABLE needs a switch
    # the operator can throw mid-run without a code change.
    authored_tests: Literal["auto", "on", "off"] = "auto"
    # OPT-IN (Luke 2026-07-24): route the design phase's domain research
    # through the deep_research sweep (select panel → per-hit extract burst
    # → adversarial verify) instead of the one-shot research flow. The
    # sweep costs ~66 completions/wave — nearly free on batched gpt-oss,
    # punishing on pooled 20 tok/s substrates — so it must be chosen, not
    # inherited. Default False = the one-shot search.
    deep_research: bool = False
    # Whether the mission may consult the local vision tool (vl_inspect —
    # an isolated one-shot mlx_vlm process). NOTE: since 2026-08-12 LLMVP
    # also serves vision itself (GraphQL visionCompletion), so this flag gates the
    # SUBPROCESS path specifically; a mission routed at the endpoint instead
    # would not be governed by it. Set CONFIG-TIME by the overseer/adapter —
    # deterministically for benchmarks (the GAIA adapter flips it on image
    # attachments), by classify/design_and_plan later for auto missions.
    # Consumed by charter/persona gates; default off leaves a mission that
    # never looks at an image unchanged.
    vision: bool = False
    # Whether the mission may consult the local ASR tool (audio_transcribe —
    # parakeet/whisper one-shot; transcription only, no diarization). Same
    # config-time doctrine as `vision`: set by the adapter/overseer.
    audio: bool = False
    # Modality-sidecar count gates: the workspace scan auto-digests undigested
    # images/audio into text sidecars (objective-conditioned) UNLESS more than
    # this many are present — a repo full of icons must not trigger a
    # hundred-call VL pass. Skipping leaves a manifest note instead.
    modality_sidecar_max_images: int = 6
    modality_sidecar_max_audio: int = 2
    # Whether the grader HOLDS OUT the failing test (SWE-bench: the regression
    # test that proves the fix is applied by the harness, NOT present in the
    # repo). When True, NO in-repo test is the bug's ground truth — a
    # baseline-failing test is always a pre-existing red-herring — so the
    # repair-test-loop witness and the test-suite gate's failure harvest are
    # BOTH disabled, and repair fix-goals drive off the PROBLEM STATEMENT via
    # diagnose-first. Default False keeps terminal-bench behaviour (the failing
    # test lives in the repo and IS the spec). Set by the SWE-bench adapter.
    held_out_tests: bool = False
    # Run-termination policy (mission YAML; `start` CLI flags override).
    # "completed" makes the cycle budget opt-in: the agent runs until
    # the mission reaches a terminal status, bounded by max_wall_clock_s
    # and/or an explicit max_cycles backstop. Wall clock parks the
    # mission as paused (resumable), the same exit the cycle budget
    # takes — required by the benchmark interface.
    run_until: Literal["cycle_budget", "completed"] = "cycle_budget"
    max_cycles: int | None = None
    max_wall_clock_s: float | None = None
    # Test-suite gate (Phase B.5) — runs the repo's own test suite between
    # functional completion and the quality gate; failures harvest fix goals.
    #   "auto" (default): self-gate on detection — run when a suite is found
    #           (pytest present + tests exist), else pass through silently.
    #           A project with no tests needs no config and sees no change.
    #   "on":   require a suite (still passes when none is found — nothing to
    #           run — but never skipped by choice).
    #   "off":  skip entirely (tests_verified set immediately).
    test_gate: Literal["auto", "on", "off"] = "auto"
    # Scraper flow set: how many candidate papers the corpus should reach.
    # The PLANNER sets the SHAPE (which aspects deserve more weight), this
    # sets the SCALE -- aspect coverage targets are rescaled to sum here.
    # Separating them keeps a corpus-size decision with the operator
    # instead of with a model reading an example number in a prompt.
    # 0 leaves the planner's absolute targets untouched.
    corpus_target: int = 0
    # Where a POTENTIAL DATASET leaves the corpus text for: the dataset pages
    # of a pre-OCR slice (agent/actions/pdf_slice.py) and the dataset units
    # and tables of a chapter cut (agent/chapter_cut.py). Relative = to the
    # working directory. "" = no staging: a slice keeps its dataset pages in
    # the text, and a cut that would move data is refused.
    dataset_staging_dir: str = ""

    @field_validator("knobs")
    @classmethod
    def _valid_knobs(cls, v: dict) -> dict:
        from agent.knobs import normalized

        return normalized(v)


# ── Directive Reports ─────────────────────────────────────────────────

#: What a module-level fix does with its line (``module_statement``): ``add``
#: puts it in (the module-frame editor), ``remove`` takes it out, ``replace``
#: takes it out for what the change spec names (both by the whole-file
#: rewrite: the frame editor only adds or moves a line; a line to remove that
#: is not code is taken out as it stands, frame_actions.plan_line_removal).
ModuleOperation = Literal["add", "remove", "replace"]
MODULE_OPERATIONS: tuple[str, ...] = get_args(ModuleOperation)


def module_operation_of(value: Any) -> ModuleOperation:
    """A model-written ``module_operation`` as a ModuleOperation: one of the
    named values as written, anything else (absent, empty, unknown) ``add``:
    a module fix that names no operation adds its line."""
    text = str(value or "").strip().lower()
    return text if text in MODULE_OPERATIONS else "add"  # type: ignore[return-value]


class CheckFinding(BaseModel):
    """One failed check, typed: what the check-policy table
    (flows/shared/check_policy.cue, agent/check_policy.py) decides on.

    ``kind`` is the check's tier (syntax, import, lint, smoke, ...). A lint
    check the linter's findings could be read for gives one finding per rule
    violation (``code``: ruff's rule code, ``line``, ``message``: ruff's own
    text); the cross-module typecheck gives one finding per problem
    (``message``: the problem; ``member``: for a use of a member the
    receiver's class does not define, that member's name); any other failed
    check gives one finding with no code.
    """

    kind: str
    file: str = ""
    code: str = ""
    line: int = 0
    message: str = ""
    member: str = ""


class DirectiveReport(BaseModel):
    """Structured report from a flow_directive execution.

    Produced by flow_directive flows (file_ops, diagnose_issue, interact,
    project_ops) before tail-calling back to mission_control. Attached to
    the GoalRecord that the dispatch was advancing.

    Inference-based flows (file_ops, diagnose_issue, interact) produce
    the summary via a summarization action step. Mechanical flows
    (project_ops) build the report directly from returns data.

    Lifecycle: reports accumulate on a goal while it is incomplete.
    Once the goal completes, the archive sweep RELOCATES them (with any
    failed_attempts) to .agent/archive/goals/<goal_id>.jsonl — append-
    only, never deleted; the behavioral-mining substrate — and the goal
    keeps reports_archived/attempts_archived counters. See
    agent/persistence/archive.py.
    """

    flow: str  # which flow produced this ("file_ops", "interact", etc.)
    status: str  # "success" | "failed" | "partial"
    summary: str  # what happened, in natural language
    headline: str = (
        ""  # one-line ~10-15 word summary for before/after diffing across retry cycles
    )
    files_affected: list[str] = Field(default_factory=list)
    checks_passed: list[str] = Field(default_factory=list)
    checks_failed: list[str] = Field(default_factory=list)
    # The failed checks typed, one entry per finding: what the gate decides on
    # (agent/check_policy.py). checks_failed keeps their display names.
    check_findings: list[CheckFinding] = Field(default_factory=list)
    terminal_output: str = ""
    recommended_flow: str = ""  # "file_ops" or "project_ops", set by diagnose_issue
    # Phase A (patch redesign) — structured operation spec from the flat
    # diagnosis schema. The dispatcher reads target_file/target_symbol
    # directly rather than parsing the prose summary. Empty defaults keep
    # non-diagnose reports clean.
    target_file: str = ""
    target_symbol: str = ""
    # Multi-symbol patching (505 round). When a diagnosis involves
    # changing a contract that crosses symbol boundaries (rename an
    # attribute, change a method signature, restructure a dataclass),
    # the diagnosis can now emit a list of co-dependent symbols that
    # must change alongside ``target_symbol`` to
    # keep the contract consistent. file_ops threads these into
    # patch's rewrite_queue so all related symbols are rewritten in
    # one atomic batch, with each rewrite seeing the prior rewrites'
    # final bodies as context. Empty list means the change is
    # genuinely local to ``target_symbol`` — the default for all
    # reports that don't come from diagnose or don't surface related
    # symbols.
    related_symbols: list[str] = Field(default_factory=list)
    change_spec: str = ""
    # "fix" | "enhancement" | "new_file" | "module_fix" (diagnose only)
    diagnosis_kind: str = ""
    # Structured module-fix declaration: the exact literal module-level line to
    # insert when diagnosis_kind == "module_fix" (a missing import, a script's
    # shebang, a `source`/`set` line — e.g. "from commands import
    # InventoryCommand" or "#!/usr/bin/env bash"). file_ops routes on this — no
    # heuristic extraction from prose. Empty for all other kinds.
    module_statement: str = ""
    # What the module fix does with module_statement (ModuleOperation). For
    # remove and replace the statement is the line as the file holds it now.
    module_operation: ModuleOperation = "add"
    # Acceptance veto (operator, 2026-08-07). True when this failed interact
    # report's behaviour PASSED (goal_met) and only the deterministic replay
    # check vetoed. The checks were conceived as a replay guard, not a
    # testing standard — a veto is never evidence of a code defect, so the
    # sweep dispatches a plain retest instead of a diagnosis.
    acceptance_vetoed: bool = False
    # Edit refused (FIX_LIST tier_20260924 §11.4). True when this failed
    # file_ops report wrote NOTHING because the dispatch's shape was refused
    # before any model ran — rewrite's size gate ("a symbol-scoped fix is
    # required"). A refusal is not a fix attempt: the sweep neither books it
    # as one nor lets it replace the play-test as the next diagnosis's
    # "What happened". A bail (a patch that did not apply) is NOT this — a
    # bail did target a diagnosed symbol, and it keeps counting.
    edit_refused: bool = False
    # Conclusion rejected (FIX_LIST tier_20260924 §20.2). True when this
    # failed diagnose report ended because the conclusion named, again after
    # being told, a target the project does not hold. Unlike a diagnosis
    # that never started (infrastructure), this round RAN and produced
    # nothing usable: the sweep books it as an attempt, so repeated
    # rejections reach the stuck-goal escalation instead of spinning.
    conclusion_rejected: bool = False
    # A contradiction the diagnosis stood by (§16.6): a test it says is
    # failing passed when run at conclude time. The conclusion was accepted
    # — one run is a challenge, not a verdict — and this is the record,
    # also appended to `summary` so the fixer and the next seed read it.
    contradiction: str = ""
    # Verdict lost (FIX_LIST tier_20260924 §6.1). True when this failed
    # interact report has NO verdict: the evaluation turn produced no answer
    # (an over-window prompt, a busy pool, a degenerate generation) and the
    # session's behaviour was never judged. Not evidence of a defect — the
    # sweep retests instead of diagnosing, up to a bound (mission_actions.
    # _unjudged_play_tests), and the summary names the cause.
    verdict_lost: bool = False
    # The flow crashed before it could report (agent/loop.py crash_return
    # wrote this report in its place). It says nothing about the goal: the
    # sweeps work from the goal's last play test, and attach_directive_report
    # books the round as an attempt, the one place that does.
    crashed: bool = False
    # The edit whose failed checks this diagnosis is about, when file_ops ran
    # it in the edit's own dispatch (note_failed_edit): the dispatch hands
    # back the diagnosis alone, so attach_directive_report books the edit as
    # the goal's failed attempt from here.
    failed_edit: "FailedAttempt | None" = None
    # No turns (operator, 2026-12). True when this failed interact report's
    # session ended with nothing played, so there was nothing to judge.
    # attach_directive_report books the round as an attempt. The sweep then
    # diagnoses, unless the terminal itself never started (below).
    no_turns: bool = False
    # Why the play test's terminal did not start, in the terminal server's
    # words; "" when it did. Nothing ran, so it says nothing about the
    # program, and the same dispatch would meet the same terminal: the
    # functional sweep parks the mission with it (_park_unjudged).
    terminal_failure: str = ""
    # Retest verdict (2026-08-06, the Stone Guard case). When diagnosis
    # concludes the CODE is correct and the SESSION never exercised the
    # behavior (recommended_flow == "retest"), this carries the concrete
    # steps a charter needs to reach the untested state — authored by the
    # diagnostician, the only party holding code + data + transcript at
    # once (the charter author never sees code, so cross-file arithmetic
    # like "guard 25 HP ÷ attack_power 10 = 3 strikes" is uncomputable
    # at charter time). Empty for every other verdict.
    test_guidance: str = ""
    timestamp: str = Field(default_factory=_now_iso)


# ── Goals ─────────────────────────────────────────────────────────────


#: The code pipeline's stages that file goals. A new stage adds itself here, which is
#: also the record of who does. (The scraper's goals carry origins of their own and no
#: ``filed``.)
GoalOrigin = Literal[
    "design",
    "directive",
    "quality_gate",
    "polish_gate",
    "test_gate",
    "create_backfill",
]


def made_by(by: str, round_: int | None, at: str) -> str:
    """The step that filed a goal, asked something of one, or proposes one, as a model
    or a tester reads it."""
    session = f"consumer session, round {round_}"
    if by == "polish_gate" and round_:
        return session
    if by == "directive":
        return "directive planner" + (f", from {session}" if round_ else "")
    if by == "quality_gate":
        return f"quality gate of {at[:16].replace('T', ' ')}"
    if by == "design":
        return "mission's first design"
    return by.replace("_", " ")


class Filed(BaseModel):
    """Who filed a goal, when, and from what. Written once, by the factory
    (agent/goal_factory.py); read by goal admission (agent/goal_admission/view.py)."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    by: GoalOrigin
    at: str = Field(min_length=1)
    #: The consumer round behind the goal (MissionState.polish_entries), also when the
    #: directive planner filed it from that round's design question. None: there is none.
    round: int | None = Field(default=None, ge=1)
    #: The finding in the words it was reported in, where the goal's own sentence is a
    #: rewording of it. None: the goal was filed from no finding, or states it itself.
    finding: str | None = Field(default=None, min_length=1)


class AddedCriterion(BaseModel):
    """Something asked of a goal after it was filed. Written only by goal admission
    (agent/goal_admission/obligations.py)."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    #: What a tester must see besides, readable without what it came from.
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    #: Who asked for it, when, in which consumer round and for what finding: as on
    #: ``Filed``.
    by: GoalOrigin
    at: str = Field(min_length=1)
    round: int | None = Field(default=None, ge=1)
    finding: str | None = Field(default=None, min_length=1)


class GoalRecord(BaseModel):
    """A project goal — functional capability or structural deliverable.

    Goals ARE the plan. The director reasons at the goal level: which
    capability to advance, whether an approach is working, when to
    redesign vs retry.

    Derived by design_and_plan in two passes:
      1. Deterministic structural goals from architecture modules
      2. Inference-derived functional goals from objective + architecture

    Structural goals have associated_files linked to architecture ModuleSpecs.
    Their completion gate checks files exist, exports match, imports match.

    Functional goals describe user-facing capabilities with no direct file
    association. They are verified by behavioral testing (interact flow)
    and director judgment.

    Reports accumulate as flow_directive dispatches complete work against
    this goal. The director sees per-goal progress narratives.
    """

    id: str = Field(default_factory=_new_id)
    # The HEADLINE: one line naming the expected behaviour. Logs, notes,
    # dedup keys and one-line listings use it as it is.
    description: str
    # What a session must show for a functional goal to count as passed:
    # the user's input through the program's own interface, the program's
    # answer, the state afterwards, and what must no longer be possible
    # (operator, 2026-12-19: "the focus should split between a headline
    # expected behavior ... then have a detailed description of what
    # qualifies as a pass according to the architectural plan"). One-line
    # headlines alone passed on their narrowest reading: a healing item
    # usable only by an id the game never prints, a boss "phase two" that
    # changed nothing. Written by the model that makes the goal, from what
    # it has: goal derivation from the architectural plan and the objective,
    # the directive planner from the direction and the architecture, polish
    # triage from the consumer's session (operator, 2026-12-19: "extending
    # the descriptions to the other consumers with appropriate context
    # provided, like the consumer session"). Empty for goals no model
    # writes (agent/goal_factory.py says which and why).
    # Put to a model through statement(), never on its own.
    pass_criteria: str = ""
    # What was asked of the goal since, each with its source. A list of its own:
    # pass_criteria is replaced when a consumer reports the goal's finding again.
    added_criteria: list[AddedCriterion] = Field(default_factory=list)
    # Archive counters (agent/persistence/archive.py): how many reports/
    # failed attempts were RELOCATED to .agent/archive/goals/<id>.jsonl on
    # completion. Additive defaults keep old mission.json files loading;
    # readers that mean "was work ever attempted" must check list OR
    # counter (see batch_attempted).
    reports_archived: int = 0
    attempts_archived: int = 0
    # How often the quality gate has failed with this goal's finding since the
    # gate last passed (_GATE_GOAL_REOPEN_CEILING bounds it). Its own field
    # because the goal completes every round, and the archive sweep then
    # takes its attempts. MissionState.pass_quality_gate clears it.
    gate_failures: int = 0
    # A triage burst (diagnose_batch) has looked at this structural goal once.
    batch_triaged: bool = False
    # The failed creation rounds a structural goal's missing file had when the
    # mission last parked on it (mission_actions._bounded_creation): a resumed
    # mission tries it once more before it parks again. 0 = never parked.
    creation_parked_at: int = 0
    # Dispatches that fixed nothing since this quality goal last opened (a
    # failed edit, a crash): the sweep's bound on one round
    # (_QUALITY_ROUND_EDITS), apart from the gate's own count above.
    round_failures: int = 0
    # Stamped by reopen() on a goal the archive sweep had not reached yet, and
    # by the archive sweep each time it relocates this goal's records (which only
    # happens while status == "complete") — i.e. approximately the
    # goal's most recent completion. Forensics field: a later reopen empties
    # reports and flips status, and without this stamp the final mission.json
    # of a wall-clock-cut run is indistinguishable from a never-verified goal
    # (gemma-4 greenfield run, 2026-07-23: 5 full fix-and-pass cycles read as
    # "never touched").
    last_completed_at: str = ""
    # "quality" goals are discovered by the quality gate (origin="quality_gate")
    # for issues with no clean interact re-test — they complete on a successful
    # patch (action_quality_sweep_next). functional/structural goals keep their
    # existing verification (interact / file+export gate).
    # "discovery"/"extraction" are scraper-set types (per-aspect paper
    # discovery; corpus acquire+catalog). Code_core sweeps filter by
    # equality, so the new literals are inert in the code pipeline.
    type: Literal[
        "structural",
        "functional",
        "quality",
        "discovery",
        "extraction",
        "pdf_extract",
        "task_exec",
        "fig_review",
        "curate",
        # Corpus-shape milestones (agent/milestones.py, 2026-10-10): measured on
        # the ACCEPTED corpus each controller cycle; `milestone` holds the spec.
        "milestone",
    ] = "structural"
    milestone: dict = Field(default_factory=dict)
    status: Literal["incomplete", "complete"] = "incomplete"
    associated_files: list[str] = Field(default_factory=list)
    reports: list[DirectiveReport] = Field(default_factory=list)
    # Reports no sweep acts on any more (reopen(), a play test whose terminal
    # never started), held here until the next archive sweep relocates them.
    retired_reports: list[DirectiveReport] = Field(default_factory=list)
    failed_attempts: list["FailedAttempt"] = Field(default_factory=list)
    # Cumulative ledger of symbols traced across this goal's diagnosis rounds
    # (union, refreshed at every conclude). Measured on the 10h muse arm
    # (2026-08-16): 71% of ALL investigate turns were REPEAT rounds, and on
    # the worst charter 69% of repeat-round traces re-traced symbols already
    # traced earlier — each fresh diagnosis session rebuilt the same mental
    # map blind. The seed renders this so round N+1 starts from the ledger.
    # Cleared with failed_attempts when the goal completes (archive.py).
    diagnosis_traced: list[str] = Field(default_factory=list)
    # Names a diagnosis round asked to trace that are NOT in the project
    # (FIX_LIST tier_20260924 §20.1): a file:symbol the trace could not
    # resolve, where the model was shown the file itself instead. Kept apart
    # from the ledger above, which used to absorb them as "already traced" —
    # six invented engine.py methods rode that ledger into a later round's
    # seed as facts, and the conclusion targeted one of them. Union across
    # rounds; cleared with the ledger on completion.
    diagnosis_unresolved: list[str] = Field(default_factory=list)
    interaction_mode: Literal["deterministic", "exploratory"] | None = None
    # Provenance: "design" (planned at build time) vs "quality_gate" (harvested
    # from a gate finding). finding_signature is the normalized finding text —
    # dedups goal CREATION (don't recreate an existing finding's goal) and lets
    # the harvester re-open a completed goal whose finding the gate re-reports
    # (the fix didn't hold). See action_harvest_quality_findings. It also says
    # whether the description states a defect (agent/goal_wording.py).
    origin: str = "design"
    finding_signature: str = ""
    # None: made before 2026-12-31, or not by the factory.
    filed: Filed | None = Field(default=None, frozen=True)
    # Times a COMPLETED goal was reopened by its OWN `shape|` deterministic
    # signature — i.e. the program's behavior PASSED (goal completed) but the
    # shape-check keeps re-flagging it: a probable open-map / under-sampled-
    # exemplar false positive. At the K=2 threshold the harvester suppresses
    # it (leaves the goal complete) instead of reopening. A real key rename
    # breaks behavior → the goal never completes → this never increments, so
    # rename detection is preserved. See action_harvest_quality_findings.
    shape_refutes: int = 0
    # Verify-before-harvest: the probe-verified reproduction sequence (stdin
    # lines typed into the running program; launch implicit) and the judge's
    # evidence. Diagnose starts from the exact failing sequence, and the
    # post-fix interact re-test replays it.
    repro_commands: list[str] = Field(default_factory=list)
    verification_evidence: str = ""
    # Structural import gate: set once a structural goal's import failure has
    # been surfaced to the model for a fix-or-defer decision, so it isn't
    # re-litigated (prevents looping on an expected first-pass cross-module
    # import). The check policy reads it: agent/check_policy.py REVIEW_FLAGS.
    import_reviewed: bool = False
    # Structural lint gate: the same one-pass contract as import_reviewed, for
    # lint. Linting used to block HARD — every finding had to be fixed or the
    # file never cleared the structural gate — until a model hit a ruff error it
    # could not actually fix and looped until the backstop. The reaction was to
    # make lint purely advisory, which overshot: a real defect
    # (F821 Undefined name) was recorded, ignored, and the goal closed, so it
    # resurfaced in the functional phase at diagnose-loop cost instead of being
    # a one-line fix at write time. This is the middle path — ASK once, accept
    # whatever comes back — so an unfixable finding costs one cheap look rather
    # than a run. Codes that block until fixed (F821...) are not bounded by it:
    # flows/shared/check_policy.cue.
    lint_reviewed: bool = False
    # Brownfield "absent = the task" marker. A functional goal that names a
    # capability planned as a new one, to be BUILT (not verified or
    # bug-fixed). A belief, not a fact: another goal's edit can build it, so
    # its first play test looks for it, and one that finds it completes the
    # goal and clears this. Set by the directive planner
    # (action_derive_directive_goals);
    # the functional sweep routes it to an absence-aware explore-and-build
    # interact session (charter_mode="explore") on first dispatch, instead of
    # the default "test this capability works" verification. Composes with
    # interaction_mode="exploratory". See action_functional_sweep_next.
    capability_absent: bool = False
    # A DOCUMENTATION REMEDY (polish triage's "docs" route): the product
    # already does what the person wanted, and its shipped documentation or
    # its own help already says how, but the person could not find it. The
    # change is to what the product TELLS its user (the README or another
    # shipped document, the help text, or one pointer to the help), not to
    # what it does, and the pass description is checked by reading: the
    # document by its path, or the program's help output. statement() marks
    # it (DOCS_REMEDY_MARKER), and the play-test's charter author and
    # evaluator and the regression-check derivation read a shipped document
    # as part of the session only for a goal so marked. Before, every polish
    # remedy was program behaviour: qwen3.8's open polish arm (2026-12-21/22)
    # came to print its combat commands on every combat turn while its README
    # and `help` already listed them.
    docs_remedy: bool = False
    # Set when the design pass decided a contention between this goal and
    # another against it (agent/reopen_pairs.py): the id of the goal that
    # governs, or "directive" when the decision was a behaviour neither goal
    # stated. The goal is closed, its checks are retired, and it no longer
    # counts as a behaviour the product commits to.
    superseded_by: str = ""
    # Per-goal grounded acceptance checks (ops port — TaskState.completion_criteria
    # analog): [{command, name, required}] shell checks derived ONCE per goal,
    # grounded in the explored session (interact's derive_acceptance step), then
    # run each verification pass. A TIGHTENER on the LLM evaluator's goal_met —
    # never the sole certifier, and optional (empty = evaluator-only, the
    # pre-port behavior). acceptance_grounded is the one-shot guard.
    acceptance_checks: list[dict] = Field(default_factory=list)
    acceptance_grounded: bool = False
    # Derivation attempts that ended with ZERO armed checks (nothing parsed,
    # or every candidate dropped by the validate-on-create probe). Grounding
    # used to be claimed even then ("the evaluator judges alone thereafter"),
    # which dressed verdict-only goals as verified: on the qwen3.8 polish
    # campaign every goal a later consumer entry re-reported was grounded-
    # empty, and none of the check-carrying ones were. Now an empty derive
    # does NOT ground; it increments this counter, and the gate stops asking
    # at the cap — the same terminal state, reached honestly and visibly.
    acceptance_derive_attempts: int = 0
    # Set ONLY when the regression sweep reopened this goal because a required
    # acceptance check actually FAILED — never by the pre-emptive structural
    # reopen. It is the in-episode proof of discrimination that
    # acceptance_grounded is otherwise a proxy for: the check demonstrably
    # went red on the regression, so if it goes green after the repair it has
    # earned the right to re-close the goal even when grounding was reset.
    # Without it the sweep is a one-way ratchet — the same check is trusted to
    # DESTROY verified state and not to RESTORE it, so the goal can only ever
    # leave the reopened state through an LLM play-test (qwen3.8 completion
    # run, 2026-08-21: two boss goals whose checks passed within seconds of
    # the repair still went down interact -> failed on tester error -> diagnose).
    regression_check_failed: bool = False
    # Regression disarm-on-refute (mirrors shape_refutes, but per-check): times
    # each acceptance check has been REFUTED BY BEHAVIOR — the evaluator returned
    # goal_met=true while this exact required check failed. Keyed by the check's
    # command string. At _ACCEPTANCE_DISARM_K the check is removed from
    # acceptance_checks (a brittle / stateful / intentionally-edited check the
    # behavior contradicts). A real regression keeps behavior failing →
    # goal_met=false → this never increments, so real-break detection is
    # preserved. See action_reconcile_acceptance / action_regression_sweep.
    acceptance_conflicts: dict[str, int] = Field(default_factory=dict)
    # Bidirectional regression sweep (auto-complete the blast radius). Set when
    # a goal is reopened WITH regression provenance: by action_regression_sweep
    # (a deterministic check de-certified an already-grounded goal) and by
    # _reopen_structural_goal (a diagnosis named the goal's file for a fix
    # edit — functional sweep / fix-target resolution). Marks the goal
    # auto-complete-eligible: a later PASSING check RE-certifies a known-good
    # state (not a fresh certification). Cleared on any completion
    # (auto-complete, or interact success — so a later reopen by another
    # provenance can't inherit stale eligibility).
    regression_reopened: bool = False
    # Flip-flop guard: set True on auto-complete. On the next reopen the sweep
    # sets regression_reopened = not regression_autocompleted, so a goal that
    # already auto-completed once and breaks AGAIN is forced down the interact
    # path (which can reach reconcile_acceptance to disarm a genuinely flaky /
    # nondeterministic check). Reset on interact-success completion.
    regression_autocompleted: bool = False
    # Stuck-goal external search (ops port — TaskState.search_findings analog):
    # exa hits surfaced into the diagnose seed as NEW INFORMATION once a goal
    # has looped (len(failed_attempts) >= 2). One-shot sentinel — set once
    # (even to the no-results marker) so the gate never re-searches.
    search_findings: str = ""
    # WHO WROTE search_findings. Since the 2026-08-07 escalation port the field
    # holds an escalation's summary, not web hits, yet the diagnose seed kept
    # labelling it "(web search)" — fresh outside information. A wrong
    # escalation conclusion then read as independent evidence (FIX_LIST
    # tier_20260924 §8.3). Writers set this ("stuck-goal escalation",
    # "common-cause escalation"); the seed labels the block from it.
    search_findings_source: str = ""
    # Repair test loop (Phase B.5): for a repair-profile functional goal, the
    # repo's OWN failing tests are the goal's ground truth. Derived once
    # (pipeline_actions.derive_repair_tests): {command, test_files, failing_nodes,
    # collect_ok, derived}. command is the pytest invocation dispatched
    # deterministically (interact run_command); failing_nodes seed the diagnose
    # "how the code is called" section; collect_ok is the collection-floor
    # baseline stand-down (a suite that couldn't collect at baseline can't
    # indict an edit). Empty when no suite matched — falls back to the LLM
    # evaluator (pre-B.5 behavior).
    repair_tests: dict = Field(default_factory=dict)
    # Should-raise repair contract (deterministic-evaluator support). Set by the
    # diagnose CONCLUDE when a fix's success criterion is that some input the
    # code CURRENTLY accepts must instead be REJECTED by raising (input
    # validation, a guard clause) — the exception type, e.g. "ValueError". The
    # deterministic retest evaluator then treats that exception's presence in
    # the output as the PASS signal rather than blanket-failing on the exception
    # token (the flask should-raise false-fail). Refreshed on every re-diagnose
    # (cleared when the conclusion is no longer a should-raise). Empty (the
    # default) = no raise expected; an exception in the output fails as before.
    expected_error: str = ""
    # Retest verdict (2026-08-06). Diagnosis-authored charter steps for
    # reaching the behavior the last session failed to exercise — persisted
    # here because the diagnose flow context is gone by charter time; the
    # retest directive builder reads it back into every future re-test.
    # Refreshed on each retest verdict, cleared when a later diagnosis
    # returns a code/data fix (the guidance described a session, not the
    # goal). retest_count is pure telemetry: the original _RETEST_MAX=2 cap
    # was removed (operator, 2026-08-07) after its fall-through spent rounds
    # editing code the diagnosis had just certified correct — an honest
    # retest verdict is now honored every time it arrives with guidance.
    test_guidance: str = ""
    retest_count: int = 0
    # CONSECUTIVE honored retest verdicts with no intervening fix attempt
    # (operator rule, 2026-08-28). retest_count is monotonic telemetry; this
    # is the streak the escalation gate reads. Incremented beside both
    # retest_count sites; reset when a fix attempt lands for the goal
    # (file_ops/project_ops sweep handlers) or its check passes in a sweep
    # (recomplete / verify-only recert) — NOT on completion: the tmp_cleaner
    # incident loop completed and reopened each round, and the streak must
    # survive that to ever reach the gate. At _RETEST_STREAK_ESCALATE the
    # search gate escalates with an environment-suspicion brief: honest
    # retests + a failing required check + no code change fingerprints a
    # broken harness, not broken code (15 goals, ~225-cycle self-heal).
    retest_streak: int = 0
    # Stuck-goal escalation (operator, 2026-08-07: "replace the current
    # [deep_search] path with the full escalation path — that was the
    # original intent when it was built"). The gate fires when a goal has
    # accumulated 2 failed attempts and re-fires every 2 further attempts;
    # each fire runs the full escalate flow (read/run/write/consult REACT
    # loop). On the THIRD escalation the boss consult is forced — two
    # self-recoveries without resolution mean direction, not more tooling.
    escalation_count: int = 0
    last_escalation_attempts: int = 0
    # TDD repair loop (2026-08-09). The acceptance checks above are derived
    # AFTER a passing session from its transcript — session REPLAY, which
    # cannot own its own preconditions: hy3 produced `test -f save.json`
    # against a file our own pre-session flush deletes, and the quit goal
    # reached retest_count 51 rechecking a behaviour that never broke. An
    # authored test is written at the ONE moment a negative control exists —
    # while the code is still broken — and is kept only if it was probed RED
    # from a cold workspace, twice, leaving nothing behind.
    # {path, command, language, red_rc, red_evidence, timeout}. Empty = no
    # authored test (the derived checks stay in charge, pre-TDD behaviour).
    authored_test: dict = Field(default_factory=dict)
    # Authoring attempts spent on this goal (the gate stops at 2): a model
    # that cannot write a red test twice will not on the third try, and each
    # attempt costs an in-session inference on the repair path.
    authored_test_attempts: int = 0

    def reopen(self) -> None:
        """Open a completed goal again, for a new round of work.

        The reports of the round it completed on leave ``reports`` (for the
        archive, by way of ``retired_reports``). The sweeps act on the
        LAST report, and the archive sweep takes a completed goal's reports
        only at the start of the next controller pass: a goal reopened in the
        pass it completed in would be completed again at once by its old
        "edit succeeded" or "play test passed", with no work done. The
        completion itself stays on record (``last_completed_at``), which is
        what lets a reopened structural goal be certified again by its checks
        alone."""
        if self.reports and not self.last_completed_at:
            self.last_completed_at = _now_iso()
        self.retired_reports += self.reports
        self.reports = []
        self.status = "incomplete"

    def statement(self) -> str:
        """The goal as a model is given it to achieve or to judge: the
        headline, and under it the labelled pass description when the goal
        has one, with the criteria added since (requirements). A goal with
        neither is its headline alone.

        The play-test directive carries this whole, so the charter author,
        the evaluator (interact's eval_objective) and the regression-check
        derivation all read the same pass description. The block's label is
        the name interact/charter_function and interact/evaluate_rules use
        for it. A documentation remedy is marked under the headline
        (DOCS_REMEDY_MARKER), by the name the same prompts use for it."""
        return goal_statement(
            self.description, self.requirements(), docs_remedy=self.docs_remedy
        )

    def requirements(self) -> str:
        """All a session must show for the goal: its pass description, and under it
        what was asked of the goal since, each with who asked."""
        asked = [
            f"Also asked for, by the {made_by(c.by, c.round, c.at)}: {c.text}"
            for c in self.added_criteria
        ]
        return "\n".join(filter(None, [self.pass_criteria, *asked]))


#: The line statement() puts under the headline of a documentation remedy
#: (GoalRecord.docs_remedy). Its name, DOCUMENTATION REMEDY, is the one the
#: play-test's charter, evaluator and regression-check prompts give their
#: rules for it by.
DOCS_REMEDY_MARKER = (
    "---DOCUMENTATION REMEDY: this goal changes what the product tells its "
    "user (its shipped documentation, its help text, or one pointer to its "
    "help), not what the product does---"
)


def goal_statement(
    headline: str, pass_criteria: str, *, docs_remedy: bool = False
) -> str:
    """A headline and its labelled pass description, as a model reads them
    (GoalRecord.statement), a documentation remedy marked under the
    headline. Also how a polish finding routed to design carries its pass
    description into the directive the planner decomposes, so the planner
    reads it under the same label as every other model."""
    criteria = str(pass_criteria or "").strip()
    lines = [headline]
    if docs_remedy:
        lines.append(DOCS_REMEDY_MARKER)
    if criteria:
        lines += [
            "---PASS DESCRIPTION (what a session must show for this goal "
            "to count as passed)---",
            criteria,
            "---END PASS DESCRIPTION---",
        ]
    return "\n".join(lines)


class FailedAttempt(BaseModel):
    """Record of a fix attempt that was rejected or failed.

    Accumulated on a GoalRecord when file_ops bails (editor determines
    the target file doesn't need changes) or when a fix attempt fails.
    Cleared when the goal transitions to 'complete'.

    The diagnose_issue flow receives these as context so it can avoid
    recommending the same approach again.
    """

    target_file: str
    target_symbol: str = (
        ""  # added 2d7 round: the specific symbol the patch targeted, if any — lets diagnose's ## Prior attempts section see "function X has been patched 3 times without effect, try a different function"
    )
    flow: str  # "file_ops", "project_ops"
    reason: str  # bail reason or error summary
    diagnosis_summary: str  # the diagnosis that led to this attempt
    # The round crashed (DirectiveReport.crashed): it counts, and it is no
    # evidence about its target or about the goal's authored test.
    crashed: bool = False
    pre_headline: str = (
        ""  # headline from the interact that triggered this attempt's diagnose cycle — captures the test's state *before* the patch, enabling before/after comparison when the fix doesn't hold
    )
    timestamp: str = Field(default_factory=_now_iso)


# ── Notes ─────────────────────────────────────────────────────────────


#: Note tags that warn the operator: a fault of the run that only the operator
#: can fix (``token_limit``: a step's reply was cut at its token limit;
#: ``polish_triage``: a polish entry's findings could not be triaged and none
#: was filed; ``contested_goals``: two goals reopen each other and the design
#: pass could not decide between them, so both are held; ``gate_blocked``: a
#: completion gate could not run, or failed on something no sweep can work on,
#: and the mission was parked). Every other note is
#: a working note for the agent. `mission status` lists the newest notes
#: carrying one of these under "Warnings".
OperatorWarningTag = Literal[
    "token_limit", "polish_triage", "contested_goals", "gate_blocked"
]
OPERATOR_WARNING_TAGS: tuple[str, ...] = get_args(OperatorWarningTag)
#: How a ``gate_blocked`` note opens; the cause follows.
PARKED_NOTE = "The mission is parked and is not complete. "


class ReopenEvent(BaseModel):
    """One regression-sweep reopen of a goal after work on another: the check
    that failed and what it printed (agent/reopen_pairs.py)."""

    timestamp: str = Field(default_factory=_now_iso)
    check: str = ""
    check_name: str = ""
    return_code: int | None = None
    # The tail of what the failing run printed (stderr, else stdout).
    output: str = ""


class ReopenPair(BaseModel):
    """How many times work on one goal (the trigger: the goal the dispatch
    that edited was for) made the regression sweep reopen another. Counted
    where the sweep reopens, never parsed from notes (notes are archived past
    100). At agent.reopen_pairs.REOPEN_PAIR_TRIGGER the pair is HELD: the two
    goals are one design question, which the design pass (the replan flow)
    answers before either is worked again; the sweep no longer reopens
    either against the other, no sweep dispatches either, and the phase
    ladder does not count them.

    state: ``counting`` below the trigger; ``held`` waiting for the design
    pass; ``resolved`` the design pass decided (``governing`` names the goal
    whose behaviour the product keeps, or ``directive`` when it decided a
    behaviour neither goal stated) and the losing checks are retired;
    ``unreconciled`` the design pass could not decide: both goals stay held,
    for the operator (a ``contested_goals`` warning), and are not asked
    about again."""

    trigger_goal_id: str
    reopened_goal_id: str
    count: int = 0
    events: list[ReopenEvent] = Field(default_factory=list)
    state: Literal["counting", "held", "resolved", "unreconciled"] = "counting"
    governing: str = ""
    # The design pass's account: what the product should do (resolved), or
    # why it could not decide (unreconciled).
    decision: str = ""


# ── Goal admission (agent/goal_admission/) ────────────────────────────


class Proposal(BaseModel):
    """A goal as a step would file it, before it is one."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    description: str = Field(min_length=1)
    type: Literal["functional", "quality"]
    origin: GoalOrigin
    signature: str = Field(min_length=1)
    at: str = Field(min_length=1)
    #: As on ``Filed``: the consumer round behind it, and the finding as reported.
    round: int | None = Field(default=None, ge=1)
    finding: str | None = Field(default=None, min_length=1)
    pass_criteria: str = ""
    docs_remedy: bool = False
    associated_files: list[str] = Field(default_factory=list)
    repro_commands: list[str] = Field(default_factory=list)
    #: What a probe of the claimed failure printed, when it did not disprove it. It may
    #: have ended before it got there. Empty when no probe was run.
    observed: str = ""


#: ``waiting``: to be asked about. ``held``: it reverses a goal, and the design pass has
#: not ruled. The rest are final: ``filed`` as a goal; the goal it was matched to
#: ``left`` as it is or ``reopened``; a reversal ``declined`` by the ruling, or
#: ``undecided`` because there was none; ``dropped`` by the operator.
ProposalState = Literal[
    "waiting",
    "held",
    "filed",
    "left",
    "reopened",
    "declined",
    "undecided",
    "dropped",
]


class ProposalRecord(BaseModel):
    """One entry of the mission's ledger of proposals. Written only by
    agent/goal_admission/ledger.py, which replaces an entry and never edits it."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    id: str = Field(default_factory=_new_id)
    signature: str = Field(min_length=1)
    origin: GoalOrigin
    #: The proposal's first line.
    sentence: str
    at: str = Field(min_length=1)
    state: ProposalState
    #: Whole while the proposal is undecided; what came of it holds it afterwards.
    proposal: Proposal | None = None
    #: Its proposer takes the behaviour to be missing from the program.
    absent: bool = False
    #: The goal an earlier report under the same signature was matched to. The model is
    #: not asked about such a one again.
    repeats: str = ""
    #: Why the last asking gave no decision.
    fault: str = ""
    #: The reply as accepted (agent/goal_admission/contract.py), whatever its fields.
    verdict: dict[str, Any] | None = None
    #: The goal filed, or the goal it was matched to.
    goal_id: str = ""
    #: Who decided. ``admission``: the step, by the model's reply or by an earlier
    #: decision on the same signature, and the design pass where it was a reversal.
    #: ``operator``: by hand (`mission proposals`), with no verdict of a model's.
    decided_by: Literal["admission", "operator"] | None = None
    #: What the design pass said of a reversal, or the operator of a decision by hand.
    ruling: str = ""
    decided_at: str = ""

    @model_validator(mode="after")
    def _state_says_what_is_held(self) -> "ProposalRecord":
        undecided = self.state in ("waiting", "held")
        if undecided != (self.proposal is not None):
            raise ValueError(f"a {self.state} entry and its proposal do not agree")
        hand = self.decided_by == "operator"
        if hand and self.state not in ("filed", "dropped"):
            raise ValueError(f"an operator files or drops, not: {self.state}")
        decided = self.state != "waiting"
        needed = {
            "decided_by": decided,
            "decided_at": decided,
            "verdict": decided and not hand,
            "goal_id": decided and self.state != "dropped",
        }
        for field, there in needed.items():
            if bool(getattr(self, field)) != there:
                raise ValueError(f"a {self.state} entry and its {field} do not agree")
        if self.state == "dropped" and not hand:
            raise ValueError("only the operator drops a proposal")
        return self


class ConsumerSession(BaseModel):
    """The last consumer round that led to proposals, for the step that compares them
    with the goals and for the planner's proposals made from it."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    round: int = Field(ge=1)
    #: What the person typed and what the program printed.
    transcript: str
    #: The findings of the round that went to the design pass, as they were reported.
    designed: list[str] = Field(default_factory=list)


class NoteRecord(BaseModel):
    """A persistent observation recorded by the agent.

    Notes capture learnings, observations, discovered requirements, and
    other durable information that should inform future tasks.
    """

    id: str = Field(default_factory=lambda: _new_id()[:8])
    content: str
    # task_learning / dependency_identified PRUNED 2026-08-02: zero writers,
    # zero archived uses (audited). The coercion validator below maps any
    # retired/unknown category to "general" so old mission.json files load —
    # a strict Literal here otherwise makes a whole archive unreadable
    # (manager.load raises PersistenceError on the first bad note).
    category: Literal[
        "general",
        "codebase_observation",
        "failure_analysis",
        "requirement_discovered",
        "approach_rejected",
        "lint_warning",
        "architecture_blueprint",
    ] = "general"
    tags: list[str] = Field(default_factory=list)
    source_flow: str = "unknown"
    timestamp: str = Field(default_factory=_now_iso)
    # The queue Event this note records (an operator's `mission message`): the
    # note the CLI writes and the one handle_events would write from the event
    # are one note, and an event applied again after a stop adds none.
    event_id: str = ""
    # The import names a dependency-claim note records, sorted
    # (check_declared_dependencies): one note per distinct set, so a re-run
    # with the same finding adds none and a new finding is noted.
    undeclared_imports: list[str] = Field(default_factory=list)

    @field_validator("category", mode="before")
    @classmethod
    def _coerce_category(cls, v: Any) -> str:
        known = {
            "general",
            "codebase_observation",
            "failure_analysis",
            "requirement_discovered",
            "approach_rejected",
            "lint_warning",
            "architecture_blueprint",
        }
        return v if v in known else "general"


class WarningRecord(BaseModel):
    """A deterministic finding that needs repair but has no PTY evidence.

    THE GAP THIS FILLS. The repair cycle has exactly one evidence channel —
    the behavioural session. A failure gets fixed because a session observed
    it. Anything a deterministic check knows (an unaccounted runtime file, an
    unreachable room graph, a cross-module type mismatch) is logged and
    dropped, because nothing routes it to a fixer.

    Found the hard way on 2026-08-05: an 8-hour hy3 run wrote `save.json`
    every session with no `transient_files` declaration, so every behavioural
    test inherited the previous test's state. The flush tripwire named the
    file correctly on every cycle and prescribed the right fix, and no reader
    could ever see it — the note was tagged to `save.json`, and
    `_filter_notes_for_file` only surfaces a note to whoever is working on
    that file. No goal targets a runtime artifact.

    NOT A NOTE. Notes are a log; this is a queue with a lifecycle, and
    critically `diagnose_issue` strips notes from its session seed
    (diagnosis_session_actions.py, "cross-goal leak in 7e7"). A warning
    travels as flow INPUTS or it does not arrive at all.

    `evidence` is what was OBSERVED, quoted. A thin payload recreates the
    blind-diagnose trap, where a fixer with no evidence opens a session and
    starts guessing.
    """

    id: str = Field(default_factory=lambda: _new_id()[:8])
    # (kind, subject) is the identity a producer re-raises against — e.g.
    # ("unaccounted_runtime_file", "save.json").
    kind: str = "general"
    subject: str = ""
    evidence: str = ""
    prescribed_fix: str = ""
    source_flow: str = "unknown"
    # Same coercion rationale as NoteRecord.category: a strict Literal makes a
    # whole archived mission.json unreadable, because load_mission raises on
    # the first bad record.
    status: Literal["pending", "dispatched", "abandoned"] = "pending"
    attempts: int = 0
    timestamp: str = Field(default_factory=_now_iso)

    @field_validator("status", mode="before")
    @classmethod
    def _coerce_status(cls, v: Any) -> str:
        return v if v in {"pending", "dispatched", "abandoned"} else "pending"


# ── Architecture State ─────────────────────────────────────────────────


class InterfaceContract(BaseModel):
    """A cross-module dependency contract."""

    caller: str
    callee: str
    symbol: str
    signature: str = ""

    # Built raw from LLM output in the same ingest/replan path as ModuleSpec; a
    # foreign repo or terse model can null any of these — or emit a LIST (a
    # brownfield ingest listed every exported symbol in one contract's
    # `symbol`, killing the whole architecture parse on swe-bench-langcodes).
    # Coerce to empty / joined rather than crash the flow (downstream filters
    # empty contracts) — matches the codebase's "tolerate shape, never fail
    # validation mid-cycle" stance.
    @field_validator("caller", "callee", "symbol", "signature", mode="before")
    @classmethod
    def _coerce_interface_str(cls, v):
        if v is None:
            return ""
        if isinstance(v, (list, tuple)):
            return ", ".join(str(x) for x in v if str(x).strip())
        return v


class DataShapeContract(BaseModel):
    """A data format contract between a data file and its consumer.

    Ensures the file that defines data (YAML, JSON) and the code that
    loads it agree on structure. Prevents dict-vs-list mismatches.
    """

    file: str = ""  # the data file path (e.g., "world_data.yaml")
    consumed_by: str = ""  # the code file that reads it (e.g., "loader.py")
    structure: str = (
        ""  # compact shape description (e.g., "rooms: list of {id, name, ...}")
    )
    # A literal MINIMAL VALID INSTANCE of the file (one element per list,
    # every key at every nesting level). Prose structure descriptions go
    # vague exactly where bugs live — nested keys, list-vs-dict choices,
    # internal references — so the exemplar is the checkable contract the
    # data file is written and checked against.
    example: str = ""
    # The design phase's CREATIVE CANON for this file — the hot-temp content
    # brief (entity names, places, relationships) generated in
    # derive_project_goals Pass 1b. Before this field existed the brief was
    # stored only inside a goal-description string, which batch creation
    # never reads — so hy3's construct phase, shown a generic objective and
    # this nameless schema, invented a SECOND canon (Boss Nyx became the
    # Shadow Lord, the moonstone shard an Amulet of Light) and every noun in
    # the design goals diverged from the artifact from hour one. Same gap
    # class as `example` above: a design decision that lived outside the
    # architecture reached no one. The batch blueprint renders this verbatim.
    content_brief: str = ""

    @field_validator(
        "file", "consumed_by", "structure", "example", "content_brief", mode="before"
    )
    @classmethod
    def _coerce_to_str(cls, v: Any) -> str:
        """The architecture LLM sometimes returns lists, dicts, or nested
        structures for fields that should be simple strings."""
        return _llm_str(v)

    @classmethod
    def from_llm_dict(cls, d: dict) -> "DataShapeContract":
        """Construct from raw LLM output dict, handling common variations.

        Handles ``produced_by`` as alias for ``consumed_by``, and
        pre-serializes ``structure`` if it comes back as a dict.
        """
        consumed = d.get("consumed_by") or d.get("produced_by", "")
        example = d.get("example") or d.get("exemplar") or d.get("sample") or ""
        if isinstance(example, (dict, list)):
            # The model emitted the exemplar as structured data rather
            # than a literal snippet — serialize it; YAML parses JSON.
            try:
                example = json.dumps(example, indent=2, default=str)
            except Exception:
                example = str(example)
        return cls(
            file=d.get("file", ""),
            consumed_by=consumed,
            structure=d.get("structure", ""),
            example=example,
        )


class StateShapeContract(BaseModel):
    """A canonical-representation contract for runtime/persisted state.

    Data shapes cover designed INPUT files (world.yaml → loader); state
    shapes cover the EMERGENT contracts that otherwise only exist
    implicitly across symbols: the in-memory state model (e.g. "does
    Room.items hold Item objects or item_id strings?") and the schema of
    state the program persists (save files). Without a written-down
    canonical answer, per-file authors guess independently and diagnoses
    side with whichever consumer crashed most recently — the save/load
    oscillation class (qwen3.5 run: Room.items flipped objects↔ids in
    opposite fixes).
    """

    # What is being contracted, e.g. "GameState.inventory" or
    # "save file JSON" — the name authors and diagnosers will recognize.
    name: str = ""
    # Where the canonical definition lives (e.g. "models.py"), or the
    # file that writes it for persisted state (e.g. "saver.py").
    owner: str = ""
    # Files that must agree with this representation.
    consumed_by: str = ""
    # Compact canonical shape, e.g. "list of item_id strings (never
    # Item objects)" or "{current_room_id: str, inventory: [item_id]}".
    structure: str = ""

    @field_validator("name", "owner", "consumed_by", "structure", mode="before")
    @classmethod
    def _coerce_to_str(cls, v: Any) -> str:
        return _llm_str(v)

    @classmethod
    def from_llm_dict(cls, d: dict) -> "StateShapeContract":
        """Construct from raw LLM output, tolerating field-name drift."""
        return cls(
            name=d.get("name") or d.get("state") or "",
            owner=d.get("owner") or d.get("defined_by") or d.get("file") or "",
            consumed_by=d.get("consumed_by") or d.get("consumers") or "",
            structure=d.get("structure") or d.get("shape") or "",
        )


class ModuleSpec(BaseModel):
    """Specification for a single module in the project architecture."""

    file: str
    responsibility: str = ""
    defines: list[str] = Field(default_factory=list)
    imports_from: dict[str, list[str]] = Field(default_factory=dict)

    # ModuleSpec is built raw from LLM output (unlike its from_llm_dict siblings),
    # so it needs the same shape-tolerance: foreign-repo adoption + varied models
    # emit imports as a bare list, defines as null, etc. Coerce rather than crash
    # derive_directive_goals' replan (the brownfield path).
    @field_validator("file", "responsibility", mode="before")
    @classmethod
    def _coerce_module_str(cls, v):
        return "" if v is None else v

    @field_validator("defines", mode="before")
    @classmethod
    def _coerce_defines(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            return [v]
        if isinstance(v, (list, tuple)):
            return [str(x) for x in v]
        return []

    @field_validator("imports_from", mode="before")
    @classmethod
    def _coerce_imports_from(cls, v):
        """Tolerate imports expressed as a list of module names.

        imports_from is a ``{module: [symbols]}`` map, but models routinely emit
        a bare list (``['numpy']`` — "imports these modules", symbols unnamed) or
        ``null`` (imports nothing). Strict dict validation rejected both and
        looped replan → ingest_workspace. Coerce: list → ``{name: []}`` per entry
        (dict entries merged through), str → ``{s: []}``, None → ``{}``.
        """
        if v is None:
            return {}
        if isinstance(v, str):
            return {v: []}
        if isinstance(v, (list, tuple)):
            out: dict[str, list[str]] = {}
            for item in v:
                if isinstance(item, str):
                    out[item] = []
                elif isinstance(item, dict):
                    out.update(item)
            v = out
        if isinstance(v, dict):
            # Value-shape coercion: models routinely emit a single symbol as
            # a bare string ({"game.items": "Item"}) where list[str] is
            # declared. Strict validation rejected the ENTIRE architecture
            # over exactly this (OLMo 2026-07-23: three such values nuked a
            # well-formed 6k blueprint → the zombie no-architecture mission).
            return {
                k: (
                    list(val)
                    if isinstance(val, (list, tuple))
                    else ([] if val is None else [str(val)])
                )
                for k, val in v.items()
            }
        return {}


class ArchitectureState(BaseModel):
    """Structured, machine-readable architecture blueprint.

    Stored as mission.architecture — NOT as a free-text note.
    Produced by the design_and_plan flow, consumed by dispatch
    and all file-targeting flows for path validation.
    """

    import_scheme: Literal["flat", "package", "relative"] = "flat"
    # The plain command a user types to run the program (interactive
    # programs launch and WAIT — testers and verification probes type
    # into them). Pre-smoke_command architectures overloaded this field
    # with the piped startup-check form; consumers that need launch-and-
    # wait semantics should fall back accordingly when smoke_command is
    # empty.
    run_command: str = ""
    # Non-interactive startup check: launches, exercises imports/setup,
    # exits cleanly within seconds (e.g. `echo quit | python main.py`).
    smoke_command: str = ""
    working_directory: str = "project root"
    init_files: bool = False
    modules: list[ModuleSpec] = Field(default_factory=list)
    creation_order: list[str] = Field(default_factory=list)
    interfaces: list[InterfaceContract] = Field(default_factory=list)
    data_shapes: list[DataShapeContract] = Field(default_factory=list)
    # Canonical runtime/persisted state contracts — see StateShapeContract.
    state_shapes: list[StateShapeContract] = Field(default_factory=list)
    # Files the program CREATES at runtime (saves, caches, logs) — names
    # or fnmatch globs, relative to the working directory. Deterministically
    # deleted after each behavioral test session (interact / quality-gate UX)
    # so one test's side effects can't contaminate the next (the gemma
    # state.json poison class). Never list input data files here.
    transient_files: list[str] = Field(default_factory=list)
    notes: str = ""
    # ── design_gate coherence critique (pre-build blueprint validation) ──
    # Grounded, achievable fix-assertions the adversarial coherence critic
    # produced for THIS blueprint (empty when coherent). Union-merged tighten-
    # only across reconcile loops so a prior-iteration finding is never lost.
    coherence_criteria: list[str] = Field(default_factory=list)
    # One-shot guard: criteria grounded once (mirrors completion_criteria_grounded)
    # so re-critique iterations don't re-ground from scratch.
    coherence_grounded: bool = False
    # Last critic reason (one sentence), surfaced to the reconcile step.
    coherence_reason: str = ""
    # Persisted loop counter — belt-and-suspenders for the in-flow meta.attempt
    # budget guard, in case design_reconcile is ever refactored to tail-call.
    coherence_attempts: int = 0

    @field_validator("import_scheme", mode="before")
    @classmethod
    def _coerce_import_scheme(cls, v):
        """Coerce an out-of-vocabulary import scheme to ``flat``.

        The architecture LLM picks ``import_scheme`` from {flat, package,
        relative}, but a project with no module imports (shell scripts, a
        single file, a non-Python repo) makes it emit ``""``, ``"none"``,
        ``"bash"``, etc. — values the strict Literal rejects, which used to
        crash parse_and_store_architecture mid-cycle. For such projects the
        scheme is irrelevant, so default to ``flat`` rather than fail.
        """
        if isinstance(v, str) and v.strip().lower() in ("flat", "package", "relative"):
            return v.strip().lower()
        return "flat"

    @field_validator("notes", mode="before")
    @classmethod
    def _coerce_notes(cls, v):
        """Tolerate models that emit ``notes`` as structured data.

        Some models (e.g. Mistral) return ``notes`` as a dict
        (``{"design_rationale": "..."}``) or a list instead of a plain string.
        Strict validation used to crash the whole mission at cycle 0 in
        design_and_plan. Coerce any non-string shape into a readable string so
        planning proceeds regardless of how the model framed its notes.
        """
        if v is None:
            return ""
        if isinstance(v, str):
            return v
        if isinstance(v, dict):
            return "; ".join(f"{k}: {val}" for k, val in v.items())
        if isinstance(v, (list, tuple)):
            return "; ".join(str(item) for item in v)
        return str(v)

    @field_validator("run_command", "smoke_command", mode="before")
    @classmethod
    def _coerce_optional_command(cls, v):
        """Treat a null command as 'none known' (empty).

        A foreign or not-yet-runnable repo — e.g. an empty task container the
        agent must still populate (ingest_workspace adopting a brownfield repo)
        — has no run/smoke command, so the architecture LLM emits ``null`` for
        these. The strict ``str`` type rejected ``None`` and crashed
        parse_and_store_architecture's validation; an empty command is the
        correct 'none known' representation (effective_smoke_command already
        falls back accordingly).
        """
        return "" if v is None else v

    @field_validator("working_directory", mode="before")
    @classmethod
    def _coerce_working_directory(cls, v):
        """Same foreign-repo null case: a null working directory falls back to
        the project root rather than failing validation."""
        return "project root" if v is None else v

    @property
    def effective_smoke_command(self) -> str:
        """Startup-check command with pre-contract fallback.

        Architectures persisted before the run/smoke split overloaded
        run_command with the piped startup form — for them run_command
        IS the smoke command. ($ref paths getattr-walk, so flows can
        reference this property directly.)
        """
        return self.smoke_command or self.run_command

    def canonical_files(self) -> list[str]:
        """Return the ordered list of canonical file paths."""
        if self.creation_order:
            return list(self.creation_order)
        return [m.file for m in self.modules]

    def has_file(self, path: str) -> bool:
        """Check if a file path is in the architecture."""
        return any(m.file == path for m in self.modules)


class CoherenceVerdict(BaseModel):
    """The design_gate coherence critic's structured verdict.

    Parsed (degradably) from the critique inference by
    action_ground_design_gate_verdict. Default coherent=True is the
    evidence-based, fail-open stance: a verdict that doesn't clearly assert
    incoherence passes, so the mission is never BLOCKED on critic uncertainty.
    """

    coherent: bool = True
    reason: str = ""
    criteria: list[str] = Field(default_factory=list)

    @field_validator("criteria", mode="before")
    @classmethod
    def _coerce_criteria(cls, v):
        """Tolerate a bare string or null where a list of fix-assertions is
        expected — a single-line critique shouldn't crash grounding."""
        if v is None:
            return []
        if isinstance(v, str):
            return [v] if v.strip() else []
        if isinstance(v, (list, tuple)):
            return [str(x) for x in v if str(x).strip()]
        return []


# ── Dispatch History ──────────────────────────────────────────────────


class DispatchRecord(BaseModel):
    """Record of a completed dispatch — appended by attach_directive_report
    when a flow's DirectiveReport lands; director_overview renders the last 5."""

    cycle: int = 0
    flow: str = ""
    goal_id: str = ""
    target_file_path: str = ""
    result_status: str = ""
    timestamp: str = Field(default_factory=_now_iso)


class WorkspaceLedgerEntry(BaseModel):
    """A cross-cycle record of durable ops-task workspace effects — what a cycle
    installed / created / downloaded / verified — so a later cycle doesn't re-pip
    or rewrite work the container filesystem already holds. The ops-mission analog
    of DispatchRecord; project_ops_workspace_ledger renders a rolling window into
    plan_provision / plan_charter."""

    cycle: int = 0
    kind: str = ""  # "provision" | "session" | "check"
    description: str = ""  # e.g. "installed datasets transformers"
    status: str = ""  # "success" | "failed" | "partial" | "skipped"
    details: dict = Field(default_factory=dict)
    timestamp: str = Field(default_factory=_now_iso)


# ── Mission State ─────────────────────────────────────────────────────


class AspectSpec(BaseModel):
    """One aspect of a research abstract (scraper flow set).

    Aspects are the decomposition unit: each gets a discovery goal and a
    coverage target, and cataloged papers are tagged against them with a
    relevance tier (exact/close/adjacent — coverage counts exact+close).
    """

    name: str
    description: str = ""
    seed_queries: list[str] = Field(default_factory=list)
    coverage_target: int = 10
    # Yield tracking for the discovery stop. A fixed round cap either cuts
    # a productive aspect short or spins a barren one; what actually
    # matters is whether the LAST round found anything. last_have is the
    # candidate count when this aspect was last dispatched, dry_rounds the
    # run of consecutive rounds that added nothing.
    last_have: int = 0
    dry_rounds: int = 0

    @classmethod
    def from_llm_dict(cls, d: dict) -> "AspectSpec":
        """Construct from raw LLM output, tolerating field-name drift."""
        queries = d.get("seed_queries") or d.get("queries") or []
        if isinstance(queries, str):
            queries = [queries]
        try:
            target = int(d.get("coverage_target") or d.get("target") or 10)
        except (TypeError, ValueError):
            target = 10
        return cls(
            name=str(d.get("name") or d.get("aspect") or "").strip(),
            description=str(d.get("description") or "").strip(),
            seed_queries=[str(q).strip() for q in queries if str(q).strip()],
            coverage_target=max(1, target),
        )


class ResearchPlanState(BaseModel):
    """The scraper flow set's plan object (mission.research_plan).

    The analog of ArchitectureState for research missions: produced by
    plan_research from the mission abstract, consumed by the discovery/
    catalog sweeps and the research gate. Paper records deliberately do
    NOT live here — they go to the workspace databank (JSONL) so
    mission.json stays small.
    """

    abstract: str = ""
    aspects: list[AspectSpec] = Field(default_factory=list)
    notes: str = ""
    schema_version: int = 1


class TaskState(BaseModel):
    """The ops flow set's plan object (mission.task_definition).

    The analog of ArchitectureState/ResearchPlanState for terminal-task
    missions: the objective IS the task statement, and the "definition of
    done" is a list of observable shell checks (each exits 0 iff its
    condition holds) derived once up front. terminal-bench grades by final
    container state, so these self-checks mirror the grader's shape.
    """

    task_spec: str = ""
    # Definition of done: [{command, description}] — fed to
    # action_run_validation_checks (return_code == 0 ⇒ condition met).
    completion_criteria: list[dict] = Field(default_factory=list)
    # True once the criteria were re-derived grounded in the explored workspace
    # (reground_completion_criteria) — one-shot guard. The early derive is blind
    # (pre-exploration); the grounded pass TIGHTENS the done-criteria to require the
    # real artifact (union-merge, never removes an early check).
    completion_criteria_grounded: bool = False
    # Output-format spec derived once up front: {output_file, checks: [{type,...}]}
    # — the format oracle (action_check_output_format) validates the produced
    # artifact's SHAPE against it each cycle. None/empty ⇒ no format gate (the
    # conservative default: never block a correct answer on a guessed format).
    output_format_spec: dict | None = None
    # True once the LATE grounded re-derivation (reground_output_format) has run —
    # a one-shot guard so the grounded re-derivation fires at most once per mission,
    # even when it still can't name a concrete artifact. The early pass is blind
    # (pre-exploration); the grounded pass recovers tasks whose required output path
    # is a convention only visible after exploring the terminal.
    output_format_grounded: bool = False
    # The latest judge feedback, seeded into the next run_session loop.
    last_feedback: str = ""
    attempts: int = 0
    # External-search (exa) findings, surfaced into the charter as NEW INFORMATION
    # when a task is stuck (attempts >= 2). One-shot: set once, then the gate stops
    # re-searching. Distinct from the static anti-give-up prompt language — this is
    # dynamic tool-result delivery (§8), justified because the hits can redirect the
    # fix the agent couldn't reach on its own.
    search_findings: str = ""
    schema_version: int = 1


class MissionState(BaseModel):
    """Top-level mission state — serialized to .agent/mission.json.

    Goals are the plan. The director dispatches flows against goals,
    not pre-planned task items. Progress is tracked via DirectiveReports
    attached to GoalRecords.
    """

    id: str = Field(default_factory=_new_id)
    status: Literal["active", "paused", "completed", "aborted"] = "active"
    objective: str
    principles: list[str] = Field(default_factory=list)
    goals: list[GoalRecord] = Field(default_factory=list)
    notes: list[NoteRecord] = Field(default_factory=list)
    architecture: ArchitectureState | None = None
    # Scraper flow set's plan object (additive — code missions leave it None).
    research_plan: ResearchPlanState | None = None
    # Ops flow set's plan object (terminal-task missions). Additive default
    # keeps non-ops mission.json files loading unchanged.
    task_definition: TaskState | None = None
    dispatch_history: list[DispatchRecord] = Field(default_factory=list)
    # Bounds and one-time markers. Fields, not notes read back: notes past
    # NOTES_CAP are archived, and a count kept in them starts over.
    # The structural sweep's one-shot batches have been sent.
    structural_batch_sent: bool = False
    content_batch_sent: bool = False
    # Seam-gate dispatches per file (_SEAM_GATE_MAX_ATTEMPTS bounds them).
    seam_gate_tries: dict[str, int] = Field(default_factory=dict)
    # How often the quality gate's probes refuted a claim, by the finding's
    # signature: at two the harvest takes it for noise.
    refuted_claims: dict[str, int] = Field(default_factory=dict)
    # Archive counters (agent/persistence/archive.py): notes/dispatch
    # records RELOCATED to .agent/archive/*.jsonl when the rolling lists
    # exceed their caps. Additive defaults; nothing is ever deleted.
    notes_archived: int = 0
    dispatch_archived: int = 0
    # Workspace ledger — durable effects (installs, downloads, files, checks)
    # recorded per cycle so later cycles build on prior progress instead of
    # re-doing it. Born in the ops flow set; code_core writes it from the
    # project_ops report path and renders it into setup planning + diagnose
    # seeds. Additive default keeps old mission.json files loading.
    workspace_ledger: list[WorkspaceLedgerEntry] = Field(default_factory=list)
    # Evidenced warnings — the SECOND evidence channel. Deterministic findings
    # that need repair but have no PTY session behind them; the director
    # diverts to diagnose_issue on a pending entry before taking the next
    # functional goal. See WarningRecord for why this is a queue and not a
    # note. Additive default keeps old mission.json files loading.
    pending_warnings: list[WarningRecord] = Field(default_factory=list)
    # Runtime files OBSERVED appearing during behavioural sessions (the
    # snapshot-diff producer). Deletion is deferred (operator, 2026-08-07):
    # session end RECORDS here so the artifact stays inspectable; the
    # pre-session flush at the next interact entry (and pause/completion)
    # deletes everything listed. Observation is the declaration — the
    # dispatched declaration-fix path failed twice on hy3 because
    # architecture.transient_files is mission metadata no fix flow can
    # write, so this list is the durable, self-healing account.
    observed_transient_files: list[str] = Field(default_factory=list)
    environment_verified: bool = False  # Pipeline v9: set after project_ops succeeds
    # ── Polish phase (rank 60), 2026-08-23 ───────────────────────────────
    # quality_verified moves the quality gate from TERMINAL to a flag_unset
    # rule so a phase can sit above it. A gate pass now SETS this instead of
    # finalizing the mission; at the default top_phase (quality, rank 50) the
    # rank-60 rules are skipped by the ceiling and exhaustion completes the
    # mission exactly as before — one extra cycle, same end state.
    quality_verified: bool = False
    # Times the polish gate has RUN to conclusion. Bounded by
    # config.polish_max_entries: a consumer run emits functional goals, which
    # reopen work, which re-enters polish — without a bound this phase never
    # terminates by construction. Plain int incremented in place (the
    # reopen_count pattern); NOT a CRDT counter — mission_doc.COUNTER_FIELDS
    # refuses fields it does not know.
    polish_entries: int = 0
    # Signatures of consumer findings routed to a DESIGN pass rather than
    # filed as goals. They become goals in replan, against the architecture,
    # so nothing here carries a finding_signature to dedup against — without
    # this list the same complaint would route to design on every later entry
    # and spend a replan each time. Plain list, appended in place (the
    # polish_entries pattern), never a CRDT set.
    polish_designed: list[str] = Field(default_factory=list)
    # What was proposed as a goal, and what goal admission made of it. The one record
    # that a proposal was decided, so that it is carried out once
    # (agent/goal_admission/ledger.py, its only writer).
    proposals: list[ProposalRecord] = Field(default_factory=list)
    consumer_session: ConsumerSession | None = None
    # The round of consumer_session when pending_directive carries design questions of
    # that round; None when it does not. Set with the directive, cleared with it.
    pending_directive_round: int | None = None
    # The functional survey has been dispatched (config.functional_survey).
    # Set AT dispatch and saved before the survey flow runs, so a survey that
    # crashes, is parked, or books nothing is never dispatched a second time:
    # the one-by-one sweep takes every goal it did not confirm.
    survey_dispatched: bool = False
    # Common-cause failure signatures the regression sweep has ALREADY
    # escalated (2026-08-28). One escalate session per signature: listed on
    # dispatch, un-listed when a wave contains no failure matching it
    # (recovery observed re-arms detection for a future fault). Plain list,
    # the polish_designed pattern — never a CRDT set.
    common_cause_seen: list[str] = Field(default_factory=list)
    # How many times work on one goal has made the regression sweep reopen
    # another, by pair (ReopenPair; agent/reopen_pairs.py). Plain list,
    # updated in place (the polish_designed pattern), never a CRDT set.
    reopen_pairs: list[ReopenPair] = Field(default_factory=list)
    # ── League run protocol (epoch v2.0, 2026-08-02) — both additive ──
    # The budget park now lands at the work→entry boundary, BEFORE the entry
    # flow books the finished flow's report; these tail-call inputs are
    # replayed into the entry flow on resume so the report books exactly as
    # if the process had continued. Cleared by cmd_start on consumption.
    pending_return: dict = Field(default_factory=dict)
    # Lifetime work-cycle total across park/resume — the in-process counter
    # resets every run_agent (loop.py), so the contemplator 30-cycle cap
    # needs a persisted number the tier runner can subtract from on resume.
    cycles_consumed: int = 0
    # The phase ceiling this mission COMPLETED at (config.top_phase at
    # finalize time; "" for aborted/legacy). The continuance key
    # for phase stacking: `mission resume` reopens a completed mission when
    # its config.top_phase now ranks ABOVE this — run to structural today,
    # raise the ceiling and resume tomorrow.
    completed_at_phase: str = ""
    # Smoke-command result on the UNTOUCHED repo, captured once when
    # environment_verified flips (None = no smoke command / not measured).
    # The post-write smoke check stands down when this is False: a check that
    # failed at baseline can never indict an edit (swe-bench-astropy: an
    # unbuilt source checkout fails `import astropy` regardless of any edit,
    # and the self-correct loop burned ~290s of whole-file rewrites appeasing
    # it). Same stand-down family as the scaffold parse floor.
    smoke_baseline_ok: bool | None = None
    # Test-suite gate (Phase B.5): set once the repo's own suite passes (or the
    # gate stands down — off, or auto with no suite). A flag_unset phase rule
    # (test_suite) fires the gate until this is set. Failures harvest fix goals
    # instead of setting it, so the functional→fix loop runs first.
    tests_verified: bool = False
    # Cross-goal regression suite arming: "a file changed since the last
    # sweep". regression_dirty is the AUTHORITATIVE latch — set True by
    # attach_directive_report on any file-affecting report, cleared by
    # action_regression_sweep; the `regression_pending` PhaseRule fires on
    # it (AND a grounded goal exists to act on). A boolean because the
    # original cycle-comparison latch (last_edit_cycle >
    # last_regression_cycle) was RESTART-FRAGILE: the loop cycle counter
    # resets to 0 each process launch while these fields persist, so any
    # pause/resume left the suite dormant until the new process out-cycled
    # the old watermark (observed 2026-07-21: 36 vs 538 on the boss-A/B
    # adaptive arm). The cycle fields remain as telemetry only.
    regression_dirty: bool = False
    last_edit_cycle: int = -1
    last_regression_cycle: int = -1
    # How many times this mission has been reopened after reaching a terminal
    # state (completed/aborted) via `mission reopen`. 0 = original run. Stamped
    # onto goals added in a later generation so reports can distinguish scope
    # added after the first completion. See cmd_mission_reopen.
    reopen_count: int = 0
    # A high-level direction added on reopen (`reopen --directive`) that needs
    # decomposing into structural/functional goals by a planning pass — the
    # brownfield analog of the initial design step. Empty when there is no
    # pending direction (the common re-gate case). Cleared once the replan
    # phase has derived goals from it. (`reopen --add-goal` skips this and
    # appends goals directly.)
    pending_directive: str = ""
    # The exploratory router's findings (classify's conclude_route): what the
    # task needs + the file(s)/symbol(s) it identified + localized-vs-diffuse.
    # Persisted so it survives the handoff tail_call (which re-loads the mission
    # from id and drops context) and gives the routed flow a warm start —
    # surfaced into the replan decompose + ops charter prompts via
    # format_mission_meta(field="router_findings"). Empty for config-routed /
    # non-auto missions.
    router_findings: str = ""
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)
    config: MissionConfig
    schema_version: int = 7

    def add_ledger_entry(
        self,
        *,
        cycle: int,
        kind: str,
        description: str,
        status: str,
        details: dict | None = None,
        dedupe: bool = True,
    ) -> bool:
        """Append a durable workspace effect to the ledger, deduped and capped.

        Dedupe (default on — pass dedupe=False for per-cycle narrative entries
        like ops session notes): a (kind, description) pair already recorded
        with a non-failed outcome is not re-appended (a cycle re-reporting the
        same install must not bloat the ledger); a FAILED retry of a known
        entry still records. The window is bounded at 60 (most recent kept).
        Returns True when an entry was appended.
        """
        description = (description or "").strip()[:200]
        if not description:
            return False
        if (
            dedupe
            and status != "failed"
            and any(
                e.kind == kind and e.description == description
                for e in self.workspace_ledger
            )
        ):
            return False
        self.workspace_ledger.append(
            WorkspaceLedgerEntry(
                cycle=cycle,
                kind=kind,
                description=description,
                status=status,
                details=details or {},
            )
        )
        if len(self.workspace_ledger) > 60:
            del self.workspace_ledger[:-60]
        return True

    # ── Evidenced warnings ────────────────────────────────────────────
    #
    # Lifecycle: pending -> dispatched -> (re-armed to pending | abandoned).
    # Modelled on the acceptance_conflicts disarm (pipeline_actions.py):
    # increment, compare to a named K, terminal state, audit trail.

    def find_warning(self, kind: str, subject: str) -> "WarningRecord | None":
        """The live entry for a (kind, subject), whatever its status."""
        for w in self.pending_warnings:
            if w.kind == kind and w.subject == subject:
                return w
        return None

    def pass_quality_gate(self) -> None:
        """The quality gate is satisfied: the one place that says so. Every
        goal's count of gate failures starts again."""
        self.quality_verified = True
        for goal in self.goals:
            goal.gate_failures = 0

    def raise_warning(
        self,
        *,
        kind: str,
        subject: str,
        evidence: str,
        prescribed_fix: str = "",
        source_flow: str = "unknown",
        max_attempts: int = 2,
    ) -> bool:
        """Raise or RE-ARM a warning. True when it now needs attention.

        Four cases, and the third is the whole design:

        * No entry -> create it `pending`.
        * Entry is `pending` -> no-op. A producer that runs every session must
          not enqueue every session; the tripwire this replaces was "PUSHED
          ONCE" for exactly that reason.
        * Entry is `dispatched` and has attempts left -> RE-ARM to `pending`.
          The producer firing again after a fix attempt IS the evidence the
          fix did not work; nothing else has to re-check anything.
        * Entry is `dispatched` and attempts are spent -> `abandoned`.

        ABANDONMENT IS DECIDED HERE, not at dispatch, because this is where
        the evidence is: the finding came back after N fixes. Deciding at
        dispatch would spend one attempt on bookkeeping and leave only N-1
        real repair attempts.

        `abandoned` is terminal and never re-arms — without a terminal state a
        warning that cannot be cleared diverts every goal boundary forever,
        which is the acceptance-check permanent-veto bug in a new hat.
        """
        existing = self.find_warning(kind, subject)
        if existing is None:
            self.pending_warnings.append(
                WarningRecord(
                    kind=kind,
                    subject=subject,
                    evidence=evidence,
                    prescribed_fix=prescribed_fix,
                    source_flow=source_flow,
                )
            )
            return True
        if existing.status in ("abandoned", "pending"):
            return False
        # dispatched: it came back.
        if existing.attempts >= max_attempts:
            existing.status = "abandoned"
            return False
        existing.status = "pending"
        # The latest sighting is the current evidence.
        existing.evidence = evidence or existing.evidence
        existing.timestamp = _now_iso()
        return True

    def next_pending_warning(self) -> "WarningRecord | None":
        """Oldest pending warning — FIFO, so one producer cannot starve another."""
        for w in self.pending_warnings:
            if w.status == "pending":
                return w
        return None

    def dispatch_warning(self, warning_id: str) -> str:
        """Mark a warning dispatched and count the attempt.

        Always succeeds — the abandon decision lives in raise_warning, where
        the re-sighting evidence is. Returns the new status, or "" if the id
        is unknown.
        """
        for w in self.pending_warnings:
            if w.id != warning_id:
                continue
            w.attempts += 1
            w.status = "dispatched"
            return w.status
        return ""

    @property
    def contention_pending(self) -> bool:
        """A held pair of goals (agent/reopen_pairs.py), or a proposal that
        reverses a goal, waits for the design pass (the phase ladder's
        ``contention`` rule reads this)."""
        return any(p.state == "held" for p in (*self.reopen_pairs, *self.proposals))

    @property
    def proposals_waiting(self) -> bool:
        """A proposed goal waits to be compared with the goals (the phase
        ladder's ``admission`` rule reads this)."""
        return any(p.state == "waiting" for p in self.proposals)


# ── Events ────────────────────────────────────────────────────────────


# ── Mission ops (CRDT-typed mutations) ────────────────────────────────
#
# The op-based alternative to whole-document save_mission: each op names a
# merge type the mission doc (persistence/mission_doc.py) applies natively —
# appends commute, counter increments sum, field sets are last-writer-wins
# at FIELD granularity. Sites migrate from load-mutate-save to
# effects.mission_apply([...]) opportunistically; unmigrated sites keep
# save_mission, which the doc treats as a single-owner replace.


class NoteAppendOp(BaseModel):
    op: Literal["note_append"] = "note_append"
    entry: dict[str, Any]


class DispatchAppendOp(BaseModel):
    op: Literal["dispatch_append"] = "dispatch_append"
    entry: dict[str, Any]


class LedgerAppendOp(BaseModel):
    op: Literal["ledger_append"] = "ledger_append"
    entry: dict[str, Any]


class WarningAppendOp(BaseModel):
    op: Literal["warning_append"] = "warning_append"
    entry: dict[str, Any]


class CounterIncOp(BaseModel):
    op: Literal["counter_inc"] = "counter_inc"
    field: str
    n: int = 1


class MissionStatusOp(BaseModel):
    op: Literal["mission_status"] = "mission_status"
    status: str


class FieldSetOp(BaseModel):
    op: Literal["field_set"] = "field_set"
    key: str
    value: Any = None


class PlanReplaceOp(BaseModel):
    """Single-owner replacement of a plan section (research_plan /
    architecture / task_definition). Concurrent plan edits are owner
    errors, not merges."""

    op: Literal["plan_replace"] = "plan_replace"
    section: str
    value: Any = None


MissionOp = (
    NoteAppendOp
    | DispatchAppendOp
    | LedgerAppendOp
    | WarningAppendOp
    | CounterIncOp
    | MissionStatusOp
    | FieldSetOp
    | PlanReplaceOp
)


class Event(BaseModel):
    """An event in the mission event queue (.agent/events.json)."""

    id: str = Field(default_factory=_new_id)
    type: Literal[
        "user_message",
        "escalation_response",
        "priority_change",
        "abort",
        "pause",
        "resume",
        "reopen",
        "mission_complete",
        # a live fleet change (agent/scheduler/fleet.apply_patch): payload is
        # the patch; handle_events applies it, the worker pool reconciles
        "fleet",
        # a live knob change (agent/knobs.py): payload {"set": {name: value}}
        # or {"unset": [name, ...]}; handle_events applies it
        "knobs",
    ] = "user_message"
    timestamp: str = Field(default_factory=_now_iso)
    payload: dict[str, Any] = Field(default_factory=dict)
