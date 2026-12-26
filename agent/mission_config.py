"""Declarative YAML mission configuration loader.

Loads mission parameters from a YAML file, validates them with Pydantic,
and executes lifecycle commands around mission creation.

Lifecycle:
    1. pre_create  — runs before mission creation (wipe dirs, clean logs)
    2. mission create — creates the mission state
    3. post_create — runs after mission creation (start agent, setup scripts)

Usage:
    uv run ouroboros.py mission create --mission_config game_challenge
    # Bare names resolve in cwd, then missions/ (missions/game_challenge.yaml)

    uv run ouroboros.py mission create --mission_config ./missions/ops_demo.yaml
    # Or an explicit path
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Literal, Mapping

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from agent.flow_sets import DEFAULT_FLOW_SET, DEFAULT_TOP_PHASE
from agent.knobs import knob
from agent.paths import DEFAULT_LLMVP_ENDPOINT, repo_root
from agent.persistence.manager import workspace_before
from agent.persistence.models import (
    HISTORY_MODES,
    EffectsProfile,
    HistoryMode,
    MissionConfig,
)

logger = logging.getLogger(__name__)

# ── Durations ─────────────────────────────────────────────────────────

_DURATION_RE = re.compile(
    r"^(?:(?P<d>\d+(?:\.\d+)?)d)?"
    r"(?:(?P<h>\d+(?:\.\d+)?)h)?"
    r"(?:(?P<m>\d+(?:\.\d+)?)m)?"
    r"(?:(?P<s>\d+(?:\.\d+)?)s)?$"
)


def parse_duration(value: float | int | str) -> float:
    """Duration to seconds: bare numbers are seconds; strings compose
    d/h/m/s suffixes ("3h", "90m", "1h30m", "1.5h", "2d12h").
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = float(value)
    else:
        text = str(value).strip().lower()
        try:
            seconds = float(text)
        except ValueError:
            match = _DURATION_RE.match(text)
            if not match or not any(match.groupdict().values()):
                raise ValueError(
                    f"invalid duration {value!r} — use seconds or d/h/m/s "
                    f'suffixes ("3h", "90m", "1h30m")'
                ) from None
            parts = {k: float(v or 0) for k, v in match.groupdict().items()}
            seconds = (
                parts["d"] * 86400 + parts["h"] * 3600 + parts["m"] * 60 + parts["s"]
            )
    if seconds <= 0:
        raise ValueError(f"duration must be positive, got {value!r}")
    return seconds


# ── YAML Config Model ────────────────────────────────────────────────


class MissionYAMLConfig(BaseModel):
    """Declarative mission configuration loaded from a YAML file.

    All fields mirror the CLI flags for `mission create`, plus additional
    features like lifecycle commands that are only available via YAML config.
    """

    model_config = {"extra": "forbid"}

    # Required
    objective: str

    # Optional mission settings
    working_dir: str = "."
    effects_profile: EffectsProfile = "local"
    llmvp_endpoint: str = DEFAULT_LLMVP_ENDPOINT
    # Chat server (ouroboros.py chat-serve): the port serving the page and
    # /graphql. Ignored by mission create; read only on the chat path.
    port: int = Field(default=8009, ge=1, le=65535)
    # Per-domain inference routing; see persistence/models.py. Lets one lane
    # (curate_remote, ocr) run its tokens on another host while claims,
    # booking and gates stay in this one process -- drain_lane.ClaimSet is
    # in-process only, so splitting the PROCESS would double-claim papers.
    # A lane is remote iff its domain key exists in this mapping.
    llmvp_domains: dict = Field(default_factory=dict)
    # Lane assignment per host (persistence/models.py, agent/scheduler/fleet.py).
    fleet: dict = Field(default_factory=dict)
    # The run's knobs (agent/knobs.py, `ouroboros.py knobs` lists them):
    # {name: value} for run-scoped knobs; an unknown or machine knob is an error.
    knobs: dict = Field(default_factory=dict)
    flow_set: str = DEFAULT_FLOW_SET
    # Knobs for the `synth` flow set (flows/synth/synth_control.cue): round
    # size, local/cloud concurrency, the cloud share and its daily cap, the
    # round ceiling. Read by agent/actions/synth_actions._synth_cfg with
    # defaults, so an empty block is a working configuration.
    synth: dict = Field(default_factory=dict)
    # "batch": one batched GENERATION of every file, not concurrent workers
    # (named "parallel" until 2026-07-23; a mission YAML must say "batch").
    # "session": one file per turn in ONE inference session, with a
    # deterministic cross-file check between turns. See MissionConfig for why.
    structural_mode: Literal["batch", "serial", "session"] = "batch"
    # Stackable-phase ceiling (a rung of flow_sets.TOP_PHASES): highest phase
    # to pursue before 'complete'. Default = the full pipeline through quality.
    top_phase: str = DEFAULT_TOP_PHASE
    # How many times the polish gate may run (top_phase: polish only). Each
    # entry is one consumer session whose findings reopen functional work, so
    # the phase re-enters by design; this is the bound that makes it terminate.
    polish_max_entries: int = Field(default=1, ge=1)
    # The functional survey (see MissionConfig.functional_survey): one play
    # session confirms many functional goals before the one-by-one sweep.
    # Default on; `mission create --functional-survey on|off` and a tier
    # batch's flag of the same name override it (SURVEY_WORDS).
    functional_survey: bool = True
    # OPT-IN: design-phase domain research runs the deep_research sweep
    # instead of the one-shot search. Feasible as a daily only on batched
    # gpt-oss. Default off.
    deep_research: bool = False
    # The history store's recording mode (see MissionConfig.history): full
    # prompt/response/thinking + workspace snapshots by default; "metrics"
    # drops the text; "off" keeps only the in-memory ledger.
    history: HistoryMode = "full"
    history_snapshot_excludes: list[str] = Field(default_factory=list)
    principles: list[str] = Field(default_factory=list)
    tasks: list[str] = Field(default_factory=list)
    # Scraper flow set: how many candidate papers the corpus should reach.
    # The planner decides the SHAPE (relative weight per aspect), this the
    # SCALE — aspect targets are rescaled to sum here. 0 = leave the
    # planner's own numbers alone. See MissionConfig.corpus_target.
    corpus_target: int = Field(default=0, ge=0)
    # Curation charters + corpus-shape milestones (agent/actions/charters.py,
    # agent/milestones.py): a repo-relative charter file that `mission create`
    # validates and activates as <working_dir>/.agent/charters.yaml. Empty =
    # the single-charter review and the candidate-coverage gate.
    charters: str = ""
    # Where potential datasets leave the corpus text for (see
    # MissionConfig.dataset_staging_dir); "" = no staging.
    dataset_staging_dir: str = ""

    # Run-termination policy. "completed" runs until the mission reaches
    # a terminal status (cycle budget becomes an opt-in backstop);
    # max_wall_clock parks the mission as paused when elapsed time
    # exceeds it ("3h", "90m", "1h30m", or bare seconds).
    run_until: Literal["cycle_budget", "completed"] = "cycle_budget"
    max_cycles: int | None = Field(default=None, gt=0)
    max_wall_clock: float | None = None

    @field_validator("max_wall_clock", mode="before")
    @classmethod
    def normalize_wall_clock(cls, v):
        return None if v is None else parse_duration(v)

    @field_validator("knobs")
    @classmethod
    def validate_knobs(cls, v: dict) -> dict:
        from agent.knobs import normalized

        return normalized(v)

    @field_validator("top_phase")
    @classmethod
    def validate_top_phase(cls, v: str) -> str:
        from agent.flow_sets import TOP_PHASES

        if v not in TOP_PHASES:
            raise ValueError(
                f"unknown top_phase {v!r} — the phase ladder's rungs: "
                f"{', '.join(TOP_PHASES)}"
            )
        return v

    # Lifecycle commands — executed in the invoking cwd (not working_dir)
    pre_create: list[str] = Field(default_factory=list)
    post_create: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_objective_not_empty(self) -> "MissionYAMLConfig":
        if not self.objective.strip():
            raise ValueError("objective must not be empty")
        return self

    @model_validator(mode="after")
    def validate_flow_set_registered(self) -> "MissionYAMLConfig":
        # Fail fast at create time, as a stored mission fails at start.
        from agent.flow_sets import flow_set_error

        problem = flow_set_error(self.flow_set)
        if problem:
            raise ValueError(problem)
        return self


#: The words `--functional-survey` takes, on `mission create` and on the tier
#: runner's `run` and `resume`, and what each sets functional_survey to.
SURVEY_WORDS: dict[str, bool] = {"on": True, "off": False}


def merge_create_flags(
    yaml_config: MissionYAMLConfig | None, flags: Mapping[str, object]
) -> MissionYAMLConfig:
    """The `mission create` settings: each flag given on the command line
    (a non-empty value named like a YAML field) over the YAML config, or over
    the model defaults when there is none (flow_set: DEFAULT_FLOW_SET either
    way); OURO_FLOW_SET over both. `--functional-survey` is given as a word
    (SURVEY_WORDS), so that "off" is a flag given and not a flag left out.

    Not validated here: the caller checks the objective and the flow set and
    reports them in its own words.
    """
    base = yaml_config or MissionYAMLConfig.model_construct(objective="")
    update = {
        k: v for k, v in flags.items() if v and k in MissionYAMLConfig.model_fields
    }
    if "functional_survey" in update:
        update["functional_survey"] = SURVEY_WORDS[str(update["functional_survey"])]
    forced = knob("OURO_FLOW_SET")
    if forced:
        update["flow_set"] = forced
    return base.model_copy(update=update)


def mission_config_for(merged: MissionYAMLConfig, working_dir: str) -> MissionConfig:
    """The MissionConfig `mission create` stores for merged settings."""
    return MissionConfig(
        working_directory=working_dir,
        # `mission create` builds projects: greenfield by definition. The
        # ingest/adoption path stamps "ingest" via its own flow.
        origin="greenfield",
        workspace_before=workspace_before(working_dir),
        top_phase=merged.top_phase,
        effects_profile=merged.effects_profile,
        llmvp_endpoint=merged.llmvp_endpoint,
        flow_set=merged.flow_set,
        structural_mode=merged.structural_mode,
        deep_research=merged.deep_research,
        run_until=merged.run_until,
        max_cycles=merged.max_cycles,
        max_wall_clock_s=merged.max_wall_clock,
        corpus_target=merged.corpus_target,
        polish_max_entries=merged.polish_max_entries,
        functional_survey=merged.functional_survey,
        llmvp_domains=dict(merged.llmvp_domains),
        fleet=dict(merged.fleet),
        knobs=dict(merged.knobs),
        dataset_staging_dir=merged.dataset_staging_dir,
        synth=dict(merged.synth),
        history=merged.history,
        history_snapshot_excludes=list(merged.history_snapshot_excludes),
    )


DEFAULT_MAX_CYCLES = 50


def resolve_run_policy(
    mission_config,
    cli_max_cycles: int | None = None,
    cli_max_wall_clock: str | None = None,
) -> tuple[int | None, float | None]:
    """(max_cycles, max_wall_clock_s) for run_agent — CLI beats mission
    config beats defaults.

    Under run_until="completed" the cycle budget defaults to None
    (unbounded): the run ends at a terminal mission status, an explicit
    backstop, or the wall clock.
    """
    if cli_max_cycles is not None:
        max_cycles = cli_max_cycles
    elif mission_config.max_cycles:
        max_cycles = mission_config.max_cycles
    elif mission_config.run_until == "completed":
        max_cycles = None
    else:
        max_cycles = DEFAULT_MAX_CYCLES

    if cli_max_wall_clock is not None:
        max_wall_clock_s = parse_duration(cli_max_wall_clock)
    else:
        max_wall_clock_s = mission_config.max_wall_clock_s

    return max_cycles, max_wall_clock_s


# ── Loading ───────────────────────────────────────────────────────────


def resolve_config_path(name_or_path: str) -> Path:
    """Resolve a mission config name or path to a concrete file path.

    Rules:
    - If name_or_path ends in .yaml or .yml, treat as a direct path.
    - Otherwise, search for {name_or_path}.yaml in the current directory,
      then in missions/ (both relative to cwd and to the repo root) — the
      canonical home of mission configs since the 2026-07-16 root cleanup.

    Args:
        name_or_path: Either a filename/path or a bare name.

    Returns:
        Resolved Path to the YAML file.

    Raises:
        FileNotFoundError: If the resolved path does not exist.
    """
    if name_or_path.endswith(".yaml") or name_or_path.endswith(".yml"):
        candidates = [Path(name_or_path)]
    else:
        candidates = [
            Path(f"{name_or_path}.yaml"),
            Path("missions") / f"{name_or_path}.yaml",
            Path(repo_root()) / "missions" / f"{name_or_path}.yaml",
        ]

    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Mission config not found: {name_or_path}\n  Searched: "
        + ", ".join(str(c.resolve()) for c in candidates)
    )


def load_mission_config(name_or_path: str) -> MissionYAMLConfig:
    """Load and validate a mission config from a YAML file.

    Args:
        name_or_path: Config name (searches {name}.yaml in cwd, then missions/)
                      or explicit path to a .yaml/.yml file.

    Returns:
        Validated MissionYAMLConfig instance.

    Raises:
        FileNotFoundError: If config file not found.
        ValueError: If YAML is invalid or fails validation.
    """
    path = resolve_config_path(name_or_path)
    logger.info(f"Loading mission config from {path.resolve()}")

    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(
            f"Mission config must be a YAML mapping, got {type(raw).__name__}"
        )

    return MissionYAMLConfig(**raw)


# ── Lifecycle Command Execution ───────────────────────────────────────


def run_lifecycle_commands(
    commands: list[str],
    *,
    phase: str = "pre_create",
    dry_run: bool = False,
    stream_output: bool = False,
) -> None:
    """Execute lifecycle commands sequentially in the current working directory.

    Fail-fast: the first non-zero exit aborts the remaining commands.

    Args:
        commands: Shell commands to execute in order.
        phase: Label for display ("pre_create" or "post_create").
        dry_run: If True, print commands without executing.
        stream_output: If True, stream stdout/stderr directly to terminal
                       instead of capturing (useful for long-running commands
                       like starting the agent).

    Raises:
        RuntimeError: If any command exits with non-zero status.
    """
    if not commands:
        return

    cwd = os.getcwd()
    print(f"⚙️  Running {len(commands)} {phase} command(s) in {cwd}")

    for i, cmd in enumerate(commands, 1):
        if dry_run:
            print(f"  [{i}/{len(commands)}] (dry-run) {cmd}")
            continue

        print(f"  [{i}/{len(commands)}] {cmd}")

        if stream_output:
            # Stream output directly to terminal (for long-running commands)
            result = subprocess.run(cmd, shell=True, cwd=cwd)
        else:
            # Capture output (for short setup commands)
            result = subprocess.run(
                cmd, shell=True, cwd=cwd, capture_output=True, text=True
            )
            if result.stdout and result.stdout.strip():
                for line in result.stdout.strip().splitlines():
                    print(f"    {line}")

        if result.returncode != 0:
            if not stream_output:
                stderr_msg = (
                    result.stderr.strip()
                    if hasattr(result, "stderr") and result.stderr
                    else "(no stderr)"
                )
                raise RuntimeError(
                    f"{phase} command failed (exit {result.returncode}): {cmd}\n"
                    f"  stderr: {stderr_msg}"
                )
            else:
                raise RuntimeError(
                    f"{phase} command failed (exit {result.returncode}): {cmd}"
                )

    print(f"  ✅ All {phase} commands completed")


def resolve_history_mode(
    cli_value: str | None,
    config_value: str | None,
    env: "Mapping[str, str] | None" = None,
) -> str:
    """The recording mode a run uses: ``OURO_HISTORY`` env (hard override,
    the OURO_FLOW_SET shape) > CLI flag > mission config > "full"."""
    for candidate in (knob("OURO_HISTORY", env=env), cli_value, config_value, "full"):
        if candidate:
            if candidate not in HISTORY_MODES:
                raise ValueError(
                    f"history mode must be one of {HISTORY_MODES}, got {candidate!r}"
                )
            return candidate
    return "full"
