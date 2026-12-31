"""Tier batch runner — serial model arms, per-arm blind staging, live control.

    ouroboros.py tier run --models glm-4.7-flash,gemma-4-26b-a4b
    ouroboros.py tier status
    ouroboros.py tier judge continue  # answer an inspection: let the arm run on
    ouroboros.py tier judge stop      # answer an inspection: stop the arm now
    ouroboros.py tier pause         # park the arm mid-flight, free the machine
    ouroboros.py tier resume        # pick the same arm back up where it stopped
    ouroboros.py tier stop          # finish the current arm, then end the chain
    ouroboros.py tier skip          # abandon the current arm, continue to the next
    ouroboros.py tier force-stop    # abandon the current arm AND end the chain

Replaces dev/archive/tier_batch.sh, which proved the shape on 2026-07-29 and cost two
arms teaching it. Every rule below is one of those lessons.

── THE WALL IS AN INSPECTION POINT, NOT A KILL ──────────────────────
TIER_RUBRIC v2 §2, ruled 2026-12-12: "With the peek funcrionality the
protocol should shift from a hard wall to simple inspection and report for
judgement." When an arm reaches its wall (grinders `--wall`, contemplators
CONTEMPLATOR_WALL) the runner inspects it (agent/tier/inspection.py: two peeks
a minute apart, the server's health, the mission's records), writes a report
beside the run's logs, and lets it run on. The operator answers with `tier
judge continue` or `tier judge stop`; with no answer the arm is inspected again
every INSPECT_EVERY_S. The one end the runner still takes alone is the jam
bound: a generation that shows no new character across JAM_INSPECTIONS
consecutive inspections. The rule exists because the wall cut three of MiMo's
build turns while they were still generating (697 minutes, December audit).

── THE SERVER COMES DOWN AFTER RUNS ─────────────────────────────────
Default, not an option you remember to pass. A tier batch is a scheduled block
of work, not a service window: when the chain ends nobody is waiting on
inference, and leaving ~75-98 GB wired for nothing is the wrong resting state.
`--leave-server-up` opts out for the case where a batch is feeding something
else. `active_config` is always restored regardless, so the next manual boot
lands on production rather than whichever arm ran last. A batch that found no
pointer leaves none, and `--leave-server-up` is refused there: nothing says what
to serve.

── STOPPING IS THREE VERBS, NOT ONE ─────────────────────────────────
The shell version had a single SKIP sentinel and it was not enough. Abandoning
a bad arm, ending the chain after the current arm finishes, and getting out NOW
are different intentions with different costs:

    skip        this arm is a write-off; stage whatever exists, go to the next
    stop        this arm is fine; let it run to its end, then end the chain
    force-stop  end the arm and the chain immediately

`stop` is the one the shell version lacked, and the one most often wanted — on
2026-07-29 ending the chain after a good arm meant killing the script mid-flight
and cleaning up its orphans by hand.

── PAUSE IS THE INTERLEAVING VERB, AND IT IS THE SAFE ONE ───────────
A 16-arm batch is ~36 hours; experimental work does not wait that long. `pause`
parks the CURRENT arm mid-flight, releases the machine, and records enough to
pick that same arm back up later — so a batch can share a workstation with
whatever else needs it.

It rides the mission pause already in the loop, and that choice is what makes it
safe rather than merely convenient: `mission pause` pushes an event and
agent/loop.py drains CLEANLY at the next cycle boundary. Nothing is cancelled
mid-generation, so pause cannot reproduce the abandoned-generation block that
`skip` caused on 2026-07-29. **Prefer pause over skip whenever the arm is worth
keeping** — skip exists for write-offs.

Resuming re-boots that arm's model, `mission resume`s it, and keeps its place
on the arm clock: an arm paused 40 minutes into a 2h wall reaches that wall (its
first inspection) 80 minutes after the resume, not two hours after. Without that
every pause would push the inspection back by the time already run, and arms
would stop being comparable.

It continues with the batch's own top phase (STATE.json records it; `tier
resume --top-phase` names another), never a default, and with the batch's
functional-survey override in the same way (`--functional-survey on|off`;
none recorded, an arm's mission takes the mission default, on). `tier resume --serve
<config>` boots a VARIANT of the arm's config for it from there on: the same
model under other serving settings, a routing lean say (serve_refusal). The
arm keeps its label, workspace and clock; its row's ``served`` names every
config that served it, in the order run, and a later leg goes on under the
last one unless told otherwise.

── ABANDONING AN ARM DOES NOT FREE THE SERVER ───────────────────────
Cancelling the agent leaves the generation decoding server-side, and uvicorn's
graceful shutdown then WAITS on it — `Waiting for background tasks to complete`.
On 2026-07-29 a 70k-token unbounded generation blocked shutdown past the 900s
stop timeout and the next arm never booted. So `_stop_server` escalates: SIGTERM,
then SIGKILL after `KILL_AFTER_S`. The escalation is deliberate and was ratified
after a hard kill left the next model booting clean 91 seconds later. Bounded
generations do not need it — arms that park cleanly hand the server over in
about a second.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import Any, Optional

from agent.effects.inference import DEGENERATE_ABORT_LOG
from agent.fsio import atomic_write_json
from agent.mission_config import SURVEY_WORDS, parse_duration
from agent.paths import DEFAULT_LLMVP_ENDPOINT, repo_root, runs_root
from agent.persistence.manager import mission_path
from agent.persistence.models import PARKED_NOTE, OperatorWarningTag
from agent.tier import inspection
from agent.tier.inspection import (
    JUDGEMENTS,
    PEEK_GAP_S,
    REPEAT_WINDOW_CHARS,
    Inspection,
    next_inspection_s,
)

ROOT = Path(repo_root())
#: The blind-panel staging script (strip, identifier scan, per-judge copies).
#: Run by its path, so it needs neither the package nor a working directory.
STAGE_SCRIPT = Path(__file__).resolve().with_name("stage.py")

# ── League run protocol (TIER_RUBRIC v2 §2, epoch v2.0) ──────────────
# Contemplators (<20 cyc/h measured) get a HARD 30-work-cycle cap — the
# budget is the model's central-tendency work allotment, not its clock —
# and a 4h wall. Grinders get the stage wall (`--wall`). Since 2026-12-12 a
# wall is the arm's first INSPECTION point, not its end (module docstring).
# League lives in the model config's doc-only `tier:` block, read through the
# config's `extends:` chain: the nearest file that states `tier.league`
# decides (config_league). A config that does not resolve, a chain that states
# no league and a league outside LEAGUES are REFUSED, never defaulted (the
# operator, 2026-12-20). Until then a missing or unreadable league read as
# grinder and the reader did not follow `extends:`, so 14 live variants of
# contemplator configs read as grinders: their arms would have run under the
# grinder's wall with no cycle cap.
CONTEMPLATOR_CYCLES = 30
CONTEMPLATOR_WALL = "4h"
#: The leagues a config's chain may state. `both` runs the model as two arms,
#: `<config>[c]` and `<config>[g]` (the CLI expands it: cli._run).
LEAGUES = ("contemplator", "grinder", "both")

# Every arm's workspace. Keyed by LABEL alone, with nothing tying it to a
# run — which is precisely why `tier extend` must verify mission identity
# before resuming one (see snapshot_mission_id).
# Arm workspaces. NOT /tmp: macOS tmp_cleaner runs at Hour 0 and deletes
# regular files it judges stale by access time, which is exactly the profile
# of a walk file written early and not touched again. It has already gutted a
# live campaign's .venv and two test files mid-run (82 -> 66 goals, a night
# spent re-proving correct code), and a tier arm with no wall now routinely
# runs past midnight. The resume path below still carries its "/tmp was
# cleared" message because arms created before 2026-09-22 live under the
# legacy root and are still resumable from it.
TIER_WORK_ROOT = runs_root() / "tier_work"
_LEGACY_TIER_WORK_ROOT = Path("/tmp/tier")


def tier_work_dir(label: str, *, for_create: bool = False) -> Path:
    """Workspace for ``label``, preferring the durable root.

    ``for_create`` is the safety half: the run path passes it so a fresh arm
    ALWAYS resolves to the new root. Without it the caller, which clears what
    this names, could resolve onto a legacy workspace of an arm still running.
    Read-only callers (status, extend eligibility, resume) omit it so an
    in-flight legacy arm is still found rather than reported as vanished.
    """
    new = TIER_WORK_ROOT / label
    if for_create or (new / ".agent").is_dir():
        return new
    legacy = _LEGACY_TIER_WORK_ROOT / label
    return legacy if (legacy / ".agent").is_dir() else new


# ── llmvp configs, resolved as LLMVP resolves them ───────────────────
# A MIRROR of llmvp/core/config.py (SEARCH_DIRS, kind_configs, _kind_hits,
# resolve_config_path, _resolve_extends, config_chain), not an import of it.
# llmvp/ is not a package, and its top-level names (`core`, `tools`, `formats`)
# would shadow the agent's. tests/test_tier_config_chain.py
# holds the two to agreement on every live config and on every rule below. One
# difference is deliberate: archive/ never resolves here, not even by an
# explicit `archive/...` path, which LLMVP's resolve_config_path accepts (a
# retired config is not in service; it is onboarded again to run).

#: Where a bare name is looked up, in order (llmvp SEARCH_DIRS): the root
#: kind, then boss/ and experiments/.
_SEARCH_KINDS = ("", "boss", "experiments")
#: Directories under configs/ that are kinds, not families (llmvp _KIND_DIRS).
_KIND_DIRS = ("boss", "experiments", "archive")
#: How many `extends:` hops a chain may take (llmvp MAX_EXTENDS_DEPTH).
MAX_EXTENDS_DEPTH = 4


class ConfigRefusal(Exception):
    """An llmvp config no arm may run on: ``config`` names it, ``reason`` says
    why, ``verdict`` keys VERDICT_HELP. Raised, never defaulted: the league
    sets an arm's wall and its cycle budget."""

    verdict = ""

    def __init__(self, config: str, reason: str) -> None:
        super().__init__(f"{config}: {reason}")
        self.config = config
        self.reason = reason


class ConfigUnresolved(ConfigRefusal):
    """The name, or a parent its `extends:` chain names, does not resolve the
    way LLMVP resolves it: nothing answers, more than one config answers, the
    answer is archived, the chain cycles or runs too deep, or a file in it does
    not read as a mapping."""

    verdict = "no_config"


class LeagueMissing(ConfigRefusal):
    """No file in the config's `extends:` chain states `tier.league`."""

    verdict = "no_league"


class LeagueUnknown(ConfigRefusal):
    """The nearest file in the chain that states `tier.league` states a word
    outside LEAGUES (or a `tier:` that is not a mapping)."""

    verdict = "bad_league"


def _configs_dir() -> Path:
    return ROOT / "llmvp" / "configs"


def _shown(path: Path) -> str:
    """A config file as a message names it: its path under llmvp/configs/."""
    base = _configs_dir().resolve()
    return str(path.relative_to(base)) if path.is_relative_to(base) else str(path)


def _kind_configs(base: Path, kind: str) -> list[Path]:
    """Every config of one kind, family folders included (llmvp kind_configs):
    the root kind ("") skips the kind dirs, hidden paths are skipped."""
    top = base / kind if kind else base
    if not top.is_dir():
        return []
    out = []
    for p in top.rglob("*.yaml"):
        rel = p.relative_to(base).parts
        if any(part.startswith(".") for part in rel):
            continue
        if not kind and rel[0] in _KIND_DIRS:
            continue
        out.append(p)
    return sorted(out)


def _kind_hits(base: Path, kind: str, stem: str) -> list[Path]:
    """The configs of one kind a name addresses (llmvp _kind_hits): a bare
    name is a file stem anywhere in the kind; a name with a slash is a path in
    the kind dir, and one naming a FOLDER means `<folder>/<folder>.yaml`."""
    top = base / kind if kind else base
    if "/" in stem:
        exact = top / f"{stem}.yaml"
        if exact.is_file():
            return [exact]
        folder = top / stem
        own = folder / f"{folder.name}.yaml"
        return [own] if folder.is_dir() and own.is_file() else []
    return [p for p in _kind_configs(base, kind) if p.stem == stem]


def _in_service(name: str, path: Path) -> Path:
    """``path`` resolved; refused when it lies under archive/."""
    found = path.resolve()
    if found.is_relative_to((_configs_dir() / "archive").resolve()):
        raise ConfigUnresolved(
            name,
            f"answers with {_shown(found)}, which is archived: not in service "
            f"(onboard it again to run it)",
        )
    return found


def llmvp_config_file(config: str) -> Optional[Path]:
    """The llmvp config a name answers to, resolved the way LLMVP resolves it
    (llmvp/core/config.py resolve_config_path): a bare file stem in the root
    kind (family folders included), else in boss/ or experiments/; a path in a
    kind (`family/stem`, `boss/...`, `experiments/...`); a family name, its
    `<family>/<family>.yaml`. The root kind shadows boss/ and experiments/.

    None when nothing answers. Raises ConfigUnresolved when more than one
    config answers (in one kind, or in both boss/ and experiments/) and when the
    answer is archived."""
    base = _configs_dir()
    stem = config.strip().removesuffix(".yaml").removesuffix(".yml").strip("/")
    if not stem:
        return None
    if "/" in stem and stem.split("/", 1)[0] in _SEARCH_KINDS[1:]:
        kind, rest = stem.split("/", 1)
        per_kind = [(kind, _kind_hits(base, kind, rest))]
    else:
        per_kind = [(kind, _kind_hits(base, kind, stem)) for kind in _SEARCH_KINDS]
    for kind, hits in per_kind:
        if len(hits) > 1:
            raise ConfigUnresolved(
                config,
                f"{len(hits)} configs answer to it in {kind or 'the root'} ("
                + ", ".join(_shown(h.resolve()) for h in hits)
                + "): file names must be unique",
            )
    if len(per_kind) > 1 and per_kind[0][1]:
        return _in_service(config, per_kind[0][1][0])
    hits = [h for _, kind_hits in per_kind for h in kind_hits]
    if len(hits) > 1:
        found = " and ".join(_shown(h.resolve()) for h in hits)
        raise ConfigUnresolved(
            config, f"found in {found}: a bare name must identify exactly one config"
        )
    return _in_service(config, hits[0]) if hits else None


def _resolve_extends(parent: str, child_dir: Path) -> Optional[Path]:
    """A parent named by `extends:` (llmvp _resolve_extends): the child's own
    folder first (a family is self-contained), then the catalog."""
    stem = parent.strip().removesuffix(".yaml").removesuffix(".yml")
    for local in (
        child_dir / f"{stem}.yaml",
        child_dir / stem / f"{Path(stem).name}.yaml",
    ):
        if local.is_file():
            return _in_service(parent, local)
    return llmvp_config_file(stem)


def llmvp_config_chain(config: str) -> list[tuple[Path, dict]]:
    """[(path, raw)] from the config ``config`` names up its `extends:` chain to
    its root base, read as LLMVP's config_chain reads it. Raises
    ConfigUnresolved naming ``config`` and the link that fails."""
    import yaml as _yaml

    path = llmvp_config_file(config)
    if path is None:
        raise ConfigUnresolved(config, VERDICT_HELP["no_config"])
    chain: list[tuple[Path, dict]] = []
    while True:
        if any(path == p for p, _ in chain):
            names = " -> ".join(_shown(p) for p, _ in chain)
            raise ConfigUnresolved(config, f"extends cycle: {names} -> {_shown(path)}")
        try:
            raw = _yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, UnicodeDecodeError, _yaml.YAMLError) as exc:
            raise ConfigUnresolved(
                config, f"{_shown(path)} does not read: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise ConfigUnresolved(
                config, f"{_shown(path)}: top level must be a mapping"
            )
        chain.append((path, raw))
        parent = raw.get("extends")
        if not parent:
            return chain
        if len(chain) > MAX_EXTENDS_DEPTH:
            names = " -> ".join(_shown(p) for p, _ in chain)
            raise ConfigUnresolved(
                config,
                f"extends chain deeper than {MAX_EXTENDS_DEPTH} ({names} -> {parent})",
            )
        try:
            found = _resolve_extends(str(parent), path.parent)
        except ConfigUnresolved as why:
            raise ConfigUnresolved(
                config, f"{_shown(path)} extends {parent!r}: {why.reason}"
            ) from why
        if found is None:
            raise ConfigUnresolved(
                config, f"{_shown(path)} extends {parent!r}, which does not resolve"
            )
        path = found


def config_league(config: str) -> str:
    """The league ``config``'s chain states: the nearest file in its `extends:`
    chain that states `tier.league` decides, so a variant inherits its base's
    league and may state its own. One of LEAGUES, never a default.

    Raises ConfigUnresolved (the chain does not resolve), LeagueMissing (no
    file in it states a league) or LeagueUnknown (the nearest one states a word
    outside LEAGUES, or a `tier:` that is not a mapping)."""
    chain = llmvp_config_chain(config)
    for path, raw in chain:
        if "tier" not in raw:
            continue
        tier = raw["tier"]
        if not isinstance(tier, dict):
            raise LeagueUnknown(
                config, f"{_shown(path)} states tier: {tier!r}, not a mapping"
            )
        if "league" not in tier:
            continue
        league = tier["league"]
        if league not in LEAGUES:
            raise LeagueUnknown(
                config,
                f"{_shown(path)} states tier.league: {league!r}; a league is one "
                f"of {', '.join(LEAGUES)}",
            )
        return league
    names = " -> ".join(_shown(p) for p, _ in chain)
    raise LeagueMissing(
        config,
        f"no file in its chain ({names}) states tier.league; state one of "
        f"{', '.join(LEAGUES)}",
    )


def config_base(config: str) -> Path:
    """The file a config's chain of ``extends`` ends at (the config's own
    file when it extends nothing): the model it is a variant of. Raises
    ConfigUnresolved when the chain does not resolve."""
    return llmvp_config_chain(config)[-1][0]


def _leans(work: Path) -> dict[str, int]:
    """ArmResult.leans of the arm in ``work``, from its history. A store that
    cannot be read is said and counts nothing: a row is never lost to it."""
    from agent.history import reader

    try:
        return reader.turns_by_lean(str(work / ".agent"))
    except Exception as exc:  # noqa: BLE001 — see the docstring
        print(f"  !! the turns' leans are unreadable: {exc}", file=sys.stderr)
        return {}


def serve_refusal(arm: str, serve: str) -> str:
    """Why ``serve`` cannot serve ``arm``'s next leg; "" when it can.

    `tier resume --serve` boots another llmvp config for a paused arm: the
    same model under other serving settings (a routing lean, say). The two
    must be variants of one config, so an arm is never picked up by a
    different model under its own name."""
    cfg = arm_config(arm)
    try:
        if llmvp_config_file(serve) is None:
            return f"no llmvp config answers to {serve!r}"
    except ConfigUnresolved as why:
        return str(why)
    bases: dict[str, Any] = {}
    for name in (cfg, serve):
        try:
            bases[name] = config_base(name)
        except ConfigUnresolved as why:
            bases[name] = why
    ours, theirs = bases[cfg], bases[serve]
    if isinstance(ours, Path) and ours == theirs:
        return ""

    def said(base: Any) -> str:
        return base.stem if isinstance(base, Path) else f"unresolved: {base.reason}"

    return (
        f"{serve} is not a variant of {cfg}: the two must extend the same "
        f"config ({cfg} -> {said(ours)}, {serve} -> {said(theirs)})"
    )


def arm_config(arm: str) -> str:
    """The llmvp config an arm label runs: the label less its `[c]`/`[g]`."""
    return arm[:-3] if arm.endswith(("[c]", "[g]")) else arm


def arm_league(arm: str) -> tuple[str, str]:
    """(bare_config, league) for an arm label.

    `name[c]` / `name[g]` are the explicit labels the CLI expands a
    league:both model into (two arms, two workspaces, one config); a bare
    name runs the league its config's chain states (config_league). Either
    way the config must resolve and state a league: raises ConfigRefusal.
    """
    cfg = arm_config(arm)
    league = config_league(cfg)
    if arm.endswith("[c]"):
        return cfg, "contemplator"
    if arm.endswith("[g]"):
        return cfg, "grinder"
    return cfg, ("grinder" if league == "both" else league)


def batch_refusals(arms: list[str]) -> list[ConfigRefusal]:
    """The refusal of every arm in ``arms`` that cannot run (arm_league), one
    per config, each naming it and why; [] when all can. `tier run` and `tier
    resume` check a whole batch with it before anything starts, so a config
    is refused at once and not after the hours of the arms ahead of it."""
    out: list[ConfigRefusal] = []
    for arm in arms:
        try:
            arm_league(arm)
        except ConfigRefusal as why:
            if all(prior.config != why.config for prior in out):
                out.append(why)
    return out


def mission_create_argv(
    mission: str, work: Path, top_phase: str, survey: Optional[str]
) -> list:
    """The `mission create` command a fresh arm runs, after the interpreter;
    ``survey`` is the batch's functional-survey override ("on" or "off"),
    passed on as `--functional-survey`, or None: the mission's own default.
    Any other word is refused."""
    if survey is not None and survey not in SURVEY_WORDS:
        raise ValueError(
            f"functional survey override {survey!r}: one of "
            f"{', '.join(SURVEY_WORDS)}, or none for the mission default"
        )
    argv = [
        "ouroboros.py",
        "mission",
        "create",
        "--mission_config",
        mission,
        "--working-dir",
        str(work),
        "--top-phase",
        top_phase,
    ]
    if survey is not None:
        argv += ["--functional-survey", survey]
    return argv


def _mission_doc(work: Path) -> dict:
    try:
        return json.loads(Path(mission_path(str(work))).read_text())
    except Exception:  # noqa: BLE001 — fresh arm / unreadable
        return {}


def cycles_consumed(work: Path) -> int:
    """Lifetime work cycles a parked arm already used (mission.json)."""
    return max(0, int(_mission_doc(work).get("cycles_consumed", 0) or 0))


def mission_state(work: Path) -> tuple[str, int]:
    """(status, cycles_consumed) for a workspace; ("", 0) if unreadable."""
    doc = _mission_doc(work)
    return str(doc.get("status", "") or ""), max(
        0, int(doc.get("cycles_consumed", 0) or 0)
    )


def gate_faults(work: Path) -> dict[str, str]:
    """note id -> cause, oldest first, of every time this workspace's mission
    parked itself on a fault only the operator can cure (a ``gate_blocked``
    note, written by action_park_on_gate_fault). On one line each."""
    tag: OperatorWarningTag = "gate_blocked"
    return {
        str(n.get("id")): " ".join(
            str(n.get("content") or "").removeprefix(PARKED_NOTE).split()
        )
        for n in _mission_doc(work).get("notes") or []
        if tag in (n.get("tags") or [])
    }


def mission_id(work: Path) -> str:
    """The mission this workspace currently holds; "" if unreadable."""
    doc = _mission_doc(work)
    return str(doc.get("mission_id") or doc.get("id") or "")


def snapshot_mission_id(base: Path, label: str) -> str:
    """The mission an arm held AT ARM END, from the run-local `.agent` copy.

    The identity half of the workspace-reuse guard. `/tmp/tier/<label>` is
    keyed by label alone with nothing tying it to a run, so a later batch
    running the same model overwrites it — verified 2026-08-05, where both
    arms of tier_20260803-151411 had been replaced by the 08-04 re-runs.
    Comparing this against mission_id(work) is what stops an extend from
    resuming a stranger's mission into a cited artifact slot.

    NOTE the path shape: `cp -a <work>/.agent <base>/<label>_agent` copies
    the CONTENTS of .agent, so mission.json sits directly under
    `<label>_agent/` — not under a nested `.agent/`. Reading it through
    mission_id() (which appends `.agent`) silently returns "", and an
    empty id is falsy, so the reuse check would skip and every stale
    workspace would read as eligible. The guard would have been decorative.
    """
    try:
        doc = json.loads((base / f"{label}_agent" / "mission.json").read_text())
    except Exception:  # noqa: BLE001 — snapshot predates this change
        return ""
    return str(doc.get("mission_id") or doc.get("id") or "")


def manifest_rows(base: Path) -> list[tuple[str, str, str]]:
    """(dest, config, status) per MANIFEST.txt row, in file order. A row is
    ``dest  config  [run_date  minutes  [machine]]  status``: the status is
    always the last column (rows written before 2026-12-12 have no run
    columns, rows written before 2026-12-15 no machine)."""
    out: list[tuple[str, str, str]] = []
    try:
        text = (base / "MANIFEST.txt").read_text()
    except OSError:
        return out
    for line in text.splitlines():
        parts = re.split(r"\s{2,}", line.strip())
        if len(parts) in (3, 5, 6):
            out.append((parts[0], parts[1], parts[-1]))
    return out


def arm_slot(base: Path, label: str) -> Optional[int]:
    """The staged slot this arm last wrote, or None if it never staged."""
    found = None
    for dest, config, _status in manifest_rows(base):
        if config != label:
            continue
        m = re.search(r"arm(\d+)$", dest)
        if m:
            found = int(m.group(1))
    return found


def next_free_slot(base: Path) -> int:
    """Lowest slot number no arm has claimed."""
    used = set()
    for dest, _config, _status in manifest_rows(base):
        m = re.search(r"arm(\d+)$", dest)
        if m:
            used.add(int(m.group(1)))
    staged = base / "staged"
    if staged.is_dir():
        for child in staged.iterdir():
            m = re.fullmatch(r"arm(\d+)", child.name)
            if m:
                used.add(int(m.group(1)))
    return max(used) + 1 if used else 1


def run_epoch(base: Path) -> str:
    """The rubric MAJOR version a batch ran under, e.g. "v1" / "v2".

    The brief changes with the epoch, and LADDER.md is explicit that
    cross-epoch comparisons are never valid. A batch records its rubric in
    batch.log; major version is the right granularity because v2 -> v2.1
    was a rubric refinement on an unchanged brief.
    """
    try:
        text = (base / "batch.log").read_text(errors="ignore")
    except OSError:
        return ""
    m = re.search(r"rubric=TIER_RUBRIC_?v(\d+)", text)
    return f"v{m.group(1)}" if m else ""


def extend_candidates(base: Path) -> list[dict]:
    """Every arm of a finished batch, with a verdict on whether it can extend.

    Returns a verdict for ALL arms, not just eligible ones — when nothing is
    extendable the reason per arm IS the product, and "no candidates" alone
    sends you reading logs.

    Ladder order is load-bearing:

      no_config, no_league, bad_league
                       BEFORE grinder — an arm whose config does not resolve,
                       or whose chain states no league or a word outside
                       LEAGUES, has no league to judge it by (arm_league
                       refuses it; until 2026-12-20 config_league() read it
                       as grinder, so a renamed config reported as a league
                       refusal and sent the operator to re-league it).
      workspace_reused BEFORE the status/cycle checks — a reused workspace's
                       numbers belong to a DIFFERENT mission, and reporting
                       them as this arm's is how the wrong mission gets
                       extended into a cited artifact slot.
    """
    out: list[dict] = []
    state = read_state(base)
    if state is None:
        return out

    epoch, today = run_epoch(base), _rubric_epoch_today()
    for label in state.get("arms") or []:
        if not isinstance(label, str):
            continue
        refusal: Optional[ConfigRefusal] = None
        try:
            cfg, league = arm_league(label)
        except ConfigRefusal as why:
            cfg, league, refusal = arm_config(label), "", why
        work = tier_work_dir(label)
        row: dict = {
            "arm": label,
            "config": cfg,
            "league": league,
            "slot": arm_slot(base, label),
            "cycles": 0,
            "status": "",
            "verdict": "",
        }
        prior = next(
            (r for r in (state.get("results") or []) if r.get("config") == label),
            {},
        )
        row["minutes"] = int(prior.get("minutes", 0) or 0)

        if refusal is not None:
            row["verdict"], row["reason"] = refusal.verdict, refusal.reason
        elif league != "contemplator":
            row["verdict"] = "grinder"
        elif not (work / ".agent").is_dir():
            row["verdict"] = "workspace_gone"
        elif epoch and today and epoch != today:
            # Cross-epoch: the brief itself differs, so extending would
            # splice this epoch's cycles onto a previous epoch's artifact.
            # LADDER.md: "Historical comparisons are never" valid.
            row["verdict"] = "foreign_epoch"
            row["epoch"] = epoch
        else:
            snap, live = snapshot_mission_id(base, label), mission_id(work)
            status, cycles = mission_state(work)
            row["status"], row["cycles"] = status, cycles
            if snap and live and snap != live:
                row["verdict"] = "workspace_reused"
                row["snapshot_id"], row["live_id"] = snap, live
            elif status != "paused":
                row["verdict"] = f"mission_{status or 'unknown'}"
            elif "cycles_consumed" not in _mission_doc(work):
                # The field postdates these missions, so it reads 0 and
                # `30 - 0` grants a FULL fresh budget while presenting as a
                # top-up. An unknown is not a zero.
                row["verdict"] = "no_cycle_record"
            elif cycles >= CONTEMPLATOR_CYCLES:
                row["verdict"] = "budget_spent"
            else:
                row["verdict"] = "eligible"
        out.append(row)
    return out


def _rubric_epoch_today() -> str:
    m = re.search(r"v(\d+)", _rubric_version())
    return f"v{m.group(1)}" if m else ""


VERDICT_HELP = {
    "foreign_epoch": "ran under a PREVIOUS brief epoch — cross-epoch "
    "comparisons are never valid, so there is nothing to finish",
    "no_cycle_record": "its mission predates cycles_consumed, so the budget "
    "left is unknown — 30-0 would grant a full fresh run, not a top-up",
    "no_config": "no llmvp config by that name — renamed or removed",
    "no_league": "no file in its llmvp config's extends chain states tier.league",
    "bad_league": "its llmvp config's chain states a tier.league outside "
    + ", ".join(LEAGUES),
    "grinder": "ran GRINDER; it has no cycle budget, so nothing is left unspent",
    "workspace_gone": "/tmp workspace was reaped — nothing left to resume",
    "workspace_reused": "workspace now holds a DIFFERENT mission (a later batch "
    "reused it) — extending would resume a stranger",
    "budget_spent": "already spent its full cycle budget",
    "eligible": "",
}


RUNS = runs_root()
ENDPOINT = DEFAULT_LLMVP_ENDPOINT


def pointer_file() -> Path:
    """LLMVP's pointer to the config this machine serves (llmvp/core/config.py
    POINTER_FILE, which the agent cannot import)."""
    return ROOT / "llmvp" / "active_config.txt"


#: What a batch's production_config.txt says when it started with no pointer.
NO_POINTER = "(no pointer)"

#: Why a batch cannot end by serving what the machine serves.
LEAVE_UP_REFUSAL = (
    "--leave-server-up boots the model this machine serves when the batch ends, "
    "and llmvp/active_config.txt does not say which that is. Write the name of a "
    "config under llmvp/configs/ into that file, or run without --leave-server-up."
)


def served_here() -> Optional[str]:
    """The config this machine's pointer names; None where there is no pointer
    or it is empty."""
    ptr = pointer_file()
    return (ptr.read_text().strip() if ptr.is_file() else "") or None


def _production_config(base: Path) -> Optional[str]:
    """The machine's own serving config, restored when a batch ends; None when
    the batch found no pointer, and then it leaves none.

    Recorded from the pointer when the batch first starts (a resumed batch
    reads the same record: an interrupted one left its arm's name in the
    pointer), so the restore lands on what this machine served, not on one
    machine's production name. Until 2026-12-29 a tracked template named a
    model where there was no pointer; the operator: "it assumes we ship a model
    which we do not".
    """
    rec = base / "production_config.txt"
    if rec.is_file() and (recorded := rec.read_text().strip()):
        return None if recorded == NO_POINTER else recorded
    name = served_here()
    try:
        rec.write_text(f"{name or NO_POINTER}\n")
    except OSError:
        pass
    return name


RUBRIC = ROOT / "dev/blind_panel/TIER_RUBRIC_v2.md"


def _rubric_version() -> str:
    """The instrument version, READ FROM THE INSTRUMENT.

    This was hardcoded `TIER_RUBRIC_v1.0` and kept saying so after the rubric
    became v1.1, which is the worst way for a provenance label to fail: the
    record confidently names a version the arm was not scored under. Deriving it
    means the label cannot drift from the file, and a missing rubric says so
    rather than asserting a version."""
    try:
        head = RUBRIC.read_text().lstrip().splitlines()[0]
    except (OSError, IndexError):
        return "TIER_RUBRIC(unreadable)"
    # v2's headline carries no minor number — the minor is optional.
    m = re.search(r"\bv(\d+(?:\.\d+)?)", head)
    return f"TIER_RUBRIC_v{m.group(1)}" if m else "TIER_RUBRIC(unversioned)"


BOOT_TIMEOUT_S = 1200  # step-3.7/hy3-class weights load slowly
TERM_WAIT_S = 240  # polite window before escalating
KILL_AFTER_S = 240
POLL_S = 30
# Stopping an arm (a `judge stop`, or the jam bound) is the mission's own pause
# first: agent/loop.py parks at the next cycle boundary, so the mission stays
# resumable and nothing is cancelled mid-generation. An arm whose cycle does
# not end within this window is terminated, then killed. The window is the
# grace the old wall kill gave an honest cycle (a long session plus its
# evaluate turn) to finish; live 2026-08-21, a PTY session orbited to 335 turns
# and its cycle never closed, which is what the terminate is for.
STOP_GRACE_S = 600
# `tier pause` waits longer for its clean drain: a paused arm is resumed later,
# and a drain is worth more than a fast exit there.
PAUSE_DRAIN_S = 1800

# One event, not one line. The shell version grepped `degenerat|long-cycle|
# repetition guard` and reported 5 for a single abort, because one event writes
# several matching lines. Anchor on the abort sentence alone.
#
# IT IS WRITTEN BY THE AGENT, INTO run.log — not by the server. Both counters
# below read the RUN log for exactly that reason. They read the SERVER log
# until 2026-07-30, which made `degen` a dead signal: every tier arm ever
# recorded degen=0, including one whose long-cycle guard demonstrably fired
# and wrote a runaway capture. A counter that cannot go up reads as "clean".
# The sentence is the agent's own warning (agent/effects/inference.py).
DEGEN_MARKER = DEGENERATE_ABORT_LOG


#: A run's record of itself, rewritten whole by every write (_write_state).
STATE_FILE = "STATE.json"


def read_state(base: Path) -> Optional[dict]:
    """A run's STATE.json, or None when it is missing or unreadable."""
    try:
        data = json.loads((base / STATE_FILE).read_text())
    except Exception:  # noqa: BLE001 -- a fresh or corrupt run
        return None
    return data if isinstance(data, dict) else None


def pid_alive(pid: Any) -> bool:
    """Does this pid name a live process? A process we may not signal is
    alive (it exists; it is just not ours)."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _degen_count(rlog: Path) -> int:
    """Degenerate aborts recorded in an arm's run log."""
    return rlog.read_text(errors="ignore").count(DEGEN_MARKER) if rlog.exists() else 0


#: How each status reads at the end of an arm's past-the-wall record.
_ENDINGS = {
    "completed": "then it ended on its own",
    "jammed": "then the runner stopped it: the jam bound",
    "skipped": "then the operator abandoned it (skip)",
    "paused": "then the operator paused it",
    "parked": "then its mission parked itself",
}


def _past_wall_record(watch: "ArmWatch", status: str) -> str:
    """The arm's record of its time past the wall: how long, every answer and
    on whose word, and how it ended. "" for an arm that ended before its wall."""
    if not watch.inspections:
        return ""
    answered = {j.get("inspection") for j in watch.judgements}
    counts: dict[str, int] = {}
    for j in watch.judgements:
        word = f"{j.get('answer')} ({j.get('by')})"
        counts[word] = counts.get(word, 0) + 1
    unanswered = sum(1 for i in watch.inspections if i.get("n") not in answered)
    if unanswered:
        counts["no answer"] = unanswered
    answers = ", ".join(f"{w} x{c}" for w, c in counts.items())
    if status == "stopped_after_inspection":
        stop = [j for j in watch.judgements if j.get("answer") == "stop"][-1]
        end = f"then {stop.get('by')} stopped it (inspection {stop.get('inspection')})"
    else:
        end = _ENDINGS.get(status, f"then it ended {status}")
    over = max(0, int((watch.leg_s() - watch.wall_s) / 60))
    return (
        f"ran {over}min past its {watch.wall} wall; {len(watch.inspections)} "
        f"inspection(s), answers: {answers}; {end}"
    )


# ── the machine an arm ran on (operator ruling, 2026-12-15) ──────────
# "It probably means that tiers now need the machine noted in the recorded
# write up." An arm runs for a wall of time, so the machine decides how much
# work a model gets done: records made on different machines are not like for
# like (TIER_RUBRIC v2 §2). Every row of an arm that reached a server names
# the machine that server reported (LLMVP `health { machine }`,
# core/resident_models.machine_report), in the one form machine_label writes.
# The server is asked, not this host: it sees the cards it was given, so the
# rig with one 3090 (CUDA_VISIBLE_DEVICES, a dropped card) reads as one.

#: A row's machine when the server could not say. Written out, never "".
MACHINE_UNKNOWN = "unknown"
MACHINE_QUERY = (
    "{ health { machine { host unifiedMemory hostMemoryMib"
    " gpus { description totalMib } } } }"
)


def _gib(mib: Any) -> int:
    return round(int(mib or 0) / 1024)


def machine_label(machine: Any) -> tuple[str, str]:
    """(the record's machine, "") from the server's ``health { machine }``, or
    (MACHINE_UNKNOWN, why it is unknown).

    THE FORM, stated once (TIER_RUBRIC v2 §2):

      discrete cards   ``<host>: 2x NVIDIA GeForce RTX 3090 (24 GiB)``; cards
                       that differ are each counted, in ggml's order:
                       ``<host>: 1x A (24 GiB) + 1x B (12 GiB)``
      unified memory   ``<host>: Apple M1 Ultra, 128 GiB unified``, the HOST's
                       memory: the pool the GPU shares (Metal's own figure is
                       the working-set ceiling that iogpu.wired_limit_mb moves)

    GiB to the nearest whole (a 3090 reports ~23.7). A table with no GPU is
    unknown: a host name alone cannot tell the rig with two 3090s from the rig
    with one."""
    if not isinstance(machine, dict):
        return MACHINE_UNKNOWN, "the server reported no machine"
    # Whitespace collapsed throughout: MANIFEST.txt splits on two spaces.
    host = " ".join(str(machine.get("host") or "").split())
    if not host:
        return MACHINE_UNKNOWN, "the server reported no host name"
    gpus = machine.get("gpus") or []
    if not gpus:
        return MACHINE_UNKNOWN, (
            f"{host} reported no GPU (its bundle could not enumerate them; "
            f"see the server log)"
        )
    counts: dict[tuple[str, int], int] = {}
    for g in gpus:
        name = " ".join(str(g.get("description") or "").split()) or "unnamed GPU"
        key = (name, _gib(g.get("totalMib")))
        counts[key] = counts.get(key, 0) + 1
    if machine.get("unifiedMemory"):
        chips = " + ".join(d if n == 1 else f"{n}x {d}" for (d, _), n in counts.items())
        return f"{host}: {chips}, {_gib(machine.get('hostMemoryMib'))} GiB unified", ""
    cards = " + ".join(f"{n}x {d} ({gib} GiB)" for (d, gib), n in counts.items())
    return f"{host}: {cards}", ""


def machine_text(machines: list) -> str:
    """An arm's machines as one column, in the order its legs ran ("-" for a
    row that never reached a server)."""
    return " then ".join(machines) or "-"


def with_leg(earlier: list, this_leg: str) -> list:
    """An arm's machines (or the configs that served it) with this leg's
    added: once per change, in the order the legs ran."""
    return (
        list(earlier) if earlier and earlier[-1] == this_leg else [*earlier, this_leg]
    )


CONTROL_WORDS = ("skip", "stop", "force-stop", "pause")
# Verbs that end the CHAIN, not merely the current arm.
CHAIN_ENDING = ("stop", "force-stop", "pause")
#: The operator's answer to an inspection, written by `tier judge` as JSON
#: ({answer, arm, inspection, by, at}) and consumed by the runner. A file of
#: its own so a chain verb written at the same moment cannot overwrite it.
JUDGEMENT_FILE = "JUDGEMENT"


@dataclass
class ArmResult:
    """One arm's record in STATE.json's ``results``.

    ``status`` says how the arm ended:

      completed                 it ended on its own: the mission completed, the
                                contemplator cycle cap parked it, or the agent
                                exited
      parked                    the mission parked itself on a fault only the
                                operator can cure (``detail`` names it): its
                                work is not finished and no budget ended it
      stopped_after_inspection  the operator answered an inspection with
                                `tier judge stop` (``judgements`` names who)
      jammed                    the jam bound stopped it (inspection.py)
      skipped                   `tier skip` / `tier force-stop` abandoned it
      paused                    `tier pause` parked it; `tier resume` continues
      unsupported | create_failed | resume_lost   it never ran (``detail``)
      workspace_held            nor did this: its label's last workspace holds a
                                mission `mission clean` refuses to archive

    Rows written before 2026-12-30 read ``completed`` for a ``parked`` arm;
    they are records and are not rewritten (the arm's `.agent` copy has the
    ``gate_blocked`` note).

    Rows written before 2026-12-12 may read ``wall_killed``: under the hard
    wall the runner killed an arm that had not parked 10 minutes past its
    wall, and the staged artifact is what existed at the kill. Those rows are
    records and are not rewritten; read them as the old protocol's end, never
    as one of today's statuses.

    ``run_date`` (YYYY-MM-DD) is the day the batch began, the date in its run
    id, so it tells which protocol the arm ran under; ``minutes`` is how long
    the arm ran, every leg included. A model config's ``tier:`` stub copies
    the two as ``run_date`` and ``run_minutes`` (TIER_RUBRIC v2 §2).

    ``machines`` (since 2026-12-15) is every machine the arm ran on, in
    machine_label's form, once per change, in the order its legs ran: one
    entry for an arm that ran on one machine, two for one resumed or extended
    on another (the record keeps both and is like for like with neither).
    ``MACHINE_UNKNOWN`` where the server could not say; empty only for a row
    whose arm never reached a server (or a row written before the field). A
    config's stub copies it as ``machine`` (TIER_RUBRIC v2 §2).

    ``served`` (since 2026-12-18) is every llmvp config the arm's server ran,
    once per change, in the order its legs ran: the arm's own config for an
    arm run straight through, two entries for one picked back up under a
    variant (`tier resume --serve`). Empty for a row whose arm never reached
    a server, and for a row written before the field, whose legs all ran the
    arm's own config: nothing else could serve an arm then.

    ``leans`` (since 2026-12-25) is how many of the arm's turns LLMVP served at
    each routing lean, every leg included: {"0.5": 412, "0": 3}. A config of
    ``served`` states the lean a turn takes that asks for none; a flow step may
    ask for its own (agent/lean.py), so the config's name alone no longer says
    it. Which turn ran at which is the history's (turns.lean). Empty for a
    model that is not streamed, and for a row written before the field.
    """

    config: str
    status: str
    # Everything below by keyword only: the tally and the pause passed their
    # counts by position, and from 72b9ccef (2026-12-13, ``run_date`` placed
    # fourth) to 2026-12-15 every row carried them one field off (run_date =
    # the file count, files = the compiling .py, py_fail = the goals line,
    # degenerations 0).
    _: KW_ONLY
    minutes: int = 0
    run_date: str = ""
    files: int = 0
    py_ok: int = 0
    py_fail: int = 0
    goals: str = ""
    degenerations: int = 0
    staged: Optional[str] = None
    detail: str = ""
    # The league this arm RAN under and the lifetime cycles it reached.
    # Stored as inputs rather than a derived `short` flag: cyc/h is what
    # drives league placement and it is currently re-derived by hand into
    # YAML comments, so the record should carry the raw numbers. Recorded
    # for grinders too — step37 was a grinder whose cycle count is exactly
    # what revealed the mis-league.
    league: str = ""
    cycles: int = 0
    # The arm's wall, and what happened past it: every inspection ({n, at,
    # arm_min, report, headline, jammed, next_at}) and every answer ({answer,
    # inspection, by, at, arm_min}). Empty for an arm that ended before its
    # wall; an inspection with no answer recorded was left to run on.
    wall: str = ""
    inspections: list = field(default_factory=list)
    judgements: list = field(default_factory=list)
    machines: list = field(default_factory=list)
    served: list = field(default_factory=list)
    leans: dict = field(default_factory=dict)


@dataclass
class ArmWatch:
    """The arm being watched: its clock, its wall, and what was seen past it.

    ``started`` is the epoch second of leg minute 0. A resumed arm's leg clock
    carries the time it had already run (``consumed_s``); an extended arm's
    starts fresh and ``prior_elapsed_s`` carries the earlier legs, so
    ``arm_min`` is always the whole arm."""

    config: str
    league: str
    wall: str
    started: float
    prior_elapsed_s: float = 0.0
    inspections: list = field(default_factory=list)
    judgements: list = field(default_factory=list)
    # The machines the arm has run on, this leg's last (ArmResult.machines).
    machines: list = field(default_factory=list)
    # The llmvp configs that have served it, this leg's last (ArmResult.served).
    served: list = field(default_factory=list)
    # Jam evidence carried between inspections (inspection.tracks), and the
    # degeneration count at the last one.
    tracks: dict = field(default_factory=dict)
    degen_at_last: Optional[int] = None
    # The clock the leg runs on (time.time); TierRun passes its own.
    clock: Any = field(default=time, repr=False, compare=False)

    @property
    def wall_s(self) -> float:
        return parse_duration(self.wall)

    def leg_s(self) -> float:
        return self.clock.time() - self.started

    def arm_min(self, leg_s: Optional[float] = None) -> int:
        leg = self.leg_s() if leg_s is None else leg_s
        return int((leg + self.prior_elapsed_s) / 60)


@dataclass
class TierRun:
    arms: list[str]
    mission: str = "game_challenge_tier"
    # The grinder wall: a grinder arm's first inspection point.
    wall: str = "2h"
    top_phase: str = "quality"
    budget_h: float = 11.0
    leave_server_up: bool = False
    # Per-run OVERRIDES of the contemplator protocol (None = the TIER_RUBRIC
    # v2 §2 defaults above). A cycle cap other than 30 is OFF-PROTOCOL: the arm
    # is not cycle-comparable to arms run under the standard cap, and the batch
    # header says so out loud. A wall other than 4h only moves the first
    # inspection. STATE.json records both, so a later reader can tell.
    contemplator_cycles: Optional[int] = None
    contemplator_wall: Optional[str] = None
    # The functional survey for every arm this batch creates: "on" or "off"
    # (`tier run|resume --functional-survey`), or None for the mission default
    # (MissionConfig.functional_survey: on). STATE.json records it, so a
    # resumed batch keeps it.
    functional_survey: Optional[str] = None
    base: Path = field(default_factory=Path)
    # The day this batch began (YYYY-MM-DD), stamped on every result row. Set
    # by execute() for a fresh base; a re-entry keeps the prior STATE.json's
    # ("" for a batch recorded before rows carried it: never today's date).
    run_date: str = ""
    # What the machine served when the batch began (_production_config), put
    # back when it ends. Set by execute(); None: there was no pointer.
    production_config: Optional[str] = None
    results: list[ArmResult] = field(default_factory=list)
    # Set when this run continues a paused one: {"config", "consumed_s",
    # "prior_elapsed_s"} (an extension adds the snapshot's "mission_id"; a
    # `tier resume --serve` adds "serve", the llmvp config this leg boots).
    # The first arm is then RESUMED (mission resume, remaining wall) rather than
    # created, and its working directory must survive.
    resume_from: Optional[dict] = None
    # The runner's clock: ``.time()`` and ``.sleep(s)``, the time module in
    # production. A test gives the run a fake one, so nothing else in the
    # process sees a fake clock.
    clock: Any = field(default=time, repr=False, compare=False)

    @property
    def cyc_cap(self) -> int:
        return self.contemplator_cycles or CONTEMPLATOR_CYCLES

    def arm_wall(self, league: str) -> str:
        """The wall of an arm in ``league``: its first inspection point."""
        if league == "contemplator":
            return self.contemplator_wall or CONTEMPLATOR_WALL
        return self.wall

    # Arms this base has EVER run, adopted from a prior STATE.json on
    # re-entry. `arms` narrows to the remaining queue on a resume, and
    # writing that as the batch's arm list erased the rest of the record.
    _prior_arms: list[str] = field(default_factory=list)
    _adopted: bool = False

    @property
    def full_arms(self) -> list[str]:
        """Every arm this base has run, prior ones first — never narrows."""
        out = list(self._prior_arms)
        out.extend(a for a in self.arms if a not in out)
        return out

    # ── plumbing ──────────────────────────────────────────────────
    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.base / "batch.log", "a") as fh:
            fh.write(line + "\n")

    # An arm whose re-entry FAILED must not overwrite the good record of its
    # earlier run — STATE.json would then deny an artifact that is still on
    # disk and cited in LADDER.md.
    NON_CLOBBERING = (
        "resume_lost",
        "unsupported",
        "create_failed",
        "workspace_held",
    )

    def _record(self, res: "ArmResult") -> None:
        """One entry per arm label, replacing on re-entry. Every row carries
        the batch's run date."""
        res.run_date = res.run_date or self.run_date
        for i, prior in enumerate(self.results):
            if prior.config != res.config:
                continue
            if res.status in self.NON_CLOBBERING:
                prior.detail = (f"re-entry {res.status}: {res.detail}").strip()[:300]
            else:
                self.results[i] = res
            return
        self.results.append(res)

    def _claim_base(self) -> bool:
        """One worker per base.

        `_active_run()` guards the CLI verbs but NOT the `--_worker` path, and
        a re-entry writes into a directory that may already have a live owner.
        Two workers would interleave STATE.json writes and the loser's arms
        would vanish from the record. Uses the pid the state already carries —
        no new lock file.
        """
        prior = read_state(self.base)
        if prior is None:
            return True  # fresh base
        pid = prior.get("pid")
        if not isinstance(pid, int) or pid == os.getpid() or not pid_alive(pid):
            return True  # ours, or a dead owner's — the base is ours
        self.log(
            f"!! base {self.base.name} is owned by live worker pid {pid} — refusing"
        )
        return False

    def _adopt_prior_state(self) -> None:
        """Inherit a prior STATE.json so a re-entry adds to the record.

        Without this a re-entering worker starts with `results = []` and its
        first write replaces the batch's entire per-arm record with a
        one-element list. That is live today for `tier resume`.
        """
        prior = read_state(self.base)
        if prior is None:
            return  # fresh base, nothing to adopt
        self.run_date = str(prior.get("run_date") or "")
        known = {f.name for f in dataclasses.fields(ArmResult)}
        adopted: list[ArmResult] = []
        for row in prior.get("results") or []:
            if not isinstance(row, dict):
                continue
            try:
                adopted.append(
                    ArmResult(**{k: v for k, v in row.items() if k in known})
                )
            except Exception:  # noqa: BLE001 — a malformed row is not fatal
                continue
        self.results = adopted
        self._prior_arms = [a for a in (prior.get("arms") or []) if isinstance(a, str)]
        self._adopted = True
        if adopted or self._prior_arms:
            self.log(
                f"    adopted prior record: {len(adopted)} arm result(s), "
                f"{len(self._prior_arms)} arm(s) known to this base"
            )

    def _write_state(self, **kw) -> None:
        """STATE.json is ALWAYS a complete picture, never a partial one.

        It was a full overwrite fed by PARTIAL callers, which cost real
        history two ways. `_heartbeat` omits `results`, so every 30s
        rewrite dropped the per-arm record for the rest of the run — a
        batch that died mid-flight lost every finished arm. And `arms`
        came from `self.arms`, which on a re-entry (`tier resume`, and
        now `tier extend`) is only the REMAINING queue, so the record
        forgot which arms the batch ever contained.

        Fixing the contract here rather than at each call site is
        deliberate: the next caller cannot reintroduce it. Cost is
        serialising <=16 small dicts every 30s.
        """
        state = {
            "pid": os.getpid(),
            "base": str(self.base),
            "arms": self.full_arms,
            "mission": self.mission,
            "wall": self.wall,
            # Recorded even when None so a reader can tell "ran under the
            # protocol" from "no field written by an older build".
            "contemplator_cycles": self.contemplator_cycles,
            "contemplator_wall": self.contemplator_wall,
            # What `tier resume` continues with unless told otherwise.
            "top_phase": self.top_phase,
            # The survey override, None for the mission default; `tier
            # resume` continues with it unless told otherwise.
            "functional_survey": self.functional_survey,
            "run_date": self.run_date,
            "results": [r.__dict__ for r in self.results],
            **kw,
        }
        atomic_write_json(str(self.base / STATE_FILE), state, indent=2)

    def _take_control(self) -> Optional[str]:
        """Read and CONSUME a control word. Consuming matters: a `skip` left in
        place would skip every subsequent arm too."""
        ctl = self.base / "CONTROL"
        if not ctl.exists():
            return None
        word = ctl.read_text().strip().lower()
        ctl.unlink(missing_ok=True)
        return word if word in CONTROL_WORDS else None

    def _take_judgement(self, watch: ArmWatch) -> Optional[dict]:
        """Read and CONSUME the operator's answer to an inspection of the arm
        being watched; the record to append to its judgements, or None. An
        answer that is unreadable, names another arm, or comes before the
        arm's first inspection is logged and dropped: `tier judge` refuses
        those, so one here is a race (the arm ended as it was given)."""
        path = self.base / JUDGEMENT_FILE
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            data = None
        path.unlink(missing_ok=True)
        if not isinstance(data, dict) or data.get("answer") not in JUDGEMENTS:
            self.log(f"  !! unreadable judgement dropped: {data!r:.120}")
            return None
        if data.get("arm") != watch.config or not watch.inspections:
            self.log(
                f"  !! judgement for {data.get('arm')!r} dropped: the arm being "
                f"watched is {watch.config!r} with {len(watch.inspections)} "
                f"inspection(s)"
            )
            return None
        return {
            "answer": data["answer"],
            "inspection": data.get("inspection"),
            "by": str(data.get("by") or "?"),
            "at": data.get("at"),
            "arm_min": watch.arm_min(),
        }

    # ── server lifecycle ──────────────────────────────────────────
    @staticmethod
    def _server_pids() -> list[int]:
        out = subprocess.run(
            ["pgrep", "-f", "api/main.py"], capture_output=True, text=True
        ).stdout.split()
        return [int(p) for p in out if p.isdigit()]

    @staticmethod
    def _healthy() -> bool:
        from agent.effects.inference import graphql_sync

        try:
            env = graphql_sync(ENDPOINT, "{ health { status } }", timeout=5)
        except Exception:  # noqa: BLE001 — unreachable is simply not-healthy
            return False
        return ((env.get("data") or {}).get("health") or {}).get("status") == "ok"

    @staticmethod
    def _read_machine() -> tuple[str, str]:
        """The machine the booted server serves on, as a row records it, and
        why it is unknown ("" when it is known): machine_label of the server's
        ``health { machine }``. A server that does not answer, or refuses the
        query (one from before the field), is unknown with its reason."""
        from agent.effects.inference import _join_errors, graphql_sync

        try:
            env = graphql_sync(ENDPOINT, MACHINE_QUERY, timeout=30)
        except Exception as exc:  # noqa: BLE001 — unknown, with the reason
            return MACHINE_UNKNOWN, (
                f"the server did not answer ({type(exc).__name__}: {exc})"[:200]
            )
        if env.get("errors"):
            return MACHINE_UNKNOWN, (
                f"the server refused the query: {_join_errors(env['errors'])}"[:200]
            )
        return machine_label(
            ((env.get("data") or {}).get("health") or {}).get("machine")
        )

    def _stop_server(self) -> bool:
        pids = self._server_pids()
        if not pids:
            return True
        for p in pids:
            try:
                os.kill(p, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = self.clock.time() + TERM_WAIT_S
        while self.clock.time() < deadline:
            if not self._server_pids():
                return True
            self.clock.sleep(1)
        # See the module docstring: an abandoned generation blocks uvicorn's
        # graceful shutdown indefinitely. Escalation is the ratified answer.
        self.log(
            f"  server ignored SIGTERM for {TERM_WAIT_S}s "
            f"(abandoned-generation block) — escalating to SIGKILL"
        )
        for p in self._server_pids():
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.clock.sleep(3)
        return not self._server_pids()

    def _boot_server(self, config: str, slog: Path) -> str:
        """Boot LLMVP on `config`; "" once health reports "ok" (what the
        --backend launcher waits on), else why not. A startup that fails ends
        the server process (startup is awaited before it accepts a
        connection), so the process's exit is the failure.

        A server log already at `slog` is an earlier leg's (the arm was paused
        and resumed, or extended): it is kept beside the new one
        (_keep_earlier_leg), never written over."""
        pointer_file().write_text(config)
        self._keep_earlier_leg(slog)
        with open(slog, "w") as fh:
            server = subprocess.Popen(
                [str(ROOT / "llmvp" / ".venv" / "bin" / "python"), "api/main.py"],
                cwd=ROOT / "llmvp",
                stdout=fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        deadline = self.clock.time() + BOOT_TIMEOUT_S
        while self.clock.time() < deadline:
            if self._healthy():
                return ""
            if server.poll() is not None:
                return f"server exited during boot (exit {server.returncode})"
            self.clock.sleep(10)
        return f"no healthy server within {BOOT_TIMEOUT_S}s"

    @staticmethod
    def _keep_earlier_leg(slog: Path) -> None:
        """Move a server log that already holds text to <stem>.leg<N><suffix>,
        N the first number not taken. A resumed or extended arm boots its
        server again into the same file name; the earlier leg's log (its
        drafter counters, its aborted generations) is the arm's record and was
        lost to that boot's truncation on 2026-12-16."""
        if not slog.is_file() or slog.stat().st_size == 0:
            return
        n = 1
        while (kept := slog.with_name(f"{slog.stem}.leg{n}{slog.suffix}")).exists():
            n += 1
        slog.rename(kept)

    # ── artifact accounting ───────────────────────────────────────
    @staticmethod
    def _authored(work: Path) -> list[Path]:
        """Authored files only. The first tier run reported 622 files for one
        model and 80 for another — a 7x 'productivity gap' that was .venv,
        __pycache__ and .ruff_cache. Real counts were 9 and 11. Skips the
        directories staging strips, so the count matches the staged tree."""
        from agent.tier.stage import STRIP_DIRS

        return [
            p
            for p in work.rglob("*")
            if p.is_file()
            and not STRIP_DIRS & set(p.relative_to(work).parts)
            and p.name != "OUTCOME"
        ]

    def _stage(
        self,
        work: Path,
        slot: int,
        config: str,
        minutes: int,
        machines: list,
        *,
        parked: str = "",
    ) -> Optional[str]:
        """Strip, blind-scan, and copy somewhere /tmp cannot eat — immediately,
        so judging can begin while the next arm boots. The directory is an index,
        never the model name, and the map lives outside the staged tree.

        `slot` comes from _slot_for, NOT the loop index — see its docstring.
        `parked` is the fault the arm's mission parked itself on, for the
        manifest rows.
        """
        if not self._authored(work):
            self.log("  no authored files — nothing to stage (tier 3 candidate)")
            self._manifest("-", config, "NO_ARTIFACT", minutes, machines, parked=parked)
            return None
        dest = self.base / "staged" / f"arm{slot:02d}"
        replacing = dest.is_dir()
        slog = self.base / f"stage_{config}.log"
        # The scan's verdict (counts only), outside the staged tree.
        verdict_path = self.base / f"stage_{config}.json"
        verdict_path.unlink(missing_ok=True)
        with open(slog, "w") as fh:
            rc = subprocess.run(
                [
                    sys.executable,
                    str(STAGE_SCRIPT),
                    "--judges",
                    "1",
                    # THE ARM CANNOT PASS CARRYING ITS OWN NAME. stage.py's
                    # denylist is maintained by hand and cannot contain a model
                    # nobody has tiered yet — live, an arm shipped
                    # "# Muse Glimmer 30b" as its README title and the scan
                    # called it judgeable. We know the config here; say so.
                    "--arm-identifier",
                    config,
                    "--out",
                    str(dest),
                    "--verdict",
                    str(verdict_path),
                    str(work),
                ],
                stdout=fh,
                stderr=subprocess.STDOUT,
            ).returncode
        if rc != 0:
            self.log(f"  STAGE FAILED — see {slog}")
            self._manifest(
                "-", config, "STAGE_FAILED", minutes, machines, parked=parked
            )
            return None
        (dest / "KEY.json").unlink(
            missing_ok=True
        )  # redundant, and it names the config
        # MODEL-name leaks block a judgement; framework names do not. hy3's arm
        # was manifested `staged_with_leaks` on one hit — `main.py:16` containing
        # 'Ouroboros', the game's own title screen byline — which is present in
        # every arm and identifies none of them. stage.py writes the two counts
        # to --verdict; no verdict is read as a leak (fail closed).
        try:
            verdict = json.loads(verdict_path.read_text())
            leaked = int(verdict["leaks"]) > 0
            advisory = int(verdict["advisory"]) > 0
        except (OSError, ValueError, TypeError, KeyError):
            self.log(
                "  !! stage.py produced no identifier-scan verdict — "
                "treating as UNBLINDED"
            )
            leaked, advisory = True, False
        note = (
            "  !! MODEL-NAME LEAK — DO NOT JUDGE"
            if leaked
            else (
                "  (no model names; framework byline only)"
                if advisory
                else "  (scan clean)"
            )
        )
        self.log(f"  staged -> {dest}{note}")
        if replacing:
            # stage.py rmtree's the destination, so the prior artifact is
            # already gone by here. Say so in the record: MANIFEST is
            # append-only, and a second `staged` row would read as a second
            # artifact rather than a replacement of a cited one.
            self.log(f"  REPLACED the artifact previously staged at {dest}")
        self._manifest(
            str(dest),
            config,
            (
                "BLOCKED_model_name_leak"
                if leaked
                else ("staged_extended" if replacing else "staged")
            ),
            minutes,
            machines,
            parked=parked,
        )
        return str(dest)

    def _manifest(
        self,
        dest: str,
        config: str,
        status: str,
        minutes: int,
        machines: list,
        *,
        parked: str = "",
    ) -> None:
        """One MANIFEST row: where the artifact went, the arm, the batch's run
        date, the arm's minutes and machines, and the status (always last),
        with the fault the arm's mission parked itself on, if one did."""
        if parked:
            status = f"{status}; parked: {parked}"
        with open(self.base / "MANIFEST.txt", "a") as fh:
            fh.write(
                f"{dest}  {config}  {self.run_date or '-'}  {minutes}min  "
                f"{machine_text(machines)}  {status}\n"
            )

    # ── one arm ───────────────────────────────────────────────────
    @staticmethod
    def _terminate(proc: subprocess.Popen, wait_s: int = 60) -> None:
        """SIGTERM the agent, then SIGKILL it if it has not exited in wait_s."""
        proc.terminate()
        try:
            proc.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            proc.kill()

    def _drain_arm(
        self,
        work: Path,
        proc: subprocess.Popen,
        started: float,
        *,
        why: str,
        grace_s: int,
        term_wait_s: int = 60,
    ) -> None:
        """End the arm through the mission's own pause, then terminate it if it
        has not drained within ``grace_s``. The one stop path for `tier pause`,
        a `judge stop` and the jam bound; they differ only in ``grace_s``.

        NOT proc.terminate() first. `mission pause` pushes an event and
        agent/loop.py drains at the next cycle boundary, so no generation is
        abandoned and the mission is left paused (resumable, extendable)."""
        mins = int((self.clock.time() - started) / 60)
        self.log(
            f"  {why} at {mins}min — pushing mission pause, waiting up to "
            f"{grace_s // 60}min for a clean park"
        )
        subprocess.run(
            [
                sys.executable,
                "ouroboros.py",
                "mission",
                "pause",
                "--working-dir",
                str(work),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        deadline = self.clock.time() + grace_s
        while proc.poll() is None and self.clock.time() < deadline:
            self.clock.sleep(5)
        if proc.poll() is None:
            self.log(f"  no clean park within {grace_s // 60}min — terminating")
            self._terminate(proc, term_wait_s)

    def _read_peek(self, tail: int) -> list[dict]:
        """The server's peek; the evidence source a test replaces."""
        return inspection.read_peek(ENDPOINT, tail)

    def _read_health(self) -> dict:
        return inspection.read_health(ENDPOINT)

    def _inspect(self, idx: int, watch: ArmWatch, work: Path, rlog: Path) -> dict:
        """One inspection of an arm past its wall: two peeks PEEK_GAP_S apart,
        the server's health, the mission's records and the run log. Writes the
        report beside the run's logs and returns its record (also appended to
        ``watch.inspections``). Nothing here can raise into the runner: a
        source that does not answer is reported as such."""
        n = len(watch.inspections) + 1
        first: list[dict] = []
        second: Optional[list[dict]] = None
        peek_error = ""
        try:
            first = self._read_peek(0)
        except Exception as exc:  # noqa: BLE001 — reported, not raised
            peek_error = f"{type(exc).__name__}: {exc}"[:200]
        self.clock.sleep(PEEK_GAP_S)
        try:
            second = self._read_peek(REPEAT_WINDOW_CHARS)
        except Exception as exc:  # noqa: BLE001
            peek_error = f"{type(exc).__name__}: {exc}"[:200]
        gens, ended = [], []
        if second is not None:
            gens, ended = inspection.observe(first, second, watch.tracks)
            # A peek that did not answer is no evidence either way: the stall
            # chain carries over it to the next inspection that does read.
            watch.tracks = inspection.tracks(gens)
        health, health_error = {}, ""
        try:
            health = self._read_health()
        except Exception as exc:  # noqa: BLE001
            health_error = f"{type(exc).__name__}: {exc}"[:200]
        files = self._authored(work)
        newest: Optional[tuple[str, float]] = None
        for p in files:
            try:
                mtime = p.stat().st_mtime
            except OSError:
                continue  # removed by the arm since the walk
            if newest is None or mtime > newest[1]:
                newest = (str(p.relative_to(work)), mtime)
        degen = _degen_count(rlog)
        tail = ""
        if rlog.exists():
            tail = "\n".join(rlog.read_text(errors="ignore").splitlines()[-5:])
        leg = watch.leg_s()
        nxt = next_inspection_s(leg, watch.wall_s)
        now = self.clock.time()
        insp = Inspection(
            n=n,
            at=now,
            arm_min=watch.arm_min(leg),
            over_min=int((leg - watch.wall_s) / 60),
            wall=watch.wall,
            next_at=now + (nxt - leg),
            next_arm_min=watch.arm_min(nxt),
            generations=gens,
            ended=ended,
            peek_error=peek_error,
            health=health,
            health_error=health_error,
            mission=inspection.mission_evidence(work, _mission_doc(work)),
            files=len(files),
            newest_file=newest,
            degen_total=degen,
            degen_since=(
                None if watch.degen_at_last is None else degen - watch.degen_at_last
            ),
            run_log_tail=tail,
        )
        watch.degen_at_last = degen
        report = self.base / f"{watch.config}_inspection_{n:02d}.txt"
        report.write_text(
            inspection.render_report(
                insp,
                arm=watch.config,
                league=watch.league,
                position=f"{idx}/{len(self.arms)}",
                run_dir=self.base,
                judgements=watch.judgements,
                stop_grace_s=STOP_GRACE_S,
            )
        )
        head = inspection.headline(insp)
        record = {
            "n": n,
            "at": inspection.stamp(now),
            "arm_min": insp.arm_min,
            "report": str(report),
            "headline": head,
            "jammed": bool(insp.jammed),
            "next_at": None if insp.jammed else inspection.stamp(insp.next_at),
            "next_arm_min": None if insp.jammed else insp.next_arm_min,
        }
        watch.inspections.append(record)
        self.log(f"  INSPECTION {n} at {insp.arm_min}min: {head}")
        self.log(f"     report: {report}")
        if not insp.jammed:
            self.log(
                "     answer: ouroboros.py tier judge continue | stop "
                f"(no answer: next inspection at {insp.next_arm_min}min)"
            )
        return record

    def _watch_arm(
        self,
        idx: int,
        watch: ArmWatch,
        proc: subprocess.Popen,
        work: Path,
        slog: Path,
        rlog: Path,
    ) -> tuple[Optional[str], Optional[str]]:
        """Poll a running arm until it ends: (the control word that ended it,
        the status the runner ended it with), each None when not that.

        Past its wall the arm is inspected at every inspection point and runs
        on until it is answered; `judge stop` and the jam bound end it through
        the mission's pause (``_drain_arm``)."""
        control = None
        due = next_inspection_s(watch.leg_s(), watch.wall_s)
        while proc.poll() is None:
            self._heartbeat(idx, watch, work, slog, rlog, due)
            if watch.leg_s() >= due:
                record = self._inspect(idx, watch, work, rlog)
                due = next_inspection_s(watch.leg_s(), watch.wall_s)
                self._heartbeat(idx, watch, work, slog, rlog, due)
                if record["jammed"]:
                    self._drain_arm(
                        work,
                        proc,
                        watch.started,
                        why="JAMMED (the jam bound)",
                        grace_s=STOP_GRACE_S,
                    )
                    return None, "jammed"
                if proc.poll() is not None:
                    break
            answer = self._take_judgement(watch)
            if answer:
                watch.judgements.append(answer)
                self.log(
                    f"  judgement on inspection {answer['inspection']}: "
                    f"{answer['answer']} ({answer['by']}) at {answer['arm_min']}min"
                )
                self._heartbeat(idx, watch, work, slog, rlog, due)
                if answer["answer"] == "stop":
                    self._drain_arm(
                        work,
                        proc,
                        watch.started,
                        why=f"stop judged by {answer['by']}",
                        grace_s=STOP_GRACE_S,
                    )
                    return None, "stopped_after_inspection"
            word = self._take_control()
            if word:
                control = word
                if word == "pause":
                    self._drain_arm(
                        work,
                        proc,
                        watch.started,
                        why="pause",
                        grace_s=PAUSE_DRAIN_S,
                        term_wait_s=120,
                    )
                    break
                if word in ("skip", "force-stop"):
                    mins = int(watch.leg_s() / 60)
                    self.log(f"  {word} at {mins}min — ending this arm")
                    self._terminate(proc)
                    break
                self.log("  stop requested — the chain ends when this arm ends")
            self.clock.sleep(POLL_S)
        return control, None

    def _run_arm(
        self, idx: int, config: str, resume: Optional[dict] = None
    ) -> tuple[ArmResult, Optional[str]]:
        # `config` is the ARM LABEL (may carry a [c]/[g] league suffix for a
        # league:both model); `cfg` is the bare llmvp config the server and
        # mission consume. Workspace/logs/results key by the LABEL so a both-
        # model's two arms stay distinct.
        try:
            cfg, league = arm_league(config)
        except ConfigRefusal as why:
            # BEFORE the workspace and the server are touched, for a fresh arm
            # and a resumed one alike. A fresh arm's first act is to remove
            # the label's last workspace, and a name the server cannot resolve
            # boots nothing: the old workspace would be gone for an arm that
            # never ran (found 2026-12-14, when the DeepSeek configs were
            # archived with their workspaces still on disk). An arm whose
            # chain states no league, or a word outside LEAGUES, has no wall
            # and cycle budget to run under. `tier run` and `tier resume`
            # refuse such a batch before it starts (batch_refusals); this is
            # the worker's own check, which meets each arm hours apart.
            self.log(f"\n─── ARM {idx}/{len(self.arms)}: {config} ───")
            self.log(f"  UNSUPPORTED — {why}")
            self._manifest("-", config, "UNSUPPORTED", 0, [])
            return ArmResult(config, "unsupported", detail=why.reason), None
        work = tier_work_dir(config, for_create=resume is None)
        if resume is None:
            # The label's last workspace is archived, never removed (the
            # operator, 2026-12-25), before the server is touched. What
            # `mission clean` refuses to take stays, and the arm does not start:
            # another arm's mission is not lost for this one.
            from agent.cleanup.aside import Held, set_aside

            try:
                archived = set_aside(work, starting=self.base, arm=config)
            except Held as held:
                self.log(f"\n─── ARM {idx}/{len(self.arms)}: {config} ───")
                self.log(f"  NOT STARTED — {work} holds an earlier mission:")
                for why in held.why:
                    self.log(f"     {why}")
                self.log(f"     settle it, then run the arm again: {held.command}")
                self._manifest("-", config, "WORKSPACE_HELD", 0, [])
                return (
                    ArmResult(config, "workspace_held", detail=str(held)[:300]),
                    None,
                )
            if archived:
                self.log(
                    f"  {config}: its last workspace is archived in {archived.archive}"
                )
                for c in archived.cited.found:
                    self.log(f"     cited by [{c.how}] {c.where}: {c.what}")
                for e in archived.cited.evidence:
                    self.log(f"     the evidence stays: {e.staged}, {e.agent_copy}")
            work.mkdir(parents=True, exist_ok=True)
        elif not (work / ".agent").is_dir():
            # /tmp is not durable. If the workspace is gone the arm cannot be
            # resumed, and silently starting it over would mis-report an arm
            # part-way through its clock as a fresh one.
            self.log(f"  CANNOT RESUME — {work}/.agent is gone (/tmp was cleared)")
            return (
                ArmResult(
                    config,
                    "resume_lost",
                    detail="working dir vanished; re-run this arm fresh",
                ),
                None,
            )
        if resume is not None and resume.get("mission_id"):
            # Second enforcement of the workspace-identity guard. The CLI
            # already checked, but discovery and boot are seconds apart and
            # /tmp/tier/<label> is keyed by model name alone — a concurrent
            # batch could claim it in between. Resuming a stranger's mission
            # would stage it over this run's artifact, which is a cited key.
            live = mission_id(work)
            if live and live != resume["mission_id"]:
                self.log(
                    f"  CANNOT RESUME — {work} now holds mission {live}, "
                    f"not {resume['mission_id']} (a later batch reused it)"
                )
                return (
                    ArmResult(
                        config,
                        "resume_lost",
                        detail=(
                            f"workspace reused by mission {live}; "
                            f"re-run this arm fresh"
                        ),
                    ),
                    None,
                )
        slog, rlog = self.base / f"{config}_server.log", self.base / f"{config}_run.log"
        self.log(f"\n─── ARM {idx}/{len(self.arms)}: {config} ───")

        # A resumed or extended arm continues its row (the re-entry result
        # replaces the earlier one).
        prior = (
            next((r for r in self.results if r.config == config), None)
            if resume is not None
            else None
        )
        # What serves this leg: the arm's own config, or what served its last
        # leg, unless `tier resume --serve` names a variant. A row written
        # before 2026-12-18 names none: its legs ran the arm's own config.
        served_before = (prior.served or [cfg]) if prior is not None else []
        serve = (resume or {}).get("serve") or (
            served_before[-1] if served_before else cfg
        )
        served = with_leg(served_before, serve)
        if serve != cfg:
            self.log(f"  served by: {serve}")
        if served_before and served_before[-1] != serve:
            self.log(
                f"  !! SERVER CONFIG CHANGED — the arm's earlier legs were served "
                f"by {' then '.join(served_before)}; this leg is served by {serve}. "
                f"The record keeps both, in the order run"
            )

        if not self._stop_server():
            return ArmResult(config, "skipped", detail="server would not stop"), None
        failed = self._boot_server(serve, slog)
        if failed:
            why = f"{failed}; see {slog.name}"
            self.log(f"  UNSUPPORTED — {why[:120]}")
            self._manifest("-", config, "UNSUPPORTED", 0, [])
            return ArmResult(config, "unsupported", detail=why[:200]), None
        if "Could not load static tokens" in slog.read_text(errors="ignore"):
            self.log("  !! static tokens FAILED — no system block this arm")
        self.log("  server up")
        machine, unknown_why = self._read_machine()
        if unknown_why:
            self.log(
                f"  !! MACHINE UNKNOWN — {unknown_why}; the record says "
                f"{MACHINE_UNKNOWN!r}"
            )
        else:
            self.log(f"  machine: {machine}")
        # The row keeps its earlier legs' machines, and this leg's when it
        # differs. A row written before 2026-12-15 names none, so its legs'
        # machine is unknown.
        earlier = (prior.machines or [MACHINE_UNKNOWN]) if prior is not None else []
        machines = with_leg(earlier, machine)
        if earlier and earlier[-1] != machine:
            self.log(
                f"  !! MACHINE CHANGED — the arm's earlier legs ran on "
                f"{machine_text(earlier)}; this leg runs on {machine}. The record "
                f"keeps both and is like for like with neither (TIER_RUBRIC v2 §2)"
            )

        consumed = float(resume["consumed_s"]) if resume else 0.0
        # Elapsed the RECORD should show, kept separate from the leg clock the
        # inspections count on. An extend deliberately gets consumed_s=0 (a
        # fresh wall) but must still report total arm time — cyc/h drives
        # league placement, and a number covering only the last leg would
        # inflate the rate of exactly the arms whose rate is in question.
        prior_elapsed = float((resume or {}).get("prior_elapsed_s", 0.0) or 0.0)
        # A fresh arm's mission is created with it; a resumed one keeps what
        # its mission was created with.
        if resume is None:
            create = subprocess.run(
                [
                    sys.executable,
                    *mission_create_argv(
                        self.mission, work, self.top_phase, self.functional_survey
                    ),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=900,
            )
            if create.returncode != 0:
                self.log("  TIER 3 (create) — mission create failed")
                self._manifest("-", config, "TIER3_CREATE", 0, machines)
                return (
                    ArmResult(
                        config,
                        "create_failed",
                        detail=create.stderr[-300:],
                        machines=machines,
                        served=served,
                    ),
                    None,
                )
        else:
            subprocess.run(
                [
                    sys.executable,
                    "ouroboros.py",
                    "mission",
                    "resume",
                    "--working-dir",
                    str(work),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=120,
            )

        wall = self.arm_wall(league)
        remaining_cycles = (
            max(1, self.cyc_cap - cycles_consumed(work))
            if league == "contemplator"
            else None
        )
        # The leg clock: a resumed arm carries the time it already ran, so it
        # keeps its place on the inspection schedule; an extend starts it at 0.
        watch = ArmWatch(
            config=config,
            league=league,
            wall=wall,
            started=self.clock.time() - consumed,
            prior_elapsed_s=prior_elapsed,
            machines=machines,
            served=served,
            clock=self.clock,
        )
        if prior is not None:
            # The arm's earlier legs: their inspections and answers stay in
            # its record (the re-entry result replaces the earlier one).
            watch.inspections = list(prior.inspections)
            watch.judgements = list(prior.judgements)
        due = next_inspection_s(consumed, watch.wall_s)
        cap = (
            f", {remaining_cycles}/{self.cyc_cap} cycles left"
            if remaining_cycles is not None
            else ""
        )
        if resume:
            self.log(
                f"  resuming at {int(consumed/60)}min consumed — next inspection "
                f"in {int((due - consumed) / 60)}min (wall {wall}){cap}"
            )
        else:
            self.log(
                f"  mission running (league={league}, functional survey "
                f"{self.functional_survey or 'mission default'}, wall {wall} = "
                f"first inspection"
                + (f", cap {self.cyc_cap} cycles" if remaining_cycles else "")
                + ")"
            )

        # What the mission parked on in an earlier leg is not how this one ends.
        old_faults = gate_faults(work)
        env = {**os.environ, "OURO_LLMVP": ENDPOINT}
        # No --max-wall-clock: the agent would park itself at the wall, and the
        # wall is an inspection point, not the arm's end (TIER_RUBRIC v2 §2).
        with open(rlog, "a" if resume else "w") as fh:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "ouroboros.py",
                    "start",
                    "--working-dir",
                    str(work),
                ]
                + (
                    ["--max-cycles", str(remaining_cycles)]
                    if remaining_cycles is not None
                    else []
                ),
                cwd=ROOT,
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
            )

        control, ended_by = self._watch_arm(idx, watch, proc, work, slog, rlog)
        proc.wait()

        elapsed_s = watch.leg_s() + prior_elapsed
        if control == "pause":
            # A paused arm is NOT staged: it is unfinished on purpose and will
            # be judged only once it has ended.
            # consumed_s is the LEG clock and must stay the leg only — `tier
            # resume` restarts the clock from it, so folding prior elapsed in
            # would move the arm's inspection points by the earlier legs.
            # prior_elapsed rides separately so the RECORD stays total.
            self._paused_state = {
                "config": config,
                "work": str(work),
                "consumed_s": elapsed_s - prior_elapsed,
                "prior_elapsed_s": prior_elapsed,
                "index": idx,
            }
            return (
                ArmResult(
                    config,
                    "paused",
                    minutes=int(elapsed_s / 60),
                    files=len(self._authored(work)),
                    wall=wall,
                    inspections=watch.inspections,
                    judgements=watch.judgements,
                    machines=watch.machines,
                    served=watch.served,
                    leans=_leans(work),
                ),
                control,
            )

        res = self._tally(config, work, rlog, int(elapsed_s / 60))
        fault = ""
        if ended_by:
            res.status = ended_by
        elif control in ("skip", "force-stop"):
            res.status = "skipped"
        elif mission_state(work)[0] == "paused" and (
            new := [c for i, c in gate_faults(work).items() if i not in old_faults]
        ):
            res.status, fault = "parked", new[-1]
        else:
            res.status = "completed"
        res.wall = wall
        res.inspections = watch.inspections
        res.judgements = watch.judgements
        res.machines = watch.machines
        res.served = watch.served
        res.detail = "; ".join(
            filter(None, [_past_wall_record(watch, res.status), fault])
        )
        res.league = league
        res.cycles = cycles_consumed(work)
        rate = (res.cycles / (res.minutes / 60)) if res.minutes else 0.0
        self.log(
            f"  done {res.minutes}min files={res.files} "
            f"py_ok={res.py_ok} py_fail={res.py_fail} degen={res.degenerations} "
            f"{'leans=' + str(res.leans) + ' ' if res.leans else ''}"
            f"| {res.cycles} cyc ({rate:.1f} cyc/h) | {res.goals}"
        )
        if fault:
            self.log(f"  !! PARKED ON A FAULT — {fault}")
        if (
            league == "contemplator"
            and res.cycles < self.cyc_cap
            and res.status != "completed"
        ):
            # Something other than its cycle budget ended this arm, so there
            # is unspent budget an extend can finish (if the mission parked).
            # Say it here, at the moment it happens, with the command written.
            self.log(
                f"  !! SHORT FINISH — {res.cycles}/{self.cyc_cap} cycles; "
                f"ended {res.status}, not by its cycle budget"
            )
            self.log(
                f"     ouroboros.py tier extend --run {self.base.name} "
                f"--arm {config}"
            )
        res.staged = self._stage(
            work,
            self._slot_for(idx, config),
            config,
            res.minutes,
            res.machines,
            parked=fault,
        )
        self._snapshot_agent(work, config)
        return res, control

    def _slot_for(self, idx: int, config: str) -> int:
        """The staged slot this arm owns.

        `staged/armNN` is a PUBLISHED CITATION KEY — dev/blind_panel/LADDER.md
        cites artifacts as `tier_<stamp>/staged/armNN` — so a re-entry must
        write back into the arm's own slot rather than wherever it happens to
        land in the current queue.

        It used to be the loop index over `self.arms`, which on ANY re-entry
        is the remaining queue restarting at 1. `tier resume` on arm 3 of 6
        therefore re-staged into `arm01`, and stage.py:184 rmtree's the
        destination first — silently destroying arm 1's artifact. That is
        live today, not a hazard introduced by extend.

        A fresh arm keeps `idx` deliberately: arms that produce no artifact
        consume no slot, so deriving from the manifest would renumber a
        fresh run and invalidate the citations.
        """
        prior = arm_slot(self.base, config)
        if prior is not None:
            return prior
        return next_free_slot(self.base) if self._adopted else idx

    def _snapshot_agent(self, work: Path, config: str) -> None:
        """Telemetry for the OBSERVED half of the record — and the run-local
        mission identity `tier extend` verifies a workspace against.

        `cp -a SRC DST` with DST an existing directory copies INTO it, so a
        re-entry produced `<label>_agent/.agent/` and the snapshot at the
        expected path silently stopped updating. Clear first; `.agent`
        accumulates, so the newer copy is a superset of the old.
        """
        agent_dir = work / ".agent"
        if not agent_dir.is_dir():
            return
        dest = self.base / f"{config}_agent"
        subprocess.run(["rm", "-rf", str(dest)])
        subprocess.run(["cp", "-a", str(agent_dir), str(dest)])

    def _tally(self, config: str, work: Path, rlog: Path, minutes: int) -> ArmResult:
        files = self._authored(work)
        ok = bad = 0
        for p in (f for f in files if f.suffix == ".py"):
            try:
                compile(p.read_text(errors="ignore"), str(p), "exec")
                ok += 1
            except SyntaxError:
                bad += 1
        goals = ""
        try:
            st = subprocess.run(
                [
                    sys.executable,
                    "ouroboros.py",
                    "mission",
                    "status",
                    "--working-dir",
                    str(work),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=90,
            )
            goals = " ".join(
                ln.strip()
                for ln in st.stdout.splitlines()
                if "Status:" in ln or "Goals (" in ln
            )
        except Exception:  # noqa: BLE001 — a status hang must not lose the arm
            goals = "(status unavailable)"
        degen = _degen_count(rlog)
        return ArmResult(
            config,
            "completed",
            minutes=minutes,
            files=len(files),
            py_ok=ok,
            py_fail=bad,
            goals=goals,
            degenerations=degen,
            leans=_leans(work),
        )

    def _heartbeat(
        self,
        idx: int,
        watch: ArmWatch,
        work: Path,
        slog: Path,
        rlog: Path,
        due_s: float,
    ) -> None:
        """HEARTBEAT.txt and STATE.json for the arm being watched; ``due_s`` is
        the leg time of its next inspection."""
        files = self._authored(work)
        degen = _degen_count(rlog)
        tail = ""
        if rlog.exists():
            tail = "\n".join(rlog.read_text(errors="ignore").splitlines()[-5:])
        leg = watch.leg_s()
        latest = watch.inspections[-1] if watch.inspections else None
        judge = (
            f"judgement      : ouroboros.py tier judge continue | stop   "
            f"(inspection {latest['n']}: {latest['report']})\n"
            if latest
            else ""
        )
        body = (
            f"arm            : {idx}/{len(self.arms)}  {watch.config}\n"
            f"run_date       : {self.run_date or '-'}\n"
            f"machine        : {machine_text(watch.machines)}\n"
            f"served_by      : {' then '.join(watch.served) or '-'}\n"
            f"elapsed_min    : {watch.arm_min(leg)}   (wall {watch.wall}; next "
            f"inspection at {watch.arm_min(due_s)}min)\n"
            f"authored_files : {len(files)}  "
            f"(py {sum(1 for f in files if f.suffix == '.py')})\n"
            f"degenerations  : {degen}   (events, not log lines)\n"
            f"server_healthy : {self._healthy()}\n"
            f"control        : ouroboros.py tier skip | stop | force-stop | pause\n"
            f"{judge}"
            f"--- run.log tail ---\n{tail}\n"
        )
        (self.base / "HEARTBEAT.txt").write_text(body)
        self._write_state(
            current_arm=watch.config,
            index=idx,
            elapsed_min=watch.arm_min(leg),
            files=len(files),
            degenerations=degen,
            arm_wall=watch.wall,
            arm_machines=watch.machines,
            arm_served=watch.served,
            next_inspection_min=watch.arm_min(due_s),
            next_inspection_at=inspection.stamp(self.clock.time() + due_s - leg),
            inspection=latest,
            inspections=watch.inspections,
            judgements=watch.judgements,
        )

    # ── the chain ─────────────────────────────────────────────────
    def execute(self) -> int:
        self.base.mkdir(parents=True, exist_ok=True)
        self.production_config = _production_config(self.base)
        (self.base / "staged").mkdir(exist_ok=True)
        (self.base / "MANIFEST.txt").touch()
        if not self._claim_base():
            return 1
        if self.leave_server_up and self.production_config is None:
            self.log(f"REFUSED: {LEAVE_UP_REFUSAL}")
            return 1
        self._adopt_prior_state()
        if not self._adopted:
            self.run_date = time.strftime("%Y-%m-%d")
        self.log(
            f"=== tier batch · {len(self.arms)} arms · wall {self.wall} "
            f"(contemplators {self.arm_wall('contemplator')}), then an "
            f"inspection every {inspection.INSPECT_EVERY_S // 60}min until judged "
            f"· budget {self.budget_h}h ==="
        )
        if self.contemplator_cycles:
            # Loud on purpose. A contemplator arm run off the 30-cycle cap is
            # not cycle-comparable to the arms already in TIER_JUDGEMENTS, and
            # the batch log is where a later reader looks first.
            self.log(
                f"    !! OFF-PROTOCOL contemplator cap — {self.cyc_cap} cycles "
                f"(protocol: {CONTEMPLATOR_CYCLES}) — NOT cycle-comparable to "
                f"standard arms"
            )
        if self.contemplator_wall:
            self.log(
                f"    contemplator wall {self.contemplator_wall} (protocol "
                f"{CONTEMPLATOR_WALL}): moves the first inspection only"
            )
        # THE PHASE CEILING IS PROVENANCE. An arm stopped at `structural` did
        # not attempt the phases that exercise what it built, so its artifact is
        # not comparable with one run to `quality` — and the batch log recorded
        # mission and rubric but not this, leaving archived arms unanswerable on
        # it after the fact. Live: a structural-only arm produced a tree whose
        # every defect was "authored but never exercised", which is exactly the
        # class the later phases exist to catch.
        self.log(
            f"    mission={self.mission} rubric={_rubric_version()} "
            f"top_phase={self.top_phase} "
            f"functional_survey={self.functional_survey or 'mission default'} "
            f"base={self.base}"
        )
        t0 = self.clock.time()

        for idx, config in enumerate(self.arms, 1):
            if (self.clock.time() - t0) / 3600 >= self.budget_h:
                self.log(
                    f"=== BUDGET REACHED — not starting {config}. "
                    f"Remaining: {', '.join(self.arms[idx-1:])}"
                )
                self._remaining = self.arms[idx - 1 :]
                break
            word = self._take_control()
            if word in CHAIN_ENDING:
                self.log(f"=== {word} before {config} — ending the chain ===")
                self._remaining = self.arms[idx - 1 :]
                break
            # Only the FIRST arm of a resumed run continues a paused mission;
            # everything after it starts fresh.
            resume, self.resume_from = self.resume_from, None
            res, control = self._run_arm(idx, config, resume=resume)
            self._record(res)
            if control in CHAIN_ENDING:
                self.log(f"=== {control} — ending the chain ===")
                # A pause keeps the CURRENT arm at the head of the queue so it
                # is the one resumed; stop/force-stop drop it.
                self._remaining = (
                    self.arms[idx - 1 :] if control == "pause" else self.arms[idx:]
                )
                break

        self._finish()
        return 0

    def _finish(self) -> None:
        paused = getattr(self, "_paused_state", None)
        self.log("\n=== pausing ===" if paused else "\n=== ending ===")
        self._stop_server()
        prod = self.production_config
        if prod is None:
            pointer_file().unlink(missing_ok=True)
        else:
            pointer_file().write_text(prod)
        # A pause exists to free the machine for other work, so the server comes
        # down regardless of --leave-server-up.
        if self.leave_server_up and not paused:
            slog = self.base / "restore_server.log"
            failed = self._boot_server(prod, slog)
            if not failed:
                self.log(f"restored {prod} (server UP, --leave-server-up)")
            else:
                self.log(f"WARN {prod} did not come back up ({failed})")
        else:
            self.log(
                "server DOWN; active_config.txt "
                + (f"restored to {prod}" if prod else "names no model, as it was found")
            )

        self.log("\n=== SUMMARY ===")
        for r in self.results:
            rate = f"{r.cycles / (r.minutes / 60):.1f}" if r.minutes else "-"
            self.log(
                f"  {r.config:<30} {r.status:<24} {r.minutes:>3}min "
                f"files={r.files:<3} py_fail={r.py_fail} degen={r.degenerations} "
                f"cyc={r.cycles:<3} {rate:>5} cyc/h on {machine_text(r.machines)} "
                f"{'-> ' + r.staged if r.staged else ''}"
            )
        self.log(
            f"\nmanifest: {self.base / 'MANIFEST.txt'}  "
            f"(the map lives HERE, never inside staged/)"
        )

        # Contemplators that ended before their cycle budget ran out. Listed
        # at the moment of the finish so it lands in batch.log, rather than
        # being discovered weeks later from a YAML comment.
        short = [
            r
            for r in self.results
            if r.league == "contemplator" and 0 < r.cycles < self.cyc_cap
        ]
        if short:
            self.log(
                f"\n=== SHORT FINISHES ({len(short)}) — cycle budget left unspent ==="
            )
            for r in short:
                self.log(f"  {r.config:<30} {r.cycles}/{self.cyc_cap} cycles")
                self.log(
                    f"     ouroboros.py tier extend --run {self.base.name} "
                    f"--arm {r.config}"
                )

        remaining = getattr(self, "_remaining", [])
        if paused:
            self.log(
                f"\nPAUSED on {paused['config']} after "
                f"{int(paused['consumed_s']/60)}min (its clock resumes there)"
            )
            self.log(f"queue: {', '.join(remaining) or '(none)'}")
            self.log("resume with:  ouroboros.py tier resume")
            # finished stays FALSE so `tier resume` can find this run, but the
            # pid is dead — _active_run() checks liveness, so a paused run is
            # correctly neither active nor finished.
            self._write_state(
                current_arm=None,
                finished=False,
                paused=True,
                paused_arm=paused,
                remaining_arms=remaining,
            )
        else:
            if remaining:
                self.log(f"\nnot run: {', '.join(remaining)}")
            self._write_state(
                current_arm=None,
                finished=True,
                paused=False,
                remaining_arms=remaining,
            )
