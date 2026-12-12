"""Corpus-shape milestones: the mission's goals measure the ACCEPTED corpus (operator, 2026-10-10).

WHY. The scraper's goals counted INPUT -- "discover at least N candidate papers per aspect" -- and the research
gate counted tagged candidates. Both were met long before the corpus was the shape the operator wanted, and
neither could say when to stop taking papers in. A milestone states the corpus's shape on the accepted end: a
total of accepted papers, a minimum per charter. When every milestone is met, INTAKE STOPS (the recovery and
citation lanes are retired) and the owed queue -- reviews, figure reads, translations, packs -- finishes, then
the research gate completes the mission. If the accepted corpus falls back below a milestone (denials, identity
repairs), intake reopens with the lanes it had.

WHERE THE NUMBERS LIVE. In the mission's charter file (`milestones:`; agent/actions/charters.py), never in a
prompt. A port supplies its own file: `accepted_total` and `per_charter_min` are the two kinds today, and
`specs` is the one place a new kind is added.

HOW IT RUNS. `cycle` is called by the controller's supervision step (intake_actions.supervise_corpus) every
cycle: it syncs one
`milestone` goal per spec (finding_signature `milestone:...`), measures, sets each goal's status, and opens or
closes intake through the same fleet events the operator's `mission fleet assign` uses. The research gate's
coverage check reads the same measures (research_gate_actions.action_check_aspect_coverage): a short charter, or
the thinnest charters when only the total is short, reopen their aspect's discovery -- the gate-harvest loop the
pipeline already has.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

from agent.fsio import atomic_write_json

logger = logging.getLogger(__name__)

SIGNATURE_PREFIX = "milestone:"
#: The lanes that bring NEW papers into the databank. Closing intake retires these; everything downstream of
#: them (OCR, figures, tables, translation, curation, packing) keeps running until the queue is empty.
INTAKE_DRAINS = ("recover", "biblio")
INTAKE_HOLD_PATH = ".agent/intake_hold.json"
#: When only the total is short, how many of the thinnest charters the gate sends back to discovery at once.
THINNEST_REOPEN = 2
#: The label (`source_flow`) on the notes the corpus controller writes (here, agent/intake_control.py and
#: research_plan_actions.action_harvest_research_findings): the controller flow's name, the scraper_v3 set's
#: entry flow (flows/scraper_v3/set.cue; tests/test_milestones.py pins the two together). Notes on disk from
#: before 2026-12-12 carry "research_control"; no code reads the label.
CONTROLLER_NOTE_LABEL = "research_control_v3"


def specs(cs) -> list[dict]:
    """The milestone specs a CharterSet declares."""
    m = dict(getattr(cs, "milestones", None) or {})
    out = []
    total = int(m.get("accepted_total") or 0)
    if total > 0:
        out.append(
            {
                "kind": "accepted_total",
                "target": total,
                "signature": SIGNATURE_PREFIX + "accepted_total",
            }
        )
    per = int(m.get("per_charter_min") or 0)
    if per > 0:
        for c in cs.charters:
            out.append({"kind": "accepted_in_charter", "charter": c.id, "aspect": c.aspect, "title": c.title,
                        "target": per, "signature": f"{SIGNATURE_PREFIX}charter:{c.id}"})  # fmt: skip
    return out


def accepted(rec: dict) -> bool:
    """A paper that counts toward the corpus: accepted, not a second identity, not a supplement child."""
    return (
        rec.get("review_status") == "accepted"
        and not rec.get("duplicate_of")
        and rec.get("record_kind") != "supplement"
    )


def in_charter(rec: dict, spec: dict) -> bool:
    """Counts toward a charter: an exact/close tag for its aspect, or accepted by it in charter mode."""
    if (rec.get("charter_review") or {}).get("accepted_by") == spec.get("charter"):
        return True
    return any(
        isinstance(t, dict)
        and t.get("aspect") == spec.get("aspect")
        and t.get("relevance") in ("exact", "close")
        for t in rec.get("tags") or []
    )


def measure(databank: dict, spec_list: list[dict]) -> list[dict]:
    """[{**spec, have, met}] over the databank. Pure."""
    acc = [r for r in databank.values() if accepted(r)]
    out = []
    for s in spec_list:
        if s["kind"] == "accepted_total":
            have = len(acc)
        elif s["kind"] == "accepted_in_charter":
            have = sum(1 for r in acc if in_charter(r, s))
        else:
            continue
        out.append({**s, "have": have, "met": have >= int(s["target"])})
    return out


def describe(spec: dict) -> str:
    if spec["kind"] == "accepted_total":
        return f"Milestone: the corpus holds {spec['target']:,} accepted papers"
    return f"Milestone: at least {spec['target']:,} accepted papers in the charter '{spec.get('title') or spec.get('charter')}'"


def sync_goals(mission, spec_list: list[dict]) -> bool:
    """One `milestone` goal per spec (created, or re-described when its target changed); a goal whose spec left
    the file is completed and marked retired. Returns whether the mission changed."""
    from agent.persistence.models import GoalRecord

    changed = False
    by_sig = {
        g.finding_signature: g
        for g in mission.goals
        if str(g.finding_signature).startswith(SIGNATURE_PREFIX)
    }
    wanted = {s["signature"] for s in spec_list}
    for s in spec_list:
        g = by_sig.get(s["signature"])
        spec = {k: v for k, v in s.items() if k != "signature"}
        if g is None:
            mission.goals.append(GoalRecord(description=describe(s), type="milestone", origin="milestones",
                                            finding_signature=s["signature"], milestone=spec))  # fmt: skip
            changed = True
        elif g.milestone != spec or g.description != describe(s):
            g.milestone, g.description = spec, describe(s)
            changed = True
    for sig, g in by_sig.items():
        if sig not in wanted and not g.milestone.get("retired"):
            g.milestone = {**g.milestone, "retired": True}
            g.status = "complete"
            changed = True
    return changed


def apply_status(mission, measures: list[dict]) -> bool:
    """Each milestone goal complete exactly while its measure is met (LWW: goals reopen)."""
    changed = False
    by_sig = {m["signature"]: m for m in measures}
    for g in mission.goals:
        m = by_sig.get(g.finding_signature)
        if m is None:
            continue
        status = "complete" if m["met"] else "incomplete"
        if g.status != status:
            g.status = status
            if status == "complete":
                g.last_completed_at = datetime.now(timezone.utc).isoformat()
            changed = True
    return changed


def has_milestones(mission) -> bool:
    return any(
        getattr(g, "type", "") == "milestone" and not (g.milestone or {}).get("retired")
        for g in getattr(mission, "goals", []) or []
    )


def steer(measures: list[dict]) -> list[dict]:
    """Gate coverage issues from unmet milestones: every short charter; when only the total is short, its
    THINNEST charters (lowest have/target) -- the gate-harvest loop reopens their aspects' discovery.
    """
    short = [m for m in measures if m["kind"] == "accepted_in_charter" and not m["met"]]
    total_short = any(m["kind"] == "accepted_total" and not m["met"] for m in measures)
    if not short and total_short:
        charters = sorted(
            (m for m in measures if m["kind"] == "accepted_in_charter"),
            key=lambda m: m["have"] / max(1, int(m["target"])),
        )
        short = charters[:THINNEST_REOPEN]
    total = next((m for m in measures if m["kind"] == "accepted_total"), None)
    return [
        {
            "class": "coverage",
            "aspect": m["aspect"],
            "have": m["have"],
            "want": m["target"],
            "adjacent_only": False,
            "milestone": m["signature"],
            "why": (
                "charter below its minimum"
                if not m["met"]
                else f"total {total['have']:,}/{total['target']:,}: thinnest charter"
            ),
        }
        for m in short
    ]


# ── intake ───────────────────────────────────────────────────────────


def _hold_path(effects) -> str:
    return os.path.join(
        str(getattr(effects, "working_directory", "") or ""), INTAKE_HOLD_PATH
    )


def intake_hold(root: str) -> dict | None:
    """The hold the milestones placed on intake ({lanes, at}), or None while intake is open."""
    p = os.path.join(root, INTAKE_HOLD_PATH)
    if not os.path.isfile(p):
        return None
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return {"lanes": {}, "at": "", "unreadable": True}


async def _push(effects, drain: str, host: str, n: int) -> None:
    from agent.scheduler.fleet import assign_patch, push_fleet

    await push_fleet(effects, assign_patch(drain, host, n, by="milestones"))


async def close_intake(effects, fleet: dict) -> dict:
    """Retire the intake lanes (remembering their counts in the hold file). Fleet missions only."""
    lanes = {
        d: dict(v)
        for d, v in ((fleet or {}).get("lanes") or {}).items()
        if d in INTAKE_DRAINS and v
    }
    hold = {"lanes": lanes, "at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(_hold_path(effects), hold, indent=1)
    for d, hosts in lanes.items():
        for h, n in hosts.items():
            if n:
                await _push(effects, d, h, 0)
    return hold


async def open_intake(effects) -> dict | None:
    """Restore the lanes the hold remembered; the hold file is kept as history (renamed)."""
    path = _hold_path(effects)
    hold = intake_hold(os.path.dirname(os.path.dirname(path)))
    if hold is None:
        return None
    for d, hosts in (hold.get("lanes") or {}).items():
        for h, n in hosts.items():
            await _push(effects, d, h, int(n))
    os.replace(
        path,
        path.replace(
            ".json", f".released_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
        ),
    )
    return hold


async def cycle(effects, mission, manage_intake: bool = True) -> dict | None:
    """One controller cycle: sync goals, measure, set statuses, open/close intake. None when the mission has no
    active charter file or it declares no milestones (the legacy gate then runs unchanged).
    """
    from agent.actions.charters import CharterFileError, active_charters
    from agent.databank import read_databank

    try:
        cs = await active_charters(effects)
    except CharterFileError as e:
        logger.error("milestones: %s", e)
        return None
    spec_list = specs(cs) if cs is not None else []
    if not spec_list or mission is None:
        return None
    changed = sync_goals(mission, spec_list)
    measures = measure(await read_databank(effects), spec_list)
    changed = apply_status(mission, measures) or changed
    all_met = all(m["met"] for m in measures)
    root = str(getattr(effects, "working_directory", "") or "")
    hold = intake_hold(root)
    fleet = dict(getattr(getattr(mission, "config", None), "fleet", None) or {})
    on_complete = str(
        (getattr(cs, "milestones", None) or {}).get("on_complete") or "stop_intake"
    )
    intake = "closed" if hold is not None else "open"
    if not manage_intake:
        pass  # the flat scraper (scraper_v3) runs intake through agent/intake_control.py
    elif all_met and hold is None and on_complete == "stop_intake":
        if fleet.get("lanes"):
            held = await close_intake(effects, fleet)
            intake = "closed"
            logger.warning(
                "milestones: every milestone met -- intake closed (%s); the owed queue finishes",
                held["lanes"],
            )
            await _note(
                effects,
                f"Milestones met ({_say(measures)}): intake closed -- lanes {held['lanes']} retired; the owed queue finishes, then the gate completes the mission",
            )
        else:
            logger.warning(
                "milestones met but this mission has no fleet lanes to retire"
            )
    elif not all_met and hold is not None:
        restored = await open_intake(effects)
        intake = "open"
        logger.warning(
            "milestones: below a milestone again -- intake reopened (%s)",
            (restored or {}).get("lanes"),
        )
        await _note(
            effects, f"Milestones short again ({_say(measures)}): intake reopened"
        )
    if changed and effects is not None:
        await effects.save_mission(mission)
    return {"all_met": all_met, "measures": measures, "intake": intake,
            "accepted": next((m["have"] for m in measures if m["kind"] == "accepted_total"), None)}  # fmt: skip


def _say(measures: list[dict]) -> str:
    return "; ".join(
        f"{m.get('charter') or 'total'} {m['have']:,}/{m['target']:,}" for m in measures
    )


async def _note(effects, content: str) -> None:
    push = getattr(effects, "push_note", None)
    if push is not None:
        try:
            await push(
                content=content,
                category="general",
                tags=["milestones"],
                source_flow=CONTROLLER_NOTE_LABEL,
            )
        except Exception:  # noqa: BLE001 -- a note never blocks the cycle
            logger.warning("milestone note failed", exc_info=True)
