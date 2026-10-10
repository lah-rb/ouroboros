"""Intake as lanes: discovery, cataloguing, recovery and citation mining, steered toward the milestones and held
at the pipeline's steady state (operator, 2026-10-10).

WHY. The scraper ran its intake as PHASES -- discover, then catalog, then gate -- built before streams, lanes and
the balancer existed. By October the ladder was strangling its own lanes: the citation lane had booked 433
candidates since mid-August that no one ever looked up or tagged, because cataloguing ran only in a phase the
mission had left for good; milestones went blind outside the gate phase; and search could only restart after
every queue had drained. Flattened (flow set scraper_v3): intake is four lanes, and THIS module decides each
cycle how many of each run.

THE POLICY. Discovery holds the pipeline at a steady state: it searches while the downstream lanes' runway (the
balancer's projected hours of owed + expected work) is under the setpoint, two lanes when the runway is under
half of it, none when it is full -- so new candidates arrive about as fast as the lanes can use them, until the
milestones are met. Stopping is SIGNAL-based: any active signal closes the lanes it names, and every signal says
why, so discovery can stop for reasons other than a count:
  milestones_met    every milestone met: all intake closes (cataloguing stays only for retags)
  runway_full       the downstream lanes already hold the setpoint's worth of work
  candidates_stocked  candidates already wait for cataloguing (the runway counts a paper only once it is
                    acquired, so without this discovery could stock candidates faster than the catalog lane takes them)
  search_exhausted  every charter's searches came back dry (no new candidates) in a row
  search_budget     today's discovery rounds are spent (the search APIs meter, OpenAlex by credit)
  operator_hold     an operator assigned the lane by hand: the policy leaves it alone for a dwell
Cataloguing runs while candidates (or retags) wait. Recovery and citation mining keep their counts while short.

The numbers are the charter file's (`milestones:` runway_hours, discover_lanes_max, discover_rounds_per_day,
candidate_stock, ...),
never a prompt's; DEFAULTS apply when absent. Lanes change through the same fleet events as `mission fleet
assign`, tagged by "intake".
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

INTAKE_LANES = ("discover", "catalog", "recover", "biblio")
HOST = "network"
STATE_PATH = ".agent/intake_state.json"
DISCOVERY_PATH = ".agent/discovery_state.json"
DEFAULTS = {
    "runway_hours": 12.0,
    "discover_lanes_max": 2,
    "discover_rounds_per_day": 10,
    "dry_rounds_to_stop": 2,
    "operator_hold_s": 7200.0,
    "runway_stale_s": 7200.0,
    "candidate_stock": 100,
}
#: how long a pushed lane change may sit unapplied in the event queue before the policy stops waiting for it
PUSH_SETTLE_S = 900.0


@dataclass
class Signal:
    name: str
    closes: tuple[str, ...]
    reason: str


@dataclass
class Decision:
    lanes: dict[str, int]
    signals: list[Signal] = field(default_factory=list)
    runway_h: float | None = None

    def summary(self) -> str:
        parts = [f"{d} {n}" for d, n in self.lanes.items()]
        why = "; ".join(f"{s.name}: {s.reason}" for s in self.signals)
        return ", ".join(parts) + (f" ({why})" if why else "")


def settings(milestones: dict | None) -> dict:
    cfg = dict(DEFAULTS)
    for k in DEFAULTS:
        if (milestones or {}).get(k) is not None:
            cfg[k] = type(DEFAULTS[k])((milestones or {})[k])
    return cfg


# ── state files (lane-owned and controller-owned; lanes never write the mission) ──


def _read(root: str, rel: str) -> dict:
    p = os.path.join(root, rel)
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write(root: str, rel: str, data: dict) -> None:
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(tmp, p)


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def discovery_state(root: str) -> dict:
    """{"aspects": {name: {rounds, dry, last_new, last_at}}, "days": {date: rounds}}"""
    d = _read(root, DISCOVERY_PATH)
    d.setdefault("aspects", {})
    d.setdefault("days", {})
    return d


def record_round(
    root: str, aspect: str, new_candidates: int, searched: dict | None = None
) -> dict:
    """Book one finished discovery round (the discover lane's last step)."""
    d = discovery_state(root)
    a = d["aspects"].setdefault(
        aspect, {"rounds": 0, "dry": 0, "last_new": 0, "last_at": ""}
    )
    a["rounds"] += 1
    a["last_new"] = int(new_candidates)
    a["dry"] = 0 if new_candidates > 0 else a["dry"] + 1
    a["last_at"] = datetime.now(timezone.utc).isoformat()
    if searched:
        a["last_searched"] = searched
    day = _today()
    d["days"][day] = int(d["days"].get(day, 0)) + 1
    d["days"] = dict(sorted(d["days"].items())[-14:])
    _write(root, DISCOVERY_PATH, d)
    return a


# ── signals ──────────────────────────────────────────────────────────


def runway_hours(root: str, stale_s: float) -> float | None:
    """The downstream lanes' projected hours of owed + expected work, from the balancer's latest cycle; None
    when there is no recent cycle (balancer off or stale)."""
    p = os.path.join(root, ".agent", "balancer.jsonl")
    try:
        with open(p, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 200_000))
            last = f.read().splitlines()[-1]
        row = json.loads(last)
    except (OSError, ValueError, IndexError):
        return None
    if time.time() - float(row.get("at") or 0) > stale_s:
        return None
    v = (row.get("current") or {}).get("makespan_h")
    return float(v) if v is not None else None


def steerable(measures: list[dict]) -> list[dict]:
    """Charters in the order discovery should serve them: below their minimum first, then the thinnest by
    accepted/target. Empty when every milestone is met."""
    if not measures or all(m["met"] for m in measures):
        return []
    ch = [m for m in measures if m["kind"] == "accepted_in_charter"]
    return sorted(ch, key=lambda m: (m["met"], m["have"] / max(1, int(m["target"]))))


def decide(cfg: dict, measures: list[dict], runway_h: (
    float | None
), dstate: dict, catalog_waiting: int,retag_waiting: int, baseline: dict[str, int]) -> Decision:  # fmt: skip
    """The intake lane counts and the signals behind them. Pure."""
    signals: list[Signal] = []
    all_met = bool(measures) and all(m["met"] for m in measures)
    lanes = {d: int(baseline.get(d, 0)) for d in ("recover", "biblio")}
    lanes["catalog"] = 1 if (catalog_waiting or retag_waiting) else 0
    if all_met:
        signals.append(Signal("milestones_met", ("discover", "recover", "biblio", "catalog"),
                              "every corpus milestone is met"))  # fmt: skip
        lanes.update(discover=0, recover=0, biblio=0, catalog=1 if retag_waiting else 0)
        return Decision(lanes, signals, runway_h)
    order = steerable(measures)
    dry = int(cfg["dry_rounds_to_stop"])
    live = [
        m
        for m in order
        if int((dstate["aspects"].get(m["aspect"]) or {}).get("dry", 0)) < dry
    ]
    n = int(cfg["discover_lanes_max"])
    if runway_h is not None and runway_h < float(cfg["runway_hours"]) / 2:
        discover = n
    else:
        discover = min(1, n)
    if runway_h is not None and runway_h >= float(cfg["runway_hours"]):
        signals.append(Signal("runway_full", ("discover",),
                              f"downstream runway {runway_h:.1f} h >= setpoint {cfg['runway_hours']:g} h"))  # fmt: skip
    if catalog_waiting >= int(cfg["candidate_stock"]):
        signals.append(Signal("candidates_stocked", ("discover",),
                              f"{catalog_waiting} candidates wait for cataloguing (stock {cfg['candidate_stock']})"))  # fmt: skip
    if order and not live:
        signals.append(Signal("search_exhausted", ("discover",),
                              f"every charter's last {dry} rounds found no new candidate"))  # fmt: skip
    today = int(dstate["days"].get(_today(), 0))
    if today >= int(cfg["discover_rounds_per_day"]):
        signals.append(Signal("search_budget", ("discover",),
                              f"{today} discovery rounds today (budget {cfg['discover_rounds_per_day']})"))  # fmt: skip
    if not order:
        signals.append(Signal("no_target", ("discover",), "no charter to steer toward"))
    if any("discover" in s.closes for s in signals):
        discover = 0
    lanes["discover"] = discover
    return Decision(lanes, signals, runway_h)


# ── the controller's cycle ───────────────────────────────────────────


async def _push(effects, drain: str, n: int) -> None:
    from agent.persistence.models import Event

    push = getattr(effects, "push_event", None)
    if push is not None:
        await push(
            Event(
                type="fleet",
                payload={
                    "op": "assign",
                    "drain": drain,
                    "host": HOST,
                    "n": int(n),
                    "by": "intake",
                },
            )
        )


async def cycle(
    effects, mission, cs, measures: list[dict], databank: dict
) -> Decision | None:
    """Decide and apply the intake lanes for this cycle (controller-owned). None for a mission without fleet
    lanes (legacy lane knobs: nothing to steer)."""
    from agent.actions.research_plan_actions import catalog_worklist

    fleet = dict(getattr(getattr(mission, "config", None), "fleet", None) or {})
    current = {
        d: int(((fleet.get("lanes") or {}).get(d) or {}).get(HOST, 0))
        for d in INTAKE_LANES
    }
    if not fleet.get("lanes"):
        return None
    root = str(getattr(effects, "working_directory", "") or "")
    cfg = settings(getattr(cs, "milestones", None))
    state = _read(root, STATE_PATH)
    baseline = dict(state.get("baseline") or {})
    for d in (
        "recover",
        "biblio",
    ):  # the counts recovery and citations run at while short
        if d not in baseline:
            baseline[d] = current[d] or 1
    retag = sum(1 for r in databank.values() if r.get("status") == "needs_retag")
    waiting = len(catalog_worklist(databank, 10_000))
    dec = decide(
        cfg,
        measures,
        runway_hours(root, cfg["runway_stale_s"]),
        discovery_state(root),
        waiting,
        retag,
        baseline,
    )
    last_set = dict(state.get("last_set") or {})
    pushed = dict(state.get("pushed") or {})
    holds = dict(state.get("holds") or {})
    now = time.time()
    changed = []
    for d in INTAKE_LANES:
        p = pushed.get(d)
        if p is not None:
            # A push applies through the event queue on a LATER cycle: until the fleet shows it, the lane is in
            # flight, not moved by hand.
            if current[d] == int(p["n"]):
                last_set[d] = int(p["n"])
                pushed.pop(d)
            elif current[d] == int(p["from"]) and now - float(p["at"]) < PUSH_SETTLE_S:
                dec.lanes[d] = current[d]
                continue
            else:
                pushed.pop(
                    d
                )  # overridden (or the event was refused): whatever stands now is someone else's
                last_set[d] = -1
        if (
            d in last_set
            and current[d] != int(last_set[d])
            and float(holds.get(d, 0)) < now
        ):
            # someone other than this policy moved the lane: honour it for a dwell. Recovery and citation mining
            # are not steered, so a hand-set count there becomes their standing count.
            holds[d] = now + float(cfg["operator_hold_s"])
            if d in baseline and current[d] > 0:
                baseline[d] = current[d]
        if float(holds.get(d, 0)) > now:
            left = (float(holds[d]) - now) / 60
            dec.signals.append(Signal("operator_hold", (d,),
                                      f"{d} set to {current[d]} by hand; held {left:.0f} more min"))  # fmt: skip
            dec.lanes[d] = current[d]
            last_set[d] = current[d]
            continue
        if dec.lanes[d] != current[d]:
            await _push(effects, d, dec.lanes[d])
            changed.append(f"{d} {current[d]}->{dec.lanes[d]}")
            pushed[d] = {"n": dec.lanes[d], "from": current[d], "at": now}
        else:
            last_set[d] = current[d]
    record = {"baseline": baseline, "last_set": last_set, "pushed": pushed,
              "holds": {k: v for k, v in holds.items() if v > now},
              "at": datetime.now(timezone.utc).isoformat(), "runway_h": dec.runway_h,
              "catalog_waiting": waiting, "retag_waiting": retag,
              "signals": [asdict(s) for s in dec.signals], "lanes": dec.lanes}  # fmt: skip
    _write(root, STATE_PATH, record)
    if changed:
        logger.warning("intake: %s -- %s", ", ".join(changed), dec.summary())
        push_note = getattr(effects, "push_note", None)
        if push_note is not None:
            try:
                await push_note(content=f"Intake lanes: {', '.join(changed)} ({dec.summary()})", category="general",
                                tags=["intake"], source_flow="research_control")  # fmt: skip
            except Exception:  # noqa: BLE001
                logger.warning("intake note failed", exc_info=True)
    return dec
