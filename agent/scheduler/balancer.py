"""The makespan balancer: the fleet's assignments, decided (operator, 2026-10-08).

WHY. The fleet (symmetric lanes) made any drain assignable to any host, live,
but the deciding stayed manual: someone read the queues, saw translation was
the long pole, and swapped the box to qwen / moved local lanes to translate.
The balancer closes that loop on its own, inside operator limits.

WHAT. Every `period_s` the fleet supervisor calls `Balancer.cycle()`:

  1. QUEUES -- the work owed, in each drain's own unit, by the lanes' own
     predicates (measure_queues): figures, tables, source characters to
     translate, reviews and packs (curate serves both; repack packs only), OCR
     papers. The PROFILE picks which of it counts:
       finish_all    everything owed finishes as soon as possible;
       corpus_ready  every accepted paper translated and packed in English
                     as soon as possible (reviews and OCR count for nothing).
  2. RATES -- units per BUSY lane-hour for each (drain, model), measured from
     the pool's own rounds (each drain's round summary says what it did) and
     blended with a prior from the benches (RateBook: the prior is worth
     PRIOR_HOURS of observation, observations decay with a 4 h half-life).
  3. PLAN -- for every model the remote hosts may serve (their catalog; at
     most one swap per cycle), staff lanes greedily on the queue that would
     finish LAST, on the fastest (drain, host) that still fits every limit,
     until the last queue cannot be improved: the smallest lane set at the
     best projected makespan. A swap costs `swap_cost_h`.
  4. DECIDE -- act when the current lanes break a limit, leave owed work with
     no lane, or the best plan beats them by max(min_gain_h, min_gain_frac);
     otherwise hold. A (drain, host) changed by ANYONE within `dwell_s` is
     held fixed; a host's model is not swapped twice within `swap_dwell_s`.
  5. ACT -- fleet events, the same path as `ouroboros.py mission fleet`; the
     controller applies them and the supervisor reconciles / swaps.

LIMITS ARE HARD. Per host a total and a per-drain ceiling (a drain the host's
limits do not name gets NO lane), one total over every host, the model's
tested concurrency (catalog pools / streams), and OUROBOROS_DISABLE_LANES.
Only catalog models; only the drains a model lists. Network lanes (recover,
biblio) are not the balancer's.

TRACE. Every cycle writes one row to .agent/balancer.jsonl: queues, rates
(with their source), the current lanes and their projection, the best plan,
the decision and its actions. Rates and change times persist in
.agent/balancer_state.json across restarts.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Optional

from agent import flow_facts
from agent.persistence.manager import (
    AGENT_DIR,
    BALANCER_LOG_FILE,
    BALANCER_STATE_FILE,
    INTAKE_STATE_FILE,
    agent_dir_path,
)

logger = logging.getLogger(__name__)

BALANCER_LOG = os.path.join(AGENT_DIR, BALANCER_LOG_FILE)
BALANCER_STATE = os.path.join(AGENT_DIR, BALANCER_STATE_FILE)
#: Which projection logic wrote a row: the ETA's trend compares like for like,
#: so a change of estimator never reads as progress or slippage.
ESTIMATOR = (
    "2026-10-15 seat-aware reviews (reviews_big: only a larger seat serves them); "
    "2026-10-12 missed-window repairs; holds lift with intake closed "
    "(2026-10-11 OCR in pages; review/pack stages, calibrated acceptance)"
)

#: The drains the balancer staffs, and the queues each serves. They are exactly
#: the drains whose flow declares a balanced lane (flows/shared/flow.cue
#: #Lane.balanced; _check_balanced below), so every round of them reports its
#: work units. REVIEWS AND PACKS ARE TWO STAGES (operator, 2026-10-11): a
#: paper's tables, translation and post-review figure reads exist only once its
#: review accepts it, so review sits UPSTREAM of them and packs downstream of
#: everything. Under one
#: "papers" queue review was the last stage, never credited for feeding the
#: rest: curate held 3 lanes over 755 waiting reviews while table triage and
#: translation idled on work predicted from those very reviews. A curate lane
#: serves both (its capacity is shared, see finish_hours); repack only packs.
QUEUES_OF: dict[str, tuple[str, ...]] = {
    "figtext": ("figures",),
    "table_triage": ("tables",),
    "translate": ("translate",),
    "curate": ("reviews", "packs"),
    # REPAIRS (2026-10-12): accepted papers whose booked pack still owes missed
    # windows (curation_actions.missed_windows_owed). Only the repack drain
    # repairs them, after the packs it may take. Uncounted, 331 windows in 183
    # papers were invisible to the plan and the box was never sent to gemma.
    "repack": ("packs", "repairs"),
    "ocr": ("ocr",),
}
#: SEAT-AWARE QUEUES (2026-10-15). A review is served only by a curate lane whose seat holds the paper: the
#: queue `reviews_big` holds the unreviewed papers whose deepest compression (by the engine's own count, plus
#: the turn) needs more than the LOCAL curate seat, and only a curate option whose catalog seat is larger
#: serves it (Option.queues). Overnight 2026-10-14/15 eight theses of 122-181k tokens sat in one `reviews`
#: queue priced at the local lanes' 2.8/h: no local lane could seat one, the Mac's 262k qwen3-next seat was
#: not loaded, and the balancer judged that swap a loss (16.4 h against 13.1 h) while the real finish under
#: the running plan was never.
BIG_SEAT_QUEUES: dict[str, tuple[str, ...]] = {"curate": ("reviews_big",)}
#: Each drain's first queue (the single-queue view: min_batch, the rate table).
QUEUE_OF = {d: qs[0] for d, qs in QUEUES_OF.items()}
BALANCED = tuple(QUEUES_OF)


def _check_balanced(queues_of: dict) -> None:
    """Raise unless `queues_of` names exactly the drains whose flow declares
    a balanced lane. Without compiled flows there are no drains to check
    (fleet.DRAIN_SPECS is empty and every fleet block names the error)."""
    try:
        declared = set(flow_facts.balanced_drains())
    except flow_facts.FlowFactsError:
        return
    if declared != set(queues_of):
        raise flow_facts.FlowFactsError(
            "the balancer's drains (balancer.QUEUES_OF) and the balanced lanes "
            "(flows/scraper_v3/*_drain.cue lane.balanced) differ: queues for "
            f"no balanced lane {sorted(set(queues_of) - declared)}, balanced "
            f"lanes with no queues {sorted(declared - set(queues_of))}"
        )


_check_balanced(QUEUES_OF)
UNITS = {
    "figures": "figures",
    "tables": "tables",
    "translate": "source chars",
    "reviews": "papers",
    "reviews_big": "papers",  # papers only a larger-than-local seat can review
    "packs": "papers",
    "repairs": "papers",  # owing missed-window repairs (one repack round each)
    # PAGES, not papers (operator, 2026-10-11): the OCR queue's tail was 53
    # papers of 151-466 pages -- 12,244 pages, ~20 h of the box -- that the
    # paper count projected at ~2 h, and a 50-paper batch would have parked
    # 6,582 screened pages behind 28 "papers". A round costs pages.
    "ocr": "pages",
}
#: Drains whose RATE UNIT changed: a RateBook drops observations booked
#: under another unit (they would mix papers/h into pages/h).
RATE_UNITS = {"ocr": "pages"}
#: An offline intake simulation's PDF, in pages (tools/fleet.py balance).
SIM_PAGES_PER_PAPER = 20

#: profile -> the queues that count (others weigh nothing: no lanes are
#: staffed for them). Swappable live: `mission fleet balancer profile NAME`.
PROFILES: dict[str, dict] = {
    "finish_all": {
        "about": "everything owed finishes as soon as possible",
        "intake": True,
        "queues": {
            "figures": "figures_all",
            "tables": "tables",
            "translate": "translate_chars",
            "reviews": "reviews",
            "reviews_big": "reviews_big",
            "packs": "packs",
            "repairs": "repairs",
            "ocr": "ocr_pages",
        },
    },
    "corpus_ready": {
        "about": "every accepted paper translated and packed in English as soon as possible",
        "intake": False,  # work for papers not yet accepted counts for nothing
        "queues": {
            "figures": "figures_accepted",
            "tables": "tables",
            "translate": "translate_chars",
            "packs": "packs",
            "repairs": "repairs",  # a pack with missed windows is not ready
        },
    },
}


def fleet_priors(fleet: dict) -> dict[tuple[str, str], float]:
    """{(drain, model): units per busy lane-hour}: the fleet catalog's `rates`
    (config.fleet.hosts.<host>.models.<model>.rates), the starting estimate
    for a pair before the pool has measured it.

    The live spectra mission's rates were seeded 2026-10-08 from that mission
    (local figures 203/h on 3 lanes, tables 32/h on 2, curate 13 verdicts + 5
    packs/h on 5, gemma 3.8 packs/h, Mac translation 55-90 kB/h) and the
    benches; the batched hybrids' (2026-10-11, dev/caching/HYBRID.md §5, §7)
    are per lane at the host's default width, scaled from the single-stream
    priors by the bench's measured per-lane ratio; OCR is pages per busy
    lane-hour (525 pages/h measured on the box's two lanes, a floor). A model
    catalogued on two hosts keeps one rate per drain (the later host's)."""
    out: dict[tuple[str, str], float] = {}
    for h in (fleet.get("hosts") or {}).values():
        if not isinstance(h, dict):
            continue
        for model, spec in (h.get("models") or {}).items():
            for drain, rate in ((spec or {}).get("rates") or {}).items():
                out[(str(drain), str(model))] = float(rate)
    return out


#: A prior is worth this many hours of observation; observations decay.
PRIOR_HOURS = 0.5
HALF_LIFE_H = 4.0

#: STALL CHECK (operator, 2026-10-14). A lane that spent the last STALL_WINDOW_S
#: declining -- at least STALL_MIN_DECLINES declined rounds and not one round of
#: work -- while its drain's queue says work is owed is SPINNING. The rate book
#: cannot see it (it learns only from rounds that did work), so the projection
#: kept crediting those lanes in full: overnight 2026-10-13/14 the translate
#: lanes declined 5,348 rounds against 23 working ones behind one unreadable
#: paper while the balancer projected translation at full speed. Spinning lanes
#: are lent to work that moves (the drain keeps one, to show when it clears).
STALL_WINDOW_S = 3600.0
STALL_MIN_DECLINES = 6


def spinning_lanes(
    old: dict, new: dict, drain_of: dict[str, str]
) -> dict[tuple[str, str], tuple[int, int]]:
    """{(drain, host): (lanes spinning, lanes observed)} between two pool
    activity snapshots ({lane: (flow, host, units_done, units_idle)}). A lane
    counts only when it ran the same flow on the same host in both; a lane in
    one long unit (no idle rounds) is working, not spinning. Pure."""
    out: dict[tuple[str, str], list[int]] = {}
    for name, now in new.items():
        then = old.get(name)
        if then is None or tuple(then[:2]) != tuple(now[:2]):
            continue
        drain = drain_of.get(now[0])
        if drain not in QUEUE_OF:
            continue
        done = int(now[2]) - int(then[2])
        idle = int(now[3]) - int(then[3])
        row = out.setdefault((drain, str(now[1])), [0, 0])
        row[1] += 1
        if done <= 0 and idle >= STALL_MIN_DECLINES:
            row[0] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


DEFAULTS = {
    "enabled": False,
    "profile": "finish_all",
    "period_s": 1200,
    "dwell_s": 2700,
    "swap_dwell_s": 7200,
    "min_gain_h": 0.5,
    "min_gain_frac": 0.10,
    "swap_cost_h": 0.25,
    # MINIMUM BATCH per drain, in its queue's units (operator, 2026-10-10:
    # OCR 50 papers; 2026-10-11: 1,000 PAGES -- ~50 typical papers, but 28
    # theses are six batches, not half of one). A queue below its batch is
    # HELD -- not owed -- while any other queue is owed, so a trickle of
    # recovered PDFs no longer pins the box to paddle between arrivals
    # ("owed work with no lane" staffed OCR for two papers and the box idled
    # on paddle). With nothing else owed the hold lifts, so the last papers
    # are never stranded.
    "min_batch": {"ocr": 1000},
    # LENDING (operator, 2026-10-11): lanes the plan holds for PREDICTED work
    # go to work that exists now until the prediction arrives (lend_idle_lanes).
    "lend": True,
    "lend_horizon_s": 2700,
}
SETTINGS_NUMERIC = (
    "period_s",
    "dwell_s",
    "swap_dwell_s",
    "min_gain_h",
    "min_gain_frac",
    "swap_cost_h",
    "lend_horizon_s",
)


def settings(fleet: dict) -> dict:
    """The fleet's balancer block over the defaults."""
    cfg = dict(DEFAULTS)
    cfg.update((fleet or {}).get("balancer") or {})
    return cfg


def validate_balancer(block, hosts: dict) -> list[str]:
    """Problems with a fleet's `balancer` block ([] = valid or absent)."""
    from agent.scheduler.fleet import DRAIN_SPECS, MAX_LANES

    if block is None:
        return []
    if not isinstance(block, dict):
        return ["balancer is not a mapping"]
    errs = []
    if str(block.get("profile", DEFAULTS["profile"])) not in PROFILES:
        errs.append(f"balancer.profile must be one of {sorted(PROFILES)}")
    for k in SETTINGS_NUMERIC:
        v = block.get(k, DEFAULTS[k])
        if not isinstance(v, (int, float)) or v < 0:
            errs.append(f"balancer.{k} must be a number >= 0")
    if not isinstance(block.get("enabled", False), bool):
        errs.append("balancer.enabled must be true or false")
    if not isinstance(block.get("lend", True), bool):
        errs.append("balancer.lend must be true or false")
    mb = block.get("min_batch", DEFAULTS["min_batch"])
    if not isinstance(mb, dict):
        errs.append("balancer.min_batch must be a mapping of drain -> batch")
    else:
        for d, n in mb.items():
            if d not in QUEUE_OF:
                errs.append(f"balancer.min_batch: {d!r} is not balanced")
            elif not isinstance(n, (int, float)) or n < 0:
                errs.append(f"balancer.min_batch.{d} must be a number >= 0")
    limits = block.get("limits")
    if block.get("enabled") and not isinstance(limits, dict):
        errs.append("balancer.limits are required to enable the balancer")
    if limits is None:
        return errs
    if not isinstance(limits, dict):
        return errs + ["balancer.limits is not a mapping"]
    tot = limits.get("total")
    if not isinstance(tot, int) or tot < 0:
        errs.append("balancer.limits.total must be an int >= 0")
    for host, lim in (limits.get("hosts") or {}).items():
        if host not in hosts:
            errs.append(f"balancer.limits.hosts: unknown host {host!r}")
            continue
        if not isinstance(lim, dict):
            errs.append(f"balancer.limits.hosts.{host} is not a mapping")
            continue
        if not isinstance(lim.get("total"), int) or lim["total"] < 0:
            errs.append(f"balancer.limits.hosts.{host}.total must be an int >= 0")
        for d, n in (lim.get("drains") or {}).items():
            if d not in DRAIN_SPECS or d not in QUEUE_OF:
                errs.append(
                    f"balancer.limits.hosts.{host}.drains: {d!r} is not balanced"
                )
            elif not isinstance(n, int) or not 0 <= n <= MAX_LANES:
                errs.append(
                    f"balancer.limits.hosts.{host}.drains.{d} must be 0..{MAX_LANES}"
                )
    return errs


# ── rates ──────────────────────────────────────────────────────────────


class RateBook:
    """Units per busy lane-hour per (drain, model): decayed observations
    blended with a prior worth PRIOR_HOURS hours (the priors: fleet_priors)."""

    def __init__(self, state: Optional[dict] = None, priors: Optional[dict] = None):
        self.priors = dict(priors or {})  # fleet_priors(fleet)
        self.obs: dict[str, list[float]] = {}  # "drain|model" -> [units, hours, t]
        booked = (state or {}).get("units") or {}
        for k, v in ((state or {}).get("obs") or {}).items():
            drain = k.split("|", 1)[0]
            if drain in RATE_UNITS and booked.get(drain) != RATE_UNITS[drain]:
                continue  # observed in an old unit: the prior restarts it
            if isinstance(v, list) and len(v) == 3:
                self.obs[k] = [float(x) for x in v]

    @staticmethod
    def key(drain: str, model: str) -> str:
        return f"{drain}|{model}"

    def _decayed(self, k: str, now: float) -> tuple[float, float]:
        units, hours, t = self.obs.get(k, [0.0, 0.0, now])
        f = 0.5 ** (max(0.0, now - t) / 3600.0 / HALF_LIFE_H)
        return units * f, hours * f

    def add(self, drain: str, model: str, units: float, seconds: float, now=None):
        if seconds <= 0:
            return
        now = time.time() if now is None else now
        k = self.key(drain, model)
        u, h = self._decayed(k, now)
        self.obs[k] = [u + max(0.0, float(units)), h + seconds / 3600.0, now]

    def prior(self, drain: str, model: str) -> float:
        if (drain, model) in self.priors:
            return self.priors[(drain, model)]
        # an unmeasured pair with no prior: half the slowest known model for
        # the drain -- staffed only when nothing better fits
        known = [r for (d, _), r in self.priors.items() if d == drain]
        return 0.5 * min(known) if known else 0.0

    def rate(self, drain: str, model: str, now=None) -> tuple[float, str, float]:
        """(units per busy lane-hour, source, measured hours)."""
        now = time.time() if now is None else now
        u, h = self._decayed(self.key(drain, model), now)
        p = self.prior(drain, model)
        r = (u + p * PRIOR_HOURS) / (h + PRIOR_HOURS)
        src = "prior" if h < 0.05 else ("measured" if h >= 2 * PRIOR_HOURS else "blend")
        return r, src, round(h, 2)

    def state(self) -> dict:
        return {
            "obs": {k: [round(x, 4) for x in v] for k, v in self.obs.items()},
            "units": dict(RATE_UNITS),
        }


# ── queues ─────────────────────────────────────────────────────────────

#: ACCEPTANCE, CALIBRATED (operator, 2026-10-11). Every prediction scales with
#: the chance a paper not reviewed yet is accepted. The lifetime ratio said
#: 0.61 while the charter-era verdicts ran 0.43-0.47 -- and re-arming 326
#: denials RAISED it (their denials left the count) just as the least likely
#: papers entered the pool. So: the most recent ACCEPT_WINDOW timestamped
#: verdicts of FRESH papers, with the lifetime ratio as a prior worth
#: ACCEPT_PRIOR_N verdicts; a re-armed cohort (rearm.screen.label) by its own
#: verdicts since the re-arm, with the fresh rate as a prior worth
#: COHORT_PRIOR_N. Each unreviewed paper's work is weighted by its own rate.
ACCEPT_WINDOW = 200
ACCEPT_PRIOR_N = 50
COHORT_PRIOR_N = 20


def _verdict_at(rec: dict) -> str:
    return str(
        (rec.get("charter_review") or {}).get("at") or rec.get("reviewed_at") or ""
    )


def _cohort(rec: dict) -> str:
    """A re-armed paper's screen label ('likely', 'possible'), else ''."""
    rearm = rec.get("rearm")
    if not isinstance(rearm, dict):
        return ""
    return str((rearm.get("screen") or {}).get("label") or "re-armed")


def acceptance(db: dict) -> tuple[float, float, dict[str, float]]:
    """(fresh rate, lifetime rate, {cohort: rate}) -- see ACCEPT_WINDOW. Pure."""
    n_acc = n_den = 0
    fresh: list[tuple[str, bool]] = []
    cohorts: dict[str, list[int]] = {}
    for r in db.values():
        if r.get("record_kind") == "supplement" or r.get("duplicate_of"):
            continue
        st = r.get("review_status")
        if st not in ("accepted", "denied"):
            continue
        ok = st == "accepted"
        n_acc += ok
        n_den += not ok
        at = _verdict_at(r)
        if not at:
            continue
        label = _cohort(r)
        if label and at >= str((r.get("rearm") or {}).get("at") or ""):
            c = cohorts.setdefault(label, [0, 0])
            c[0] += ok
            c[1] += 1
        elif not label:
            fresh.append((at, ok))
    p_life = n_acc / (n_acc + n_den) if n_acc + n_den else 0.5
    window = sorted(fresh)[-ACCEPT_WINDOW:]
    p_fresh = (sum(ok for _, ok in window) + p_life * ACCEPT_PRIOR_N) / (
        len(window) + ACCEPT_PRIOR_N
    )
    rates = {
        label: (a + p_fresh * COHORT_PRIOR_N) / (n + COHORT_PRIOR_N)
        for label, (a, n) in cohorts.items()
    }
    return p_fresh, p_life, rates


async def measure_queues(effects, fleet: Optional[dict] = None) -> dict[str, float]:
    """The work owed, by the lanes' own predicates. Every profile reads a
    subset (PROFILES[...]["queues"]). `fleet` gives the local curate seat that
    splits `reviews` from `reviews_big` (the effects' fleet when omitted)."""
    from agent.actions import curate_doc as cd
    from agent.actions import curation_actions as ca
    from agent.actions.extraction_actions import (
        _extraction_pending,
        _pages_remaining,
        _translation_pending,
    )
    from agent.databank import USABLE_EXTRACTION, read_databank
    from agent.actions.table_triage_actions import (
        awaiting_table_triage,
        doc_tables,
        load_sidecar,
        pack_markdown,
    )
    from agent.actions.translation_actions import _retranslation_pending

    db = await read_databank(effects)
    root = str(getattr(effects, "working_directory", "") or "")
    small = local_curate_seat(
        fleet if fleet is not None else (getattr(effects, "_fleet", None) or {})
    )
    # A review the local seat can surely hold is not sized: its markdown is
    # under half the seat's doc budget (bytes >= chars; the figure readings and
    # a script-dense text stay well inside the other half).
    surely_fits = int(cd.largest_seat_budget_chars(small) * 0.5) if small else 0

    async def needs_big_seat(key: str, rec: dict) -> bool:
        if not small:
            return False
        if int(rec.get("curate_min_seat_tokens") or 0) > small:
            return True
        try:
            md_bytes = os.path.getsize(
                os.path.join(root, str(rec.get("md_path") or ""))
            )
        except OSError:
            md_bytes = 0
        if md_bytes <= surely_fits:
            return False
        return await cd.curate_seat_need(effects, key, rec) > small

    q = {
        k: 0.0
        for k in (
            "figures_all",
            "figures_accepted",
            "tables",
            "translate_chars",
            "reviews",
            "reviews_big",  # ...those only a seat larger than the local one can review
            "packs",
            # ...of which a pack lane can take NOW (not waiting on translation,
            # figures or table triage) -- the stall check's notion of owed
            "packs_ready",
            "repairs",  # accepted papers owing missed-window repairs
            "repair_windows",  # ...and the windows they owe (reported)
            "ocr_papers",  # papers: what OCR will bring downstream (future_inflow)
            "ocr_pages",  # pages: the OCR queue itself (UNITS)
            # INTAKE (2026-10-08): papers not yet reviewed, and what they hold
            "unreviewed",
            "reviews_waiting",
            "unrev_heavy_figs",
            "unrev_tables",
            "unrev_lingual_chars",
            # ...each paper weighted by ITS chance of acceptance (acceptance())
            "unrev_exp_accepts",
            "unrev_exp_heavy_figs",
            "unrev_exp_tables",
            "unrev_exp_lingual_chars",
        )
    }
    heavy_min = ca._figs_after_review_min()
    p_acc, p_life, p_cohort = acceptance(db)
    n_acc = 0
    figs_new: list[float] = []  # figure reads a newly extracted paper brings
    ling_sizes: list[int] = []
    tables_acc: list[int] = []

    def _read(rel: str) -> str:
        try:
            with open(
                os.path.join(root, rel), encoding="utf-8", errors="replace"
            ) as fh:
                return fh.read()
        except OSError:
            return ""

    def _bank_owed(key: str, src: str) -> float | None:
        """Source characters a re-banked paper still owes: the chunks of the PLAN its re-bank wrote with no
        English banked yet. None when the bank holds no plan for this source. The record's own estimate
        undercounted: an OCR-loop re-bank wrote no `dirty_chars`, so 67 patches (3.2M characters, one
        thesis 94 chunks) were sized at 10 % of their source, 2.6M before progress (2026-10-16).
        """
        from agent.actions.translation_actions import _parts_path, parse_parts
        from agent.translation_rebank import chunks_from_plan, plan_fits

        plan, banked = None, set()
        for row in parse_parts(_read(_parts_path(key))):
            if "plan" in row:
                plan = row
            elif row.get("text"):
                banked.add((row.get("n"), row.get("idx")))
        if (
            not plan
            or plan.get("src_len") != len(src)
            or not plan_fits(src, plan["plan"])
        ):
            return None
        n = len(plan["plan"])
        return float(
            sum(
                len(c)
                for i, c in enumerate(chunks_from_plan(src, plan["plan"]))
                if (n, i) not in banked
            )
        )

    def _parts_done(key: str) -> tuple[int, int]:
        """(banked chunks, chunks) of the paper's current translation bank."""
        from agent.actions.translation_actions import _parts_path, parse_parts

        banked = [r for r in parse_parts(_read(_parts_path(key))) if r.get("text")]
        if not banked:
            return 0, 0
        n = int(banked[-1].get("n") or 0)
        return len({r.get("idx") for r in banked if r.get("n") == n}), n

    for key, r in db.items():
        if r.get("record_kind") == "supplement":
            continue
        accepted = r.get("review_status") == "accepted"
        if ca._fig_pending(r):
            try:
                read = len(
                    json.loads(_read(f"databank/figtext/{key}.json") or "{}").get(
                        "figs"
                    )
                    or []
                )
            except (json.JSONDecodeError, AttributeError):
                read = 0
            owed = max(0, int(r.get("figure_count") or 0) - read)
            q["figures_all"] += owed
            if accepted:
                q["figures_accepted"] += owed
        if awaiting_table_triage(r):
            _, md = await pack_markdown(effects, key)
            side = await load_sidecar(effects, key)
            done = len([e for e in (side.get("tables") or []) if isinstance(e, dict)])
            q["tables"] += max(0, len(doc_tables(md)) - done)
        if _translation_pending(r):
            src = len(_read(str(r.get("md_path") or "")))
            banked, n = _parts_done(key)
            q["translate_chars"] += src * (1 - banked / n) if n else src
        elif _retranslation_pending(r):
            src = _read(str(r.get("md_path") or ""))
            owed = _bank_owed(key, src)
            if owed is None:  # no plan for this source: the record's estimate
                info = r.get("retranslate_info") or {}
                owed = float(info.get("dirty_chars") or 0) or 0.1 * len(src)
                banked, n = _parts_done(key)
                chunks = float(info.get("dirty_chunks") or 0)
                carried = float(info.get("carried") or 0)
                if n and chunks:  # banked counts carried units too
                    owed *= max(0.0, 1 - max(0, banked - carried) / chunks)
            q["translate_chars"] += owed
        if ca._curation_pending(r) or ca._pack_waiting(r):
            if accepted:
                q["packs"] += 1
                q["packs_ready"] += 0 if ca._pack_waiting(r) else 1
            elif await needs_big_seat(key, r):
                q["reviews_big"] += 1
            else:
                q["reviews"] += 1
        elif r.get("pack_status") == "needs_repack":
            q["packs"] += 1
            q["packs_ready"] += 1
        owed_windows = ca.missed_windows_owed(r)
        if owed_windows:
            q["repairs"] += 1
            q["repair_windows"] += len(owed_windows)
        if _extraction_pending(r):
            q["ocr_papers"] += 1
            q["ocr_pages"] += _pages_remaining(r, root) if root else 1
        # ── intake: what a paper not yet reviewed will bring downstream ──
        status = r.get("review_status") or ""
        if status == "accepted":
            n_acc += 1
            if r.get("translated") or r.get("extraction_status") in (
                "extract_lingual",
                "translate_failed",
            ):
                try:
                    ling_sizes.append(
                        os.path.getsize(os.path.join(root, str(r.get("md_path") or "")))
                    )
                except OSError:
                    pass
            if r.get("table_triage_status") in ("done", "no_tables", "skipped"):
                side = await load_sidecar(effects, key)
                tables_acc.append(len(side.get("tables") or []))
        if r.get("extraction_status") in USABLE_EXTRACTION:
            f = int(r.get("figure_count") or 0)
            figs_new.append(
                float(f) if f < heavy_min else -float(f)
            )  # heavy: after review
            if not status:
                pi = p_cohort.get(_cohort(r), p_acc) if _cohort(r) else p_acc
                q["unreviewed"] += 1
                q["unrev_exp_accepts"] += pi
                if not ca._curation_pending(r):
                    q["reviews_waiting"] += 1  # its figures are read first
                if f >= heavy_min and not ca._figtext_ready(r):
                    q["unrev_heavy_figs"] += f
                    q["unrev_exp_heavy_figs"] += pi * f
                md = _read(str(r.get("md_path") or ""))
                q["unrev_tables"] += md.count("<table")
                q["unrev_exp_tables"] += pi * md.count("<table")
                if r.get("extraction_status") == "extract_lingual" and not r.get(
                    "translated"
                ):
                    q["unrev_lingual_chars"] += len(md)
                    q["unrev_exp_lingual_chars"] += pi * len(md)
    q["papers_all"] = q["reviews"] + q["reviews_big"] + q["packs"]
    # CONVERSION RATIOS, measured on the corpus itself (every cycle: they move
    # slowly, and a batch from a new field moves them). r_p_acc is the FRESH
    # rate (acceptance()); the lifetime ratio and each cohort's are reported.
    q["r_p_acc"] = p_acc
    q["r_p_acc_lifetime"] = p_life
    for label, rate in sorted(p_cohort.items()):
        q[f"r_p_acc_{label.replace('-', '_')}"] = rate
    q["r_figs_per_new"] = (
        sum(f if f >= 0 else p_acc * -f for f in figs_new) / len(figs_new)
        if figs_new
        else 0.0
    )
    q["r_tables_per_acc"] = sum(tables_acc) / len(tables_acc) if tables_acc else 0.0
    q["r_p_ling"] = len(ling_sizes) / n_acc if n_acc else 0.0
    q["r_chars_per_ling"] = sum(ling_sizes) / len(ling_sizes) if ling_sizes else 0.0
    return q


def future_inflow(raw: dict, profile: str) -> dict[str, float]:
    """Work the queues will RECEIVE from papers not through review yet --
    waiting for OCR, or extracted and unreviewed -- at the corpus's own
    conversion ratios. A paper waiting for OCR is one OCR paper to the
    queues, but brings on average a review, its figure reads, and (if
    accepted) tables, translation and a pack: ~1 lane-hour behind ~10
    minutes of OCR (measured 2026-10-08). Unreviewed papers count at their
    own acceptance chance (the unrev_exp_* sums; a row without them falls
    back to the flat rate). Profiles without intake: {}."""
    if not PROFILES[profile].get("intake"):
        return {}
    p = float(raw.get("r_p_acc") or 0.0)
    ocr = float(raw.get("ocr_papers") or 0.0)
    ling = float(raw.get("r_p_ling") or 0.0) * float(raw.get("r_chars_per_ling") or 0.0)

    def unrev(exp: str, flat: str) -> float:
        if exp in raw:
            return float(raw.get(exp) or 0.0)
        return p * float(raw.get(flat) or 0.0)

    out = {
        "figures": ocr * float(raw.get("r_figs_per_new") or 0.0)
        + unrev("unrev_exp_heavy_figs", "unrev_heavy_figs"),
        "tables": ocr * p * float(raw.get("r_tables_per_acc") or 0.0)
        + unrev("unrev_exp_tables", "unrev_tables"),
        "translate": ocr * p * ling
        + unrev("unrev_exp_lingual_chars", "unrev_lingual_chars"),
        # every OCR'd paper is a review; an unreviewed paper whose figures come
        # first is a review not in the backlog yet
        "reviews": ocr + float(raw.get("reviews_waiting") or 0.0),
        # every paper not through review: its pack, if accepted
        "packs": ocr * p + unrev("unrev_exp_accepts", "unreviewed"),
    }
    return {q: v for q, v in out.items() if q in PROFILES[profile]["queues"]}


#: STAGE ORDER: a queue cannot empty before the queues that feed it -- the
#: last item from upstream still has to pass through it.
UPSTREAM = {
    "reviews": ("ocr",),
    "reviews_big": ("ocr",),
    "figures": ("ocr",),
    "tables": ("ocr",),
    "translate": ("ocr",),
    "packs": ("ocr", "reviews", "reviews_big", "figures", "tables", "translate"),
}
#: Fed by REVIEW once papers not reviewed yet will bring them work: the last
#: accepted paper's tables, translation and (figure-heavy) figure reads exist
#: only after its review (chain_upstream). Figures read BEFORE review are not
#: modelled as gating it -- that would make the two stages a cycle.
REVIEW_FED = ("figures", "tables", "translate")
CHAIN_ORDER = (
    "ocr",
    "reviews",
    "reviews_big",
    "figures",
    "tables",
    "translate",
    "packs",
)


def chain_items(raw: dict) -> dict[str, float]:
    """One upstream item's work in each downstream queue: the tail it adds
    after its upstream stage finishes."""
    return {
        "reviews": 1.0,
        "reviews_big": 1.0,
        "figures": float(raw.get("r_figs_per_new") or 0.0),
        "tables": float(raw.get("r_tables_per_acc") or 0.0),
        "translate": float(raw.get("r_chars_per_ling") or 0.0),
        "packs": 1.0,
    }


def chain_upstream(raw: dict, future: dict) -> dict[str, tuple[str, ...]]:
    """UPSTREAM plus `reviews` for every REVIEW_FED queue that papers not
    through review will bring work to (post-review figure reads only: the
    figures a paper takes before its review do not wait for it)."""
    up = {q: tuple(v) for q, v in UPSTREAM.items()}
    fed = {
        "figures": float(raw.get("unrev_exp_heavy_figs", raw.get("unrev_heavy_figs"))
                         or 0.0),
        "tables": float(future.get("tables") or 0.0),
        "translate": float(future.get("translate") or 0.0),
    }  # fmt: skip
    big = float(raw.get("reviews_big") or 0.0) > 0  # those papers feed it too
    for q in REVIEW_FED:
        if fed.get(q, 0.0) > 0 and "reviews" not in up[q]:
            up[q] = up[q] + ("reviews",)
        if fed.get(q, 0.0) > 0 and big and "reviews_big" not in up[q]:
            up[q] = up[q] + ("reviews_big",)
    return up


#: The intake lanes that bring new PDFs toward OCR (agent/intake_control.py).


def intake_is_open(root: str) -> bool:
    """False only when the intake controller's last word shut every lane that
    brings new PDFs (.agent/intake_state.json `lanes`); an unreadable or absent
    state is OPEN -- the holds then behave as before."""
    try:
        with open(os.path.join(agent_dir_path(root), INTAKE_STATE_FILE)) as fh:
            lanes = (json.load(fh) or {}).get("lanes")
    except (OSError, ValueError):
        return True
    if not isinstance(lanes, dict) or not lanes:
        return True
    from agent.scheduler.fleet import INTAKE_LANES

    return any(int(lanes.get(x) or 0) > 0 for x in INTAKE_LANES)


def held_below_batch(
    cfg: dict, backlog: dict[str, float], intake_open: bool = True
) -> dict[str, float]:
    """Queues HELD this cycle: owed work under its drain's min_batch while
    some other queue is owed ({queue: owed}). Pure.

    A batch is worth waiting for only while it can still fill. With intake
    CLOSED (no lane bringing new PDFs: intake_is_open) nothing more arrives,
    so a hold would only push the work to the very end of the run behind
    everything else -- 942 OCR pages sat under the 1,000-page batch on
    2026-10-12 with every milestone met and every intake lane shut."""
    if not intake_open:
        return {}
    owed = {q: w for q, w in backlog.items() if w > 0}
    held = {}
    for drain, n in (cfg.get("min_batch") or {}).items():
        q = QUEUE_OF.get(drain)
        if q in owed and owed[q] < float(n or 0):
            held[q] = owed[q]
    if held and not (set(owed) - set(held)):
        return {}  # nothing else owed: the last papers are not stranded
    return held


def profile_queues(raw: dict, profile: str) -> dict[str, float]:
    spec = PROFILES[profile]["queues"]
    return {queue: float(raw.get(src) or 0.0) for queue, src in spec.items()}


# ── the plan ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Option:
    """One (drain, host) the plan may staff under the host's model."""

    drain: str
    host: str
    model: str
    rate: float
    cap: int  # min(host drain limit, env-disabled tail, MAX_LANES)
    group: str  # the resource the lanes share ("" = no shared cap)
    # the queues THIS (drain, host, model) can drain: QUEUES_OF, plus
    # BIG_SEAT_QUEUES where the model's catalog seat is larger than the local one
    queues: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.queues:  # frozen: set through object
            object.__setattr__(self, "queues", QUEUES_OF.get(self.drain, ()))


def local_curate_seat(fleet: dict) -> int:
    """The LOCAL host's curate seat (its loaded model's catalog seat_tokens), the size that splits `reviews`
    from `reviews_big`; 0 = unknown (no split)."""
    from agent.scheduler.fleet import LOCAL

    h = (fleet.get("hosts") or {}).get(LOCAL) or {}
    spec = (h.get("models") or {}).get(str(h.get("model") or "")) or {}
    return int(spec.get("seat_tokens") or 0)


def pair_queues(opts: list, k: tuple) -> tuple[str, ...]:
    """The queues the (drain, host) pair `k` serves under these options (the static table when absent)."""
    for o in opts:
        if (o.drain, o.host) == k:
            return o.queues
    return QUEUES_OF.get(k[0], ())


@dataclass
class Plan:
    models: dict[str, str]
    lanes: dict[tuple[str, str], int]
    finish_h: dict[str, float]
    makespan_h: float
    swaps: list[str] = field(default_factory=list)
    score_h: float = 0.0


def _host_total(lim: dict, host: str) -> int:
    return int(((lim.get("hosts") or {}).get(host) or {}).get("total") or 0)


def _drain_limit(lim: dict, host: str, drain: str) -> int:
    return int(
        (((lim.get("hosts") or {}).get(host) or {}).get("drains") or {}).get(drain) or 0
    )


def _enabled_prefix(drain: str, host: str, disabled: set[str]) -> int:
    """How many lanes of (drain, host) can start under OUROBOROS_DISABLE_LANES:
    the names are a family (curate, curate2, ...), so the first disabled name
    ends what can run."""
    from agent.scheduler.fleet import DRAIN_SPECS, MAX_LANES, lane_disabled, lane_names

    flow = DRAIN_SPECS[drain].flow if drain in DRAIN_SPECS else ""
    n = 0
    for name in lane_names(drain, host, MAX_LANES):
        if lane_disabled(name, flow, disabled):
            break
        n += 1
    return n


def options_for(
    fleet: dict,
    models: dict[str, str],
    limits: dict,
    rates: RateBook,
    disabled: set[str],
    now=None,
) -> tuple[list[Option], dict[str, int]]:
    """The (drain, host) pairs staffable under `models`, and the shared
    resource caps (the model's tested concurrency)."""
    from agent.scheduler.fleet import (
        DRAIN_SPECS,
        LOCAL,
        LOCAL_POOL_DEFAULT_CAP,
        MAX_LANES,
        NETWORK,
    )

    opts: list[Option] = []
    groups: dict[str, int] = {}
    small = local_curate_seat(fleet)
    for host, h in (fleet.get("hosts") or {}).items():
        if host == NETWORK or not isinstance(h, dict) or host not in models:
            continue
        model = models[host]
        spec = (h.get("models") or {}).get(model) or {}
        serve = set(spec.get("drains") or [])
        for d in BALANCED:
            if d not in serve:
                continue
            cap = min(
                _drain_limit(limits, host, d),
                MAX_LANES,
                _enabled_prefix(d, host, disabled),
            )
            if cap <= 0:
                continue
            pool = DRAIN_SPECS[d].pool
            pools = spec.get("pools") or {}
            if spec.get("streams"):
                group, gcap = f"any@{host}", int(spec["streams"])
            elif pools.get(pool) == "lanes":
                group, gcap = "", 0
            else:
                default = LOCAL_POOL_DEFAULT_CAP.get(pool, 1)
                raw = pools.get(pool, default if host == LOCAL else 1)
                group, gcap = f"{pool}@{host}", int(raw)
            if group:
                groups[group] = gcap
            r, _, _ = rates.rate(d, model, now)
            qs = QUEUES_OF[d]
            if small and int(spec.get("seat_tokens") or 0) > small:
                qs = qs + BIG_SEAT_QUEUES.get(d, ())
            opts.append(Option(d, host, model, r, cap, group, qs))
    return opts, groups


def finish_hours(
    lanes: dict,
    opts: list[Option],
    queues: dict[str, float],
    deferred: Optional[dict] = None,
    swap_cost_h: float = 0.0,
    items: Optional[dict] = None,
    binding: Optional[dict] = None,
    upstream: Optional[dict] = None,
) -> dict:
    """Projected hours until each queue is empty under `lanes` (0: nothing
    owed; inf: owed work and no lane -- unless `deferred` says some host
    could serve it after a swap, see below). With `items` (chain_items), a
    queue also cannot empty before the queues that feed it (`upstream`,
    default UPSTREAM) plus one item's tail. `binding`, when given, is filled
    with {queue: the queue holding it back} -- the solver staffs that one
    instead."""
    rate_of = {(o.drain, o.host): o.rate for o in opts}
    serves = {(o.drain, o.host): o.queues for o in opts}
    cap: dict[str, float] = {}
    out = {}
    for q, w in queues.items():
        cap[q] = sum(
            n * rate_of.get(k, 0.0)
            for k, n in lanes.items()
            if n and q in serves.get(k, QUEUES_OF.get(k[0], ()))
        )
        if w <= 0:
            out[q] = 0.0
            continue
        out[q] = w / cap[q] if cap[q] > 0 else math.inf
    # SHARED CAPACITY: a curate lane serves reviews AND packs, so the packs
    # cannot all be done before the reviews and packs together are, at every
    # lane that serves either (curate + repack).
    reviews = queues.get("reviews", 0) + queues.get("reviews_big", 0)
    if queues.get("packs", 0) > 0 and reviews > 0 and cap.get("packs"):
        both = (reviews + queues["packs"]) / cap["packs"]
        out["packs"] = max(out["packs"], both)
    # ...and a repack lane takes the packs it may FIRST, then repairs: the
    # repairs wait for the repack lanes' share of the packs (cap[repairs] is
    # the repack capacity alone: no other drain repairs).
    if (
        queues.get("repairs", 0) > 0
        and queues.get("packs", 0) > 0
        and cap.get("repairs")
        and cap.get("packs")
    ):
        share = queues["packs"] * cap["repairs"] / cap["packs"]
        out["repairs"] = max(
            out["repairs"], (queues["repairs"] + share) / cap["repairs"]
        )
    # A queue no lane of THIS plan serves, but a permitted model could after
    # a swap, finishes LATER -- after the served work, a swap, and its own
    # work at the best capacity on offer -- never "never": one OCR paper
    # arriving inside the box's swap dwell made every plan infinite and froze
    # every decision (2026-10-08 18:15Z). Swapping now and doing it last are
    # then compared like any two plans.
    # ONLY a queue this plan's MODELS cannot serve: one they serve but leave
    # without lanes stays "never" -- that is an assignment to make now, and
    # crediting it as deferred made doing nothing look nearly optimal.
    if deferred:
        here = {q for o in opts if o.rate > 0 for q in o.queues}
        served = {q: t for q, t in out.items() if math.isfinite(t) and t > 0}
        base_q = max(served, key=served.get) if served else ""
        base = served.get(base_q, 0.0)
        for q, t in list(out.items()):
            # "after the rest" needs a rest: with nothing else served, later
            # is never (an idle box would otherwise tie with swapping and
            # leave the OCR paper waiting forever)
            if math.isinf(t) and q not in here and deferred.get(q, 0) > 0 and base > 0:
                out[q] = base + swap_cost_h + queues[q] / deferred[q]
                if binding is not None:
                    binding[q] = base_q  # sped up only by the rest finishing
    # STAGE ORDER (intake accounting, 2026-10-08): a queue cannot empty
    # before its upstream does, plus the tail of the last item through it.
    if items:
        ups = UPSTREAM if upstream is None else upstream
        for q in CHAIN_ORDER:
            if q not in out or out[q] <= 0 or math.isinf(out[q]):
                continue
            tail = items.get(q, 0.0) / cap[q] if cap.get(q) else 0.0
            for u in ups.get(q, ()):
                tu = out.get(u, 0.0)
                if tu > 0 and math.isfinite(tu) and tu + tail > out[q]:
                    out[q] = tu + tail
                    if binding is not None:
                        binding[q] = u
    return out


def allocate(
    opts: list[Option],
    groups: dict[str, int],
    queues: dict[str, float],
    limits: dict,
    fixed: dict[tuple[str, str], int],
    deferred: Optional[dict] = None,
    swap_cost_h: float = 0.0,
    items: Optional[dict] = None,
    backlog: Optional[dict] = None,
    upstream: Optional[dict] = None,
    start: Optional[dict] = None,
) -> dict[tuple[str, str], int]:
    """Greedy minimax: staff the queue projected to finish LAST on its
    fastest option that fits every limit, until that queue can take no lane.
    A queue held back by another (stage order, or a deferral waiting on the
    rest) passes the lane to the one holding it back. Then FILL: the limits'
    remaining lanes go to the queue with the most work available NOW
    (`backlog`) -- a slot left empty is capacity thrown away, and the first
    version of this solver cut translation 5 -> 1 once figures set the
    makespan. `fixed` pairs keep their count (and use up the limits).
    `start` (a feasible layout, `_seed_lanes`) is where the greedy begins:
    unlike `fixed`, the rebalance may move its lanes."""
    lanes = {(o.drain, o.host): 0 for o in opts}
    for k, n in (start or {}).items():
        if k in lanes:
            lanes[k] = int(n)
    for k, n in fixed.items():
        lanes[k] = n
    by_key = {(o.drain, o.host): o for o in opts}
    host_total = {}
    for (d, h), n in lanes.items():
        host_total[h] = host_total.get(h, 0) + n
    group_used = {g: 0 for g in groups}
    for k, n in lanes.items():
        o = by_key.get(k)
        if o and o.group:
            group_used[o.group] += n
    total = sum(lanes.values())

    def fits(o: Option) -> bool:
        k = (o.drain, o.host)
        if k in fixed or lanes[k] >= o.cap:
            return False
        if host_total.get(o.host, 0) >= _host_total(limits, o.host):
            return False
        if total >= int(limits.get("total") or 0):
            return False
        if o.group and group_used[o.group] >= groups[o.group]:
            return False
        return o.rate > 0

    # only queues this plan's models can staff: a queue that needs another
    # model is the deferral's business, and must not end the loop for all
    here = {q for o in opts if o.rate > 0 for q in o.queues}
    while True:
        bind: dict[str, str] = {}
        t = finish_hours(
            lanes, opts, queues, deferred, swap_cost_h, items, bind, upstream
        )
        order = sorted((q for q in t if t[q] > 0), key=lambda q: -t[q])
        order = [q for q in order if q in here or q in bind]
        if not order:
            break
        top = order[0]
        seen = {top}
        while top in bind:  # staff what holds it back (a cycle ends the walk:
            nxt = bind[top]  # a deferral waits on the rest, the rest on it)
            if nxt in seen:
                break
            seen.add(nxt)
            top = nxt
        if top not in here:
            break  # held back by work no lane of this plan can take
        cands = [o for o in opts if top in o.queues and fits(o)]
        if not cands:
            break  # the last queue cannot be sped up: the makespan is set
        o = max(cands, key=lambda o: o.rate)
        lanes[(o.drain, o.host)] += 1
        host_total[o.host] = host_total.get(o.host, 0) + 1
        total += 1
        if o.group:
            group_used[o.group] += 1
    lanes = _rebalance(
        lanes,
        opts,
        groups,
        queues,
        limits,
        fixed,
        deferred,
        swap_cost_h,
        items,
        upstream=upstream,
        backlog=backlog,
    )
    host_total = {}
    for (d, h), n in lanes.items():
        host_total[h] = host_total.get(h, 0) + n
    group_used = {g: 0 for g in groups}
    for k, n in lanes.items():
        o = by_key.get(k)
        if o and o.group:
            group_used[o.group] += n
    total = sum(lanes.values())
    # FILL: the makespan is set; spend the rest of the limits on work that
    # exists now, the queue furthest from empty first
    now_work = backlog if backlog is not None else queues
    while True:
        t = finish_hours(lanes, opts, {q: w for q, w in now_work.items() if w > 0})

        def left(o: Option) -> float:
            return max(t.get(q, 0.0) for q in o.queues)

        cands = [o for o in opts if fits(o) and left(o) > 0]
        if not cands:
            break
        o = max(cands, key=lambda o: (left(o), o.rate))
        lanes[(o.drain, o.host)] += 1
        host_total[o.host] = host_total.get(o.host, 0) + 1
        total += 1
        if o.group:
            group_used[o.group] += 1
    if backlog is not None:
        # the fill can add lanes that relieve others (an idle host's new
        # translate lanes free local ones for reviews): move again, never at
        # the makespan's expense, toward clearing the work owed now
        lanes = _rebalance(
            lanes,
            opts,
            groups,
            queues,
            limits,
            fixed,
            deferred,
            swap_cost_h,
            items,
            upstream=upstream,
            backlog=backlog,
        )
    return {k: n for k, n in lanes.items() if n}


def _feasible(lanes, opts, groups, limits) -> bool:
    by_key = {(o.drain, o.host): o for o in opts}
    host_total: dict[str, int] = {}
    group_used: dict[str, int] = {}
    for k, n in lanes.items():
        if n < 0:
            return False
        o = by_key.get(k)
        if o is None:
            if n:
                return False
            continue
        if n > o.cap:
            return False
        host_total[o.host] = host_total.get(o.host, 0) + n
        if o.group:
            group_used[o.group] = group_used.get(o.group, 0) + n
    if any(n > _host_total(limits, h) for h, n in host_total.items()):
        return False
    if any(n > groups.get(g, n) for g, n in group_used.items()):
        return False
    return sum(lanes.values()) <= int(limits.get("total") or 0)


def _seed_lanes(seed: dict, opts, groups, limits, fixed: dict) -> dict:
    """The running lanes a plan's options can keep, clamped to every limit:
    pairs its models do not serve drop out (a swapped host's old drains),
    counts over a cap shrink, and while a host, group or total limit is still
    broken the largest movable pair gives one lane back."""
    by_key = {(o.drain, o.host): o for o in opts}
    lanes = {
        k: min(int(n), by_key[k].cap) for k, n in seed.items() if k in by_key and n > 0
    }
    lanes.update({k: n for k, n in fixed.items() if k in by_key})
    while lanes and not _feasible(lanes, opts, groups, limits):
        movable = [k for k, n in lanes.items() if n > 0 and k not in fixed]
        if not movable:
            return {}
        k = max(movable, key=lambda k: lanes[k])
        lanes[k] -= 1
    return {k: n for k, n in lanes.items() if n > 0}


def _rebalance(
    lanes,
    opts,
    groups,
    queues,
    limits,
    fixed,
    deferred,
    swap_cost_h,
    items,
    rounds: int = 60,
    upstream: Optional[dict] = None,
    backlog: Optional[dict] = None,
) -> dict:
    """MOVE single lanes between options while that shortens the projected
    makespan, within every limit. The greedy never takes a lane back: in the
    500-PDF simulation (2026-10-08) packing set the makespan at the local
    host's 12-lane limit while translation held lanes it did not need.

    With `backlog` (the work owed NOW), a move that leaves the makespan no
    worse is also taken when it clears the backlog sooner (2026-10-11): a
    makespan set by a chain no lane can shorten (tables -> packs) otherwise
    froze every other lane where the greedy left it -- an idle host's new
    lanes could never free the lanes it relieves."""
    lanes = dict(lanes)
    keys = [(o.drain, o.host) for o in opts]
    owed = {q: w for q, w in (backlog or {}).items() if w > 0}

    def owed_ms(trial: dict) -> float:
        if not owed:
            return 0.0
        tb = finish_hours(
            trial, opts, owed, deferred, swap_cost_h, items, upstream=upstream
        )
        return max(tb.values()) if tb else 0.0

    for _ in range(rounds):
        t = finish_hours(
            lanes, opts, queues, deferred, swap_cost_h, items, upstream=upstream
        )
        ms = max(t.values()) if t else 0.0
        if ms <= 0 or math.isinf(ms):
            break
        bms = owed_ms(lanes)
        best = None
        for a in keys:
            if lanes.get(a, 0) <= 0 or a in fixed:
                continue
            for b in keys:
                if b == a or b in fixed:
                    continue
                trial = dict(lanes)
                trial[a] -= 1
                trial[b] = trial.get(b, 0) + 1
                if not _feasible(trial, opts, groups, limits):
                    continue
                t2 = finish_hours(
                    trial, opts, queues, deferred, swap_cost_h, items, upstream=upstream
                )
                ms2 = max(t2.values()) if t2 else 0.0
                if ms2 > ms + 1e-6:
                    continue
                if ms2 < ms - 1e-6:
                    score = (ms2, owed_ms(trial) if owed else 0.0)
                elif owed:
                    b2 = owed_ms(trial)
                    if b2 >= bms - 1e-6:
                        continue
                    score = (ms, b2)
                else:
                    continue
                if best is None or score < best[0]:
                    best = (score, trial)
        if best is None:
            break
        lanes = best[1]
    return lanes


def plan_for(
    fleet,
    models,
    limits,
    rates,
    queues,
    disabled,
    fixed,
    now=None,
    deferred: Optional[dict] = None,
    swap_cost_h: float = 0.0,
    items: Optional[dict] = None,
    backlog: Optional[dict] = None,
    upstream: Optional[dict] = None,
    seed: Optional[dict] = None,
) -> Plan:
    """The lanes for one model choice. SEEDED (2026-10-11): the solver is a
    greedy plus single-lane moves, so from scratch it can settle in a layout
    worse than the one running -- live 19:07Z it scored 61.7 h against the
    running lanes' 47.9 h once the dwell stopped pinning them, and an "act"
    cycle would have adopted it. With `seed` (the running long-run lanes) it
    also starts from what runs, keeps the better plan, and on a tie the
    seeded one (fewer moves)."""
    opts, groups = options_for(fleet, models, limits, rates, disabled, now)
    live = {(o.drain, o.host) for o in opts}
    pinned = {k: n for k, n in fixed.items() if k in live}

    def solve(start: Optional[dict]) -> tuple[dict, dict, float]:
        lanes = allocate(
            opts,
            groups,
            queues,
            limits,
            pinned,
            deferred,
            swap_cost_h,
            items,
            backlog,
            upstream,
            start=start,
        )
        t = finish_hours(
            lanes, opts, queues, deferred, swap_cost_h, items, upstream=upstream
        )
        return lanes, t, (max(t.values()) if t else 0.0)

    lanes, t, ms = solve(None)
    start = _seed_lanes(seed, opts, groups, limits, pinned) if seed else {}
    if start:
        s_lanes, s_t, s_ms = solve(start)
        if s_ms <= ms + 1e-6:
            lanes, t, ms = s_lanes, s_t, s_ms
    return Plan(dict(models), lanes, t, ms)


# ── lending: predicted work does not hold seats (operator, 2026-10-11) ──
#
# The plan sizes every queue for its TOTAL work, predicted included, which is
# right for the projection and wrong for the seats: work predicted from papers
# not reviewed yet cannot be done before their reviews deliver it. Live
# (2026-10-11 13:15Z) the plan held 4 translate lanes for 22 M predicted chars
# with 86 k owed, and 4 table-triage lanes for 4,950 predicted tables with 4
# owed -- idle seats -- while 755 reviews waited for curate's 3. A LOAN moves
# such a lane to a drain on the same host and seat pool whose work exists now;
# the projection counts it at its lender (undo_loans), so the ETA, the
# runway discovery reads, and the plan are those of the long-run lanes. Loans
# are recomputed every cycle from the backlog alone -- no prediction -- and
# come back as the predicted work arrives. Each lane change still takes the
# dwell, so loans neither thrash nor strand arrivals for long.


@dataclass(frozen=True)
class Loan:
    lender: tuple[str, str]  # (drain, host)
    borrower: tuple[str, str]
    n: int


def loans_state(loans: list[Loan]) -> list[dict]:
    return [
        {"lender": f"{a[0]}@{a[1]}", "borrower": f"{b[0]}@{b[1]}", "n": n}
        for a, b, n in ((x.lender, x.borrower, x.n) for x in loans)
    ]


def loans_from_state(rows) -> list[Loan]:
    out = []
    for r in rows or []:
        try:
            a = tuple(str(r["lender"]).split("@", 1))
            b = tuple(str(r["borrower"]).split("@", 1))
            n = int(r["n"])
        except (KeyError, TypeError, ValueError):
            continue
        if len(a) == 2 and len(b) == 2 and n > 0:
            out.append(Loan(a, b, n))  # type: ignore[arg-type]
    return out


def undo_loans(lanes: dict, loans: list[Loan]) -> tuple[dict, list[Loan]]:
    """The long-run lanes behind `lanes` (each loan back at its lender), and
    the loans the lanes still show. A loan someone undid by hand is dropped."""
    out = dict(lanes)
    kept = []
    for x in loans:
        if out.get(x.borrower, 0) >= x.n:
            out[x.borrower] -= x.n
            out[x.lender] = out.get(x.lender, 0) + x.n
            kept.append(x)
    return {k: n for k, n in out.items() if n}, kept


def apply_loans(lanes: dict, loans: list[Loan]) -> dict:
    out = dict(lanes)
    for x in loans:
        out[x.lender] = out.get(x.lender, 0) - x.n
        out[x.borrower] = out.get(x.borrower, 0) + x.n
    return {k: n for k, n in out.items() if n > 0}


def lend_idle_lanes(
    lanes: dict,
    opts: list[Option],
    backlog: dict[str, float],
    horizon_h: float,
    frozen: set = frozenset(),
    stalled: Optional[dict] = None,
) -> tuple[dict, list[Loan]]:
    """Lend lanes the backlog cannot keep busy for `horizon_h` to drains on
    the same host and seat pool with more work NOW than their lanes finish
    in that time. Every drain the plan staffs keeps at least one lane (for
    arrivals); `frozen` pairs (inside the dwell) neither lend nor borrow.
    `stalled` ({(drain, host): lanes to lend}, see STALL_WINDOW_S) adds the
    spinning lanes to a pair's surplus, and a stalled pair never borrows --
    its queue LOOKS needy, which is exactly what its lanes failed to work.
    Pure: (lanes after the loans, the loans)."""
    stalled = dict(stalled or {})
    by_key = {(o.drain, o.host): o for o in opts}
    out = dict(lanes)

    def work_q(qs) -> float:
        return sum(float(backlog.get(q, 0.0)) for q in qs)

    def work(d: str) -> float:
        return work_q(QUEUES_OF.get(d, ()))

    def capacity(d: str) -> float:
        return sum(
            n * by_key[k].rate for k, n in out.items() if k[0] == d and k in by_key
        )

    # surplus per pair: the drain's lanes, fastest first, until they finish its
    # backlog within the horizon (at least one)
    surplus: dict[tuple[str, str], int] = {}
    for d in {k[0] for k, n in lanes.items() if n}:
        mine = sorted(
            (k for k, n in lanes.items() if k[0] == d and n and k in by_key),
            key=lambda k: -by_key[k].rate,
        )
        w, done, kept = work(d), 0.0, 0
        extra_done: dict[str, float] = {}
        for k in mine:
            # a queue only THIS pair serves (a larger seat's reviews_big) keeps
            # its lanes first: nothing else can take that work
            extra = [q for q in by_key[k].queues if q not in QUEUES_OF.get(d, ())]
            for _ in range(lanes[k]):
                x = next(
                    (
                        q
                        for q in extra
                        if extra_done.get(q, 0.0) < float(backlog.get(q, 0.0))
                    ),
                    None,
                )
                if x is not None:
                    kept += 1
                    extra_done[x] = extra_done.get(x, 0.0) + by_key[k].rate * horizon_h
                elif kept >= 1 and done >= w:
                    surplus[k] = surplus.get(k, 0) + 1
                else:
                    kept += 1
                    done += by_key[k].rate * horizon_h
    for k, n in stalled.items():
        if n > 0 and lanes.get(k, 0) > 0:
            surplus[k] = max(surplus.get(k, 0), min(int(n), lanes[k] - 1))
    loans: dict[tuple, int] = {}
    # slowest lenders first: the fastest lanes stay on their own queue
    for k in sorted(surplus, key=lambda k: by_key[k].rate):
        if k in frozen:
            continue
        lender = by_key[k]
        for _ in range(surplus[k]):
            cands = [
                o
                for o in opts
                if o.host == lender.host
                and o.group == lender.group
                and o.drain != lender.drain
                and (o.drain, o.host) not in frozen
                and (o.drain, o.host) not in stalled
                and out.get((o.drain, o.host), 0) < o.cap
                and o.rate > 0
                # A spinning lender's lanes go wherever ANY work is owed: some
                # work beats none (operator, 2026-10-14). Idle surplus keeps
                # the stricter bar, so a loan always pays for its churn.
                and (
                    work_q(o.queues) > 0
                    if k in stalled
                    else work_q(o.queues) > capacity(o.drain) * horizon_h
                )
            ]
            if not cands:
                break

            def unmet_h(o: Option) -> float:
                c = capacity(o.drain)
                return work_q(o.queues) / c if c > 0 else math.inf

            b = max(cands, key=lambda o: (unmet_h(o), o.rate))
            bk = (b.drain, b.host)
            out[k] -= 1
            out[bk] = out.get(bk, 0) + 1
            loans[(k, bk)] = loans.get((k, bk), 0) + 1
    return (
        {k: n for k, n in out.items() if n > 0},
        [Loan(a, b, n) for (a, b), n in sorted(loans.items())],
    )


def current_lanes(fleet: dict) -> dict[tuple[str, str], int]:
    """Effective balanced lanes now: assigned AND served by the host's model."""
    from agent.scheduler.fleet import NETWORK, _host_drains

    out = {}
    hosts = fleet.get("hosts") or {}
    for d, per in (fleet.get("lanes") or {}).items():
        if d not in QUEUE_OF:
            continue
        for host, n in (per or {}).items():
            h = hosts.get(host) or {}
            if not n or host == NETWORK or d not in _host_drains(h):
                continue
            if str(h.get("model") or "") not in (h.get("models") or {}):
                continue
            out[(d, host)] = int(n)
    return out


def limit_breaches(
    lanes: dict, fleet: dict, limits: dict, disabled: set[str]
) -> list[str]:
    """Where the current lanes exceed the operator's limits."""
    out = []
    per_host: dict[str, int] = {}
    for (d, h), n in lanes.items():
        per_host[h] = per_host.get(h, 0) + n
        cap = min(_drain_limit(limits, h, d), _enabled_prefix(d, h, disabled))
        if n > _drain_limit(limits, h, d):
            out.append(f"{d}@{h} {n} > limit {_drain_limit(limits, h, d)}")
        elif n > cap:
            out.append(f"{d}@{h} {n} > {cap} startable")
    for h, n in per_host.items():
        if n > _host_total(limits, h):
            out.append(f"{h} total {n} > limit {_host_total(limits, h)}")
    if sum(lanes.values()) > int(limits.get("total") or 0):
        out.append(f"total {sum(lanes.values())} > limit {limits.get('total')}")
    return out


def model_choices(fleet: dict, swappable: set[str]) -> list[dict[str, str]]:
    """Every model assignment with at most ONE swap from today's: remote
    hosts in `swappable` may take any non-secondary catalog model."""
    from agent.scheduler.fleet import LOCAL, NETWORK

    hosts = fleet.get("hosts") or {}
    base = {
        h: str(v.get("model") or "")
        for h, v in hosts.items()
        if h != NETWORK and isinstance(v, dict)
    }
    out = [dict(base)]
    for host in sorted(swappable):
        if host in (LOCAL, NETWORK) or host not in hosts:
            continue
        for m, spec in (hosts[host].get("models") or {}).items():
            if (
                m != base.get(host)
                and isinstance(spec, dict)
                and not spec.get("secondary")
            ):
                out.append({**base, host: m})
    return out


def best_plan(
    fleet,
    limits,
    rates,
    queues,
    disabled,
    fixed,
    swappable,
    swap_cost_h,
    now=None,
    deferred: Optional[dict] = None,
    items: Optional[dict] = None,
    backlog: Optional[dict] = None,
    upstream: Optional[dict] = None,
    seed: Optional[dict] = None,
) -> tuple[Plan, list[Plan]]:
    """The best plan over every model choice, and every candidate (each seeded
    from the running lanes when `seed` is given, see plan_for)."""
    base = {
        h: str(v.get("model") or "")
        for h, v in (fleet.get("hosts") or {}).items()
        if isinstance(v, dict) and v.get("models")
    }
    cands = []
    for models in model_choices(fleet, swappable):
        p = plan_for(
            fleet,
            models,
            limits,
            rates,
            queues,
            disabled,
            fixed,
            now,
            deferred,
            swap_cost_h,
            items,
            backlog,
            upstream,
            seed,
        )
        p.swaps = sorted(h for h in models if models[h] != base.get(h))
        p.score_h = p.makespan_h + swap_cost_h * len(p.swaps)
        cands.append(p)
    cands.sort(key=lambda p: (p.score_h, len(p.swaps), sum(p.lanes.values())))
    return cands[0], cands


def _idle_hosts(fleet, models, limits, rates, queues, disabled, now) -> set[str]:
    """Hosts whose current model serves only queues with nothing owed."""
    opts, _ = options_for(fleet, models, limits, rates, disabled, now)
    busy = {o.host for o in opts if any(queues.get(q, 0) > 0 for q in o.queues)}
    return {h for h in models if h not in busy}


def _best_capacity(fleet, limits, rates, disabled, swappable, now) -> dict[str, float]:
    """Per queue, the most units per hour any one permitted model choice
    could give it (its options at their caps): > 0 = servable, possibly only
    after a swap (the deferral's rate in finish_hours)."""
    best: dict[str, float] = {}
    for models in model_choices(fleet, set(swappable)):
        opts, groups = options_for(fleet, models, limits, rates, disabled, now)
        cap: dict[str, float] = {}
        for o in opts:
            n = min(o.cap, groups.get(o.group, o.cap)) if o.group else o.cap
            for q in o.queues:
                cap[q] = cap.get(q, 0.0) + n * o.rate
        for q, c in cap.items():
            best[q] = max(best.get(q, 0.0), c)
    return best


def actions_for(plan: Plan, fleet: dict, fixed: dict) -> list[dict]:
    """Fleet patches that turn today's fleet into `plan`: the swap first,
    then the counts of every pair the plan's models serve (pairs the model
    does not serve are left as they are -- inert)."""
    from agent.scheduler.fleet import NETWORK, _host_drains, assign_patch

    acts = []
    hosts = fleet.get("hosts") or {}
    for host in plan.swaps:
        acts.append(
            {
                "op": "set_model",
                "host": host,
                "model": plan.models[host],
                "by": "balancer",
            }
        )
    assigned = fleet.get("lanes") or {}
    for host, model in plan.models.items():
        h = hosts.get(host) or {}
        if host == NETWORK or model not in (h.get("models") or {}):
            continue
        served = _host_drains({**h, "model": model})
        for d in BALANCED:
            if d not in served or (d, host) in fixed:
                continue
            want = plan.lanes.get((d, host), 0)
            have = int((assigned.get(d) or {}).get(host) or 0)
            if want != have:
                acts.append(assign_patch(d, host, want, by="balancer"))
    return acts


def apply_actions(fleet: dict, acts: list[dict]) -> dict:
    """The fleet after `acts` (validated by apply_patch, as the controller will)."""
    from agent.scheduler.fleet import apply_patch

    new = copy.deepcopy(fleet)
    for a in acts:
        new, _ = apply_patch(new, a)
    return new


def decide(
    fleet: dict,
    raw_queues: dict,
    rates: RateBook,
    *,
    disabled: set[str],
    last_change: dict,
    last_swap: dict,
    swappable: set[str],
    now=None,
    burst: Optional[list] = None,
    intake: bool = True,
    loans=None,
    intake_open: bool = True,
    spinning: Optional[dict] = None,
) -> dict:
    """One cycle's decision (pure): {decision, actions, current, best, ...}.

    STALLS (2026-10-14): `spinning` ({(drain, host): (spinning, observed)},
    spinning_lanes over STALL_WINDOW_S) marks pairs whose lanes declined the
    whole window while their queue is owed; their lanes are lent to work that
    moves (all but one when every observed lane spun) and the row says so.

    INTAKE (2026-10-08): the plan works on the TOTAL work -- the backlog plus
    what papers not yet reviewed will bring (future_inflow) -- in stage order
    (chain_items / chain_upstream); the row reports both projections. A
    `burst` (a queue that jumped since the last cycle) lifts the swap dwell
    once. LOANS (2026-10-11): `loans` are the previous cycle's; the plan and
    the projection see the lanes with every loan back at its lender, and the
    lanes ASSIGNED lend what the backlog cannot use (lend_idle_lanes)."""
    now = time.time() if now is None else now
    cfg = settings(fleet)
    limits = cfg.get("limits") or {}
    backlog = profile_queues(raw_queues, cfg["profile"])
    future = future_inflow(raw_queues, cfg["profile"]) if intake else {}
    held = held_below_batch(cfg, backlog, intake_open)
    backlog = {q: (0.0 if q in held else w) for q, w in backlog.items()}
    queues = {q: w + future.get(q, 0.0) for q, w in backlog.items()}
    items = chain_items(raw_queues) if intake else None
    upstream = chain_upstream(raw_queues, future) if intake else None
    observed = current_lanes(fleet)
    prior = [x for x in (loans or []) if isinstance(x, Loan)] + loans_from_state(
        [x for x in (loans or []) if isinstance(x, dict)]
    )
    cur, prior = undo_loans(observed, prior)  # the long-run lanes running now
    frozen = {
        k
        for k in set(observed) | set(cur)
        if now - float(last_change.get(f"{k[0]}|{k[1]}", 0)) < cfg["dwell_s"]
    }
    # a loan touching a pair inside the dwell stands as it is, both its pairs
    carried = [x for x in prior if x.lender in frozen or x.borrower in frozen]
    for x in carried:
        frozen |= {x.lender, x.borrower}
    fixed = {k: cur[k] for k in frozen if cur.get(k)}
    models_now = {
        h: str(v.get("model") or "")
        for h, v in (fleet.get("hosts") or {}).items()
        if isinstance(v, dict) and v.get("models")
    }
    # A host whose model has nothing left to do is free to swap at once: the
    # swap dwell guards against thrash, not against leaving a host idle (the
    # box OCRs three papers, then goes back to translating).
    idle = _idle_hosts(fleet, models_now, limits, rates, backlog, disabled, now)
    may_swap = {
        h
        for h in swappable
        if burst or h in idle or now - float(last_swap.get(h, 0)) >= cfg["swap_dwell_s"]
    }
    # Work NO permitted (host, model) can serve does not count: one queue the
    # limits shut out would make every plan "never" and freeze the balancer.
    deferred = _best_capacity(fleet, limits, rates, disabled, swappable, now)
    unservable = {q: w for q, w in queues.items() if w > 0 and not deferred.get(q)}
    queues = {q: w for q, w in queues.items() if deferred.get(q)}
    backlog = {q: w for q, w in backlog.items() if q in queues}
    opts, _ = options_for(fleet, models_now, limits, rates, disabled, now)
    sc = cfg["swap_cost_h"]
    cur_t = finish_hours(cur, opts, queues, deferred, sc, items, upstream=upstream)
    cur_ms = max(cur_t.values()) if cur_t else 0.0
    cur_b = finish_hours(cur, opts, backlog, deferred, sc, items, upstream=upstream)
    best, cands = best_plan(
        fleet,
        limits,
        rates,
        queues,
        disabled,
        fixed,
        may_swap,
        sc,
        now,
        deferred,
        items,
        backlog,
        upstream,
        seed=cur,
    )
    bopts, _ = options_for(fleet, best.models, limits, rates, disabled, now)
    best_b = finish_hours(
        best.lanes, bopts, backlog, deferred, sc, items, upstream=upstream
    )
    breaches = limit_breaches(observed, fleet, limits, disabled)
    gain = cur_ms - best.score_h
    need = (
        max(cfg["min_gain_h"], cfg["min_gain_frac"] * cur_ms)
        if math.isfinite(cur_ms)
        else 0.0
    )
    # act: adopt the best plan (or a loan change); hold: keep the running
    # lanes. `reason` explains it; the decision label is built from both last.
    act = True
    if breaches:
        reason = "current lanes break the limits (" + "; ".join(breaches) + ")"
    elif math.isinf(cur_ms) and math.isfinite(best.score_h):
        starved = [q for q, t in cur_t.items() if math.isinf(t)]
        reason = f"owed work with no lane ({', '.join(starved)})"
    elif math.isfinite(gain) and gain >= need and gain > 0:
        reason = f"projected makespan {cur_ms:.1f} h -> {best.makespan_h:.1f} h"
    else:
        act = False
        reason = (
            f"best plan gains {gain:.1f} h, under the bar {need:.1f} h"
            if math.isfinite(gain)
            else "no plan finishes the owed work"
        )
    # IDLE HOSTS TAKE WORK (operator, 2026-10-11). The makespan is often set by
    # a chain no idle host can shorten (tables -> packs on local muse), and a
    # host whose model had nothing owed then sat idle beside queued work it
    # could do: after OCR the box held paddle while 805 k chars waited for
    # its batched translate (backlog 11.1 h -> 8.9 h, total 45.8 h either
    # way). When no plan clears the bar, the plan that swaps ONLY idle hosts,
    # leaves the total makespan no worse, and clears the work owed now sooner
    # by the same bar (on the backlog makespan) is taken.
    # The credit is the swap's own: against the better of the running lanes
    # and the no-swap plan (whose rebalance may relieve the backlog without
    # any swap), and the host must then have owed work and lanes on it.
    if not act and idle and math.isfinite(cur_ms):

        def owed_ms(p: Plan) -> tuple[float, dict, list]:
            popts, _ = options_for(fleet, p.models, limits, rates, disabled, now)
            pb = finish_hours(
                p.lanes, popts, backlog, deferred, sc, items, upstream=upstream
            )
            return (max(pb.values()) if pb else 0.0), pb, popts

        cur_bms = max(cur_b.values()) if cur_b else 0.0
        stay = [p for p in cands if not p.swaps]
        base_bms = min([cur_bms] + [owed_ms(p)[0] for p in stay])
        need_b = max(cfg["min_gain_h"], cfg["min_gain_frac"] * base_bms)
        pick = None
        for p in cands:
            if not p.swaps or not set(p.swaps) <= idle:
                continue
            if p.makespan_h > cur_ms + 1e-6:
                continue
            pbms, pb, popts = owed_ms(p)
            working = {
                o.host
                for o in popts
                if p.lanes.get((o.drain, o.host))
                and any(backlog.get(q, 0) > 0 for q in o.queues)
            }
            if not set(p.swaps) <= working:
                continue
            if base_bms - pbms >= need_b and (pick is None or pbms < pick[1]):
                pick = (p, pbms, pb, popts)
        if pick:
            best, pbms, best_b, bopts = pick
            took = ", ".join(f"{h} -> {best.models[h]}" for h in best.swaps)
            act = True
            reason = (
                f"idle host takes work ({took}): work owed now "
                f"{base_bms:.1f} h -> {pbms:.1f} h, total {cur_ms:.1f} h -> "
                f"{best.makespan_h:.1f} h"
            )
    # Pairs whose lanes spun the window through while their drain is owed
    # work. Every observed lane spinning = the whole pair is stalled (lend
    # all but one); some = lend those. A queue with nothing owed is idle,
    # not stalled -- lend_idle_lanes already handles that.
    stalled: dict[tuple[str, str], int] = {}
    stall_note: dict[str, dict] = {}

    def ready(q: str) -> float:
        # Work a lane can take NOW. "packs" also counts accepted papers still
        # waiting on translation / figures / table triage, which no pack lane
        # may touch: a repack lane declining against those is correct, not
        # stalled (repack@box, 2026-10-14, 60 "owed" and none ready).
        w = float(backlog.get(q, 0.0))
        r = raw_queues.get(f"{q}_ready")
        return w if r is None else min(w, float(r))

    for k, (n_spin, n_obs) in (spinning or {}).items():
        # ...of the queues THIS pair can serve: a local curate lane is not owed
        # the reviews only a larger seat can take (they made it look stalled)
        owed = sum(ready(q) for q in pair_queues(opts, k))
        if n_spin <= 0 or owed <= 0:
            continue
        long_run = int(cur.get(k, 0) or 0)
        n = long_run - 1 if n_spin >= n_obs else min(n_spin, long_run - 1)
        stalled[k] = max(0, n)
        stall_note[f"{k[0]}@{k[1]}"] = {
            "spinning": n_spin, "observed": n_obs, "lanes": long_run, "owed": owed
        }  # fmt: skip
    lend_on = bool(cfg.get("lend", True)) and intake
    horizon_h = float(cfg.get("lend_horizon_s", cfg["dwell_s"])) / 3600.0

    def assigned(long_run: dict, popts: list[Option]) -> tuple[dict, list[Loan]]:
        keys = {(o.drain, o.host) for o in popts}
        keep = [x for x in carried if x.lender in keys and x.borrower in keys]
        lanes = apply_loans(long_run, keep)
        if not lend_on:
            return lanes, keep
        lanes, fresh = lend_idle_lanes(
            lanes, popts, backlog, horizon_h, frozen, stalled=stalled
        )
        return lanes, keep + fresh

    if act:
        lanes_now, loans_now = assigned(best.lanes, bopts)
        target = Plan(
            best.models, lanes_now, best.finish_h, best.makespan_h, best.swaps
        )
    else:
        # the long-run lanes stay; the loans still follow the work owed now
        lanes_now, loans_now = assigned(cur, opts)
        target = Plan(dict(models_now), lanes_now, cur_t, cur_ms)
    acts = actions_for(target, fleet, frozen)
    if acts and not act:
        act, reason = True, _loan_change(prior, loans_now, backlog)
    elif act and not acts:
        act, reason = False, "nothing to change (" + reason + ")"
    why = ("act: " if act else "hold: ") + reason
    if stall_note:
        lent = {
            f"{x.lender[0]}@{x.lender[1]}": x.n
            for x in loans_now
            if x.lender in stalled
        }
        for k, v in stall_note.items():
            v["lent"] = lent.get(k, 0)
        why += (
            " [stalled: "
            + ", ".join(
                f"{k} {v['spinning']}/{v['observed']} lanes declining with "
                f"{v['owed']:g} owed, {v['lent']} lent"
                for k, v in sorted(stall_note.items())
            )
            + "]"
        )
    if held:
        batch = {QUEUE_OF[d]: n for d, n in (cfg.get("min_batch") or {}).items()}
        why += (
            " [below batch: "
            + ", ".join(
                f"{q} {w:g}/{float(batch.get(q, 0)):g}" for q, w in sorted(held.items())
            )
            + "]"
        )
    return {
        "decision": why,
        "act": act,
        "actions": acts,
        "profile": cfg["profile"],
        "estimator": ESTIMATOR,
        "queues": queues,  # the total the plan works on
        "held_below_batch": held,  # owed but under its drain's min_batch
        "backlog": backlog,  # owed now
        "future": future,  # expected from papers not yet reviewed
        "ratios": {
            k: round(float(v), 4) for k, v in raw_queues.items() if k.startswith("r_")
        },
        "burst": list(burst or []),
        "current": {
            # what runs (loans included); the projection is the long-run lanes'
            "lanes": _keyed(observed),
            "lanes_long_run": _keyed(cur),
            "finish_h": _fin(cur_t),
            "makespan_h": _f(cur_ms),
            "makespan_backlog_h": _f(max(cur_b.values()) if cur_b else 0.0),
        },
        "best": {
            "models": best.models,
            "swaps": best.swaps,
            "lanes": _keyed(best.lanes),
            "finish_h": _fin(best.finish_h),
            "makespan_h": _f(best.makespan_h),
            "makespan_backlog_h": _f(max(best_b.values()) if best_b else 0.0),
        },
        "assigned": _keyed(target.lanes),  # what the fleet holds after the actions
        "loans": loans_state(loans_now),
        "held": sorted(f"{d}@{h}" for d, h in frozen),
        "unservable": unservable,
        "stalled": stall_note,
        "idle_hosts": sorted(idle),
        "candidates": [
            {
                "models": {h: m for h, m in p.models.items() if h in p.swaps},
                "makespan_h": _f(p.makespan_h),
            }
            for p in cands[:4]
        ],
    }


def _loan_change(before: list[Loan], after: list[Loan], backlog: dict) -> str:
    """What the loans did this cycle, for the decision line."""

    def agg(xs):
        out: dict = {}
        for x in xs:
            out[(x.lender, x.borrower)] = out.get((x.lender, x.borrower), 0) + x.n
        return out

    a, b = agg(before), agg(after)
    lent, back = [], []
    for k in sorted(set(a) | set(b)):
        d = b.get(k, 0) - a.get(k, 0)
        src, dst = k
        owed = sum(float(backlog.get(q, 0.0)) for q in QUEUES_OF.get(src[0], ()))
        unit = UNITS.get(QUEUE_OF.get(src[0], ""), "")
        if d > 0:
            lent.append(
                f"{src[0]}@{src[1]} -> {dst[0]}@{dst[1]} x{d} "
                f"({src[0]} owes {owed:,.0f} {unit} now)"
            )
        elif d < 0:
            back.append(f"{dst[0]}@{dst[1]} -> {src[0]}@{src[1]} x{-d}")
    parts = []
    if lent:
        parts.append("lend idle lanes to work owed now: " + "; ".join(lent))
    if back:
        parts.append("return lent lanes: " + "; ".join(back))
    return " | ".join(parts) or "loans follow the work owed now"


def _f(x: float):
    return None if math.isinf(x) else round(x, 2)


def _fin(t: dict) -> dict:
    return {q: _f(v) for q, v in t.items()}


def _keyed(lanes: dict) -> dict:
    return {f"{d}@{h}": n for (d, h), n in sorted(lanes.items())}


# ── the in-mission loop ────────────────────────────────────────────────


class Balancer:
    """Owned by the FleetSupervisor: one cycle every `period_s` while the
    fleet's balancer is enabled; rates fed from the pool's work samples."""

    def __init__(self, supervisor) -> None:
        self.sup = supervisor
        self.pool = supervisor.pool
        self.effects = supervisor.effects
        self._next = 0.0
        self._loaded = False
        self.rates = RateBook()
        self.last_change: dict[str, float] = {}
        self.last_swap: dict[str, float] = {}
        self._seen_lanes: dict[str, int] = {}
        self._seen_models: dict[str, str] = {}
        self._last_save = 0.0
        self._last_raw: dict = {}  # the previous cycle's queues (bursts)
        self.loans: list[dict] = []  # lanes lent to work owed now (decide)
        # pool activity snapshots for the stall check: [(at, lane_activity())]
        self._activity: list[tuple[float, dict]] = []

    def _root(self) -> str:
        return str(getattr(self.effects, "working_directory", "") or "")

    def _load(self) -> None:
        self._loaded = True
        try:
            with open(os.path.join(self._root(), BALANCER_STATE)) as fh:
                st = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return
        self.rates = RateBook(st.get("rates"))
        self.last_change = dict(st.get("last_change") or {})
        self.last_swap = dict(st.get("last_swap") or {})
        self.loans = list(st.get("loans") or [])

    def _save(self) -> None:
        self._last_save = time.time()
        st = {
            "rates": self.rates.state(),
            "last_change": self.last_change,
            "last_swap": self.last_swap,
            "loans": self.loans,
        }
        from agent.fsio import atomic_write_json

        try:
            atomic_write_json(os.path.join(self._root(), BALANCER_STATE), st, indent=1)
        except OSError:
            logger.exception("balancer: could not save its state")

    def _log(self, row: dict) -> None:
        try:
            with open(os.path.join(self._root(), BALANCER_LOG), "a") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
        except OSError:
            logger.exception("balancer: could not write its log")

    def ingest(self) -> int:
        """Feed the pool's finished rounds into the rate book."""
        from agent.scheduler.fleet import DRAIN_SPECS

        drain_of = {s.flow: d for d, s in DRAIN_SPECS.items()}
        take = getattr(self.pool, "take_work_samples", None)
        samples = take() if take is not None else []
        hosts = (getattr(self.effects, "_fleet", None) or {}).get("hosts") or {}
        for s in samples:
            d = drain_of.get(s.flow)
            if d not in QUEUE_OF:
                continue
            model = s.model or str((hosts.get(s.host) or {}).get("model") or "")
            if model:
                self.rates.add(d, model, s.units, s.seconds, s.at)
        return len(samples)

    def _note_outside_changes(self, fleet: dict, now: float) -> None:
        """A (drain, host) count or a host model that changed since the last
        cycle -- by the operator or by us -- starts its dwell now."""
        lanes = {
            f"{d}|{h}": int(n or 0)
            for d, per in (fleet.get("lanes") or {}).items()
            for h, n in (per or {}).items()
        }
        models = {
            h: str(v.get("model") or "")
            for h, v in (fleet.get("hosts") or {}).items()
            if isinstance(v, dict)
        }
        if self._seen_lanes:
            for k in set(lanes) | set(self._seen_lanes):
                if lanes.get(k, 0) != self._seen_lanes.get(k, 0):
                    self.last_change[k] = now
        if self._seen_models:
            for h, m in models.items():
                if self._seen_models.get(h) not in (None, m):
                    self.last_swap[h] = now
        self._seen_lanes, self._seen_models = lanes, models

    def _swappable(self, fleet: dict) -> set[str]:
        """Remote hosts the balancer may swap: catalogued, serving their
        declared model, not idled by the supervisor, not mid-swap."""
        from agent.scheduler.fleet import LOCAL, NETWORK

        idled = set(getattr(self.sup, "_idled", set()) or set())
        pending = set(getattr(self.effects, "_fleet_swaps", None) or set())
        return {
            h
            for h, v in (fleet.get("hosts") or {}).items()
            if h not in (LOCAL, NETWORK)
            and isinstance(v, dict)
            and v.get("models")
            and h not in idled
            and h not in pending
        }

    def _spinning(self, now: float) -> dict:
        """spinning_lanes between this cycle's pool activity and the newest
        snapshot at least STALL_WINDOW_S old -- {} until the pool has been
        watched that long, so a fresh start never reads as a stall."""
        from agent.scheduler.fleet import DRAIN_SPECS

        read = getattr(self.pool, "lane_activity", None)
        snap = read() if read is not None else {}
        self._activity.append((now, snap))
        old = [x for x in self._activity if now - x[0] >= STALL_WINDOW_S]
        if not old:
            return {}
        base_at, base = old[-1]
        self._activity = [x for x in self._activity if x[0] >= base_at]
        drain_of = {sp.flow: d for d, sp in DRAIN_SPECS.items()}
        return spinning_lanes(base, snap, drain_of)

    async def cycle(self, *, force: bool = False) -> Optional[dict]:
        if not self._loaded:
            self._load()
        fresh = self.ingest()
        fleet = getattr(self.effects, "_fleet", None) or {}
        self.rates.priors = fleet_priors(fleet)  # the live catalog's rates
        cfg = settings(fleet)
        now = time.time()
        self._note_outside_changes(fleet, now)
        if not cfg.get("enabled") and not force:
            if fresh and now - self._last_save > 300:  # keep learning rates
                self._save()
            return None
        if now < self._next and not force:
            return None
        self._next = now + float(cfg["period_s"])
        from agent.scheduler.fleet import disabled_lanes

        try:
            raw = await measure_queues(self.effects)  # its own _fleet: the local seat
        except Exception as e:  # noqa: BLE001 -- never act on queues it could not read
            logger.exception("balancer: queues unreadable -- holding")
            self._log({"at": now, "decision": f"hold: queues unreadable ({e})"[:200]})
            return None
        burst = bursts(self._last_raw, raw)
        self._last_raw = dict(raw)
        if burst:
            logger.info("⚖️  balancer: intake burst -- %s", "; ".join(burst))
        row = decide(
            fleet,
            raw,
            self.rates,
            disabled=disabled_lanes(),
            last_change=self.last_change,
            last_swap=self.last_swap,
            swappable=self._swappable(fleet),
            now=now,
            burst=burst,
            loans=self.loans,
            intake_open=intake_is_open(self._root()),
            spinning=self._spinning(now),
        )
        row["at"] = now
        if row.get("stalled"):
            logger.warning(
                "⚖️  balancer: lanes spinning against owed work -- %s",
                "; ".join(
                    f"{k}: {v['spinning']}/{v['observed']} lanes declined the last "
                    f"{STALL_WINDOW_S / 60:.0f} min with {v['owed']:g} owed, "
                    f"{v['lent']} lent"
                    for k, v in sorted(row["stalled"].items())
                ),
            )
        row["rates"] = {
            k: dict(
                zip(("rate", "source", "hours"), self.rates.rate(*k.split("|"), now))
            )
            for k in sorted(
                {f"{o}|{m}" for o, m in self.rates.priors} | set(self.rates.obs)
            )
        }
        row["raw_queues"] = raw
        acts = row["actions"]
        if cfg.get("enabled"):
            self.loans = list(row.get("loans") or [])
        if acts and cfg.get("enabled"):
            await self._act(acts, now)
            try:  # our own change is not an "outside" change next cycle
                after = apply_actions(fleet, acts)
                self._seen_lanes = {}
                self._note_outside_changes(after, now)
            except Exception:  # noqa: BLE001 -- the controller validates again
                logger.exception("balancer: could not pre-apply its own actions")
        self._log(row)
        self._save()
        logger.info(
            "⚖️  balancer [%s]: %s%s",
            cfg["profile"],
            row["decision"],
            f" -- {len(acts)} change(s)" if acts else "",
        )
        return row

    async def _act(self, acts: list[dict], now: float) -> None:
        from agent.scheduler.fleet import push_fleet

        for a in acts:
            if a["op"] == "set_model":
                self.last_swap[a["host"]] = now
            else:
                self.last_change[f"{a['drain']}|{a['host']}"] = now
            await push_fleet(self.effects, a)
        logger.info("⚖️  balancer: %s", "; ".join(_say(a) for a in acts))


def _say(a: dict) -> str:
    if a["op"] == "set_model":
        return f"swap {a['host']} -> {a['model']}"
    return f"{a['drain']}@{a['host']} = {a['n']}"


#: A queue BURSTS when it grows by at least this many units AND a quarter
#: since the last cycle: a manual intake batch (569 PDFs on 10-06), not drift.
BURST_MIN = {
    "ocr_papers": 20,
    "reviews": 20,
    # a few papers only a larger seat can review are worth lifting the swap
    # dwell for: nothing else will ever take them
    "reviews_big": 5,
    "packs": 20,
    "figures_all": 300,
    "tables": 100,
    "translate_chars": 1_000_000,
}


def bursts(prev: dict, raw: dict) -> list[str]:
    """Queues that jumped since the previous cycle ([] on the first)."""
    if not prev:
        return []
    out = []
    for k, floor in BURST_MIN.items():
        a, b = float(prev.get(k) or 0.0), float(raw.get(k) or 0.0)
        if b - a >= max(floor, 0.25 * a):
            out.append(f"{k} {a:,.0f} -> {b:,.0f}")
    return out


def last_row(root: str) -> Optional[dict]:
    """The balancer's latest logged cycle (projection or not), read from the
    end of the log; None when there is none or it does not decode."""
    try:
        with open(os.path.join(root, BALANCER_LOG), "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 200_000))
            row = json.loads(f.read().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return None
    return row if isinstance(row, dict) else None


def read_log(root: str, limit: int = 200) -> list[dict]:
    """The last `limit` balancer cycles that carry a projection."""
    try:
        with open(os.path.join(root, BALANCER_LOG)) as fh:
            lines = fh.readlines()[-limit * 2 :]
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and "current" in r and "at" in r:
            rows.append(r)
    return rows[-limit:]


def eta_report(
    rows: list[dict], now: Optional[float] = None, trend_h: float = 2.0
) -> dict:
    """The balancer's current estimate of the hours left (operator,
    2026-10-08): the latest cycle's projection for the lanes RUNNING (with
    expected intake, and the backlog alone), each queue's finish, the clock
    time it implies, and the trend -- how much the estimate fell per hour
    of wall clock over the last ~`trend_h` hours (1.0 = on pace; below 1 the
    finish is slipping: intake arrived or the rates were optimistic)."""
    now = time.time() if now is None else now
    if not rows:
        return {"error": "no balancer cycle with a projection yet"}
    last = rows[-1]
    cur = last.get("current") or {}
    hours = cur.get("makespan_h")
    finish = cur.get("finish_h") or {}
    queues = last.get("queues") or {}
    age_h = max(0.0, (now - float(last["at"])) / 3600.0)
    left = None if hours is None else max(0.0, float(hours) - age_h)
    out = {
        "profile": last.get("profile"),
        "estimated_at": float(last["at"]),
        "age_h": round(age_h, 2),
        "hours_at_estimate": hours,
        "hours_left": None if left is None else round(left, 2),
        "hours_left_backlog_only": (
            None
            if cur.get("makespan_backlog_h") is None
            else round(max(0.0, float(cur["makespan_backlog_h"]) - age_h), 2)
        ),
        "finish_at": None if hours is None else float(last["at"]) + float(hours) * 3600,
        "bottleneck": (
            max((q for q in finish if finish[q] is not None), key=lambda q: finish[q])
            if any(v is not None for v in finish.values())
            else None
        ),
        "queues": {
            q: {
                "left": queues.get(q),
                "unit": UNITS.get(q, ""),
                "finish_h": finish.get(q),
                "from_intake": (last.get("future") or {}).get(q, 0.0),
            }
            for q in queues
        },
        "best_plan_h": (last.get("best") or {}).get("makespan_h"),
        "loans": list(last.get("loans") or []),
        "decision": last.get("decision"),
        "never": sorted(q for q, v in finish.items() if v is None and queues.get(q)),
    }
    # TREND: the cycle nearest trend_h before the latest one (>= 40 min back),
    # LIKE FOR LIKE -- the same profile, from the same estimator (one that
    # reports the backlog-only projection, i.e. intake accounting): estimates
    # from before a change of logic would read as progress or slippage.
    older = [
        r
        for r in rows[:-1]
        if float(last["at"]) - float(r["at"]) >= 2400
        and r.get("profile") == last.get("profile")
        and r.get("estimator") == last.get("estimator")
        and "makespan_backlog_h" in (r.get("current") or {})
    ]
    if older and hours is not None:
        ref = min(
            older,
            key=lambda r: abs(float(last["at"]) - float(r["at"]) - trend_h * 3600),
        )
        then = (ref.get("current") or {}).get("makespan_h")
        span = (float(last["at"]) - float(ref["at"])) / 3600.0
        if then is not None and span > 0:
            out["trend"] = {
                "over_h": round(span, 2),
                "estimate_then_h": then,
                "fell_h": round(float(then) - float(hours), 2),
                "pace": round((float(then) - float(hours)) / span, 2),
            }
    return out


def format_eta(rep: dict) -> list[str]:
    """Terminal lines for eta_report."""
    if rep.get("error"):
        return [rep["error"]]
    lines = []
    left = rep.get("hours_left")
    if left is None:
        lines.append(
            "Hours left: NEVER on the lanes running now -- owed work has no lane "
            f"({', '.join(rep.get('never') or [])}); the balancer acts on it."
        )
    else:
        fin = datetime_strs(rep["finish_at"])
        lines.append(f"Hours left: {left:.1f} h  (finishing ~{fin})")
        b = rep.get("hours_left_backlog_only")
        if b is not None and abs(b - left) >= 0.05:
            lines.append(
                f"  backlog alone: {b:.1f} h; the rest is work expected from intake"
            )
    lines.append(
        f"  estimated {rep['age_h']:.1f} h ago by the {rep.get('profile')} balancer"
        f" (cycle: {str(rep.get('decision'))[:70]})"
    )
    bn = rep.get("bottleneck")
    for q, v in sorted(
        (rep.get("queues") or {}).items(), key=lambda kv: -(kv[1].get("finish_h") or 0)
    ):
        if not v.get("left"):
            continue
        fh = v.get("finish_h")
        intake = (
            f", {v['from_intake']:,.0f} from intake" if v.get("from_intake") else ""
        )
        lines.append(
            f"  {q:10} {v['left']:>12,.0f} {v['unit']:13} "
            f"{'never' if fh is None else f'{fh:5.1f} h'}{intake}"
            + ("   <- bottleneck" if q == bn else "")
        )
    for x in rep.get("loans") or []:
        lines.append(
            f"  lent: {x['lender']} -> {x['borrower']} x{x['n']} "
            "(its queue's work is predicted, not owed yet)"
        )
    t = rep.get("trend")
    if t:
        verdict = (
            "on pace"
            if 0.8 <= t["pace"] <= 1.25
            else (
                "ahead of the clock"
                if t["pace"] > 1.25
                else "slipping (intake or optimistic rates)"
            )
        )
        lines.append(
            f"  trend: the estimate fell {t['fell_h']:.1f} h over the last "
            f"{t['over_h']:.1f} h of clock -- pace {t['pace']:.2f}, {verdict}"
        )
    best = rep.get("best_plan_h")
    if best is not None and rep.get("hours_at_estimate") is not None:
        if best < rep["hours_at_estimate"] - 0.05:
            lines.append(
                f"  the best plan would take {best:.1f} h (held: under the change bar)"
            )
    return lines


def datetime_strs(ts: float) -> str:
    import datetime as _dt

    utc = _dt.datetime.fromtimestamp(ts, _dt.timezone.utc)
    local = utc.astimezone()
    return f"{utc:%a %H:%MZ} / {local:%H:%M %Z}"


def explain(
    fleet: dict,
    raw: dict,
    rates: RateBook,
    *,
    disabled: set[str] = frozenset(),
    profile: str = "",
    simulate_ocr: int = 0,
    intake: bool = True,
    loans=None,
) -> dict:
    """An offline decision for `tools/fleet.py balance` (no dwell, every
    catalogued remote host swappable). `simulate_ocr` lands that many PDFs
    in the OCR queue first (an intake batch); `intake=False` plans as the
    balancer did before intake accounting (backlog only, no stage order)."""
    f = copy.deepcopy(fleet)
    raw = dict(raw)
    if simulate_ocr:
        raw["ocr_papers"] = float(raw.get("ocr_papers") or 0.0) + simulate_ocr
        raw["ocr_pages"] = (
            float(raw.get("ocr_pages") or 0.0) + simulate_ocr * SIM_PAGES_PER_PAPER
        )
    if profile:
        f.setdefault("balancer", {})["profile"] = profile
    from agent.scheduler.fleet import LOCAL, NETWORK

    swappable = {
        h
        for h, v in (f.get("hosts") or {}).items()
        if h not in (LOCAL, NETWORK) and isinstance(v, dict) and v.get("models")
    }
    return decide(
        f,
        raw,
        rates,
        disabled=set(disabled),
        last_change={},
        last_swap={},
        swappable=swappable,
        intake=intake,
        loans=loans,
    )


__all__ = [
    "BALANCED",
    "Balancer",
    "PROFILES",
    "QUEUE_OF",
    "QUEUES_OF",
    "RateBook",
    "fleet_priors",
    "lend_idle_lanes",
    "allocate",
    "best_plan",
    "current_lanes",
    "decide",
    "explain",
    "finish_hours",
    "limit_breaches",
    "measure_queues",
    "options_for",
    "settings",
    "validate_balancer",
]
