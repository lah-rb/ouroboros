#!/usr/bin/env python3
"""The mission's fleet block: preview, derive, write, balance.

The fleet (agent/scheduler/fleet.py) assigns any drain to any inference host,
and a mission runs only the lanes its fleet block (config.fleet) assigns:

    python tools/fleet.py plan                 # the lanes the mission would start
    python tools/fleet.py derive               # a block for a mission that has none
    python tools/fleet.py write --union        # write that derived block (mission STOPPED)
    python tools/fleet.py write --file F.json  # write an edited fleet (mission STOPPED)
    python tools/fleet.py balance [--profile P] [--json]
                                               # what the makespan balancer would do now
                                               # (queues, rates, lanes now vs best plan)

`derive` builds the block from the mission's llmvp_domains (agent/scheduler/
fleet.py derive_fleet, at fixed lane counts; lanes this shell's
OUROBOROS_DISABLE_LANES names are left out) and the hosts' models as loaded
now. A transition only records the loaded models
(transition_3060.sync_fleet_models).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import tools.transition_3060 as T  # noqa: E402
from agent.fsio import atomic_write_json  # noqa: E402
from agent.paths import DEFAULT_LLMVP_ENDPOINT  # noqa: E402
from agent.persistence.manager import mission_path  # noqa: E402
from agent.scheduler import fleet as F  # noqa: E402


def load(workdir: str) -> dict:
    with open(mission_path(workdir), encoding="utf-8") as fh:
        return json.load(fh)


def host_endpoint(workdir: str, host: str, default: str = "") -> str:
    """The GraphQL endpoint the mission's fleet block gives `host`
    (config.fleet.hosts.<host>.endpoint), else `default`."""
    try:
        hosts = ((load(workdir).get("config") or {}).get("fleet") or {}).get("hosts")
    except (OSError, ValueError):
        return default
    return str(((hosts or {}).get(host) or {}).get("endpoint") or default)


def live_models(workdir: str) -> dict:
    """{host: the model it has loaded now, or None if it does not answer}."""
    out = {}
    for host, default in (("mac", T.MAC), ("box", T.BOX)):
        try:
            out[host] = T.box_active(host_endpoint(workdir, host, default))
        except Exception:  # noqa: BLE001
            out[host] = None
    return out


def derived_fleet(domains: dict, models: dict) -> dict:
    """A fleet block for a mission that has none: derive_fleet over the
    mission's llmvp_domains (this shell's disabled lanes left out), with each
    host's model as loaded now."""
    fleet = F.derive_fleet(dict(os.environ), domains)
    for host, model in models.items():
        if model and host in fleet["hosts"]:
            fleet["hosts"][host]["model"] = model
    return fleet


def edit_mission_config(workdir: str, mutate) -> str | None:
    """Edit mission.json while the mission is STOPPED.

    `mutate(m)` changes the loaded document in place and returns what it did,
    or None to leave the file as it is. Refuses while the mission runs; keeps a
    .bak-<stamp> copy and replaces the file atomically. Returns the
    description with the backup's name, or None when nothing was written.
    """
    if T.loop_pids():
        raise SystemExit("the mission is running; stop it before editing mission.json")
    path = mission_path(workdir)
    m = load(workdir)
    what = mutate(m)
    if what is None:
        return None
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    shutil.copy2(path, f"{path}.bak-{stamp}")
    atomic_write_json(path, m, indent=1, ensure_ascii=False)
    return f"{what}; backup {os.path.basename(path)}.bak-{stamp}"


def _write(workdir: str, fleet: dict) -> None:
    errs = F.validate(fleet)
    if errs:
        raise SystemExit("invalid fleet: " + "; ".join(errs))

    def mutate(m: dict) -> str:
        m.setdefault("config", {})["fleet"] = fleet
        return "wrote config.fleet"

    print(edit_mission_config(workdir, mutate))


def balance(
    workdir: str,
    fleet: dict,
    profile: str,
    as_json: bool,
    simulate: int = 0,
    intake: bool = True,
) -> int:
    """Print the balancer's decision for the mission as it stands: queues
    measured now (plus `simulate` PDFs landed in the OCR queue), rates from
    its state file (priors where unmeasured), no dwell, every catalogued
    remote host swappable. `intake=False` plans as before intake accounting.
    Writes nothing."""
    import asyncio

    from agent.effects.local import LocalEffects
    from agent.scheduler.balancer import (
        BALANCER_STATE,
        QUEUE_OF,
        UNITS,
        RateBook,
        explain,
        fleet_priors,
        measure_queues,
    )

    if not fleet:
        print("no fleet block: nothing to balance")
        return 1
    try:
        with open(os.path.join(workdir, BALANCER_STATE)) as fh:
            state = json.load(fh)
        rates = RateBook(state.get("rates"), fleet_priors(fleet))
    except (OSError, ValueError):
        state, rates = {}, RateBook(priors=fleet_priors(fleet))
    raw = asyncio.run(measure_queues(LocalEffects(workdir), fleet))
    row = explain(
        fleet,
        raw,
        rates,
        disabled=F.disabled_lanes(),
        profile=profile,
        simulate_ocr=simulate,
        intake=intake,
        loans=state.get("loans"),
    )
    if as_json:
        print(json.dumps(row, indent=1, default=str))
        return 0
    tag = (f"   [simulated intake: {simulate} PDFs]" if simulate else "") + (
        "" if intake else "   [intake accounting OFF]"
    )
    print(f"profile {row['profile']}: {row['decision']}{tag}")
    r = row.get("ratios") or {}
    if r and intake:
        print(
            f"  per paper: accept {r.get('r_p_acc', 0):.0%}, "
            f"{r.get('r_figs_per_new', 0):.1f} figures per new paper, "
            f"{r.get('r_tables_per_acc', 0):.1f} tables per accept, "
            f"{r.get('r_p_ling', 0):.0%} of accepts translate "
            f"({r.get('r_chars_per_ling', 0) / 1e3:.0f} kB each)"
        )
    fut = row.get("future") or {}
    for q, w in row["queues"].items():
        cur, best = row["current"]["finish_h"].get(q), row["best"]["finish_h"].get(q)
        extra = f"  ({fut[q]:,.0f} expected from intake)" if fut.get(q) else ""
        print(
            f"  {q:10} {w:>12,.0f} {UNITS[q]:13} now "
            f"{cur if cur is not None else 'never':>7} h   best "
            f"{best if best is not None else 'never':>7} h{extra}"
        )
    cur = row["current"]
    print(
        f"  lanes now:  {cur['lanes']}  -> {cur['makespan_h']} h"
        f" (backlog only {cur.get('makespan_backlog_h')} h)"
    )
    if cur.get("lanes_long_run") and cur["lanes_long_run"] != cur["lanes"]:
        print(f"  long run:   {cur['lanes_long_run']}  (loans back at their lenders)")
    best = row["best"]
    swaps = ", ".join(f"{h}->{best['models'][h]}" for h in best["swaps"])
    print(
        f"  best plan:  {best['lanes']}  -> {best['makespan_h']} h"
        f" (backlog only {best.get('makespan_backlog_h')} h)"
        + (f"  (swap {swaps})" if swaps else "")
    )
    for x in row.get("loans") or []:
        print(f"  lent:       {x['lender']} -> {x['borrower']} x{x['n']}")
    for act in row["actions"]:
        print("  would:", act)
    if row.get("unservable"):
        print("  unservable (no permitted host):", row["unservable"])
    print("  rates (units per busy lane-hour):")
    for d in sorted(QUEUE_OF):
        models = {mm for (dd, mm) in rates.priors if dd == d} | {
            k.split("|")[1] for k in rates.obs if k.startswith(d + "|")
        }
        for m in sorted(models):
            rr, src, h = rates.rate(d, m)
            print(f"    {d:13} {m:26} {rr:>12,.1f}  ({src}, {h} h measured)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workdir", default=T.WORKDIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("derive")
    w = sub.add_parser("write")
    g = w.add_mutually_exclusive_group(required=True)
    g.add_argument("--union", action="store_true", help="the block `derive` prints")
    g.add_argument("--file")
    b = sub.add_parser("balance")
    b.add_argument("--profile", default="", help="override the fleet's profile")
    b.add_argument("--json", action="store_true", help="the whole decision row")
    b.add_argument("--block", help="preview a balancer block (JSON) over the fleet's")
    b.add_argument(
        "--simulate-intake",
        type=int,
        default=0,
        metavar="N",
        help="land N PDFs in the OCR queue first (an intake batch)",
    )
    b.add_argument(
        "--no-intake",
        action="store_true",
        help="plan as before intake accounting (backlog only, no stage order)",
    )
    a = ap.parse_args()

    m = load(a.workdir)
    cfg = m.get("config") or {}
    domains = cfg.get("llmvp_domains") or {}
    endpoint = cfg.get("llmvp_endpoint") or DEFAULT_LLMVP_ENDPOINT
    if a.cmd == "plan":
        fleet = cfg.get("fleet") or {}
        if not fleet:
            print(F.NO_FLEET_MESSAGE)
            return 1
        plan = F.desired_lanes(fleet, local_endpoint=endpoint)
        for ln in plan.lanes:
            print(
                f"{ln.name:18} {ln.flow:20} host={ln.host:8} res={ln.resource:12} domain={ln.domain or '-'}"
            )
        print("caps:", json.dumps(plan.caps))
        print("routes:", json.dumps(plan.routes, indent=1))
        for warn in plan.warnings:
            print("warning:", warn)
        return 0
    if a.cmd == "balance":
        fleet = cfg.get("fleet") or {}
        if a.block:
            with open(a.block, encoding="utf-8") as fh:
                fleet, _ = F.apply_patch(
                    fleet, {"op": "balancer", "set": json.load(fh)}
                )
        return balance(
            a.workdir, fleet, a.profile, a.json, a.simulate_intake, not a.no_intake
        )
    if a.cmd == "derive":
        fleet = derived_fleet(domains, live_models(a.workdir))
        print(json.dumps(fleet, indent=1, ensure_ascii=False))
        return 0
    if a.cmd == "write":
        if a.union:
            fleet = derived_fleet(domains, live_models(a.workdir))
        else:
            with open(a.file, encoding="utf-8") as fh:
                fleet = json.load(fh)
        _write(a.workdir, fleet)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
