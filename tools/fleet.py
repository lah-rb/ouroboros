#!/usr/bin/env python3
"""The mission's fleet block: preview, derive, diff, write, remove.

The fleet (agent/scheduler/fleet.py) assigns any drain to any inference host.
This tool moves a mission between the legacy lane builders and fleet mode
without a lane changing under it:

    python tools/fleet.py plan                 # the lanes the mission would start
    python tools/fleet.py derive --union       # the full intent, every profile x Mac role
    python tools/fleet.py diff                 # legacy vs fleet lanes now (exit 1 on a delta)
    python tools/fleet.py write --union        # switch to fleet mode (mission STOPPED)
    python tools/fleet.py write --file F.json  # write an edited fleet (mission STOPPED)
    python tools/fleet.py remove               # back to the legacy builders (STOPPED)
    python tools/fleet.py balance [--profile P] [--json]
                                               # what the makespan balancer would do now
                                               # (queues, rates, lanes now vs best plan)

THE UNION. Legacy roles came from env knobs that changed with each host's
loaded model (transition_3060 PROFILES, mac_role_env). A fleet holds the
INTENT for every model at once -- ocr x2, repack x1 and translate x1 on the
box; curate, translate and table triage on the Mac -- and the host's loaded
model decides which run (its catalog `drains`). `derive --union` takes the
largest count each (drain, host) gets in any profile and Mac role, with the
hosts' models as loaded now; `diff` then checks that against the legacy set.
A transition in fleet mode only records the loaded models (sync_fleet_models).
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
from agent.scheduler import fleet as F  # noqa: E402

MAC_ROLES = (
    "qwen3-next-80b-a3-batched",
    "qwen3-next-80b-a3",
    "muse-glimmer-30b-mac",
    None,
)


def mission_path(workdir: str) -> str:
    return os.path.join(workdir, ".agent", "mission.json")


def load(workdir: str) -> dict:
    with open(mission_path(workdir), encoding="utf-8") as fh:
        return json.load(fh)


def start_env(profile: str, mac_model: str | None) -> dict:
    """The env transition_3060.start_mission would start the mission with."""
    env = {
        **os.environ,
        **T.COMMON_ENV,
        **T.PROFILES[profile]["env"],
        **T.mac_role_env_for(mac_model),
    }
    for k in ("OUROBOROS_DISABLE_LANES", "OUROBOROS_OCR_LANES"):
        if k not in T.PROFILES[profile]["env"]:
            env.pop(k, None)
    off = {x for x in env.get("OUROBOROS_DISABLE_LANES", "").split(",") if x}
    env["OUROBOROS_DISABLE_LANES"] = ",".join(sorted(off | set(T.STANDING_OFF)))
    return env


def role_domains(domains: dict, mac_model: str | None) -> dict:
    """llmvp_domains as a transition leaves them for this Mac role."""
    d = {k: dict(v) for k, v in (domains or {}).items()}
    if mac_model and "curate_remote" in d:
        d["curate_remote"]["model"] = mac_model
        d["curate_remote"]["seat_tokens"] = (
            T.MAC_REVIEW_SEAT if mac_model == T.MAC_REVIEW_MODEL else T.MAC_MUSE_SEAT
        )
    return d


def live_models() -> dict:
    out = {}
    for host, ep in (("mac", T.MAC), ("box", T.BOX)):
        try:
            out[host] = T.box_active(ep)
        except Exception:  # noqa: BLE001
            out[host] = None
    return out


def union_fleet(domains: dict, models: dict) -> dict:
    """Every (drain, host) at the largest count any profile x Mac role gives
    it; hosts carry the catalog (policy drains) and the models loaded now."""
    lanes: dict[str, dict[str, int]] = {}
    hosts: dict = {}
    for profile in T.PROFILES:
        for mac in MAC_ROLES:
            env = start_env(profile, mac)
            f = F.derive_fleet(env, role_domains(domains, mac))
            for drain, per in f["lanes"].items():
                for host, n in per.items():
                    lanes.setdefault(drain, {})[host] = max(
                        n, lanes.get(drain, {}).get(host, 0)
                    )
            for name, h in f["hosts"].items():
                if name not in hosts:
                    hosts[name] = h
                else:  # merge catalogs (derive may have widened a model's drains)
                    for m, spec in (h.get("models") or {}).items():
                        cur = (
                            hosts[name]
                            .setdefault("models", {})
                            .setdefault(m, dict(spec))
                        )
                        cur["drains"] = sorted(
                            set(cur.get("drains") or []) | set(spec.get("drains") or [])
                        )
    for host, model in models.items():
        if model and host in hosts:
            hosts[host]["model"] = model
    return {"hosts": hosts, "lanes": lanes}


def _lanes_now(profile: str, domains: dict, mac_model: str | None):
    from agent.scheduler.worker_pool import lanes_for_scraper

    env = start_env(profile, mac_model)
    saved = {k: v for k, v in os.environ.items() if k.startswith("OUROBOROS_")}
    for k in saved:
        del os.environ[k]
    os.environ.update({k: v for k, v in env.items() if k.startswith("OUROBOROS_")})
    try:
        return lanes_for_scraper(role_domains(domains, mac_model))
    finally:
        for k in [k for k in os.environ if k.startswith("OUROBOROS_")]:
            del os.environ[k]
        os.environ.update(saved)


def _shape(ln) -> tuple:
    return (
        ln.name,
        ln.flow,
        ln.est_kv,
        ln.seats,
        ln.dynamic_kv,
        ln.idle_backoff_s,
        ln.domain,
    )


def diff(
    fleet: dict, profile: str, domains: dict, mac_model: str | None, endpoint: str
) -> list[str]:
    legacy = _lanes_now(profile, domains, mac_model)
    plan = F.desired_lanes(fleet, local_endpoint=endpoint)
    off = {
        x
        for x in start_env(profile, mac_model)
        .get("OUROBOROS_DISABLE_LANES", "")
        .split(",")
        if x
    }
    fl = [
        ln
        for ln in plan.lanes
        if ln.name not in off and not ("ocr" in off and ln.flow == "ocr_drain")
    ]
    a, b = set(map(_shape, legacy)), set(map(_shape, fl))
    return [f"- legacy only: {x}" for x in sorted(a - b)] + [
        f"+ fleet only:  {x}" for x in sorted(b - a)
    ]


def _write(workdir: str, fleet: dict | None) -> None:
    if T.loop_pids():
        raise SystemExit("the mission is running; stop it before editing mission.json")
    path = mission_path(workdir)
    m = load(workdir)
    cfg = m.setdefault("config", {})
    if fleet is None:
        cfg.pop("fleet", None)
    else:
        errs = F.validate(fleet)
        if errs:
            raise SystemExit("invalid fleet: " + "; ".join(errs))
        cfg["fleet"] = fleet
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    shutil.copy2(path, f"{path}.bak-{stamp}")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(m, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    print(
        f"{'removed' if fleet is None else 'wrote'} config.fleet; backup {os.path.basename(path)}.bak-{stamp}"
    )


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
        measure_queues,
    )
    from agent.scheduler.worker_pool import _disabled_lanes

    if not fleet:
        print("no fleet block: nothing to balance")
        return 1
    try:
        with open(os.path.join(workdir, BALANCER_STATE)) as fh:
            state = json.load(fh)
        rates = RateBook(state.get("rates"))
    except (OSError, ValueError):
        state, rates = {}, RateBook()
    raw = asyncio.run(measure_queues(LocalEffects(workdir), fleet))
    row = explain(
        fleet,
        raw,
        rates,
        disabled=set(_disabled_lanes()),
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
    d = sub.add_parser("derive")
    d.add_argument("--union", action="store_true")
    d.add_argument("--profile", default="repack", choices=sorted(T.PROFILES))
    df = sub.add_parser("diff")
    df.add_argument("--profile", default="repack", choices=sorted(T.PROFILES))
    w = sub.add_parser("write")
    g = w.add_mutually_exclusive_group(required=True)
    g.add_argument("--union", action="store_true")
    g.add_argument("--file")
    sub.add_parser("remove")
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
    endpoint = cfg.get("llmvp_endpoint") or "http://localhost:8008/graphql"
    if a.cmd == "plan":
        fleet = cfg.get("fleet") or {}
        if not fleet:
            print("no fleet block: the legacy builders decide the lanes")
            return 0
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
    models = live_models()
    if a.cmd == "derive":
        fleet = (
            union_fleet(domains, models)
            if a.union
            else F.derive_fleet(
                start_env(a.profile, models.get("mac")),
                role_domains(domains, models.get("mac")),
            )
        )
        print(json.dumps(fleet, indent=1, ensure_ascii=False))
        return 0
    if a.cmd == "diff":
        fleet = cfg.get("fleet") or union_fleet(domains, models)
        delta = diff(fleet, a.profile, domains, models.get("mac"), endpoint)
        src = "mission fleet" if cfg.get("fleet") else "derived union"
        print(f"legacy ({a.profile}, mac={models.get('mac')}) vs {src}: "
              + ("NO lane delta" if not delta else f"{len(delta)} differences"))  # fmt: skip
        for line in delta:
            print(line)
        return 1 if delta else 0
    if a.cmd == "write":
        if a.union:
            fleet = union_fleet(domains, models)
        else:
            with open(a.file, encoding="utf-8") as fh:
                fleet = json.load(fh)
        _write(a.workdir, fleet)
        return 0
    if a.cmd == "remove":
        _write(a.workdir, None)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
