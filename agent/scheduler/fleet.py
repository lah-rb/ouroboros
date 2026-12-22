"""The fleet: which drains run on which inference hosts (symmetric lanes P2).

WHY. Until 2026-10-08 every (drain, host) pair was hand-built: a lane builder
per remote family, a hard-coded llmvp_domains key per builder, an env knob per
count, and the host roles themselves living outside the agent
(tools/transition_3060.py: COMMON_ENV, PROFILES, mac_role_env). Eleven pairs
existed; figure reading could not run off this machine at all. The operator
asked for local and remote lane handling to be merged "so that any task we
make can be assigned the same way in either direction".

THE MODEL. `mission.config.fleet` is the single source of truth:

    hosts:  {name: {endpoint, admission, model, layout_endpoint, models: {
               model_name: {seat_tokens, seats, pools | streams, drains, secondary,
                            rates: {drain: units per busy lane-hour}}}}}
    lanes:  {drain: {host: count}}
    roles:  {role: {model, host, ...}}   (agent/roles.py: the non-lane work)
    balancer: {...}                     (agent/scheduler/balancer.py)

A model's `rates` are the balancer's starting estimate for each drain it
serves (its prior, before the pool has measured the pair).

A lane exists when it is ASSIGNED and the host's current model lists the drain
(`drains` is operator policy as well as capability -- it replaces
mac_role_env). The local host's endpoint is the mission's llmvp_endpoint; a
`network` host carries the lanes bound by network I/O, paced per remote host
by the shared politeness state rather than a seat: recover and biblio make no
inference call, and the flat scraper's intake lanes (discover, catalog) make
only short unadmitted text turns (query refinement, tagging) on the local
model. Each network lane is its own unit:
the cap is the lane count, never a shared single seat.

A mission without a `fleet` block runs no lanes: lanes_for_mission refuses it
and names what to add (`tools/fleet.py write`, which derives a block from the
mission's llmvp_domains with derive_fleet). Older pairs
keep their lane names and route keys (LEGACY), so logs,
OUROBOROS_DISABLE_LANES and every domain-keyed reader (ocr_route requires the
literal "ocr") see the same lanes; other pairs are named `{drain}_{host}{i}` on
the route key `{host}`. A remote host's lanes run unadmitted (admission
"none") unless its `admission` is liveness or full (P3).

A drain's lane SHAPE (its pool, backoffs, KV estimate, seats, whether it is
intake) is a property of its flow, declared in the drain flow's CUE `lane`
block; DRAIN_SPECS is built from the compiled flows.

Standard library, the Lane type, agent.flow_facts (the stdlib reader of the
compiled flows) and agent.roles only.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Mapping, Optional

from agent import flow_facts, roles
from agent.knobs import knob
from agent.scheduler.worker_pool import Lane

logger = logging.getLogger(__name__)

LOCAL = "local"
NETWORK = "network"
ADMISSION = ("none", "liveness", "full")
MAX_LANES = 8


#: Curate's minimum viable unit: the smallest document worth curating plus the
#: non-document cost of ONE curate turn. Their sum is the curate_drain flow's
#: lane est_kv (flows/scraper_v3/curate_drain.cue; tests/test_fleet.py checks
#: the two agree). The review and pack turns are SEQUENTIAL and stateless, so the peak is
#: one of them: the pack answer (8,192 -- the engine charges max_tokens at
#: admission, not what is generated), the pack prompt with its key-registry
#: block, and the tokenizer margin the client cannot measure.
CURATE_MIN_DOC_TOKENS = 4_000
CURATE_TURN_OVERHEAD_TOKENS = 14_000


@dataclass(frozen=True)
class DrainSpec:
    """One drain's lane shape (its flow's CUE `lane` block)."""

    flow: str
    pool: str  # text | vision | ocr | network
    local_resource: str = ""  # "" = no local lane
    local_backoff: float = 20.0
    remote_backoff: float = 60.0
    est_kv: int = 0  # local lanes only; remote lanes are admitted elsewhere
    seats: int = 0
    dynamic_kv: bool = False
    intake: bool = False  # brings new papers in; agent/intake_control.py steers it


#: (drain, host) pairs whose lane-name prefix and route key predate the
#: generic `{drain}_{host}{i}` naming; logs, OUROBOROS_DISABLE_LANES and the
#: domain-keyed readers know them by these names.
LEGACY: dict[tuple[str, str], tuple[str, str]] = {
    ("curate", "mac"): ("curate_r", "curate_remote"),
    ("translate", "mac"): ("translate_r", "curate_remote"),
    ("table_triage", "mac"): ("table_triage_r", "table_triage_remote"),
    ("repack", "box"): ("repack_r", "repack_remote"),
    ("translate", "box"): ("translate_b", "translate_3060"),
    ("ocr", "box"): ("ocr", "ocr"),
}

#: The resource each local pool's lanes are admitted on, and the pool's lane
#: cap when the local model's catalog entry names none. A cap is a
#: lane-admission ceiling, not a seat count: the engine's own admission is the
#: correctness backstop, and over-subscription (nine text lanes on fewer seats)
#: lets whichever drain has work win a seat. vision tracks the server's
#: vision_batched_max_streams; paddle serves one page batch at a time.
LOCAL_POOL_RESOURCE = {"text": "text_seat", "vision": "vision_ctx", "ocr": "paddle",
                       "network": "network"}  # fmt: skip
LOCAL_POOL_DEFAULT_CAP = {"text": 9, "vision": 8, "ocr": 1, "network": 1}


def _drain_specs() -> dict[str, DrainSpec]:
    """{drain: DrainSpec} from every compiled flow that declares a `lane`, in
    compiled order (the order the pool starts lanes in). A local lane is
    admitted on its pool's resource. A checkout whose compiled.json cannot be
    read gets no drains (every fleet block then names unknown drains)."""
    try:
        lanes = flow_facts.drain_lanes()
    except flow_facts.FlowFactsError as e:
        logger.warning("drain lanes unavailable: %s", e)
        return {}
    return {
        drain: DrainSpec(
            flow=flow,
            pool=lane["pool"],
            local_resource=LOCAL_POOL_RESOURCE[lane["pool"]],
            local_backoff=float(lane["local_backoff_s"]),
            remote_backoff=float(lane["remote_backoff_s"]),
            est_kv=int(lane["est_kv"]),
            seats=int(lane["seats"]),
            dynamic_kv=bool(lane["dynamic_kv"]),
            intake=bool(lane["intake"]),
        )
        for drain, (flow, lane) in lanes.items()
    }


DRAIN_SPECS: dict[str, DrainSpec] = _drain_specs()
#: The lanes that bring new papers into the databank (discovery, cataloguing,
#: recovery, citation mining); agent/intake_control.py steers their counts.
INTAKE_LANES: tuple[str, ...] = tuple(d for d, s in DRAIN_SPECS.items() if s.intake)


def local_default_caps() -> dict[str, int]:
    """{resource: cap} for the local pools (the worker pool's default caps)."""
    return {LOCAL_POOL_RESOURCE[p]: n for p, n in LOCAL_POOL_DEFAULT_CAP.items()}


def disabled_lanes(env: Optional[Mapping[str, str]] = None) -> set[str]:
    """Lane names switched off on this station: OUROBOROS_DISABLE_LANES (a
    machine knob, agent/knobs.py; `env` stands in for os.environ), a
    comma-separated list (e.g. "ocr"). Empty means every lane runs. It is the
    operator's emergency switch, honoured in fleet mode too (e.g. keep paddle
    off a GPU a layer-split model needs)."""
    raw = knob("OUROBOROS_DISABLE_LANES", env=env)
    return {s.strip() for s in raw.split(",") if s.strip()}


def lane_disabled(name: str, flow: str, off: set[str]) -> bool:
    """Is this lane switched off? "ocr" names the whole OCR family: every
    ocr_drain lane, so no second lane keeps paddle loaded."""
    return name in off or ("ocr" in off and flow == "ocr_drain")


class FleetError(ValueError):
    """An invalid fleet: never silently fall back to another lane set."""


@dataclass
class FleetPlan:
    lanes: list[Lane]
    caps: dict[str, int]
    routes: dict[str, dict]
    warnings: list[str] = field(default_factory=list)


def _local_names(drain: str, n: int) -> list[str]:
    return [drain if i == 1 else f"{drain}{i}" for i in range(1, n + 1)]


def lane_names(drain: str, host: str, n: int) -> list[str]:
    """Stable lane names for `n` lanes of `drain` on `host`."""
    if host in (LOCAL, NETWORK):
        return _local_names(drain, n)
    legacy = LEGACY.get((drain, host))
    if legacy and legacy[0] == "ocr":
        return _local_names("ocr", n)  # remote ocr kept the local names
    if legacy:
        return [f"{legacy[0]}{i}" for i in range(1, n + 1)]
    return [f"{drain}_{host}{i}" for i in range(1, n + 1)]


def route_key(drain: str, host: str) -> str:
    legacy = LEGACY.get((drain, host))
    return legacy[1] if legacy else host


def validate(fleet: dict) -> list[str]:
    """Every problem with a fleet block (empty list = valid)."""
    errs: list[str] = []
    if not isinstance(fleet, dict):
        return ["fleet is not a mapping"]
    hosts = fleet.get("hosts")
    lanes = fleet.get("lanes")
    if not isinstance(hosts, dict) or not hosts:
        errs.append("fleet.hosts is missing or empty")
        hosts = {}
    if not isinstance(lanes, dict):
        errs.append("fleet.lanes is missing")
        lanes = {}
    for name, h in hosts.items():
        if not isinstance(h, dict):
            errs.append(f"host {name!r} is not a mapping")
            continue
        if name == NETWORK or h.get("kind") == NETWORK:
            continue
        if name != LOCAL and not str(h.get("endpoint") or "").strip():
            errs.append(f"host {name!r} has no endpoint")
        if str(h.get("admission") or "none") not in ADMISSION:
            errs.append(f"host {name!r}: admission must be one of {ADMISSION}")
        models = h.get("models")
        if not isinstance(models, dict) or not models:
            errs.append(f"host {name!r} has no model catalog")
            continue
        for m, spec in models.items():
            if not isinstance(spec, dict):
                errs.append(f"host {name!r} model {m!r} is not a mapping")
                continue
            bad = [d for d in spec.get("drains") or [] if d not in DRAIN_SPECS]
            if bad:
                errs.append(f"host {name!r} model {m!r}: unknown drains {bad}")
            rates = spec.get("rates")
            if rates is not None and not (
                isinstance(rates, dict)
                and all(
                    d in DRAIN_SPECS
                    and isinstance(r, (int, float))
                    and not isinstance(r, bool)
                    and r >= 0
                    for d, r in rates.items()
                )
            ):
                errs.append(
                    f"host {name!r} model {m!r}: rates must map known drains to "
                    "numbers >= 0"
                )
    for drain, per_host in lanes.items():
        if drain not in DRAIN_SPECS:
            errs.append(f"lanes: unknown drain {drain!r}")
            continue
        if not isinstance(per_host, dict):
            errs.append(f"lanes.{drain} is not a mapping")
            continue
        for host, n in per_host.items():
            if host not in hosts:
                errs.append(f"lanes.{drain}: unknown host {host!r}")
            if not isinstance(n, int) or not 0 <= n <= MAX_LANES:
                errs.append(f"lanes.{drain}.{host}: count must be 0..{MAX_LANES}")
            if (
                host != LOCAL
                and DRAIN_SPECS[drain].pool == "network"
                and host != NETWORK
            ):
                errs.append(f"lanes.{drain}: a network drain runs on the network host")
            if host == LOCAL and not DRAIN_SPECS[drain].local_resource:
                errs.append(f"lanes.{drain}: has no local lane shape")
    if "roles" in fleet:
        errs += roles.validate(fleet.get("roles"), hosts)
    if "balancer" in fleet:
        from agent.scheduler.balancer import validate_balancer

        errs += validate_balancer(fleet.get("balancer"), hosts)
    return errs


def _host_drains(h: dict) -> set[str]:
    """Drains the host serves now: its current model's, plus every secondary
    model's (loaded on demand, e.g. local paddle)."""
    models = h.get("models") or {}
    out = set((models.get(str(h.get("model") or "")) or {}).get("drains") or [])
    for spec in models.values():
        if isinstance(spec, dict) and spec.get("secondary"):
            out |= set(spec.get("drains") or [])
    return out


def _route(host: str, h: dict, local_endpoint: str, drain: str = "") -> dict:
    model = str(h.get("model") or "")
    spec = (h.get("models") or {}).get(model) or {}
    route = {
        "endpoint": local_endpoint if host == LOCAL else str(h["endpoint"]),
        "model": model,
    }
    for k in ("seat_tokens", "seats"):
        if spec.get(k):
            route[k] = int(spec[k])
    if drain == "ocr" and h.get("layout_endpoint"):  # only the OCR tool reads it
        route["layout_endpoint"] = str(h["layout_endpoint"])
    return route


def _serving_model(h: dict, drain: str) -> tuple[str, dict]:
    """(name, catalog entry) of the model that serves `drain` now: the current
    model, or the secondary that lists it."""
    models = h.get("models") or {}
    current = str(h.get("model") or "")
    cur = models.get(current) or {}
    if drain in (cur.get("drains") or []):
        return current, cur
    for name, spec in models.items():
        if (
            isinstance(spec, dict)
            and spec.get("secondary")
            and drain in (spec.get("drains") or [])
        ):
            return str(name), spec
    return current, cur


def desired_lanes(fleet: dict, *, local_endpoint: str) -> FleetPlan:
    """The lanes, caps and routes the fleet asks for right now."""
    errs = validate(fleet)
    if errs:
        raise FleetError("; ".join(errs))
    hosts, assign = fleet["hosts"], fleet["lanes"]
    lanes: list[Lane] = []
    caps: dict[str, int] = {}
    routes: dict[str, dict] = {}
    warnings: list[str] = []
    # DRAIN_SPECS order, so the pool starts lanes in a stable order.
    for drain in DRAIN_SPECS:
        spec = DRAIN_SPECS[drain]
        for host, n in (assign.get(drain) or {}).items():
            if not n:
                continue
            h = hosts[host]
            names = lane_names(drain, host, n)
            if host == NETWORK or spec.pool == "network":
                lanes += [Lane(name=x, flow=spec.flow, resource="network", est_kv=0, seats=0,
                               idle_backoff_s=spec.local_backoff, host=NETWORK) for x in names]  # fmt: skip
                caps["network"] = caps.get("network", 0) + len(names)
                continue
            if str(h.get("model") or "") not in (h.get("models") or {}):
                # an uncatalogued model serves nothing -- that HOST idles,
                # every other host's lanes run (never the whole fleet down)
                warnings.append(
                    f"{drain} x{n} on {host}: its model {h.get('model')!r} is not in the "
                    f"host's catalog -- no lanes"
                )
                continue
            if drain not in _host_drains(h):
                warnings.append(
                    f"{drain} x{n} on {host}: its model {h.get('model')!r} does not serve "
                    f"{drain} -- no lanes"
                )
                continue
            served, mspec = _serving_model(h, drain)
            # A drain a hot SECONDARY serves is gated on that model's own
            # capacity (Lane.served_by), never the primary's (2026-12-21).
            served_by = served if mspec.get("secondary") else ""
            pools = mspec.get("pools") or {}
            if host == LOCAL:
                if served_by and (spec.seats or spec.est_kv):
                    raise FleetError(
                        f"{drain} on {host} is served by the secondary {served_by!r}, but "
                        f"its lanes draw on a text pool ({spec.seats} seat(s), "
                        f"{spec.est_kv} cells): a secondary serves only work that opens "
                        "no text stream"
                    )
                res = spec.local_resource
                pool_cap = pools.get(spec.pool)
                caps[res] = (
                    int(pool_cap)
                    if isinstance(pool_cap, int)
                    else LOCAL_POOL_DEFAULT_CAP[spec.pool]
                )
                lanes += [Lane(name=x, flow=spec.flow, resource=res, est_kv=spec.est_kv,
                               seats=spec.seats, dynamic_kv=spec.dynamic_kv,
                               idle_backoff_s=spec.local_backoff, host=LOCAL,
                               served_by=served_by) for x in names]  # fmt: skip
                continue
            key = route_key(drain, host)
            routes[key] = _route(host, h, local_endpoint, drain)
            if mspec.get("streams"):
                res = f"any@{host}"
                caps[res] = int(mspec["streams"])
            else:
                res = f"{spec.pool}@{host}"
                pool_cap = pools.get(spec.pool, 1)
                cap = n if pool_cap == "lanes" else int(pool_cap)
                caps[res] = max(caps.get(res, 0), cap)
            lanes += [Lane(name=x, flow=spec.flow, resource=res, est_kv=0, seats=0,
                           domain=key, idle_backoff_s=spec.remote_backoff, host=host,
                           served_by=served_by)
                      for x in names]  # fmt: skip
    seen: set[str] = set()
    for ln in lanes:
        if ln.name in seen:
            raise FleetError(f"duplicate lane name {ln.name!r}")
        seen.add(ln.name)
    return FleetPlan(lanes, caps, routes, warnings)


# ── deriving a fleet from llmvp_domains ───────────────────────────────

#: The hardware catalog: used only to BOOTSTRAP a fleet block from a mission's
#: llmvp_domains; after `tools/fleet.py write` the mission's own block is the
#: source of truth.
CATALOG: dict[str, dict] = {
    "local": {
        "muse-glimmer-30b-cuda": {"seat_tokens": 131072, "pools": {"text": 9, "vision": 8},
                                  "drains": ["curate", "translate", "figtext", "table_triage"]},
        "paddle-ocr-vl": {"secondary": True, "pools": {"ocr": 1}, "drains": ["ocr"]},
    },
    "mac": {
        "qwen3-next-80b-a3": {"seat_tokens": 262144, "seats": 1, "pools": {"text": 1},
                              "drains": ["curate"]},
        # the PRODUCTION DEFAULT since 2026-10-11 (dev/caching/HYBRID.md §7): one batched
        # context, 8 seats (262k shared cells) -- 99.8 translate chunks/h vs 80.9
        # for the best pool; curate keeps the 262k seat for the long tail
        "qwen3-next-80b-a3-batched": {"seat_tokens": 262144, "streams": 8,
                                      "drains": ["curate", "translate"]},
        "muse-glimmer-30b-mac": {"seat_tokens": 131072, "seats": 1, "pools": {"text": 1, "vision": 1},
                                 "drains": ["translate", "table_triage", "figtext"]},
    },
    "box": {
        "paddle-ocr-vl-3060": {"pools": {"ocr": "lanes"}, "drains": ["ocr"]},
        "gemma-4-12b-3060": {"seat_tokens": 49152, "streams": 1, "drains": ["repack"]},
        "qwen3.5-9b-3060": {"seat_tokens": 49152, "seats": 1, "streams": 1, "drains": ["translate"]},
        # the PRODUCTION DEFAULT since 2026-10-11: 4 batched seats in one context
        # (65k shared cells) -- 84.9 translate chunks/h vs 44.1 single / 48.3 pool2
        "qwen3.5-9b-3060-batched": {"seat_tokens": 65536, "streams": 4, "drains": ["translate"]},
    },
}  # fmt: skip

#: a LEGACY route key -> the (drain, host) pairs it serves
_LEGACY_BY_DOMAIN: dict[str, list[tuple[str, str]]] = {}
for (_d, _h), (_p, _k) in LEGACY.items():
    _LEGACY_BY_DOMAIN.setdefault(_k, []).append((_d, _h))


def derive_fleet(
    env: dict, llmvp_domains: dict, *, local_model: str = "muse-glimmer-30b-cuda"
) -> dict:
    """A starting fleet block for these routes (tools/fleet.py derive / write):
    the local drains, the network lanes, and each remote family whose route
    llmvp_domains carries, at fixed counts (`mission fleet assign` changes
    them); lanes `env`'s OUROBOROS_DISABLE_LANES names are left out."""
    domains = llmvp_domains or {}
    disabled = disabled_lanes(env)
    lanes: dict[str, dict[str, int]] = {d: {} for d in DRAIN_SPECS}

    def put(drain, host, n):
        if n:
            lanes[drain][host] = n

    # local
    remote_ocr = "ocr" in domains
    if not remote_ocr and "ocr" not in disabled:
        put("ocr", LOCAL, 1)
    put("figtext", LOCAL, 4)
    put("table_triage", LOCAL, 3)
    put("translate", LOCAL, 4)
    put("curate", LOCAL, 5)
    put("recover", NETWORK, 1)
    put("biblio", NETWORK, 1)
    # remote families, as their builders gate them
    if "curate_remote" in domains:
        put("curate", "mac", 4)
    if remote_ocr and "ocr" not in disabled:
        put("ocr", "box", 1)
    # disabled lanes: drop them by name
    for drain, per_host in lanes.items():
        for host in list(per_host):
            names = lane_names(drain, host, per_host[host])
            kept = [x for x in names if x not in disabled]
            if len(kept) != len(names):
                # a name filter can leave a gap (translate2 off, translate3
                # on); a fleet count cannot, so only a removal of the
                # family's tail is representable
                if kept != names[: len(kept)]:
                    raise FleetError(f"{drain} on {host}: disabled lanes {sorted(set(names) - set(kept))} "
                                     "are not a tail of the family")  # fmt: skip
                per_host[host] = len(kept)
    # hosts: local + the remote hosts the active routes name. Each host gets a
    # DEEP copy of its catalog: the fleet is the caller's to edit (a mission's
    # block, `mission fleet` patches, tests), and a shallow copy handed out
    # CATALOG's own model entries and drain lists, so an edit to one derived
    # fleet changed every fleet derived after it (2026-12-21: a test that set
    # muse's drains to ["curate"] took figtext away from the next file's fleet).
    hosts: dict[str, dict] = {
        LOCAL: {"admission": "full", "model": local_model,
                "models": copy.deepcopy(CATALOG[LOCAL])},  # fmt: skip
        NETWORK: {"kind": NETWORK},
    }
    for host in ("mac", "box"):
        active = [(d, k) for k, pairs in _LEGACY_BY_DOMAIN.items() for (d, h) in pairs
                  if h == host and k in domains and lanes[d].get(host)]  # fmt: skip
        routed = [k for k, pairs in _LEGACY_BY_DOMAIN.items()
                  if k in domains and any(h == host for _, h in pairs)]  # fmt: skip
        if not routed:
            continue
        models = {str(domains[k].get("model") or "") for _, k in active}
        if len(models) > 1:
            raise FleetError(
                f"{host}: active lanes need models {sorted(models)} at once"
            )
        ref = domains[(active[0][1] if active else routed[0])]
        model = str(ref.get("model") or "")
        catalog = copy.deepcopy(CATALOG[host])
        if model and model not in catalog:
            catalog[model] = {"drains": sorted({d for d, _ in active})}
        spec = catalog.get(model, {})
        # The catalog's drains are POLICY (qwen3-next reviews; the Mac's muse
        # translates/triages/reads figures). A route that runs another drain
        # on that model keeps it: derivation never drops a routed lane.
        spec["drains"] = sorted(set(spec.get("drains") or []) | {d for d, _ in active})
        # the live route's declared seat wins over the catalog's
        for k in ("seat_tokens", "seats"):
            if ref.get(k):
                spec[k] = int(ref[k])
        hosts[host] = {"endpoint": str(ref.get("endpoint") or ""), "admission": "none",
                       "model": model, "models": catalog}  # fmt: skip
        if ref.get("layout_endpoint") or (domains.get("ocr") or {}).get(
            "layout_endpoint"
        ):
            lay = ref.get("layout_endpoint") or domains["ocr"]["layout_endpoint"]
            if host == "box":
                hosts[host]["layout_endpoint"] = str(lay)
    lanes = {d: v for d, v in lanes.items() if v}
    return {"hosts": hosts, "lanes": lanes}


#: Why a mission without a fleet block runs no lanes, and what to add.
NO_FLEET_MESSAGE = (
    "This mission has no fleet block (mission.json config.fleet), so it has no "
    "lanes. Add one while the mission is stopped: `python tools/fleet.py "
    "--workdir <dir> write --union` derives it from the mission's llmvp_domains "
    "and the hosts' loaded models; `write --file F.json` "
    "writes a block you wrote (format: agent/scheduler/fleet.py)."
)


def lanes_for_mission(
    effects, *, hold_hosts: frozenset[str] = frozenset()
) -> tuple[list[Lane], Optional[dict]]:
    """(lanes, caps) the worker pool starts with: the mission's fleet plan.

    Routes are merged into the effects' llmvp_domains (the one table every
    reader resolves a lane's domain against); OUROBOROS_DISABLE_LANES is
    honoured as the emergency switch. No fleet block raises FleetError(NO_FLEET_MESSAGE).
    An INVALID fleet runs no lanes (controller only) and says why -- never a
    silent fall back to another lane set.

    `hold_hosts`: hosts mid-swap. Their routes keep naming the model they
    SERVE until the swap is confirmed: the fleet already names the new one,
    and the old lanes finishing their unit in hand would ask the host for a
    model it has not loaded ("a completion never loads weights" -- every Mac
    curate and translate lane's last unit, 2026-10-16).
    """
    import logging

    from agent.paths import DEFAULT_LLMVP_ENDPOINT

    log = logging.getLogger(__name__)
    domains = getattr(effects, "_llmvp_domains", None)
    fleet = getattr(effects, "_fleet", None) or {}
    if not fleet:
        raise FleetError(NO_FLEET_MESSAGE)
    endpoint = str(getattr(effects, "_llmvp_endpoint", "") or DEFAULT_LLMVP_ENDPOINT)
    try:
        plan = desired_lanes(fleet, local_endpoint=endpoint)
    except FleetError as e:
        log.error("fleet: INVALID -- no lanes started (controller only): %s", e)
        return [], None
    if isinstance(domains, dict):
        hosts = fleet.get("hosts") or {}
        held = {str((hosts.get(h) or {}).get("endpoint") or "") for h in hold_hosts}
        domains.update({k: r for k, r in plan.routes.items()
                        if str((r or {}).get("endpoint") or "") not in held - {""}})  # fmt: skip
    try:  # curate selection's seat facts (P4); ChildEffects reach it by getattr
        effects._fleet_view = curate_view(fleet)
    except Exception:  # noqa: BLE001 -- never fail a start on a view
        log.exception("fleet: curate view failed")
    for w in plan.warnings:
        log.warning("fleet: %s", w)
    off = disabled_lanes()
    lanes = [ln for ln in plan.lanes if not lane_disabled(ln.name, ln.flow, off)]
    if len(lanes) != len(plan.lanes):
        log.info("fleet: lanes disabled for this run: %s",
                 ", ".join(sorted({ln.name for ln in plan.lanes} - {ln.name for ln in lanes})))  # fmt: skip
    caps = local_default_caps()
    caps.update(plan.caps)
    return lanes, caps


def host_models_for(effects, lanes: list[Lane]) -> dict:
    """Per-host admission models (symmetric lanes P3): every remote host the
    fleet runs lanes on whose `admission` is liveness|full gets a
    CapacityModel on its OWN feed. Admission "none" hosts get none -- their
    lanes are bounded by their resource cap only."""
    from agent.scheduler.capacity_model import CapacityModel

    fleet = getattr(effects, "_fleet", None) or {}
    out: dict = {}
    for host, h in (fleet.get("hosts") or {}).items():
        adm = str((h or {}).get("admission") or "none")
        if host in (LOCAL, NETWORK) or adm == "none":
            continue
        domain = next((ln.domain for ln in lanes if ln.host == host and ln.domain), "")
        if not domain:
            continue
        starter = getattr(effects, "capacity_host_feed", None)
        feed = starter(domain) if starter is not None else None
        out[host] = CapacityModel(
            feed, policy="liveness" if adm == "liveness" else "full"
        )
    return out


def curate_view(fleet: dict) -> dict:
    """The seat facts curate selection reads in fleet mode (P4).

    assigned_curate_seats: {host: seat} for hosts whose curate lanes RUN now
      (the remote-first tier compares against the smallest);
    catalog_curate_max: the largest seat of ANY catalog model that serves
      curate -- the oversize PARK compares against this, so a role swap (the
      Mac to muse) can never park a paper the 262k seat will take back;
    local_seat: the local model's seat (replaces OUROBOROS_CURATE_SEAT_TOKENS).
    """
    hosts = fleet.get("hosts") or {}
    assigned: dict[str, int] = {}
    for host, n in ((fleet.get("lanes") or {}).get("curate") or {}).items():
        h = hosts.get(host) or {}
        if not n or str(h.get("model") or "") not in (h.get("models") or {}):
            continue
        if "curate" not in _host_drains(h):
            continue
        seat = int(_serving_model(h, "curate")[1].get("seat_tokens") or 0)
        if seat:
            assigned[host] = seat
    catalog = [
        int(spec.get("seat_tokens") or 0)
        for h in hosts.values()
        if isinstance(h, dict)
        for spec in (h.get("models") or {}).values()
        if isinstance(spec, dict) and "curate" in (spec.get("drains") or [])
    ]
    local = hosts.get(LOCAL) or {}
    local_seat = int(
        ((local.get("models") or {}).get(str(local.get("model") or "")) or {}).get(
            "seat_tokens"
        )
        or 0
    )
    return {
        "assigned_curate_seats": assigned,
        "catalog_curate_max": max([s for s in catalog if s] or [local_seat or 0]),
        "local_seat": local_seat,
        # the models the fleet trusts with curate: a repack lane on one of them books packs as the
        # curate lanes do (partial packs, gate failures); on any other (gemma) it books whole packs only
        "curate_models": sorted(
            str(name)
            for h in hosts.values()
            if isinstance(h, dict)
            for name, spec in (h.get("models") or {}).items()
            if isinstance(spec, dict) and "curate" in (spec.get("drains") or [])
        ),
        # hosts running repack lanes on a curate-trusted model: there the PACKS are carried, so curate lanes
        # take their reviews first (2026-10-17: reviews sat flat at ~40 for 20 h behind pack-only work)
        "trusted_repack_hosts": sorted(
            host
            for host, n in ((fleet.get("lanes") or {}).get("repack") or {}).items()
            if n
            and isinstance(hosts.get(host), dict)
            and "repack" in _host_drains(hosts[host])
            and "curate" in _host_drains(hosts[host])
        ),
        # {host: lanes} whose repack lanes take missed-window repairs BEFORE packs (host flag
        # repack_repairs_first: true = every repack lane there, N = its first N lanes)
        "repairs_first_hosts": {
            host: (MAX_LANES if flag is True else int(flag))
            for host, h in hosts.items()
            if isinstance(h, dict) and (flag := h.get("repack_repairs_first"))
        },
    }


# ── live changes (symmetric lanes P5) ─────────────────────────────────

PATCH_OPS = (
    "assign",
    "set_model",
    "adopt_model",
    "set_admission",
    "replace",
    "balancer",
    "set_role",
)


def _merge(dst: dict, src: dict) -> dict:
    """`src` over `dst`, mappings merged key by key (balancer limits)."""
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def assign_patch(drain: str, host: str, n: int, by: str = "") -> dict:
    """The `assign` patch: run ``n`` lanes of ``drain`` on ``host``. ``by``
    names the controller that asked (the operator's CLI leaves it out)."""
    patch = {"op": "assign", "drain": drain, "host": host, "n": int(n)}
    if by:
        patch["by"] = by
    return patch


async def push_fleet(effects, patch: dict) -> None:
    """Queue a fleet change as a `fleet` event: the mission's controller
    applies it at its next cycle. A no-op for effects without an event
    queue."""
    from agent.persistence.models import Event

    push = getattr(effects, "push_event", None)
    if push is not None:
        await push(Event(type="fleet", payload=patch))


def apply_patch(fleet: dict, patch: dict) -> tuple[dict, str]:
    """(new fleet, host to swap or "") for one operator change.

      assign        {drain, host, n}       lanes[drain][host] = n
      set_model     {host, model}          the host should SERVE `model`: the
                                           pool's supervisor swaps it (host
                                           returned) and then builds its lanes
      adopt_model   {host, model}          the host already serves `model`
                                           (swapped outside the pool): record it
      set_admission {host, admission}      none | liveness | full
      replace       {fleet}                a whole new block
      balancer      {set}                  merge `set` into the balancer block
                                           (enabled, profile, limits, timings)
      set_role      {role, set}            merge `set` into roles.<role>
                                           (agent/roles.py)

    The RESULT must validate; an invalid patch raises FleetError and the
    current fleet stands -- a live mission never runs a half-applied change.
    """
    import copy

    op = str((patch or {}).get("op") or "")
    if op not in PATCH_OPS:
        raise FleetError(f"unknown fleet op {op!r} (one of {PATCH_OPS})")
    new = copy.deepcopy(fleet or {})
    swap = ""
    if op == "replace":
        new = copy.deepcopy(patch.get("fleet") or {})
    elif op == "assign":
        drain, host, n = patch.get("drain"), patch.get("host"), patch.get("n")
        new.setdefault("lanes", {}).setdefault(str(drain), {})[str(host)] = n
    elif op in ("set_model", "adopt_model"):
        host, model = str(patch.get("host") or ""), str(patch.get("model") or "")
        h = (new.get("hosts") or {}).get(host)
        if not h:
            raise FleetError(f"{op}: unknown host {host!r}")
        if model not in (h.get("models") or {}):
            raise FleetError(f"{op}: {model!r} is not in {host}'s catalog")
        if host in (LOCAL, NETWORK):
            raise FleetError(f"{op}: {host!r} models are not swapped by the fleet")
        if h.get("model") != model and op == "set_model":
            swap = host
        h["model"] = model
    elif op == "balancer":
        change = patch.get("set")
        if not isinstance(change, dict):
            raise FleetError("balancer: `set` must be a mapping")
        new["balancer"] = _merge(dict(new.get("balancer") or {}), copy.deepcopy(change))
    elif op == "set_role":
        change = patch.get("set")
        if not isinstance(change, dict):
            raise FleetError("set_role: `set` must be a mapping")
        name = str(patch.get("role") or "")
        role_block = new.setdefault("roles", {})
        role_block[name] = {**dict(role_block.get(name) or {}), **copy.deepcopy(change)}
    elif op == "set_admission":
        host = str(patch.get("host") or "")
        h = (new.get("hosts") or {}).get(host)
        if not h:
            raise FleetError(f"set_admission: unknown host {host!r}")
        h["admission"] = str(patch.get("admission") or "")
    errs = validate(new)
    if errs:
        raise FleetError("; ".join(errs))
    return new, swap
