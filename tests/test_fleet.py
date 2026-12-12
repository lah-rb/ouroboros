"""The fleet (symmetric lanes P2): one table assigns any drain to any host.

The load-bearing test is the DERIVATION MATRIX: for every transition profile
and every Mac role, the fleet derived from that state's env + llmvp_domains
builds exactly the lanes in LANES_BY_STATE (the lane set the hand-built
builders produced before the fleet became the only lane source) -- same names,
flows, admission shape, backoff and domain -- and the same route for every
domain a lane uses.
"""

from __future__ import annotations

import pytest

import tools.transition_3060 as t
from agent.scheduler import fleet as F

LOCAL = "http://localhost:8008/graphql"
MAC = t.MAC
BOX = t.BOX


def _domains(mac_model: str, box_profile: str) -> dict:
    """llmvp_domains as the live mission carries them in each state."""
    d = {
        "curate_remote": {"model": mac_model, "endpoint": MAC,
                          "seat_tokens": 262144 if mac_model.startswith("qwen3-next") else 32768,
                          "seats": 1},
        "table_triage_remote": {"endpoint": MAC, "model": "muse-glimmer-30b-mac", "seat_tokens": 32768},
        "repack_remote": {"endpoint": BOX, "model": "gemma-4-12b-3060", "seat_tokens": 49152},
        "translate_3060": {"endpoint": BOX, "model": "qwen3.5-9b-3060", "seat_tokens": 49152, "seats": 1},
    }  # fmt: skip
    if box_profile == "ocr":
        d["ocr"] = {"endpoint": BOX, "model": "paddle-ocr-vl-3060",
                    "layout_endpoint": "http://192.168.1.76:8010"}  # fmt: skip
    return d


#: The lane-count env each transition state started with before the fleet
#: block decided the lanes (tools/transition_3060.py's retired env profiles:
#: COMMON_ENV, PROFILES[...]["env"], mac_role_env_for, STANDING_OFF).
_COMMON_ENV = {
    "OUROBOROS_REMOTE_CURATE_LANES": "0",
    "OUROBOROS_REMOTE_TRANSLATE_LANES": "1",
    "OUROBOROS_REMOTE_TABLE_TRIAGE_LANES": "1",
    "OUROBOROS_FIGTEXT_LANES": "3",
    "OUROBOROS_TABLE_TRIAGE_LANES": "2",
}
_PROFILE_ENV = {
    "repack": {"OUROBOROS_DISABLE_LANES": "ocr", "OUROBOROS_REMOTE_REPACK_LANES": "1",
               "OUROBOROS_BOX_TRANSLATE_LANES": "0"},
    "ocr": {"OUROBOROS_OCR_LANES": "2", "OUROBOROS_REMOTE_REPACK_LANES": "0",
            "OUROBOROS_BOX_TRANSLATE_LANES": "0"},
    "translate": {"OUROBOROS_DISABLE_LANES": "ocr", "OUROBOROS_REMOTE_REPACK_LANES": "0",
                  "OUROBOROS_BOX_TRANSLATE_LANES": "1"},
}  # fmt: skip
_MAC_ENV = {
    "qwen3-next-80b-a3": {"OUROBOROS_REMOTE_CURATE_LANES": "1", "OUROBOROS_REMOTE_TRANSLATE_LANES": "0",
                          "OUROBOROS_REMOTE_TABLE_TRIAGE_LANES": "0"},
    "muse-glimmer-30b-mac": {},
    None: {"OUROBOROS_REMOTE_CURATE_LANES": "0", "OUROBOROS_REMOTE_TRANSLATE_LANES": "0",
           "OUROBOROS_REMOTE_TABLE_TRIAGE_LANES": "0"},
}  # fmt: skip
_STANDING_OFF = ("translate", "translate2", "translate3", "translate4")


def _start_env(profile: str, mac_model: str | None) -> dict:
    env = {**_COMMON_ENV, **_PROFILE_ENV[profile], **_MAC_ENV[mac_model]}
    off = {x for x in env.get("OUROBOROS_DISABLE_LANES", "").split(",") if x}
    off |= set(_STANDING_OFF)
    env["OUROBOROS_DISABLE_LANES"] = ",".join(sorted(off))
    return env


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


ROLE = {"qwen3-next-80b-a3": "qwen3-next-80b-a3", "muse-glimmer-30b-mac": "muse-glimmer-30b-mac",
        "unreachable": None}  # fmt: skip

#: lane -> (flow, est_kv, seats, dynamic_kv, idle_backoff_s, domain)
LANE_SHAPES = {
    "biblio": ("biblio_drain", 0, 0, False, 600.0, ""),
    "recover": ("oa_recover_drain", 0, 0, False, 300.0, ""),
    **{n: ("curate_drain", 18000, 1, True, 30.0, "")
       for n in ("curate", "curate2", "curate3", "curate4", "curate5")},
    "curate_r1": ("curate_drain", 0, 0, False, 30.0, "curate_remote"),
    **{n: ("figtext_drain", 0, 0, False, 20.0, "") for n in ("figtext", "figtext2", "figtext3")},
    **{n: ("table_triage_drain", 0, 0, False, 20.0, "") for n in ("table_triage", "table_triage2")},
    "table_triage_r1": ("table_triage_drain", 0, 0, False, 60.0, "table_triage_remote"),
    **{n: ("ocr_drain", 0, 0, False, 20.0, "ocr") for n in ("ocr", "ocr2")},
    "repack_r1": ("repack_drain", 0, 0, False, 60.0, "repack_remote"),
    "translate_b1": ("translate_drain", 0, 0, False, 60.0, "translate_3060"),
    "translate_r1": ("translate_drain", 0, 0, False, 60.0, "curate_remote"),
}  # fmt: skip
_COMMON = ["biblio", "recover", "curate", "curate2", "curate3", "curate4", "curate5",
           "figtext", "figtext2", "figtext3", "table_triage", "table_triage2"]  # fmt: skip
_MAC = {"qwen3-next-80b-a3": ["curate_r1"],
        "muse-glimmer-30b-mac": ["table_triage_r1", "translate_r1"], "unreachable": []}  # fmt: skip
_BOX = {"ocr": ["ocr", "ocr2"], "repack": ["repack_r1"], "translate": ["translate_b1"]}
#: (profile, mac role) -> the lanes that state runs
LANES_BY_STATE = {
    (profile, mac): _COMMON + _MAC[mac] + _BOX[profile]
    for profile in _BOX
    for mac in _MAC
}


def test_the_matrix_covers_every_transition_state():
    assert set(LANES_BY_STATE) == {(p, m) for p in t.PROFILES for m in ROLE}


@pytest.mark.parametrize("profile", sorted(t.PROFILES))
@pytest.mark.parametrize("mac", sorted(ROLE))
def test_the_derived_fleet_builds_each_states_lanes(profile, mac):
    env = _start_env(profile, ROLE[mac])
    domains = _domains(ROLE[mac] or "qwen3-next-80b-a3", profile)
    fleet = F.derive_fleet(env, domains)
    plan = F.desired_lanes(fleet, local_endpoint=LOCAL)
    want = sorted((n, *LANE_SHAPES[n]) for n in LANES_BY_STATE[(profile, mac)])
    assert sorted(map(_shape, plan.lanes)) == want
    for ln in plan.lanes:
        if not ln.domain:
            continue
        want = {k: v for k, v in domains[ln.domain].items()}
        got = plan.routes[ln.domain]
        # the fields that lane's drain READS: seats only by translate
        # (_lane_seats), layout only by the OCR tool. One route per host and
        # model gives every Mac route the same seats; the
        # table_triage_remote route omits a field nothing reads.
        keys = ["endpoint", "model", "seat_tokens"]
        keys += ["seats"] if ln.flow == "translate_drain" else []
        keys += ["layout_endpoint"] if ln.flow == "ocr_drain" else []
        for k in keys:
            assert got.get(k) == want.get(k), (profile, mac, ln.name, k)


def test_drains_on_one_host_share_its_cap():
    fleet = {
        "hosts": {
            "local": {"model": "m", "models": {"m": {"drains": ["curate"], "pools": {"text": 9}}}},
            "mac": {"endpoint": MAC, "model": "muse", "models": {"muse": {
                "seat_tokens": 32768, "pools": {"text": 1, "vision": 1},
                "drains": ["translate", "table_triage", "figtext"]}}},
        },
        "lanes": {"figtext": {"mac": 1}, "table_triage": {"mac": 1}, "translate": {"mac": 1}},
    }  # fmt: skip
    plan = F.desired_lanes(fleet, local_endpoint=LOCAL)
    res = {ln.name: ln.resource for ln in plan.lanes}
    assert res == {"figtext_mac1": "vision@mac", "table_triage_r1": "vision@mac",
                   "translate_r1": "text@mac"}  # fmt: skip
    assert plan.caps == {"vision@mac": 1, "text@mac": 1}
    assert (
        plan.routes["mac"]["model"] == "muse"
        and plan.routes["table_triage_remote"]["model"] == "muse"
    )


def test_a_drain_without_a_local_lane_shape_refuses_a_local_assignment(monkeypatch):
    monkeypatch.setitem(F.DRAIN_SPECS, "remote_only", F.DrainSpec("x_drain", "text"))
    fleet = F.derive_fleet({}, _domains("qwen3-next-80b-a3", "repack"))
    fleet["lanes"]["remote_only"] = {"local": 1}
    with pytest.raises(F.FleetError, match="no local lane shape"):
        F.desired_lanes(fleet, local_endpoint=LOCAL)


def test_muse_takes_repacks_and_window_repairs_locally_and_on_the_mac():
    """2026-10-17: missed-window repairs (140 papers) waited on the box's one gemma lane; muse runs the
    repack drain too -- a local lane on the text seat, a Mac lane on the Mac's text pool.
    """
    fleet = F.derive_fleet({}, _domains("qwen3-next-80b-a3", "repack"))
    fleet["hosts"]["local"]["models"]["muse-glimmer-30b-cuda"]["drains"].append(
        "repack"
    )
    mac = fleet["hosts"]["mac"]
    mac["models"][mac["model"]]["drains"].append("repack")
    fleet["lanes"]["repack"] = {"local": 2, "mac": 1, "box": 1}
    plan = F.desired_lanes(fleet, local_endpoint=LOCAL)
    by = {ln.name: ln for ln in plan.lanes if ln.flow == "repack_drain"}
    assert set(by) == {"repack", "repack2", "repack_mac1", "repack_r1"}
    assert (
        by["repack"].resource == "text_seat"
        and by["repack"].est_kv == 25_000
        and not by["repack"].domain
    )
    assert by["repack_mac1"].domain == "mac" and by["repack_r1"].domain


def test_a_drain_the_loaded_model_does_not_serve_builds_no_lane():
    fleet = F.derive_fleet({}, _domains("qwen3-next-80b-a3", "repack"))
    fleet["lanes"]["figtext"] = {"local": 3, "mac": 1}
    plan = F.desired_lanes(fleet, local_endpoint=LOCAL)
    assert not [ln for ln in plan.lanes if ln.name == "figtext_mac1"]
    assert any("figtext x1 on mac" in w for w in plan.warnings)
    fleet["hosts"]["mac"]["model"] = "muse-glimmer-30b-mac"
    plan = F.desired_lanes(fleet, local_endpoint=LOCAL)
    (lane,) = [ln for ln in plan.lanes if ln.name == "figtext_mac1"]
    assert lane.domain == "mac" and lane.resource == "vision@mac" and lane.est_kv == 0


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda f: f["lanes"].__setitem__("bogus", {"local": 1}), "unknown drain"),
        (lambda f: f["lanes"]["curate"].__setitem__("moon", 1), "unknown host"),
        (lambda f: f["lanes"]["curate"].__setitem__("local", 99), "count must be"),
        (lambda f: f["hosts"]["mac"].pop("endpoint"), "has no endpoint"),
        (lambda f: f["hosts"]["mac"].__setitem__("admission", "maybe"), "admission"),
    ],
)
def test_an_invalid_fleet_is_refused_never_patched(mutate, needle):
    fleet = F.derive_fleet({}, _domains("qwen3-next-80b-a3", "repack"))
    mutate(fleet)
    with pytest.raises(F.FleetError, match=needle):
        F.desired_lanes(fleet, local_endpoint=LOCAL)


def test_lane_names_are_stable():
    assert F.lane_names("figtext", "local", 3) == ["figtext", "figtext2", "figtext3"]
    assert F.lane_names("curate", "mac", 2) == ["curate_r1", "curate_r2"]
    assert F.lane_names("ocr", "box", 2) == ["ocr", "ocr2"]
    assert F.lane_names("figtext", "mac", 1) == ["figtext_mac1"]
    assert (
        F.route_key("curate", "mac") == "curate_remote"
        and F.route_key("figtext", "mac") == "mac"
    )


def test_fleet_mode_names_the_env_knobs_it_ignores():
    assert F.fleet_env_knobs(
        {"OUROBOROS_FIGTEXT_LANES": "3", "OUROBOROS_CURATE_PAPERS": "1"}
    ) == ["OUROBOROS_FIGTEXT_LANES"]


def test_an_uncatalogued_model_idles_only_its_host():
    """A transition can set a model the catalog does not know; that host
    serves nothing, every other host's lanes still run."""
    fleet = F.derive_fleet({}, _domains("qwen3-next-80b-a3", "repack"))
    fleet["hosts"]["mac"]["model"] = "some-new-model"
    plan = F.desired_lanes(fleet, local_endpoint=LOCAL)
    assert not [ln for ln in plan.lanes if ln.host == "mac"]
    assert [ln for ln in plan.lanes if ln.host == "local"]
    assert any("not in the host's catalog" in w for w in plan.warnings)


def test_the_curate_view_separates_running_seats_from_the_catalog():
    """With the Mac on muse (which does not review), the running curate seat
    is the local 131k, but the catalog still knows qwen3-next's 262k: papers
    between the two wait (and are named) instead of being parked."""
    fleet = F.derive_fleet({}, _domains("qwen3-next-80b-a3", "repack"))
    fleet["lanes"]["curate"] = {"local": 5, "mac": 1}
    view = F.curate_view(fleet)
    assert view["assigned_curate_seats"] == {"local": 131072, "mac": 262144}
    fleet["hosts"]["mac"]["model"] = "muse-glimmer-30b-mac"
    view = F.curate_view(fleet)
    assert view["assigned_curate_seats"] == {"local": 131072}
    assert view["catalog_curate_max"] == 262144 and view["local_seat"] == 131072


# ── lane shapes come from the drain flows' CUE ───────────────────────


def test_every_drain_is_a_compiled_flow_declaring_its_lane():
    from agent.loader import load_compiled
    from agent.paths import flows_dir

    flows = load_compiled(flows_dir())
    assert len(F.DRAIN_SPECS) == 12
    for drain, spec in F.DRAIN_SPECS.items():
        lane = flows[spec.flow].lane
        assert lane is not None and lane.drain == drain
        assert spec.local_resource == F.LOCAL_POOL_RESOURCE[lane.pool]


def test_the_intake_lanes_are_the_four_that_bring_papers_in():
    assert set(F.INTAKE_LANES) == {"discover", "catalog", "recover", "biblio"}


def test_curate_lane_admits_its_minimum_viable_unit():
    """The curate_drain flow's est_kv restates the action's two constants."""
    assert F.DRAIN_SPECS["curate"].est_kv == (
        F.CURATE_MIN_DOC_TOKENS + F.CURATE_TURN_OVERHEAD_TOKENS
    )
