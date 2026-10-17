"""The fleet (symmetric lanes P2): one table assigns any drain to any host.

The load-bearing test is the EQUIVALENCE MATRIX: for every transition profile
and every Mac role, the fleet derived from today's env + llmvp_domains must
build exactly the lanes the legacy builders build -- same names, flows,
admission shape, backoff and domain, and the same route for every domain a
lane uses. Only then can a mission switch to fleet mode without a lane
changing under it.
"""

from __future__ import annotations

import os

import pytest

import tools.transition_3060 as t
from agent.scheduler import fleet as F
from agent.scheduler.worker_pool import lanes_for_scraper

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


def _start_env(profile: str) -> dict:
    env = t.mission_env(profile)
    off = {x for x in env.get("OUROBOROS_DISABLE_LANES", "").split(",") if x}
    off |= set(t.STANDING_OFF)
    env["OUROBOROS_DISABLE_LANES"] = ",".join(sorted(off))
    return env


def _legacy(env: dict, domains: dict, monkeypatch) -> list:
    for k in list(os.environ):
        if k.startswith("OUROBOROS_"):
            monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        if k.startswith("OUROBOROS_"):
            monkeypatch.setenv(k, v)
    return lanes_for_scraper(domains)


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


@pytest.mark.parametrize("profile", sorted(t.PROFILES))
@pytest.mark.parametrize("mac", sorted(ROLE))
def test_the_derived_fleet_builds_exactly_the_legacy_lanes(monkeypatch, profile, mac):
    def active(endpoint=t.BOX):
        if ROLE[mac] is None:
            raise OSError("unreachable")
        return ROLE[mac]

    monkeypatch.setattr(t, "box_active", active)
    env = _start_env(profile)
    domains = _domains(ROLE[mac] or "qwen3-next-80b-a3", profile)
    legacy = _legacy(env, domains, monkeypatch)
    fleet = F.derive_fleet(env, domains)
    plan = F.desired_lanes(fleet, local_endpoint=LOCAL)
    assert sorted(map(_shape, plan.lanes)) == sorted(map(_shape, legacy))
    for ln in legacy:
        if not ln.domain:
            continue
        want = {k: v for k, v in domains[ln.domain].items()}
        got = plan.routes[ln.domain]
        # the fields that lane's drain READS: seats only by translate
        # (_lane_seats), layout only by the OCR tool. One route per host and
        # model gives every Mac route the same seats; the legacy
        # table_triage_remote entry simply omitted a field nothing reads.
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
