"""tools/fleet.py and the transition's fleet sync (symmetric lanes P2).

The union fleet -- every (drain, host) at its largest count in any profile x
Mac role -- must reproduce the legacy lane set for EVERY state the transition
tool can leave the fleet in, once the hosts' loaded models are set: that is
what lets a transition in fleet mode only record models.
"""

from __future__ import annotations

import json

import pytest

import tools.fleet as FT
import tools.transition_3060 as T
from agent.scheduler import fleet as F
from tests.test_fleet import _domains

BOX_MODEL = {
    "repack": "gemma-4-12b-3060",
    "ocr": "paddle-ocr-vl-3060",
    "translate": "qwen3.5-9b-3060",
}


@pytest.mark.parametrize("profile", sorted(T.PROFILES))
@pytest.mark.parametrize("mac", ["qwen3-next-80b-a3", "muse-glimmer-30b-mac"])
def test_the_union_fleet_matches_legacy_in_every_state(profile, mac):
    domains = _domains(mac, profile)
    union = FT.union_fleet(domains, {"mac": mac, "box": BOX_MODEL[profile]})
    delta = FT.diff(union, profile, domains, mac, "http://localhost:8008/graphql")
    assert delta == [], (profile, mac, delta)


def _mission(tmp_path, fleet=None):
    (tmp_path / ".agent").mkdir(exist_ok=True)
    cfg = {"llmvp_domains": _domains("qwen3-next-80b-a3", "repack")}
    if fleet is not None:
        cfg["fleet"] = fleet
    (tmp_path / ".agent" / "mission.json").write_text(json.dumps({"config": cfg}))
    return tmp_path / ".agent" / "mission.json"


def test_write_and_remove_only_while_the_mission_is_stopped(tmp_path, monkeypatch):
    path = _mission(tmp_path)
    fleet = FT.union_fleet(
        _domains("qwen3-next-80b-a3", "repack"),
        {"mac": "qwen3-next-80b-a3", "box": "gemma-4-12b-3060"},
    )
    monkeypatch.setattr(T, "loop_pids", lambda: [123])
    with pytest.raises(SystemExit, match="running"):
        FT._write(str(tmp_path), fleet)
    monkeypatch.setattr(T, "loop_pids", lambda: [])
    FT._write(str(tmp_path), fleet)
    assert json.loads(path.read_text())["config"]["fleet"] == fleet
    assert list((tmp_path / ".agent").glob("mission.json.bak-*")), "a backup is kept"
    with pytest.raises(SystemExit, match="invalid fleet"):
        FT._write(str(tmp_path), {"hosts": {}, "lanes": {}})
    FT._write(str(tmp_path), None)
    assert "fleet" not in json.loads(path.read_text())["config"]


def test_a_transition_in_fleet_mode_records_the_loaded_models(tmp_path, monkeypatch):
    # the live mission keeps EVERY route (ocr included) whatever the profile
    fleet = FT.union_fleet(
        _domains("qwen3-next-80b-a3", "ocr"),
        {"mac": "qwen3-next-80b-a3", "box": "gemma-4-12b-3060"},
    )
    path = _mission(tmp_path, fleet)
    monkeypatch.setattr(T, "WORKDIR", str(tmp_path))
    monkeypatch.setattr(T, "loop_pids", lambda: [])
    live = {T.MAC: "muse-glimmer-30b-mac", T.BOX: "paddle-ocr-vl-3060"}
    monkeypatch.setattr(T, "box_active", lambda endpoint=T.BOX: live[endpoint])
    T.sync_fleet_models()
    hosts = json.loads(path.read_text())["config"]["fleet"]["hosts"]
    assert (
        hosts["mac"]["model"] == "muse-glimmer-30b-mac"
        and hosts["box"]["model"] == "paddle-ocr-vl-3060"
    )
    plan = F.desired_lanes(
        json.loads(path.read_text())["config"]["fleet"], local_endpoint="x"
    )
    names = {ln.name for ln in plan.lanes}
    assert {"translate_r1", "table_triage_r1", "ocr", "ocr2"} <= names
    assert not names & {"curate_r1", "repack_r1", "translate_b1"}


def test_a_legacy_mission_is_never_touched_by_the_sync(tmp_path, monkeypatch):
    path = _mission(tmp_path)
    before = path.read_text()
    monkeypatch.setattr(T, "WORKDIR", str(tmp_path))
    monkeypatch.setattr(T, "box_active", lambda endpoint=T.BOX: "anything")
    T.sync_fleet_models()
    assert path.read_text() == before


def test_the_transition_writes_the_union_and_assignments_while_stopped(
    tmp_path, monkeypatch
):
    path = _mission(tmp_path)
    m = json.loads(path.read_text())
    m["config"]["llmvp_domains"] = _domains("qwen3-next-80b-a3", "ocr")
    path.write_text(json.dumps(m))
    monkeypatch.setattr(T, "WORKDIR", str(tmp_path))
    monkeypatch.setattr(T, "loop_pids", lambda: [])
    monkeypatch.setattr(
        FT,
        "live_models",
        lambda: {"mac": "muse-glimmer-30b-mac", "box": "gemma-4-12b-3060"},
    )
    T.write_fleet(union=True, assign=["figtext:mac:1"])
    fleet = json.loads(path.read_text())["config"]["fleet"]
    assert fleet["lanes"]["figtext"] == {"local": 3, "mac": 1}
    names = {ln.name for ln in F.desired_lanes(fleet, local_endpoint="x").lanes}
    assert {"figtext_mac1", "table_triage_r1", "translate_r1", "repack_r1"} <= names
    T.write_fleet(union=False, assign=["figtext:mac:0"])
    fleet = json.loads(path.read_text())["config"]["fleet"]
    assert "figtext_mac1" not in {
        ln.name for ln in F.desired_lanes(fleet, local_endpoint="x").lanes
    }
