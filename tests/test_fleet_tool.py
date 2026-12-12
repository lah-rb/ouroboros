"""tools/fleet.py and the transition's fleet writes (symmetric lanes P2).

A transition records the hosts' loaded models in the fleet block and sets
assignments; every write happens only while the mission is stopped, with a
backup.
"""

from __future__ import annotations

import json

import pytest

import tools.fleet as FT
import tools.transition_3060 as T
from agent.scheduler import fleet as F
from tests.test_fleet import _domains

#: one state's lane-count knobs: the Mac reviews (qwen3-next), the box reads OCR
_KNOBS = {
    "OUROBOROS_OCR_LANES": "2",
    "OUROBOROS_REMOTE_CURATE_LANES": "1",
    "OUROBOROS_REMOTE_TRANSLATE_LANES": "0",
    "OUROBOROS_REMOTE_TABLE_TRIAGE_LANES": "0",
    "OUROBOROS_REMOTE_REPACK_LANES": "0",
    "OUROBOROS_BOX_TRANSLATE_LANES": "0",
}


def _all_routes_fleet() -> dict:
    """A fleet assigning every remote route's lanes: each host's LOADED model
    decides which of them run (its catalog drains)."""
    fleet = F.derive_fleet(_KNOBS, _domains("qwen3-next-80b-a3", "ocr"))
    lanes = fleet["lanes"]
    lanes.setdefault("translate", {}).update(mac=1, box=1)
    lanes.setdefault("table_triage", {})["mac"] = 1
    lanes.setdefault("repack", {})["box"] = 1
    return fleet


def _mission(tmp_path, fleet=None):
    (tmp_path / ".agent").mkdir(exist_ok=True)
    cfg = {"llmvp_domains": _domains("qwen3-next-80b-a3", "repack")}
    if fleet is not None:
        cfg["fleet"] = fleet
    (tmp_path / ".agent" / "mission.json").write_text(json.dumps({"config": cfg}))
    return tmp_path / ".agent" / "mission.json"


def test_write_only_while_the_mission_is_stopped(tmp_path, monkeypatch):
    path = _mission(tmp_path)
    fleet = FT.derived_fleet(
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


def test_the_derived_fleet_carries_the_loaded_models(monkeypatch):
    for k, v in _KNOBS.items():
        monkeypatch.setenv(k, v)
    fleet = FT.derived_fleet(
        _domains("qwen3-next-80b-a3", "ocr"),
        {"mac": "muse-glimmer-30b-mac", "box": "paddle-ocr-vl-3060", "x": "y"},
    )
    assert fleet["hosts"]["mac"]["model"] == "muse-glimmer-30b-mac"
    assert fleet["hosts"]["box"]["model"] == "paddle-ocr-vl-3060"
    assert "x" not in fleet["hosts"]
    assert fleet["lanes"]["ocr"] == {"box": 2}


def test_a_transition_records_the_loaded_models(tmp_path, monkeypatch):
    # the live mission keeps EVERY route (ocr included) whatever the profile
    path = _mission(tmp_path, _all_routes_fleet())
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
    assert list((tmp_path / ".agent").glob("mission.json.bak-*")), "a backup is kept"
    plan = F.desired_lanes(
        json.loads(path.read_text())["config"]["fleet"], local_endpoint="x"
    )
    names = {ln.name for ln in plan.lanes}
    assert {"translate_r1", "table_triage_r1", "ocr", "ocr2"} <= names
    assert not names & {"curate_r1", "repack_r1", "translate_b1"}


def test_a_mission_without_a_fleet_block_is_never_touched_by_the_sync(
    tmp_path, monkeypatch
):
    path = _mission(tmp_path)
    before = path.read_text()
    monkeypatch.setattr(T, "WORKDIR", str(tmp_path))
    monkeypatch.setattr(T, "box_active", lambda endpoint=T.BOX: "anything")
    T.sync_fleet_models()
    assert path.read_text() == before


def test_the_transition_writes_assignments_while_stopped(tmp_path, monkeypatch):
    fleet = _all_routes_fleet()
    fleet["hosts"]["mac"]["model"] = "muse-glimmer-30b-mac"
    path = _mission(tmp_path, fleet)
    monkeypatch.setattr(T, "WORKDIR", str(tmp_path))
    monkeypatch.setattr(T, "loop_pids", lambda: [123])
    with pytest.raises(SystemExit, match="running"):
        T.write_fleet(["figtext:mac:1"])
    monkeypatch.setattr(T, "loop_pids", lambda: [])
    T.write_fleet(["figtext:mac:1"])
    fleet = json.loads(path.read_text())["config"]["fleet"]
    assert fleet["lanes"]["figtext"]["mac"] == 1
    names = {ln.name for ln in F.desired_lanes(fleet, local_endpoint="x").lanes}
    assert "figtext_mac1" in names
    T.write_fleet(["figtext:mac:0"])
    fleet = json.loads(path.read_text())["config"]["fleet"]
    assert "figtext_mac1" not in {
        ln.name for ln in F.desired_lanes(fleet, local_endpoint="x").lanes
    }
