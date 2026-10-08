"""The Mac's lanes follow the model it has loaded (tools/transition_3060).

2026-10-07: with translation dry, the Mac moves from muse (translation + table
triage) to the 256k qwen3-next for reviews. A later restart must not build
muse lanes against a qwen3-next Mac, so every start reads the Mac's state.
"""

from __future__ import annotations

import json

import pytest

import tools.transition_3060 as t


@pytest.mark.parametrize(
    "active, expected",
    [
        ("qwen3-next-80b-a3", {"OUROBOROS_REMOTE_CURATE_LANES": "1",
                               "OUROBOROS_REMOTE_TRANSLATE_LANES": "0",
                               "OUROBOROS_REMOTE_TABLE_TRIAGE_LANES": "0"}),
        ("muse-glimmer-30b-mac", {}),
    ],
)  # fmt: skip
def test_the_mac_lanes_follow_its_loaded_model(monkeypatch, active, expected):
    monkeypatch.setattr(t, "box_active", lambda endpoint=t.BOX: active)
    assert t.mac_role_env() == expected


def test_an_unreachable_mac_gets_no_lanes(monkeypatch):
    def down(endpoint=t.BOX):
        raise OSError("connection refused")

    monkeypatch.setattr(t, "box_active", down)
    env = t.mac_role_env()
    assert set(env.values()) == {"0"} and len(env) == 3


def test_the_review_route_is_written_only_while_the_mission_is_stopped(
    tmp_path, monkeypatch
):
    agent = tmp_path / ".agent"
    agent.mkdir()
    mission = {"config": {"llmvp_domains": {"curate_remote": {
        "model": "muse-glimmer-30b-mac", "endpoint": "http://mac:8008/graphql",
        "seat_tokens": 32768, "seats": 1}}}}  # fmt: skip
    (agent / "mission.json").write_text(json.dumps(mission))
    monkeypatch.setattr(t, "WORKDIR", str(tmp_path))
    monkeypatch.setattr(t, "loop_pids", lambda: [123])
    with pytest.raises(RuntimeError):
        t.set_curate_remote("qwen3-next-80b-a3", 262144)
    monkeypatch.setattr(t, "loop_pids", lambda: [])
    t.set_curate_remote("qwen3-next-80b-a3", 262144)
    route = json.loads((agent / "mission.json").read_text())["config"]["llmvp_domains"][
        "curate_remote"
    ]
    assert route == {"model": "qwen3-next-80b-a3", "endpoint": "http://mac:8008/graphql",
                     "seat_tokens": 262144, "seats": 1}  # fmt: skip
    assert list(agent.glob("mission.json.bak-*")), "a backup is kept"


@pytest.mark.parametrize("profile", sorted(t.PROFILES))
def test_the_mac_role_overrides_common_env_on_every_profile(monkeypatch, profile):
    """dict(**COMMON_ENV, **mac_role_env()) raised on the shared keys and left
    the mission down after the 2026-10-07 transition."""
    monkeypatch.setattr(t, "box_active", lambda endpoint=t.BOX: "qwen3-next-80b-a3")
    env = t.mission_env(profile)
    assert env["OUROBOROS_REMOTE_CURATE_LANES"] == "1"
    assert env["OUROBOROS_REMOTE_TRANSLATE_LANES"] == "0"
    assert env["OUROBOROS_REMOTE_TABLE_TRIAGE_LANES"] == "0"
    assert env["OUROBOROS_FIGTEXT_LANES"] == t.COMMON_ENV["OUROBOROS_FIGTEXT_LANES"]


def test_wait_reviewed_returns_once_every_paper_has_a_verdict_or_park(monkeypatch):
    states = iter([
        {"a": "accepted", "b": "", "c": ""},
        {"a": "accepted", "b": "denied", "c": "parked"},
    ])  # fmt: skip
    slept = []
    monkeypatch.setattr(t, "reviewed", lambda keys: next(states))
    monkeypatch.setattr(t.time, "sleep", lambda s: slept.append(s))
    t.wait_reviewed(["a", "b", "c"], poll_s=5)
    assert slept == [5]


def test_wait_reviewed_gives_up_after_the_cap(monkeypatch):
    clock = iter([0.0, 10.0, 10_000.0])
    monkeypatch.setattr(t, "reviewed", lambda keys: {"a": ""})
    monkeypatch.setattr(t.time, "time", lambda: next(clock))
    monkeypatch.setattr(t.time, "sleep", lambda s: None)
    t.wait_reviewed(["a"], poll_s=1, max_h=1.0)  # returns instead of looping


def test_reviewed_reads_verdicts_parks_and_pending(tmp_path, monkeypatch):
    import json as _j

    db = tmp_path / "databank"
    db.mkdir()
    rows = [
        {"paper_key": "a", "review_status": "accepted"},
        {"paper_key": "b", "extraction_status": "curate_oversize"},
        {"paper_key": "c", "extraction_status": "extracted"},
    ]
    (db / "papers.jsonl").write_text("".join(_j.dumps(r) + "\n" for r in rows))
    (db / "extraction.jsonl").write_text("")
    monkeypatch.setattr(t, "WORKDIR", str(tmp_path))
    assert t.reviewed(["a", "b", "c", "z"]) == {
        "a": "accepted",
        "b": "parked",
        "c": "",
        "z": "missing",
    }
