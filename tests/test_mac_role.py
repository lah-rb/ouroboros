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
