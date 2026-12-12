"""tools/transition_3060.py --wait-reviewed: the Mac leaves its review seat
only once the papers it was given have a verdict or are parked.
"""

from __future__ import annotations

import tools.transition_3060 as t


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


def test_the_pause_is_read_from_the_mission_state_not_the_status_printout(
    tmp_path, monkeypatch
):
    import json as _j
    from pathlib import Path

    from agent.persistence.manager import mission_path

    monkeypatch.setattr(t, "WORKDIR", str(tmp_path))
    assert t.mission_status() == ""  # no state file yet
    path = Path(mission_path(str(tmp_path)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_j.dumps({"id": "m", "status": "paused"}))
    assert t.mission_status() == "paused"
