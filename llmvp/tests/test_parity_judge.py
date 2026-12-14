"""The parity scenario's reasoning efforts and its blind character judge (D23, 2026-12-04)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from onboarding import parity


def test_the_efforts_are_off_middle_top():
    assert parity.REASONING_EFFORTS == (0, 50, 100)


def _traces():
    return {
        f"effort {e}": {"raw": f"trace at {e}", "reasoning_tokens": e * 3}
        for e in parity.REASONING_EFFORTS
    }


def test_the_judge_sees_no_effort_and_maps_labels_back(monkeypatch):
    seen = {}

    def fake_run(cmd, input, **kw):
        prompt = input.decode()
        seen["prompt"] = prompt
        # the judge sees traces and labels, never an effort or a token count
        assert "effort 0" not in prompt and "reasoning_tokens" not in prompt
        # score each label by the trace it was shown, so the mapping is checkable
        scores = {}
        for lab in "ABC":
            body = prompt.split(f"=== Trace {lab} ===\n", 1)[1].split("\n", 1)[0]
            e = int(body.split()[-1])
            scores[lab] = {"depth": {0: 1, 50: 3, 100: 5}[e], "verification": 1,
                           "structure": 1, "focus": 1, "character": f"c{e}"}  # fmt: skip
        reply = {"traces": scores, "differ_in": "length", "summary": "s"}
        return SimpleNamespace(stdout=json.dumps(reply).encode(), returncode=0)

    monkeypatch.setattr(parity.subprocess, "run", fake_run)
    out = parity.judge_character(_traces(), "some-config")
    assert out["by_effort"]["effort 0"]["depth"] == 1
    assert out["by_effort"]["effort 50"]["depth"] == 3
    assert out["by_effort"]["effort 100"]["depth"] == 5
    assert out["differ_in"] == "length"
    # the order is fixed per config, so reruns compare
    assert (
        parity.judge_character(_traces(), "some-config")["label_effort"]
        == out["label_effort"]
    )


def test_an_unparseable_reply_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(
        parity.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(stdout=b"no json here", returncode=0),
    )
    out = parity.judge_character(_traces(), "x")
    assert "error" in out


def test_the_judge_runs_in_an_empty_directory_it_removes(monkeypatch):
    """The judge gets a working directory of its own, with nothing in it, and
    the directory is gone when the call returns: every call used to leave one
    behind (1,200 of them in the temporary directory by 2026-12-13)."""
    import os

    seen = {}

    def fake_run(cmd, input, capture_output, timeout, cwd):
        seen["cwd"] = cwd
        seen["empty_while_running"] = os.path.isdir(cwd) and not os.listdir(cwd)
        return type("R", (), {"stdout": b"{}"})()

    monkeypatch.setattr(parity.subprocess, "run", fake_run)
    parity.judge_character(_traces(), "some-config")
    assert seen["empty_while_running"]
    assert not os.path.exists(seen["cwd"])
