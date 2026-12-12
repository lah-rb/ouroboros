"""`ouroboros.py llmvp peek` — the client of LLMVP's peek query (2026-12-02)."""

from __future__ import annotations

from types import SimpleNamespace

from agent import llmvp_cli


def _row(key="ouro-1", state="generating", thinking="", answer="", now="thinking"):
    return {
        "requestId": key,
        "key": key,
        "state": state,
        "elapsedSeconds": 12.0,
        "now": now,
        "thinking": thinking,
        "answer": answer,
        "thinkingChars": len(thinking),
        "answerChars": len(answer),
        "rawChars": len(thinking) + len(answer),
    }


def _args(**kw):
    base = dict(
        endpoint="http://x/graphql",
        request_id=None,
        tail=None,
        recent=False,
        follow=False,
        interval=0.0,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_one_shot_prints_each_row(monkeypatch, capsys):
    sent = {}

    def fake(endpoint, query, variables=None):
        sent.update(variables or {})
        return {"peek": [_row(thinking="planning the parser", answer="")]}

    monkeypatch.setattr(llmvp_cli, "_llmvp_graphql", fake)
    llmvp_cli.cmd_llmvp_peek(_args(tail=200))
    out = capsys.readouterr().out
    assert "ouro-1  generating" in out and "now=thinking" in out
    assert "[thinking]\nplanning the parser" in out and "[answer]" not in out
    assert sent == {"id": None, "tail": 200, "recent": False}


def test_one_shot_with_nothing_in_flight(monkeypatch, capsys):
    monkeypatch.setattr(llmvp_cli, "_llmvp_graphql", lambda *a, **k: {"peek": []})
    llmvp_cli.cmd_llmvp_peek(_args())
    assert "nothing in flight" in capsys.readouterr().out


def test_follow_prints_only_new_text_and_stops_when_the_request_ends(
    monkeypatch, capsys
):
    reads = iter(
        [
            {"peek": [_row(thinking="abc")]},
            {"peek": [_row(thinking="abcdef")]},
            {
                "peek": [
                    _row(state="completed", thinking="abcdef", answer="X", now="answer")
                ]
            },
        ]
    )
    monkeypatch.setattr(llmvp_cli, "_llmvp_graphql", lambda *a, **k: next(reads))
    monkeypatch.setattr("time.sleep", lambda s: None)
    llmvp_cli.cmd_llmvp_peek(_args(follow=True, request_id="ouro-1"))
    out = capsys.readouterr().out
    assert out.count("── ouro-1  generating") == 1
    body = out.split("chars\n", 1)[1]
    assert body.startswith("abcdef")  # "abc" once, then only "def"
    assert "\n[answer]\nX" in body and body.rstrip().endswith("── ouro-1 completed")
