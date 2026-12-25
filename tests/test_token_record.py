"""The token record on the agent's side: the reference of a turn's sidecar comes with the reply, is stored with the
turn, and `history show --tokens` reads the file (2026-12-25).

The sidecar is LLMVP's (llmvp/inference/token_record.py, the one module that writes and reads the layout); it lives on
the host that served the turn, so the row says where and which file, and the reader works there.
"""

from __future__ import annotations

import argparse
import asyncio

import numpy as np
import pytest

from agent.effects.inference import (
    COMPLETION_QUERY,
    SESSION_COMPLETION_QUERY,
    InferenceEffect,
)
from agent.effects.protocol import InferenceResult, TokenRecordRef
from agent.history import reader
from agent.history.cli import cmd_history
from agent.history.replay import replay
from agent.history.store import HistoryStore
from agent.trace import InferenceCall, build_inference_call

REF = {"path": "/srv/logs/token_records/a.npz", "sha256": "ab" * 32, "tokens": 3}


class _Resp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class _Client:
    def __init__(self, data):
        self.data = data

    async def post(self, url, json=None, **kw):
        return _Resp(self.data)


def _ask(data, key="completion"):
    eff = InferenceEffect(endpoint="http://unused")
    return asyncio.run(
        eff._request_once_with_watchdog(_Client(data), {"query": "q"}, key)
    )


# ── the reply ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("query", [COMPLETION_QUERY, SESSION_COMPLETION_QUERY])
def test_both_queries_ask_for_the_reference(query):
    assert "tokenRecord { path sha256 tokens }" in " ".join(query.split())


@pytest.mark.parametrize("key", ["completion", "sessionCompletion"])
def test_the_reply_is_read_with_its_reference(key):
    body = {"text": "ok", "tokensGenerated": 3, "tokenRecord": REF}
    assert _ask({"data": {key: body}}, key).token_record == TokenRecordRef(**REF)
    body["tokenRecord"] = None
    assert _ask({"data": {key: body}}, key).token_record is None


def test_a_degenerate_abort_brings_its_reference():
    ext = {"code": "DEGENERATE", "reason": "a loop", "tokens_generated": 3}
    r = _ask({"errors": [{"message": "m", "extensions": {**ext, "token_record": REF}}]})
    assert r.degenerate and r.token_record == TokenRecordRef(**REF)
    r = _ask({"errors": [{"message": "m", "extensions": ext}]})
    assert r.degenerate and r.token_record is None


# ── the turn ─────────────────────────────────────────────────────────────────


def _call(result):
    return build_inference_call(
        result,
        prompt="p",
        response_text="r",
        thinking="",
        wall_ms=1.0,
        config_overrides=None,
        purpose="step_inference",
    )


def _store(tmp_path, *events) -> str:
    (tmp_path / ".agent").mkdir(exist_ok=True)
    store = HistoryStore(str(tmp_path), "m1", "full")
    for e in events:
        store.ingest(e)
    asyncio.run(store.close("completed"))
    return str(tmp_path / ".agent")


def _result(ref) -> InferenceResult:
    return InferenceResult(text="r", tokens_generated=3, token_record=ref)


def test_the_turn_stores_the_reference_in_columns_of_its_own(tmp_path):
    agent_dir = _store(
        tmp_path, _call(_result(TokenRecordRef(**REF))), _call(_result(None))
    )
    with_ref, without = reader.load_turns(agent_dir)
    assert with_ref["token_record_path"] == REF["path"]
    assert with_ref["token_record_sha256"] == REF["sha256"]
    assert with_ref["token_record_tokens"] == 3
    assert not without.get("token_record_path")
    from agent.history.schema import SCHEMA_VERSION, TURNS_SCHEMA

    assert SCHEMA_VERSION == 4
    assert {f"token_record_{k}" for k in REF} <= set(TURNS_SCHEMA.names)


def test_a_replay_stores_the_new_generations_reference(tmp_path):
    class Fake:
        def __init__(self, endpoint):
            pass

        async def run_inference(self, prompt, overrides=None, **kw):
            return _result(TokenRecordRef(**{**REF, "path": "/srv/new.npz"}))

    agent_dir = _store(
        tmp_path,
        InferenceCall(
            mission_id="m1",
            prompt_content="P",
            response_content="R",
            token_record_path="/srv/old.npz",
        ),
    )
    (orig,) = reader.load_turns(agent_dir)
    (r,) = replay(str(tmp_path), orig["turn_id"], inference_factory=Fake)
    paths = {t["turn_id"]: t["token_record_path"] for t in reader.load_turns(agent_dir)}
    assert paths == {orig["turn_id"]: "/srv/old.npz", r.new_turn_id: "/srv/new.npz"}


# ── history show --tokens ────────────────────────────────────────────────────

N_VOCAB = 50
PIECES = {t: f"w{t}".encode() for t in range(N_VOCAB)} | {7: b"\n", 9: b"\xf0\x9f"}


def _sidecar(tmp_path) -> TokenRecordRef:
    """Four rows: the likeliest token, the second likeliest, the least likely of the vocabulary, the end token."""
    from agent.paths import llmvp_lib

    tr = llmvp_lib("inference/token_record")
    store = tr.TokenRecordStore(
        tmp_path / "token_records",
        always=[
            tr.Always("end_of_turn", "w2", 2),
            tr.Always("code_fence", "```", None, "2 tokens"),
        ],
        piece_of=PIECES.__getitem__,
        model={"name": "small-model"},
        strict=True,
    )
    rec = store.open(
        request_id="ouro-1",
        stream_id="s1",
        cached_ids=[1, 2],
        cached=2,
        head=2,
        prompt_ids=[3, 4],
        max_tokens=10,
        sampler={"temp": 0.6},
    )
    logits = np.arange(N_VOCAB, dtype=np.float32)[::-1].copy()  # id 0 is likeliest
    for tok in (0, 1, 49, 2):
        rec.add(logits, tok)
    store.close(rec, generated=3, reason="completed", error=None, by_end_token=True)
    store.stop()
    return rec.ref


def _show(tmp_path, capsys, *argv) -> str:
    from agent.history.cli import add_history_parser

    p = argparse.ArgumentParser()
    add_history_parser(p.add_subparsers())
    cmd_history(
        p.parse_args(["history", "show", *argv, "--working-dir", str(tmp_path)])
    )
    return capsys.readouterr().out


def _rows(out: str) -> list[int]:
    """The positions printed."""
    return [int(ln.split()[0]) for ln in out.splitlines() if ln[:6].strip().isdigit()]


def test_show_tokens_prints_the_record(tmp_path, capsys):
    _store(tmp_path, _call(_result(_sidecar(tmp_path))))
    out = _show(tmp_path, capsys, "1", "--tokens")
    assert _rows(out) == [0, 1, 2, 3]
    assert "PROMPT" not in out, "the record, not the turn's text"
    assert "small-model" in out and "4 tokens (2 cached)" in out
    assert "3 generated" in out and "completed" in out
    line = next(ln for ln in out.splitlines() if ln.split()[:1] == ["1"])
    # position, id, text, probability, rank, the alternatives, the always-recorded
    assert line.split()[:5] == ["1", "1", "'w1'", "0.2325", "2"]
    assert "0.6321 'w0'" in line and "end_of_turn 0.0855" in line
    assert "code_fence" not in line and "code_fence: not recorded (2 tokens)" in out
    last = next(ln for ln in out.splitlines() if ln.split()[:1] == ["2"])
    assert last.split()[4] == "50" and "e-22" in last.split()[3], "not a guess"


@pytest.mark.parametrize(
    "argv, rows",
    [
        (["--rank-above", "1"], [1, 2, 3]),
        (["--rank-above", "20"], [2]),
        (["--prob-below", "0.1"], [2, 3]),
        (["--range", "1:3"], [1, 2]),
        (["--range", ":2"], [0, 1]),
        (["--range=-1:"], [3]),
        (["--range", "0:3", "--rank-above", "1", "--prob-below", "1e-9"], [1, 2]),
    ],
)
def test_the_filters_find_a_slip(tmp_path, capsys, argv, rows):
    _store(tmp_path, _call(_result(_sidecar(tmp_path))))
    out = _show(tmp_path, capsys, "1", "--tokens", *argv)
    assert _rows(out) == rows
    assert f"{len(rows)} of 4 rows" in out


def test_top_bounds_the_alternatives(tmp_path, capsys):
    _store(tmp_path, _call(_result(_sidecar(tmp_path))))
    out = _show(tmp_path, capsys, "1", "--tokens", "--top", "1")
    assert "'w0'" in out and "'w3'" not in out


def test_a_file_that_kept_no_rows_says_why(tmp_path, capsys):
    from agent.paths import llmvp_lib

    tr = llmvp_lib("inference/token_record")
    store = tr.TokenRecordStore(
        tmp_path / "t", always=[], piece_of=PIECES.__getitem__, model={}, strict=True
    )
    rec = store.open(
        request_id="r", stream_id="s", cached_ids=[1, -101], cached=2, head=1,
        prompt_ids=[3], max_tokens=5, sampler={},
    )  # fmt: skip
    rec.add(np.zeros(N_VOCAB, np.float32), 3)
    store.close(rec, generated=1, reason="length", error=None, by_end_token=False)
    store.stop()
    _store(tmp_path, _call(_result(TokenRecordRef(**rec.ref.as_dict()))))
    out = _show(tmp_path, capsys, "1", "--tokens")
    assert "NOT RECORDED" in out and "image" in out and _rows(out) == []


def test_what_cannot_be_shown_says_why(tmp_path, capsys):
    ref = _sidecar(tmp_path)
    gone = TokenRecordRef(path="/srv/gone.npz", sha256="00", tokens=3)
    other = TokenRecordRef(path=ref.path, sha256="00", tokens=3)
    _store(tmp_path, *(_call(_result(r)) for r in (None, gone, other)))
    for turn, why in (
        ("1", "no token record"), ("2", "serving host"), ("3", "sha256")):  # fmt: skip
        with pytest.raises(SystemExit):
            _show(tmp_path, capsys, turn, "--tokens")
        assert why in capsys.readouterr().out
    with pytest.raises(SystemExit):
        _show(tmp_path, capsys, "3", "--rank-above", "3")
    assert "--tokens" in capsys.readouterr().out
