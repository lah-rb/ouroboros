"""The token record on the agent's side: the reference of a turn's sidecar comes with the reply, is stored with the
turn, and `history show --tokens` reads the file (2026-12-25).

The sidecar is LLMVP's (llmvp/inference/token_record.py, the one module that writes and reads the layout); it lives on
the host that served the turn, so the row says where and which file, and the reader works there.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

import numpy as np
import pytest

from agent.effects.inference import (
    COMPLETION_QUERY,
    SESSION_COMPLETION_QUERY,
    VISION_MUTATION,
    InferenceEffect,
)
from agent.effects.protocol import InferenceResult, TokenRecordRef
from agent.history import reader
from agent.history.cli import cmd_history
from agent.history.replay import replay
from agent.history.store import HistoryStore
from agent.trace import InferenceCall, build_inference_call, step_context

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


@pytest.mark.parametrize(
    "query", [COMPLETION_QUERY, SESSION_COMPLETION_QUERY, VISION_MUTATION]
)
def test_every_query_asks_for_the_reference_or_why_there_is_none(query):
    asked = " ".join(query.split())
    assert "tokenRecord { path sha256 tokens }" in asked and "noTokenRecord" in asked


@pytest.mark.parametrize("key", ["completion", "sessionCompletion", "visionCompletion"])
def test_the_reply_is_read_with_its_reference(key):
    body = {"text": "ok", "tokensGenerated": 3, "tokenRecord": REF}
    assert _ask({"data": {key: body}}, key).token_record == TokenRecordRef(**REF)
    body.update(tokenRecord=None, noTokenRecord="OFF")
    r = _ask({"data": {key: body}}, key)
    assert r.token_record is None and r.no_token_record == "OFF"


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
    (tmp_path / ".agent").mkdir(parents=True, exist_ok=True)
    store = HistoryStore(str(tmp_path), "m1", "full")
    for e in events:
        store.ingest(e)
    asyncio.run(store.close("completed"))
    return str(tmp_path / ".agent")


def _result(ref) -> InferenceResult:
    why = None if ref else "OFF"
    return InferenceResult(
        text="r", tokens_generated=3, token_record=ref, no_token_record=why
    )


def test_the_turn_stores_the_reference_in_columns_of_its_own(tmp_path):
    agent_dir = _store(
        tmp_path, _call(_result(TokenRecordRef(**REF))), _call(_result(None))
    )
    with_ref, without = reader.load_turns(agent_dir)
    assert with_ref["token_record_path"] == REF["path"]
    assert with_ref["token_record_sha256"] == REF["sha256"]
    assert with_ref["token_record_tokens"] == 3
    assert not without.get("token_record_path")
    assert without["token_record_absent"] == "OFF"
    assert not with_ref.get("token_record_absent")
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


def test_what_cannot_be_shown_says_why(tmp_path, capsys):
    ref = _sidecar(tmp_path)
    gone = TokenRecordRef(path="/srv/gone.npz", sha256="00", tokens=3)
    other = TokenRecordRef(path=ref.path, sha256="00", tokens=3)
    _store(tmp_path, *(_call(_result(r)) for r in (None, gone, other)))
    for turn, why in (
        ("1", "no token record: OFF"), ("2", "serving host"), ("3", "sha256")):  # fmt: skip
        with pytest.raises(SystemExit):
            _show(tmp_path, capsys, turn, "--tokens")
        assert why in capsys.readouterr().out
    with pytest.raises(SystemExit):
        _show(tmp_path, capsys, "3", "--rank-above", "3")
    assert "--tokens" in capsys.readouterr().out


def test_a_vision_call_is_a_turn_that_says_why_it_has_no_record(tmp_path):
    """Stored as every other inference call of a step is (the operator, 2026-12-25: "Bring the vision query in line.").
    The call carries no id, so its thinking is not asked for: the server's most recent is another request's.
    """
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(tmp_path))
    events = []

    class Server:
        async def run_vision(self, prompt, image_path, **kw):
            return InferenceResult(
                text="a map", tokens_generated=3, generated_tokens=3, prompt_tokens=900, no_token_record="IMAGE")  # fmt: skip

    async def emit(event):
        events.append(event)

    async def no_thinking(*a, **k):
        raise AssertionError("another request's thinking")

    fx._get_inference = lambda domain="": Server()
    fx.emit_trace, fx.fetch_thinking = emit, no_thinking
    assert fx.capture_thinking

    async def ask():
        return await fx.run_vision(
            "What is this?", "/x/fig.png", model="m", max_tokens=50, effort=0
        )

    async def both():
        await ask()  # outside a step nothing is stored
        with step_context("m1", 2, "triage", "look"):
            return await ask()

    assert asyncio.run(both()).text == "a map"
    (call,) = events
    (row,) = reader.load_turns(_store(tmp_path / "ws", call))
    got = {k: row.get(k) for k in ("purpose", "mission_id", "step", "prompt_content", "response_content", "model", "effort", "max_tokens", "generated_tokens", "token_record_absent", "token_record_path")}  # fmt: skip
    assert got == {
        "purpose": "vision_inference", "mission_id": "m1", "step": "look", "prompt_content": "What is this?",
        "response_content": "a map", "model": "m", "effort": 0, "max_tokens": 50, "generated_tokens": 3,
        "token_record_absent": "IMAGE", "token_record_path": None}  # fmt: skip
    # the row has no image, so the call cannot be asked again from it
    with pytest.raises(ValueError, match="vision call"):
        replay(str(tmp_path / "ws"), row["turn_id"])


# ── who asked ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("session", [False, True])
def test_a_call_says_which_mission_and_turn_it_is_for(tmp_path, session):
    """The turn's id is minted before the call, sent with it and kept by the row, so the server's file names the turn
    even when no reply ever says where the file is."""
    eff = InferenceEffect(endpoint="http://unused")
    sent = []

    async def answer(client, body, **kw):
        sent.append(body["variables"]["request"])
        return InferenceResult(text="ok", tokens_generated=1)

    async def fit(prompt, *a, **k):
        return prompt

    eff._request_with_health_watchdog, eff.fit_prompt = answer, fit

    async def ask():
        if session:
            return await eff.session_turn("s1", "p")
        return await eff.run_inference("p")

    async def both():
        with step_context("m1", 4, "design", "draft"):
            result = await ask()
            return result, _call(result), await ask()

    result, call, again = asyncio.run(both())
    who = sent[0]["askedBy"]
    assert who == {"missionId": "m1", "turnId": result.turn_id, "cycle": 4, "flow": "design", "step": "draft"}  # fmt: skip
    assert len(result.turn_id) == 16 and again.turn_id != result.turn_id
    (row,) = reader.load_turns(_store(tmp_path, call))
    assert row["turn_id"] == result.turn_id == row["_history"]["turn_id"]
    outside = asyncio.run(ask())
    assert "askedBy" not in sent[-1] and outside.turn_id == ""


def test_two_rows_never_share_an_id(tmp_path):
    """One result traced twice: the reader keeps one row an id, so the second mints its own."""
    call = _call(InferenceResult(text="r", tokens_generated=1, turn_id="a" * 16))
    rows = reader.load_turns(_store(tmp_path, call, call))
    ids = [r["turn_id"] for r in rows]
    assert len(set(ids)) == 2 and ids[0] == "a" * 16


def test_a_replay_asks_as_the_turn_it_replays(tmp_path):
    seen = []

    class Fake:
        def __init__(self, endpoint):
            pass

        async def run_inference(self, prompt, overrides=None, **kw):
            from agent.trace import get_step_context

            seen.append(get_step_context())
            return _result(None)

    agent_dir = _store(tmp_path, InferenceCall(mission_id="m1", flow="f", step="s", prompt_content="P"))  # fmt: skip
    replay(str(tmp_path), reader.load_turns(agent_dir)[0]["turn_id"], inference_factory=Fake)  # fmt: skip
    assert (seen[0]["mission_id"], seen[0]["flow"]) == ("m1", "f")


# ── a mission's records, listed and deleted ──────────────────────────────────


def _record(root, rid, mission="m1", turn="t", tokens=(0, 1)) -> TokenRecordRef:
    from agent.paths import llmvp_lib

    tr = llmvp_lib("inference/token_record")
    store = tr.TokenRecordStore(
        root / "token_records", always=[], piece_of=PIECES.__getitem__, model={}
    )
    rec = store.open(
        request_id=rid, stream_id=rid, cached_ids=[], cached=0, head=0,
        prompt_ids=[3], max_tokens=9, sampler={},
        asked_by=tr.AskedBy(mission_id=mission, turn_id=turn),
    )  # fmt: skip
    for tok in tokens:
        rec.add(np.arange(N_VOCAB, dtype=np.float32), tok)
    store.close(rec, generated=len(tokens), reason="completed", error=None, by_end_token=False)  # fmt: skip
    store.stop()
    return TokenRecordRef(**rec.ref.as_dict())


def _mission(tmp_path):
    """A mission of five turns: a record here, one whose file is gone, one tampered with, one on another host, one kept
    off. Beside them on the server: a cancelled request's of the mission, and another mission's.
    """
    here, gone, changed = (_record(tmp_path, r) for r in ("here", "gone", "changed"))
    os.unlink(gone.path)
    with open(changed.path, "ab") as f:
        f.write(b"x")
    far = TokenRecordRef(path="/srv/far/token_records/20261225/f.npz", sha256="cd", tokens=9)  # fmt: skip
    lost = _record(tmp_path, "cancelled", turn="never-stored")
    other = _record(tmp_path, "other", mission="m2")
    calls = []
    for ref in (here, gone, changed, far, None):
        with step_context("m1", 1, "f", "s"):
            c = _call(_result(ref))
        c.endpoint = "http://far.example/graphql" if ref is far else "http://localhost:8008/graphql"  # fmt: skip
        calls.append(c)
    _store(tmp_path, *calls)
    return {"here": here, "gone": gone, "changed": changed, "far": far, "lost": lost, "other": other}  # fmt: skip


def _records(tmp_path, capsys, *argv, where=None) -> str:
    from agent.history.cli import add_history_parser

    p = argparse.ArgumentParser()
    add_history_parser(p.add_subparsers())
    where = where or ["--working-dir", str(tmp_path)]
    cmd_history(p.parse_args(["history", "records", *argv, *where]))
    return capsys.readouterr().out


def _left(refs) -> set:
    return {k for k, r in refs.items() if os.path.exists(r.path)}


def _state(out, ref) -> str:
    return next(ln.split()[0] for ln in out.splitlines() if ln.endswith(ref.path))


def test_the_listing_says_where_each_record_stands_and_touches_nothing(tmp_path, capsys):  # fmt: skip
    refs = _mission(tmp_path)
    before = _left(refs)
    out = _records(tmp_path, capsys)
    got = {k: _state(out, refs[k]) for k in ("here", "gone", "changed", "far", "lost")}
    assert got == {"here": "here", "gone": "gone", "changed": "changed", "far": "elsewhere", "lost": "here"}  # fmt: skip
    assert refs["other"].path not in out, "another mission's"
    size = os.path.getsize(refs["here"].path)
    line = next(ln for ln in out.splitlines() if ln.endswith(refs["here"].path))
    assert str(size) in line.replace(",", "").split()
    lost = next(ln for ln in out.splitlines() if ln.endswith(refs["lost"].path))
    assert "no turn" in lost
    assert "far.example" in out and "nothing deleted" in out and "--delete" in out
    assert _left(refs) == before == {"here", "changed", "lost", "other"}


def test_delete_removes_what_it_listed_and_refuses_a_changed_file(tmp_path, capsys):
    refs = _mission(tmp_path)
    keep = Path(refs["here"].path).parent
    (keep / "a_note.txt").write_text("the operator's")
    out = _records(tmp_path, capsys, "--delete")
    assert _left(refs) == {"changed", "other"}
    assert "deleted 2 files" in out and "refused" in out
    assert refs["changed"].path in out.split("refused", 1)[1]
    assert (keep / "a_note.txt").exists() and (keep / "index.jsonl").exists()
    # told to, it takes the changed one as well; the turns keep their references
    out = _records(tmp_path, capsys, "--delete", "--even-changed")
    assert _left(refs) == {"other"} and "deleted 1 file" in out
    out = _records(tmp_path, capsys)
    assert _state(out, refs["here"]) == "gone" and refs["lost"].path not in out


def test_delete_takes_only_token_records(tmp_path, capsys):
    """The history is a file of the workspace a model writes in: a reference is not trusted to name a record. What is
    not a record in a token_records day folder is never touched, its sha256 right or not, asked to or not; nor is what
    a link points at."""
    import hashlib

    victim = tmp_path / "precious.npz"
    victim.write_bytes(b"precious")
    fake = tmp_path / "token_records" / "20261225" / "fake.npz"
    fake.parent.mkdir(parents=True)
    fake.write_bytes(b"not a record")
    link = fake.parent / "120000-link.npz"
    real = _record(tmp_path / "elsewhere", "r")
    link.symlink_to(real.path)
    others = [_record(tmp_path, r, mission="m2") for r in ("theirs", "theirs-too")]
    calls = []
    for ref in (others[0], TokenRecordRef(others[1].path, "00", 1)):
        with step_context("m1", 1, "f", "s"):
            calls.append(_call(_result(ref)))
    for path in (victim, fake, link):
        ref = TokenRecordRef(str(path), hashlib.sha256(path.read_bytes()).hexdigest(), 1)  # fmt: skip
        with step_context("m1", 1, "f", "s"):
            calls.append(_call(_result(ref)))
    _store(tmp_path, *calls)
    out = _records(tmp_path, capsys, "--delete", "--even-changed")
    assert victim.exists() and fake.exists() and link.is_symlink()
    assert os.path.exists(real.path) and "deleted 0 files" in out
    assert all(os.path.exists(r.path) for r in others), "another mission's records"
    assert _state(out, TokenRecordRef(str(victim), "", 1)) == "foreign"


def test_delete_is_refused_while_the_mission_runs(tmp_path, capsys):
    refs = _mission(tmp_path)
    store = HistoryStore(str(tmp_path), "m1", "full")
    try:
        assert _state(_records(tmp_path, capsys), refs["here"]) == "here"
        with pytest.raises(SystemExit):
            _records(tmp_path, capsys, "--delete")
    finally:
        asyncio.run(store.close("ended"))
    assert "here" in _left(refs)


def test_one_mission_of_a_workspace_and_a_preserved_agent_directory(tmp_path, capsys):
    refs = _mission(tmp_path)
    out = _records(tmp_path, capsys, "--mission", "nobody")
    assert "no token records" in out
    kept = tmp_path / "kept" / "mission-agent"
    from adapters._common import preserve_agent_dir

    assert preserve_agent_dir(str(tmp_path), str(kept))
    out = _records(tmp_path, capsys, where=["--agent-dir", str(kept)])
    assert _state(out, refs["here"]) == "here"


def test_removing_a_missions_workspace_says_what_records_stay(tmp_path, caplog):
    """The benchmark runners keep .agent and remove the workspace: nothing is deleted with it, and the log says what is
    left and what lists it."""
    import logging

    from adapters._common import preserve_agent_dir

    refs = _mission(tmp_path)
    before = _left(refs)
    kept = str(tmp_path / "kept")
    with caplog.at_level(logging.INFO):
        assert preserve_agent_dir(str(tmp_path), kept)
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "3 token records" in said and f"history records --agent-dir {kept}" in said
    assert _left(refs) == before
    caplog.clear()
    empty = tmp_path / "empty"
    (empty / ".agent").mkdir(parents=True)
    assert preserve_agent_dir(str(empty), str(tmp_path / "k2")) and not caplog.records
