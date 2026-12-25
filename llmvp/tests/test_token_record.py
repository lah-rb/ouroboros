"""The token record: what the model thought at every position it wrote (inference/token_record.py; the operator,
2026-12-25: "Go, build the top 20 record with token ids").

The engine runs over a context whose logits are a function of (sequence, position), so every recorded number can be
read again directly: the 20 most likely tokens, the normaliser, the written token's log-probability and rank, the
always-recorded tokens. Two rules hold on every way a stream can end: the record's rows are the reply's generated
tokens (and the end-of-generation token when the model wrote one), and a record that would not say so is not
written: the failure is loud, never a file that skips tokens. The same on a real model:
tests/test_token_record_real.py.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import (
    EOG,
    FakeCtx,
    FakeSampler,
    FakeSpec,
    engine_with,
    make_request,
    make_slot,
    schema_config,
)

N_VOCAB = 8000
FENCE = 77
CLOSE = 5


def logits_of(seq: int, pos: int) -> np.ndarray:
    rng = np.random.default_rng((seq + 1) * 100_003 + pos)
    return rng.normal(0.0, 3.0, N_VOCAB).astype(np.float32)


class LogitsCtx(FakeCtx):
    """FakeCtx whose rows answer logits_ith with logits_of their (seq, pos)."""

    def logits_ith(self, i):
        _tok, pos, seqs, wants = self.decoded_batches[-1][i]
        assert wants, "a row without logits was read"
        return logits_of(seqs[0], pos)


def _store(tmp_path, **over):
    from inference import token_record as tr

    kw = dict(
        directory=tmp_path / "token_records",
        always=[
            tr.Always("end_of_turn", "<end>", EOG),
            tr.Always("end_of_thinking", "</think>", CLOSE),
            tr.Always("code_fence", "```", FENCE),
        ],
        piece_of=lambda t: f"<{t}>".encode(),
        model={"name": "fake"},
        strict=True,
    )
    return tr.TokenRecordStore(**{**kw, **over})


def _engine(tmp_path, samplers, ctx=None, store=None, **kw):
    eng = engine_with(ctx or LogitsCtx(), samplers=samplers, **kw)
    eng.options.token_records = store or _store(tmp_path)
    return eng


def _files(tmp_path):
    return sorted((tmp_path / "token_records").rglob("*.npz"))


def _read(ref):
    from inference.token_record import read_record

    return read_record(ref.path, sha256=ref.sha256)


def _expect_rows(rec, seq, first_pos, tokens):
    """Every row of ``rec`` against a direct read of the logits its token was sampled from."""
    assert rec.rows["token"].tolist() == list(tokens)
    for j, tok in enumerate(tokens):
        row, v = rec.rows[j], logits_of(seq, first_pos + j).astype(np.float64)
        z = np.log(np.exp(v - v.max()).sum()) + v.max()
        top = np.argsort(-v, kind="stable")[:20]
        assert row["top_ids"].tolist() == top.tolist()
        np.testing.assert_allclose(row["top_logprobs"], v[top] - z, atol=2e-5)
        assert row["normaliser"] == pytest.approx(z, abs=2e-5)
        assert row["logprob"] == pytest.approx(v[tok] - z, abs=2e-5)
        assert row["rank"] == 1 + int((v > v[tok]).sum())
        np.testing.assert_allclose(
            row["always_logprobs"], v[[EOG, CLOSE, FENCE]] - z, atol=2e-5
        )


def _run(eng, *reqs, steps=20):
    for r in reqs:
        eng._admit(r)
    for _ in range(steps):
        if not eng._streams:
            return
        eng._step()
    raise AssertionError("the streams did not end")


# ── the numbers, stream by stream ────────────────────────────────────────────


def test_each_stream_of_a_batch_has_its_own_exact_record(tmp_path):
    a, b = [10, 11, 12, EOG], [20, 21, EOG]
    eng = _engine(tmp_path, {"a": FakeSampler(a), "b": FakeSampler(b)})
    ra = make_request("a", [100, 101, 102], slot=make_slot(0))
    rb = make_request("b", [200, 201], slot=make_slot(1))
    _run(eng, ra, rb)
    refs = [r.slot._last_token_record for r in (ra, rb)]
    assert [r.out.error for r in (ra, rb)] == [None, None]
    assert len(_files(tmp_path)) == 2 and refs[0].path != refs[1].path
    for req, ref, seq, wrote, prompt in (
        (ra, refs[0], 0, a, [100, 101, 102]),
        (rb, refs[1], 1, b, [200, 201]),
    ):
        rec = _read(ref)
        # the first token is sampled at the prompt's last row
        _expect_rows(rec, seq, 2 + len(prompt) - 1, wrote)
        # the reply counts the generated tokens; the end token is a row of its own, said to be one
        assert ref.tokens == rec.generated == len(req.slot._last_completion_tokens)
        assert rec.header["end"] == {
            "reason": "completed", "error": None, "by_end_token": True}  # fmt: skip
        assert len(rec.rows) == rec.generated + 1
        # the prompt as fed: the head the seat held, marked, then the request's tokens
        assert rec.prompt_ids.tolist() == [1, 2] + prompt
        assert rec.header["prompt"] == {"tokens": 2 + len(prompt), "cached": 2, "head": 2}  # fmt: skip
        assert rec.header["request_id"] == req.request_id
        # every id of the file has its text in the file
        assert rec.piece(wrote[0]) == f"<{wrote[0]}>".encode()
        assert rec.piece(int(rec.rows[0]["top_ids"][19])) and rec.piece(1) == b"<1>"


def test_a_token_outside_the_twenty_keeps_its_true_probability(tmp_path):
    v = logits_of(0, 2)
    worst = int(np.argmin(v))
    eng = _engine(tmp_path, {"a": FakeSampler([worst, EOG])})
    req = make_request("a", [100])
    _run(eng, req)
    row = _read(req.slot._last_token_record).rows[0]
    assert worst not in row["top_ids"].tolist()
    assert row["rank"] == N_VOCAB
    _expect_rows(_read(req.slot._last_token_record), 0, 2, [worst, EOG])


def test_ties_are_settled_by_the_lower_id_and_share_a_rank():
    from inference.token_record import top_of

    v = np.zeros(100, np.float32)
    v[7] = 1.0
    ids, vals, z = top_of(v, np.empty(100, np.float32))
    assert ids.tolist() == [7] + [i for i in range(20) if i != 7]
    assert z == pytest.approx(np.log(99 + np.e), abs=1e-6)
    assert vals[0] == 1.0 and set(vals[1:]) == {0.0}


def test_a_drafted_step_records_each_accepted_token_at_its_own_row(tmp_path):
    """The drafter path: several rows of one decode are sampled in turn; each token's record is read at the row it was
    sampled from, and a rejected draft leaves none."""
    wrote = [10, 11, 12, 15, EOG]
    eng = _engine(tmp_path, {"a": FakeSampler(wrote)})
    eng._spec = spec = FakeSpec(drafts=[[11, 12, 99], [EOG]])
    req = make_request("a", [100, 101, 102])
    _run(eng, req)
    assert spec.records == [(3, 2), (1, 1)], "the drafts were verified"
    rec = _read(req.slot._last_token_record)
    _expect_rows(rec, 0, 4, wrote)
    assert rec.generated == 4


# ── how a stream ends ────────────────────────────────────────────────────────


def _ended(tmp_path):
    from inference.token_record import read_record

    (path,) = _files(tmp_path)
    return read_record(path)


def test_a_reply_cut_at_its_budget_says_so(tmp_path):
    eng = _engine(tmp_path, {"a": FakeSampler([10, 11, 12])})
    req = make_request("a", [100], max_tokens=3)
    _run(eng, req)
    rec = _read(req.slot._last_token_record)
    assert rec.header["end"] == {
        "reason": "length", "error": None, "by_end_token": False}  # fmt: skip
    assert rec.rows["token"].tolist() == [10, 11, 12] and rec.generated == 3


def test_a_cancelled_stream_keeps_what_it_wrote(tmp_path):
    eng = _engine(tmp_path, {"a": FakeSampler([10, 11, 12])})
    eng._admit(make_request("a", [100]))
    eng._step()
    eng._step()
    eng._retire_abandoned(next(iter(eng._streams.values())))
    rec = _ended(tmp_path)
    assert rec.header["end"]["reason"] == "abandoned"
    assert rec.rows["token"].tolist() == [10, 11]


def test_a_failed_decode_keeps_what_every_stream_wrote(tmp_path):
    ctx = LogitsCtx([0, 0, RuntimeError("the backend latched")])
    eng = _engine(tmp_path, {"a": FakeSampler([10, 11, 12])}, ctx=ctx)
    req = make_request("a", [100])
    eng._admit(req)
    eng._step()
    eng._step()
    with pytest.raises(RuntimeError, match="latched") as failed:
        eng._step()
    eng._on_fatal(failed.value)
    assert req.out.error is not None
    rec = _ended(tmp_path)
    assert rec.header["end"]["reason"] == "failed"
    assert "latched" in rec.header["end"]["error"]
    assert rec.rows["token"].tolist() == [10, 11]


def test_a_scrubbed_stream_keeps_what_it_wrote(tmp_path):
    eng = _engine(tmp_path, {"a": FakeSampler([10, 11])})
    eng._admit(make_request("a", [100]))
    eng._step()
    eng._scrub_stream(next(iter(eng._streams.values())), "a cut was refused")
    rec = _ended(tmp_path)
    assert rec.header["end"]["reason"] == "failed"
    assert "a cut was refused" in rec.header["end"]["error"]
    assert rec.rows["token"].tolist() == [10]


def test_a_stream_whose_seat_disagrees_keeps_what_it_wrote(tmp_path):
    eng = _engine(tmp_path, {"a": FakeSampler([10, 11])})
    req = make_request("a", [100])
    eng._admit(req)
    eng._step()
    eng._llama._ctx.memory_seq_pos_max = lambda seq: 50
    eng._step()
    assert "disagreed" in str(req.out.error)
    rec = _ended(tmp_path)
    assert rec.header["end"]["reason"] == "failed"
    assert rec.rows["token"].tolist() == [10]


def test_a_degenerate_abort_carries_its_record_to_the_client(tmp_path):
    """The turn a slip is most wanted on returns no text: the reference travels in the error's extensions."""
    eng = _engine(tmp_path, {"a": FakeSampler([10, 10, 10])})

    class Guard:
        n = 0

        def observe(self, tok):
            self.n += 1
            return "a loop" if self.n == 3 else None

    eng.options.repetition_guard = Guard
    req = make_request("a", [100])
    _run(eng, req)
    ref = req.slot._last_token_record
    assert req.out.error.extensions["token_record"] == ref.as_dict()
    assert req.out.error.extensions["code"] == "DEGENERATE"
    rec = _read(ref)
    assert rec.header["end"]["reason"] == "degenerate"
    assert rec.header["end"]["error"].startswith("a loop")
    assert rec.rows["token"].tolist() == [10, 10, 10] and ref.tokens == 3


# ── off, and wrong ───────────────────────────────────────────────────────────


def test_off_reads_no_logits_writes_nothing_and_leaves_no_reference(tmp_path):
    eng = engine_with(FakeCtx(), samplers={"a": FakeSampler([10, EOG])})
    req = make_request("a", [100])
    req.slot._last_token_record = "the last request's"
    _run(eng, req)  # FakeCtx has no logits_ith: a read would raise
    assert req.out.error is None and req.slot._last_token_record is None
    assert _files(tmp_path) == []


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("fault", ["skipped", "unreadable", "seat"])
def test_a_record_that_would_be_wrong_is_never_written(tmp_path, caplog, fault, strict):
    """A token the record did not see, logits it could not read, a seat whose ids are not its position: a strict store
    (the tests') fails the request; a served one keeps the reply, which was paid for, leaves no reference and no file,
    logs an error and counts it."""
    from inference.token_record import TokenRecordError

    store = _store(tmp_path, strict=strict)
    ctx = LogitsCtx()
    eng = _engine(tmp_path, {"a": FakeSampler([10, 11, 12, EOG])}, ctx=ctx, store=store)
    req = make_request("a", [100])
    req.slot._last_token_record = "the last request's"
    if fault == "seat":
        req.slot.input_ids = [1]
    eng._admit(req)
    eng._step()
    if fault == "skipped":
        s = next(iter(eng._streams.values()))
        s.completion_tokens.append(11)  # a path that wrote a token beside the record
    elif fault == "unreadable":
        ctx.logits_ith = lambda i: (_ for _ in ()).throw(RuntimeError("no such row"))
    with caplog.at_level(logging.ERROR, logger="llm-mvp"):
        _run(eng)
    assert req.slot._last_token_record is None and _files(tmp_path) == []
    assert store.stats()["failures"] == 1
    said = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(said) == 1 and "token record" in said[0].getMessage()
    if strict:
        assert isinstance(req.out.error, TokenRecordError)
    else:
        assert req.out.error is None
        assert "".join(req.out.chunks).startswith("<10><11>")


def test_a_file_that_cannot_be_written_costs_the_record_not_the_reply(tmp_path):
    (tmp_path / "token_records").write_text("a file where the directory goes")
    store = _store(tmp_path, strict=False)
    eng = _engine(tmp_path, {"a": FakeSampler([10, EOG])}, store=store)
    req = make_request("a", [100])
    _run(eng, req)
    assert req.out.error is None and req.slot._last_token_record is None
    assert store.stats()["failures"] == 1


def test_a_record_that_cannot_be_begun_costs_the_record_not_the_reply(tmp_path):
    store = _store(tmp_path, strict=False)
    sampler = FakeSampler([10, EOG])
    sampler.params = object()  # nothing sampling_settings can read
    eng = _engine(tmp_path, {"a": sampler}, store=store)
    req = make_request("a", [100])
    _run(eng, req)
    assert req.out.error is None and "".join(req.out.chunks) == "<10>"
    assert req.slot._last_token_record is None and _files(tmp_path) == []
    assert store.stats()["failures"] == 1


def test_what_accumulates_is_counted_across_restarts(tmp_path):
    store = _store(tmp_path)
    eng = _engine(tmp_path, {"a": FakeSampler([10, EOG])}, store=store)
    assert store.stats() == {"files": 0, "bytes": 0, "failures": 0}
    _run(eng, make_request("a", [100]))
    (path,) = _files(tmp_path)
    assert path.stat().st_mode & 0o777 == 0o600, "it holds prompts"
    want = {"files": 1, "bytes": path.stat().st_size, "failures": 0}
    assert store.stats() == want
    assert _store(tmp_path).stats() == want


# ── the file ─────────────────────────────────────────────────────────────────


def test_the_reader_refuses_a_file_that_is_not_the_one_referred_to(tmp_path):
    from inference.token_record import TokenRecordError, read_record

    eng = _engine(tmp_path, {"a": FakeSampler([10, EOG])})
    req = make_request("a", [100])
    _run(eng, req)
    ref = req.slot._last_token_record
    with pytest.raises(TokenRecordError, match="sha256"):
        read_record(ref.path, sha256="0" * 64)
    with pytest.raises(TokenRecordError, match="serving host"):
        read_record(tmp_path / "gone.npz")
    other = tmp_path / "other.npz"
    with open(other, "wb") as f:
        np.savez(
            f, header=np.frombuffer(json.dumps({"layout": "x/9"}).encode(), np.uint8)
        )
    with pytest.raises(TokenRecordError, match="x/9"):
        read_record(other)


def test_the_bytes_a_token_costs():
    from inference.token_record import row_dtype

    assert row_dtype(3).itemsize == 188


def test_the_sampler_settings_are_the_requests(tmp_path):
    from inference.batched_engine import build_sampling_params, sampling_settings
    from ouro_llama import sampling as real

    params = real.SamplingParams(
        temp=0.7, top_k=5, seed=9, grammar='root ::= "x"',
        logit_bias=[SimpleNamespace(token=3, bias=float("-inf"))],
    )  # fmt: skip
    got = sampling_settings(params, {"think_hold": {"token_id": 5, "n": 10}})
    assert (got["temp"], got["top_k"], got["seed"]) == (0.7, 5, 9)
    assert got["grammar"] == 'root ::= "x"' and got["logit_bias"] == [
        [3, float("-inf")]
    ]
    assert got["samplers"][0] == "PENALTIES"
    assert got["think_hold"] == {"token_id": 5, "n": 10}
    json.dumps(got)
    assert build_sampling_params  # the settings are read off what it builds


# ── the always-recorded tokens, from the format ──────────────────────────────


def _families():
    from formats import registry

    return sorted(p.stem for p in Path(registry.__file__).parent.glob("*.yaml"))


def test_every_formats_always_recorded_tokens_come_from_its_definition():
    from formats.registry import get_renderer, load_schema

    want_close = {
        "mimo2": "</think>", "deepseek41": "</think>", "glm5": "</think>",
        "inkling": "<|end_message|>", "harmony": "<|end|>",
        "muse-glimmer": "<|eom|>", "chatml": "</think>", "paddleocr": None,
    }  # fmt: skip
    for family in _families():
        got = get_renderer(family).always_recorded()
        assert set(got) == {"end_of_turn", "end_of_thinking", "code_fence"}
        assert got["end_of_turn"] == load_schema(family).tokens.gen_stop
        assert got["code_fence"] == "```"
        if family in want_close:
            assert (got["end_of_thinking"] or None) == want_close[family], family


def test_a_text_that_is_not_one_token_is_recorded_as_absent():
    from inference.token_record import resolve_always

    ids = {"<end>": [9], "```": [1, 2]}
    got = resolve_always(
        {"end_of_turn": "<end>", "end_of_thinking": "", "code_fence": "```"},
        lambda text: ids[text],
    )
    assert [(a.name, a.id) for a in got] == [
        ("end_of_turn", 9), ("end_of_thinking", None), ("code_fence", None)]  # fmt: skip
    assert "2 tokens" in got[2].why and got[1].why and not got[0].why


# ── the backend, the reply, health ───────────────────────────────────────────


def test_the_private_loop_refuses_a_config_that_records():
    """It samples outside the engine and nothing in production drives it: refused by name, not served without."""
    from conftest import seat_backend

    b = seat_backend()
    b.config.generation.token_record = True
    with pytest.raises(ValueError, match="generation.token_record"):
        list(b.generate_stream_sync(SimpleNamespace(), [1], 4, 0.0))


def test_the_backend_builds_its_store_only_when_the_config_asks(tmp_path):
    from conftest import seat_backend

    b = seat_backend()
    b.config.logging = SimpleNamespace(directory=tmp_path)
    vocab = SimpleNamespace(
        tokenize=lambda t, add_special, parse_special: [len(t)],
        detokenize=lambda ids, special: b"x",
    )
    b.config.model.name, b.config.model.path = "m", "/srv/m.gguf"
    primary = SimpleNamespace(_model=vocab)
    b.config.generation.token_record = False
    assert b._make_token_records(primary) is None
    b.config.generation.token_record = True
    store = b._make_token_records(primary)
    assert store.directory == (tmp_path / "token_records").resolve()
    assert not store.strict
    assert [(a.name, a.id) for a in store.always] == [
        ("end_of_turn", len("<|return|>")), ("end_of_thinking", len("<|end|>")),
        ("code_fence", 3)]  # fmt: skip


def test_the_reply_carries_the_reference():
    from api import graphql_api as gql
    from core.inference import CompletionOutcome, stash_telemetry
    from inference.token_record import TokenRecordRef

    ref = TokenRecordRef(path="/srv/a.npz", sha256="ab", tokens=2)
    seat = make_slot(0)
    seat._last_completion_tokens = [1, 2]
    assert stash_telemetry(seat)["token_record"] is None
    seat._last_token_record = ref
    telemetry = stash_telemetry(seat)
    out = CompletionOutcome(text="x", tokens_generated=2, **telemetry)
    got = gql._completion_response(out, 10).token_record
    assert (got.path, got.sha256, got.tokens) == ("/srv/a.npz", "ab", 2)
    none = CompletionOutcome(text="x", tokens_generated=2)
    assert gql._completion_response(none, 10).token_record is None


@pytest.mark.asyncio
async def test_a_session_turn_and_a_raw_completion_carry_it_too(monkeypatch):
    from api import graphql_api as gql
    from inference.token_record import TokenRecordRef

    ref = TokenRecordRef(path="/srv/a.npz", sha256="ab", tokens=2)

    class Manager:
        async def session_turn_complete(self, **kw):
            return "x", 2, {"token_record": ref}

    async def raw(**kw):
        return "x", 2, ref

    monkeypatch.setattr(gql, "_get_session_manager", lambda: Manager())
    monkeypatch.setattr(gql, "run_raw_completion", raw)
    query = """{
      sessionCompletion(request: {sessionId: "s", prompt: "p"}) { tokenRecord { path sha256 tokens } }
      rawCompletion(request: {prompt: "p"}) { tokenRecord { path sha256 tokens } }
    }"""
    r = await gql.schema.execute(query)
    assert r.errors is None, r.errors
    want = {"path": "/srv/a.npz", "sha256": "ab", "tokens": 2}
    assert r.data["sessionCompletion"]["tokenRecord"] == want
    assert r.data["rawCompletion"]["tokenRecord"] == want


@pytest.mark.asyncio
async def test_health_says_what_has_accumulated(monkeypatch):
    from api import graphql_api as gql

    status = {"status": "ok", "pool_size": 1, "available_instances": 1}
    query = "{ health { tokenRecords { files bytes failures } } }"
    monkeypatch.setattr(gql, "get_health_status", lambda: status)
    r = await gql.schema.execute(query)
    assert r.errors is None and r.data["health"]["tokenRecords"] is None
    status["token_records"] = {"files": 3, "bytes": 9_000_000_000, "failures": 1}
    r = await gql.schema.execute(query)
    assert r.errors is None, r.errors
    assert r.data["health"]["tokenRecords"] == {
        "files": 3, "bytes": 9e9, "failures": 1}  # fmt: skip


def test_the_backends_health_reports_its_store(tmp_path):
    from conftest import seat_backend

    b = seat_backend()
    assert "token_records" not in b.get_health_status()
    b._token_records = _store(tmp_path)
    assert b.get_health_status()["token_records"]["files"] == 0


# ── the config ───────────────────────────────────────────────────────────────


def test_the_field_is_off_unless_stated():
    from core.config import GenerationConfig

    assert GenerationConfig().token_record is False
    assert schema_config(SimpleNamespace(generation=SimpleNamespace())) is not None
