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
    store = tr.TokenRecordStore(**{**kw, **over})
    _STORES.append(store)
    return store


def _engine(tmp_path, samplers, ctx=None, store=None, **kw):
    eng = engine_with(ctx or LogitsCtx(), samplers=samplers, **kw)
    eng.options.token_records = store or _store(tmp_path)
    return eng


#: The stores of the running test: a record is written by its store's own thread.
_STORES: list = []


@pytest.fixture(autouse=True)
def _stores_of_this_test():
    yield
    while _STORES:
        _STORES.pop().stop()


def _files(tmp_path):
    for store in _STORES:
        store.drain()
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
            for store in _STORES:
                store.drain()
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
    ids, vals, z = top_of(v, np.empty(100, bool))
    assert ids.tolist() == [7] + [i for i in range(20) if i != 7]
    assert z == pytest.approx(np.log(99 + np.e), abs=1e-6)
    assert vals[0] == 1.0 and set(vals[1:]) == {0.0}


@pytest.mark.parametrize("n", [25, 1_000, 1_300, 5_003, 152_576])
def test_the_twenty_are_the_twenty_at_any_vocabulary_size(n):
    """The selection goes by a threshold that only bounds the twentieth from below, read from part of the row when the
    size is no multiple of its columns: the likeliest tokens sit in the part left over.
    """
    from inference.token_record import top_of

    for seed in range(5):
        v = np.random.default_rng(seed).normal(0, 3, n).astype(np.float32)
        if seed % 2:
            v[-15:] += 30
        want, exact = np.argsort(-v, kind="stable")[:20], v.astype(np.float64)
        z = np.log(np.exp(exact - exact.max()).sum()) + exact.max()
        ids, vals, got = top_of(v.copy(), np.empty(n, bool))
        assert ids.tolist() == want.tolist() and vals.tolist() == v[want].tolist()
        assert got == pytest.approx(z, abs=2e-6)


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
    _files(tmp_path)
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
    _files(tmp_path)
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
    req.slot._last_record = SimpleNamespace(ref="the last request's")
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
    req.slot._last_record = SimpleNamespace(ref="the last request's")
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
    assert store.stats()["not_recorded"] == {"FAILED": 1}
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
    assert store.stats()["not_recorded"] == {"FAILED": 1}


def test_a_record_that_cannot_be_begun_costs_the_record_not_the_reply(tmp_path):
    store = _store(tmp_path, strict=False)
    sampler = FakeSampler([10, EOG])
    sampler.params = object()  # nothing sampling_settings can read
    eng = _engine(tmp_path, {"a": sampler}, store=store)
    req = make_request("a", [100])
    _run(eng, req)
    assert req.out.error is None and "".join(req.out.chunks) == "<10>"
    assert req.slot._last_token_record is None and _files(tmp_path) == []
    assert store.stats()["not_recorded"] == {"FAILED": 1}


def test_what_accumulates_is_counted_across_restarts(tmp_path):
    store = _store(tmp_path)
    eng = _engine(tmp_path, {"a": FakeSampler([10, EOG])}, store=store)
    assert store.stats() == {
        "files": 0, "bytes": 0, "not_recorded": {}, "oldest": None}  # fmt: skip
    _run(eng, make_request("a", [100]))
    (path,) = _files(tmp_path)
    assert path.stat().st_mode & 0o777 == 0o600, "it holds prompts"
    want = {"files": 1, "bytes": path.stat().st_size, "not_recorded": {}}
    first = {**want, "oldest": path.parent.name}
    assert store.stats() == first and len(path.parent.name) == 8
    assert _store(tmp_path).stats() == first
    older = path.parent.parent / "20260102"
    older.mkdir()
    (older / "000000-x.npz").write_bytes(b"1234")
    assert _store(tmp_path).stats() == {
        "files": 2, "bytes": want["bytes"] + 4, "not_recorded": {}, "oldest": "20260102"}  # fmt: skip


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
        "kimi3": "<|close|>think<|sep|>",
    }  # fmt: skip
    for family in _families():
        got = get_renderer(family).always_recorded()
        assert set(got) == {"end_of_turn", "end_of_thinking", "code_fence"}
        assert got["end_of_turn"] == load_schema(family).tokens.gen_stop
        assert got["code_fence"] == "```"
        if family in want_close:
            assert (got["end_of_thinking"] or None) == want_close[family], family


def test_a_text_of_several_tokens_is_recorded_by_its_first():
    """The operator, 2026-12-28: "Build out the easy form" (Kimi K3.1's end of reasoning is three tokens)."""
    from inference.token_record import resolve_always

    ids = {"<end>": [9], "```": [1, 2]}
    got = resolve_always(
        {"end_of_turn": "<end>", "end_of_thinking": "", "code_fence": "```"},
        lambda text: ids[text],
    )
    assert [(a.name, a.id) for a in got] == [
        ("end_of_turn", 9), ("end_of_thinking", None), ("code_fence", 1)]  # fmt: skip
    assert [a.ids for a in got] == [(9,), (), (1, 2)]
    assert got[1].why and not got[0].why and "first of 2 tokens" in got[2].why


def _group_record(tmp_path):
    """A stream that writes a close of three tokens at rows 1 to 3 and its first token alone at row 4."""
    from inference import token_record as tr

    store = _store(tmp_path, always=[tr.Always("end_of_thinking", "<c>think<s>", 5, "the first of 3 tokens", (5, 6, 7))])  # fmt: skip
    rec = store.open(request_id="r", stream_id="s", cached_ids=[], cached=0, head=0, prompt_ids=[1],
                     max_tokens=9, sampler={})  # fmt: skip
    for pos, token in enumerate((3, 5, 6, 7, 5, 8)):
        rec.add(logits_of(0, pos), token)
    store.close(rec, generated=6, reason="completed", error=None, by_end_token=False)
    store.drain()
    return tr, rec.ref


def test_the_header_lists_the_group_and_the_rows_hold_its_first_token(tmp_path):
    tr, ref = _group_record(tmp_path)
    got = tr.read_record(ref.path, ref.sha256)
    (a,) = got.header["always"]
    assert (a["id"], a["ids"], a["text"]) == (5, [5, 6, 7], "<c>think<s>")
    for pos, row in enumerate(got.rows):
        v = logits_of(0, pos).astype(np.float64)
        z = np.log(np.exp(v - v.max()).sum()) + v.max()
        np.testing.assert_allclose(row["always_logprobs"], [v[5] - z], atol=2e-5)
    # every token of the group can be read without a tokenizer, and where the whole of it was written
    assert [got.piece(t) for t in a["ids"]] == [b"<5>", b"<6>", b"<7>"]
    assert got.written("end_of_thinking") == [1]
    with pytest.raises(KeyError):
        got.written("nothing")


def test_a_record_of_the_first_layout_is_still_read(tmp_path):
    """Records are kept for good: an entry of layout 1 is a group of its one token, or of none."""
    tr, ref = _group_record(tmp_path)
    with np.load(ref.path) as z:
        arrays = {k: z[k] for k in z.files}
    header = json.loads(arrays["header"].tobytes())
    assert header["layout"] == tr.LAYOUT == "llmvp-token-record/2"
    header["layout"] = "llmvp-token-record/1"
    header["always"] = [{"name": "end_of_thinking", "text": "x", "id": 5, "why": ""},
                        {"name": "code_fence", "text": "```", "id": None, "why": "2 tokens"}]  # fmt: skip
    arrays["header"] = np.frombuffer(json.dumps(header).encode(), np.uint8)
    old = tmp_path / "old.npz"
    np.savez(old, **arrays)
    got = tr.read_record(old)
    assert [a["ids"] for a in got.header["always"]] == [[5], []]
    assert got.written("end_of_thinking") == [1, 4] and got.written("code_fence") == []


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
    seat._last_record = SimpleNamespace(ref=ref)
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
        return "x", 2, ref, None  # a reference, or the reason there is none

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
    query = "{ health { tokenRecords { files bytes oldest notRecorded { reason requests } } } }"
    monkeypatch.setattr(gql, "get_health_status", lambda: status)
    r = await gql.schema.execute(query)
    assert r.errors is None and r.data["health"]["tokenRecords"] is None
    status["token_records"] = {
        "files": 3, "bytes": 9_000_000_000, "oldest": "20261225",
        "not_recorded": {"IMAGE": 5}}  # fmt: skip
    r = await gql.schema.execute(query)
    assert r.errors is None, r.errors
    assert r.data["health"]["tokenRecords"] == {
        "files": 3, "bytes": 9e9, "oldest": "20261225",
        "notRecorded": [{"reason": "IMAGE", "requests": 5}]}  # fmt: skip


def test_the_backends_health_reports_its_store(tmp_path):
    from conftest import seat_backend

    b = seat_backend()
    assert "token_records" not in b.get_health_status()
    b._token_records = _store(tmp_path)
    assert b.get_health_status()["token_records"]["files"] == 0


@pytest.mark.asyncio
async def test_a_streams_last_chunk_says_where_its_record_is(monkeypatch):
    """The plain stream and the session turn's: the closing chunk, and no other, carries the reference. A tool stream is
    several generations: its chunks carry none, and the request's id finds them all."""
    from api import graphql_api as gql
    from inference.token_record import TokenRecordRef

    ref = TokenRecordRef(path="/srv/a.npz", sha256="ab", tokens=2)
    asked = {}

    async def plain(request_id=None, on_record=None, **kw):
        asked["id"] = request_id
        yield ("a", False)
        on_record(ref)
        yield ("", True)

    class Manager:
        async def session_turn(self, **kw):
            yield "a"

        def last_token_record(self, session_id):
            assert session_id == "s"
            return ref

        def last_lean(self, session_id):
            return None

    monkeypatch.setattr(gql, "stream_completion", plain)
    monkeypatch.setattr(gql, "_get_session_manager", lambda: Manager())
    for field in (
        'streamCompletion(request: {prompt: "p", requestId: "ouro-7"})',
        'sessionTurn(request: {sessionId: "s", prompt: "p"})',
    ):
        got = []
        async for r in await gql.schema.subscribe(
            "subscription { %s { isComplete tokenRecord { path tokens } } }" % field
        ):
            assert r.errors is None, r.errors
            (chunk,) = r.data.values()
            got.append((chunk["isComplete"], chunk["tokenRecord"]))
        assert got == [(False, None), (True, {"path": "/srv/a.npz", "tokens": 2})]
    assert asked["id"] == "ouro-7"


# ── asking by the request's id ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_requests_records_are_found_by_its_id(tmp_path):
    """What no reply could carry: a cancelled stream's, and each round's of a reply made of several."""
    from api import graphql_api as gql

    eng = _engine(tmp_path, {"r-1": FakeSampler([10, 11, EOG]), "r-2": FakeSampler([1])})  # fmt: skip
    _run(eng, make_request("r-1", [100]))
    eng._sampler_factory = lambda req: FakeSampler([12, EOG])
    _run(eng, make_request("r-1", [101]))
    eng._sampler_factory = lambda req: FakeSampler([13, 14])
    eng._admit(make_request("r-2", [102]))
    eng._step()
    eng._retire_abandoned(next(iter(eng._streams.values())))
    paths = [str(p) for p in _files(tmp_path)]
    query = "query($r: String!) { tokenRecords(requestId: $r) { path sha256 tokens } }"
    got = {}
    for rid in ("r-1", "r-2", "nobody"):
        r = await gql.schema.execute(query, variable_values={"r": rid})
        assert r.errors is None, r.errors
        got[rid] = r.data["tokenRecords"]
    assert [x["tokens"] for x in got["r-1"]] == [2, 1], "in the order they were written"
    assert [x["tokens"] for x in got["r-2"]] == [1] and got["nobody"] == []
    assert sorted(x["path"] for v in got.values() for x in v) == sorted(paths)


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [True, False])
async def test_a_streams_request_id_reaches_every_generation(monkeypatch, tools):
    """What the records of a streamed reply are found by: each round's of a tool reply, and the one of a plain stream,
    whose reference is handed over as well."""
    import core.inference as inference
    from conftest import ToolStreamBackend, prepare_tool_loop

    from inference.token_record import AskedBy

    who = AskedBy(mission_id="m1", turn_id="t1")
    asked, call = [], '<tool_call>{"name": "x", "parameters": {}}</tool_call>'

    class Backend(ToolStreamBackend):
        _last_token_record = "the reference"

        def generate_stream_async(self, *, options, **kw):
            asked.append((options.request_id, options.asked_by))
            return super().generate_stream_async(options=options, **kw)

    backend = Backend([call, "done"] if tools else ["done"])
    prepare_tool_loop(monkeypatch, backend)
    if not tools:
        from inference.generate_options import GenerateOptions

        inference.config.tools.enabled = False
        plan = SimpleNamespace(
            backend=backend, prompt_tokens=[1], max_tokens=9, temperature=0.0,
            point=None, renderer=None,
        )  # fmt: skip

        async def prepare(*a, **k):
            return plan

        monkeypatch.setattr(inference, "_prepare_text", prepare)
        monkeypatch.setattr(inference, "_gen_options", lambda *a, **k: GenerateOptions())  # fmt: skip
        monkeypatch.setattr(inference, "_get_delimiter", lambda: "")
    kept = []
    stream = inference.stream_tool_completion(
        "q", request_id="ouro-9", asked_by=who, on_record=kept.append
    )
    said = "".join([text async for text, _last in stream])
    assert said.strip() == "done"
    assert asked == [("ouro-9", who)] * (2 if tools else 1)
    assert kept == ([] if tools else ["the reference"])


def test_the_index_forgets_the_oldest_requests(tmp_path, monkeypatch):
    from inference import token_record as tr

    monkeypatch.setattr(tr, "INDEXED_REQUESTS", 2)
    monkeypatch.setattr(tr, "_index", type(tr._index)())
    for rid in ("a", "b", "c"):
        eng = _engine(tmp_path, {rid: FakeSampler([10, EOG])})
        _run(eng, make_request(rid, [100]))
    assert [len(tr.records_of(rid)) for rid in ("a", "b", "c")] == [0, 1, 1]


# ── an image in the prompt ───────────────────────────────────────────────────


def test_an_image_request_writes_no_file_and_is_counted(tmp_path):
    """An image's rows have no token id, so the prompt cannot be told: no file (the operator, 2026-12-25), a count by
    reason, and the reason where the reply reads it. The logits are not read; the seat's next request, text alone, is
    recorded whole."""
    from inference.batched_engine import BatchedEngine
    from inference.token_record import NoRecord

    class NoLogits(FakeCtx):
        def logits_ith(self, i):
            raise AssertionError("read for a record that is not kept")

    eng = _engine(tmp_path, {"img": FakeSampler([10, 11, EOG])}, ctx=NoLogits())
    req = make_request("img", [100])
    req.slot.input_ids += [BatchedEngine.MEDIA_SENTINEL] * 3
    req.slot.n_tokens = 5
    _run(eng, req)
    assert req.out.error is None and _files(tmp_path) == []
    assert req.slot._last_token_record is None
    assert req.slot._last_no_record is NoRecord.IMAGE
    store = eng.options.token_records
    assert store.stats()["not_recorded"] == {"IMAGE": 1}
    assert store.stats()["files"] == 0

    eng._llama._ctx = LogitsCtx()
    eng._sampler_factory = lambda req: FakeSampler([10, EOG])
    text = make_request("txt", [100], slot=make_slot(0))
    _run(eng, text)
    assert text.slot._last_no_record is None
    _expect_rows(_read(text.slot._last_token_record), 0, 2, [10, EOG])
    assert store.stats()["not_recorded"] == {"IMAGE": 1}


@pytest.mark.parametrize("why", ["off", "failed", "unopened"])
def test_a_seat_says_why_its_last_request_has_no_record(tmp_path, why):
    from inference.token_record import NoRecord

    sampler = FakeSampler([10, EOG])
    if why == "off":
        eng = engine_with(FakeCtx(), samplers={"a": sampler})
    else:
        if why == "unopened":
            sampler.params = object()
        ctx = FakeCtx() if why == "failed" else LogitsCtx()  # FakeCtx has no logits
        eng = _engine(
            tmp_path, {"a": sampler}, ctx=ctx, store=_store(tmp_path, strict=False)
        )
    req = make_request("a", [100])
    _run(eng, req)
    want = NoRecord.OFF if why == "off" else NoRecord.FAILED
    assert req.slot._last_token_record is None and req.slot._last_no_record is want


@pytest.mark.asyncio
async def test_every_reply_says_why_it_has_no_record(monkeypatch):
    """A typed field in the reference's place: text, session, raw and image replies, a tool reply (several generations)
    and a remote provider's. Null beside a reference."""
    import core.inference as inference
    from api import graphql_api as gql
    from core.inference import CompletionOutcome, VisionOutcome
    from inference.token_record import NoRecord, TokenRecordRef

    async def completion(**kw):
        return CompletionOutcome(
            text="x", tokens_generated=1, no_token_record=NoRecord.OFF
        )

    async def raw(**kw):
        return "x", 1, NoRecord.FAILED, None

    async def vision(**kw):
        return VisionOutcome(text="x", no_token_record=NoRecord.IMAGE)

    async def remote(request):
        return None

    class Manager:
        async def session_turn_complete(self, **kw):
            return "x", 1, {"no_token_record": NoRecord.OFF}

    monkeypatch.setattr(gql, "run_completion", completion)
    monkeypatch.setattr(gql, "run_raw_completion", raw)
    monkeypatch.setattr(inference, "run_vision_completion", vision)
    monkeypatch.setattr(gql, "_serve_remote_if_routed", remote)
    monkeypatch.setattr(gql, "_get_session_manager", lambda: Manager())
    got = {}
    for field in (
        'completion(request: {prompt: "p"})',
        'rawCompletion(request: {prompt: "p"})',
        'sessionCompletion(request: {sessionId: "s", prompt: "p"})',
        'visionCompletion(request: {prompt: "p", images: []})',
    ):
        kind = "mutation" if field.startswith("vision") else "query"
        r = await gql.schema.execute("%s { %s { noTokenRecord tokenRecord { path } } }" % (kind, field))  # fmt: skip
        assert r.errors is None, r.errors
        got[field.split("(")[0]] = r.data[field.split("(")[0]]["noTokenRecord"]
    assert got == {"completion": "OFF", "rawCompletion": "FAILED",
                   "sessionCompletion": "OFF", "visionCompletion": "IMAGE"}  # fmt: skip

    ref = TokenRecordRef(path="/srv/a.npz", sha256="ab", tokens=1)
    out = CompletionOutcome(text="x", tokens_generated=1, token_record=ref)
    assert gql._completion_response(out, 9).no_token_record is None


def test_the_vision_mutation_the_agent_and_the_tools_send_is_the_servers():
    """tools/pdf_extract/llmvp_wire.py's text, which every vision caller posts, against this schema."""
    import importlib.util

    from graphql import parse, validate

    from api import graphql_api as gql

    path = Path(__file__).resolve().parents[2] / "tools/pdf_extract/llmvp_wire.py"
    spec = importlib.util.spec_from_file_location("wire_under_test", path)
    wire = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wire)
    assert validate(gql.schema._schema, parse(wire.VISION_MUTATION)) == []
    asked = " ".join(wire.VISION_MUTATION.split())
    assert "tokenRecord { path sha256 tokens } noTokenRecord" in asked


@pytest.mark.asyncio
async def test_a_tool_reply_says_it_is_several_generations(monkeypatch):
    import core.inference as inference
    from conftest import ToolStreamBackend, prepare_tool_loop
    from inference.token_record import NoRecord

    prepare_tool_loop(monkeypatch, ToolStreamBackend(["done"]))
    out = await inference.run_tool_completion("q")
    assert out.token_record is None
    assert out.no_token_record is NoRecord.SEVERAL_GENERATIONS


# ── who asked ────────────────────────────────────────────────────────────────


def test_a_record_names_the_mission_and_the_turn_that_asked(tmp_path):
    """In the file's header and in its day's index, so a mission's records are found without the agent's history: a
    cancelled request's turn has no reference to give."""
    from inference.token_record import AskedBy, read_index

    eng = _engine(tmp_path, {"a": FakeSampler([10, EOG]), "b": FakeSampler([11, 12])})
    a, b = make_request("a", [100]), make_request("b", [100], slot=make_slot(1))
    a.asked_by = AskedBy(mission_id="m1", turn_id="t1", cycle=3, flow="design", step="draft")  # fmt: skip
    eng._admit(b)
    eng._step()
    eng._retire_abandoned(next(iter(eng._streams.values())))
    _run(eng, a)
    ref = a.slot._last_token_record
    assert _read(ref).header["asked_by"] == {
        "mission_id": "m1", "turn_id": "t1", "cycle": 3, "flow": "design", "step": "draft"}  # fmt: skip
    entries = {e["request_id"]: e for e in read_index(tmp_path / "token_records")}
    assert set(entries) == {"a", "b"}
    e = entries["a"]
    assert (e["path"], e["sha256"], e["tokens"]) == (ref.path, ref.sha256, 1)
    assert e["bytes"] == Path(ref.path).stat().st_size
    assert (e["mission_id"], e["turn_id"], e["end"]) == ("m1", "t1", "completed")
    assert entries["b"]["mission_id"] == "" and entries["b"]["end"] == "abandoned"
    index = Path(ref.path).parent / "index.jsonl"
    assert index.stat().st_mode & 0o777 == 0o600


def test_a_line_of_the_index_that_is_not_whole_is_passed_over(tmp_path, caplog):
    """A server killed while it wrote: the rest of the index still reads."""
    from inference.token_record import read_index

    eng = _engine(tmp_path, {"a": FakeSampler([10, EOG])})
    _run(eng, make_request("a", [100]))
    (index,) = (tmp_path / "token_records").glob("*/index.jsonl")
    with open(index, "a") as f:
        f.write('{"path": "tru')
    assert [e["request_id"] for e in read_index(tmp_path / "token_records")] == ["a"]


@pytest.mark.asyncio
async def test_who_asked_reaches_the_generation_from_every_request(monkeypatch):
    import core.inference as inference
    from api import graphql_api as gql
    from inference.token_record import AskedBy

    want = AskedBy(mission_id="m1", turn_id="t1", cycle=2, flow="f", step="s")
    said = 'askedBy: {missionId: "m1", turnId: "t1", cycle: 2, flow: "f", step: "s"}'
    seen = {}

    async def completion(asked_by=None, request_id=None, **kw):
        # the createCompletion mutation is told from the query by its id
        seen["createCompletion" if request_id else "completion"] = asked_by
        return inference.CompletionOutcome(text="x", tokens_generated=1)

    async def stream(asked_by=None, **kw):
        seen["streamCompletion"] = asked_by
        yield ("", True)

    class Manager:
        async def session_turn_complete(self, asked_by=None, **kw):
            seen["sessionCompletion"] = asked_by
            return "x", 1, {}

        async def session_turn(self, asked_by=None, **kw):
            seen["sessionTurn"] = asked_by
            yield "x"

        def last_token_record(self, session_id):
            return None

        def last_lean(self, session_id):
            return None

    monkeypatch.setattr(gql, "run_completion", completion)
    monkeypatch.setattr(gql, "stream_completion", stream)
    monkeypatch.setattr(gql, "_get_session_manager", lambda: Manager())
    for field in ("completion", "sessionCompletion"):
        sid = 'sessionId: "s", ' if field.startswith("session") else ""
        r = await gql.schema.execute('{ %s(request: {%sprompt: "p", %s}) { text } }' % (field, sid, said))  # fmt: skip
        assert r.errors is None, r.errors
    r = await gql.schema.execute('mutation { createCompletion(request: {prompt: "p", requestId: "r", %s}) { text } }' % said)  # fmt: skip
    assert r.errors is None, r.errors
    assert seen.pop("createCompletion") == want
    for field in ("streamCompletion", "sessionTurn"):
        sid = 'sessionId: "s", ' if field.startswith("session") else ""
        async for r in await gql.schema.subscribe('subscription { %s(request: {%sprompt: "p", %s}) { text } }' % (field, sid, said)):  # fmt: skip
            assert r.errors is None, r.errors
    assert seen == dict.fromkeys(
        ("completion", "sessionCompletion", "streamCompletion", "sessionTurn"), want
    )


# ── the writer's thread ──────────────────────────────────────────────────────


def test_the_decode_thread_only_copies_the_row(tmp_path, monkeypatch):
    """The arithmetic, the file and the reply's release are the writer's: the decode thread hands over a copy of the
    logits (the context's are the next decode's a moment later) and the reply ends once its file is there.
    """
    import threading

    from inference import token_record as tr

    ran = {}
    held = threading.Event()
    real_top, real_write = tr.top_of, tr.TokenRecordStore._write

    def top_of(*a):
        held.wait(5)
        ran["arithmetic"] = threading.current_thread()
        return real_top(*a)

    def write(self, *a):
        ran["file"] = threading.current_thread()
        return real_write(self, *a)

    monkeypatch.setattr(tr, "top_of", top_of)
    monkeypatch.setattr(tr.TokenRecordStore, "_write", write)
    ctx = LogitsCtx()
    shared = np.empty(N_VOCAB, np.float32)

    def logits_ith(i):  # one buffer, overwritten by each decode, as llama.cpp's
        shared[:] = LogitsCtx.logits_ith(ctx, i)
        return shared

    ctx.logits_ith = logits_ith
    eng = _engine(tmp_path, {"a": FakeSampler([10, 11, EOG])}, ctx=ctx)
    req = make_request("a", [100])
    eng._admit(req)
    while eng._streams:
        eng._step()
    shared[:] = 0
    assert not req.out.done and req.slot._last_token_record is None
    held.set()
    eng.options.token_records.drain()
    assert req.out.done and req.out.error is None
    assert threading.current_thread() not in ran.values() and len(ran) == 2
    _expect_rows(_read(req.slot._last_token_record), 0, 2, [10, 11, EOG])


def test_a_late_record_never_lands_on_the_seats_next_request(tmp_path, monkeypatch):
    """An abandoned stream's file may be written after its seat went to another request."""
    import threading

    from inference import token_record as tr

    held, real = threading.Event(), tr.TokenRecordStore._write

    def write(self, *a):
        held.wait(5)
        return real(self, *a)

    monkeypatch.setattr(tr.TokenRecordStore, "_write", write)
    eng = _engine(tmp_path, {"a": FakeSampler([10]), "b": FakeSampler([11, 12])})
    seat = make_slot(0)
    eng._admit(make_request("a", [100], slot=seat))
    eng._step()
    eng._retire_abandoned(next(iter(eng._streams.values())))
    seat.n_tokens, seat.input_ids = 2, [1, 2]
    eng._admit(make_request("b", [100], slot=seat))
    held.set()
    eng.options.token_records.drain()
    assert len(tr.records_of("a")) >= 1 and seat._last_token_record is None


def test_more_rows_than_buffers_wait_for_the_writer(tmp_path, monkeypatch):
    from inference import token_record as tr

    monkeypatch.setattr(tr, "BUFFERS", 2)
    wrote = [10 + i for i in range(40)]
    eng = _engine(tmp_path, {"a": FakeSampler(wrote + [EOG])})
    req = make_request("a", [100], max_tokens=60)
    _run(eng, req, steps=60)
    _expect_rows(_read(req.slot._last_token_record), 0, 2, wrote + [EOG])


def test_stopping_the_engine_writes_what_is_waiting(tmp_path):
    """The writer reads the vocabulary for the ids' texts: the model is freed only after the engine's shutdown, which
    waits for it."""
    eng = _engine(tmp_path, {"a": FakeSampler([10, 11])})
    req = make_request("a", [100])
    eng._admit(req)
    eng._step()
    eng._answer_everyone_at_shutdown(RuntimeError("stopping"))
    eng.shutdown()
    assert "stopping" in str(req.out.error)
    assert not eng.options.token_records._thread.is_alive()
    assert _ended(tmp_path).rows["token"].tolist() == [10]


# ── the config ───────────────────────────────────────────────────────────────


def test_the_field_is_on_unless_a_config_turns_it_off():
    """The operator, 2026-12-25: "I would make sure it has a flag to flip off, but default on like the other history
    tracking measures." """
    from core.config import GenerationConfig

    assert GenerationConfig().token_record is True
    assert GenerationConfig(token_record=False).token_record is False
