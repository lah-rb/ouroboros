"""The token record on a real model, on the CPU (inference/token_record.py; 2026-12-25).

tests/test_token_record.py reads the record against logits a double makes up; here llama.cpp makes them: the real
engine, sampler chain and vocabulary over a small Qwen3, three streams of one batch (greedy, sampled, and held to a
grammar), each position's logits copied as the sampler was about to read them. In a process of its own (this suite's
binding is a double), with no GPU visible.

Skipped without the bundle or the model file ($OURO_LLAMA_TEST_BUNDLE, $OURO_LLAMA_TEST_GGUF).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

LLMVP = Path(__file__).resolve().parents[1]
BUNDLE = os.environ.get("OURO_LLAMA_TEST_BUNDLE", "fork-b11372")
GGUF = Path(
    os.environ.get("OURO_LLAMA_TEST_GGUF")
    or Path.home() / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q8_0.gguf"
)


def _ready() -> bool:
    try:
        from ouro_llama._lib import resolve_bundle

        resolve_bundle(BUNDLE)
        return GGUF.is_file()
    except Exception:
        return False


SCRIPT = textwrap.dedent("""
    import json, sys
    from pathlib import Path

    import numpy as np

    from formats.registry import get_renderer
    from inference import token_record as tr
    from inference.batched_engine import (
        BatchedEngine, EngineOptions, PersonaHead, SeqSlot, StreamRequest, plan_seq_map,
    )
    from inference.llama_compat import llama_class
    from inference.load_options import context_options, model_options

    ON, OUT = sys.argv[1] == "on", Path(sys.argv[2])
    model = {"n_ctx": 2048, "n_batch": 256, "n_ubatch": 256, "n_gpu_layers": 0,
             "kv_unified": True, "swa_full": True}
    seq_map = plan_seq_map(3, [], [])
    llama = llama_class()(PATH, model_options(model),
                          context_options(model, n_seq_max=seq_map.n_seq_max, n_threads=4),
                          seed=1, verbose=False)
    vocab = llama._model
    tok = lambda text: list(vocab.tokenize(text.encode(), add_special=False, parse_special=True))
    head = tok("<|im_start|>system\\nYou answer briefly.<|im_end|>\\n")

    class Bridge:
        def __init__(self):
            self.chunks, self.error, self.done, self.closed = [], None, False, False
        def emit(self, text):
            self.chunks.append(text)
        def finish(self, error=None):
            self.error, self.done = error, True

    options = EngineOptions(family="qwen", count_shared_head_once=False, long_cycle_guard=False,
                            model_name="", repetition_guard=lambda: None)
    if ON:
        options.token_records = tr.TokenRecordStore(
            OUT / "token_records",
            always=tr.resolve_always(get_renderer("qwen").always_recorded(), tok),
            piece_of=lambda t: vocab.detokenize([t], special=True),
            model={"name": "test"}, strict=True)
    eng = BatchedEngine(
        llama, seq_map, n_batch=llama.n_batch, capture_dir=str(OUT), options=options,
        persona_heads={"default": PersonaHead("default", seq_map.persona_seqs["default"], head)},
        seats=[SeqSlot(seq=i, _n_ctx=2048) for i in range(3)])
    eng._eval_tokens(seq_map.persona_seqs["default"], 0, head, "pin")

    seen = {}  # request id -> the logits of every row it was sampled from
    make = eng._sampler_factory
    class Tap:
        def __init__(self, rid, inner):
            self.rows, self.inner, self.params = seen.setdefault(rid, []), inner, inner.params
        def sample(self, ctx, idx):
            self.rows.append(np.array(ctx.logits_ith(idx), dtype=np.float32, copy=True))
            return self.inner.sample(ctx, idx)
        def accept(self, tok, grammar):
            self.inner.accept(tok, grammar)
    eng._sampler_factory = lambda req: Tap(req.request_id, make(req))

    ask = "<|im_start|>user\\n{}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"
    asks = {
        "greedy": ("Name three colours, one a line.", {"temp": 0.0}, None),
        "sampled": ("Write one sentence about the sea.", {"temp": 1.3, "top_k": 0, "top_p": 1.0, "min_p": 0.0}, None),
        "grammar": ("Is water wet?", {"temp": 0.0}, 'root ::= "zebra crossing"'),
    }
    reqs = {}
    for i, (rid, (text, sampling, grammar)) in enumerate(asks.items()):
        seat = eng._seats[i]
        eng.prepare_seat(seat, "default")
        reqs[rid] = StreamRequest(prompt_tokens=tok(ask.format(text)), max_tokens=24, sampling_kwargs=sampling,
                                  out=Bridge(), slot=seat, seed=7, grammar=grammar, request_id=rid)
        eng._admit(reqs[rid])
    while eng._streams:
        eng._step()

    result = {}
    for rid, req in reqs.items():
        assert req.out.error is None, (rid, req.out.error)
        ref = req.slot._last_token_record
        text = "".join(req.out.chunks)
        wrote = list(req.slot._last_completion_tokens)
        if ref is None:
            result[rid] = {"ref": None, "text": text}
            continue
        rec = tr.read_record(ref.path, sha256=ref.sha256)
        rows, taps = rec.rows, seen[rid]
        worst = 0.0
        for row, v in zip(rows, taps):
            v = v.astype(np.float64)
            z = np.log(np.exp(v - v.max()).sum()) + v.max()
            top = np.argsort(-v, kind="stable")[:20]
            assert row["top_ids"].tolist() == top.tolist(), rid
            always = [np.nan if a["id"] is None else v[a["id"]] - z for a in rec.header["always"]]
            for got, want in ((row["top_logprobs"], v[top] - z), (row["normaliser"], z),
                              (row["logprob"], v[row["token"]] - z), (row["always_logprobs"], always)):
                worst = max(worst, float(np.nanmax(np.abs(np.asarray(got, np.float64) - want))))
            assert row["rank"] == 1 + int((v > v[row["token"]]).sum()), rid
        assert len(rows) == len(taps)
        ids = rows["token"][: rec.generated].tolist()
        assert ids == wrote and ref.tokens == len(wrote)
        assert b"".join(rec.piece(t) for t in ids).decode() == text, (rid, text)
        assert vocab.detokenize(ids, special=True).decode() == text
        assert rec.prompt_ids.tolist() == head + req.prompt_tokens
        assert rec.header["prompt"]["cached"] == len(head)
        result[rid] = {
            "ref": ref.as_dict(), "text": text, "worst": worst, "ranks": rows["rank"].tolist(),
            "always": rec.header["always"], "end": rec.header["end"], "sampler": rec.header["sampler"],
            "outside": int((rows["rank"] > 20).sum()), "rows": len(rows),
        }
    print("RESULT " + json.dumps(result))
""")


def _run(tmp_path, mode: str) -> dict:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OURO_LLAMA_BUNDLE=BUNDLE,
        OMP_NUM_THREADS="4",
        PYTHONPATH=str(LLMVP),
        PYTHONDONTWRITEBYTECODE="1",
    )
    r = subprocess.run(
        [sys.executable, "-c", f"PATH = {str(GGUF)!r}\n" + SCRIPT, mode, str(tmp_path)],
        cwd=str(LLMVP),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")), None)
    assert r.returncode == 0 and line, r.stdout[-2000:] + r.stderr[-6000:]
    return json.loads(line[len("RESULT ") :])


@pytest.mark.skipif(not _ready(), reason="needs a built ouro bundle and a small GGUF")
def test_the_record_is_what_the_model_said(tmp_path):
    """The row checks are the script's own asserts, against each position's logits."""
    on = _run(tmp_path, "on")
    assert all(r["worst"] < 1e-3 for r in on.values()), on
    assert len(list((tmp_path / "token_records").rglob("*.npz"))) == 3
    # greedy takes the most likely token everywhere
    assert set(on["greedy"]["ranks"]) == {1} and on["greedy"]["rows"] > 3
    # a hot stream, and one its grammar holds to words the model would not say, do not
    assert max(on["sampled"]["ranks"]) > 1
    assert on["grammar"]["text"] == "zebra crossing" and on["grammar"]["outside"] >= 1
    assert "zebra" in on["grammar"]["sampler"]["grammar"]
    assert on["sampled"]["sampler"]["temp"] == 1.3
    always = {a["name"]: a for a in on["greedy"]["always"]}
    assert all(a["id"] is not None for a in always.values()), always

    off = _run(tmp_path / "off", "off")
    assert all(r["ref"] is None for r in off.values())
    assert not (tmp_path / "off").exists() or not list(
        (tmp_path / "off").rglob("*.npz")
    )
    assert {k: r["text"] for k, r in off.items()} == {k: r["text"] for k, r in on.items()}, (
        "recording changed what was written"
    )  # fmt: skip
