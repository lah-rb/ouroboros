"""M-RoPE images on a real hybrid cache, on the CPU (2026-12-21).

tests/test_vision_mrope_seats.py drives the engine over CellCtx, which has no
rollback ring and refuses a tail cut through rows a recurrent state holds. The
paths it can only model are run here on llama.cpp itself: OvisOCR2 (the
qwen35 hybrid architecture, attention beside gated-delta recurrent layers,
with a qwen3vl_merger projector: M-RoPE), loaded with no GPU visible, the real
BatchedEngine on its context (the restricted profile with a rollback ring,
spares and a splice scratch), the real projector and the real install. A tiny
generated image keeps each encode short.

  * an image's cells all at its first position, the KV ending there, and the
    next row taken past it (llama.cpp's own consistency rule);
  * two images on one seat;
  * the turn's prompt read past an image, its last rows cut back inside the
    rollback ring, the turn on from there: the first sampled row's logits
    equal the uncut seat's bit for bit (on the CPU another seat's layout
    leaves them so);
  * a cut inside an image's positions, then a turn from there;
  * KV pressure on the first chunk after an image (the decode answering 1,
    as llama.cpp does when no slot is found, with nothing applied): the
    rollback is verified on the real cache, and the turn's logits and tokens
    are the reference's;
  * the stale-body head splice over a body that ends on an image.

Skipped without the bundle or the model files ($OURO_LLAMA_TEST_BUNDLE,
$OURO_LLAMA_TEST_VL_GGUF, $OURO_LLAMA_TEST_VL_MMPROJ).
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
OVIS = Path.home() / "models" / "OvisOCR2-GGUF"
GGUF = Path(
    os.environ.get("OURO_LLAMA_TEST_VL_GGUF") or OVIS / "ATH-MaaS_OvisOCR2-Q8_0.gguf"
)
MMPROJ = Path(
    os.environ.get("OURO_LLAMA_TEST_VL_MMPROJ")
    or OVIS / "mmproj-ATH-MaaS_OvisOCR2-f16.gguf"
)


def _ready() -> bool:
    try:
        from ouro_llama._lib import resolve_bundle

        resolve_bundle(BUNDLE)
        return GGUF.is_file() and MMPROJ.is_file()
    except Exception:
        return False


SCRIPT = textwrap.dedent("""
    import json, struct, zlib

    import numpy as np

    from inference.batched_engine import (
        BatchedEngine, CacheProfile, EngineOptions, PersonaHead, SeqSlot,
        StreamRequest, plan_seq_map,
    )
    from inference.llama_compat import llama_class
    from inference.load_options import context_options, model_options
    from inference.vision_batched import MtmdEncoder, install_multimodal_prefix
    import asyncio, concurrent.futures

    RING = 32

    def png(w, h, salt):
        raw = b"".join(
            b"\\x00" + bytes(v for x in range(w) for v in (
                (x * 7 + salt) % 256, (y * 5 + salt) % 256, ((x ^ y) + salt) % 256))
            for y in range(h))
        def chunk(kind, data):
            return (struct.pack(">I", len(data)) + kind + data
                    + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
        return (b"\\x89PNG\\r\\n\\x1a\\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))

    model = {"n_ctx": 4096, "n_batch": 512, "n_ubatch": 512, "n_gpu_layers": 0,
             "kv_unified": True, "swa_full": True}
    seq_map = plan_seq_map(3, [], ["lvl"], spares=True, splice_scratch=True)
    co = context_options(model, n_seq_max=seq_map.n_seq_max, n_threads=8, n_rs_seq=RING)
    llama = llama_class()(PATH, model_options(model), co, seed=1, verbose=False)
    ring = int(llama._ctx.int("n_rs_seq"))
    tok = lambda text: list(llama._model.tokenize(text.encode(), add_special=False, parse_special=True))

    head = tok("<|im_start|>system\\nYou read images.<|im_end|>\\n")
    lvl = head[:-1] + tok("\\n\\n")[:1]
    heads = {"default": PersonaHead("default", seq_map.persona_seqs["default"], head)}
    levels = {"lvl": PersonaHead("lvl", seq_map.reasoning_seqs["lvl"], lvl, line="lvl")}
    seats = [SeqSlot(seq=i, _n_ctx=4096, spare_seq=seq_map.spare_seqs[i]) for i in range(3)]

    class Greedy:
        first = None  # the logits of a turn's first sampled row
        def sample(self, ctx, idx):
            logits = np.array(ctx.logits_ith(idx), dtype=np.float64)
            if Greedy.first is None:
                Greedy.first = logits
            return int(np.argmax(logits))
        def accept(self, tok, grammar):
            pass

    class Bridge:
        def __init__(self):
            self.chunks, self.error, self.done, self.closed = [], None, False, False
        def emit(self, text):
            self.chunks.append(text)
        def finish(self, error=None):
            self.error, self.done = error, True

    eng = BatchedEngine(
        llama, seq_map, n_batch=llama.n_batch, capture_dir="/tmp/llmvp-test-captures",
        options=EngineOptions(family="qwen", count_shared_head_once=False,
                              long_cycle_guard=False, model_name="",
                              repetition_guard=lambda: None),
        persona_heads=heads, reasoning_heads=levels, seats=seats,
        profile=CacheProfile(restricted=True, recurrent=True, rs_ring=ring),
        sampler_factory=lambda req: Greedy(), is_eog=lambda t: False,
    )

    def inline(fn):
        fut = concurrent.futures.Future()
        fut.set_result(fn())
        return fut

    eng.control = inline
    eng._eval_tokens(heads["default"].seq, 0, head, "pin")
    eng._eval_tokens(levels["lvl"].seq, 0, lvl, "pin")

    enc = MtmdEncoder(MMPROJ, n_threads=8, use_gpu=False)
    enc.ensure(llama._model)
    prompt = ("<|im_start|>user\\n" + enc.marker + "Describe the image.<|im_end|>\\n"
              "<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n")
    images = {"a": png(128, 96, 0), "b": png(96, 64, 40)}
    end = lambda seat: int(llama._ctx.memory_seq_pos_max(seat.seq))

    def install(seat, which="a"):
        split = enc.split_prompt(prompt, [images[which]], add_special=seat.n_tokens == 0)
        try:
            asyncio.run(install_multimodal_prefix(
                eng, enc, seat, split, llama._model.int("n_embd_inp"), llama.n_batch))
            return list(split.text2)
        finally:
            split.free()

    def turn(seat, prompt_tokens, n=12, rid="t"):
        Greedy.first = None
        req = StreamRequest(prompt_tokens=list(prompt_tokens), max_tokens=n,
                            sampling_kwargs={}, out=Bridge(), slot=seat, request_id=rid)
        eng._admit(req)
        while eng._has_active_streams():
            eng._step()
        assert req.out.error is None, req.out.error
        return list(seat._last_completion_tokens), Greedy.first

    def off(logits):  # the largest logit difference from the reference's
        return float(np.abs(logits - reference_logits).max())

    out = {"ring": ring}
    s0, s1, s2 = seats

    # the reference: an image, then a turn
    eng.prepare_seat(s0, "default")
    text2 = install(s0)
    gap = s0.media_gaps[-1]
    out["image"] = {"last": gap.last, "end": gap.end, "debt": gap.debt,
                    "kv_end": end(s0), "n_tokens": s0.n_tokens}
    reference, reference_logits = turn(s0, text2)
    out["reference"] = reference
    # the same turn on another seat, the cache laid out differently: on the
    # CPU the logits are the reference's bit for bit, so every comparison
    # below is exact
    eng.prepare_seat(s1, "default")
    install(s1)
    tokens, logits = turn(s1, text2)
    out["another_seat"] = {"same_tokens": tokens == reference, "off": off(logits)}

    # two images on one seat, then a turn past the second
    eng.prepare_seat(s1, "default")
    install(s1, "a")
    text2_b = install(s1, "b")
    out["two_images"] = {"gaps": [[g.last, g.end, g.debt] for g in s1.media_gaps],
                         "kv_end": end(s1), "kv_end_says": s1.kv_end()}
    out["two_images"]["turn"] = len(turn(s1, text2_b, n=6)[0])

    # the turn's prompt read past the image in one decode, its last rows cut
    # back inside the rollback ring (as a draft's rejected rows are), the
    # turn on from there. (A cut of EVERY row of the last decode is accepted
    # and inexact on this tree, after an image or not: measured 0.37-1.47
    # logits off; no engine path cuts a whole decode.)
    eng.prepare_seat(s1, "default")
    install(s1)
    image_end = s1.n_tokens
    eng.eval_tokens_on_slot(s1, text2[:-1])
    back = image_end + len(text2) - 4
    out["ring_cut"] = {"back": back, "ok": eng._rewind_seq(s1, back),
                       "kv_end": end(s1), "kv_end_says": s1.kv_end(back)}
    del s1.input_ids[back:]
    s1.n_tokens = back
    tokens, logits = turn(s1, text2[back - image_end:])
    out["ring_cut"].update(same_tokens=tokens == reference, off=off(logits))

    # a cut inside the image's positions, then a turn from there
    eng.prepare_seat(s1, "default")
    install(s1)
    g = s1.media_gaps[-1]
    inside = g.last + 2
    ok = eng._rewind_seq(s1, inside)
    del s1.input_ids[inside:]
    s1.n_tokens = inside
    out["inside_cut"] = {"ok": ok, "kv_end": end(s1), "kv_end_says": s1.kv_end(),
                         "gap": [[x.last, x.end, x.debt] for x in s1.media_gaps]}
    out["inside_cut"]["turn"] = len(turn(s1, text2, n=6)[0])

    # KV pressure on the first chunk after the image
    eng.prepare_seat(s1, "default")
    install(s1)
    real = llama._ctx

    class Full:
        # llama.cpp's answer when no slot is found: 1, nothing applied
        left = 1
        def __getattr__(self, name):
            return getattr(real, name)
        def decode(self, batch):
            if Full.left:
                Full.left -= 1
                return 1
            return real.decode(batch)

    llama._ctx = Full()
    try:
        tokens, logits = turn(s1, text2)
    finally:
        llama._ctx = real
    out["pressure"] = {"events": eng._h_kv_pressure_events, "scrubs": eng.h_hybrid_scrubs,
                       "same_tokens": tokens == reference, "off": off(logits)}

    # the stale-body splice over a body that ends on the image
    eng.prepare_seat(s2, "default")
    install(s2)
    n = s2.n_tokens
    out["splice"] = {"result": eng._splice_stale_body(s2, levels["lvl"]).name,
                     "kv_end": end(s2), "kv_end_says": s2.kv_end(), "n_tokens": s2.n_tokens == n}
    out["splice"]["turn"] = len(turn(s2, text2, n=6)[0])
    out["conflicts"] = eng.h_seq_conflicts
    out["scrubs"] = eng.h_hybrid_scrubs
    print("RESULT " + json.dumps(out))
    """)


@pytest.mark.skipif(
    not _ready(), reason="needs a built ouro bundle and the OvisOCR2 GGUF + mmproj"
)
def test_m_rope_images_on_a_real_hybrid_cache():
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OURO_LLAMA_BUNDLE=BUNDLE,
        PYTHONPATH=str(LLMVP),
        PYTHONDONTWRITEBYTECODE="1",
    )
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            f"PATH = {str(GGUF)!r}\nMMPROJ = {str(MMPROJ)!r}\n" + SCRIPT,
        ],
        cwd=str(LLMVP),
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")), None)
    assert r.returncode == 0 and line, r.stdout[-2000:] + r.stderr[-6000:]
    out = json.loads(line[len("RESULT ") :])
    image = out["image"]
    assert out["ring"] >= 32
    # every cell at the image's first position: the KV ends there
    assert image["kv_end"] == image["last"] and image["end"] == image["n_tokens"]
    assert image["debt"] > 0 and image["end"] - image["last"] > 1
    assert len(out["reference"]) == 12
    assert out["another_seat"] == {"same_tokens": True, "off": 0.0}
    two = out["two_images"]
    assert (
        len(two["gaps"]) == 2
        and two["kv_end"] == two["kv_end_says"] == two["gaps"][1][0]
    )
    assert two["turn"] == 6
    ring = out["ring_cut"]
    assert ring["ok"] and ring["kv_end"] == ring["kv_end_says"] == ring["back"] - 1
    assert ring["same_tokens"] and ring["off"] == 0.0, "a ring cut after the image"
    inside = out["inside_cut"]
    assert inside["ok"] and inside["kv_end"] == inside["kv_end_says"] == image["last"]
    assert inside["gap"][0][:2] == [image["last"], image["last"] + 2]
    assert inside["turn"] == 6
    pressure = out["pressure"]
    assert pressure["events"] == 1 and pressure["scrubs"] == 0
    assert (
        pressure["same_tokens"] and pressure["off"] == 0.0
    ), "after a pressure rollback"
    splice = out["splice"]
    assert splice["result"] == "SPLICED" and splice["n_tokens"]
    assert splice["kv_end"] == splice["kv_end_says"] == image["last"]
    assert splice["turn"] == 6
    assert out["conflicts"] == 0 and out["scrubs"] == 0
