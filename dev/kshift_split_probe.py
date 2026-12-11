#!/usr/bin/env python3
"""Needs the llama_cpp fork (removed from LLMVP 2026-12-11): historical.

Does a K-shift survive muse's TENSOR split? (2026-10-14)

The LLMVP abort of 2026-10-14 07:44 (GGML_ASSERT(buffer) at ggml-backend.cpp:345)
came 0.4 s after the night's only windowed seat: batched_engine.window_seat_sync
ran memory_seq_rm + memory_seq_add on a live seat, and llama.cpp applies the
resulting K-shift graph at the start of the next decode. This reproduces exactly
that sequence on the production model and placement, outside LLMVP:

  load muse (split as given, unified KV, swa_full, flash attention -- as LLMVP),
  decode --fill tokens on seq 0, drop the oldest half beyond --keep and shift the
  tail down (the window's two calls), decode one more token -> K-shift runs.

Each split runs in its OWN process (an abort kills the process, not the probe):

    LD_LIBRARY_PATH=... llmvp/.venv/bin/python dev/kshift_split_probe.py            # tensor, then layer
    LD_LIBRARY_PATH=... llmvp/.venv/bin/python dev/kshift_split_probe.py --one tensor

Needs both GPUs free of the production server.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time

MUSE = os.path.expanduser("~/models/muse-glimmer-30B-kquant-dynamic.gguf")
DRAFT = os.path.expanduser("~/models/dflash-kquant.gguf")
LLMVP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llmvp")
SPLITS = {"none": 0, "layer": 1, "tensor": 3}
N_CTX, N_BATCH, N_UBATCH = 16384, 2048, 512


def one(
    split: str, fill: int, keep: int, dflash: bool = False, forget: bool = False
) -> int:
    import llama_cpp as L

    L.llama_backend_init()
    mp = L.llama_model_default_params()
    mp.n_gpu_layers = 999
    mp.split_mode = SPLITS[split]
    ts = (ctypes.c_float * 16)(*([0.5, 0.5] + [0.0] * 14))
    mp.tensor_split = ts
    t0 = time.time()
    model = L.llama_model_load_from_file(MUSE.encode(), mp)
    cp = L.llama_context_default_params()
    cp.n_ctx, cp.n_batch, cp.n_ubatch = N_CTX, N_BATCH, N_UBATCH
    cp.n_seq_max = 2
    cp.kv_unified = True
    cp.swa_full = True
    cp.flash_attn_type = 1
    ctx = L.llama_init_from_model(model, cp)
    assert model and ctx, "load failed"
    mem = L.llama_get_memory(ctx)
    print(f"[{split}] loaded in {time.time() - t0:.0f}s; can_shift="
          f"{L.llama_memory_can_shift(mem)}", flush=True)  # fmt: skip

    vocab = L.llama_model_get_vocab(model)
    text = (
        "Raman spectra of calcite, aragonite and vaterite were recorded at 532 nm; "
        "the v1 symmetric stretch of the carbonate ion sits near 1085 cm-1. "
    ) * 400
    buf = (L.llama_token * (fill + 64))()
    n = L.llama_tokenize(
        vocab, text.encode(), len(text.encode()), buf, fill + 64, True, False
    )
    toks = list(buf[: min(abs(n), fill)])
    batch = L.llama_batch_init(N_BATCH, 0, 1)

    # --dflash: muse's drafter as LLMVP builds it (speculative_dflash.create_ctx:
    # same placement, ctx_other -> the target, q8_0 windowed cache, 256 batches),
    # filled with ZERO feature rows -- a crash test needs cells, not meaning.
    dft = inj = None
    if dflash:
        sys.path.insert(0, LLMVP)
        from inference.speculative_dflash import fused_injection

        dm = L.llama_model_load_from_file(DRAFT.encode(), mp)
        ids = L.llama_model_target_layer_ids(dm)
        layers = [ids[i] for i in range(L.llama_model_target_layer_ids_n(dm))]
        width = (
            len(layers) * L.llama_model_n_embd(model)
            if fused_injection(L.__version__)
            else L.llama_model_n_embd(dm)
        )
        dp = L.llama_context_default_params()
        dp.n_ctx, dp.n_batch, dp.n_ubatch = N_CTX, 256, 256
        dp.n_seq_max, dp.kv_unified, dp.swa_full = 2, True, False
        dp.flash_attn_type = 1
        dp.ctx_other = ctx
        dp.n_rs_seq = 0
        dp.type_k = dp.type_v = 8  # q8_0
        dft = L.llama_init_from_model(dm, dp)
        assert dft, "drafter context failed"
        L.llama_set_embeddings_nextn(dft, True, True)
        L.llama_set_causal_attn(dft, False)
        for lid in layers:  # the target extracts these inputs, as under LLMVP
            L.llama_set_embeddings_layer_inp(ctx, lid, True)
        inj = L.llama_batch_init(256, width, 1)
        print(f"[{split}] drafter attached: layers {layers}, inject width {width}",
              flush=True)  # fmt: skip

    def inject(pos0, m):
        for j in range(m):
            inj.pos[j] = pos0 + j
            inj.n_seq_id[j] = 1
            inj.seq_id[j][0] = 0
            inj.logits[j] = 0
        ctypes.memset(inj.embd, 0, m * width * 4)
        inj.n_tokens = m
        rc = L.llama_decode(dft, inj)
        assert rc == 0, f"inject rc={rc}"

    def decode(chunk, pos0):
        for i, t in enumerate(chunk):
            batch.token[i] = t
            batch.pos[i] = pos0 + i
            batch.n_seq_id[i] = 1
            batch.seq_id[i][0] = 0
            batch.logits[i] = 1 if i == len(chunk) - 1 else 0
        batch.n_tokens = len(chunk)
        rc = L.llama_decode(ctx, batch)
        assert rc == 0, f"decode rc={rc}"

    for i in range(0, len(toks), N_BATCH):
        decode(toks[i : i + N_BATCH], i)
        if dft is not None:
            for j in range(i, min(i + N_BATCH, len(toks)), 256):
                inject(j, min(256, len(toks) - j))
    n_tokens = len(toks)
    print(f"[{split}] filled seq 0 with {n_tokens} tokens", flush=True)

    # window_seat_sync's two calls
    n_discard = (n_tokens - keep) // 2
    L.llama_memory_seq_rm(mem, 0, keep, keep + n_discard)
    L.llama_memory_seq_add(mem, 0, keep + n_discard, n_tokens, -n_discard)
    if dft is not None:  # speculative_dflash mirrors every seq op
        dmem = L.llama_get_memory(dft)
        L.llama_memory_seq_rm(dmem, 0, keep, keep + n_discard)
        if forget:  # the fix: the drafter forgets the shifted span instead
            # the WHOLE seq: a gap breaks llama.cpp's "Y = X + 1" check, and
            # an empty seq accepts any next position (every drafter layer is
            # sliding-window 2,048, so the old head is out of its reach anyway)
            L.llama_memory_seq_rm(dmem, 0, 0, -1)
        else:
            L.llama_memory_seq_add(dmem, 0, keep + n_discard, n_tokens, -n_discard)
    n_tokens -= n_discard
    print(f"[{split}] windowed: dropped {n_discard}, kept {keep} head + "
          f"{n_tokens - keep} recent; decoding the next token (K-shift runs now)",
          flush=True)  # fmt: skip
    decode([toks[-1]], n_tokens)
    print(f"[{split}] target decode after the shift OK", flush=True)
    if dft is not None:
        inject(n_tokens, 1)
        print(f"[{split}] drafter inject after the shift OK", flush=True)
    logits = L.llama_get_logits_ith(ctx, 0)
    best = max(range(L.llama_vocab_n_tokens(vocab)), key=lambda j: logits[j])
    print(f"[{split}] SHIFT OK -- next-token argmax {best}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", choices=sorted(SPLITS))
    ap.add_argument("--fill", type=int, default=6000)
    ap.add_argument("--keep", type=int, default=1855)
    ap.add_argument("--splits", default="tensor,layer")
    ap.add_argument("--dflash", action="store_true")
    ap.add_argument("--drafter-forget", action="store_true")
    a = ap.parse_args()
    if a.one:
        return one(a.one, a.fill, a.keep, a.dflash, a.drafter_forget)
    verdicts = {}
    for split in a.splits.split(","):
        p = subprocess.run(
            [sys.executable, __file__, "--one", split, "--fill", str(a.fill),
             "--keep", str(a.keep)] + (["--dflash"] if a.dflash else [])
            + (["--drafter-forget"] if a.drafter_forget else []),
            capture_output=True, text=True,
        )  # fmt: skip
        tail = [ln for ln in (p.stdout + p.stderr).splitlines()
                if ln.startswith("[") or "GGML_ASSERT" in ln or "error" in ln.lower()]  # fmt: skip
        print(
            "\n".join(ln for ln in tail if not ln.startswith("[New LWP"))[-2000:],
            flush=True,
        )
        verdicts[split] = (
            "SURVIVED" if p.returncode == 0 else f"DIED (exit {p.returncode})"
        )
    print("VERDICTS", verdicts, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
