#!/usr/bin/env python3
"""Which step of LLMVP's batched engine stops llama.cpp reusing its compute graph? (2026-12-06)

Under LLMVP GLM-5.3-Flash rebuilt the graph on every generated token (n_reused 0 of 199; ~30 ms a token), while the
tree's llama-completion reuses it on all but the first, with one sequence or two. This drives the bundle directly,
through the config's own stack, and reads llama.cpp's n_reused after each arrangement:

  plain    a prompt on seq 0, then single tokens on seq 0
  forked   a head on seq 1, seq 0 forked from it (the engine's pinned persona head), then single tokens on seq 0

    cd llmvp && LD_LIBRARY_PATH=~/cuda-libs .venv/bin/python -u ../dev/moe_stream/glm53_port/reuse_probe.py

Another streamed config: PROBE_CONFIG=<name> [PROBE_SLOTS=<n>] in front (2026-12-07, GLM-5.3: PROBE_CONFIG=glm-5.3
PROBE_SLOTS=8). The split mode is the config's.
"""

from __future__ import annotations

import logging
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
LLMVP = HERE.parent.parent.parent / "llmvp"
sys.path.insert(0, str(LLMVP))
os.chdir(LLMVP)
N = 24


def main() -> None:
    from core.config import _resolve_raw_config, resolve_config_path

    raw, *_ = _resolve_raw_config(
        pathlib.Path(resolve_config_path(os.environ.get("PROBE_CONFIG", "glm-5.3-flash"))).resolve(),
        logging.getLogger("p"),
        apply_n_ctx=True,
    )
    m = raw["model"]
    for k, v in (m.get("ouro_env") or {}).items():
        os.environ[str(k)] = str(v)
    os.environ["LLAMA_MOE_STREAM_RAM_CACHE_GB"] = "32"
    from ouro_llama.compat import OuroLlama

    ll = OuroLlama(
        m["path"], bundle=m["ouro_bundle"], n_ctx=8192, n_seq_max=2, n_gpu_layers=-1,
        split_mode={"layer": 1, "tensor": 3}[str(m.get("split_mode") or "tensor")], tensor_split=m.get("tensor_split", [1.0, 1.0]), n_batch=512, n_ubatch=512,
        flash_attn_type=1, swa_full=False, kv_unified=True, seed=1, verbose=bool(os.environ.get("PROBE_VERBOSE")),
        moe_stream=True, moe_stream_slots=int(os.environ.get("PROBE_SLOTS", "24")),
        moe_stream_io_threads=int(m.get("moe_stream_io_threads", 8)), moe_stream_direct=bool(m.get("moe_stream_direct")),
    )  # fmt: skip
    ctx, b = ll._ctx, ll._batch
    head = list(ll._model.tokenize(b"[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>You are a careful assistant." * 6,
                                   add_bos=False, special=True))  # fmt: skip
    tail = list(
        ll._model.tokenize(
            b"<|user|>Count from one to forty in words.<|assistant|><think>",
            add_bos=False,
            special=True,
        )
    )
    gen = list(ll._model.tokenize(b" one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
                                  b" fifteen sixteen seventeen eighteen nineteen twenty twenty-one", add_bos=False, special=False))[:N]  # fmt: skip

    def feed(tokens, start, seq, logits_last=True):
        b.reset()
        flags = [False] * len(tokens)
        if logits_last:
            flags[-1] = True
        b.add_sequence(tokens, [start + i for i in range(len(tokens))], [seq], flags)
        assert ctx.decode(b) == 0
        if logits_last:
            ctx.get_logits_ith(
                len(tokens) - 1
            )  # llama.cpp books a decode's time when its logits are read

    def singles(start, seq):
        ctx.perf_reset()
        for i, t in enumerate(gen):
            feed([t], start + i, seq)
        p = ctx.perf()
        return {
            k: round(v, 1)
            for k, v in p.items()
            if k in ("n_reused", "n_eval", "t_eval_ms", "n_p_eval")
        }

    # plain: everything on seq 0
    ctx.memory_clear()
    feed(head + tail, 0, 0)
    print(
        "plain   (seq 0 only):         ", singles(len(head) + len(tail), 0), flush=True
    )
    # forked: the head on seq 1, seq 0 forked from it, the turn on seq 0
    ctx.memory_clear()
    feed(head, 0, 1, logits_last=False)
    ctx.memory_seq_cp(1, 0, 0, -1)
    feed(tail, len(head), 0)
    print(
        "forked  (head on seq 1 -> 0): ", singles(len(head) + len(tail), 0), flush=True
    )
    # forked, then the head's sequence dropped
    ctx.memory_clear()
    feed(head, 0, 1, logits_last=False)
    ctx.memory_seq_cp(1, 0, 0, -1)
    ctx.memory_seq_rm(1, 0, -1)
    feed(tail, len(head), 0)
    print(
        "forked, head seq removed:     ", singles(len(head) + len(tail), 0), flush=True
    )


if __name__ == "__main__":
    main()
