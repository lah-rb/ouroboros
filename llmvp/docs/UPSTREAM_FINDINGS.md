# Upstream findings

Faults and surprises found in llama.cpp, and in the Python binding over it,
while running LLMvp: what was seen, how sure we are of the cause, how LLMvp
lives with it, and what an upstream report would need. Nothing here has been
reported upstream unless its entry says so.

Kept so the findings can be managed in one place and upstreamed later, when
there is time for it. Add an entry when a workaround goes into LLMvp because
of something upstream does; update the status when upstream changes.

## The stack these were found on

- Binding: JamePeng's llama-cpp-python fork, 0.4.8 at ef94af52 (pinned in
  `pyproject.toml` until 2026-12-11, when LLMvp moved to its own binding,
  `ouro_llama`, and the pin was removed). It vendors llama.cpp as a git
  submodule and applies no patches of its own to it.
- llama.cpp: ggml-org/llama.cpp at cbb1c1c5 (2026-11-21), as vendored by that
  binding.

So far every finding below is in llama.cpp itself. The binding only passes
the parameters through (`n_rs_seq`, the context parameters) and exposes the
calls (`memory_seq_rm`, `decode`).

## How an entry is laid out

- **Status:** open, worked around in LLMvp, reported, or fixed upstream (with
  the upstream commit).
- **Kind:** correctness, performance or crash.
- **Where:** the upstream file and function, and the upstream change that
  brought the code in, where known.
- **Seen:** model, backend, machine and load.
- **Cause:** what was measured, and what was only read from the source. The
  two are kept apart.
- **LLMvp:** how LLMvp works around it, with the commit.
- **Evidence:** the probes and results that show it.
- **Before reporting:** what to check or build first.

---

## 1. The recurrent rollback ring loses its place when one decode runs as several ubatches

- **Status:** worked around in LLMvp; not reported.
- **Kind:** correctness. A rollback is refused, or worse, taken from the wrong
  state without an error.
- **Where:** `src/llama-memory-recurrent.cpp`.
  - The rollback ring (`n_rs_seq` snapshots a sequence) came with MTP support
    (#22673, 2026-05-16; cleaned up in #23269).
  - `cell.rs_max`, the deepest rollback the last ubatch guarantees, and the
    refusal in `seq_rm` that reads it came with #31368 (2026-10-30, "memory:
    refuse rollbacks past the snapshots of the last ubatch").
  - `find_slot`'s gather, which moves the cells of a ubatch's sequences next
    to each other, swaps `pos`, `src` and `seq_id` of two cells but not
    `rs_max`.
- **Seen:** Qwen3.8-27B Q8_0 (a hybrid with GDN layers), Metal (M1 Ultra),
  ring 5, a unified cache of 16 sequences. Some sequences bring 1 + k rows
  (a token and k draft tokens for verification) while others bring a
  different number (a read, or a token alone) in the same `llama_decode`. It
  never happened with one sequence.
- **Cause, measured:** in a bare probe of the step shape, of 2,070 partial
  rollbacks (`seq_rm` back by the rejected draft rows) 5 were refused and 79
  of 1,718 checks were wrong. A wrong check means the next logits were 2 to
  10 off a clean recomputation of the same history on a second context.
  Every right check was within 0.011. A sequence stays wrong once it is.
- **Cause, read from the source and not proven:** a decode whose sequences
  bring unequal row counts is split into several ubatches (`split_equal`
  keeps a sequence's trailing `1 + n_rs_seq` tokens in one ubatch, but cannot
  make the sequences equal). Each ubatch's `find_slot` can move cells
  belonging to sequences that are not in it. Because `rs_max` does not move
  with the cell, a sequence moved by a later ubatch of the same decode carries
  another cell's bound. Its rollback is then refused when that bound is too
  small, and otherwise accepted against snapshots that may not be its own.
  The refusal and wrong-state counts above fit this reading; the code path
  was not traced in a debugger.
- **LLMvp:** `BatchedEngine._step` (inference/batched_engine.py) decodes the
  streams whose draft rows may be rolled back in a decode of their own: equal
  rows, no more than one ubatch, cut before anything else decodes. The plain
  rows and the reads decode after them. A step of whole blocks only, and the
  non-hybrid profile, decode as before. Commit 6e935fa in the site copy
  ("Hybrid drafting: rows that may be cut decode on their own, ahead of the
  reads"), c7ee1a06 in Ouroboros.
- **Evidence:**
  - `dev/rs_mixed_step_probe.py [removed 2026-12-13, last in 758bf24f]`: mode `one` is the old step shape, mode
    `split` the fixed one. Its docstring has the readings.
  - `dev/rs_rollback_results/mixed_step_qwen38_27b_q8_metal_*.json`: in the
    split order, no rollback refused and none wrong over blocks 1 to 4, with
    the attention slices on and off (entry 2).
  - `tests/test_hybrid_batched.py`: the engine-side tests (a fake context
    that drops the ring on a decode of unequal rows).
- **Exposure before the fix:** the engine has drafted on hybrid models since
  2026-11-29. Between then and 2026-12-03 a step could take this path
  whenever two to five streams were answered at once. Past answers were not
  checked; the owner judged it too rare to chase.
- **Before reporting:**
  - Check upstream master since cbb1c1c5 for changes to `find_slot`'s gather
    and to `rs_max`.
  - Write a repro in C++ against the public API, not through LLMvp: two or
    more sequences in one `llama_decode`, one bringing `n_rs_seq + 1` rows
    and another a different count. Then `seq_rm` the first back by 1 to
    `n_rs_seq`, and compare its next logits with a clean recomputation.
  - The `rollback_bound` test that #31368 added is the natural home for the
    repro.

## 2. Per-sequence attention slices slow a pass of many short sequences over a long shared prefix

- **Status:** worked around in LLMvp (a config option); not reported.
- **Kind:** performance, Metal. Also memory.
- **Where:** #29510 (2026-11-03, "llama : flash_attn_ext_rows - more
  efficient unified kv for multi-seq").
  - A unified cache now runs attention as one slice a sequence
    (`get_n_kv_slices`).
  - ggml-metal takes its few-query "vec" kernel when a slice has under 20
    rows (`ggml_metal_op_flash_attn_ext_use_vec`).
  - The environment variable `LLAMA_KV_ROWS_DISABLE`, read when a context is
    created, returns to one full-mask pass over the cache.
- **Seen:** the same model and machine as entry 1. A 31,500-token prefix is
  forked to every sequence, and each sequence then holds a few hundred to a
  few thousand tokens of its own.
- **Cause, measured:**
  - Bare target, one pass of 60 rows over that prefix: 0.44 s as 1 x 60 or
    2 x 30, and 0.77 s as 4 x 15 or 15 x 4.
  - Through the engine, 15 sequences writing, all streams together: plain
    56.0 to 65.6 tok/s, and drafting 3 tokens a stream 54.7 to 93.5 tok/s.
    Tokens a verify step did not change.
  - Reserved compute buffer: target 16,617 to 1,268 MiB, drafter 2,653 to
    797 MiB.
  - Logits: the same top token in 135 of 135 rows, with the largest
    difference 0.011.
  - With the slices off, a pass's cost rises in flats of 32 rows. The best
    draft block is then the one that fills a flat, so the measured drafting
    scheme by streams writing is jagged.
- **Cause, not measured:** why the vec kernel loses here. The likely reason
  is that each short slice re-reads the long shared prefix that one full pass
  reads once, but this was not profiled. The PR's own case, short or
  unshared prefixes, may well gain from slices, as intended.
- **LLMvp:** `model.kv_rows` (core/config.py, applied in
  `inference/llama_compat.apply_kv_rows`): None leaves llama.cpp's default,
  False sets `LLAMA_KV_ROWS_DISABLE` before the first context is made, and
  True clears it. Commit f29f2dc in the site copy, 53b5c8ed in Ouroboros.
  The Kippa server runs with it off since 2026-12-03.
- **Evidence:** the benches and their readings are in the site copy's Kippa
  results, `dev/kippa/gold/results/attn_slices_20261203/`:
  - `shape_bench.py` and `NOTES.md` for the pass shapes.
  - `draft_scheme_20261203/` beside it for the scheme.
  - `kv_rows_20261203/` beside it for a gold run on both settings.
- **Before reporting:**
  - Check upstream master since cbb1c1c5 for changes to the vec kernel's
    threshold or to the slicing.
  - Measure on CUDA (the 3090 workstation): not done.
  - A bench without LLMvp (llama-batched-bench with a long shared prompt and
    many parallel sequences) would make the case on upstream's own tools.

---

## Also known: upstream behaviour LLMvp works around, noted in its code

Each of these is recorded where LLMvp guards against it. They were not
written up as findings at the time. Expand one into an entry above if it is
ever taken upstream.

- **A position shift on a recurrent cache aborts the process.** On GDN
  hybrids, `seq_add` on the recurrent memory aborts. The batched engine
  refuses windowing on hybrid models, and `tests/test_hybrid_batched.py`
  fails if `seq_add` reaches one.
- **A DFlash drafter's K-shift aborts the process.** The attachment forgets
  the sequence instead. See `tests/test_speculative_dflash.py`; a probe
  reproduced the abort under tensor and layer split on 2026-10-14
  (`GGML_ASSERT(buffer)` at `ggml-backend.cpp:345`).
- **The DFlash2 draft graph aborts when a batch's blocks differ in length.**
  This is `GGML_ASSERT(n_tokens % n_blocks == 0)` in `models/dflash2.cpp`.
  Every block is drafted at the longest length asked for (see
  `inference/speculative_dflash.py`, module docstring).
- **The tensor-split ("meta") backend aborted building a second context on
  the same model** (`GGML_ASSERT(meta_buf_ctx->bufs[i])` in
  `ggml-backend-meta.cpp`, 2026-09-29). It no longer reproduces on bundle
  fork-b11372: a second context builds under tensor split, the September
  case included (2026-12-13, `~/tmp/editing_pass/gpu/k/tensor/`), and the
  backend's refusal of one (the private vision context) was removed.
- **Metal residency sets break a second live context on one device.** Command
  buffers fail with a false "Insufficient Memory". A multi-instance pool sets
  `GGML_METAL_NO_RESIDENCY=1` (`inference/backends/llama_cpp_backend.py`).
- **Non-causal image tokens that do not fit one micro-batch abort the
  process.** `inference/vision_head.py` refuses them first.
- **An ON_DEVICE checkpoint with a missing device buffer aborts the
  process.** LLMvp keeps its turn checkpoints in host memory
  (`inference/turn_checkpoint.py`). Whether this is llama.cpp's or the
  binding's was not traced.
- **The process aborts at exit after an in-process engine run on Metal.** The
  abort is at `ggml-metal-device.m:1041` (residency sets not empty). It comes
  after the results are written and is harmless: check the result file, not
  the exit code.
