# Why the DFlash2 drafter aborts under tensor split (2026-12-20)

Config `qwen3.8-27b-cuda` with `split_mode: tensor`, bundle fork-b11372, drafter z-lab Qwen3.8-27B-DFlash2-Q8_0:
the first draft aborts at `ggml/src/ggml-backend-meta.cpp:547: GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0)`
(log: draft_scheme_tensor.log; gdb printed the main thread, not the asserting one).

## The chain

1. DFlash2's candidate selector runs `ggml_top_k(res->t_logits, top_k)` INSIDE the drafter graph
   (fork-b11372 `src/models/dflash.cpp:497`, `build_dflash2_selector`; upstream-b13358-slots `src/models/dflash2.cpp:141`,
   from upstream PR #27342/#27816 "spec : add DFlash2 support (local convolution + candidate selector)").
2. The drafter has no head of its own: it borrows the target's `output.weight` (`dflash.cpp:808`,
   `model_other->output`).
3. Tensor split stores the target's `output.weight` split on axis 1, the vocabulary
   (`src/llama-model.cpp:592-597`; only DeepSeek V4's head is MIRRORED).
4. The meta backend's mul_mat rule: weight split on axis 1 x mirrored activations -> result split on axis 0
   (`ggml-backend-meta.cpp` handle_mul_mat). So the drafter's logits are vocab-sharded: half the vocabulary's scores
   on each card.
5. TOP_K is a per-row op (`handle_per_row`: also ARGSORT, ARGMAX, SUM_ROWS, CUMSUM, MEAN, the norms). It needs a
   whole row and asserts on a row-sharded input. There is no all-gather or two-stage top-k for it.

muse's drafter (`dflash-kquant.gguf`, the older DFlash arch, no selector) has no in-graph top-k: its logits leave
the graph, the backend gathers them, the CPU picks. That is why muse drafts under tensor split here.

The same per-row rule and the same in-graph top-k are in every tree on this machine (fork-b11372, upstream-b12902,
upstream-b13358, upstream-b13358-slots): an upstream limitation, not our port.

## Fix routes (none built)

1. **Mirror the target's head when a DFlash2 drafter is attached**, as llama.cpp already does for DeepSeek V4. One
   rule in `llama-model.cpp`, gated so other models keep their split. Cost here: `output.weight` is Q5_K
   [5120, 248320] = 834 MiB, so +417 MiB a card, and the final projection computed on both cards. Smallest change.
2. **A self-contained drafter**: copy the target's `token_embd` (Q3_K, 521 MiB) and `output` (834 MiB) into the
   drafter GGUF, which upstream's own comment names as the tensor-split route ("a draft with its own embeddings +
   head references no target tensors and can run on devices the target does not use (e.g. -devd with a
   tensor-split target)"). No tree change, ~1.3 GiB on the drafter's card.
3. **A two-stage top-k in the meta backend** for row-sharded input (top-k per card, gather 2k, top-k again). The
   general fix and upstream-worthy; the most work.

Measured on the rig (draft_scheme/ and draft_scheme_tensor/): tensor split plain 65.6 / 96.1 tok/s (one / two
streams), layer split plain 47.4 / 71.6, layer split + drafter [4, 4] 67.0 / 89.7. If the drafter paid on tensor split
what it pays on layer split (x1.41 / x1.25), one stream would be ~90 tok/s: a guess until measured.
