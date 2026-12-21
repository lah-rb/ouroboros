# meta_gather: DFlash2 drafters under tensor split (2026-12-20/21)

The operator, 2026-12-20: "Dflash2 is becoming more common, so can you set a fable agent to design the fix 3 and
opus agents to implement it? You can pause the mission to test the fix and resume it on whatever strategy ends up
being faster."

**The problem** (`ROOT_CAUSE.md`). A DFlash2 drafter aborts at its first draft under tensor split
(`ggml-backend-meta.cpp:547`). Its candidate selector runs TOP_K, then GET_ROWS, over logits from the target's
borrowed output head, which tensor split leaves split by vocabulary. The meta backend's per-row ops need whole rows.
Upstream has the same code in every tree on the rig.

**The fix** (`DESIGN.md`, designed by a Fable agent). For a node that needs whole rows of a row-split source (the 14
per-row ops, and GET_ROWS from a row-split table), the meta backend:
1. gathers the slices onto one device with exact peer copies (not the AllReduce path, which is BF16 on the wire);
2. computes the node there with its normal kernel;
3. sends the small result to the other devices through scratch on each receiver.

The selector's GET_ROWS reuses the TOP_K's gather. Graphs that run today never take the new path. Built by Opus agents:
- `0001-...patch`: the fix, one file (`ggml/src/ggml-backend-meta.cpp`, +429 -6).
- `0002-...patch`: the test, `tests/test-backend-meta-gather.cpp`.

Both are on base `cb7934c52` (fork-b11372). The fix applies cleanly to upstream-b13358 and upstream-b13358-slots
(`git apply --check`).

The implementer departed from the design in five places, all judged right by an independent review:
- The broadcast goes through scratch on the receiving device (the design's direct peer write raced).
- All devices synchronise before a gather buffer grows.
- A parallel-branch AllReduce delay stops at a gathered node.
- The CONCAT support assert moved after allocation.
- Split states are computed only for per-row ops and GET_ROWS. After the review this was narrowed further: no
  zero-filled split states for absent sources.

## The bundle
`fork-b11372-gather`:
- Built with `llmvp.py --build-bundle --tree /mnt/rockolmo2/build/ouro_trees/fork-b11372-gather` (branch
  `meta-gather`: e0f0e17ca the fix, 4f5158b5c the test).
- Lives at `/mnt/rockolmo2/llmvp_backends/fork-b11372-gather`, linked from `~/llmvp_backends/`.
- Manifest commit 4f5158b5c, clean.
- The machine's default bundle (fork-b11372) is unchanged.

## Results
CPU only (meta devices of 2 and 3 CPU devices):
- Before the fix, every row-split case aborts: at :547, and at :541 for GET_ROWS.
- With the fix: 90/90 on 2 devices and 126/126 on 3.
- Two mutations of the fix (a stale alias, the reverse device order) are caught.

On the two 3090s (2026-12-21, the overnight arm paused):

| Check | Result |
|---|---|
| test-backend-meta-gather | 90/90; also with `GGML_META_DEBUG=1`, and with `GGML_CUDA_P2P=1` |
| The gather's cost per drafting step | 1.3 % (1 stream) / 2.1 % (2 streams); with P2P 0.2 % / 0.3 % |
| ppl-gate, stream-gate (tensor split, Qwen3.8 IQ4_XS), neutrality | PASS |
| muse-glimmer-30b-cuda parity against fork-b11372 | byte-identical, all 12 scenarios |
| Plain decoding, both bundles back to back | no regression (67.5 / 67.3 against 67.4 / 67.3 tok/s at one asker) |
| The drafter under tensor split | drafts, 74 % of first drafts taken at block 4 (layer split 67 %) |
| With against without the drafter | as close as the layer-split baseline (clear-margin positions all agree) |

tok/s end to end, one / two askers:

| Strategy | 1 | 2 |
|---|---:|---:|
| Layer split, plain | 47.4 | 71.6 |
| Layer split + drafter [4, 4] (`qwen3.8-27b-cuda`) | 67.0 | 89.7 |
| Tensor split, plain | 67.5 | 100.0 |
| **Tensor split + gather + drafter [3, 4]** (`qwen3.8-27b-cuda-tensor`) | **82.7** | **106.1** |

## Open: tensor split loses a session turn after a rollback (not the fix)
In LLMVP's parity rollback scenario, the turn after an ABANDONED session turn came back empty in 4 of 4 tensor-split
runs:
- both bundles;
- with and without the drafter.

Layer split answered in 2 of 2. It is pre-existing: tensor split on fork-b11372 without the drafter is byte-identical
to the gather bundle, failure included.

Degenerate, cancelled and failed turns roll back through the same path. Polish sessions are exactly where those
happen, so the overnight arm was resumed on the layer split (2026-12-21 01:05), not the faster tensor split. It is
the operator's call.

Records: `/mnt/rockolmo2/dflash2_tsplit/` (`t1/`, `t2/`, `t3/`, `t4_plain_b2b/`, `draft_scheme_tensor_gather/`).

## Not covered
- DSpark drafters and reduced-vocabulary drafters fail earlier, on other rules (DESIGN.md 2.3).
- The gather scratch on the gather device is not known to LLMVP's governor: about 7 MB at 5 rows, about 191 MB at
  16 streams x 8 rows (review finding 1).
- LLMVP reads the drafter's whole logits to the host at every draft, though a DFlash2 drafter never uses them
  (DESIGN.md section 1, point 5): a separate saving, on layer split too.
