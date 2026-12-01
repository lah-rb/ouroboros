# ouro_llama results

M1's neutrality result is in PLAN.md (Status). This file holds the later milestones' registrations and results, each
registration written before its run.

## M1b: the latest upstream llama.cpp through the bindings (2026-12-01)

The operator (2026-12-01): "Can you pursue a middle milestone where you build the most recent pull of upstream
llama.cpp on this machine and run it through the bindings?"

The tree: ggml-org master at e5cd6e34b (b12902-14, committed 2026-12-01 18:38 +0100), 1,543 commits past the fork's
pin (cb7934c52, b11372-1). The fork's Python cannot run on it (its ctypes structs mirror the pinned llama.h), so
M1's byte-identity gate does not apply. Two checks instead:

- **the gate**: ouro_llama over the upstream bundle against upstream's OWN `llama-perplexity` binary from the same
  build, same model, text and settings: the perplexity computed from ouro's logits (perplexity.cpp's scoring,
  replicated in Python) must equal the tool's on every printed digit of every chunk;
- **the drift** (informative): the M1 protocol through ouro on the upstream bundle against the pinned bundle
  (tokens, logits, greedy text, state), the perplexities of the two, and single-stream speed (prefill and decode).

### Registration (2026-12-01 11:19 MST, before the build)

1. The shim needs at least one fix for API drift (a renamed or removed field or function) — 60 %.
2. All four M1 models load on upstream — 90 %.
3. Tokens are identical to the pinned bundle's on all four — 90 %.
4. Logits are NOT byte-identical on at least two of the four (kernel changes); where they differ, the largest
   logit difference is under 0.5, at least 7 of the 8 prefill rows keep their argmax, and the greedy text holds
   for at least the first 10 tokens on three of the four — 70 %.
5. **Gate:** ouro's perplexity equals `llama-perplexity`'s on every printed digit of every chunk, on every model
   run — 95 %.
6. Perplexity, upstream against pinned: |Δ| under 0.5 % on every model — 80 %.
7. Single-stream decode speed through ouro within ±10 % of the pinned bundle on every model — 60 %.

### Results (2026-12-01 11:35 MST; run `~/tmp/llama_bindings/m1b_final/`)

Bundle `upstream-b12902` (`build_bundle.py`, the same flags as the pinned bundle). Every number below comes from the
final shim source, both bundles rebuilt from it, in one chain: gate (a) on the pinned bundle again, the M1 protocol
on upstream against M1's pinned outputs (`neutrality.py --against`), then `ppl_check.py` (16 chunks of 512 tokens
of `dev/moe_stream/README.md` at 7e84c0c2, sha 8525450d…; single-stream speed through ouro on both bundles).

**The gate PASSED.** On all four models every chunk's running perplexity through ouro equals upstream's own
`llama-perplexity` on every printed digit, and all 14 `llama_context:` settings llama.cpp logged for the two
contexts are equal (for muse, the tool's `flash_attn = enabled` is llama.cpp turning auto on for a tensor split).

| model | PPL upstream | PPL pinned | Δ | prefill tok/s up / pin | decode tok/s up / pin | prefill max \|Δlogit\|, argmax | greedy holds |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B (dense) | 17.2066 | 17.2386 | −0.19 % | 6,055 / 5,775 (+4.8 %) | 147.6 / 145.6 (+1.4 %) | 0.75, 8/8 | all 48 |
| Gemma-4-12B (iSWA) | 128.2295 | 129.1401 | −0.71 % | 3,302 / 3,559 (−7.2 %) | 85.1 / 82.3 (+3.4 %) | 2.06, 8/8 | 6 |
| Qwen3.5-9B (hybrid) | 13.0911 | 13.1048 | −0.10 % | 5,001 / 4,281 (+16.8 %) | 109.7 / 104.8 (+4.7 %) | 0.50, 8/8 | 9 |
| muse-30B (tensor split) | 12.8691 | 12.9054 | −0.28 % | 1,661 / 1,724 (−3.6 %) | 61.1 / 61.2 (0.0 %) | 0.59, 8/8 | 18 |

Prefill: one 2,048-token decode, median of 3; decode: 128 greedy steps, median of 2. Run to run the same arm moved
up to ~3 % (Gemma's pinned prefill read 3,663 in the first attempt of this chain), so the ±5 % cells are within noise.

Against the registration:

1. NOT as registered: the committed shim compiles against upstream unchanged (four deprecation warnings:
   `llama_decode`, `llama_encode`, `llama_batch_init`, `llama_batch_free`). Moving to `llama_batch_ext` +
   `llama_process` was optional. The drift that did show was at the option level: upstream removed `defrag_thold`
   (deprecated; −1 = off in every run), which the shim reported as unsupported rather than passing on silently.
2. Met: all four load and run.
3. Met: tokens identical on all four.
4. FAILED as a whole: none of the four is byte-identical (met), and all 8 prefill rows keep their argmax on every
   model (met). But the largest prefill logit difference is over 0.5 on all four (0.75, 2.06, 0.502, 0.59), and the
   greedy text holds 10 tokens on only two of the four (48, 18, 9, 6).
5. **Met (the gate).**
6. FAILED on Gemma (−0.71 %); the other three are within 0.3 %. Upstream's perplexity is lower on all four.
7. Met: decode within ±5 % on all four (prefill moved −7 % to +17 %).

Notes:

- What the bindings showed: the drift between the two trees is real but small (lower perplexity everywhere on this
  text; one model slower at prefill, one much faster). The bindings themselves add nothing: on upstream they agree
  with upstream's own tool to every printed digit, and on the pinned tree with the fork byte for byte.
- The per-sequence state blob is 8 to 16 bytes larger on upstream (a format change). Loading a state saved by one
  tree into the other is untested; treat saved states as tied to their tree.
- Upstream has its own GPU cache for MoE experts kept in host memory (#29887, #30112 multi-GPU, #30966 misses run
  on the CPU; Oct–Nov 2026), now settable through the shim (`moe_cache_size`, `moe_cache_cpu_share`). It is not the
  MiMo regime (1 TB streamed from NVMe, not held in RAM), but M5 should measure it beside the streaming tree.
