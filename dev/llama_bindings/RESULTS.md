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

## M2: sampling, multimodal, DFlash hooks, turn checkpoints (2026-12-01)

The operator (2026-12-01): "That looks good and is roughly the update burden I expected this move to take on.
Continue to step 2."

The gate was set in PLAN.md before the work: each piece byte-identical to the fork on its own probe, over the
same bundle. No timestamped forecast was written before these runs; the gate is an identity, not an estimate.

What was added: the shim's sampler surface (llama.cpp's constructors, the chain, apply / accept / reset / clone,
a callback sampler; the candidate structs asserted at compile time to keep llama.cpp's layout), linked contexts
(`ctx_other`, for drafters), and libmtmd (init, marker, bitmaps, tokenize into chunks, chunk inspection, encode,
mtmd's image-decode helper); in the package, `sampling.py` (a step-for-step port of the fork's LlamaSamplingParams /
LlamaSamplingContext / LlamaSampler / CustomSampler / GrammarSampler / LlamaTokenDataArray), `mtmd.py`, and the
DFlash hooks and `other=` on `Context`. The same source builds against both trees with no tree-specific code.

### Results (run `~/tmp/llama_bindings/m2_final/`; `m2_probe.py`)

**All gates PASSED** on the final code, in one chain: gate (a) again (4 / 4), the M2 probes (6 / 6), and M1b's
perplexity gate on upstream (4 / 4).

| probe | model | fork vs ouro | what it covered |
|---|---|---|---|
| sampling | Qwen2.5-7B | identical | 9 chains × 40 tokens: greedy, default, penalties, DRY, logit bias (finite − / + and a ban), top-n-sigma, mirostat 2, a GBNF grammar (answers "yes because …"), think-hold through LLMVP's own `ThinkHoldSampler` |
| checkpoint | Qwen3.5-9B (hybrid) | identical | `turn_checkpoint.py`'s sequence: 52.7 MB partial state, restore, tail rm; the 24 tokens after restore equal the 24 before |
| checkpoint | Gemma-4-12B (SWA) | identical | the same with a 196.6 MB partial (SWA) state; rollback exact |
| dflash | muse-30B + drafter | identical | 5 target layers injected after every decode, 12 draft-verify-rollback steps, every draft and verify logits row |
| vision | muse-30B + projector | identical | 2,835-token image through the embedding-batch install; reads the table's mineral headers |
| vision | Gemma-4-12B + projector | identical | 962-token image through mtmd's atomic helper (non-causal); reads the same headers |

On upstream, through ouro alone, every probe runs with no change to the shim: greedy sampling is token-identical to
the pinned tree; seeded chains drift with upstream's logits; the grammar holds; checkpoint rollback is exact;
DFlash runs (acceptance 0.36 against 0.17 pinned on this text, 36 drafted tokens each, so noisy); vision chunks
the image identically and gives the same answer text.

The DFlash probe's 17 % acceptance is far under the ~54 % LLMVP measured live on chat answers. It is the same on
both sides, so it says nothing about the bindings; the probe continues raw document text, which a drafter predicts
badly. It is not a measure of the drafter.

### Found on the way

- **The fork corrupts memory under XTC.** XTC narrows the candidates by moving their data pointer; the fork's
  `sample()` then reads the token at the unmoved index (a wrong token) and never resets the pointer, so the next
  step writes past its buffer (`corrupted double-linked list`, reproduced on the fork's own installed wheel). LLMVP
  never enables XTC (`xtc_probability` stays 0, and the sampler returns at once), so production is not affected.
  ouro_llama resets the pointer and reads through it; its Python path equals llama.cpp's own `llama_sampler_sample`
  under XTC, and LLMVP's suite now tests the reset.
- **Kept as the fork has it, to fix after the migration:** a logit bias is applied twice (by the chain's bias
  sampler and again on the candidates), so finite biases count double; bans are unaffected.
- **Not ported:** the fork's `ReasoningBudgetSampler` (no config sets `reasoning_budget`; the fork's version turns
  logits into NaN); ouro raises if asked for it. The fork's `HybridCheckpointCache` is dormant in LLMVP
  (`ctx_checkpoints: 0`; rollback is `turn_checkpoint.py` on the state calls, covered above), so it was not ported.
- **LLMVP bug (pre-existing, not fixed here):** in batched mode a grammar arrives as a string and
  `build_sampling_params` reads `grammar._grammar` from it, which raises, so every grammar-constrained batched
  request fails. M3's port takes the string directly.
- Left for M3: the dedicated vision path (the fork's Python chat-handler classes); it can likely be rebuilt on the
  same mtmd calls the batched path uses.

## M3: LLMVP on its own bindings (2026-12-01)

The operator (2026-12-01): "Continue to M3".

**What changed in LLMVP.** `model.llama_backend: fork | ouro` (default fork) and `model.ouro_bundle` choose the
binding; ouro requires `decode_mode: batched` (pool mode's generation runs on the fork's `Llama.generate`, a path
the bindings dropped) and refuses n-gram speculation. `inference/llama_compat.py` is the seam: the binding is fixed
at first use (a later config naming the other one is refused: two libggml copies cannot share a process), and the
batches, sampling classes, end-of-generation test, log forwarding, model queries and the GPU-enumeration library
come from it. `ouro_llama/compat.py` holds `OuroLlama`, the slice of the fork's `Llama` the batched path reaches
through (`_ctx`, `_model`, `_batch`, `eval()` ported, the token ledger, `metadata`, a context rebuild), built with
the fork's own defaults so both bindings construct the same structs. DFlash and batched vision have ouro branches;
the fork's branches are unchanged. Also fixed for both bindings: batched grammar requests (`str._grammar` raised).

**The gate (`m3_parity.py`).** LLMVP's real `LlamaCppBackend`, in process, on each binding over the same bundle,
running the same scenario. Every sequential scenario identical:

| config | stateless | reasoning low / high | grammar | 3-turn session | batched vision | after a context rebuild |
|---|---|---|---|---|---|---|
| muse-glimmer-30b-cuda (production: tensor split, DFlash, swa_full, 12 seats) | identical | identical | identical | identical | identical | identical |
| qwen3.5-9b-3060-batched (hybrid batched, S4) | identical | identical | identical | identical | (no projector) | identical |

DFlash on muse: acceptance 0.457 (fork) / 0.459 (ouro), no drafter failures. The ouro workers never imported
`llama_cpp`. Concurrent identical streams are reported, not gated: co-batching follows timing, and a second run of
the fork alone moved its own concurrent outputs (its second run happened to match ouro's).

**The server.** The real LLMVP server (`llmvp.py --backend`) booted the production muse config on ouro: 12 seats,
health ok, a GraphQL completion answered ("Helium, Neon, Argon"), the shim mapped and no fork library in the
process; `active_config.txt` restored after.

**On upstream.** LLMVP ran the same muse scenario on `upstream-b12902` through ouro: vision and grammar outputs
identical to the pinned tree, the rest drifting as M1b measured, DFlash acceptance 0.454, no decode or drafter
failures.

**What stays on the fork for now:** every `decode_mode: pool` config (laguna-xs-2.1, hy3-reap-200b, ovis-ocr2,
deepseek-v4-flash, paddle-ocr-vl, qwen3.8-27b translate, qwen3-next pool) and the dedicated vision path (the fork's
Python chat handlers; on ouro a request for it fails with that message, batched vision works). Retiring the fork
needs both moved: pool configs to batched or to a new path, the dedicated vision path rebuilt on the mtmd calls.

## M3b: the dedicated vision path on ouro (2026-12-01)

The operator (2026-12-01): "Batched mode is the replacement for pooling, so we should migrate the configs. The one
issue was with hybrid models; however, this has been fixed for a while. Go ahead and migrate the dedicated vision
path."

The dedicated (private, renderer-driven) vision path already used LLMVP's own renderer and mtmd install; from the
fork it borrowed only the chat handler's mtmd context and `Llama.generate` (through `generate_sync`). Now:

- the compat Llama gains `sibling()` (a second context on the same weights, n_seq_max 1, vision_n_ctx) and a port
  of `generate()` (reset=False: the prompt appended, then sample / accept / evaluate per token, the same signature
  as the fork's), and `eval()` records the last chunk's output window as the fork's does;
- on ouro the vision instance is that sibling with its own `MtmdEncoder`; the private path uses the instance's own
  encoder when present (else adopts the handler's, as before on the fork);
- `vision_path: handler` (the fork's chat-handler path) is refused on ouro at config load, and the handler fallback
  raises a clear error there instead of reaching for a fork object.

**Parity** (`m3_parity.py` on gemma-4-12b-3060-vl run batched, a 640-px copy of the table): every scenario
identical fork vs ouro, the vision answer included, served by the private path on both.

**Found and guarded (both bindings):** a non-causal image (gemma) larger than the context's `n_ubatch` makes
llama.cpp `GGML_ASSERT` and abort the process: the full-size table is 962 tokens against LLMVP's n_ubatch of 512
(LLMVP never sets n_ubatch, so every context has the fork's default 512), and the fork's handler fallback decodes
the same way. Both vision paths now refuse such an image as an intake error before the decode; the full-size table
returns that error on both bindings and neither process dies. llama.cpp's own tools cap the projector's
`image_max_tokens` at n_ubatch for these models; raising n_ubatch instead costs compute memory. Which one LLMVP
wants is the operator's call.

## M3c: pool configs migrated to batched (2026-12-01)

The operator (2026-12-01): "Batched mode is the replacement for pooling, so we should migrate the configs." Then,
mid-way: "Don't run the mac tests quite yet." (Only read-only GGUF header reads ran on the Mac; no tests.)

`migrate_pool_configs.py` applied the edits (each with a dated comment); `gguf_facts.py` read the headers that
decided the classes. Of 36 non-archive, non-experiment configs on pool, 32 now resolve to batched:

| class | configs | edit |
|---|---|---|
| resident (S2) → batched (S3) | devstral-2-small-24b, gemma-4-31b, gpt-oss-120b-a5, laguna-xs-2.1, muse-glimmer-30b (+mac), olmo-3.1-32b (+2), hy3-reap-200b, mistral-medium-3.5-128b | decode_mode batched; hy3 / mistral are dense, so the swa_full flag batched requires costs nothing |
| hybrid → S4 (`cache_strategy: hybrid_batched`) | qwen3-next-80b-a3 (+pool, +coder), qwen3.5-122b, qwen3.6-35b, qwen3.8-27b (+cuda-translate, +nothink, +vision), qwen3.8-flash-next (+nothink), qwen3.5-9b-3060 (+pool2, +pool3, +think, +vl), ovis-ocr2 (+3060: qwen35, a GDN hybrid) | pool-size children keep their total KV (seats × the old window) |
| OCR, not hybrid → S3 | paddle-ocr-vl (+3060, +mac) | no SWA; `vision_path: handler` (fork) kept until the A/B on real crops |
| **stays on pool** | gemma-4-12b-3060 (+vl) | batched requires full-size SWA caches: gemma-4-12b's 40 windowed layers cost ~0.67 MB/token, ~33 GB at 49k on a 12 GB card |
| **stays on pool** | deepseek-v4-flash, step37-flash-196b | deepseek: swa_full cost (its own note); step37: `memory_can_shift()` False on a non-hybrid model refuses the resident cache batched needs; both models are absent from the Mac |

What S4 gives up: qwen3-next-coder-80b-a3 ran the resident cache (validated flow cache and snapshots) in pool; the
hybrid profile full-replays sessions instead.

**Model files.** Most of the Mac's configured models are no longer on the Mac (deepseek, devstral, hy3, laguna,
mistral, olmo, qwen3.5-122b, qwen3.6-35b, step37, Qwen3-Next-Instruct, the Paddle copy; muse and qwen3.8-27b are
present in other quantisations than the configs name). Those configs are migrated but unverifiable until their
models are back; no Mac test ran.

**Boot checks on the box** (`m3_parity.py`, LLMVP's real backend, fork vs ouro over the same bundle), every
migrated config whose model is here: muse-glimmer-30b, ovis-ocr2, qwen3.8-27b-cuda-translate, qwen3.5-9b-3060 and
its -vl: every text scenario identical across the bindings; vision identical on ovis and qwen3.5-9b-3060-vl.
paddle-ocr-vl boots batched on the fork with its handler vision; run with `vision_path: auto` it is identical on
both bindings. On this one table the private path read every header right while the handler misread one
("Harmatte"), which is a data point for the A/B, not the A/B. Vision on muse-glimmer-30b (base: the Mac's 131k
vision context does not fit a 3090; the box runs -cuda) and qwen3.8-27b-cuda-translate (tensor split refuses a
second context) fails on both bindings as it did in pool.

## M3d: batched on windowed sliding-window caches (2026-12-01)

The operator (2026-12-01): "Build it to keep the sliding-window caches (again, an outdated config option not
needed now)." gemma-4-12b-3060 (+vl) was the one config family M3c left on pool, because batched required
full-size SWA caches. The M3c row overstated that cost (header formula): it is ~0.33 MB/token (40 windowed
layers × 8 KV heads × 256 × K+V × f16), ~16 GB at 49k, which still does not fit beside 6.6 GB of weights on 12 GB.

**What was built.** `cache_strategy: windowed_batched`: the S4 restricted profile (whole-seq fork / append /
clear; no windowing, splice, flow pins or speculation; sessions full-replay) on a sliding-window model with
`swa_full: false`. The backend accepts `hybrid_batched` for a model that is hybrid OR windowed (n_swa > 0, no
swa_full); swa_full stays out of the strategy (architecture-determined, the config states it). Two things the
windowed cache needs that recurrent memory did not:

1. **The pressure rewind's window rule.** llama.cpp (this tree's `llama_kv_cache::find_slot`) gives a window cell
   to ANY seq once it leaves its own seq's window (masked against `seq_pos_max + 1`), in cache order, and accepts a
   `seq_rm` below the window silently. So the cells left of the window may be gone with holes, and `seq_pos_min`
   cannot see holes. My first rule (`seq_pos_min <= pos - n_swa`) was wrong both ways: one position too strict,
   and blind to holes. The rule as built: a cut is exact only when it is empty (pos past the seq's end) or the
   seq never outgrew its window. The pressure rollback is the empty case, because llama.cpp's `prepare()` undoes
   a failed placement, so it never scrubs.
2. **A window reserve for pinned heads.** llama.cpp sizes the window cache as n_swa × n_seq_max + n_ubatch, one
   window per seq id. A pinned persona head holds its WHOLE length, though, and its cells left of the window stay
   shared with every seat forked from it, so they are never reclaimed (an out-of-window cell is reused only when
   one seq owns it). At the production geometry (1 seat + 1 head: 2,560 cells) the 1,955-token head filled the
   cache: the first run there failed every request at 0 tokens with 56 KV-pressure events and empty texts. The
   seq map now adds `swa_reserve` ids above every band, ceil(Σ max(0, head − n_swa) / n_swa), sized from the
   GGUF header's window and the heads' lengths before the context exists. A boot check refuses heads that outgrow
   the reserve. gemma: 1 reserve id, 3,584 window cells.

**Probe** (`m3d_window.py`): six needle prompts of 5.5k tokens (a code word asked back from the first tenth of a
long registry, so a corrupted window reads as a wrong answer); the same six three at once; a three-turn
full-replay session asking two needles back. gemma-4-12b-3060, fork-b11372 bundle, the box.

| arm | geometry | needles one at a time / three at once | session | concurrent text = sequential | pressure / scrubs |
|---|---|---|---|---|---|
| windowed, ouro | 16k, 3 seats | 6/6 / 6/6 | 2/2 | 6/6 | 0 / 0 |
| windowed, fork | 16k, 3 seats | 6/6 / 6/6 (texts identical to ouro) | 2/2 | 6/6 | 0 / 0 |
| full-size caches (S3, swa_full), ouro | 16k, 3 seats | 6/6 / 6/6 | 2/2 (identical) | 6/6 | 0 / 0 |
| windowed, ouro, prompts 6.9k (two fit the pool) | 16k, 3 seats | 6/6 / 6/6 | 2/2 | 5/6 | 0 / 0 |
| windowed, ouro, before the reserve | 49k, 1 seat (production) | 0/2 | 0/2 | | 56 / 0 |
| windowed, ouro, with the reserve | 49k, 1 seat (production) | 6/6 / 6/6 | 2/2 | 6/6 | 0 / 0 |

Windowed against full-size caches: 5 of 6 texts identical. The sixth gives the same code word wrapped in a JSON block
(a first-token near-tie under a different cache layout). `m3_parity.py` on gemma-4-12b-3060 windowed (16k, 3
seats, 300 tokens): every scenario identical across the bindings, concurrent included; PASSED. Admission control
kept the global pool from over-committing in every run, so the pressure rollback was never reached live (unit test
only).

**VRAM** (process, at boot, one 3090, production n_ctx): gemma-4-12b-3060 9,354 MiB windowed batched vs 8,714 MiB
on the old replay profile. gemma-4-12b-3060-vl 8,842 vs 8,202. The +640 MiB is exactly the window cache going
from 1,536 to 3,584 cells (320 KiB a cell). Both fit the 3060's 12 GB. `kv_bytes_per_token_measured` was
re-derived for both configs (40,960 and 51,200, rounded up). The VL config needs its own figure because the
preflight scales one per-token figure over the text and vision contexts, and the window caches are fixed costs.
Not yet run on the 3060 itself (it is serving).

**The per-config n_ubatch / image cap** (the operator, 2026-12-01: "If the model is small enough to easily fit the
machine n_ubatch would be the lever. It it is tight capping the image size."). `model.n_ubatch` (None = the
binding's 512) and `model.vision_image_max_tokens` (None = the projector's own; passed to the fork's handler, the
private path's MtmdEncoder and the batched encoder pool). The 3060 is tight, so gemma-4-12b-3060-vl caps images at
512. `m3_parity.py` on it (windowed batched + private vision): every scenario identical across the bindings,
vision included; PASSED. The full-size PTAL table that M3b had to refuse (962 tokens past n_ubatch 512) is now read
on both bindings, all 11 rotated mineral headers right.

## Paddle's vision path: handler vs private on real crops (2026-12-01)

paddle-ocr-vl kept `vision_path: handler` (the fork's chat handler) "until the A/B on real crops"; ouro has no
handler path. The operator approved the A/B (2026-12-01). `paddle_ab.py` recorded what production sends
(`tools/pdf_extract/extract_batch.py`): 24 pages drawn at random from the spectra corpus (seed 11; 16 born-digital,
8 scans, several Japanese), each run through the region pipeline (PP-DocLayoutV3 + paddlex's assembly) with a
recorder in the recognizer's seat. That gave 287 crops (284 `OCR:`, 2 `Table Recognition:`, 1 `Formula
Recognition:`) and the 16 born-digital pages whole with `_PAGE_PROMPT` (the "auto" route's page mode). Every arm
read every request greedy through LLMVP's backend in process. A replay put each arm's crop texts back through the
pipeline, giving the page markdown production would write, scored with `extract_batch._verify_page` against the
text layer (minus the pipeline's ignored regions, as production does).

| arm | crops: numeric / span | pages: numeric / span | loop flags crops / pages | tokens generated | wall |
|---|---|---|---|---|---|
| handler (fork) | 0.988 / 0.914 | 0.838 / 0.727 | 3 / 5 | 60,757 | 116 s |
| private (fork) | 0.994 / 0.945 | 0.895 / 0.805 | 0 / 3 | 50,573 | 93 s |
| private (ouro) | identical to the fork's on 303 / 303 requests | | | | |
| exact template (experiment) | 0.994 / 0.945 | 0.875 / 0.844 | 0 / 0 | 39,968 | 79 s |

Handler and private agree on 186 of 287 crops (median similarity of the rest 0.98) and on 0 of 16 pages. The
pre-registered rule (switch if private is level within half a point on the truth rates with no more loops) is met,
and private is better on every rate. **paddle-ocr-vl now runs `vision_path: auto`** (the private path), and with it
paddle runs on ouro.

**Found: both arms double paddle's image wrappers.** mtmd emits `<|IMAGE_START|>` / `<|IMAGE_END|>` around every
paddle image itself (`PROJECTOR_TYPE_PADDLEOCR` in mtmd.cpp; its debug log shows each `add_text` twice). The fork's
`PaddleOCRChatHandler` template writes them as text, and so does `formats/paddleocr.yaml` (`media_open` /
`media_close`, the only schema that sets them). The private path also puts the image after the query (part order;
the model's template renders images first). The 132-against-47 prompt counts are accounting only: the handler
counts image tokens, the private path M-RoPE positions. The exact-template arm (image first, wrappers left to mtmd,
no space; patched in the A/B worker only) equals private on crops, removes every page loop, and costs 21 % fewer
tokens than private. Its page numeric is lower because of one page where LLMVP's degeneration guard aborted the
decode (a period-2 cycle; 0 of 34 numbers). Production falls back to region mode for an empty page, and that page
holds 31 of the 400 numbers. On the other differing pages it wins (20 vs 2 numbers, 6 vs 2). Adopting it is a
two-variable change to a production OCR prompt (the schema's wrappers and the image order), so it is the operator's
call; recommended, with a larger set first.

## M4, the Mac: a Metal bundle and gate (a) on Metal (2026-12-01)

The operator (2026-12-01): "The mac is free for testing and M4."

**The Mac's repository is its own line.** Its `ingest-workspace-and-tb-comparison` is 149 commits ahead of origin
(the latest at 14:41 today: "Proactive refresh", "Drafting by load", engine work), and none of them are on the box,
whose line left origin at the same commit (963e9e96, 10-12). Merging the two lines is the operator's call, so the
Mac's checkout was not touched. The box's tree (`llmvp/`, `dev/llama_bindings/`, `dev/caching/` at 559ee825 plus
this port) went to `~/build/ouro_box` on the Mac (`BOX_COMMIT` records it), run with the Mac's own LLMVP venv
(Python 3.12, the fork 0.4.2 at 528cf24, the same fork commit as the box's).

**The port.** `_lib.py` loads `.dylib` bundles on macOS. The shim's CMake sets `@loader_path` on Apple.
`build_bundle.py` gained a macOS branch: clang, no CUDA, the fork's Apple flags (Metal, bf16, the embedded Metal
library, arm64; Accelerate BLAS is llama.cpp's Apple default), dylibs copied with their install-name links, the build
tree's LC_RPATH entries replaced by `@loader_path`, then re-signed ad hoc. `neutrality.py` and `m3_parity.py` point
the fork at a bundle with its own override variables (`LLAMA_CPP_LIB_PATH`, `MTMD_CPP_LIB`) and read dyld's image
list in place of `/proc/self/maps`. The box is unchanged: `neutrality.py` on qwen25-7b after the port is identical.

**The bundle.** `~/llmvp_backends/fork-b11372` on the Mac: cb7934c52 (the Mac fork's vendored commit, as on the
box), Apple clang 21.0.0, caps 8127 (the CUDA bundle's). It built first time.

**Gate (a) on Metal PASSED** (`neutrality.py --drift`, runs `~/tmp/llama_bindings/neutrality_mac_smoke/` and
`neutrality_mac_m4/` on the Mac). Logits and greedy text are bit-identical, the fork's Python over the bundle against
ouro_llama over the same bundle, on five families:

| model | family | identical: gate / drift |
|---|---|---|
| Qwen3.5-0.8B Q8_0 | hybrid (Gated DeltaNet) | yes / yes |
| gemma-4-31B QAT Q4_0 | iSWA, no swa_full | yes / yes |
| Muse-Glimmer-30B Q8_0 | the Mac's muse: swa_full + kv_unified | yes / yes |
| Qwen3-Coder-Next APEX | qwen3next hybrid MoE | yes / yes |
| gpt-oss-120B F16 | iSWA MoE, swa_full + kv_unified | yes / yes |

Drift (the fork on its own installed dylibs against ouro on the bundle) is identical too, so the bundle reproduces
the fork's own Metal wheel bit for bit.

## M4: gate (b), the feature matrix through LLMVP, and gate (c), soaks (2026-12-01)

**Gate (b).** `m3_parity.py` gained M4's scenarios:
- **snapshot:** a session's first turn is pinned, the session ended, a new session forked from the snapshot and
  continued; purged after.
- **flow:** one `static_prefix` + `flow_key`, two tails.
- **stats:** the engine's counters after every sequential scenario, gated: speculative drafted / accepted /
  verify steps, engine steps, pressure, refusals.
- **swap (optional):** `swap_model` to another config and back.

Fork vs ouro over the same bundle, LLMVP's real backend in process: every gated scenario identical.

| machine | config | strategy | notes |
|---|---|---|---|
| box | muse-glimmer-30b-cuda | S3 + DFlash, tensor split | snapshot resident; DFlash 1,772 drafted / 884 accepted / 594 verify steps on both; vision identical |
| box | qwen3.5-9b-3060-batched | S4 (hybrid) | snapshot by replay |
| box | gemma-4-12b-3060 | S4 windowed (M3d) | |
| Mac | gemma-4-31b | S3, flow_kv_cache | flow miss then hit (1,991 cached prefix tokens) on both; snapshot resident |
| Mac | qwen3-next-coder-80b-a3 | S4 (hybrid MoE) | |

Earlier M3 parity on Metal (gpt-oss-120b-a5 S3, qwen3-next-coder S4, gemma-4-31b S3) was identical too,
concurrent included. paddle-ocr-vl's workload, vision, is covered by its A/B: 303 requests identical on both
bindings.

**Swap.** On ouro, a round trip muse-cuda → qwen3.5-9b → muse-cuda works and releases the cards: 23,105 / 19,894
MiB before (with muse's vision encoder), 12,159 / 364 on qwen, 20,605 / 19,892 back. muse's answer after the round
trip is byte-identical to before. Two requirements:
- **Both configs must name ouro on disk.** `swap_model` loads configs from disk and a process holds one binding. Run
  through scratch configs `configs/experiments/m4-muse-ouro.yaml` / `m4-qwen35-ouro.yaml`.
- **`swap_model` rewrites `llmvp/active_config.txt`** ("so restarts agree with the swap"). The harness now puts the
  machine's pointer back; my first runs did not, and the dev checkout was left naming a scratch config until it was
  restored (to muse-glimmer-30b-cuda, read before the tests).

On the fork the same round trip aborts the process: the swap back to muse runs out of memory on card 0 (6,240
MiB for the KV, tensor split turns the failed allocation into `GGML_ASSERT(meta_buf_ctx->bufs[i])`). A plain
load / shutdown / reload is clean on both bindings (680 / 324 MiB left, the CUDA contexts). So the fork's teardown
keeps something from the run (its batched-vision encoder is the suspect: on the fork that encode also failed right
after boot, `mtmd_encode_chunk rc=1`, where ouro's served). Recorded, not chased: the fork is being retired.

**Found: an admission deadlock (engine, binding-independent code).** paddle-ocr-vl's text pool is 4,096 cells.
With the snapshot pinned (~2,000 cells) and one stream held, the next request (2,236 cells) waits in
`_drain_waiting` indefinitely: no error, GPU idle, 1.5 h before it was stopped (fork worker; py-spy locals). Paddle
never serves text, but a request that can never be admitted should fail rather than wait. Owed: a guard.

**Gate (c).** `m4_soak.py`: cycles of mixed load (4 concurrent stateless completions, a three-turn session, a
flow pair, optionally a vision request), sampling engine health, RSS and VRAM; it runs LLMVP's backend in process
(no pointer or port touched) or against a live server.

| machine | config | binding | hours | requests | errors | decode failures / heals | RSS first → last | drift |
|---|---|---|---|---|---|---|---|---|
| Mac | gpt-oss-120b-a5 (F16, S3) | ouro | 2.0 | 1,620 stateless, 405 sessions × 3 turns, 810 flow | 0 | 0 / 0 | 71,978 → 71,985 MB | −7 MB/h |

The 3060 box was not touched: it is serving gemma-4-12b-3060 from its own checkout at ca1b02f3 (10-16, 413 commits
behind), and the Mac was the machine freed for testing.

## The admission guard (2026-12-01)

The operator (2026-12-01): "Apply the config options and build out the guard as specified." The deadlock found in
M4 gate (b) reproduces on CPU under ouro (binding-independent engine code), and the tables show it exactly:
after a session forked from a snapshot, its seat held 2,219 tokens and the snapshot band counted its own 2,219, the
same cells (a seq copy under kv_unified tags cells, never duplicates them). With 512 cells of slack that read 4,950
occupied in a 4,096-cell pool where ~2,200 were. The turn needed 17 + 512 cells, nothing was running, and the
"can it ever fit" floor (which leaves the band out) kept it queued, with the decode loop spinning on the queue.

**Built:**
1. **Shared cells count once.** A seat records the snapshot pins it shares (`SeqSlot.shared_pins`: at capture for
   the source seat, at fork for the forked one). The engine's snapshot tally (`_snapshot_band_net`, fed per pin by
   the backend's `_batched_band_by_key`) subtracts the longest shared prefix a live seat still holds. Every engine
   cut of a seat's cells goes through one helper (`_seat_rm`) that ends sharing below the cut. Same principle,
   second case found while testing: a pin's first `static_len` cells are its persona head's. They are subtracted
   when a seat already counts that head, and otherwise carried once across pins. Without that, a stateless request
   on paddle's pool stalled falsely while any snapshot was pinned.
2. **Snapshots stay out of the IMPOSSIBLE floor**, a change from the spec as written. An existing test encodes the
   design that pins are purgeable by their owners, so band pressure means wait, never impossible. Putting them in
   the floor would turn requests a later purge would serve into permanent failures.
3. **The queue's liveness backstop.** A queue head that does not fit while no stream is running is failed with a
   `RetriableEngineError` naming the breakdown after `_STALL_GRACE_S` (30 s). Until then the stalled queue is polled
   every 0.5 s instead of spun. `queue_stall_failures` is in the engine's health.

**Live (CPU, paddle-ocr-vl, ouro):**
- **The deadlock:** after the fork the band counts 0 and 1,365 cells are free; the turn is admitted at once.
  Paddle then degenerates on the text prompt as it always does: an error, not a hang.
- **A stateless request beside a 2,064-token pin:** served in 0.2 s.
- **A real stall:** a pin with 1,016 tokens of its own leaves a stateless request 512 cells short. It failed after
  30.0 s with "it needs 14 + 512 cells; the 4096-cell pool holds seats 2047, snapshots 1016, flow pins 0, slack 512",
  using 0.0 s of CPU over the wait.

Tests: the paddle numbers (admitted shared, queued unshared, capped by what the seat holds, head prefix once, cut
ends sharing), the backstop (fails after the grace with nothing running, waits while a stream runs), and capture /
fork recording the sharing. LLMVP 1388, root 4762.

**Applied (2026-12-01, the operator: "Apply the config options").** `formats/paddleocr.yaml` leaves the image
brackets to mtmd (`media_open` / `media_close` empty) and sets the new schema flag `media_first: true`, which the
one intake shared by the private and batched vision paths honours: images, then text, no separator, as the
template renders. Replayed through the real code path on ouro, all 303 recorded requests are byte-identical to the
exact-template arm (the one aborted page included), so production now serves what the A/B measured: crops at
0.994 / 0.945, no page loop flags, 21 % fewer tokens than the previous private path.

**The box soak (gate (c)) PASSED:** muse-glimmer-30b-cuda on ouro, in process, 2.0 h, 491 cycles. That is 1,964
stateless, 491 three-turn sessions, 982 flow and 491 vision requests, with 0 errors, 0 decode failures and 0 heals.
VRAM held at 42,240 → 42,242 MiB. RSS went 4,272 → 4,640 MB, all of it in the first half (second-half drift
−30 MB/h).

## M4, the 3060 box (2026-12-01)

The operator (2026-12-01): "The 3060 box is idle, so it can be advanced from the work here." Its checkout went from
ca1b02f3 to 31a34901 by fast-forward only (pushed over SSH to a temp branch; no local changes, untracked files left
alone, no dependency changes). The service runs gemma-4-12b-3060 on the new windowed batched profile, still on the
fork binding: canary right, 9,487 MiB (+650 MiB, as the box measured).

**Its own bundle.** The box's bundle needs GLIBC_2.43 for one symbol (`sqrtf`) and the 3060 (Debian 13.8) has 2.41.
`fork-b11372-deb13` is the same commit and flags plus `-fno-math-errno` (C, C++ and nvcc host code), which makes
the compiler emit the square root inline instead of calling libm. It needs at most GLIBC_2.38.
`OURO_CUDA_LIBS` lets the scripts name the 3060's split CUDA library directories.

**Gates, under its Python 3.13 venv:**
- **Gate (a) PASSED:** gemma-4-12b and Qwen3.5-9B bit-identical, gate and drift. The drift side is the 3060's own
  installed fork wheel, so `-fno-math-errno` changed nothing numerically.
- **Parity (gate (b) scenarios):** every scenario identical on gemma-4-12b-3060 (windowed S4), qwen3.5-9b-3060
  (S4), paddle-ocr-vl-3060 and ovis-ocr2-3060 (vision included).
- On the pre-guard checkout the paddle run hung in the snapshot scenario, as on the box. On 31a34901 it passed.

## M5: the streaming bundle and MiMo-V2.6-Pro through LLMVP (2026-12-01)

The operator (2026-12-01): "Go ahead and switch to ouro on this machine and the 3060 … After this lets plug in
the streaming bin and run a few tests with v2.6 pro on Ouroboros."

**The switch first.** `llama_backend: ouro` + `ouro_bundle: fork-b11372` in the six Linux roots: 18 configs on
ouro. `fork-b11372` names each machine's own build: on the 3060 its glibc-2.41 build was installed under that
name. Both servers boot on ouro from their pointers, with the shim mapped and no fork libllama: the box's
muse-glimmer-30b-cuda (stopped again after the check, as it was before) and the 3060's gemma-4-12b-3060
(serving).

**The bundle.** `moe-stream`, from `~/build/moe_stream/llama.cpp` (`moe-stream-on-master` at 1248fd8fa plus the
dev/moe_stream patches, its `build/` of 12-01 02:21 taken as built; system cc/c++, CUDA sm_86). Caps 8191: the
shim's `moe_stream*` model options are live.

**Gate: ouro reproduces the tree's own tool** (`m5_probe.py`). The best exact chat configuration (step 43's
"e16wd": tensor split, context 8,192, flash attention, 512-token micro-batches, 16 slots, 8 I/O threads, O_DIRECT,
its 19 environment knobs) on a raw-text prompt, 64 tokens greedy. The tree's `llama-completion` and ouro_llama over
the bundle gave identical text. Load 27 s; 64 tokens in 27 s. One difference had to be stated: llama.cpp's C
default is `swa_full = true` where the tools default it off, and MiMo's 60 windowed layers at full size do not fit
beside 16 slots.

**LLMVP on MiMo:**
- **Format family `mimo2`.** The GGUF's template (banked: `dev/mimo2_chat_template.jinja`):
  - a bare `<|im_end|>` closes each message;
  - the generation prompt prefills nothing when thinking is enabled (the model opens `<think>` itself) and
    `<think></think>` when disabled;
  - the think pair comes before every past answer, empty without reasoning (new schema flag
    `history_always_think`);
  - `gate_levels: [medium, high]`: without it a no-level request reasoned through its whole budget (159 of 160
    tokens, empty answer).

  Byte-identical to the template in three golden cases. On a real completion: no level gives a direct answer
  (91 tokens, 0 reasoning, EOS); high gives 119 reasoning tokens extracted, then the answer.
- **Config fields** (ouro only, refused on the fork): `moe_stream`, `moe_stream_slots`, `moe_stream_io_threads`,
  `moe_stream_direct`, and `ouro_env` (the loader's knobs, set in-process before load).
- **The KV preflight learned streaming.** A streamed model's host footprint is the loader's RAM cache. Resident
  weights and KV count too only on unified memory or partial offload. It had refused MiMo at "557 GB".
- **Batched servers seed the cold prefill rate** from the head pin, as pool ones did. Health's
  `expectedEvalSeconds` was empty until a first request finished, and a client watchdog would judge a slow first
  prompt stalled.
- **The config** `configs/mimo-v2.6-pro`: windowed batched (window 128); `thinking: per_request`.
- **Scenarios through LLMVP's real backend, all coherent:** stateless, both reasoning levels, a three-turn session,
  snapshot (by replay), flow, rebuild. No pressure, scrubs or decode failures; boot 116 s. A GBNF-constrained
  answer degenerated (a 3 × 12 cycle).
- **The tier runner** now restores the machine's own pointer, recorded when the batch starts. It had restored a
  hard-coded Mac config.

## M5: expert slots against context and speed (2026-12-02)

The operator (2026-12-02): "it looks like there is some room with the lean configs to improve context size still
can you measure speeds and avaliable context incrementally down to 10 slots?"

**Method** (`dev/moe_stream/slot_sweep.py`): one fresh process per point, running LLMVP's real backend on
`configs/mimo-v2.6-pro` (windowed batched, the head pinned, the e16wd environment), overridden for slots, context
and lean.
- Warm-up: the first 16k characters of `MIMO_1T_STREAMING.md` plus a two-sentence question, 128 tokens.
- Measured: the same document plus a long-answer question. 5,253 fresh prompt tokens; every run reached the
  512-token cap.
- Records: `dev/moe_stream/results/slot_sweep_20261202/`.

**Calibration** (boot only, exact):
- Context costs 25.8 MiB per 1k tokens a card (card 0 23.3, card 1 26.4).
- One slot costs 568 MiB on card 0 and 660 on card 1.

| slots | context | lean 0.5 read / gen tok/s | lean 1 read / gen tok/s | after the run, card 0 / card 1 MiB |
|---|---|---|---|---|
| 15 | 49,152 | 32.4 / 4.46 | 36.9 / 5.96 | 23,790 / 23,460 |
| 14 | 69,632 | 31.8 / 4.27 | 36.2 / 5.70 | 23,661 / 23,332 |
| 13 | 94,208 | 31.5 / 4.24 | 35.5 / 5.54 | 23,631 / 23,302 |
| 12 | 114,688 | 31.0 / 4.11 | 35.0 / 5.32 | 23,477 / 23,144 |
| 11 | 139,264 | 30.5 / 3.95 | 33.9 / 5.03 | 23,447 / 23,114 |
| 10 | 159,744 | 30.2 / 3.75 | 33.2 / 4.83 | 23,317 / 22,972 |

The VRAM column holds for both leans: they differ by at most 3 MiB. Card 0 has 24,576 MiB.

- **Context:** each slot dropped buys 20–25k tokens; from 15 slots to 10 the context more than triples.
- **Generation:** from 15 to 10 slots it falls 16 % at lean 0.5 and 19 % at lean 1. Lean 1 stays 1.27–1.34×
  lean 0.5.
- **Prompt reading:** it falls 7–10 %.
- **Room left:** free memory is 24,576 less the driver's reserve (453 MiB on card 0, 450 on card 1) less "used".
  - Card 0 binds: it has 333 MiB free at 15 slots, 492 at 13, 646 at 12 and 806 at 10. Card 1 has 666–1,154.
  - Card 0 also carries the desktop, which swung up to ~390 MiB in the sweep, so keep about 400 MiB for it.
    Above that margin, 12 slots could take about 10k more tokens and 10 slots about 17k (23.3 MiB per 1k on
    card 0).
  - At 15 slots and 49,152 the desktop's worst peak left 41 MiB on card 0. The model's buffers are fixed at boot,
    so the desktop's allocation would fail rather than the model's, but that point is at the edge. The served
    config (15 slots at 32k) keeps about 700 MiB.

**The lean does not change VRAM.**
- **The sweep:** three lean 0.5 runs (15, 14 and 12 slots) peaked 292–389 MiB higher, on card 0 only. Read as
  lean 1 using less.
- **Boot and after-run reads:** the two leans are the same to 13 MiB at boot and to 3 MiB after the run.
- **Traced reruns** (`--trace`; 15 slots, 49,152, lean 0.5 twice and lean 1 once):
  - The model's share was 23,242 MiB on both cards, flat from the end of the boot to exit (warm-up, prompt reading and
    generation) on both leans.
  - The rest of card 0 moved within 403–638 MiB. That is the desktop, which nvidia-smi does not list as compute
    apps, plus the driver.
  - Out of 4,677 samples, none rose more than 100 MiB over the median, and the spikes did not come back.
- **Reading:** the spikes were not the model. At the same settings its share never moved, and the peaks fit the
  desktop on card 0 caught by the sweep's 2-second sampler. Three of six against none of six is p = 0.18 (Fisher,
  two-sided): chance.

**For a tier arm:** 13 slots at 92k or 12 slots at 112k leaves room for the build turn, which ran past 25k tokens of
reasoning in the 32k arms. Against 15 slots, generation costs 5–7 % at 13 slots and 8–11 % at 12. Which one to run is the operator's call.

## Tools moved to llmvp.py flags (2026-12-03)

The operator (2026-12-03): "move slot_sweep.py m5_probe.py m3_parity.py and moe_pack.py into LLMvp flags instead of
separate scripts." They now live in `llmvp/onboarding/` behind flags; each flag hands the rest of the command line to
the tool's own parser.

| flag | module | was |
|---|---|---|
| `--pack-experts` | `expert_pack.py` + `moe_pack.cpp` | `dev/moe_stream/moe_pack.py` + `.cpp` (default format now 3) |
| `--stream-gate` | `stream_gate.py` | `dev/llama_bindings/m5_probe.py` |
| `--parity` | `parity.py` | `dev/llama_bindings/m3_parity.py` |
| `--slot-sweep` | `slot_sweep.py` | `dev/moe_stream/slot_sweep.py` |

Run them as `cd llmvp && .venv/bin/python llmvp.py <flag> …`, in `configs/reference.yaml`'s order for a streamed MoE
model (S2 → S7). The sections above cite the old paths, as they were run.

## The streamed-model procedure applied: MiMo-V2.6-Flash (2026-12-03)

The operator (2026-12-03): "Once we have a procedure taken from the history for v2.6 pro and applied to v2.6 flash and
we take basic measurements, we can delete the flash weights." The procedure is `configs/reference.yaml` S1–S9, run
entirely through the `llmvp.py` onboarding flags (their first real use). Records are in
`dev/moe_stream/results/flash_onboarding_20261203/`, and the config is `configs/archive/mimo-v2.6-flash` (moved there when the weights were deleted), measurement only with
no tier stub.

| step | result | time |
|---|---|---|
| S1 fit | `mimo2`, 47 MoE layers × 256 experts (8 used), one slot 13.37 MB, experts 160.9 GB + dense ~6.5 GB (~309B total, ~15B active) | minutes |
| S2 pack | `--pack-experts`: 145.0 GB (0.901 of raw), 47 layers at ~2.6 s each, 20 threads | 2 min |
| S3 gate | `--stream-gate`: the tree's llama-completion and ouro_llama **identical**; ouro loaded in 19.7 s and ran 64 tokens in 9.8 s | 1 min |
| S4 family | the GGUF's template differs from Pro's banked one by one blank line before a `{%-` (stripped), so `mimo2` as is | minutes |
| S5 config | derived from Pro's; validates | minutes |
| S6 measure | `--slot-sweep` (below) | 25 min |
| S7 scenarios | `--parity --only ouro`: all coherent, no decode failures or pressure; GBNF degenerates (as on Pro); peek read a live "high" turn | 15 min |

**S6.**
- **Calibration:** 12.0 MiB per 1k context a card (Pro 25.8), ~300 MiB a slot (Pro ~570–660).

| slots | context | read tok/s | gen tok/s | card 0 after the run, MiB |
|---|---|---|---|---|
| 32 | 114,688 | 94.2 | 9.64 | 15,538 |
| 48 | 114,688 | 96.0 | 12.18 | 20,332 |
| 58 | 114,688 | 97.7 | 13.05 | 23,331 (792 free) |
| 52 | 262,144 | 96.7 | 12.35 | 23,298 (825 free) |
| 58, lean 1 | 114,688 | 134.2 | — (72 tokens: not comparable) | 23,338 |

- **Generation:** ~13 tok/s exact, ~4.5× Pro's exact speed. More slots pay less and less (9.6 → 12.2 → 13.1).
- **Prompt reading:** about 97 tok/s, ~3× Pro's. Lean 1 reads 37 % faster still.

**What applying the procedure changed in it** (reference.yaml, same commit):
- S1: run the geometry on the part that holds the tensors; part 1 of a split GGUF is often headers only.
- S6: a generation figure needs a few hundred generated tokens.
- S7: give the peek check a cap the reasoning can finish under; Flash at "high" spent 4,000 tokens reasoning and
  answered nothing, MiMo's habit as on Pro.
- Nothing in S2–S5 needed changing.

The weights (`/mnt/stream/mimo-v2.6-flash-rl`, 161 GB) and the pack (`-pack3`, 145 GB) were deleted on the operator's word after the lean measurements (S9; operator 2026-12-03: "Go ahead and delete the weights and start downloading Deepseek v4.1 Flash 1017.").

**Lean speeds on v2.6-Flash** (operator 2026-12-03: "Test lean speeds on flash first.")
- **Setup:** 58 slots at 114,688. The measured turn reasons at "high" to a fixed 1,024 tokens, so every point generates
  the same count; the sweep's long-answer prompt ends early, and S6's lean-1 run stopped at 72 tokens. The new options
  are `--slot-sweep --reasoning high --gen-tokens 1024`.

| lean | read tok/s | gen tok/s | gen vs exact |
|---|---|---|---|
| exact | 97.6 | 13.99 | 1.00× |
| 0.5 | 109.5 | 21.34 | 1.53× |
| 1 | 134.0 | 29.15 | 2.08× |
| 2 | 234.9 | 43.80 | 3.13× |

- **Ratios:** the same as Pro's at 12 slots (lean 0.5 1.55×, lean 1 2.1×), although Flash holds 23 % of each layer's
  experts against Pro's 3 %.
- **Prompt reading** gains more steeply (+12 %, +37 %, +141 %).
- **Quality:** below.

**What a lean costs Flash, against Pro** (operator 2026-12-03: "lets verify that the lean tracks v2.6 pro")
- **Method:** Pro's step-27/30/33 measurement unchanged: `dev/moe_stream/lean_quality.py`, with the new options
  `--model` and `--slots 58`. Same three unseen texts and chunk counts: 768 tokens of code, 768 of prose, 512 of MiMo's
  reasoning. Each lean is scored against Flash's own exact logits.
- **Passes:** two per text, 16:29–17:04, with the guessing paths on as in Pro's runs.
- **Pooling:** `lean_knee.py --prefix flash_` (new option) pools exactly as Pro's table did: the mean of a text's runs,
  then inverse-variance over the texts. Records are `dev/moe_stream/results/lean_quality_flash_*` and
  `lean_knee_flash_latest.json`.
- **Pro's column:** step 33's table in `dev/moe_stream/README.md` (17 slots, 2–3 runs a text).

| routing lean | perplexity, Flash | perplexity, Pro (Pro's fitted curve) | mean KL divergence, Flash / Pro | same top token, Flash / Pro | slot hits, Flash |
|---|---|---|---|---|---|
| exact | | | | | 71–80 % |
| 0.5 | +1.30 ± 0.53 % | +0.13 ± 0.47 % (+0.32) | 0.047 / 0.045 | 90.8 / 92.9 % | 84–90 % |
| 1 | +1.97 ± 0.64 % | +1.61 ± 0.68 % (+1.69) | 0.071 / 0.068 | 88.8 / 91.4 % | 90–94 % |
| 2 | +5.40 ± 0.92 % | +8.20 ± 1.38 % (+9.04) | 0.125 / 0.159 | 85.5 / 85.8 % | 95–97 % |

| routing lean | code, Flash / Pro | prose, Flash / Pro | reasoning, Flash / Pro |
|---|---|---|---|
| 0.5 | +0.58 / +1.03 % | +1.19 / −1.46 % | +1.89 / +0.25 % |
| 1 | +0.09 / +1.38 % | +4.04 / +0.25 % | +2.33 / +2.25 % |
| 2 | +8.02 / +7.72 % | +4.76 / +7.08 % | +4.25 / +8.86 % |

- **At 0.5 and 1 the lean tracks Pro's.**
  - The divergence is the same within 4 % (0.047 against 0.045, 0.071 against 0.068).
  - The perplexity changes are level within their errors: Flash minus Pro is +1.2 ± 0.7 points at 0.5 (1.6 errors)
    and +0.4 ± 0.9 at 1 (0.4 errors).
  - The lean moves Flash's output as much as Pro's, for the same lean, while Flash keeps 23 % of a layer's experts
    resident and Pro 3 %.
- **The one difference at 0.5:** the cheap end is not shown free on Flash. It reads +1.30 ± 0.53 %, 2.5 errors above
  zero and 1.9 above Pro's harmless NCCL reordering (+0.31 %). There is no Flash NCCL run.
  - Most of it is the reasoning text, which read +1.9 on both passes.
  - Pro's 0.5 was level with that reordering. Read Flash's as "about 1 %", not "free".
- **At 2 Flash pays less.**
  - Perplexity: +5.4 ± 0.9 % against Pro's +8.2 ± 1.4 % measured (1.7 errors), and +9.0 % on Pro's curve (4 errors
    on Flash's error alone).
  - Divergence: 21 % lower (0.125 against 0.159).
  - The gap is in prose and reasoning; code costs the same (+8.0 against +7.7).
  - Unproven guess: with 58 resident experts a layer, the lean more often finds a near-equal substitute among them than
    with 17.
- **Top token kept:** Flash keeps exact's top token 2–2.6 points less often than Pro at 0.5 and 1, with the same
  divergence; at 2 the two are level.
- **Repeats:** pass to pass, a text's reading moved 0–3 points. The reasoning text at lean 2 was identical to six
  digits; prose at lean 2 read +3.3 then +6.2. This is step 30's one-to-two-point scatter, so the table, not a single
  cell, is the reading.
- **Errors are optimistic, as on Pro:** the pooling treats two runs on the same text as independent, but they share the
  text's sampling error, so each ± is up to 1.4 times too small. Under the larger errors:
  - "tracks at 0.5 and 1" holds (1.2 and 0.3 errors apart);
  - Flash's 0.5 is 1.7 errors above zero (2.5 with the smaller errors);
  - at 2 Flash is 2.8 errors under Pro's curve, but only 1.2 under Pro's measured value.
- **Cost against speed on Flash:**

| lean | perplexity | gen speed vs exact |
|---|---|---|
| 0.5 | ~1 % | 1.53× |
| 1 | ~2 % | 2.08× |
| 2 | ~5 % | 3.13× |

  On Pro (17 slots), lean 0.5 is free for 1.73× and lean 2 costs ~8 % for 3.70×. Lean 2 is relatively cheaper on
  Flash than on Pro. Free-generation task accuracy is still not measured, on either model.
- **A family result, not a general one:** the router behaves the same in two MiMo sizes. Any other model's lean cost
  must be measured on that model before any lean is set for it.

## The streamed-model procedure applied: DeepSeek-V4.1-Flash-1017 (2026-12-04)

The operator (2026-12-04): "Go ahead and remove the leftovers then start onboarding the streaming model." The
comparison target for MiMo-V2.6-Pro in the contemplator league (2026-12-03). Records are in
`dev/moe_stream/results/ds41_onboarding_20261204/`; the port of the streaming patch is in `dev/moe_stream/ds41_port/`;
the config is `configs/deepseek-v4.1-flash` (in `configs/archive/deepseek-v4.1-flash/` since 2026-12-14).

| step | result |
|---|---|
| download | unsloth UD-Q8_K_XL, 508.4 GB, all nine shards sha256-verified (12-04 10:06) |
| S1 fit | `deepseek41`: 40 MoE layers × 384 experts (6 used); experts 288.8 GB MXFP4 (the QAT's own bits), Engram 197.2 GB, dense 16.2 GB BF16; a slot is 18.8 MB |
| tree | `deepseek41` is not in the live streaming tree: the patch was ported onto upstream `e5cd6e34b` (`~/build/moe_stream_ds41`), gated against resident logits (`ds41_port/README.md`) |
| engram | unsloth's type 43 is their MXFP8, upstream's F8_E4M3: rewritten losslessly as BF16 (393.2 GB, 247 s); load `split-bf16engram/` |
| S2 pack | `--pack-experts` (with `MOE_STREAM_TREE`): 262.9 GB, 0.9105 of raw, 3.3 min |
| S3 gate | bundle `moe-stream-ds41`; `--stream-gate --tree … --bundle …`: **IDENTICAL** |
| S4 family | `deepseek41`: byte for byte against the GGUF's template at every level, with and without a system message, in history; extraction proved on a real completion |
| S5 config | derived from MiMo's; `windowed_batched`; the model card's sampling (temperature 1.0, top_p 1.0) |
| S6 measure | below |
| S7 scenarios | `--parity --only ouro`: stateless, session, snapshot, flow, grammar, rebuild all coherent; no decode failures, pressure or sequence conflicts |

**S6.**
- **Calibration:** a slot is 358 MiB a card. Under LLMVP, something grows ~85 MiB a 1k tokens a card. Dense weights
  plus buffers take ~10.9 GB on card 0.
- **Correction:** the context-scaling memory is not the KV, and it is not "mirrored", as first written here.
  - llama.cpp's own tool, at 64k and 8 slots, holds DeepSeek's whole dsv4 cache in ~230 MiB: sliding window 30,
    compressed 120 + 80, indexer 0. Its compute buffers are 852 MiB at 512-token micro-batches, 458 at 256 (both
    cards).
  - That tool leaves 21.3 GB free across the two cards where LLMVP left ~10 GB, so LLMVP's setup costs ~5.5 GB more
    a card.
  - **Cause, found and fixed the same day:** llama.cpp's dsv4 cache keeps a window STREAM PER SEQUENCE even under
    kv_unified (`llama-kv-cache-dsv4.cpp`: "Keep DSV4 KV/state streams per sequence even when public KV mode is
    unified", `unified_raw = false`).
    - The batched engine reserves one seq id per 128-token window of the pinned persona (~38 for DeepSeek's
      ~4,900-token persona). That was a fix for MiMo's shared sliding-window cache. Here those ids hold nothing,
      and each costs a full set of dsv4's caches.
    - `llama_cpp_backend._per_seq_window_streams` now skips them for dsv4 architectures (deepseek4, deepseek41).
      That freed ~8.3 GB a card at 112k (card 0 after boot at 8 slots: ~23,400 → 15,140 MiB).

| slots | context | read tok/s | gen tok/s | card 0 free after the reserve |
|---|---|---|---|---|
| 30 | 114,688 | 61.4 | 8.63 | 1,053 MiB |
| **31** | **114,688** | **61.2** | **8.90** | **690 MiB (the config since the fix)** |

  At 31 slots, 112k generates 1.55× faster than the 8-slot setting, with no lean, and it is faster than the old
  28-slot / 32k point. That puts DeepSeek at ~2.6× MiMo-V2.6-Pro's exact speed at the same window.

| slots | context | read tok/s | gen tok/s | card 0 free after the reserve |
|---|---|---|---|---|
| 9 | 114,688 | 55.5 | 6.27 | 109 MiB (too tight for the desktop's swings) |
| **8** | **114,688** | **53.0** | **5.73** | **670 MiB (the config)** |
| 20 | 65,536 | 60.2 | 7.54 | 568 MiB |
| 28 | 32,768 | 60.7 | 8.36 | 468 MiB |

- Each point read a ~4,900-token prompt and generated 512 tokens, exact.
- **Against MiMo-V2.6-Pro** at its tier setting (12 slots, 112k): ~1.7× the generation speed (Pro ~3.4 tok/s exact)
  and ~1.6× the prompt reading.
- **Slots matter less than on MiMo:** tripling them (9 → 28) gains a third in generation.

**S4 extraction** (`extract_probe.json`; the same physics question at both levels):
- **medium** (effort 75): 820 characters of thinking, then a correct 386-character answer, in 59 s.
- **low** (chat mode): a correct answer, no thinking.
- No think tag leaked into either answer.

**What a lean costs DeepSeek-V4.1, and what it buys** (reference.yaml S6's required step)
- **Method:** `lean_quality.py` at the config's 8 slots, with `--bin-dir` pointing at the ported tree. Pro's code and
  prose texts. The reasoning slot uses `text_reasoning2`, because DeepSeek's tokenizer reads `text_reasoning` as only
  849 tokens, too few for two 512-token chunks. Two passes; `lean_knee.py --prefix ds41_`. Records:
  `dev/moe_stream/results/lean_quality_ds41_*`, `lean_knee_ds41_latest.json`.
- **The passes were identical to the last digit.** With no read-ahead on DeepSeek, nothing guesses, so the runs are
  deterministic. The second pass adds nothing, and the pooled errors below are the printed ones × √2.
- **Speed:** measured straight through the tree's `llama-completion`, not LLMVP, whose code was being edited at the
  time. 8 slots, 114,688 context, 512 generated tokens, the same prompt each run.

| lean | perplexity, pooled | code / prose / reasoning | mean KLD | same top | gen tok/s | vs exact |
|---|---|---|---|---|---|---|
| exact | | | | | 6.93 | 1.00× |
| 0.5 | −0.18 ± 0.34 % | +0.1 / +1.4 / −0.4 | 0.022 | 94.1 % | 8.25 | 1.19× |
| 1 | +0.29 ± 0.52 % | −0.4 / +1.8 / +0.1 | 0.035 | 93.4 % | 10.50 | 1.52× |
| 1.5 | +1.64 ± 0.66 % | +3.0 / +8.4 / −0.1 | 0.059 | 91.5 % | 10.95 | 1.58× |
| 2 | +3.8 ± 0.9 % | +7.2 / **+18.1** / +0.7 | 0.092 | 89.0 % | 13.77 | 1.99× |

- **Lean 1.5 is NOT within error** (the operator asked, 2026-12-04): +1.64 ± 0.66 %, 2.5 errors above zero (one
  pass, so its error is not understated), with prose +8.4 %. It is barely faster than lean 1: 10.95 against
  10.50 tok/s, inside a single run's 1–3 %.
- **WITHDRAWN (2026-12-04, the same day): the speed columns above.** They came from raw-prompt `llama-completion`
  runs with `--ignore-eos`.
  - A raw prompt without the chat template invites the model to continue the instructions. Several runs fell into
    repetition loops: lean 0.5 and lean 1 at 8 slots, lean 1 at 31 slots (32 tok/s).
  - A loop reuses the same experts, so its speed is inflated.
  - Speeds are re-measured through LLMVP below (chat template, persona, a thinking turn, the same token count at
    every lean).
- **Leans 0.5 and 1 are free within error.**
  - Their divergence is about half MiMo's at the same lean (Pro 0.045 / 0.068, Flash 0.047 / 0.071).
  - Lean 1 buys 1.5× generation.
- **Lean 2 splits by text:** prose +18 %, code +7 %, reasoning +0.7 %. Inverse-variance pooling leans on the
  reasoning text's small error, so the +3.8 % understates it; the plain mean of the three is +8.7 %.
- **The cost rises steeply:** the fit lands on its grid's upper bound (lean^4.0).
- **Not measured:** free-generation task accuracy under a lean, as on MiMo.
- **The tier run's lean is the operator's call.**

**The lean again at 31 slots** (after the per-seq-stream fix; one pass per text, since the runs are deterministic, so
the errors are not understated; `lean_quality_ds41s31_*`, `lean_knee_ds41s31_latest.json`)

| lean | perplexity, pooled | code / prose / reasoning | mean KLD | same top | slot hits (reasoning text) |
|---|---|---|---|---|---|
| exact | | | | | 75.6 % |
| 0.5 | +0.33 ± 0.38 % | +0.8 / +1.8 / −0.1 | 0.023 | 94.2 % | 84.8 % |
| 1 | +0.75 ± 0.54 % | +0.8 / +2.3 / +0.3 | 0.037 | 92.9 % | 89.2 % |
| 1.5 | +0.37 ± 0.63 % | +0.5 / +4.5 / −0.5 | 0.051 | 91.7 % | 91.9 % |
| 2 | +2.48 ± 0.81 % | +9.2 / +13.0 / +0.2 | 0.096 | 89.0 % | 93.7 % |

- **With four times the resident experts, the lean costs less.**
  - Lean 1.5 pools within error here: +0.37 ± 0.63 %, against +1.64 ± 0.66 % at 8 slots.
  - Prose still shows a cost at 1.5 (+4.5 ± 1.7 %) and at 1 (+2.3 ± 1.4 %). The pooled figure leans on the reasoning
    text's small error.
- **Lean 2 is out:** code +9 %, prose +13 %.

**The lean's speed at 31 slots, through LLMVP** (`slot_sweep.py --slots 31 --ctx 114688 --effort 75 --gen-tokens
1024 [--lean L]`, 2026-12-04; one run per lean; the chat template and persona; a 4.9k-token document, then a thinking
turn that runs to the 1,024-token cap at every lean; results in ~/tmp/ds41_onboarding/sweep_lean/)

| lean | prompt read tok/s | generation tok/s | vs exact |
|---|---|---|---|
| exact | 61.0 | 9.36 | |
| 0.5 | 63.3 | 10.71 | 1.14× |
| 1 | 72.1 | 13.81 | 1.48× |
| 1.5 | 82.4 | 17.85 | 1.91× |
| 2 | 96.6 | 18.07 | 1.93× |

- The exact run (9.36) matches the S6 measurement at this setting (8.90) within a run's spread.
- **Not yet checked for loops.** slot_sweep decodes greedily (temperature 0) and does not save the text, and a loop
  reuses the same experts, which inflates speed (the reason the earlier columns were withdrawn).
  - The flat step from 1.5 to 2 (17.85 → 18.07) while the slot hits keep rising (91.9 → 93.7 %) is the shape to
    doubt.
  - To settle it: rerun lean 1 and 1.5 with the generated text saved.

## The streamed-model procedure applied: GLM-5.3-Flash (2026-12-06)

The operator (2026-12-06), after DeepSeek-V4.1 was dropped: "Go ahead and start on boarding following the nvme
streaming steps and the others in reference.yaml." The record, with every measurement, is
`dev/moe_stream/glm53_port/README.md`; the config is `configs/glm-5.3-flash`.

| step | result |
|---|---|
| download | unsloth UD-Q4_K_XL, 199.7 GB, six parts sha256-verified; the operator's choice of build (speed against v2.6-Pro) |
| S1 fit | `glm5-next`: 42 MoE layers × 288 experts (8 used) plus an unused NextN block; experts 176.8 GiB (Q4_K / Q5_K), dense 9.2 GiB Q8_0; a slot is 14.62 MiB |
| tree | upstream's own `glm5-next.cpp` in `~/build/moe_stream_ds41`; loads and streams unchanged; the lean hook added (`880ab168c`) |
| precision | unsloth's closed PR flags (TF32 off, FA off) are not needed: TF32 is bit-identical, and any change of arithmetic order moves this model ~0.025 KLD with the perplexity unchanged |
| graph reuse | upstream never reused the graph for the K-only attention input under a unified cache (0 of 199); fixed in the tree (`b1e9d6554`): 6.4 → 7.3 tok/s |
| S2 weights | the GGUF on the stripe; no pack (the packer is MXFP4 only) |
| S3 gate | bundle `moe-stream-ds41` rebuilt; `--stream-gate`: **IDENTICAL** |
| S4 family | new `glm5` (Low / High / Max in a system block of its own, no off form): byte for byte against the GGUF's template; extraction proved |
| S5 config | `hybrid_batched`; the card's agentic sampling (1.0 / 1.0); `temperature_floor` 0.7; `default_effort` 75 (operator) |
| S6 measure | 307 MiB a card a slot, ~21 MiB a card per 1k context; **48 slots at 114,688: read 62 tok/s, generation 8.5 tok/s exact** (1,024 tokens; 7.3 at 512) |
| S6 lean | cost (pooled perplexity): 0.5 −0.02 ± 0.56 %, 1 −0.07 ± 0.64 % (code +2.5, prose +1.5), 2 +5.5 ± 1.0 %; generation 12.1 / 17.2 / 27.2 tok/s (1.43× / 2.03× / 3.21×) |
| S7 scenarios | `--parity --only ouro --max-tokens 1536`: stateless, reasoning, session, snapshot, flow, rebuild coherent; grammar empty (it binds the reasoning span); no decode failures |

## ouro_llama becomes the default binding (2026-12-09)

The operator (2026-12-09): "Let's go ahead and perform the work to get everyone using ouro_llama as the default."
Until today the schema default was the fork, the box and the 3060 served on ouro by naming it in six roots, and the
Mac served on the fork (0.4.8 since 11-22).

**The rule.** `model.llama_backend` defaults to `auto`: ouro wherever ouro serves the config, the fork where it does
not (decode_mode pool, with n-gram speculation, which is pool-only; the handler vision path). The config's validator
replaces `auto` with the binding it resolved to, and the boot log says which, on what, and why:
`🧩 llama.cpp binding: ouro_llama, bundle fork-b12625 (<tree> @ cbb1c1c50bba, built ...; by default)`.
- A flat "default: ouro" was tried first and withdrawn. The schema's default decode mode is pool, so a config that
  states neither would have been refused, against the rule that an old config still loads
  (`test_decode_mode_defaults_to_pool_and_old_configs_load`), and 21 pool configs would each have needed a pin.
- `llama_backend: ouro` on a config ouro cannot serve is still refused; `fork` still pins the fork.

**The bundle.** `model.ouro_bundle`, else `$OURO_LLAMA_BUNDLE`, else the machine's default: `~/llmvp_backends/default`,
a symlink to one bundle. A config names a bundle only when it needs one tree (the streaming configs). Swapping a
machine's llama.cpp is `ln -sfn <bundle> ~/llmvp_backends/default`.

| machine | `default` points at | tree |
|---|---|---|
| box | `fork-b11372` | cb7934c52 (the build serving since 12-01) |
| 3060 | `fork-b11372` | cb7934c52, its own glibc-2.41 build |
| Mac | `fork-b12625` | cbb1c1c50, the commit the fork 0.4.8 vendors (built today) |

**How the catalog resolves** (every model config through the real loader):

| | ouro, machine default | ouro, a named streaming bundle | fork (pool mode) |
|---|---|---|---|
| box / 3060 | 19 | 13 | 0 |
| Mac | 60 (31 live) | 0 | 21 (6 live) |

The six live Mac configs still on the fork: `deepseek-v4-flash`, `step37-flash-196b-a11` (both left on pool at M3c,
their reasons in the files) and the pool bases `flint-40b-a2.5`, `gemma-4-26b-a4b`, `inkling-2-mini-26b-a3`,
`qwen4-35b-a3`. The first three bases have `-batched` children, which resolve to ouro.

**Config edits.** The six plain Linux roots and `paddle-ocr-vl` drop `llama_backend: ouro` + `ouro_bundle:
fork-b11372` and follow the machine default. `paddle-ocr-vl-mac` drops its `llama_backend: fork` pin (12-01: "We will
work with the Mac later").

**The one feature ouro lacked: a DFlash2 (selector) drafter**, which the Mac's Qwen 3.8 serving config uses. Ported:
- the shim answers `ouro_model_int("dflash_selector_top_k")` where the tree has
  `llama_model_dflash_selector_top_k` (b12625 does; b11372 does not);
- the drafter walks the selector's lattice from `ouro_get_embeddings_nextn`, as the fork branch does;
- a bundle that cannot be asked (its tree or shim predates DFlash2) refuses a file that states a selector, so a
  selector drafter is never run as the first kind.
The box's first-kind drafter on the old bundle is unchanged ("no selector: drafts are each row's argmax").

**The Mac's bundle: `fork-b12625`.** llama.cpp cbb1c1c50bba (b12625, the commit the fork 0.4.8 vendors), Apple clang
21.0.0, Metal with bf16 and the embedded library. Built first time, from `~/build/ouro_box_20261209` (this tree, not
the Mac's checkout, which was not touched).

**Gate (a) on Metal at b12625 PASSED** (`neutrality.py --drift`, run `~/tmp/llama_bindings/neutrality_mac_b12625`).
The fork 0.4.8's Python over the bundle against ouro over the same bundle, and the fork on its own installed dylibs:

| model | family | identical: gate / drift |
|---|---|---|
| Qwen3.5-0.8B Q8_0 | hybrid (Gated DeltaNet) | yes / yes |
| Qwen3.8-27B Q8_0 | hybrid; the Kippa standard's target | yes / yes |
| Inkling-2-Mini APEX | `inkling2_loop`, absent from b11372 | yes / yes |
| gemma-4-31B QAT Q4_0 | iSWA, no swa_full | yes / yes |
| Muse-Glimmer-30B Q8_0 | swa_full + kv_unified | yes / yes |
| gpt-oss-120B F16 | iSWA MoE | yes / yes |
| Qwen3-Coder-Next APEX | qwen3next hybrid MoE | yes / yes |

`neutrality.py` no longer assumes the fork's parameter structs have every field it knows: the fork 0.4.8 dropped
`defrag_thold` with llama.cpp, and a field the fork lacks is now passed to neither side.

**Gate (b) on Metal at b12625 PASSED** (`llmvp.py --parity --bundle fork-b12625 --no-judge`, fork 0.4.8 against ouro,
LLMVP's real backend in process; every sequential scenario identical, the ouro worker never importing `llama_cpp`):

| config | strategy | notes |
|---|---|---|
| qwen3.8-27b-batched | hybrid batched, 16 seats, DFlash2 (selector top-16) | drafter counters identical: 1,245 drafted / 819 accepted / 416 verify steps, 0 failures; vision identical |
| inkling-2-mini-26b-a3-batched | hybrid batched, 8 seats | the new architecture |
| gpt-oss-120b-a5 | S3 | |
| qwen3-next-coder-80b-a3 | S4 (hybrid MoE) | |

**Live, on defaults alone.**
- Box: `muse-glimmer-30b-cuda` booted with no binding and no bundle in its config ("bundle fork-b11372 ... ; by
  default"), drafter loaded, a completion answered.
- Mac: `qwen3.8-27b-batched` booted from the copy the same way ("bundle fork-b12625 ... ; by default", "selector
  top-16: drafts walk its lattice", 16 seats), a completion answered ("Red, blue, and yellow.", effort point 10).
  The copy's code has to be first on the path for this (`PYTHONPATH=<copy>/llmvp`): the Mac's venv has an editable
  install pointing at its checkout, and a first attempt without it ran the checkout's own code on the fork (it
  wrote nothing there).

**Not gated on the Mac:** flint and Qwen 4 (their model files are not on it), and no soak at b12625 (the 12-01 soak
was at b11372).

**What still needs the fork:** the 21 pool configs, the handler vision path, the two gates above (their fork
worker), and the tests and dev probes that import `llama_cpp`. `llmvp/pyproject.toml` still pins it for every
machine.


## A drafter on windowed caches: the cut is checked against the window (2026-12-09)

The operator asked for the MiMo-on-the-Mac drafter test again through LLMVP's own DFlash path. LLMVP would not
draft there: MiMo runs `cache_strategy: windowed_batched` (M3d), the restricted profile, whose drafter gate asked
for a recurrent rollback ring ("asked for 4, the context has 0 ... so the drafter will not draft"). MiMo has no
recurrent state. What stood in the way was M3d's rewind rule, which refuses every cut on a sequence that has
outgrown its window.

**M3d's reason for that rule was wrong.** It said the cells left of the window "may be gone with holes, and
`seq_pos_min` cannot see holes". llama.cpp does give a window cell away once it is masked against
`seq_pos_max + 1` (`find_slot`), to any sequence, in cache order. But `apply_ubatch` then purges every position of
that sequence below the cell it overwrote ("we want to preserve the invariant that all positions between
[pos_min, pos_max] for each sequence will be present in the cache"), in both trees (`fork-b11372`, and upstream
`e5cd6e34b` under the streaming bundle). So there are no holes, `llama_memory_seq_pos_min` on an iSWA cache is
the window cache's own minimum, and the exact rule is one comparison:

    a cut to position p is exact  <=>  the cut is empty, or seq_pos_min <= max(0, p - n_swa + 1)

(the position written next attends to `[p - n_swa + 1, p)`; a chunked window starts no earlier). A draft's rejected
rows always pass it while a stream's verify rows share one pass: the decode that wrote them gave away only cells
out of the window of the position before it. `_draft_passes` already keeps them in one pass on this profile.

**Probe** (`window_draft_cut_probe.py`): a head pinned on one sequence, three working sequences forked from it,
every sequence id live; verify batches of the next token and three drafted rows (0 to 3 of them true), then the
cut. It counts the structural test's failures after every cut, and compares the accepted rows' logits by
(sequence, position) against the same tokens decoded plainly on a full-size cache.

| run | geometry | draft cuts: window short / least room | control (a rewind behind the last decode): window short |
|---|---|---|---|
| gpt-oss-20b, `moe-stream-ds41`, box | the file's window 128, head 256, 5 seq ids (768 cells) | 0 of ~360 / 80 positions | 0 (the cache had room to spare: 28) |
| gpt-oss-20b, `moe-stream-ds41`, box | window 240, head 240, 4 seq ids (1,024 cells: no padding) | 0 of ~670 / **2 positions** | **48**, by up to 151 positions |
| gemma-4-12b, `fork-b11372`, box | the same tight geometry | 0 of ~670 / 2 positions | 48, by up to 151 positions |

Logits, the 240 rows of the first sequence after the control's rewind, mean of the largest logit difference a row
and rows whose top token changed, against the reference (gpt-oss, tight): layout control 0.74 / 25, windowed
without cuts 0.61 / 19, **windowed with draft cuts 0.85 / 21**, the same cuts on a full-size cache 0.81 / 20, the
control 3.32 / 99.

**Logits here are not bit-exact evidence, and that is worth knowing on its own.** On these builds a model's logits
move with WHERE its cells sit in the cache and nothing else. Controls on the full-size cache: the same run twice is
bit-identical; junk decoded and removed so that the layout is the reference's again is bit-identical; other junk in
the same cells is bit-identical (so no content crosses between sequences); but 37 junk rows left in front, so that
every cell sits 37 further up, move every row (gpt-oss: mean 0.65, one row in eleven changes its top token; gemma-4:
3.8, one in ten), on CPU with an f32 cache and no flash attention too. 64 rows in front leave the head's logits
bit-identical. It is rounding: a row's attention sums are grouped by where its cells sit. A windowed cache changes
the layout at its first reuse, so a windowed run leaves a full-size one at exactly that step (the first form of
this probe read that as a lost cell). gemma-4's layout noise is large enough to hide half a lost window; the
structural test is the one that decides.

**What changed in LLMVP.**
- `BatchedEngine._rewind_seq`: on windowed caches the rule above (it needs `memory_seq_pos_min`; both bindings have
  it; without it the old rule stands). This also frees the pressure rewind from M3d's blanket refusal.
- `BatchedEngine._draft_for`: the rollback ring is required only of a model with recurrent state
  (`engine._recurrent`, set by the backend from the model; not told = the profile's meaning). Health reports
  `recurrent_state` and `swa_window`.
- The backend logs "🪟 drafter on windowed caches: no recurrent state, so no rollback ring" in place of the ring
  warning.
- A refused cut is handled as before (the seat is emptied, the stream fails alone with a retriable error, drafting
  stops for the process).

Live on the Mac (MiMo-V2.6-Pro, Metal, the streaming bundle, 56 slots, lean 1 and 0.5): 3,356 rows drafted over
five arms and the smoke, no cut refused, no drafter failure, no pressure event, no scrub. Whether drafting PAYS there is a separate question:
`dev/moe_stream/mac_port/README.md`.

## kv_rows on the box: carried by the binding, without effect on CUDA; the newer tree is the gain (2026-12-11)

The operator (2026-12-11): "we had made a simple adjustment to an argument that effected dflash cache on the Mac. It
extended dflashes effectiveness beyond a few seats to always being more effective when on. I would like it if you
made sure that our bindings took this argument and test its effect on this machine with muse glimmer."

**The argument** is `model.kv_rows: false` (`core/config.py`): llama.cpp's `LLAMA_KV_ROWS_DISABLE`, set in the
environment before the first context is made (`llama_compat.apply_kv_rows`), so that one attention pass reads the
whole unified cache instead of one slice a sequence. On the Mac's Qwen 3.8 (Kippa, 2026-12-03; ggml-metal picks its
few-query kernel by the rows in a slice): 15 writers plain 56.0 -> 65.6 tok/s, drafting three a stream 54.7 -> 93.5,
and the drafter then paid at every load.

**ouro_llama carries it.** Through the binding on the box, a context on `upstream-b12902` reports "Flash Attention
over K/V rows enabled" with the setting unset and "LLAMA_KV_ROWS_DISABLE set, disabling kv_rows" with it off. On
`fork-b11372`, the box's default bundle and the one muse runs on, the tree predates kv_rows: the switch is read by
nobody, and LLMVP logged "kv_rows off" all the same. It now warns instead (`llama_compat.kv_rows_known` looks for
the switch in the bundle's own libllama; `tests/test_kv_rows.py`).

**The effect on the box** (`llmvp.py --draft-scheme`, 12 seats, streams 1 / 2 / 4 / 6 / 8 / 12, blocks 0-3, two
rounds, 300 tokens; the committed code at abf35840; `kv_rows_muse_20261211/` holds each arm's `scheme.md` and
`scheme.json`). End to end, tok/s over all streams, plain / with the drafter on the scheme the tool chose:

| streams | fork-b11372 (today) | upstream-b12902, kv_rows default | upstream-b12902, kv_rows off |
|---|---|---|---|
| 1 | 59.7 / 87.0 | 60.9 / 89.5 | 61.3 / 87.8 |
| 2 | 107.6 / 121.8 | 107.8 / 150.5 | 112.6 / 148.8 |
| 4 | 171.7 / 210.8 | 190.4 / 246.4 | 193.0 / 244.1 |
| 6 | 201.8 / 258.2 | 252.5 / 312.0 | 253.1 / 282.4 |
| 8 | 220.6 / 309.8 | 311.0 / 361.6 | 315.7 / 360.7 |
| 12 | 367.4 / 375.2 | 413.2 / 422.4 | 421.5 / 422.2 |

- **kv_rows on or off: no difference on CUDA**, within 1-2 % at every load, plain and drafted. (The 282 at six
  streams is the scheme, not the switch: that arm's scheme stood down at five streams writing, a load the tool was
  not asked and did not measure. Step for step at six: 325.7 against 326.9.) Leave it unset on the box.
- **The drafter pays at every load here already**, on all three arms. What the config lacked was a scheme: a
  block of three at every load lost to plain at 2 streams (104.6 against 108.6) and at 12 (376.3 against 380.3).
  `muse-glimmer-30b-cuda` now has `speculative_scheme: [2, 1, 1, 3, 2, 2, 3, 2, 1, 1, 1, 1]` (3, 9 and 10 writing
  taken from their neighbours).
- **The newer tree is much faster for muse**, whatever kv_rows says: with the drafter +24 % at 2 streams, +17 % at
  4, +21 % at 6, +17 % at 8, +13 % at 12; plain +25 % at 6 and +41 % at 8. That is a bundle bump for the box
  (`configs/experiments/muse-glimmer-30b/muse-glimmer-30b-cuda-b12902.yaml` is the arm), to be gated, and its
  scheme is another one: `[2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 1]`.
- One run of the tool an arm: differences of a few percent are inside its noise (the three arms' one-stream
  plain figures: 59.7, 60.9, 61.3).

## The fork leaves LLMVP: what went, and the gates without it (2026-12-11)

The owner (2026-12-11): "fork drop as recommended" (the fork-drop plan, stage 4; stage 3 had removed pool decode mode
the same day). LLMVP now runs on `ouro_llama` alone. Stage 4 left the `llama-cpp-python` package installed and pinned in
`llmvp/pyproject.toml`, unused (stage 5, below, removed both): nothing in `llmvp/` outside `llmvp/dev/` imports it
(`tests/test_no_fork_import.py` scans the source; `tests/conftest.py`'s guard, now with no exemptions, fails a test
that loads it). The llmvp suite passes with the package made unimportable.

**What went** (lines removed / added in each file):

- `inference/llama_compat.py` (-154 / +51): the `FORK` kind, every fork tail, the no-config-means-fork fallback,
  `is_ouro()`, and `install_log_callback` (unreferenced). `backend_kind()` is "ouro" and fixes the process's
  bundle at first use; `ouro_module()` and `bundle_lib_dir()` call it (the latch used to ride on `is_ouro()`).
- `inference/backends/llama_cpp_backend.py` (-265 / +52): the fork's log forwarding, `_FORK_CTX_CHECKPOINTS`,
  `_ctx_checkpoints` and the `ctx_checkpoints=` keyword (always 0), the fork's vision-instance build (its MTMD chat
  handler), the fork's context rebuild, the chat-handler close at shutdown, the `_hybrid_cache_mgr` reset.
- `inference/speculative_dflash.py` (-367 / +78): `fused_injection`, `kv_override_array`, the `_ouro` / `_lc` /
  `_internals` switches and every fork branch (model load, context, `_pos_max` / `_pos_min`, `process`,
  `_inject`, `draft`). The 2026-12-10 fixes (the trim after each injected chunk, `bridge()` on ouro) are the only
  path now.
- `inference/vision_batched.py` (-183 / +23): `_bitmap_from_buf` and the fork branches of `MtmdEncoder`.
- `inference/vision_handlers.py` deleted (101). `core/inference.py` (-128 / +55): the handler path and the
  handler-mtmd adoption in `_run_vision_private`. A request the private path does not serve now fails with
  "vision: the private path did not serve this request (no vision path is left to try); see the log for why".
- `ouro_llama/compat.py` (-24 / +11): `draft_model`, `ctx_checkpoints` and `logits_all` are no longer accepted
  (an unknown keyword is a TypeError); LLMVP passes none of them.
- `core/config.py` (-110 / +121): one removal mechanism for both removals (`REMOVALS`, `REMOVED_POOL_KEYS`,
  `REMOVED_FORK_KEYS`, `REMOVED_VALUES`, `removed_refusals()`, `Config._refuse_removed`); the fields
  `vision_handler` and `ctx_checkpoints`; `vision_path` is `auto | private`; `llama_backend` is `auto | ouro`
  (auto = ouro). The `ctx_checkpoints: 0` line left 7 live configs (two 3060 ones keep it as a comment under
  their explanation); `archive/mimo-v2.6-flash` keeps it and is refused for it.
- `dev/llama_bindings/`: `m2_probe.py`, `inventory.py` and `CONTRACT.md` retired (M2 and the contract are recorded
  above and in PLAN.md); `ppl_check.py` moved into LLMVP; `m3d_window.py` and `m4_soak.py` lost their `--binding`.

A config still naming what went is refused at load, one line each:

    llama_backend 'fork' was removed (2026-12-11); use auto or ouro (ouro_llama, the only binding) — see dev/llama_bindings/RESULTS.md
    vision_path 'handler' was removed (2026-12-11); use auto or private (the renderer-driven private path; the handler was the fork's)
    model.vision_handler went with the llama-cpp-python fork on 2026-12-11; the ouro_llama equivalent is model.family (the private path renders the family's own prompt)
    model.ctx_checkpoints went with the llama-cpp-python fork on 2026-12-11; there is no ouro_llama equivalent: remove the line

**The gates now.** The fork was gate (a)'s independent consumer of libllama and gate (b)'s trusted side.

- **(a') the binding is faithful to its tree.**
  - `llmvp.py --ppl-gate [--bundle B] [--bin-dir D] [--ref-bundle R] [--models ...]`: `ppl_check.py` moved to
    `llmvp/onboarding/ppl_gate.py`, its model table to `onboarding/gate_models.py` (shared with neutrality.py,
    the fork's `ctx_checkpoints` dropped from it). Every printed perplexity digit and the 14 `llama_context:`
    settings equal to the tree's `llama-perplexity`; a tool that scored nothing now fails.
  - `llmvp.py --stream-gate [--model-set none --model X.gguf] [--bundle B] [--bin-dir D] [--split ...]`: MiMo's
    streamed run is one model set (the default; its tool line and ouro options are unchanged, pinned in
    `tests/test_binding_gates.py`); `--model-set none` takes any GGUF on any bundle, the tool from the bundle's tree.
  - `python dev/llama_bindings/neutrality.py [--bundle B] [--against B2 | --against RUN_DIR]`: ouro alone. M1's
    PROTOCOL twice in fresh contexts (determinism), then three memory-op checks that keep the cell layout:
    (i) a seq_cp copy decodes like its source in the same cell, (ii) state save, clear, restore decodes as before
    the clear, (iii) a tail seq_rm and the same tokens again give the same logits (skipped where llama.cpp refuses
    a partial seq_rm). `--against` another bundle: byte-identical on the same tree, drift reported across trees;
    `--against` an earlier run's directory (a fork-era one included): its recorded ouro output, with its options.
    The checks (i)-(iii) are new and had not run on a GPU on 2026-12-11.
- **(b') LLMVP on the candidate:** `llmvp.py --parity [--bundle NEW] [--against-bundle TRUSTED] --config CFG`,
  two ouro workers (the default: the machine's default bundle against itself). The same tree (manifest commit and
  patches): every sequential scenario byte-identical, as before. Different trees: a functional gate (every scenario
  completes; no KV pressure, refusals, decode or drafter failures; the needle found, the session complete, the
  snapshot purged), the texts reported with a similarity figure. A needle scenario was added (a code word from
  early in a 60-line registry, m3d_window.py's). No worker may import `llama_cpp`. `--only` runs one bundle;
  `--only ouro` still parses.
- **(c)** the soak, `m4_soak.py`, unchanged but for its binding switch.

**The gates on the box's cards (2026-12-11, 10:19-10:36, stage-4 code; records in `~/tmp/forkdrop/stage4/`).** The
bundle builds make libraries only and the default bundle's tree had no tools, so they were built first in the
tree's own build directory, `build/` (not `build-ouro/`, which is the shim's):

    cmake --build ~/build/ouro_trees/fork-b11372/build --target llama-perplexity llama-completion
    cmake --build ~/build/ouro_trees/upstream-b12902/build --target llama-completion   # it has llama-perplexity

| gate | command | result |
|---|---|---|
| (a) perplexity | `llmvp.py --ppl-gate` (fork-b11372) | PASSED on all four models: qwen25-7b 17.2386, gemma4-12b 129.1401, qwen35-9b 13.1048, muse-30b 12.9054; every chunk equal to the tree's `llama-perplexity` |
| (a) stream | `llmvp.py --stream-gate --model-set none --model Qwen2.5-7B-Instruct-Q4_K_M.gguf --split none` | IDENTICAL to the tree's `llama-completion` |
| (a) stream, MiMo | `llmvp.py --stream-gate --n 64` (moe-stream-ds41) | IDENTICAL |
| neutrality | `dev/llama_bindings/neutrality.py` (ouro alone) | PASSED: determinism, and cp / restore / rm self-consistent |
| (b') one tree | `llmvp.py --parity --config muse-glimmer-30b-cuda --no-judge` | (identical) PASSED |
| (b') two trees | `llmvp.py --parity --bundle upstream-b12902 --against-bundle fork-b11372 --config muse-glimmer-30b-cuda --no-judge` | (functional) PASSED |
| cold snapshot | a session started from a snapshot that has gone cold (stage 2d) | the new session recalled the snapshot's code word; no refusals, scrubs or KV pressure |

Against the stage-0 record (ouro, before any of this work): all eleven text scenarios of `--parity` are equal
character for character, with the muse draft scheme on and with it off. Three things differ and none is an answer:
the record's key `binding` is now `bundle`; the worker gained a `needle` scenario, which adds its own engine steps
and drafter counts (505 -> 528 steps without the scheme); and the three-request `concurrent` scenario, which the
tool only reports, is not stable from run to run: the two halves of ONE stage-4 run disagree on it (requests join
steps in a different order, and logits round by cache layout). Before the fork went, the last fork-referenced
baseline was taken on stage-3 code: `--parity` fork against ouro PASSED, neutrality with the fork as the second
consumer PASSED, and `m4_soak.py` ran muse for one hour with `passed: true` (`~/tmp/forkdrop/fork_reference/`).

**Stage 5: the pin and the box's venv (2026-12-11).** `llmvp/pyproject.toml` loses `"llama-cpp-python"` and the
whole `[tool.uv.sources]` block (its 70 lines of bump history are in git); `jinja2>=3.1` joins the dev group,
because it used to arrive with the fork and the chat-template golden tests skip without it. `uv lock --offline`
removed exactly three packages (llama-cpp-python 0.4.8, diskcache 5.6.3, pillow 12.2.0) and moved no other
version. On the box: `uv pip uninstall --python llmvp/.venv/bin/python llama-cpp-python diskcache pillow` (the
0.4.2 CUDA build, kept as a tarball in `~/tmp/forkdrop/venv_backup_box/` since it cannot be rebuilt offline);
`import llama_cpp` then fails; llmvp suite 2361 passed / 1 skipped, repository suite 5176 passed / 10 skipped,
cli-smoke 20/20; and muse boots from the main tree and passes `--parity` with the same eleven texts
(`llama_cpp_imported: false`, needle found, drafter failures 0). `uv sync --inexact` inside `llmvp/` no longer
rebuilds anything on a machine at this commit. Fourteen scripts still import the fork and are records, not tools:
the thirteen marked historical in stage 4 and `dev/rock_olmo/paddle_cpu_ocr.py` (a CPU OCR one-off, not reviewed).

**Owed on the other machines** (each on the owner's word). The Mac: uninstall the same three packages, build the
tools in the tree its `fork-b12625` names (`tree` in its manifest), run the gates above with `--parity --config
qwen3.8-27b-batched`, one vision request, and the drafter's stats (`trimmed_positions > 0`, failures 0). The 3060:
uninstall, its serving config boots, `--parity` runs, and a secondary model answers a vision request
(`loadModel(name: "ovis-ocr2-3060")`, then `visionCompletion` reporting `handler: "private-renderer"`).

## Fresh upstream on all three machines: bundle `upstream-b13358-slots` (2026-12-15/16)

The operator (2026-12-15): "Life with inkling might be easiest if we pull a fresh llama.cpp bin ... We can pull to the
other machines after the update." And 2026-12-16: "Yes, pull to bring everyone back inline."

**The bundle.** llama.cpp upstream at `08c00f2be` (tag b13358) plus one commit of ours, `15a403625`: Inkling 2 Mini's
48 cache slots are placed on the card of their weight layer (upstream places them by slot index, which on two cards
either turns flash attention's placement against it or leaves nearly everything on one card). Branch
`upstream-b13358-slots`, local to each machine's llama.cpp repository, not pushed anywhere. The shim builds against
it unchanged. Every build sets `-DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_UI_HUGGING_FACE=OFF` (the default server build
downloads a web-UI archive) and builds its targets by name (`llama ggml ggml-base ggml-cpu ggml-<backend> mtmd
llama-completion`): with the server off, target `all` stops at `llama-app` before `mtmd`, and a bundle made from that
tree has no vision library.

**The rig** (2x RTX 3090): built 2026-12-15, tree `~/build/ouro_trees/upstream-b13358-slots`. It serves
`inkling-2-mini-26b-a3-cuda` (its config header carries the gates). Against the tree the rig had (`moe-stream-ds41`):
100 against 82 tok/s near the head, the pool 125,440 cells against 32,768 (115,712 with the drafter loaded), and the
session-history self-test bit-identical where the older tree with the same slot commit failed above ~100k cells.

**The Mac** (M1 Ultra, Metal): the source went over the LAN as a git bundle (`git bundle create ... ^e5cd6e34b
upstream-b13358-slots b13358`, fetched into the Mac's `~/build/moe_stream_ds41/llama.cpp`); built 2026-12-16 with the
flags of its `fork-b12625` tree. Inkling on it: the session-history gate (self-test, verdict, stream, state), parity
(the bundle against itself) and the plain stream gate all pass. **It is not used there:** on this build the model's
flash attention is assigned to the CPU and switched off ("layer 0 is assigned to device MTL0 but Flash Attention is
assigned to device CPU"), where the Mac's `fork-b12625` logs "Flash Attention over K/V rows enabled", and the same
effort-100 six-turn session decodes 14.5 tok/s against 24.5. `-DGGML_METAL_USE_BF16=ON`, which the older tree was
configured with, changes nothing on this one (no file rebuilt). The Mac's Inkling configs stay on the machine's
default bundle; the new one sits beside it.

**The 3060** (corrected 2026-12-26: this recipe lacks `-DGGML_NATIVE=OFF`, so the CPU library holds the rig's own
instructions; "One plain bundle" below has the recipe that replaced it).
(Debian 13, glibc 2.41, no build tools): built on the rig as its present bundle was (`gcc-13`,
`-fno-math-errno` for C, C++ and nvcc's host code, CUDA arch `86-real`), tree
`~/build/ouro_trees/upstream-b13358-slots-deb13`, bundle `upstream-b13358-slots-deb13`, installed on the 3060 as
`~/llmvp_backends/upstream-b13358-slots`. One more symbol than last time: this tree's `libmtmd` calls `atan2f`, which
glibc 2.43 gave a new symbol version, and `-fno-math-errno` does not inline it. `llmvp/ouro_llama/shim/glibc_compat.h`
binds the reference to `atan2f@GLIBC_2.2.5`; it is force-included into every C and C++ file of the build
(`-DCMAKE_C_FLAGS="-fno-math-errno -include <that header>"`, the same for C++, and the same two as `--cmake-arg` to
`llmvp.py --build-bundle`). The bundle then needs at most GLIBC_2.38, GLIBCXX_3.4.32 and CXXABI_1.3.13, as
`fork-b11372-deb13` does, and every library resolves on the 3060. Gates there, on the new bundle: gemma-4-12b-3060's
session-history self-test and verdict / stream / state pass, parity is identical, and one greedy vision request to
paddle-ocr-vl-3060 (the 3x test page) returns the same 1,298 characters on both bundles. The card held 334 MiB more
after that request on the new bundle (8,453 against 8,119 MiB), so the config's measured vision figure is the default
bundle's. Not run there: the stream gate (the tree and its `llama-completion` are on the rig, not on the 3060).

**Defaults unchanged.** Each machine's `~/llmvp_backends/default` points where it did (rig and 3060 `fork-b11372`,
the Mac `fork-b12625`); a config reaches the new bundle by naming it (`model.ouro_bundle`) or through
`$OURO_LLAMA_BUNDLE`. MiMo and GLM-5.3 stay on the streaming tree (`moe-stream-ds41`): its patches are not on b13358.

## One plain bundle: `plain-b13358` replaces the October default on the rig and the 3060 (2026-12-26)

The operator (2026-12-25), about the bundles that had gathered beside the default: "I think we are picking up moss with
the some of the bins. Aside from the streaming bin, which has more custom code, do we have reason to keep more than a
single prior version?" There was none: each newer build had been installed beside the default and the default had never
moved. The default, `fork-b11372`, was plain upstream of 2026-10-03 with no code of ours; all our code on plain trees
was three commits. He decided: one plain bundle on the 2026-12-15 snapshot, the October one kept as the single prior
version, the rest deleted.

**Why now.** On 2026-12-25 the CUDA flash-attention kernels were found to sum the attention-weighted values in half
precision: with many query rows over a long context the far context is read at a fraction of its weight (the fix is a
change to the tree; upstream closed its own, pull request #35767). The fix applies to the December trees as it is and
needed a hand port on October's. And the measurement of 2026-12-11 (above) had already found the newer tree faster
for muse, "a bundle bump for the box, to be gated".

**The bundle.** Upstream `08c00f2be` (tag b13358) plus nine commits of ours, branch `plain-b13358` at `4f72ceabe`
(tree `/mnt/rockolmo2/build/ouro_trees/plain-b13358`): the slot placement for Inkling 2 Mini (`upstream-b13358-slots`'
one commit); the meta backend's gather for row-split sources and its test (the two commits of `fork-b11372-gather`,
carried over: the code applied, the test list needed one line); float sums of the key tiles in the matrix kernel
(upstream's closed pull request and our 192/128); the same in the tile kernel, the one attention with a position
bias takes; and a three-line change to the meta backend with two test commits (below). Built by hand with the targets
named, as on 2026-12-15 (`gcc-13`, CUDA arch `86-real`, tests on), then `llmvp.py --build-bundle --name plain-b13358
--tree <tree> --no-build-tree`.

**Two faults found while carrying the patches over, both fixed in the bundle.**
- *The tile kernel.* Inkling 2 Mini's four global layers take `fattn-tile.cuh`, which the first fix did not touch. On
  the card (128/128, 24 query and 8 key heads, a bias over 1,024 distances): one row is exact at every depth, and TWO
  rows already lose: 0.96 of the right answer at 32,768 keys, 0.33 at 124,928; 128 rows and more read 0.08 there. A
  cap on the rows cannot help, and two streams generating together are exposed. With one tile of keys summed in half
  precision and the tiles joined in float, every reading is within 0.0021 of the truth, at 0 to 1.4 % more time
  (3.4 % at 128 rows); its sum tests fail on the unchanged kernel and pass on the changed one.
- *The gather test's abort.* On b13358 the test's selector case aborted where one device has a share of zero
  (`GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE)`). The check is upstream's (dc8e7ebf5, "can assign
  data to single device"): a copy from a tensor one device holds whole must go to such a tensor. `ggml_cast` makes a
  copy node whose destination is itself, which the check read as a destination of unknown state; upstream's own
  backend aborts there without our commits. The check now lets a self-referencing copy through. On the cards the
  case then differed bitwise from the one-card reference: upstream turns the product of two such tensors back into a
  mirrored one through an AllReduce, and CUDA's AllReduce rounds F32 through BF16 by default (f3c3e0e9a). With
  `GGML_CUDA_AR_BF16_THRESHOLD=0` the strict test passes 90/90; the test now holds a zero share to an exact second
  reference, the scores rounded through BF16, and passes 90/90 with the defaults and with `GGML_CUDA_P2P=1`. The
  production config splits 1:1, where no score is reduced.

**Gates on the rig** (two RTX 3090, the final build; records `~/tmp/default_advance_20261226/final/`, the first round
on the build before the two fixes in `g1`-`g5` beside it). The candidate against the bundle each config ran on.

| Gate | Result |
|---|---|
| The tree's flash-attention operator tests, the gather test | 4,822 pass; 90/90 |
| Attention probe at each config's shapes, window and micro-batch (branch `cuda-attention`'s gate) | within 0.02 of the truth for all ten configs: muse (131,072 keys; worst 0.0009), qwen3.8 (262,144; 0.0013), its tensor and translate variants, ovis, paddle (two), Inkling 2 Mini (two; the biased shape too) |
| The same probe on `fork-b11372`, muse's shape | 39 of 200 readings off: 0.50 of the right answer at 32,768 keys and 512 rows, 0.125 at 131,072; already 0.974 at 8,192 |
| `--ppl-gate` (ouro computes what the tree's own tool computes) | equal on every digit, four models. Against `fork-b11372`: perplexity -0.28 % to +0.65 %; one stream reads 2,048 tokens +3 % to +17 % faster (muse -1.9 %) and writes +1 % to +7 % faster |
| `--stream-gate` | plain arms identical (muse, qwen3.8); muse's and Inkling's session arms identical over 64 tokens; drafted against undrafted passes |
| `--parity` muse, qwen3.8 tensor (against `fork-b11372-gather`) | pass; every functional check holds on both sides |
| `--parity` qwen3.8 | the candidate's side has no failed check in two runs; the old bundle's side failed `rollback.history_growth` in one of them, where the provoked degenerate retry happened to complete |
| `--parity` ovis, paddle, Inkling 2 Mini | FAILED, by the same checks on the old bundle's side: the two OCR models cannot do the chat scenarios (no needle; paddle degenerates on text), Inkling's grammar scenario degenerates on both. Their full-page vision answers are byte-identical between the bundles (1,738 and 879 characters); Inkling's sequential texts were all identical before the tile fix |
| `--session-history-gate` muse, qwen3.8 | pass (muse's state arm (b) not run, by design, as before) |
| `--session-history-gate` Inkling 2 Mini | the state arm FAILS, and fails the same way, to the digit, on `upstream-b13358-slots` with today's main line: not the bundle's. It passed on 2026-12-16; owed its own look |
| `--draft-scheme` muse, old then new, the machine quiet | end to end 84.6 -> 90.4 tok/s at one stream, 120.0 -> 134.6 at 2, 200.5 -> 238.9 at 4, 263.3 -> 300.0 at 6, 297.8 -> 339.2 at 8, 360.2 -> 406.4 at 12; plain decoding at 8 streams 217.3 -> 303.0. The tool chose `[2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 1]` with `n_max` 2, as it had on the tree of 2026-12-01 |

**What the gates found that is not the kernel.**
- *The stream gate's plain arm* compared llama-completion's whole stdout, so a model that ended its text inside `--n`
  tokens read DIFFERENT with every token the same (muse, 26 of 64 tokens, then the tool's " [end of text]"). It
  reads the tool's output as the session arm does now (`plain_identical`).
- *Image sizes.* Between the two snapshots upstream lowered the default image cap of two projectors: muse's from
  3,211,264 pixels (4,096 image tokens) to 802,816 (1,024), and `qwen3vl_merger`'s (OvisOCR2, Qwen 3.5's) from
  4,194,304 (4,096 tokens) to 2,166,784 (2,116); paddle's is unchanged and gemma's is stated. Unstated, muse read the
  test page at 1,036 x 756 px and 999 tokens in place of 1,764 x 1,260 and 2,835. `vision_image_max_tokens: 4096` is
  now stated in `muse-glimmer-30b-cuda`, `ovis-ocr2` (its 3060 variant inherits it) and `qwen3.5-9b-3060-vl`; with it
  both bundles read the page at the same size. At that size the first vision request on the new bundle takes
  2,930 MiB on muse's CUDA1 (3,492 recorded on October's) and 650 MiB for ovis (654): the recorded figures stand. The
  texts at one size still differ between the trees: muse in wording (both name the eleven columns), and ovis writes
  `<img src="images/bbox_...">` for three small figures where October's tree wrote a sentence about each.

**The 3060** (Debian 13, a Ryzen 9 5900X, no build tools). Built on the rig as before, tree
`/mnt/rockolmo2/build/ouro_trees/plain-b13358-deb13`, with ONE CHANGE TO THE RECIPE: `-DGGML_NATIVE=OFF` with
`GGML_SSE42`, `AVX`, `AVX2`, `FMA`, `F16C` and `BMI2` on. The recipe had compiled the CPU library for the machine it
is built on, a 13900KF, whose AVX-VNNI and GFNI the Ryzen lacks: the tree's test binary died there with "Illegal
instruction". The two Debian bundles in service hold the same instructions (`vpdpbusd` and `gf2p8affineqb`, 379 uses
in `fork-b11372-deb13`, 519 in `upstream-b13358-slots-deb13`) and have run only because every layer is on the card.
The new libraries have none, need at most GLIBC_2.38 and GLIBCXX_3.4.32, and are installed as
`~/llmvp_backends/plain-b13358`. On its card (records `~/tmp/default_advance_20261226/` there):
- the tree's flash-attention operator tests pass (132 s);
- the attention probe is within 0.001 of the truth for Qwen 3.5 (to 73,728 keys), paddle, ovis and gemma's sliding
  layers; on `fork-b11372` Qwen 3.5's shape is off in 75 of 240 readings (0.33 of the right answer at its 49,152
  window from 256 rows), paddle's in 39, ovis's in 13. Gemma's full layers (512/512) are not covered by the fix and
  read as before (0.67 at 49,152 keys from 128 rows); the operator declined a cap on the rows there, 2026-12-25: "I
  don't think the speed loss is worth the relatively small difference in attention correctness";
- the plain stream gate is identical for gemma and Qwen 3.5. It had never run there (the gate gives the tree's tool
  only its own directory as a library path): the CUDA runtime's libraries were linked beside the tool for the run;
- parity passes for `gemma-4-12b-3060`, its vision variant (the vision answer identical), `qwen3.5-9b-3060` and its
  vision variant (whose answer differs: the image came in smaller, the cap not yet stated there); the session-history
  gate passes for gemma and Qwen 3.5; ovis's vision answer is identical; paddle's differs in one table token, where
  the new bundle writes the header's empty span as OvisOCR2 reads it on the same page;
- 40,960 prompt tokens: gemma 42.0 -> 40.1 s, Qwen 3.5 28.4 -> 25.8 s; 128 tokens written at that depth: 32.7 ->
  36.8 and 39.3 -> 41.2 tok/s. The attention operation alone costs more with float sums (Qwen 3.5's 256/256:
  +26 % at 73,728 keys and 512 rows); the newer tree more than pays for it;
- the first vision request stays within every recorded figure.
The gates there need `OURO_CUDA_LIBS` set to the two runtime directories (the service only sets `LD_LIBRARY_PATH`).

**Not moved.** `qwen3.8-27b-cuda-tensor` still names `fork-b11372-gather`: it is the paused polish arm's config, and
the operator's word on that arm was "no intervention"; its parity and attention gate on the new bundle pass. The Mac
keeps its own default (Metal sums in float, and the 2026-12-15 build ran Inkling's attention on the CPU there). The
streaming bundles are a separate rebuild. The attention gate's record beside a bundle and the boot's refusal without
one are on branch `cuda-attention`, not merged.

**Configs.** `inkling-2-mini-26b-a3-cuda` no longer names a bundle; the two `upstream-b12902` arms of 2026-12-11
are removed with their bundle; the archive's MiMo Flash record names `moe-stream-ds41` in place of the deleted
`moe-stream`; muse's scheme and image cap as above.

**Installed (2026-12-26, with the commit above on every machine).** The rig's `~/llmvp_backends/default` points at
`plain-b13358` since about 02:10: the production muse config booted on it as a server (12 seats, health ok, a
completion, stopped). The 3060's since about 02:22: its service runs `gemma-4-12b-3060` on it and answers. Before the
3060's pointer moved, with the image caps on it: the first vision request takes 1,552 MiB for `qwen3.5-9b-3060-vl`
(1,552 recorded) and 650 for `ovis-ocr2-3060` (656) at 4,096 image tokens; the Qwen 3.5 vision answer names the same
eleven columns on both bundles, and ovis writes its image tags as on the rig. Deleted on the operator's word: on the
rig `upstream-b12902`, `upstream-b13358`, `upstream-b13358-slots` and its Debian copy, `inkling-slots`, `moe-stream`,
the older copy of `fork-b11372-gather` and the five moved-aside streaming copies of 2026-12-23; on the 3060
`upstream-b13358-slots`. Kept: `fork-b11372` on both machines, the single prior version (no fix; the 3060's copy is the
build with the rig's CPU instructions); `fork-b11372-gather` while the polish arm's config names it; the two Debian
staging copies on the rig (`fork-b11372-deb13`, `plain-b13358-deb13`).

## One streaming bundle: `moe-stream-split` at `adc0811df`, with the attention fix and a lean a request can name (2026-12-26)

Two streaming bundles served the rig until this day: `moe-stream-ds41` (the tree of the DeepSeek port, 2026-12-04, for
the models that run on the rig alone) and `moe-stream-split` (branch `split` at `bade45310`, for MiMo-V2.6-Pro with the
Mac as a member). Neither had the attention fix of "One plain bundle" above, and a streamed model is where it matters
most: windows of 114,688 to 196,608 tokens, read in micro-batches of hundreds of rows. The operator agreed
(2026-12-26) to the install with the Mac's member and to ONE streaming bundle for every streamed model on the rig.

**The tree.** Branch `split-next` at `adc0811df`: the split (`bade45310`), the attention fix for both kernels (the
matrix kernel and the tile kernel, as on the plain tree), and the runtime lean (a model's routing lean can be set on
the loaded model; `llmvp/core/routing_lean.py`). Built as a side bundle (`moe-stream-next`) and gated there with no
member, then installed as `moe-stream-split`; the Mac's member was rebuilt at the same commit (the handshake refuses
another). Every configure of a llama.cpp tree now carries `-DLLAMA_USE_PREBUILT_UI=OFF`: without it the build fetches
a web UI archive from Hugging Face (`-DLLAMA_UI_HUGGING_FACE=OFF` does not stop that).

**What moved.** `deepseek-v4.1-flash-1214`, `glm-5.3`, `glm-5.3-flash`, `inkling-2-small`, `mimo-v2.6-flash` and
`mimo-v2.6-pro` (with every config that extends it) name `moe-stream-split`; `qwen3.8-27b-cuda-tensor` names no bundle
and runs on the machine's default, which has the tensor split's gather since "One plain bundle". The Mac's configs
stay on its own `moe-stream-ds41`: Metal sums attention in float and is not asked for a record.

**Gates on the rig alone** (the side bundle, 02:14 to 04:47; the same commit as the installed one):

| gate | result |
|---|---|
| the tree's FLASH_ATTN_EXT operator tests, on the cards | pass |
| attention gate, nine configs (MiMo Pro and five of its variants, MiMo Flash, GLM-5.3, DeepSeek 1214) | PASSED; rerun on the installed bundle, which wrote its record: the worst output 0.0040 off (0.02 allowed), up to 196,608 keys |
| stream gate, MiMo Pro, MiMo Flash, GLM-5.3 | IDENTICAL to the tree's own `llama-completion` |
| stream gate, DeepSeek 1214 | DIFFERENT, as its config's note says of every bundle (accepted 2026-12-18) |
| lean `steps` (MiMo Pro, 512 tokens of prompt, 128 forced tokens an arm) | every return to lean 0 is the first exact arm bit for bit; 2.6 / 4.5 / 6.3 / 11.3 / 28.1 / 37.6 tok/s at lean 0 / 0.5 / 1 / 2 / 4 / 8; `resident` 38.7 tok/s and loads nothing |

**Gates with the member** (the installed bundle, 07:28 to 08:30):

| gate | result |
|---|---|
| the split gate: 4a (the rig alone equals the tree), short, packs, serve, variant | pass |
| the split gate, 4b (the bundle with the split switched off against a tree's tool) | failed against the OLD streaming tree, at one word ("powerful technique" for "powerful tool"): the two trees part by design, one has the attention fix. The step now compares with the tree the bundle was built from (`dev/moe_stream/split/rung4.py`, `own_bin`), and passes |
| lean `steps` on the split (the member on the 4-bit model) | bit for bit at every return to 0; 3.7 / 6.4 / 8.7 / 11.3 / 12.4 tok/s at lean 0 / 0.5 / 1 / 2 / 4; `resident` 12.2 |

The stream gate itself had the same fault as step 4b: it carried one streaming tree's path and would have compared the
new bundle with the old tree's tool. It reads the tool's place from the bundle's manifest now.

**Changing the lean inside one session** (lean `span`: MiMo Pro on the rig alone, a 10,447-token prompt, 768 measured
positions of which 347 are open, each position decoded exact and at lean 1 over an exact and over a leaned past; the
distances are median KL from the all-exact run). The floor (the exact run drawn twice) is 0.0017; a leaned token over
a leaned past stands 0.066 off.

| question | measured | by the script's rule |
|---|---|---|
| stepping back: an exact token over a leaned past | 0.059, 0.89 of the lean's own distance (0.74 to 1.02; 1.1 allowed); it gives the written tokens 0.016 nats more than the exact run does | ok |
| stepping up: a leaned token over an exact past | 0.029, 0.44 of the lean's own distance (0.33 to 0.56) | ok |
| stepping up, the written tokens | a leaned token over an exact past gives the written token 0.060 nats less than the exact run does, the lean throughout 0.023 less; the interval of the difference reaches 0.099 where 0.02 is allowed | NOT MET |
| surprises (the written token at under a hundredth of what both the exact run and the lean throughout give it) | 0 of 768, both directions | ok |
| growth along the text | the last third's distance is 1.06 times the first's | ok |

The script's rule says CANNOT SAY, on that one criterion: on this text a step up cost the written tokens more than the
lean throughout does (0.036 nats more on average, the interval wide), while its distributions stand closer to the exact
run's than the lean's own. The operator (2026-12-26): both directions are allowed "unless there is a technical reason it
won't work". None was found: a step in either direction decodes and reads its past; what one text does not settle is
the price of the first tokens after a step up. Two earlier runs of the test stopped on faults of the test (forks taken
behind a sequence's head on MiMo's 128-token sliding window, whose cache gives out-of-window cells away; a check one
position too strict), both fixed with tests.

**Through LLMVP** (the main line at `70bfa5ec`, `mimo-v2.6-pro-split-iq4xs-lean1-196k`, the member on the 4-bit
model; one session of three turns at effort 0; `model.moe_stream_lean_max: resident` in MiMo's base config is what lets
a request state a lean). A turn that asked for `lean: 0` was served at 0 ("Helium, neon, argon"), the next, which stated
none, at the config's 1 ("Krypton, xenon"), the third at `resident`. Each reply states the lean it was served at, and
`health.routingLean` shows the seat's cells by lean (the head's 1,867 at 1, then 28 at 0, 27 at 1, 45 at `resident`),
three changes, and not one expert loaded under `resident` (80,516 loads before the turn and after). What the `resident`
turn WROTE was no answer to its question (a JSON fragment about something else): the cache held what two short turns
had loaded. `resident` never loads, so it can only be as good as what is at hand; its quality is not measured, and
this one turn on a nearly cold cache says it can be nothing at all. No config serves at it unasked.

The operator, the same day, on that turn: "Resident is not a usable quality, just a way to measure the absolute max
speed of a streamed model. It should be set either temporarily for a check or on a model that is experimental in
nature. Mimo stable max should be a lean of 2, though the practical resting place is a lean of 1 and basically exact is
0.5." MiMo's `moe_stream_lean_max` is 2 since (the measured cost in perplexity: +1 to +3 % at lean 1, +7 to +9 % at 2).

A check of mine went wrong first and is worth knowing: a server started from a WORKTREE with the main checkout's
virtual environment serves the main checkout's code and config (the child process is `python api/main.py`, whose
imports resolve through the environment), so the first run of this check booted the production model with no error.
`PYTHONPATH=<worktree>/llmvp` makes the child import the worktree. It showed in passing that the production config
boots on the merged line under the attention record's refusal (12 seats, 20 s).

**Retired and deleted on the rig** (the operator, 2026-12-25: delete the retired bundles once no config names them):
`moe-stream-ds41` and `fork-b11372-gather` (both rebuild from trees that stay), and the side bundle
`moe-stream-next`. The split's bundle of 2026-12-23 (`bade45310`, moved aside as
`moe-stream-split.old-20261226_072838`) is the one prior version of the streaming bundle. The Mac keeps its own
`moe-stream-ds41`.

## The streaming bundle moves twice: the Kimi shape's tree (`c8afa8537`), then the member file (`09abb3272`) (2026-12-26 and 27)

`moe-stream-split` was rebuilt twice after "One streaming bundle" above, each time with the Mac's member rebuilt at the
same commit and the build before moved aside under a dated name.

**2026-12-26, 18:10: tree `kimi-mix` at `c8afa8537`** (on `adc0811df`): what Kimi K3.1 Pro's shape needs, tried on
MiMo first (`dev/moe_stream/kimi_shape/REHEARSAL.md`): expert slots in the host's memory beside the card slots and the
member (the tiers), a pack decoded on a card, and the prompt sweep over both cards. With every one of them off the
tree writes the text of the tree before, byte for byte. Shim 0.9.0.

**2026-12-27, 20:23: tree `kimi-member-file` at `09abb3272`** (six commits on `c8afa8537`): a split's member runs
from a MEMBER FILE that holds only its own experts, or from a whole GGUF as before, and a primary on a single copy
serves a split (`llmvp/configs/reference.yaml` M3; `llmvp.py --member-file`). The member took 9 s to rebuild.

**Gates, both installs, on the installed bundle with the member of its commit:**

| gate | `c8afa8537` (12-26, 18:14 to 19:27) | `09abb3272` (12-27, 20:28 to 21:38) |
|---|---|---|
| the tree's FLASH_ATTN_EXT operator tests, on a card | pass | pass |
| attention gate, which writes the bundle's record | PASSED, ten configs | PASSED, nine configs (GLM-5.3's weights are gone); the worst output 0.0040 off (0.02 allowed), up to 196,608 keys |
| stream gate, MiMo Pro and MiMo Flash | IDENTICAL (GLM-5.3 too) | IDENTICAL; MiMo Flash from its single copy, trunk and pack |
| stream gate, DeepSeek 1214 | DIFFERENT, as its config's note says of every bundle | the same |
| the handshake alone (`--split-check`), the member on the 4-bit model | not a step of its own that evening (the lean steps on the split need it) | passed |
| lean `steps`, the rig alone: tok/s at lean 0 / 0.5 / 1 / 2 / 4 / 8, `resident` | every return to 0 bit for bit | every return to 0 bit for bit; 2.6 / 4.3 / 6.3 / 11.3 / 28.7 / 37.9, 38.5 |
| lean `steps`, on the split: tok/s at lean 0 / 0.5 / 1 / 2 / 4, `resident` | every return to 0 bit for bit | every return to 0 bit for bit; 3.7 / 6.3 / 8.6 / 11.5 / 12.6, 12.7 |
| one session through LLMVP on the split | lean 0, the config's 1 and the cap 2 served and stated; `resident` refused above the cap | the same |
| the split gate (M7), five parts | `short`, `serve`, `variant` passed; `ab` and `packs` FAILED on the gate's own test model, not on the bundle (M7 has the account; repaired in `5fa15d97`) | all five passed, 40 minutes |

The speeds of the second install are those of "One streaming bundle" within 6 % at every lean, which is what two
loads of one build differ by (reference.yaml S11): neither tree moved what MiMo serves today.

**The member file, before its tree was installed** (2026-12-27, the CPU, no card;
`dev/moe_stream/split/member_file_rung.py` on Qwen3-30B-A3B in MXFP4, a real `split-member` over the loopback): the
placement made on the single copy is the whole GGUF's; a member on a member file writes the same bits as one on the
whole GGUF, with the set fixed and with it following (232 rows, 0 differ), and so does a primary on the single copy
with a member on a member file; the file written from the pack is the one written from the GGUF, byte for byte. Refused
by name: a primary on a trunk without its pack or with another's, a swap for an expert outside the file, a placement
that lacks the member's own expert or does not say what the file holds, a file for another placement or another model,
a file cut short, one bit changed, and a member of another commit. The tree's own `test-moe-member-file` passes on the
same files; it takes the whole model as ONE file, and a first part of a split GGUF fails it with "is not in any of
the model's files".

No member file serves yet: MiMo's member on the Mac still reads its whole GGUF. Kimi's is the first that needs one.

**On the rig's bundle drive now:** `moe-stream-split` (`09abb3272`) and `moe-stream-split.old-20261227_202318`
(`c8afa8537`, the build before). The copy of `adc0811df` was deleted once the gates had passed (the operator, 2026-12-27:
"delete the oldest bundle copy"); it rebuilds from branch `split-next`. On the Mac, beside the member's build directory: `build-split.bin.09abb3272` (a copy of what runs), `build-split.bin.c8afa8537`,
`build-split.bin.adc0811df` and two older.
