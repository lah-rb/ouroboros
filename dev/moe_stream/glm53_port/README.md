# GLM-5.3-Flash on the streaming stack (started 2026-12-06)

The operator (2026-12-06), after DeepSeek-V4.1 was dropped: "Let's start downloading GLM 5.3 Flash", then "Go ahead and start on boarding following the nvme streaming steps and the others in reference.yaml."

This is the onboarding record, in the order of `llmvp/configs/reference.yaml` (steps 1–8 and S1–S9). A step is marked DONE only where its measurement is in this file.

## Status

| step | state |
|---|---|
| 1. headers | DONE |
| 2. model card | DONE |
| 3–3d, S4. family | DONE: golden tests; extraction proved on real completions (S7) |
| S1. fit, architecture | DONE: loads, streams, precision gate, lean hook |
| S2. weights on the stripe | DONE (no pack: K-quant experts) |
| S3. bundle and stream gate | DONE: IDENTICAL |
| 4, 5, S5. strategy, config, boot | DONE: boots, hybrid profile, 48 slots at 114,688 |
| S6. slots and context | DONE: the exact arm, and the routing lean's cost and speed |
| S7. scenarios through LLMVP | DONE (grammar: empty, see below) |
| 8, S8, S9. record, tier readiness | recorded here and in `dev/llama_bindings/RESULTS.md`; no tier arm yet |

## The model

- **Release:** `zai-org/GLM-5.3-Flash`, 320B parameters, 18B active. Natively FP8; a BF16 copy is published too.
- **Architecture** (`glm5-next`; `config.json` and the GGUF header agree):
  - 45 layers plus one NextN (MTP) block, hidden 4096. The first 3 layers are dense.
  - 42 MoE layers × 288 routed experts + 1 shared expert, 8 routed per token, expert width 2048.
  - Hybrid attention: linear (KDA, recurrent) layers with full sparse MLA attention every 4th layer (11 of them), a k-pool DSA indexer (top-k 2048), hyper-connections (×4, Sinkhorn 20).
  - Vision tower (24 layers), shipped as `mmproj-F16.gguf`. Not wired yet.
  - Trained context 1,048,576.
- **Build:** unsloth `UD-Q4_K_XL`, 199.7 GB in 6 parts, sha256-verified.
  - The operator's choice: "Most of the motivation of starting with Mimo was so that we had strong confidence in the quant while tuning the infrastructure. With that complete, we are now looking for the best performing models and I think the Q4 model has a better chance of running at a speed that will allow it to be more competitive with v2.6 pro".
  - unsloth's own measurement against BF16: 92.22 % top-1 agreement, mean KLD 0.0493 (Q5 94.35 % / 0.027; Q6 95.23 % / 0.019).
  - 1,412 tensors, all standard types: experts gate / up Q4_K, down Q5_K (three down tensors Q6_K, one layer's gate / up Q5_K); dense Q8_0; norms and biases F32.

## Step 1. Headers

`python3 dev/gguf_geometry.py <any part>` (the tool now reads a split set whole: unsloth keeps every key in part 1 and every tensor in parts 2–6, and either alone read as an empty model).

| | |
|---|---|
| dense + attention | 9.16 GiB (Q8_0 8.95, F32 0.21) |
| experts | 176.82 GiB (Q4_K 106.31, Q5_K 64.97, Q6_K 5.54) |
| one slot (one expert of one layer) | 15.33 MB = 14.62 MiB |
| a token's routed experts | 8 × 42 = 336 slots, 4.9 GiB |
| average | 4.98 bits a weight |

- The tool counts 43 expert layers. The 43rd is the NextN block (`blk.45`), which the loader leaves unused without MTP.
- The KV formula does not apply (per-layer `head_count_kv`, MLA latents, recurrent state). Memory against context is measured in S6.

## Step 2. The card

Sources: <https://huggingface.co/zai-org/GLM-5.3-Flash>, <https://unsloth.ai/docs/models/glm-5.3-flash>.

| profile | temperature | top_p |
|---|---|---|
| default, "most tasks" (also the GGUF's `general.sampling` keys) | 1.0 | 0.95 |
| Terminal-Bench 2.1, NL2Repo | 1.0 | 1.0 |
| DeepSWE | 0.95 | 1.0 |

- **Chosen:** 1.0 / 1.0, the agentic shape Ouroboros runs. Rejected: the default's top_p 0.95 and DeepSWE's 0.95.
- **Floor:** `temperature_floor: 0.7`. Ouroboros scales temperature down per step to 0.07–0.42, and no profile on the card is below 0.95.
- **Thinking:** Low / High / Max, Max when unset. No off form.
- **Known issue, checked:** unsloth's llama.cpp PR for this model (#27754) was closed unmerged. Our tree carries upstream's own implementation. The PR names two flags "required for correct output", which `gate_flags.sh` measures against upstream's code (below).
- **MTP:** the NextN block gives up to 1.5× at short context in unsloth's PR. Not used here (the block's tensors are skipped at load).

## Steps 3–3d and S4. The family: `llmvp/formats/glm5.yaml`

The template is banked at `dev/glm5_chat_template.jinja`. It is not glm4's:

1. **Depth is a dial in the head.** `<|system|>Reasoning Effort: Low|High|Max` is a system block of its own, ahead of the system message's block, written on every render (alone when there is no system message).
2. **No off form.** The generation prompt is always `<|assistant|><think>`.
3. **History** writes `<think>…</think>` before every past answer, the empty pair when the caller passes no reasoning.
4. **No turn closer.** The next role token ends a turn.

- **Schema:** one new field, `system_block.reasoning_block_sep`: framing written between the effort line and the system content, only when both exist. The second `<|system|>` is a control token, so it cannot ride in the content.
- **Effort line:** Low at 10, High at 75, Max at 100; every point thinks; 0 resolves to Low. The three heads tokenize to the same length.
- **Golden tests** (`llmvp/tests/test_config.py`, glm5): byte-identical to the template at every point, with and without a system message, and for history with and without reasoning.
- **Stops:** the release ends a turn on `<|endoftext|>`, `<|user|>` or `<|observation|>`; llama.cpp's end-of-generation set holds only the first. All three are in the family's stop set (`dev/stop_token_audit.py`, which now searches the per-model config directories: it had been auditing nothing).
- **3c, multi-turn thinking:** `clear_thinking` defaults to false, so the template keeps past reasoning when it is passed back. Sessions here full-replay and the strip is inert on this profile.
- **Not yet proven:** extraction on a real completion (step 3b), at each point.

## S1. Fit, and whether the tree runs the architecture

- **It loads and streams.** `smoke.sh` (24 slots, 4k context, tensor split, production loader settings, unpacked experts): 64 greedy tokens, coherent ("…the three laws. 1. Energy is conserved. 2. Entropy increases. 3. Entropy is zero at absolute zero."). Load 14 s. Generation 4.66 tok/s fully cold, from the single drive.
- **Slot arithmetic.** Both cards hold about 47.8 GiB after the driver reserve and the desktop. Dense 9.2 GiB leaves room for roughly 50 slots a layer (42 × 14.62 MiB = 614 MiB a slot count) before the context's memory, against 8 used per token. DeepSeek ran 31 of 384 with 6 used.
- **Lean hook.** `glm5-next.cpp` now calls `build_moe_stream_hint(cur, nullptr, nullptr, il)` before `build_moe_ffn`, as `deepseek41.cpp` does (read-ahead off: hyper-connections). Source edited; the tree and the bundle are rebuilt after the precision gate.
- **Tensor split needs flash attention** ("SPLIT_MODE_TENSOR requires flash_attn to be enabled"), so flash attention off can only be measured under layer split.

### The precision gate (`gate_flags.sh`, `gate_fa.sh`)

unsloth's closed PR says TF32 off and flash attention off are "required for correct output". Measured on upstream's implementation: logits against a reference on the same 3 × 512 tokens of `text_code.txt`, all streamed at 24 slots.

| run | against | mean KLD | same top token | PPL |
|---|---|---|---|---|
| A: layer split, TF32 off, FA off, one token at a time | — | — | — | 3.8019 |
| A again | A | 0 (max 0.00005) | 100 % | 3.8019 |
| B: A with TF32 on | A | 0 | 100 % | 3.8019 |
| C: A with FA on | A | 0.0270 | 94.2 % | 3.8395 |
| E: tensor split, TF32 on, FA on, one token at a time | A | 0.0325 | 94.0 % | 3.8653 |
| D: production (tensor split, FA on, 512-token batches, wave settings) | A | 0.0315 | 93.2 % | 3.7456 |
| F1: A at 512-token batches (FA still off) | A | 0.0268 | 94.6 % | 3.7778 |
| F2: F1 with FA on | F1 | 0.0235 | 95.4 % | 3.8167 |
| F3: F2 with a BF16 cache | F1 | 0.0295 | 94.4 % | 3.8148 |

- **TF32 does nothing here.** B is bit-identical to A.
- **Flash attention is not the cause of the shift.** Changing only the batch size, with flash attention off (F1), moves the logits as far as switching flash attention on (C). Every change of arithmetic order costs about 0.025 KLD and 5–6 % of top tokens, on a model that is otherwise deterministic (A again).
- **Perplexity does not move.** The seven paths span 3.75–3.87, each within about one standard error (±1 %) of the reference.
- **Reading:** this model, at this quant, is unusually sensitive to rounding order (MiMo's and DeepSeek's prefill paths differed from their decode paths by 0.002–0.005). Neither flag is needed. The production shape stands; tensor split requires flash attention anyway.
- **Consequence for our gates:** "streamed equals resident" cannot be tested on this model (it cannot load resident), and a KLD gate between two paths will read ~0.025 here whatever is being compared. The stream gate (same path, tree against binding) is exact.

### Graph reuse under the unified cache: an upstream inconsistency, fixed in our tree

- **Symptom.** Under LLMVP the model generated at 6.4–6.7 tok/s; the tree's `llama-completion` gave 9.2 at the same prompt depth and 11.2 on a short prompt. llama.cpp's own counter showed 0 graphs reused of 199 single-token decodes under LLMVP, against all but the first in the tool.
- **Cause.** `build_attn_inp_k_impl()` (the K-only attention input MLA models use) always builds the dense mask. The reuse check, `can_reuse_attn_mask()`, takes the mask's layout from the cache, which reports the kv-rows layout whenever the cache is unified and flash attention is on (`auto_fkvr`). The two never agree, so the graph is rebuilt on every token. The tool defaults to a non-unified cache, so it never showed; LLMVP's batched profiles require the unified cache.
- **Fix** (tree commit `b1e9d6554`, in `stream_e5cd6e34b.patch`): the K-only input (`llm_graph_input_attn_k`, `llm_graph_input_mem_hybrid_k`) checks the dense mask it builds. The math is unchanged: the stream gate stays IDENTICAL.
- **Effect** (`reuse_probe.py`, `depth_probe.py`): graphs reused 21 of 22 in every arrangement (plain, forked from a pinned head, head removed), was 0. Under LLMVP at 44 slots: 7.0 → 8.1 tok/s at 1.9k depth, 6.4 → 7.1 at 6.5k.
- **Still open:** llama.cpp's own decode time under LLMVP is ~16 ms a token above the tool's at the same depth (125 against 109 ms at 4.7k). Not yet explained.
- **Reach:** any K-only (MLA) model served from a unified cache with flash attention on this upstream. DeepSeek-V4.1's LLMVP gap (8.9 against the tool's 11.3 tok/s) may have had the same cause through its own inputs; its weights are gone, so that is unverified.

## S2. Weights

- `/mnt/rockolmo2/glm-5.3-flash/UD-Q4_K_XL/`: the download (`~/tmp/glm53_download/seg_download.py`), sha256-verified.
- `/mnt/stream/glm-5.3-flash/`: the copy the config loads, verified against the same checksums.
- No pack: `llmvp.py --pack-experts` is for MXFP4. The experts stream straight from the GGUF.

## S3. Bundle and stream gate

- Bundle `moe-stream-ds41`, rebuilt from tree commit `b1e9d6554` (the lean hook, then the graph-reuse fix).
- `llmvp.py --stream-gate --model <part 1> --tree ~/build/moe_stream_ds41/llama.cpp --bundle moe-stream-ds41 --slots 24`: **IDENTICAL**, before and after the fix.

## Steps 4, 5 and S5. The config: `llmvp/configs/glm-5.3-flash/glm-5.3-flash.yaml`

- `cache_strategy: hybrid_batched` (recurrent KDA state), `swa_full: false`, tensor split, flash attention on, bundle `moe-stream-ds41`.
- **Boot verdict** (`depth_probe.py` prints the boot log):
  - `session strategy: full_replay (resident_requested=False, memory_can_shift=False, n_seq_max=2)`;
  - `turn rollback: none (batched seats)`;
  - `Pinned persona head [default] — 1875 tokens on seq 1`; one seat;
  - KV preflight OK: host 103.1 GB (the loader's RAM cache), weights and KV on the cards.
  - Memory: K cache 1,232 MiB + indexer cache 924 MiB at 114,688 cells (11 attention layers each), recurrent state 291 MiB for 2 sequences.
- **No other head is pinned on this profile**, so `default_effort` is the depth of every turn. It is 75, High: the operator, 2026-12-06, "I think our other models usually default to medium or high, so lets stick with high for this model." (The S6 rows below were measured at Max.)

## S6. Slots and context (`llmvp.py --slot-sweep --config glm-5.3-flash`)

Calibration (boot only): 307 MiB a card for each slot; about 21 MiB a card per 1k of context (8k → 114.7k adds 2,237 MiB a card).

| slots | context | card 0 / 1 after boot (MiB) | peak card 0 | prompt read | generation |
|---|---|---|---|---|---|
| 32 | 8,192 | 16,024 / 15,604 | — | — | — |
| 32 | 65,536 | 17,134 / 16,716 | — | — | — |
| 32 | 114,688 | 18,261 / 17,842 | — | — | — |
| 44 | 8,192 | 19,709 / 19,290 | — | — | — |
| 44 | 114,688 | 21,946 / 21,528 | 22,047 | 61.4 tok/s | 6.37 tok/s (before the reuse fix) |
| 49 | 114,688 | 23,480 / 23,062 | 23,580 | 62.3 | 6.69 (before the fix) |
| **48** | **114,688** | 23,175 / 22,756 | 23,234 | **62.1** | **7.32** (after the fix) |

- The measured turn is 512 generated tokens after a 4.9k-token prompt, effort 100, exact.
- 48 slots leaves 889 MiB on card 0; 49 leaves 543, too close to the desktop's ~400 MiB swing.
- Slots are not the limit: 44 → 49 bought 5 %.
- For scale: MiMo-V2.6-Pro runs 3.45 tok/s exact and 6.0 / 8.2 at lean 0.5 / 1; DeepSeek-V4.1 ran 8.9 exact.
### The routing lean: cost and speed

Measured before any lean variant gets a config (reference.yaml S6). Records: `../results/lean_quality_glm53_*`, `../results/lean_knee_glm53_latest.json`, `../results/glm53_onboarding_20261206/`.

**Cost** (`lean_quality.py`, 48 slots, one token at a time; code and prose 3 chunks, reasoning 2 chunks of `text_reasoning2.txt`, since GLM's tokenizer reads `text_reasoning.txt` as 915 tokens; pooled by `lean_knee.py --prefix glm53_`): perplexity against exact.

| lean | pooled | code | prose | reasoning | mean KLD | same top token | slot hits |
|---|---|---|---|---|---|---|---|
| exact | — | 3.865 | 11.812 | 1.271 | — | — | 57–60 % |
| 0.5 | −0.02 ± 0.56 % | +1.29 ± 1.19 | −0.05 ± 1.45 | −0.47 ± 0.71 | 0.078 | 89.7 % | 78–81 % |
| 1 | −0.07 ± 0.64 % | +2.46 ± 1.56 | +1.46 ± 1.85 | −0.92 ± 0.76 | 0.116 | 87.2 % | 87–90 % |
| 2 | +5.51 ± 0.97 % | +7.83 ± 2.02 | +11.92 ± 2.63 | +3.30 ± 1.22 | 0.208 | 82.6 % | 95–96 % |

**Speed** (`llmvp.py --slot-sweep --config glm-5.3-flash --slots 48 --ctx 114688 --effort 75 --gen-tokens 1024`; 1,024 generated tokens after a 4.9k-token prompt):

| lean | prompt read | generation | against exact | card 0 peak |
|---|---|---|---|---|
| exact | 62.4 tok/s | 8.48 tok/s | 1.00× | 23,213 MiB |
| 0.5 | 68.3 | 12.12 | 1.43× | 23,226 |
| 1 | 88.3 | 17.20 | 2.03× | 23,344 |
| 2 | 166.7 | 27.21 | 3.21× | 23,488 |

- **Lean 0.5 is free within error** on every text, for 1.43× the speed.
- **Lean 1 pools to zero, and that is the reasoning text's doing** (the smallest error). Code and prose each lean +1.5 to +2.5 %, inside their own errors. Read it as about a percent on real work, for 2.0× the speed.
- **Lean 2 costs**: +5.5 % pooled, +12 % on prose.
- **The two repetitions are identical.** This model is deterministic on a fixed path, so the second run of each text added nothing; the errors are the per-token sampling errors.
- **Against the model's floor:** a harmless change of arithmetic order moves it 0.025 KLD and 5–6 % of top tokens. Lean 0.5 moves it 0.078 and 10 %.
- **The exact arm is 8.5 tok/s at 1,024 tokens** (7.3 at 512: the slots and the RAM cache keep warming).
- **For scale:** MiMo-V2.6-Pro runs 3.45 tok/s exact, 6.0 at lean 0.5 and 8.2 at lean 1.
- **Not measured:** task accuracy in free generation at a lean, and whether leans 1 and above loop (these runs are greedy scoring passes; the sweep's text is not kept).
- **No lean variant has a config yet:** which arm runs is the operator's choice.

## S7. Scenarios through LLMVP (`llmvp.py --parity --config glm-5.3-flash --bundle moe-stream-ds41 --only ouro --no-judge`)

| scenario | at the default 96-token cap, effort Max | at `--max-tokens 1536`, effort High |
|---|---|---|
| stateless (2) | empty: the whole cap went to reasoning | both answered, coherent |
| reasoning (efforts 0 / 50 / 100) | 96 reasoning tokens, no answer | 7 reasoning tokens ("Simple factual question. Answer briefly."), then a 470-character answer; identical at the three efforts |
| grammar | empty | empty |
| session (3 turns) | turns 2 and 3 answered | all three coherent |
| snapshot, flow, rebuild | ran | coherent (snapshot by re-prefill; no flow cache on this profile) |
| concurrent (3) | equal | equal |
| counters | 0 decode failures, 0 pressure, 0 hybrid refusals | the same |

- **Extraction is proven (step 3b):** thinking and answer are both non-empty and cleanly split, on stateless and session turns.
- **The three efforts are one head.** This profile pins no other head, so a request's effort changes nothing: every turn runs at `default_effort`.
- **A small cap answers nothing.** The model has no thinking-off form and reasons first, so a completion needs room for its reasoning. At Max it reasoned through 96 tokens about a one-line question; at High it took 7.
- **Grammar: empty, and expected.** The generation prompt always opens `<think>`, so a grammar constrains the reasoning span and nothing reaches the answer. Ouroboros sends no grammars (its menus parse JSON for this reason). A caller that needs one would need a lazy grammar triggered on `</think>`, which the binding has and the backend does not use.
- **Not run:** vision (`mmproj-F16.gguf` is on disk, not wired).
