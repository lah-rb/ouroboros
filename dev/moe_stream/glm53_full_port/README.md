# GLM-5.3 (the full model) on the streaming stack (2026-12-07)

The operator (2026-12-07), after GLM-5.3-Flash was dropped: "Lets delete the weights and download GLM 5.3 (not flash)", then "Go ahead with on boarding.", and on seeing its speed: "We have come this far, let onboard and test the model. It probably won't get passed used much passed the first run, however I would like to see what it can do with Ouroboros overnight with a top_phase of structural."

This is the onboarding record, in the order of `llmvp/configs/reference.yaml` (steps 1–8 and S1–S9). A step is marked DONE only where its measurement is in this file. Flash's record is `../glm53_port/README.md`; this model is a different architecture and most of what follows is where it differs.

## Status

| step | state |
|---|---|
| 1. headers | DONE |
| 2. model card | DONE |
| 3–3d, S4. family | DONE: `glm5` unchanged, golden tests over both templates; extraction on a real completion in S7 |
| S1. fit, architecture | DONE: layer split as it came; tensor split enabled in the tree and gated |
| S2. weights on the stripe | DONE (no pack: K-quant experts) |
| S3. bundle and stream gate | DONE: IDENTICAL |
| 4, 5, S5. strategy, config, boot | DONE: the full batched profile, layer split, 8 slots at 114,688 |
| S6. slots, context, lean | DONE in part: one LLMVP point (at lean 1); the lean's cost on two texts |
| S7. scenarios through LLMVP | DONE on the lean-0.5 config (grammar empty; concurrent unequal under the lean) |
| 8, S8, S9. record, tier readiness | here; the overnight arm is in `llmvp/configs/archive/TIER_JUDGEMENTS.md` |

## The model

- **Release:** `zai-org/GLM-5.3`, 754B parameters ("256x22B" in the GGUF's size label).
- **Architecture** (`glm-dsa`; `config.json` and the GGUF header agree):
  - 78 layers plus one NextN (MTP) block, hidden 6144. The first 3 layers are dense.
  - 75 MoE layers × 256 routed experts + 1 shared expert, 8 routed per token, expert width 2048.
  - MLA attention on every layer (latent rank 512, 64 heads, 192 nope + 64 rope dimensions a head), with a DSA indexer (top-k 2,048): full on layers 0–2 and every 4th layer after, shared by the three layers that follow each.
  - No recurrent layers, no hyper-connections, no sliding window, no vision tower. Trained context 1,048,576.
- **Build:** unsloth `UD-Q4_K_XL`, 467.3 GB in 11 parts, sha256-verified. The ~4-bit rule (operator, 2026-12-06).
  - 1,809 tensors, all standard types: experts Q4_K / Q5_K (four tensors Q6_K), dense Q8_0, norms F32.
- **Indexer pattern:** the GGUF carries no `indexer.types` key, so the loader falls back to its GLM-5.2 default. That default matches `config.json`'s `indexer_types` for 5.3 on all 78 layers.

## Step 1. Headers

`python3 dev/gguf_geometry.py <any part>`

| | |
|---|---|
| dense + attention | 19.59 GiB (Q8_0 19.09, F32 0.51) |
| experts | 415.59 GiB (Q4_K 253.12, Q5_K 152.62, Q6_K 9.84) |
| one slot (one expert of one layer) | 22.94 MB = 21.87 MiB |
| a token's routed experts | 8 × 75 = 600 slots, 12.8 GiB |
| average | 4.96 bits a weight |

- The tool counts 76 expert layers. The 76th is the NextN block (`blk.78`), which the loader leaves unused.
- The tool's KV formula (178 KiB a token) does not apply. Memory against context is measured below.

## Step 2. The card

Sources: <https://huggingface.co/zai-org/GLM-5.3>, <https://huggingface.co/unsloth/GLM-5.3-GGUF>.

- **Sampling:** the same profiles as Flash. Default 1.0 / 0.95 (also the GGUF's `general.sampling` keys); the agentic benchmarks 1.0 / 1.0; DeepSWE 0.95 / 1.0. **Chosen: 1.0 / 1.0**, floor 0.7.
- **Thinking:** Low / High / Max, Max when unset, no off form. `clear_thinking` defaults to false.
- **Stops:** `generation_config.json` lists three end tokens (154820, 154827, 154829), as Flash.
- unsloth's card names no llama.cpp flags for this model.

## Steps 3–3d and S4. The family

- The template (banked: `dev/glm_dsa_chat_template.jinja`) differs from Flash's only where a message carries media: no image / video / audio markers, a `<reminder>` line instead. Tool-call arguments gain a mapping guard. Text renders the same.
- **Family `glm5`, unchanged.** The golden tests (`llmvp/tests/test_config.py`) now run against both templates and pass byte for byte: every effort point, with and without a system message, history with and without reasoning.

## S1. Fit, and how the tree runs the architecture

### Tensor split was refused, and is now enabled

Upstream lists `glm-dsa` among the architectures `-sm tensor` is "not implemented" for (since the feature's first commit, no reason given). Under layer split the model loaded, streamed and wrote coherent text at once.

Tree commit `5616842ae` enables tensor split, in three parts:

1. `glm-dsa` comes off the refuse list (`llama-arch.cpp`).
2. It takes glm5-next's MLA split rules (`llama-model.cpp`): its attention tensors have the same names and layouts. `attn_q_b` splits on axis 1, `attn_k_b` and `attn_v_b` on axis 2, the latent cache stays mirrored, the shared experts split, and each card holds whole heads (the granularity rule: without it `attn_output` landed whole on one card and the graph aborted).
3. **One change to the graph** (`glm-dsa.cpp`). With 1 and 2 alone the model ran and wrote garbage.
   - Found with `llama-eval-callback`, per-node sums in both modes: the first node that differed was `q_pe-0`, the rope part of the queries.
   - Cause: `q` is split by heads, and the nope / rope parts were strided views of the flat `q`. `ggml-backend-meta` keeps a view's offset as it is only when it lies inside one unit of the *source's* split axis, and scales any other by the device's share. The rope view starts at `qk_nope` inside every head, so its offset was halved and it read the wrong columns. The nope view (offset 0) was right.
   - Fix: `q = ggml_cont(ggml_reshape_3d(q, head_k, n_head, n_tokens))` before the views, so the heads are an axis of a tensor of its own. Glm5-next never met this: its MLA has no rope part and uses a plain reshape.

### The split gate (`gate_split.sh`)

Logits against layer split one token at a time, 12 slots, all streamed. Code text, 2 × 512 tokens; the last pair is one 4,096-token chunk of prose, so the indexer's top-k actually selects.

| run | against | mean KLD | same top token | PPL ratio |
|---|---|---|---|---|
| A: layer split, 1 token at a time | — | — | — | PPL 3.4931 |
| F: layer split, 512-token batches (**the floor**) | A | 0.0129 | 94.1 % | 0.990 ± 0.009 |
| E: tensor split, 1 token at a time | A | 0.0126 | 94.7 % | 0.997 ± 0.008 |
| D: tensor split, 512-token batches | A | 0.0130 | 95.1 % | 0.989 ± 0.008 |
| L: layer split, one 4,096-token chunk | — | — | — | PPL 4.4880 |
| L2: L at 256-token batches (**its floor**) | L | 0.0175 | 94.3 % | 1.002 ± 0.005 |
| T: tensor split, the same chunk | L | 0.0156 | 94.1 % | 1.007 ± 0.005 |

- **Tensor split is at the floor in every row.** It moves the logits no more than a change of micro-batch size does.
- The floor itself is about half Flash's (0.025).

### The stream hint and the expert predictor

`glm-dsa.cpp` now calls `build_moe_stream_hint` in the full read-ahead form (the next layer's norm and router on this layer's `ffn_inp`, as `mimo2`): plain pre-norm residual blocks, so the guess is valid here where it was not on Flash.

Measured (tensor split, 8 slots, the loader's exit statistics over 128 exact tokens):

| | predictor off | predictor on (`PREFETCH=2`, `HINT_ONECOPY`, `HINT_TOPK`) |
|---|---|---|
| guesses read / used | — | 18,848 / 10,766 (57 %) |
| uploads issued ahead, asked for by their layer | — | 9,179 / 6,151 (67 %) |
| RAM-cache hits, of loads | 48 % | 66 % |
| read per load | 1.41 ms | 0.84 ms |
| upload per load | 3.51 ms | 3.59 ms |
| slot hit rate | 30.4 % | 29.3 % |
| generation, 192 tokens | 2.07 tok/s | 2.08 tok/s (lean 1: 3.91 → 3.47) |

- **Its guesses are decent and it buys nothing.** The read is not the bottleneck: the upload to the cards is, and it does not move. About 83 % of a token's time is stalled on uploads.
- With 8 slots for 8 routed experts there is no spare slot on the cards to hold a guess. **Off in the config.**
- The text is identical with it on, as it must be.

### Graph reuse under the unified cache: the same fault as Flash's, on this model's input

- `llm_graph_input_attn_k_dsa::can_reuse_impl` checked its masks with `can_reuse_attn_mask()`, which takes the layout from the cache; `build_attn_inp_k_dsa_impl()` always builds the dense masks. Under a unified cache with flash attention the two never agree.
- `../glm53_port/reuse_probe.py` (now takes `PROBE_CONFIG` / `PROBE_SLOTS`): **0 graphs reused of 22**, in every arrangement.
- Fix, tree commit `6c8135327`: check the dense masks, as `b1e9d6554` did for the plain K-only input. **21 of 22.**
- It bought about 6 ms a token here. The uploads dominate.

## S2. Weights

- `/mnt/rockolmo2/glm-5.3/UD-Q4_K_XL/`: the download (`~/tmp/glm53full_download/seg_download.py`), sha256-verified.
- `/mnt/stream/glm-5.3/`: the copy the config loads, verified against the same checksums. The stripe has 41 GiB left beside MiMo's.
- No pack: the experts stream straight from the GGUF.

## S3. Bundle and stream gate

- Tree `~/build/moe_stream_ds41/llama.cpp` at `6c8135327`; `../ds41_port/stream_e5cd6e34b.patch` regenerated from it (33 files).
- Bundle `moe-stream-ds41` rebuilt. `llmvp.py --stream-gate --model <part 1> --tree … --bundle moe-stream-ds41 --slots 8`: **IDENTICAL**, before and after the reuse fix. (The gate runs tensor split.)

## Memory, and why the config is layer split

Tree's own tool, both cards' peak:

| | per slot, a card | per 1k of context, a card | at 8 slots |
|---|---|---|---|
| layer split | ~807 MiB | 51.4 MiB | holds 114,688 |
| tensor split | ~821 MiB | 91.7 MiB | holds ~55k (10 slots: ~38k) |

- The MLA latent cache has one head. Under tensor split it is mirrored on both cards, so context costs nearly double there. (Flash had 11 attention layers; this model has 78.)
- 8 slots is the minimum: a token uses 8 experts a layer.

Speed, tree's tool, 192 tokens after a short prompt:

| | exact | lean 0.5 | lean 1 |
|---|---|---|---|
| layer split, 8 slots | 1.12 tok/s | 1.51 | 2.14 (1.82 with the predictor) |
| tensor split, 8 slots | 2.07 | 2.88 | 3.91 |
| tensor split, 10 slots | 2.18 | — | 4.87 |

- Prompt reading, layer split, 8 slots: 13.2 tok/s (4,183 tokens).
- For scale: MiMo-V2.6-Pro runs 3.45 tok/s exact and 8.2 at lean 1, with 12 slots at 112k.
- **The config is layer split**, for the context: a build turn the size of Flash's largest (58k tokens) does not fit tensor split's ~50k.

## Steps 4, 5 and S5. The config: `llmvp/configs/glm-5.3/glm-5.3.yaml`

- **`cache_strategy: batched`, the full profile.** The loader refuses the restricted profile Flash ran on ("neither hybrid/recurrent nor a sliding-window model … the full profile serves it"). Sessions keep their cache between turns.
- `swa_full: true`: the batched validator requires it stated. It costs nothing here (no sliding-window layers).
- Layer split, 8 slots, `n_ctx` 114,688, `default_effort` 75, its own `tokens_bin` (the head cache is judged stale by file times only).
- **Boot under LLMVP at 8 slots / 114,688:** 23,438 / 22,838 MiB after boot, 685 MiB free on card 0. Boot takes about 2.5 min.
- `glm-5.3-lean05.yaml`: `extends` + `moe_stream_lean: 0.5` (why 0.5: the lean's cost, below).

## S6. One point through LLMVP (`llmvp.py --slot-sweep --config glm-5.3 --slots 8 --ctx 114688 --lean 1 --effort 75 --gen-tokens 256`)

| slots | context | lean | prompt read | generation | card 0 peak |
|---|---|---|---|---|---|
| 8 | 114,688 | 1 | 17.5 tok/s (4,860 tokens) | 1.73 tok/s (256 tokens) | 23,444 MiB |

- Measured before the graph-reuse fix.
- The sweep tool printed a stale record when its worker died before writing (a config validation error read as an older boot error, twice). It now removes the old record first.

### The routing lean's cost

Measured before the lean variant got its config (reference.yaml S6), reduced for time: two texts, two leans, one repetition. `lean_quality.py --model <part 1> --slots 8 --bin-dir <tree>/build/bin --chunks 2 --leans 0.5,1` (tensor split, one token at a time, the second half of each 512-token chunk scored). Records: `../results/lean_quality_glm53full_{code,prose}_*`.

| lean | code: perplexity against exact | prose | mean KLD (code / prose) | same top token | slot hits |
|---|---|---|---|---|---|
| exact | 3.484 | 10.276 | — | — | 21–24 % |
| 0.5 | +1.1 ± 1.4 % | +2.8 ± 2.2 % | 0.039 / 0.064 | 92.4 % / 88.6 % | 42–44 % |
| 1 | +5.4 ± 2.2 % | +3.7 ± 2.6 % | 0.075 / 0.108 | 91.8 % / 83.1 % | 55–56 % |

- **Lean 0.5 costs about 2 %**, each text within two of its own errors of zero.
- **Lean 1 costs about 4–5 %.** That is where Flash's lean 2 was (+5.5 %), and three times MiMo's lean 1 (+1.6 %).
- Why it costs more here: 8 slots for 8 routed experts. The lean can only favour the 8 experts the last tokens left in a layer's slots; with a real cache (Flash: 48 slots, MiMo: 12) it has more to choose from at less distortion.
- The exact hit rate in these runs (21–24 %) is the measure of how little the 8 slots hold.
- **The overnight arm runs lean 0.5** (`glm-5.3-lean05.yaml`). A lean-1 config was written first and removed when this came in.
- Not measured: the reasoning text, a second repetition, lean 2.

## S7. Scenarios through LLMVP

`llmvp.py --parity --config glm-5.3-lean05 --bundle moe-stream-ds41 --only ouro --no-judge --max-tokens 700` (27 min; record `~/tmp/llama_bindings/m3_glm-5.3-lean05_20261207_183414/ouro.json`). Run on the lean-0.5 config, the one the arm uses.

| scenario | result |
|---|---|
| stateless (2) | both answered, coherent |
| reasoning (efforts 0 / 50 / 100) | 26 / 26 / 30 reasoning tokens, then a 430–540 character answer each |
| grammar | empty, as on Flash (the generation prompt opens `<think>`) |
| session (3 turns) | coherent across turns ("Helium, neon, and argon." → "Helium, with atomic number 2." → a sentence using it) |
| snapshot (2 turns) | coherent; resident, purged |
| flow (2), rebuild | coherent; rebuild ok, the answer after it matches the first |
| concurrent (3) | **not equal** |
| counters | 0 decode failures, 0 pressure events, memory profile `full`, health ok |

- **Extraction is proven (step 3b):** thinking and answer are both non-empty and split at `</think>`, on stateless and session turns.
- **The full cache profile works on this architecture**: resident sessions, the snapshot band, the rebuild. This was its first run on `glm-dsa`.
- **The three efforts are one head.** `reasoning_head_swap` is not set, so every turn runs at `default_effort` (High), as on Flash.
- **Concurrent streams differ, and the lean is why:** a lean's routing depends on which experts are loaded, and three streams share 8 slots. Not checked on the exact config. The config serves one request at a time.
- **Not run:** the exact config; vision (the model has none).

## Not done

- `llmvp.py --parity` on the exact config.
- Exact and lean 0.5 points through LLMVP; a slot / context sweep (there is one slot count that fits).
- The lean's cost on the reasoning text, and a second repetition.
- Tensor split through LLMVP (a second config at ~50k context would be `split_mode: tensor`, 8 slots).
