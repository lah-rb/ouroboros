# Inkling 2 Small on the streaming tree (2026-12-17)

The operator (2026-12-17): "I think inkling 2 small would be worth testing. It has a similar intelligence index as GLM 5.3, but with fewer actives and an arcitecture that seems very fast on this hardware if mini is any indication. It is an nvme streaming class model, but I am hoping it picks up more of Mimo v2.6 flashes speed, with verbosity similar to Mimo v2.6 pro."

This is the record of the port and the first measurements, on the rig (two RTX 3090s, 24 GiB each). The procedure is `llmvp/configs/reference.yaml` S1–S9. The config is `llmvp/configs/inkling-2-small/inkling-2-small.yaml`.

## Where it stands

- The model loads, streams and generates coherent text. Decode is exact: on Small itself the text does not depend on the slot count, and on the Mini's NVFP4 build streamed logits equal resident logits.
- Speed is MiMo-V2.6-Pro's class, a little above it, and about 2.7× GLM-5.3's under the same split. It is not Flash's.
- Serving point: 17 slots at a 114,688 context, prompt read 26 tok/s, generation 2.5 tok/s exact and 3.4 at lean 0.5.
- Its tier arm ran lean 1, which costs about +1.8 % perplexity: 4.98 tok/s generating and 35.7 reading over the arm.
- **Dropped 2026-12-18, weights deleted** (S8, the end). Tier 1, provisional, from one stopped arm. The tree's NVFP4 support, the gate on the Mini's NVFP4 build and the configs stay.

## S1. What the headers say

Read over HTTP ranges before anything was downloaded (`~/tmp/inkling2_small_check/`).

- `general.architecture = inkling2`. The Mini is `inkling2_loop`, a different builder.
- 593.7 B parameters, 1,172 tensors. 48 layers, 384 experts a layer, 8 used. Hidden 4,608, expert width 2,304, gate and up fused in one tensor.
- Attention: 40 sliding-window layers (window 1,024) and 8 full ones, 8 key/value heads of 128. A short-convolution state makes the memory a hybrid (recurrent state beside the attention cache).
- The maker ships the experts of 40 layers in NVFP4 and of 8 layers in FP8. unsloth's UD-Q4_K_XL passes the NVFP4 through (GGML type 40, 4.5 bits a weight, a per-expert F32 `.scale` beside each weight) and stores layers 40–47 as Q5_K (gate/up) and Q6_K (down). Dense tensors are Q8_0.

| | Inkling 2 Small | MiMo-V2.6-Flash | MiMo-V2.6-Pro | GLM-5.3 |
|---|---|---|---|---|
| build on disk | 354 GB | 161 GB | 554 GB | 467 GB |
| always resident | 7.4 GB | ~6.5 GB | 22.9 GB | 19.6 GiB |
| MoE layers × experts, used | 48 × 384, 8 | 47 × 256, 8 | 69 × 384, 8 | 75 × 256, 8 |
| one slot (an expert in every layer) | 861 MiB | ~600 MiB | 1,320 MiB (packed to 0.906 of that on the cards) | 1.66 GiB |
| expert bytes a token touches | 7.2 GB | 5.0 GB | 11.1 GB | 13.8 GB |

- Cache: 196,608 bytes a token with full-size sliding-window caches (48 layers × 4 KiB), which is 21 GiB at 114,688.

## S2. Weights

- `unsloth/Inkling-2-Small-GGUF`, `UD-Q4_K_XL`, 9 parts, 354.2 GB, every part sha256-verified (`~/tmp/inkling2_small_download/seg_download.py`, 53 minutes, no token sent).
- Downloaded to `/mnt/rockolmo2/inkling-2-small/UD-Q4_K_XL/` (one drive). Since 11:14 also on the stripe, `/mnt/stream/inkling-2-small/`, every part verified there. GLM-5.3's stripe copy made the room (the operator: "Remove the GLM stripe copy"; its original stays on `/mnt/rockolmo2` and its config points there now).
- The first speeds below are from the one drive; the stripe's are marked.
- No pack: the packer is for MXFP4.
- **Deleted 2026-12-18**, both copies, on the operator's word (S8). The Mini's NVFP4 build that the gate reads stays at `/mnt/rockolmo2/inkling-2-mini/`.

## S3. The tree: two changes

Tree `~/build/moe_stream_ds41/llama.cpp`, branch `ds41-stream`. The patch record `../ds41_port/stream_e5cd6e34b.patch` is regenerated (34 files).

1. **`5845af244`, a per-slot scale** (`apply_slot_scale.py`). The expert matmul reads a weight's scale with its ids, and streaming remaps those ids to slots, so the tree aborted on any streamed weight that had a scale. Its loader also never created the scale of a streamed weight, and its buffer-type probe built the matmul without one. Now each such weight has a `{n_slots}` scale tensor in the slot cache's buffer. The per-expert values are read once when the files are opened, and a worker writes the expert's value into the slot after the slab and before the slot is marked resident. A model without scaled experts allocates nothing.
   - Same commit, for the gate model only: a layer that computes with another layer's weights (the looped Mini's later passes) now finds its streaming state by the weight tensor. Before, it found none and ran unstreamed on the slot tensors.
2. **`da28b2a61`, the loader's hook in `inkling2.cpp`** (`apply_lean_hook.py`). Without the call a routing lean set in a config did nothing. Not added for the looped variant.

### The gate (`gate.sh`)

Inkling 2 Mini, unsloth UD-Q4_K_XL (17.6 GB; NVFP4 experts with scales in 20 of 24 layers), streamed against resident logits on 1,536 tokens, layer split.

| run | slots | result |
|---|---|---|
| prefill `-ub 512`, plain | 32 | exact (KLD 0, 100 % same top token) |
| `-ub 4`, plain and production environment | 32 | exact |
| decode `-ub 1`, plain and production environment | 16 | exact |
| prefill `-ub 512`, production environment | 32 | KLD 0.0041, 97.9 % |

- The last row is WAVE_SUMK's order of addition, the same residual `../ds41_port/README.md` records on gpt-oss (0.0019–0.0048).
- The gate sees the scale: with the worker's write removed, perplexity is 1,558,375 against 2.49.
- The scales differ by expert (5.7e-5 to 2.5e-4 in one tensor), so a slot keeping a previous expert's value would fail too.
- MiMo-V2.6-Pro is unchanged: the patched tree against its logits of 2026-12-10, production environment, KLD 0.000000, 100 % same top token (`~/tmp/inkling2_small_check/mimo_regress_20261217/`).
- Bundle `moe-stream-ds41` rebuilt. `llmvp.py --stream-gate`: IDENTICAL on MiMo and on Small (`--split layer --slots 24`).

### Small itself

No resident reference exists for a 354 GB model. With one token a pass the text is identical at 16, 24 and 40 slots (128 tokens; `~/tmp/inkling2_small_check/selfcheck_20261217/`), so it does not depend on which experts were evicted and reloaded.

## S4. Family

`inkling`, unchanged. This GGUF's template is 27,995 characters against the Mini's banked 6,868, but both render identically on 27 cases (three conversations, nine effort settings).

## S6. First speeds

Tree's `llama-completion`, 192 greedy tokens after a short prompt, context 4,096, layer split, every arm a fresh process (`~/tmp/inkling2_small_check/sweep_20261217_a/`).

| slots | exact tok/s | the cards hold the expert asked for |
|---|---|---|
| 16 | 2.88 | 51 % |
| 20 | 3.07 | 56 % |
| 24 | 3.30 | 59 % |
| 32 | 3.72 | 65 % |
| 40 | 4.01 | 69 % |

| 24 slots | tok/s | against exact |
|---|---|---|
| read-ahead on | 3.49 | 1.06×, text identical |
| lean 0.5 | 5.15 | 1.56× |
| lean 1 | 7.49 | 2.27× |

- **The one PCIe link is the wall.** At 16 slots a token loads about 190 expert slabs, 3.5 GB, in 347 ms: 10 GB/s on a link that carries 11–12. Upstream refuses tensor split for the Inkling architectures, so a layer's experts go to one card.
- The routing is concentrated: 16 slots are 4 % of a layer's experts and serve 51 % of the asks.
- The exact arms' texts part at one near-tie after 99 characters, by slot count. That is the prefill's wave sums again (the prompt is read in one micro-batch); the one-token-a-pass check above is identical.
- A lean's cost is not measured for this model. It is per model (`reference.yaml` S6).

From the stripe, same tool and settings, 24 slots (`~/tmp/inkling2_small_check/interleave_20261217_a/`, the `C_` arms):

| 24 slots | one drive | stripe |
|---|---|---|
| exact | 3.30 | 3.66 |
| read-ahead on | 3.49 | 3.74 |
| lean 0.5 | 5.15 | 5.49 |
| lean 1 | 7.49 | 8.04 |

- A slab's read fell from 2.2 ms to 0.5 ms; its upload (5.4 ms) is what remains.

### Under LLMVP

`llmvp.py --slot-sweep`, the real backend, one fresh process a point.

- Memory: 16 slots at 32,768 boot at 14,993 / 15,768 MiB and 20 slots at 16,681 / 17,494, so a slot is 422 + 431.5 MiB. Context is 93.75 MiB per 1k a card.
- The serving point, effort 75, a 5,377-token prompt and 512 generated tokens:

| 114,688 context | slots | boot | prompt read | generation |
|---|---|---|---|---|
| one drive, exact | 16 | 673 s | 15.8 tok/s | 2.21 tok/s |
| stripe, exact | 17 | 414 s | 26.4 tok/s | 2.48 tok/s |
| stripe, lean 0.5 | 17 | 396 s | 27.5 tok/s | 3.37 tok/s |

- 17 slots leave 845 MiB on card 0, which also carries the desktop. That is the most that fit.
- **The stripe matters most to the prompt read.** A 512-token micro-batch sweeps most of a layer's experts, so the read is hundreds of gigabytes of slabs for a few thousand tokens.
- **Reading in 2,048-token micro-batches does not fit.** MiMo-V2.6-Pro read three times faster that way (`../README.md`, step 46). Here the compute buffer is 3.7 GiB a card at 2,048, and the context was not created beside 15 slots. It would cost about six slots.

### What a lean costs

`lean_quality.py --split layer` (a new option), 17 slots, two 512-token chunks a text, one token a pass, each lean against this model's own exact logits, one pass (`results/lean_quality_i2small_{code,prose}_20261217_*`).

| lean | code | prose | same top token, code / prose | time against exact |
|---|---|---|---|---|
| 0.5 | +0.9 ± 0.7 % | +1.3 ± 1.5 % | 97.5 / 93.7 % | 0.75 |
| 1 | +1.4 ± 0.9 % | +3.3 ± 1.9 % | 96.9 / 90.2 % | 0.58 |

- Pooled by inverse variance, lean 1 costs +1.8 % and lean 0.5 +1.0 %. MiMo-V2.6-Pro's lean 1 costs +1.6 % and Flash's +2.0 %; GLM-5.3's +5 % was refused.
- The reasoning text was not run: the cards were needed for the scenario check and the arm.
- The tier arm runs lean 1 (`inkling-2-small-lean1`).

## S7. Scenarios through LLMVP

`llmvp.py --parity --config inkling-2-small-lean1 --bundle moe-stream-ds41 --only --no-judge --max-tokens 700` (`~/tmp/inkling2_small_check/parity_20261217/`, 30 minutes, boot 360 s).

- Stateless answers, a three-turn session, the rollback scenario (the runaway guard drops the turn and the seat is restored), snapshot, flow, the needle and the rebuild: all coherent.
- The level follows the request: 0, 133 and 257 reasoning tokens at efforts 0, 50 and 100.
- No decode failure, no cache pressure; 15 turn checkpoints captured and 15 restored.
- A grammar-constrained answer is empty, as on MiMo and GLM-5.3. Concurrent requests do not match each other, as expected under a lean (the config serves one at a time).

## S8. The tier arm

Settings and the expectations registered before launch: `llmvp/configs/archive/TIER_JUDGEMENTS.md` (2026-12-17, PLACEMENT ARM). Command: `tier run --models inkling-2-small-lean1 --contemplator-wall 16h`.

- **The arm's first 308 minutes (13:12, `~/ouroboros-runs/tier_20261217-131221`) are discarded: a framework fault.** The model's design answer was valid JSON with seven modules. The agent's parser gave the fenced answer to its repair library, which split one long string, and two modules were stored. The build turn was asked for two files and four more that the model wrote were skipped. Stopped at 308 minutes; fixed in `f4ae851a` with a regression test on this arm's own answer. Its workspace is kept as `tier_work/inkling-2-small-lean1.arm1_20261217_parserfault`.
- What those minutes did show: the design turn (25,039 tokens) and the build turn (34,974 tokens) both closed on their own at about 5.4 tok/s, with no degeneration event.
- **Rewound and resumed** on the operator's word, not rerun: the workspace and mission state rolled back to the arm's last clean history commit (`51798e8d00`, cycle 0, before the design was parsed), then `tier extend --run tier_20261217-131221 --arm inkling-2-small-lean1`. The batch's elapsed time carries the 308 discarded minutes.
- **The resumed arm.** The design was stored whole (7 modules, 12 interfaces, 18 state shapes). The build turn wrote all 8 files in one generation of 43,497 tokens. `combat.py` failed the type gate and was repaired in cycle 3.
- **Stopped by the operator at 12-18 08:05**, cycle 18 of 30, 799 minutes of the arm's own time: goals 22 of 40 (structural 8/8, functional 14/32), 174,246 generated tokens at 4.98 tok/s, prompts read at 35.7 tok/s, no degeneration event.
- **The smoke** (`dev/blind_panel/records/smoke_20261218_inkling2_small_pause.md`): the game runs and cannot be won. The cycle-3 repair replaced the monster's current health with its maximum in the damage line, so no monster loses health; the build turn's own line wins the game.
- **Flight 13, against the FRONTIER: lost**, Delivery 1–3, Character 2–4, not close.
- **Flight 14, against the GUARDIAN: won**, Delivery 4–0, Character 6–0. Tier 1 by the rubric's §8, provisional by §9 (one artifact).
- **Dropped** (the operator, 2026-12-18): "That is probably too many misses to justify running its size and speed, so we can judge it against the guardian then delete the weights in favor of testing something else." Both copies of the weights were deleted after flight 14 was recorded. The paused batch and its workspaces are kept as they stand.

## What LLMVP requires of it

- **Full-size attention caches.** For a model with recurrent state on a windowed cache the backend refuses both the level head swap and turn checkpoints (`_refuse_a_head_swap_this_cache_cannot_take`, `_refuse_spares_on_a_windowed_hybrid`). So the cache is 196,608 bytes a token, and that bounds the slots at a given context.
- **A slow boot.** With the level head swap the 2,054-token persona head is read once per effort point.

## Tensor split: a preliminary look

The operator (2026-12-17): "lets do a preliminary investigation on the tensor split." Scratch worktree `~/build/ouro_trees/inkling-tensor` (branch `inkling-tensor-split`, edits uncommitted): both Inkling architectures off upstream's refuse list, nothing else. Records in `~/tmp/inkling2_small_check/tensor_20261217_{a,b}/`.

It aborts at context creation, and what stands in the way is this:

1. **The short-convolution state has no split rule, and cannot have a simple one.** Each layer keeps one state tensor (`cache_r_l<n>`) holding four histories side by side: K's and V's, and the two residual-stream convolutions' (after attention, after the expert block). K and V must be split by head, as the attention cache is. Mirroring that cache instead would cost its 21 GiB on each card. The residual-stream convolutions run on mirrored activations. The two-card backend gives a tensor one split state. The fix is to move the residual histories into the memory's second per-layer tensor, which Inkling does not use: a change to the builder and to the state's size.
2. **Eight Inkling-only weights are per head and have no rules:** `attn_rel`, `attn_rel_clip`, `attn_q_clip`, `attn_sink_proj`, the K and V conv weights and their projections. Without a rule a weight is mirrored, and the backend only combines a mirrored operand with a split one where the mirrored one has size 1 along the split.
3. **The relative-position bias** goes into flash attention as an extra per-head source, which the backend's attention rule does not check. Whether it is sliced correctly is only known by running.
4. **The test model.** The only Inkling that fits resident is the Mini, the looped variant. Its later cache slots have no weights of their own for the rule lookup. A six-line mapping gets past that, valid for two equal cards. Small has no resident reference; tensor against layer split on Small, streamed, is the last check.

My estimate: two to four days, with a real chance of a wall. The return would be both links: GLM-5.3 gained 1.85×. Unlike GLM-5.3 the cache would be split by head, not mirrored, so the context should not shrink.

### Alternating layers between the cards: no gain

A cheaper idea of mine, tried the same day (scratch switch `LLAMA_LAYER_INTERLEAVE=1` in that worktree): with the next layer on the other card, the read-ahead's upload of its guessed experts has a link of its own. From the stripe, 24 slots (`~/tmp/inkling2_small_check/interleave_20261217_{a,b}/`):

| | contiguous | alternated |
|---|---|---|
| exact | 3.66 | 3.62 |
| read-ahead, 1 guess a layer | 3.74 | 3.43 |
| read-ahead, 4 guesses | 2.85 | 2.71 |
| read-ahead, 8 guesses | 2.69 | 2.57 |
| lean 0.5 | 5.49 | 4.86 |
| lean 1 | 8.04 | 7.02 |

- Every exact arm's text is identical.
- A layer's own misses still go up its own link after its routing is known. More guesses cost more than they save: 44 % are wrong, and each takes a slot and a worker. The card-to-card hop every layer costs about 5 %.

## Open

Closed with the drop. For the record:

- Lean 1's speed at the serving point was never measured by the sweep; over the arm it was 4.98 tok/s generating.
- The lean's cost on the reasoning text was not measured.
- Tensor split for the Inkling architectures stays unported (the look above; scratch worktree `~/build/ouro_trees/inkling-tensor`).
