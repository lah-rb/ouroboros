# The three-tier shape rehearsed on MiMo-V2.6-Pro (registered 2026-12-26, before any run; re-registered the same day, still before any run)

The question: does a model run usefully, and still say the same things, when its routed experts live in three places at once (a few card
slots, a store in this machine's memory that follows the text, the Mac's member) and most of them only on the drive? The target is Kimi K3.1
Pro, which is not downloaded. MiMo runs here in its proportions. `rehearsal_cards.py` runs what is below, and judges it by the table in
"Expectations": it reads that table from this file, so the two cannot differ. `replay.py` is the arithmetic.

## The shape

From the two models' headers:

| | Kimi K3.1 Pro | MiMo-V2.6-Pro | the rehearsal |
|---|---|---|---|
| expert layers | 92 (of 93) | 69 (of 70) | |
| experts a layer, used a token | 896, 16 | **384**, 8 (the brief said 256; the header, and the split's record of 26,496 in all, say 384) | |
| one expert | 17,547,264 bytes | 20,054,016 bytes | |
| card slots a layer | 3 to 5 (114,688 tokens, a 4-bit always-on part) = 0.3 to 0.6 % of the experts, 0.19 to 0.31 of the used | | **2** = 0.5 %, 0.25 of the used |
| host slots a layer | 63 (96 GiB) = 7.1 % | | **27** = 7.0 %, 34.8 GiB |
| the member's experts a layer | 59 (89 GiB) = 6.6 % | | **25** on average = 6.5 %, 32.2 GiB, 1,725 in all |
| in reach together | 14.1 %, 7.9 times what a token uses | | 14.1 %, 6.75 times |
| a token's expert bytes | 25.8 GB | 11.1 GB | |

- **The member's placement is a new, smaller file:** `llmvp/split_placements/mimo-v2.6-pro-rl-iq4xs-im.517000d07a77.32g.json`, ranked by the
  served one's rule on the same fifteen texts, on the misses that are left behind 29 slots (`replay.py place`). The Mac's member must be started again
  with it. No text measured here was ranked on.
- **Prompts are swept through a pool of 8 slots on each card,** which its layers share (0.16 GB; 0.14 GB for Kimi), over both cards' links. On MiMo a pool of 2 read as fast as one of 8.
- **The drive is read in chunks of 512 KiB,** a third faster than the served configs' 128 with a pack. `chunk128` prices the difference.
- **The window is 114,688 tokens,** Kimi's own working window and MiMo's served one.
- **The loader's RAM cache is 3 GB,** the read-ahead's pool and nothing more. A 96 GiB cache would hide the drive, which is what the shape stands on.
  Reads are O_DIRECT, so the page cache does not hide it either.
- **The cards are split by LAYERS,** as Kimi's must be (its architecture is refused tensor split), and `WAVE_SUMK` and `WAVE_DEFER` are off.
- **The always-on part is the 4-bit one** (`iq4xs-im`), as Kimi's would be.
- **The member's set is fixed** in every arm of the first window, so that exact arms repeat bit for bit. The host store follows the text by itself.

**What the proportions cannot mimic:**
- **How concentrated the routing is.** MiMo's hottest experts take a known share of the uses; nobody has logged Kimi's routing. Every miss rate here is
  MiMo's. This is the largest unknown and no rehearsal removes it.
- **A layer's width of choice.** 8 draws from 384 against 16 from 896: a Kimi layer has twice the chances to miss, so a layer that waits for no read is much rarer.
- **Card room.** MiMo's always-on part leaves the cards mostly empty here. That Kimi's fits beside its prompt slots and buffers is arithmetic, not shown by this.
- **The depth and the arithmetic:** 69 expert layers against 92; SiLU against `situ`, whose tanh and sigmoid are scalar loops on the CPU; experts at the
  model's width against a latent of 3,584.
- **Recurrent state.** Kimi's KDA layers cannot take a token back; nothing here tests that.

## The loads and their arms

One card window, four loads, each its own process: about 88 minutes, 149 at most. A process writes its readings to disk and ends; the analysis starts when no model is in memory.

| load | what it is | settings |
|---|---|---|
| `today` | the served shape, and THE REFERENCE: 24 minutes, 40 at most | tensor split, 19 card slots, the 96 GiB RAM cache, the 96 GiB member, micro-batches of 512 |
| `tiers` | the new shape: 45, 75 | the table above; the context takes micro-batches up to 4,096 |
| `chunk128` | `tiers` with the drive read in chunks of 128 KiB: 13, 22 | exact, lean 1 and the first pair of 4,096-token prompts, on code2 and prose2 |
| `onecard` | `tiers` with a prompt swept over its layer's own card alone: 6, 12 | prompts of 4,096 and 2,048 |
| `cards` (not in the window unless named: 23, 38) | the same store on a LAYER split, no member: what the layer split does by itself | 17 card slots, the 96 GiB RAM cache |

`cards` was in the first plan and is out of it: the merged tree's own run answered its question ("What was measured before this window").

- **Generation,** on three texts (`results/lean_quality_texts_20261129`: code2, prose2, reasoning2; the member is ranked on none): 256 tokens read as a
  prompt once, then every arm forces the same 384 tokens, one a pass, from a fork at the prompt's end. The first 128 warm up; 256 are timed and scored.
  - `today` and `tiers`: exact, 0.5, exact, 1, exact, resident. Each leaned arm follows an exact one, so all start with the same store (S11), and
    the three exact arms are the baseline and its spread.
  - `cards`: exact twice.
  - **The resident arm is a top speed and nothing else.** The operator, 2026-12-26: "Resident is not a usable quality, just a way to measure the absolute max speed of a streamed model.
    It should be set either temporarily for a check or on a model that is experimental in nature. Mimo stable max should be a lean of 2, though the practical resting place is a
    lean of 1 and basically exact is 0.5." The harness sets it for these arms in memory; no config here states it. What it does to the text is recorded and not judged.
- **Prompt reading,** in `tiers`: the first tokens of one long text, exact, on an empty sequence, both cards: 2 micro-batches of 4,096, 2 of 2,048, 4 of 512, 2 of 4,096 again,
  2 of 4,096 at a lean of 1. The context is made for 4,096, so the smaller sizes run in the same load.
- **Why `chunk128` and `onecard` are loads of their own:** the loader takes both when the model is loaded and has no option to change them. So each pair is across loads and carries 4 to 6 % (S11).
- **Distance** is against `today`'s first exact arm, token by token: KLD, the same first choice, and the change in perplexity on the text's own next token.
  768 positions tell a KLD of 0.01 from 0.02; they tell perplexity to about 1.2 points, no better.
- **What a pair can show.** Leans are paired inside a load (0.2 to 2 %). `today` against `tiers` is across loads and carries 4 to 6 %, which does not matter at a
  factor of two to three.

**Checked, not measured.** In every load the exact arms are the same bits. In `tiers` that takes the loader's `card_reset` before every arm: an expert may be in a card slot
and a host slot, the uses before it decide which computes it, and the two round differently, so a text repeats only from the same start. `tiers` loads the slots it was asked for (the loader's own counters say so), and resident only
loads nothing. No member's reply is late.

## Expectations

tok/s are of the timed tokens, the three texts together. `kld` is the mean over all scored positions; `first` the share of equal first choices in %; `ppl` the change in %.
The band is meant to hold four times in five.

| arm | reading | low | expected | high | from |
|---|---|---|---|---|---|
| today.exact | tok/s | 4.6 | 5.1 | 5.6 | replay 4.8 to 5.0; 4.7 measured at 12 slots |
| today.0.5 | tok/s | 7.6 | 8.6 | 9.6 | replay 7.0, which reads 15 to 20 % low under a lean; 8.41 measured through LLMVP |
| today.1 | tok/s | 9.3 | 10.6 | 12.0 | 10.5 measured over an arm |
| today.resident | tok/s | 11 | 14 | 18 | the top speed: no load; the member's 0.5 ms and the cards |
| today.0.5 | kld | 0.010 | 0.020 | 0.035 | the lean stage: 0.018 above the split's own rounding |
| today.1 | kld | 0.025 | 0.040 | 0.065 | the same: 0.036 |
| today.1 | ppl | -1.0 | 1.0 | 3.0 | the lean stage: +0.96 ± 0.43 |
| cards.exact | tok/s | 1.5 | 1.8 | 2.1 | 1.78 measured |
| cards.exact | kld | 0.005 | 0.018 | 0.035 | 0.023 measured on another text; these three are easier |
| tiers.exact | tok/s | 1.9 | 2.3 | 2.6 | the clock, which gives 1.98 to 2.21 without the member where 1.98 was measured |
| tiers.0.5 | tok/s | 3.2 | 3.8 | 4.4 | the clock |
| tiers.1 | tok/s | 4.0 | 4.7 | 5.3 | the clock: 3.8 to 4.3 without the member, 3.79 measured |
| tiers.1 | tok/s, lone miss raw | 4.4 | 5.2 | 6.0 | the same with a lone miss in after 1.2 ms: +11 % |
| chunk128.exact | tok/s, % | -17 | -9 | -2 | 1.33 ms a miss against 1.10 |
| chunk128.1 | tok/s, % | -10 | -3 | 4 | a lone miss is as slow with either chunk |
| chunk128.prompt.4096 | tok/s, % | -27 | -19 | -9 | the drive: 16.6 GB/s against 20.6 |
| tiers.resident | tok/s | 6.3 | 7.8 | 9.5 | the top speed: 6.27 measured without the member, which takes about a third of the experts off the CPU |
| tiers.exact | kld | 0.010 | 0.025 | 0.045 | 0.030 measured, the model's own noise 0.026 |
| tiers.0.5 | kld | 0.025 | 0.045 | 0.075 | between the two measured |
| tiers.1 | kld | 0.040 | 0.065 | 0.110 | 0.072 measured |
| tiers.exact | first | 86 | 92 | 97 | 87.5 measured, 89 for the noise; reasoning2 is nearly certain and lifts it |
| tiers.0.5 | first | 84 | 90 | 95 | |
| tiers.1 | first | 81 | 87 | 93 | 83.6 measured |
| tiers.exact | ppl | -1.2 | 0 | 1.2 | |
| tiers.0.5 | ppl | -1.2 | 0.3 | 1.8 | |
| tiers.1 | ppl | 0 | 2.5 | 6.0 | |
| tiers.prompt.512 | tok/s | 20 | 25 | 28 | 26.1 measured under the tensor split, both links |
| tiers.prompt.2048 | tok/s | 76 | 86 | 92 | 87.5 measured |
| tiers.prompt.4096 | tok/s | 142 | 159 | 168 | 161.3 measured |
| tiers.prompt.4096.lean1 | tok/s | 140 | 160 | 180 | a sweep this wide leaves a lean little to choose |
| onecard.prompt.4096 | tok/s | 90 | 98 | 103 | 98.6 measured |
| onecard.prompt.2048 | tok/s | 47 | 52 | 55 | 52.2 measured |

### A later step, on its own: the member's set following the text (`--loads follows --reference <the first window>`, 29 minutes, 45 at most)

The first window keeps the member's set fixed. As served, a split's set follows the text. One more load, `follows`, is `tiers` with that on: exact, 0.5, exact, 1, on the same tokens of the same texts,
each arm a new session that starts from the placement. It is read against the first window's `tiers`, arm by arm, and only the arms both ran after the same
others: what ran before fills the store (the CPU rehearsal showed it: pooling three exact arms against two read +10 % misses that following had not caused).

| arm | reading | low | expected | high | from |
|---|---|---|---|---|---|
| follows.exact | misses, % | -8 | -1 | 2 | replay of these tokens: 3.64 to 3.60 a layer (code2), 3.58 to 3.57 (prose2) |
| follows.exact | tok/s, % | -5 | 1 | 8 | the same: +1.0 and +0.2 % |
| follows.0.5 | tok/s, % | -6 | 0 | 8 | a guess, as below |
| follows.1 | tok/s, % | -6 | 0 | 8 | a guess: a lean already sends the routing to what the member holds |

- **Little is expected.** On four held-out texts to 2,048 tokens the replay gives +4, +2, +8 and +7 %; on two of the workload's own long turns, which the placement was ranked on, +0.4 and -0.7 %.
  In today's shape following gave +3 to +12 %. Behind 29 slots that follow the text themselves, the member is left with the experts nobody asks for twice: following lifts what it serves
  from 0.6 to 1.2 of a token's eight experts to 1.0 to 1.3.
- **The misses decide, not the speed.** Two loads differ by 4 to 6 % (S11), more than the gain. A miss is a count and no
  wait, so it does not move with the drive; exact, it moves only with what the store held before the arm, and 384 tokens of prompt and warm-up have turned 29 slots over by then. A speed under 6 % is not claimed.
- Worth its minutes only if the first window makes the shape worth serving.

### The arithmetic

**Where a token's eight experts are found** (`replay.py tiers`: the logged routing of four texts through the loader's own slot rule, held out; a layer's average):

| | lean | member | the rig's slots | from the drive | layers that read nothing | router weight kept |
|---|---|---|---|---|---|---|
| tiers | exact | 0.6 to 1.0 | 3.2 to 3.9 | **3.4 to 3.8** | 3 to 6 % | all |
| tiers | 0.5 | 1.8 to 2.2 | 4.2 to 4.7 | **1.2 to 1.6** | 32 to 42 % | 98.3 to 98.5 % |
| tiers | 1 | 2.3 to 2.8 | 4.3 to 4.8 | **0.6 to 1.0** | 49 to 63 % | 95.1 to 95.7 % |
| tiers | resident | | | 0 | all | 65 to 81 % |
| today | exact | 1.7 to 2.8 | 2.1 to 3.1 | 3.0 to 3.2 loads, 1.2 to 1.5 of them from the drive | 6 to 9 % | all |
| today | 0.5 | 3.1 to 4.4 | 2.5 to 3.5 | 0.9 to 1.4, 0.2 to 0.4 | 37 to 49 % | 98.7 to 98.9 % |
| today | 1 | 3.6 to 4.9 | 2.5 to 3.6 | 0.4 to 0.8, 0.1 to 0.2 | 54 to 71 % | 96.0 to 96.5 % |
| today | resident | | | 0 | all | 70 to 86 % |

The member serves little: behind 29 slots, 25 experts ranked on other texts are asked for about one use in ten. The host store is what carries the shape.

**What a layer costs:** the slowest of three that run side by side.
- The member: 1.07 + 0.054 n ms.
- **The CPU: 0.08 + 0.30 n ms for the experts it holds, and that is the memory's bandwidth, not the cores'.** Resident only and without the member, MiMo's host slots evaluated 469 experts a token (9.4 GB) in
  136 ms, 69 GB/s; all 552 (11.1 GB) in 153 ms, 72 GB/s. A bare read loop on this machine reaches 78.6 GB/s with 8 threads and no more with 16. So no kernel and no thread count makes the store faster:
  only fewer bytes of expert on it do (card slots, the member, a smaller expert). The card slots are taken to compute one of the eight.
- The drive: F + E x misses, plus the last arrival's evaluation. PACK's bench at 512 KiB: a lone packed expert into host memory took 2.49 ms (1.10 to read, 1.37 on the card and back), and three always in
  flight came at 0.99 ms each. A layer's misses go together into an idle pipeline, so they are in after n reads and one tail: **F 1.5, E 1.1,** a tenth over the bench beside the CPU's experts.
- **What is not experts: 22 ms a token** (505 ms a token measured, 485 of them in the layers' experts).

### What was measured before this window (2026-12-26, pre-registration)

On MiMo without the Mac's member, by the tree agents' own drivers, not through LLMVP:

| the merged tree, from the pack at 512 KiB, 128 tokens scored | tok/s | KLD from today | same first choice |
|---|---|---|---|
| today's shape (19 card slots, tensor split) | 3.31, 3.38 | | |
| the same, the prompt read in micro-batches of 128: THE MODEL'S OWN NOISE | 3.34 | 0.026 | 89 % |
| a layer split, 17 card slots, no tiers | 1.78 | 0.023 | 93 % |
| 27 host slots, the cards' unused | 1.95 | 0.033 | 87.5 % |
| 2 card slots and 27 host slots, three times, the same bits | 1.98, 1.99, 1.99 | 0.030 | 87.5 % |
| the same at a lean of 1 | 3.79 | 0.072 | 83.6 % |
| the same, resident only; and without the card slots | 6.27; 5.64 | | |
| from the raw GGUF on one drive: exact, lean 1 | 1.00, 2.54 | | |

- **The tiers add nothing to the distance that can be told from the model's own noise.** Reading the prompt in another micro-batch size moves today's own shape as far (0.026) as the tiers do (0.030).
- **Prompts** (4,096 tokens of text, the sweep): a layer split over one card's link 52.2 and 98.6 tok/s at 2,048 and 4,096, over both 87.5 and 161.3, the same bits; under the tensor split
  26.1, 86.9 and 160.6 at 512, 2,048 and 4,096, where the served waves read 25.1, 78.0 and 117.9.

So this window's own questions are what the member adds, the three texts, leans of 0.5 and 1 on them, the lone miss, and whether LLMVP loads and runs the shape as those drivers do.

**Registered three times, each before any run of this window.** First from link rates and arithmetic (tiers.exact 1.9 tok/s, lean 1 4.2, prompts 14 / 41 / 64). Then on PACK's bench of the same morning
(2.1, 4.2): the drive is the wall and not the copy back. Now on the figures above. What moved, and why:
- **tiers.exact 2.1 to 2.3, 0.5 3.5 to 3.8, 1 4.2 to 4.7, resident 5.8 to 7.8:** what is not experts takes 22 ms a token and not 50, the CPU 0.30 ms an expert and not 0.36, and the drive is read at 512 KiB.
- **The prompts 14 / 41 / 64 to 25 / 86 / 159:** both cards' links, and a sweep that computes each pair once.
- **The distances** widened to the noise as measured. The first registration expected 97 % equal first choices from an exact arm; the model does not give that to itself.
- **"Lone miss raw" from +4 to +11 %:** with less of a token outside the layers, a layer's wait weighs more.

### What a lone miss costs, and what the loader has to count for it

A lone miss from the pack takes 2.5 ms; the raw expert would take 1.1 to 1.4. Under a lean the lone miss is the common one. By the replay, the share of layers that miss 0 / 1 / 2 / 3 / 4+ experts:

| | 0 | 1 | 2 | 3 | 4+ |
|---|---|---|---|---|---|
| exact | 3 to 6 % | 9 to 13 | 15 to 18 | 18 | 46 to 54 |
| 0.5 | 32 to 42 % | 22 to 24 | 17 to 19 | 9 to 13 | 7 to 13 |
| 1 | 49 to 63 % | 21 to 25 | 9 to 15 | 4 to 7 | 2 to 5 |

The window prices it from its own arms. The table prints that share, what each kind waited, and **the speed at most if a lone miss came in 1.2 ms.** The replay says +11 % at lean 1 and +2 % exact, for some
530 GB of raw experts on the stripe. The loader counts for it (`llama_moe_stream_counters`, one-token passes of layers with host slots since the load):

    "layer_waits": [ {"visits": n, "load_us": n, "stall_us": n, "hist": [128 counts]}, ... five of them, for 0, 1, 2, 3 and 4 or more missed experts ]

`load_us`: from the layer's routing being known to its last missed expert lying in its slot. `stall_us`: of that, what the layer stood still for it, everything else of the layer (the experts at hand, the cards',
the member's answer) being done. `hist`: the visits by `load_us`, 100 us a bin, the last bin open. `today` has no host slots and is not priced.

**Quality.** Perplexity follows the router's weight lost by a power of about 2.1 (two measured points: 1.76 % lost for 0.13 %, 5.79 % for 1.61 %). At lean 1 the
tiers lose 4.3 to 4.9 % against today's 3.5 to 4.0 %, so 1.5 to 1.7 times today's cost.

**Prompts.** Nearly every expert of a layer is wanted once a micro-batch is large (309, 360 and 373 of 384 at 512, 2,048 and 4,096), so a micro-batch is one sweep of the experts whatever its size: 523 GB of raw
expert at 4,096, at 20.6 GB/s over both links (12.6 over one). The tiers save a sweep almost nothing (29 of 384).

### What would change the plan
- **tiers.exact under 1.9 or tiers.1 under 3.8 tok/s:** the shape is no faster with the member than it was without. Then the Mac is not worth its turn here: read `stall_us` and the member's round trip.
- **tiers.exact's KLD over 0.045:** farther than the tiers alone and the model's noise. The member is what this window adds, so look there first.
- **"lone miss raw" 8 % or more above tiers.1:** the host slots are worth feeding from raw files, or the pack's tail worth shortening. Under 4 %, the pack stays as it is.
- **chunk128.exact 6 % or more slower:** the served configs should be tried at 512 KiB too.
- **tiers.1's cost against today's** says what lean Kimi could bear. **tiers.resident's speed** is the most the shape could give with every read avoided: if it is hardly
  above tiers.1, the CPU is the wall and no better guess of the next expert will help.

### What it would say of Kimi, by the same clock
**The floor is memory bandwidth.** A Kimi token uses 25.8 GB of expert. If all of it ran on this machine's CPU it would take 0.33 s at the 78.6 GB/s a bare read reaches, 0.37 s at the 69 GB/s the store reached: at
most 2.7 to 3.0 tok/s, whatever is read or not, less what the cards and the Mac take off it.
With MiMo's miss rates, F and E scaled to a 17.55 MB expert (1.3 and 0.96 ms) and 50 ms of other work: about 1.2 tok/s exact and 3 at a lean of 1, where the CPU and the drive weigh alike.
A sweep of 1.4 TB takes about 70 s over both cards' links, so prompts read at about 8, 29 and 56 tok/s at 512, 2,048 and 4,096. Extrapolated; Kimi's routing may be flatter or steeper.

## What window W1 read (2026-12-26, 15:13 to 16:25, 73 minutes)

Through LLMVP on the side bundle `moe-stream-mix` (tree `kimi-mix` at `c8afa8537`: the tiers, the pack decoded on a card, the
prompt sweep with the arriving sum over both cards), the Mac's member built from the same commit, three texts, 768 scored positions.
The whole table and its checks: `results/W1_table.md` (`W1_table.json` has every reading).

| tok/s | exact | lean 0.5 | lean 1 | resident (top speed) |
|---|---|---|---|---|
| `today` (tensor split, 19 card slots, a 96 GiB cache, the 96 GiB member) | 4.93 | 8.85 | 10.72 | 12.56 |
| `tiers` (2 card and 27 host slots a layer, the member's 25) | 2.39 | 4.00 | 5.06 | 8.23 |

- **Every `tiers` speed is in its band**, at 45 to 48 % of `today`'s at the same lean.
- **Distance from `today`'s exact arm:** `tiers` exact KLD 0.017, the same first choice 95.4 %; at 0.5: 0.036, 92.7 %; at 1: 0.054,
  91.3 %. `today` itself at 0.5: 0.035, at 1: 0.047. The perplexity changes are -1.5 to -2.0 % for `tiers` and -0.3 % for `today` at 1:
  no cost shown, and under their bands (768 positions tell it to about 1.2 points).
- **Prompts, both cards:** 29.2, 97.0 and 174.8 tok/s at micro-batches of 512, 2,048 and 4,096 (210.5 at 4,096 under a lean of 1), each
  above its band; one card 53.9 and 100.0 at 2,048 and 4,096, in theirs.
- **Read chunks of 128 KiB against 512:** exact -0.9 %, a 4,096-token prompt -0.2 %. The chunk size does not matter here; the bands
  (-9 and -19 %) came from a bench of 32 reads in flight.
- **A lone miss from the pack:** at a lean of 1, 61 % of the layers miss nothing, 24 % one expert, 10 % two. With a lone miss at 1.2 ms
  the arm would read 5.24 tok/s for 5.06 (+3.6 %; exact +1.7 %). The pack stays for the host slots.
- **Two checks failed, the same one in both shapes: "resident only loads nothing".** One expert was loaded in a 256-token resident arm, in
  four of six arms, `today`'s among them. Not traced. Resident is a top-speed row (the operator, above), so nothing waits for it.

**Beside the window, the same day** (the trees' own drivers, no LLMVP, no member; `~/tmp/kimi_shape_20261226/`): on the merged tree from
the pack, `today` 3.31 tok/s exact, the model's own noise (the prompt read in 128s) KLD 0.026 with 114 of 128 first choices, a layer split
with 17 card slots 1.78 (KLD 0.023, 119), the tiers 1.98 (KLD 0.030, 112), at a lean of 1 3.79, resident 6.27. The tiers' distance is the
model's own noise. Resident with host slots only moves 11.1 GB of expert a token at about 62 GB/s: this machine's memory bandwidth is
the host tier's floor.

## What window W2 read: the member's set following the text (2026-12-27, 21:38 to 22:05, 27 minutes)

One load, `follows`, through LLMVP on the installed bundle `moe-stream-split` (tree `kimi-member-file` at `09abb3272`, which
computes what `c8afa8537` does), the Mac's member of the same commit, the same tokens of the same three texts, read against
W1's `tiers` arm by arm. The pack was still on the stripe, as in W1. The table and its checks: `results/W2_table.md`
(`W2_table.json` has every reading).

| arm | misses a token | against the fixed set | tok/s | against the fixed set | registered |
|---|---|---|---|---|---|
| exact | 238.9 | -4.2 % | 2.44 | +2.0 % | misses -8 to 2, tok/s -5 to 8: in the band |
| lean 0.5 | 95.2 | -3.5 % | 4.09 | +2.2 % | tok/s -6 to 8: in the band |
| lean 1 | 53.8 | -2.1 % | 5.14 | +1.5 % | tok/s -6 to 8: in the band |

- **Following moves the count and hardly the clock.** The misses fell at every lean, which is a count and no wait; the speeds rose
  by 1.5 to 2.2 %, under the 6 % that two loads differ by, so no speed is claimed. By text, exact: reasoning2 +5 %, code2 +1 %,
  prose2 the same.
- **The checks:** the exact arms of each text are the same bits, the member's set moved, no reply was late. The distance from W1's
  `today` exact arm is the fixed set's (KLD 0.015 for 0.017, the same first choice 95.4 % for 95.4 %).
- **What it says of a member file** (reference.yaml M3, M4): in this shape a file that holds the member's set and nothing else,
  served with `moe_stream_split_follow: false`, gives up the 2 to 4 % of misses that following saves here. Room in the file for
  the next-ranked experts buys that back and no more.
- **The operator, the same evening: "Go with the set alone".** Kimi's first member file holds the member's set and nothing
  else, and its split config states `moe_stream_split_follow: false`. A set that follows needs another file (M3).
