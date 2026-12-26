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
- **Prompts are swept through a pool of 16 slots on each card,** which its layers share (0.32 GB; for Kimi 32 slots would be 0.56 GB). How large it
  must be is not known: the prompt arms are read with one size.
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

One card window, four loads, each its own process: about 120 minutes, 198 at most. A process writes its readings to disk and ends; the analysis starts when no model is in memory.

| load | what it is | settings |
|---|---|---|
| `today` | the served shape, and THE REFERENCE | tensor split, 19 card slots, the 96 GiB RAM cache, the 96 GiB member, micro-batches of 512 |
| `cards` | the same store on a LAYER split, no member: what the layer split does by itself | 17 card slots, the 96 GiB RAM cache |
| `tiers` | the new shape | the table above; the context takes micro-batches up to 4,096 |
| `chunk512` | `tiers` with the drive read in chunks of 512 KiB in place of 128 | exact, lean 1 and the first pair of 4,096-token prompts, on code2 and prose2: 15 minutes, 25 at most |

- **Generation,** on three texts (`results/lean_quality_texts_20261129`: code2, prose2, reasoning2; the member is ranked on none): 256 tokens read as a
  prompt once, then every arm forces the same 384 tokens, one a pass, from a fork at the prompt's end. The first 128 warm up; 256 are timed and scored.
  - `today` and `tiers`: exact, 0.5, exact, 1, exact, resident. Each leaned arm follows an exact one, so all start with the same store (S11), and
    the three exact arms are the baseline and its spread.
  - `cards`: exact twice.
  - **The resident arm is a top speed and nothing else.** The operator, 2026-12-26: "Resident is not a usable quality, just a way to measure the absolute max speed of a streamed model.
    It should be set either temporarily for a check or on a model that is experimental in nature. Mimo stable max should be a lean of 2, though the practical resting place is a
    lean of 1 and basically exact is 0.5." The harness sets it for these arms in memory; no config here states it. What it does to the text is recorded and not judged.
- **Prompt reading,** in `tiers` alone: the first tokens of one long text, exact, on an empty sequence: 2 micro-batches of 4,096, 2 of 2,048, 4 of 512, 2 of 4,096 again,
  2 of 4,096 at a lean of 1. The context is made for 4,096, so the smaller sizes run in the same load.
- **Why `chunk512` is a load of its own:** the loader takes its chunk when the model is loaded and has no option to change it. So the pair is across loads and carries 4 to 6 %
  (S11): the exact arm can show its expected gain, lean 1 and the prompts can only show that nothing is lost.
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
| cards.exact | tok/s | 1.4 | 1.8 | 2.3 | about 4.8 loads a layer over one link at a time, 1.5 ms each |
| cards.exact | kld | 0.002 | 0.010 | 0.030 | other sums in another order, and no member's kernels |
| tiers.exact | tok/s | 1.6 | 2.1 | 2.6 | 3.6 of 8 experts a layer from the drive |
| tiers.0.5 | tok/s | 2.7 | 3.5 | 4.4 | 1.4 of 8 |
| tiers.1 | tok/s | 3.4 | 4.2 | 5.4 | 0.8 of 8 |
| tiers.1 | tok/s, lone miss raw | 3.5 | 4.4 | 5.6 | the same with a lone miss in after 1.2 ms: +4 to +5 % |
| chunk512.exact | tok/s, % | 0 | 9 | 18 | three or more misses in most layers: 0.99 ms each against 1.20 |
| chunk512.1 | tok/s, % | -5 | 2.5 | 9 | a lone miss gains nothing (2.49 ms against 2.56) |
| chunk512.prompt.4096 | tok/s, % | -4 | 0 | 5 | one card takes a sweep, at 13.1 to 13.3 GB/s with either chunk |
| tiers.resident | tok/s | 4.3 | 5.8 | 7.5 | the top speed, nothing read: the CPU's 1.5 ms a layer is the floor |
| tiers.exact | kld | 0.008 | 0.020 | 0.040 | the split's rounding and the CPU's (0.005 to 0.015 on OLMoE) |
| tiers.0.5 | kld | 0.020 | 0.040 | 0.070 | a third more of the router's weight lost than today |
| tiers.1 | kld | 0.040 | 0.070 | 0.120 | the same |
| tiers.exact | first | 95 | 97 | 99.5 | |
| tiers.0.5 | first | 92 | 95 | 98 | |
| tiers.1 | first | 89 | 93 | 96 | |
| tiers.exact | ppl | -1.2 | 0 | 1.2 | |
| tiers.0.5 | ppl | -1.2 | 0.3 | 1.8 | |
| tiers.1 | ppl | 0 | 2.5 | 6.0 | |
| tiers.prompt.512 | tok/s | 10 | 14 | 18 | 309 distinct experts a layer: 387 GB a sweep |
| tiers.prompt.2048 | tok/s | 30 | 41 | 52 | 360: 451 GB |
| tiers.prompt.4096 | tok/s | 48 | 64 | 90 | 373: 468 GB |
| tiers.prompt.4096.lean1 | tok/s | 48 | 66 | 95 | a sweep this wide leaves a lean little to choose |

### A later step, on its own: the member's set following the text (`--loads follows --reference <the first window>`, 34 minutes, 52 at most)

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
- The CPU: 0.08 + 0.36 n ms, over the experts it held and those that arrive. The card slots are taken to compute one of the eight.
- The drive: F + E x misses, plus the last arrival's 0.36 ms. **From PACK's bench** (MiMo's pack, the drive and both cards doing nothing else): a lone packed expert into host memory took
  2.56 ms, 1.41 of it the read and 1.13 the card and the way back; with three always in flight they came at 1.20 ms each, the drive's rate (16.6 GB/s of raw expert; a copy back may use
  either card, so the layer split does not halve it). A layer's misses are sent together into an idle pipeline, so they are in after n reads and one tail: **F 1.3, E 1.2.** Fast: F 0.7, the
  read-ahead hiding half the tail. Slow: 1.6 and 1.5, a quarter longer beside the CPU's experts. In chunks of 512 KiB: 1.5 and 0.99.
- What is not experts: 40, 50, 62 ms a token (37 under tensor split; a layer split has the cards one after the other). A guess.

**Re-registered before any run, and why.** The first registration had E at 1.30, 1.67 and 2.2 ms, F at 0.4, 0.7 and 1.2, from link rates and arithmetic, with the copy back over one link as the wall. PACK
measured both the same morning: the drive is the wall, not the copy back, and the tail is longer than guessed. That moved tiers.exact from 1.9 (1.4 to 2.5) to 2.1, tiers.0.5 from 3.3 (2.5 to 4.4) to 3.5,
and tiers.1's band from 3.2 to 3.4 at its low end. The prompts stay: one card into its own slots measured 13.1 to 13.3 GB/s, 1.52 ms an expert, where 1.51 was assumed.

### What a lone miss costs, and what the loader has to count for it

A lone miss from the pack takes 2.5 ms; the raw expert would take 1.1 to 1.4. Under a lean the lone miss is the common one. By the replay, the share of layers that miss 0 / 1 / 2 / 3 / 4+ experts:

| | 0 | 1 | 2 | 3 | 4+ |
|---|---|---|---|---|---|
| exact | 3 to 6 % | 9 to 13 | 15 to 18 | 18 | 46 to 54 |
| 0.5 | 32 to 42 % | 22 to 24 | 17 to 19 | 9 to 13 | 7 to 13 |
| 1 | 49 to 63 % | 21 to 25 | 9 to 15 | 4 to 7 | 2 to 5 |

The window prices it from its own arms. The table prints that share, what each kind waited, and **the speed at most if a lone miss came in 1.2 ms.** The replay says +4 to +5 % at lean 1 and +1 % exact, for some
530 GB of raw experts on the stripe. It takes one thing the loader does not count yet, in `llama_moe_stream_counters`, over one-token passes since the load:

    "layer_waits": [ {"visits": n, "load_us": n, "stall_us": n, "hist": [128 counts]}, ... five of them, for 0, 1, 2, 3 and 4 or more missed experts ]

`load_us`: from the layer's routing being known to its last missed expert lying in its slot. `stall_us`: of that, what the layer stood still for it, everything else of the layer (the experts at hand, the cards',
the member's answer) being done. `hist`: the visits by `load_us`, 100 us a bin, the last bin open. Without it the harness runs all the same and says NOT PRICED.

**Quality.** Perplexity follows the router's weight lost by a power of about 2.1 (two measured points: 1.76 % lost for 0.13 %, 5.79 % for 1.61 %). At lean 1 the
tiers lose 4.3 to 4.9 % against today's 3.5 to 4.0 %, so 1.5 to 1.7 times today's cost.

**Prompts.** Nearly every expert of a layer is wanted once a micro-batch is large, so a micro-batch is one sweep of the layer's experts whatever its size:
distinct x 69 x 18.17 MB, over one link at 12 GB/s in a layer split, plus 5 to 6 ms a token of the cards' work.
4,096 tokens: 39 s + 25 s. The tiers save a sweep almost nothing (29 of 384).

### What would change the plan
- **tiers.exact under 1.6 or tiers.1 under 3.4 tok/s:** the read, decode and copy back do not overlap. Find which of the three waits before anything else.
- **tiers.exact's KLD over 0.04 with `cards` in its band:** a tier computes something else, not the same thing in other roundings.
- **"lone miss raw" 8 % or more above tiers.1:** the host slots are worth feeding from raw files, or the pack's tail worth shortening. Under 4 %, the pack stays as it is.
- **chunk512.exact 6 % or more faster, and nothing slower beyond a load's noise:** the served configs should be tried at 512 KiB too.
- **tiers.1's cost against today's** says what lean Kimi could bear. **tiers.resident's speed** is the most the shape could give with every read avoided: if it is hardly
  above tiers.1, the CPU is the wall and no better guess of the next expert will help.

### What it would say of Kimi, by the same clock
With MiMo's miss rates, F and E scaled to a 17.55 MB expert (1.14 and 1.06 ms) and 80 ms of other work: about 1.1 tok/s exact and 2.5 at a lean of 1, where the CPU's 16 experts a layer are the wall.
A sweep of 1.3 TB takes 100 to 110 s, so prompts read at about 5, 17 and 31 tok/s at 512, 2,048 and 4,096. Extrapolated; Kimi's routing may be flatter or steeper.
