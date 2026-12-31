# Rig + Mac split: results

## Where it stands (2026-12-23, 07:50): one page

MiMo-V2.6-Pro on the rig, with 96 GiB of its experts (5,140 of 26,496) evaluated by the Mac over the direct link. Unless said otherwise: measured on the cards at the served settings (12 slots, a window of 114,688).

Configs: `mimo-v2.6-pro-split` (exact, following), `-split-fixed` (the set fixed, for baselines), `-split-lean05` (lean 0.5, following: the served one).

**What the split is worth**

| | rig alone | split, the Mac's set fixed | |
|---|---|---|---|
| exact, a text nobody ranked | 2.89 tok/s | 4.71, 4.79 | **+64 %**, same text and window |
| exact, the reference text | 2.88 | 4.64 | +61 % |
| lean 0.5 that favours the Mac's experts, a long coding turn | 4.56 (November, through LLMVP, another text) | **7.72** | about +70 %; not a paired measurement |
| the same lean on three texts, 17 slots, a window of 512 | 7.09 / 6.27 / 7.74 | 9.09 / 9.07 / 10.05 | +28 / +45 / +30 % |

- **What that lean costs:** no change in perplexity that the three texts can show, +0.07 ± 0.26 % against exact. The rig alone at lean 0.5 reads the same (+0.09 ± 0.24 %). It is not exact: KLD tells every lean from the split's own rounding.
- Exact runs of the split repeat bit for bit, with the set fixed or following. **Leaned runs do not:** the same text twice (following, reasoning2) gave 10.01 and 10.00 tok/s, perplexity -0.03 and -0.06 %, and 164,599 and 164,349 misses. A guess still in flight changes what a lean sees; the fixed set was not
  run twice under the lean.

**What following adds** (every 16 tokens the rig swaps some of the Mac's experts for ones the running session uses; on by default since the operator's ruling of 2026-12-23)

| | speed against the fixed set | distance from exact, against the fixed set's |
|---|---|---|
| exact, 384 tokens | river text +9.7 %, code question +11.9 %, Ouroboros turn +3.0 % | none: the routing is exact |
| lean 0.5, the same 2,048-token text on both sets | **+7.7 % and +5.1 %** on two texts | KLD -12 % (-0.0034 ± 0.0016) and -3 % (-0.0011 ± 0.0018) |
| lean 0.5, three texts, 17 slots, windows of 512 | 9.01 / 8.80 / 10.01 against 9.09 / 9.07 / 10.05, with 25 to 38 s of read-back at the windows' starts in each; without it 4 to 9 % faster (computed) | perplexity +0.15 ± 0.37 points; KLD -0.0004 ± 0.0013 |

- **The error on a speed is about 2 %** (the same arm in two windows or twice in one differs by 0.6 to 1.7 %), so both leaned gains are real and their mean, +6.4 %, is of two texts of one prompt. An earlier +11.8 % compared two different texts and is not used.
- **Following is not further from exact than the fixed set, on what was measured, and may be a little closer:** both texts together -0.0023 ± 0.0012, 1.9 errors. That is not established, and in the windows of 512 there is no sign of it.
- **What it costs to run:** a session that comes right after a long one waits for the Mac to read the placement back, unless its prompt takes longer than that to read: 0.85 s through LLMVP after a turn of 402 tokens, up to 5.8 s in windows with no prompt at all. A server restarted at once waits likewise (up to 30 s, then refused by name).

**Not built, and why**

| | why |
|---|---|
| a section of the Mac's memory filled by guesses 2 and 3 layers ahead | exact: +6.4 % on Ouroboros's turns and +9.4 % on other text, by replay only. Under the lean: unknown, the replay's figure is withdrawn. Its reads take 4 to 6 ms beside a working member, and two layers last about 3.5 ms under the lean |
| a trained head that predicts experts, for the rig's own loading | measured with recorded runs: a perfect one gives +14 to +18 % exact and +8 to +13 % under the lean, but one as good as the best head trained (73 % of the experts named three ahead) -3 to +2 %. +10 % would take about 90 % named (the section on the guesses, near the end) |
| one scheduler for all devices, rig only | no gain by replay: the links are idle 2 ms a token on the rig alone, 23 in the split |
| the hottest experts on the Mac, the next on the cards | 4.7 % slower by replay than the order used |
| warming the set from the prompt | no gain by replay over a swap every 16 tokens |

**Not measured yet**

- **Following beyond 2,048 tokens.** Of the tokens MiMo generated in its recorded tier arms, 82 % came later than that in their session.
- A whole Ouroboros run. Through LLMVP: five turns in three sessions (below), a long turn at 7.54 tok/s.
- **One reply of 2.4 s** (once in 2.9 million, in the lean stage). The receiving thread on the rig did not run for that long; why is not known. The tree now logs such a reply.
- The rig alone at lean 0.5 on the same text and in the same window as the split.

The sections below are the record, oldest first; this page replaces their conclusions where they differ.

## Rung 1: offline replays (2026-12-22, work package P1)

**Scope:** PLAN.md (`~/tmp/rig_mac_split_20261222/PLAN.md`, revision 2), "Rung 1: offline replays".
- CPU only, at most 8 threads, under `nice`. Nothing ran on a GPU and no server was started. The Mac was not touched.
- **Records:** `~/tmp/rig_mac_split_20261222/rung1/`. The tables below are `rung1.py report`'s (`tables.md` there).
- **The registered prediction:** `PREDICTION.md` (commit 94713a1d).

### The pass line

The plan's ladder says rung 1 passes with **"a placement file and a registered prediction"**.

| part | result |
|---|---|
| the placement file | written, verified against the model, byte-identical on a rerun |
| the registered prediction | committed before any split run exists |
| predicted gain on the held-out half | production exact: **5.09 tok/s against 2.87 today (×1.77)**. Bench: 5.66 against 3.45 (×1.64). Both at the measured LAN round trip. |

**Rung 1 passes.** The gain is predicted, but it is smaller than the plan's: 5.8 and 6.8 become 5.1 and 5.7. The causes are in "Where the plan's arithmetic does not survive" below. 1d is not done (outside P1's scope: it needs the Mac).

### What I had

- **One routing log:** `/mnt/rockolmo2/cleanup_20261221/moe_stripe/routing/n1024.bin` (step 18, 2026-11-29, read only; sha256 `69664f2d…d872`).
  - MiMo-V2.6-Pro, exact routing, 17 slots, raw slabs, a 96 GiB RAM cache (5,131 slots).
  - **One text:** the bench harness's reference prompt (`measure_mimo.py`, a Raman mineralogy question) and the reply. 1,112 tokens: 88 prompt tokens read one a pass, then 1,024 generated.
  - 76,640 one-token records. Layer 69 is absent for the 88 prompt tokens, because the last layer skips tokens with no logits. So the log is not 1,112 × 69 records.
- **The held-out check** cuts the log into halves (A: tokens 0 to 555, B: 556 to 1,111). It ranks on one half and scores on the other, both ways. The replay runs the whole log, so the caches are warm, and counts only the scored half.
- **No second text.** The halves are the same text, so cross-text concentration (PLAN.md risk 5) is untested until 1d.

### The replay and its calibration

`placement.py simulate` replays each layer's card slots under the loader's own rule (`pick_victim_locked`):
- an empty slot first, else the least hot, ties to the least recently used;
- the use counters are halved every 64 × 69 remap calls, by the call counter, after the call's own increment;
- the member's experts are evaluated remotely and take no slot.

The RAM cache is one least-recently-used pool across all layers (`ram_acquire`). The model's GGUF header gives n_embd 6,144 and an expert of 20,054,016 bytes.

| check | result |
|---|---|
| misses over the whole log, 17 slots | **379,763, the logged run's own count, exactly** (`slot_sim.py`'s replay of 11-29 gave 372,041: it halved before counting the token) |
| where each expert came from, a layer-token (replay against the log's own record) | drive **2.615 against 2.615**; RAM 2.340 against 2.238; slot 3.045 against 3.147. The difference is upload-ahead guesses the log saw already in a slot; the run's stats count them as misses, as the replay does. |
| the router replica (logged input × the GGUF's router, sigmoid + selection bias, top 8) | 613,112 of 613,120 logged experts; 76,632 of 76,640 records exact |
| production's RAM cache | 5,278 slots (pack3, largest record 18.62 MiB, from its load lines), used for every scored replay |

### 1a. The placement grid (held out; ranked by card misses)

"Loads saved" is the closed-loop share: 1 − local loads with the member ÷ loads without it, on the scored half, with the member's set out of slot competition. "Static share" is the 12-19 measure: the baseline's card misses that fall on the set.

**12 slots** (no member: 5.47 loads a layer-token on half B, 2.93 from RAM and 2.54 from a drive):

| member GiB | experts a layer | loads saved, even (A→B / B→A) | loads saved, uneven (A→B / B→A) | static share (even, A→B) | local loads (uneven, A→B) | member's experts a layer-token | layer-tokens asking none |
|---|---|---|---|---|---|---|---|
| 8 | 6.2 | 9.8 % / 9.4 % | 10.4 % / 9.7 % | 7.0 % | 4.90 | 0.73 | 54.7 % |
| 16 | 12.4 | 17.7 % / 16.7 % | 17.9 % / 16.9 % | 13.1 % | 4.49 | 1.27 | 33.3 % |
| 32 | 24.8 | 29.6 % / 29.0 % | 29.8 % / 29.0 % | 23.2 % | 3.84 | 2.11 | 15.6 % |
| 48 | 37.2 | 39.0 % / 38.2 % | 39.1 % / 38.2 % | 32.0 % | 3.33 | 2.79 | 7.8 % |
| 64 | 49.7 | 46.7 % / 45.6 % | 46.5 % / 45.7 % | 39.5 % | 2.93 | 3.32 | 4.5 % |
| 80 | 62.1 | 52.8 % / 51.7 % | 53.3 % / 52.3 % | 45.6 % | 2.56 | 3.77 | 2.5 % |
| **96** | 74.5 | **58.2 % / 57.1 %** | **59.3 % / 58.0 %** | 51.3 % | 2.23 | **4.20** | 1.4 % |
| 112 | 86.9 | 63.1 % / 62.0 % | 64.8 % / 63.0 % | 56.6 % | 1.93 | 4.57 | 0.8 % |

**17 slots** (no member: 4.94 loads, 2.54 RAM and 2.41 drive):

| member GiB | experts a layer | loads saved, even (A→B / B→A) | loads saved, uneven (A→B / B→A) | static share (even, A→B) | local loads (uneven, A→B) | member's experts a layer-token | layer-tokens asking none |
|---|---|---|---|---|---|---|---|
| 8 | 6.2 | 8.3 % / 7.5 % | 8.4 % / 7.8 % | 5.8 % | 4.53 | 0.50 | 62.8 % |
| 16 | 12.4 | 15.1 % / 14.0 % | 15.3 % / 14.2 % | 10.8 % | 4.19 | 0.91 | 42.9 % |
| 32 | 24.8 | 26.9 % / 25.4 % | 26.8 % / 25.2 % | 20.0 % | 3.62 | 1.64 | 21.5 % |
| 48 | 37.2 | 36.4 % / 34.6 % | 36.2 % / 34.5 % | 28.4 % | 3.15 | 2.26 | 11.1 % |
| 64 | 49.7 | 44.3 % / 42.5 % | 44.7 % / 42.8 % | 35.5 % | 2.73 | 2.82 | 6.2 % |
| 80 | 62.1 | 51.0 % / 49.2 % | 51.8 % / 49.9 % | 42.1 % | 2.38 | 3.31 | 3.2 % |
| **96** | 74.5 | **56.8 % / 55.0 %** | **58.3 % / 56.1 %** | 48.0 % | 2.06 | **3.74** | 1.9 % |
| 112 | 86.9 | 61.9 % / 60.3 % | 64.0 % / 61.5 % | 53.3 % | 1.78 | 4.14 | 1.0 % |

16 slots sits between the two (96 GiB: 57.0 / 55.3 % even, 58.5 / 56.5 % uneven, 3.84 experts a layer-token). The full table is in `tables.md`.

**The policies at 96 GiB** (ranked on A, scored on B; B→A in brackets):

| slots | policy | loads saved | member's experts a layer-token | local loads (RAM + drive) |
|---|---|---|---|---|
| 12 | misses, even | 58.2 % (57.1 %) | 4.22 (4.03) | 2.29 = 1.34 + 0.94 |
| 12 | **misses, uneven** | **59.3 % (58.0 %)** | 4.20 (4.01) | 2.23 = 1.29 + 0.94 |
| 12 | uses, even | 58.1 % (57.7 %) | 5.03 (5.02) | 2.29 = 1.32 + 0.97 |
| 12 | uses, uneven | 59.1 % (58.4 %) | 5.02 (5.03) | 2.24 = 1.28 + 0.96 |
| 12 | in-sample (ranked and scored on B; misses, even) | 65.1 % | 4.67 | 1.91 |
| 12 | a random set, the same count a layer | 24.8 % | 1.58 | 4.12 |
| 17 | misses, even | 56.8 % (55.0 %) | 3.80 (3.49) | 2.14 = 1.22 + 0.91 |
| 17 | **misses, uneven** | **58.3 % (56.1 %)** | 3.74 (3.43) | 2.06 = 1.16 + 0.90 |
| 17 | uses, even | 57.0 % (56.4 %) | 5.03 (5.02) | 2.13 = 1.17 + 0.95 |
| 17 | in-sample | 63.6 % | 4.12 | 1.80 |
| 17 | random | 25.4 % | 1.58 | 3.68 |

**Readings:**
- **The corrected rule (card misses, not uses) is confirmed, though not for the reason stated.**
  - Both rankings save the same loads.
  - Ranked by uses, the member also takes the hot experts the slots would have served, so it evaluates 5.0 experts a layer-token against 4.2. That costs 3 to 4 % of speed (production at LAN: 4.76 against 4.93 tok/s).
- **Uneven wins in both directions:** +1.1 and +0.9 points of loads saved, and +3 % speed. It gives the first third of the layers about 96 experts each and the last third about 62 (range 49 to 112). It is the policy of the placement file. Its edge over even is small and was measured on one text; 1d may reverse it.
- **The closed loop beats the static share by 7 points** (58 against 51 %). The slots the member's set frees serve more of the rest, which the static measure cannot see.
- **In-sample overstates by 7 points** (65 against 58 %).
- **By source** (12 slots, 96 GiB): the member takes 63 % of the drive loads (2.54 → 0.94) and 56 % of the RAM-cache loads (2.93 → 1.29).

### The placement file

`~/tmp/rig_mac_split_20261222/rung1/mimo-v2.6-pro.split-96g.json` (not in git; it belongs in `llmvp/data/` once P3's config fields exist).

| field | value |
|---|---|
| **hash** | `sha256:866e37bb2fbe09ce2cabc023d535c1164445c1a36e577f94c84ed62f1108d8d9` |
| model fingerprint | `sha256:b17072674360fb8d9ff548fa918b32f799e0119655a0fd7eb274504bc2f6ca16` (`gguf-model-fingerprint/1` over `/mnt/stream/mimo-v2.6-pro-rl`) |
| mode | activations, one member |
| budget | 103,079,215,104 bytes (98,304 MiB) |
| held | **5,140 experts**, 103,077,642,240 bytes; 49 to 112 a layer (median 68) |
| ranked by | card misses, uneven, at 12 slots, on all 1,112 tokens of the log |
| in-sample share of the ranked misses | 0.587 |

- **Rebuild:**

      placement.py --model /mnt/stream/mimo-v2.6-pro-rl --log <n1024.bin> --budget-mib 98304 --slots 12 --policy misses --allocation uneven --out <file>

- **Check:** `placement.py --verify <file> --model <gguf>` checks the hash, the budget, the ids and the fingerprint.
- **Determinism:** a rerun, with the model named by another part, gives the same bytes.

**The tool and the second model.**
- Everything model-specific comes from the GGUF's header and the log's: the expert count, the layers with experts and one expert's bytes (every `blk.N.*_exps.*` tensor ÷ the expert count). The budget, the slots and the policy are arguments.
- Several logs (`--log` repeated) are ranked together, each weighed by its misses a token.
- The file's hash and the fingerprint are defined in `placement.py`'s docstring as plain text a C++ member can recompute.
- Not done in P1:
  - wiring the tool into LLMVP as `llmvp.py --split-placement` (PLAN.md M2);
  - folding its small GGUF reader into `llmvp/onboarding/gguf_geometry.py`. That reader has no tensor offsets, which the fingerprint needs.

**Tests:** `tests/test_split_placement.py`, 19 passed. They cover the canonical text pinned word for word, the hash catching a changed expert, byte-identical output, the fingerprint across a split and a changed tensor, the budget respected and filled (six budgets × even / uneven), the most-missed experts chosen, the loader's eviction rule on a hand case, and refused logs.

**Counters for rung 4c.** These are the file itself replayed over a run of the reference prompt (`rung1.py placed`; in-sample by construction):

| config | window | card loads (without the member) | pairs the member evaluates | a layer-token | tok/s at the measured LAN R |
|---|---|---|---|---|---|
| bench, 17 slots | 256 generated | 32,019 (87,875) | 81,267 | 4.60 | 5.67 |
| bench, 17 slots | 1,024 generated | 125,630 (349,682) | 329,987 | 4.67 | 5.65 |
| production, 12 slots | 1,024 generated | 134,139 (387,256) | 329,987 | 4.67 | 5.31 |

### 1b. The lean (open loop)

The method follows `cache_aware_sim.py` from `d001dcbc`, rebuilt inside the replay rather than restored, because the tree's lean changed:
- the bonus is in logits (`route_lean`), not in spreads;
- it goes on before the sigmoid and the selection bias (`build_moe_ffn`);
- the mixing weights stay the router's own.

The member's set is 96 GiB, misses, even, ranked on A. Scores are on half B.

| slots | lean | arm | local loads (RAM / drive) | member's experts | asking none | experts not the router's own | router weight kept |
|---|---|---|---|---|---|---|---|
| 12 | 0 | today | 5.47 (2.93 / 2.54) | | | | |
| 12 | 0 | split | 2.29 (1.34 / 0.94) | 4.22 | 2.5 % | | |
| 12 | 0.25 | today | 3.86 (2.43 / 1.42) | | | 21.9 % | 99.50 % |
| 12 | 0.25 | split, member favoured | 0.97 (0.64 / 0.33) | 5.46 | 0.4 % | 18.0 % | 99.78 % |
| 12 | 0.25 | split, not favoured | 1.53 (0.94 / 0.58) | 3.39 | 14.3 % | 21.1 % | 99.56 % |
| 12 | 0.5 | today | 3.07 (2.17 / 0.90) | | | 32.4 % | 98.24 % |
| 12 | 0.5 | split, member favoured | 0.60 (0.45 / 0.15) | 5.84 | 0.2 % | 23.5 % | 99.19 % |
| 12 | 0.5 | split, not favoured | 1.16 (0.78 / 0.38) | 2.99 | 20.0 % | 31.1 % | 98.39 % |
| 12 | 1 | today | 2.10 (1.62 / 0.48) | | | 45.3 % | 94.21 % |
| 12 | 1 | split, member favoured | 0.30 (0.24 / 0.05) | 6.25 | 0.1 % | 28.8 % | 97.68 % |
| 12 | 1 | split, not favoured | 0.77 (0.58 / 0.18) | 2.35 | 26.8 % | 44.9 % | 94.01 % |
| 17 | 0.5 | today | 2.47 (1.74 / 0.73) | | | 34.5 % | 98.16 % |
| 17 | 0.5 | split, member favoured | 0.54 (0.40 / 0.14) | 5.35 | 0.2 % | 23.3 % | 99.27 % |
| 17 | 0.5 | split, not favoured | 0.95 (0.65 / 0.30) | 2.49 | 23.0 % | 33.8 % | 98.21 % |
| 17 | 1 | today | 1.59 (1.25 / 0.35) | | | 46.8 % | 94.06 % |
| 17 | 1 | split, member favoured | 0.26 (0.21 / 0.05) | 5.74 | 0.1 % | 28.6 % | 97.84 % |
| 17 | 1 | split, not favoured | 0.59 (0.45 / 0.14) | 1.87 | 30.8 % | 47.0 % | 93.69 % |

**The open loop against the measured speed-ups.** Without a member, the replayed load ratios track the measured stall ratios. The replay runs 2 to 6 points optimistic, and the prediction's per-load calibration absorbs that.

| config | lean | measured stall ÷ exact stall | replayed loads ÷ exact loads |
|---|---|---|---|
| bench | 0.5 | 0.525 | 0.501 |
| bench | 1 | 0.355 | 0.323 |
| production | 0.5 | 0.596 | 0.561 |
| production | 1 | 0.443 | 0.384 |

**Readings:**
- **Favouring the member's set is a quality lever, not a speed lever.**
  - It keeps more of the router's weight at every lean. Favoured lean 1 (28.8 % of experts swapped, 97.68 % of weight kept) is about today's lean 0.5 (32.4 %, 98.24 %).
  - But it moves 5.8 to 6.3 of the 8 experts onto the member, whose compute then sets the pace.
- **Not favouring the member** leaves the lean's quality as today's and keeps the member's share at 2.4 to 3.4 experts.
- Speeds are in `PREDICTION.md`.

### 1c. The request trace

`~/tmp/rig_mac_split_20261222/rung1/trace/mimo-v2.6-pro.split-96g.trace.bin`. Its sidecar `.json` holds the layout and the counts.

| field | value |
|---|---|
| format | the plan's EVAL for every (token, layer) of the log, in the order the rig would send them: seq, layer, token, n_tok, ids[8] (−1 = the rig's), weights[8], x[6,144]. Header and layout are in `trace.py`'s docstring. |
| size | 76,640 records of 24,656 bytes, 1,889,635,968 bytes; sha256 `6bfd8b92…c25f` |
| placement | hash `866e37bb…d8d9`, model fingerprint `b1707267…ca16` (both in the header) |
| asked | 348,398 pairs, 4.55 a record (p90 7); 1,069 records ask nothing |

- **Routing is exact**, taken from the log.
- **The weights are recomputed on the CPU:** sigmoid, then normalised over the 8 chosen (MiMo's builder passes `norm_w = true`), with no scale.
- **Checked:** 2,000 sampled records match the log's ids, the placement and the logged x.
- The member's pairs are 56.8 % of the pairs and 57.4 % of the router weight.
- The trace is the placement file's own, so it is in-sample.

### 1d. Routing logs on other texts

Done on 2026-12-22 after the first card window; see "Rung 1d" below.

### 1e. The rig CPU's time per expert, with ggml's MXFP4 kernel (for the record)

**The tool:** `cpu_expert_bench.cpp`. It times one layer's expert FFN for one token at MiMo's shapes (6,144 × 2,048, MXFP4 quantised by ggml):
- gate and up `mul_mat_id`, SwiGLU, then down `mul_mat_id`;
- the weights come from DRAM (a 459 MiB pool, other experts every repetition);
- built against a CPU-only ggml from the streaming tree at `66c7a780f` (out of source, no CUDA);
- 8 threads, under `nice`.

**Records:** `rung1/cpu_expert_bench/`.

| experts, one token | median ms (run 1 / run 2) | p90 ms (run 2) |
|---|---|---|
| 1 | 0.518 / 0.523 | 0.587 |
| 2 | 0.868 / 0.796 | 0.930 |
| 3 | 1.157 / 1.138 | 1.226 |
| 4 | 1.486 / 1.445 | 1.533 |
| 5 | 1.699 / 1.834 | 1.927 |
| 6 | 2.127 / 2.285 | 2.452 |
| 8 | 3.233 / 3.018 | 3.409 |

**Fit: about 0.08 + 0.36 n ms**, which is about 55 GB/s of DRAM. An expert computed on the rig's CPU costs 0.36 ms, against about 0.85 ms to upload it to the cards (production's measured stall per replayed load). So the adjacent idea of evaluating RAM-held experts on the host is about 2.4× cheaper per expert than loading them. It would compete with the loader for DRAM bandwidth. Not pursued here.

### Where the plan's arithmetic does not survive

The plan's own figures reproduce exactly from its inputs (6.83 and 5.79 tok/s, holding while R ≤ 0.95 / 1.23 ms). These are the differences:

1. **The max is per layer-token.**
   - The plan's `T0 + 69 × max((1 − f) S, t_remote)` on averages overstates the split. The rig's local loads and the member's experts are anti-correlated within a layer-token, so the round trip is exposed wherever the member takes most of a token's experts.
   - Fed my own f and n, the plan's formula gives 6.15 tok/s for production at R 0.2 and 0.5. Summed layer-token by layer-token it gives 5.21 and 4.96.
   - **The plan's plateau ("5.8 while R ≤ 1.2 ms") does not exist.**
2. **The member evaluates more experts than the plan counted:** 4.2 a layer-token at 12 slots (3.7 at 17), not f × loads = 3.3 (2.7). It evaluates every chosen expert of its set, including ones the slots would have served. c(n) is 0.98 ms, not 0.81.
3. **The exchange is 24 KiB each way, not 16 KB** (n_embd 6,144, not 4,096). On the LAN that is +0.065 ms against rung 0's 16 KiB reading.
4. **96 GiB holds 5,140 experts, not 5,143.** One expert is 20,054,016 bytes (19.125 MiB), not 20.04 MB.
5. **The rung-2 trace is not "1,112 tokens × 69 layers".** It is 76,640 requests: the last layer is absent for the 88 prompt tokens.
6. **Under a lean, `fill_route_lean` marking the Mac's experts (the plan's build list) is the slow choice at the plan's c(n).**
   - It puts 5.8 to 6.3 experts a layer-token on the member. Against production lean 1 it then wins only at R < 0.59 ms; against bench lean 1, at no R.
   - Not marking them wins up to R 1.70 ms (production lean 1) and gives 8.23 tok/s at the LAN.
   - The plan's 5.B bars, stated in t_remote (about 2 ms and 1.3 ms), still hold. What fails is the assumption about n inside them.
   - It should be a switch that rung 4f settles: favoured buys quality, not speed.
7. **"Level with today at R = 3 ms"** is 2.6 to 2.7 ms against the bench and 3.4 to 3.5 ms against production.
8. **f = 0.55 "upper-ish" survives, with the opposite sign of error:** held out and closed loop it is 0.58. In-sample it is 0.65, and the bench's reference prompt is the logged text, so a rung-4c run on it is in-sample.

### Reproduce

From the worktree, with `.venv/bin/python`, at most 8 threads:

    L=/mnt/rockolmo2/cleanup_20261221/moe_stripe/routing/n1024.bin
    M=/mnt/stream/mimo-v2.6-pro-rl
    O=~/tmp/rig_mac_split_20261222/rung1
    R1="nice -n 10 ionice -c3 python dev/moe_stream/split/rung1.py"
    OMP_NUM_THREADS=8 $R1 prep --model $M --log $L --out $O       # logits + replica (6 s)
    OMP_NUM_THREADS=1 $R1 grid --model $M --log $L --out $O       # 192 replays, 8 workers (40 s)
    OMP_NUM_THREADS=1 $R1 lean --model $M --log $L --out $O       # 22 replays (10 s)
    $R1 predict --log $L --out $O --rtt $O/inputs/rung0_lan_run1.json
    $R1 placed  --log $L --out $O --placement $O/mimo-v2.6-pro.split-96g.json --rtt $O/inputs/rung0_lan_run1.json
    $R1 report  --log $L --out $O
    python dev/moe_stream/split/placement.py --model $M --log $L --budget-mib 98304 --slots 12 \
        --policy misses --allocation uneven --out $O/mimo-v2.6-pro.split-96g.json
    python dev/moe_stream/split/trace.py --placement $O/mimo-v2.6-pro.split-96g.json --log $L --model $M \
        --norm-weights yes --out $O/trace/mimo-v2.6-pro.split-96g.trace.bin

`inputs/rung0_lan_run1.json` is a copy of rung 0's `results/lan_run1.json` (2026-12-22 14:23 to 14:26), taken so that later rung-0 runs cannot move this prediction.

## Rung 1d: a placement for texts it has not seen (2026-12-22)

**Why.** The first card window ran 6.05 tok/s on the text the placement was ranked on and 4.13 on another (registered: 5.09). On the other text the member took 29 % of the expert uses, not 57 %, and
the loads fell by 35 %, not 59 %. The replay gives the rig's own counts on both texts (experts a visit 2.327 against 2.33 counted, 4.590 against 4.597; tok/s 4.20 against 4.13, 5.87 against 6.05), so the
cause is the ranking and nothing in the split.

**The texts.** Twenty, 57,000 tokens, 39,000 of them generated text that counts: MiMo's own recorded turns in Ouroboros's tier arms (planning, code, design, goals, critique), documentation, repository code, an
encyclopaedia article, the two texts of the window. `routing_reader.cpp` reads them on the Mac in passes of 2,048 tokens, at 10 to 12 tokens a second; no card was needed.

**Held out across texts.** A group is one topic or one run of the arms. Each text is scored by a placement ranked on the other groups only (every group the same weight, 96 GiB, 12 slots). "Old" is the placement of the
first window; "own" is ranked on the text's own group, the ceiling.

| text | group | tokens | loads a visit, alone | saved: old | held out | held out, even | turns only | own | tok/s: alone | old | held out | own |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| window_mineral | mineral | 1024 | 5.55 | 64.9 % | 36.6 % | 36.4 % | 36.1 % | 60.8 % | 2.99 | 5.87 | 4.47 | 5.64 |
| mineral_long | mineral | 2047 | 5.65 | 39.2 % | 35.8 % | 35.4 % | 34.7 % | 56.9 % | 2.95 | 4.54 | 4.38 | 5.41 |
| window_code | window code | 256 | 5.96 | 35.2 % | 44.2 % | 43.8 % | 44.0 % | 64.5 % | 2.81 | 4.20 | 4.60 | 5.67 |
| build_a_think | build A | 3000 | 6.15 | 31.8 % | 52.5 % | 52.6 % | 53.5 % | 55.6 % | 2.73 | 3.95 | 4.95 | 5.11 |
| build_a_code | build A | 3000 | 6.14 | 26.6 % | 42.4 % | 42.5 % | 43.0 % | 44.4 % | 2.74 | 3.74 | 4.42 | 4.53 |
| build_b_think | build B | 3000 | 6.04 | 30.8 % | 47.4 % | 47.3 % | 47.9 % | 51.4 % | 2.78 | 3.97 | 4.72 | 4.93 |
| build_b_code | build B | 3000 | 5.93 | 23.7 % | 35.5 % | 35.5 % | 35.8 % | 54.3 % | 2.82 | 3.73 | 4.22 | 5.14 |
| design_x | design X | 3000 | 6.10 | 31.8 % | 51.4 % | 51.4 % | 52.7 % | 57.4 % | 2.75 | 3.97 | 4.89 | 5.18 |
| design_h | design H | 3000 | 6.11 | 33.1 % | 54.0 % | 54.0 % | 55.3 % | 58.9 % | 2.75 | 4.03 | 5.03 | 5.25 |
| design_b | design B | 3000 | 6.19 | 33.2 % | 53.1 % | 53.2 % | 54.4 % | 57.7 % | 2.72 | 3.99 | 4.94 | 5.16 |
| critique_a | build A | 1886 | 6.28 | 32.5 % | 53.6 % | 53.5 % | 54.6 % | 57.3 % | 2.68 | 3.91 | 4.92 | 5.10 |
| setup_b | setup B | 3000 | 6.21 | 32.0 % | 46.6 % | 46.6 % | 47.3 % | 55.8 % | 2.71 | 3.93 | 4.59 | 5.04 |
| goals_x | goals | 1039 | 5.68 | 33.7 % | 47.1 % | 46.7 % | 46.5 % | 58.4 % | 2.93 | 4.29 | 4.91 | 5.41 |
| goals_h | goals | 899 | 5.89 | 31.3 % | 49.0 % | 48.8 % | 49.2 % | 61.1 % | 2.84 | 4.07 | 4.87 | 5.50 |
| session_b | steps B | 458 | 6.15 | 33.0 % | 50.3 % | 50.1 % | 50.2 % | 62.0 % | 2.73 | 4.00 | 4.80 | 5.44 |
| docs | docs | 2047 | 5.93 | 35.7 % | 39.1 % | 39.0 % | 37.9 % | 56.1 % | 2.82 | 4.22 | 4.37 | 5.18 |
| lean_prose2 | docs | 2047 | 5.95 | 35.4 % | 39.7 % | 39.4 % | 38.5 % | 55.2 % | 2.82 | 4.20 | 4.39 | 5.12 |
| repo_code | repo code | 2047 | 5.95 | 27.6 % | 33.1 % | 32.9 % | 33.0 % | 51.1 % | 2.82 | 3.88 | 4.10 | 4.96 |
| lean_code2 | repo code | 2047 | 5.76 | 31.4 % | 34.0 % | 33.7 % | 32.9 % | 53.3 % | 2.90 | 4.14 | 4.23 | 5.17 |
| wiki | wiki | 2047 | 5.20 | 28.7 % | 29.0 % | 28.2 % | 27.9 % | 59.0 % | 3.17 | 4.34 | 4.36 | 5.77 |

| mean over the groups | alone | old | held out | own |
|---|---|---|---|---|
| loads saved, all | | 33.4 % | **44.4 %** | 57.5 % |
| loads saved, MiMo's own turns | | 31.6 % | **49.3 %** | 57.1 % |
| tok/s, all | 2.82 | 4.14 | **4.64** | 5.28 |
| tok/s, MiMo's own turns | 2.76 | 3.98 | **4.80** | 5.18 |
| the member's share of the uses, all | | 27 % | **38 %** | 54 % |

- **For what the server is for, MiMo's turns in Ouroboros, the new ranking is worth +21 %** over the old one (4.80 against 3.98). On other prose and code it is level with the old one on average: up on the window's code text (4.60 against
  4.20), down on the mineral texts, which the old one was ranked on.
- Ranking on the turns alone is no better for the turns (44.5 % against 44.4 % over all), and the same count a layer is 0.2 points worse than the uneven one. So: every group, uneven.
- Every text's own ranking still saves 13 points more. What it would take to get some of that is rung 1e.

**The placement.** `llmvp/split_placements/mimo-v2.6-pro-rl.b17072674360.96g.json` (moved there on 2026-12-23): hash `sha256:44f1570309fd3191e5676f0724eb58cce88593dac5c492a0c4cc54e509e7665f`, 5,140 experts, 51 to 115 a layer, 2,114 of them also in the old one (`866e37bb`, kept in
`~/tmp/rig_mac_split_20261222/rung1/`). Ranked on the fifteen texts that no window uses; a rerun gives the same bytes. The member must be started again with it: the handshake compares the hash.

**Records:** `~/tmp/rig_mac_split_20261222/rung1d/`.

## Rung 1e: other ways to rank, a set that moves, a scheduler over devices, a trained predictor (2026-12-22, offline; nothing built)

Held out across rung 1d's texts, 12 slots, 96 GiB. Expectations were written first (`~/tmp/rig_mac_split_20261222/rung1e/EXPECTED.md`). Two clocks: `rung1d.py`'s (every load costs the same) and
`rung1e_devices.py`'s, with separate clocks for the links, the drives and the member, three constants fitted to seven measured figures: speeds within 6 %, one knob of the guessing paths within about 4 points.
**Differences under about 4 % between policies are not readings.**

### What to rank by: card misses stay

| ranked by | loads saved | tok/s | uses held | gate weight held | output norm held |
|---|---|---|---|---|---|
| **misses** | **44.4 %** | **4.64** | 38.3 % | 40.1 % | 37.0 % |
| uses | 41.9 % | 4.45 | 40.2 % | 41.8 % | 40.4 % |
| gate weight | 41.5 % | 4.44 | 39.4 % | 43.8 % | 41.1 % |
| output norm (REAP) | 38.4 % | 4.32 | 36.0 % | 39.5 % | 50.8 % |

Under a favoured lean of 1 the gate weight does keep the most router weight, for +0.66 % of perplexity against +0.71 % by misses (rung 1's curve): the logs agree with the expected order, and the difference is far under what the
lean stage can see. The output norm was read in the same pass as the routing.

### A member whose set moves

| the member | tok/s | against today | demand loads | asks none | worst text | best text |
|---|---|---|---|---|---|---|
| today | 4.46 | +0.0 % | 2.67 | 8.9 % | +0.0 % | +0.0 % |
| ranked on the text itself (the ceiling of a set that moves) | 5.21 | +16.9 % | 1.91 | 1.5 % | +3.9 % | +31.7 % |
| the section, 2 and 3 ahead | 4.85 | +8.8 % | 2.14 | 1.7 % | +6.4 % | +11.9 % |
| the set follows the session | 4.93 | +10.6 % | 2.18 | 2.6 % | +1.3 % | +24.6 % |
| both | 5.16 | +15.6 % | 1.83 | 0.6 % | +6.0 % | +30.5 % |

- **The session's clock** (rung1e.Session): the rig ranks by the across-texts table plus the running text's own misses and names swaps every 32 tokens. It moves 5 to 6 experts a token, a tenth of what the drive can read, holds 52 % of the uses
  after 128 to 256 tokens (static 38 %, the text's own ranking 55 %), and stays there. Seeding it from the prompt is no better.
- **The lookahead's clock**: one expert takes 3.2 ms from the Mac's drive at best and the drive gives 345 a second, so a guess one layer ahead is never in time and two ahead just is. Guesses are right 74 / 63 / 56 % at 1 / 2 / 3 ahead.
  6 or 12 GiB of swap slots are the same.
- The working set drifts: the best set of one 256-token stretch covers 40 to 57 % of the next one's misses, 29 to 44 % of those eight stretches on, and another text's 23 to 34 %.

### The shape that is built, and what it is worth by kind of text

Swaps inside a layer, so that the member reads the new expert into the old one's slot (`FOLLOW.md`). The simpler clock (`rung1d.py`: every load costs the same), static set against following:

| variant | all texts, tok/s | gain | MiMo's own turns | gain | their first 256 tokens | other text, gain | uses held | swaps a token |
|---|---|---|---|---|---|---|---|---|
| static | 4.62 | +0.0 % | 4.79 | +0.0 % | +0.0 % | +0.0 % | 38 % | 0.0 |
| as built | 5.07 | +9.7 % | 5.05 | +5.6 % | +2.6 % | +16.4 % | 51 % | 6.5 |
| any layer for any other | 5.08 | +10.0 % | 5.06 | +5.7 % | +2.7 % | +16.9 % | 51 % | 6.4 |
| every 8 | 5.10 | +10.3 % | 5.08 | +6.0 % | +3.4 % | +17.2 % | 52 % | 7.0 |
| every 32 | 5.02 | +8.7 % | 5.02 | +4.8 % | +1.1 % | +15.0 % | 50 % | 5.1 |
| prior 64 tokens | 5.07 | +9.7 % | 5.04 | +5.3 % | +2.2 % | +17.0 % | 52 % | 7.4 |
| prior 512 | 5.03 | +8.9 % | 5.04 | +5.3 % | +2.0 % | +14.6 % | 49 % | 5.0 |
| half-life 256 | 5.06 | +9.5 % | 5.05 | +5.5 % | +2.5 % | +15.9 % | 51 % | 7.9 |
| half-life 1024 | 5.07 | +9.6 % | 5.05 | +5.5 % | +2.6 % | +16.4 % | 51 % | 5.7 |
| margin 0.5 | 5.07 | +9.6 % | 5.05 | +5.5 % | +2.4 % | +16.3 % | 51 % | 8.0 |
| margin 2 | 5.07 | +9.6 % | 5.05 | +5.5 % | +2.4 % | +16.1 % | 51 % | 4.8 |
| at most 128 a stretch | 5.06 | +9.5 % | 5.05 | +5.5 % | +2.1 % | +15.9 % | 51 % | 5.5 |
| ranked by uses | 4.99 | +8.0 % | 4.99 | +4.3 % | +0.5 % | +13.8 % | 56 % | 6.1 |

The clock with devices (`rung1e_devices.py`, commits every 32 tokens, texts of each kind pooled):

| | MiMo's own turns in Ouroboros | other text |
|---|---|---|
| the set follows the session | **+7.1 %** | **+16.7 %** |
| the section, 2 and 3 ahead | +7.6 % | +10.3 % |
| both | +11.7 % | +22.1 % |
| the ceiling of a set that moves (ranked on the text itself) | +11.6 % | +24.6 % |

- The gain on the turns is smaller because the across-texts placement already fits them.
- **Warming the set from the prompt is not worth building.** On the 12 texts with a prompt, the first 256 generated tokens ran at 4.97 tok/s with the static set, 5.09 following from cold with commits every 32, 5.13 with commits
  every 16, and 5.13 with the best of seven warmings (the prompt's last 256 tokens at a quarter weight). The full weight of a prompt makes it worse: what a prompt routes to is not what the answer routes to. The logs
  hold only the last 450 to 1,500 tokens of each prompt.

**Built and tested on CPUs** (tree `split-follow`, OLMoE, `follow_rung.py`; the real `split-member` on the CPU): the tree's choice equals the replay's on all 20 texts, 235,000 swaps; swapped experts answer bit for bit as placed ones do, and
the others do not change while it reads; a new process, a second session, an interleaved sequence and two sessions forked onto one seat all repeat bit for bit; a lost member is named. No card and no Metal yet.

### The lookahead as a scheduler over devices

| policy | tok/s | against today | demand loads | saved | ahead: sent, right | to RAM | section: sent, right | member's experts | asks none | its turn, ms | waited for after the loads, ms | stall, ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no member, no guesses | 2.62 | -41.3 % | 5.75 | 0 % | 0.00, 0.00 | 0.00 | 0.00, 0.00 | 0.00 | 100.0 % | 0.00 | 0.00 | 4.96 |
| no member, today's guesses | 2.86 | -35.9 % | 4.97 | 14 % | 0.94, 0.87 | 1.53 | 0.00, 0.00 | 0.00 | 100.0 % | 0.00 | 0.00 | 4.49 |
| 1. today | 4.46 | +0.0 % | 2.67 | 54 % | 0.75, 0.66 | 0.96 | 0.00, 0.00 | 2.97 | 8.9 % | 1.14 | 0.18 | 2.67 |
|    no guesses | 4.03 | -9.7 % | 3.27 | 43 % | 0.00, 0.00 | 0.00 | 0.00, 0.00 | 2.97 | 8.9 % | 1.14 | 0.12 | 3.02 |
| 4. the hottest on the member (by uses), today's guesses | 4.25 | -4.7 % | 2.84 | 51 % | 0.74, 0.65 | 0.99 | 0.00, 0.00 | 3.07 | 9.6 % | 1.13 | 0.20 | 2.83 |
| 4. the hottest 12 a layer left to the cards by name | 4.20 | -6.0 % | 2.95 | 49 % | 0.77, 0.68 | 1.01 | 0.00, 0.00 | 2.61 | 9.7 % | 1.11 | 0.14 | 2.87 |
| 2. his tiers: hottest on the member, a guess slot, RAM, 2 and 3 ahead to a section | 4.54 | +1.7 % | 2.29 | 60 % | 0.54, 0.46 | 0.85 | 1.08, 0.68 | 3.95 | 2.0 % | 1.50 | 0.47 | 2.59 |
| 2. the same, the guess in the cache's slots | 4.56 | +2.1 % | 2.27 | 60 % | 0.53, 0.45 | 0.84 | 1.08, 0.67 | 3.93 | 2.1 % | 1.50 | 0.47 | 2.58 |
|    today + the section (2 and 3 ahead) | 4.85 | +8.8 % | 2.14 | 63 % | 0.53, 0.45 | 0.82 | 1.01, 0.63 | 3.84 | 1.7 % | 1.43 | 0.40 | 2.39 |
|    today + the section (1 to 3 ahead) | 4.85 | +8.8 % | 2.14 | 63 % | 0.53, 0.45 | 0.82 | 1.01, 0.63 | 3.84 | 1.7 % | 1.43 | 0.40 | 2.39 |
| 3. arbiter, rig only | 4.39 | -1.5 % | 2.73 | 53 % | 0.82, 0.61 | 2.26 | 0.00, 0.00 | 2.97 | 8.9 % | 1.14 | 0.18 | 2.72 |
| 3. arbiter with the section | 4.81 | +7.7 % | 2.13 | 63 % | 0.69, 0.46 | 2.02 | 1.02, 0.63 | 3.85 | 1.6 % | 1.44 | 0.42 | 2.42 |

- **The operator's tiers** (his order: likeliest overall on the member, then the cards, then RAM, two and three ahead to a section of 6 GiB on the member): +2 %. The cards have no spare slot at 12 / 114,688, so "extra slots" is modelled
  both ways: one of the 12 kept for the guess, and the guess taking the coldest slot (today's). They are level. A wrong upload costs 0.85 ms of the links and a slot's coldest expert.
- **What costs him the gain is the stable part.** With the hottest on the member (ranked by uses) the cards' slots hold cooler experts and there are more loads: -4.7 % by itself. Its turn is not longer; the
  share of visits that ask it nothing is about the same, 9 to 10 %.
- **His section is the gain:** on today's ranking it is worth +9 %, and with it only 1.7 % of visits ask the member nothing.
- **One arbiter instead of the two quotas is worth nothing on the rig alone** (-1.5 %, inside the error). There is no idle link time to place anything in. That agrees with the knob changes that came out level before.
- What each needs: the arbiter, rig only, no protocol change. The section: the lookahead 2 and 3 ahead in the graph (two matrix products of 384 x 6,144 a layer; charged here at 0.01 ms a layer each, not measured), a message a layer with the
  reads asked for, a pool on the member with its own drive threads, `holds` on the rig as of a layer visit, and a rule that an expert asked for counts as held from that visit on, the member waiting for a late read: then the same text gives the same run.

### A trained head that predicts experts: the bound

"Perfect" names every expert; at a lower accuracy that share of the eight is right and the rest are experts drawn by how often the layer uses them, with no sense of which guesses are good. So the lower rows are harsher
than a real head, which would rank its guesses. Section: 6 GiB. Tok/s held out across texts; today is 4.51 (split) and 2.87 (alone).

| what it feeds | lead, layers | perfect | 90 % | 80 % | 74 % | 63 % | 56 % |
|---|---|---|---|---|---|---|---|
| the rig's links, no member | 1 to 69 | +2 % | | | | | |
| the rig's links | 1 | +6 % | +2 % | -1 % | -2 % | -5 % | -6 % |
| the rig's links | 3 to 20 | +7 to 8 % | +3 % | 0 % | -2 % | -4 % | -6 % |
| the rig's links | a whole token | +13 % | +7 % | +2 % | 0 % | -3 % | -5 % |
| the member's section | 1 | +5 % | +5 % | +4 % | +4 % | +4 % | +4 % |
| the member's section | 3 to 20 | +16 % | +15 % | +14 % | +13 % | +11 % | +10 % |
| the member's section | a whole token | +17 % | +15 % | +14 % | +13 % | +11 % | +10 % |
| both | 3 to 20 | **+31 %** | +25 % | +19 % | +16 % | +10 % | +7 % |
| both | a whole token | **+47 %** | +35 % | +25 % | +21 % | +13 % | +9 % |

Idle link time, ms a token (computed by the clock, loads at 0.85 ms):

| text | machines | ms a token | the links idle |
|---|---|---|---|
| the window's code text | rig alone | 352 | 2 |
| | split, the first window's placement | 243 | 13 |
| | split, the new one | 223 | 23 |
| the reference text | rig alone | 328 | 4 |
| | split, the first window's placement | 175 | 56 |
| | split, the new one | 229 | 18 |

- **On one machine a perfect predictor is worth 2 %:** the links are never idle.
- **For the section the free lookahead is nearly enough:** +9.6 % at two and three ahead against +16 % for a perfect head, because the drive's 345 experts a second are the limit. More lead than three layers buys nothing.
- **A head is worth building only if it feeds both,** and is right about 80 % of the time three or more layers ahead, where the free lookahead is at 56 %: about +19 % against the section's +9.6 %. A whole token ahead at 74 % would do the same.

**What a trained head reaches: linear probes** (`rung1e_probe.py`: 16 texts, 40,688 tokens, 11 groups; six source layers' router inputs; ridge on 1,024 directions; held out across texts). "Free" is the lookahead, "both" gives the probe the
free scores too. The share of the eight experts named, mean over the source layers (4, 16, 32, 48, 60, and 69 for the next token):

| ahead | source layers | free | probe | both | free, first guess | both, first guess |
|---|---|---|---|---|---|---|
| 1 | 5 | 74 % | 54 % | 73 % | 94 % | 97 % |
| 2 | 5 | 67 % | 53 % | 69 % | 92 % | 96 % |
| 3 | 5 | 50 % | 48 % | 62 % | 79 % | 94 % |
| 5 | 5 | 43 % | 45 % | 55 % | 68 % | 88 % |
| 8 | 5 | 34 % | 44 % | 50 % | 52 % | 81 % |
| 12 | 4 | 27 % | 39 % | 43 % | 49 % | 71 % |
| 20 | 4 | 12 % | 31 % | 32 % | 22 % | 59 % |
| next token, layer 1 | 1 | 2 % | 29 % | 29 % | 2 % | 39 % |
| next token, layer 2 | 1 | 2 % | 30 % | 30 % | 2 % | 42 % |
| next token, layer 3 | 1 | 2 % | 30 % | 30 % | 2 % | 42 % |
| next token, layer 5 | 1 | 2 % | 31 % | 31 % | 2 % | 43 % |
| next token, layer 9 | 1 | 2 % | 30 % | 30 % | 2 % | 41 % |

- **No linear head comes near 80 % three layers ahead:** 62 % against the free lookahead's 50 %. With 12 texts it was 61, so another 14,600 tokens bought one point. By the bound above that is worth nothing for the section, which the drive limits, and about nothing for both. One token ahead is
  30 %; how much of that is only each layer's most-used experts was not measured.
- The mean hides where it helps: from layer 16 the free lookahead names 44 / 31 / 16 % at 1 / 2 / 3 ahead and the probe with it 76 / 75 / 55 %; from layer 32 on it adds nothing up to three ahead. The free lookahead is weak where the layers' inputs still
  change a lot.
- A larger or non-linear head was not tried.

## Rung 3: the tree's rig side, end to end on gate models (2026-12-22, work package P6)

The full record is `~/tmp/rig_mac_split_20261222/rung3/RESULTS.md`; the harness is `rung3.py` with `rung3_driver.cpp` and
`mock_experts.py`. CPU only. The tree was branch `split-rig` (`70439c8d9`). Both machines' tree is now branch `split`
(`ae7870dee`), kept here as `stream_split_66c7a780f.patch` against the streaming tree's `66c7a780f`; when it is merged there,
`../ds41_port/stream_e5cd6e34b.patch` is regenerated and this file goes.

| line | result |
|---|---|
| switch off | logits bit-identical to the unpatched tree |
| refusals | 10 ways by name, before the weights load |
| correctness, 1,024 forced positions | inside the control (the same model with F32 experts) and an injected fault caught, in both environments. The plan's literal line (KLD 0.007, no clear flip) is missed narrowly, as the control misses it: 0.0030 with one flip at a margin of 0.75; 0.0080 with none |
| layer 0 in one arithmetic | the joined output equals the local one to 2.6e-7 |
| lost member | 13 faults: `llama_decode` returns -4, the process stays up, the context holds the completed tokens |
| two runs | bit-identical, with a lean too |
| the join under tensor split (gpt-oss-20b, two CPU RPC devices) | two devices equal one to 1.0e-7; the same 305 all-reduces with the member as without |
| the rig's cost an exchange | under 0.05 ms above the member's own time on loopback, 7 us of it on the decode thread |

### With the real member (`rung3_real.py`; the record is `~/tmp/rig_mac_split_20261222/rung3_real/RESULTS.md`)

The rig on its CPU, `split-member` on the Mac's GPU, OLMoE on both, over the direct link, one tree commit. Every line passes, judged as the operator ruled (2026-12-22): the control rule
and the layer 0 check are the pass lines, the plan's literal KLD line is recorded.

- **Layer 0 with the real member equals layer 0 with the mock to 3.2e-7; two experts exchanged in the member's file read 0.59.** The model's fingerprint cannot see that exchange.
- An exchange costs 0.71 ms p50, 1.28 p99 at OLMoE's 8 KB: 0.41 the member's own, 0.31 wire and framing.
- One member outlived a rig that finished and one that was killed; LLMVP's preflight and then its loader were served by one member on one port.
- The launchd launch works since the operator granted the Local Network permission.

## Rung 4, the second window and the lean stage (2026-12-23, 00:05 to 04:35)

Placement `44f15703`, bundle `moe-stream-split`, `rung4_night.sh`: all four steps passed the first time. Records: `~/tmp/rig_mac_split_20261222/rung4/window2-*`, `lean/44f1570309fd/`.

### 4c: every arm inside its band

12 slots, 114,688, micro-batches of 512, 256 tokens:

| arm | tok/s | registered | experts a visit, asks none | ms a token waiting for the member after the loads |
|---|---|---|---|---|
| alone: unseen, reference | 2.89, 2.88 | 2.9, 2.95 | | |
| **split, unseen** (twice, bit-identical) | **4.71, 4.79** | 4.45 | 2.67, 7.6 % | 8.7 |
| split, the code text (4.13 on the old placement) | 4.52 | 4.55 | 3.00, 7.2 % | 8.1 |
| split, reference (6.05 on its private placement) | 4.64 | 4.7 | 2.50, 12.3 % | 8.2 |
| upload ahead from the top 8 | 4.76 | 4.5 | | 10.3 |
| no guesses: unseen, reference | 4.22, 4.18 | 4.0, 4.2 | | 6.3, 6.1 |
| bench: 17 slots, one token a pass | 5.03 | 5.0 | 2.23, 16.3 % | 8.3 |

- **The split is worth +64 % on a text nobody ranked** (4.75 against 2.89) and +61 % on the reference. The placement ranked on many texts did what the replay said.
- The two guessing paths are worth 12 % and 11 % in the split. Taking the upload ahead from the top 8 is inside the spread of the two identical runs: nothing.

### The lean, with the member in reach

17 slots, one token a pass, windows of 512. Speeds (tok/s) on code2 / prose2 / reasoning2; the perplexity change is against this machine's exact logits, first as registered (pooled by inverse variance), then the mean of all 22 chunks
with each chunk the same weight and its error from the spread of the chunks (`lean/chunks.py`).

| arm | tok/s | registered, code2 / prose2 | change, pooled | by text | change, every chunk the same | KLD by text |
|---|---|---|---|---|---|---|
| alone, exact | 3.71 / 3.51 / 4.05 | 3.5 / 3.4 | | | | |
| split, exact | 5.20 / 5.32 / 5.84 | 5.0 / 5.1 | -0.10 ± 0.12 % | -0.37, +0.29, -0.09 | -0.05 ± 0.24 % | .010, .030, .003 |
| alone, 0.5 | 7.09 / 6.27 / 7.74 | 6.3 / 5.8 | -0.02 ± 0.16 | -0.07, +0.35, -0.02 | +0.09 ± 0.24 | .022, .068, .006 |
| not favoured, 0.5 | 8.55 / 8.41 / 9.63 | 7.9 / 7.7 | +0.12 ± 0.18 | -0.15, -0.82, +0.21 | -0.30 ± 0.24 | .024, .068, .006 |
| **favoured, 0.5** | **9.09 / 9.07 / 10.05** | 7.3 / 7.3 | +0.26 ± 0.19 | -0.25, +0.20, +0.33 | +0.07 ± 0.26 | .025, .063, .006 |
| alone, 1 | 10.30 / 8.75 / 11.08 | 8.8 / 7.7 | +0.39 ± 0.24 | +1.38, +0.32, +0.23 | +0.68 ± 0.45 | .041, .099, .011 |
| not favoured, 1 | 11.44 / 10.79 / 12.88 | 9.9 / 9.3 | +0.41 ± 0.22 | +1.56, +1.55, +0.21 | +1.18 ± 0.55 | .040, .105, .010 |
| favoured, 1 | 11.32 / 11.01 / 12.38 | 7.9 / 7.8 | +0.34 ± 0.21 | +0.87, +1.61, +0.23 | +0.96 ± 0.43 | .040, .096, .009 |

**The registered pooling is the wrong summary here.** reasoning2 has a perplexity of 1.15: its tokens are nearly certain, so a lean can hardly change them and its error is small. By inverse variance it carries 88 % of the favoured lean 1
figure. The pooled +0.4 % is reasoning2's.

**What the data say** (differences paired chunk by chunk, 22 chunks):

| | perplexity, points | KLD |
|---|---|---|
| favoured less not favoured, lean 1 | -0.22 ± 0.43 | -0.0037 ± 0.0026 |
| favoured less alone, lean 1 | +0.28 ± 0.47 | -0.0019 ± 0.0020 |
| favoured less not favoured, lean 0.5 | +0.37 ± 0.26 | -0.0012 ± 0.0015 |
| favoured less alone, lean 0.5 | -0.02 ± 0.24 | -0.0009 ± 0.0016 |
| favoured 0.5 less split exact | +0.12 ± 0.32 | +0.0185 ± 0.0037 |
| favoured 1 less favoured 0.5 | +0.89 ± 0.46 | +0.0179 ± 0.0030 |

- **The registered answer is wrong:** favouring the member was to win back 1.3 points of lean 1's cost. It wins back 0.2 ± 0.4; 1.3 is 2.5 errors away. A saving of up to about 1 point is still possible, and so is none. Router weight kept, read
  through a curve of two points, does not predict the cost.
- **They cannot order the three lean 1 arms, nor the three at 0.5.** By either measure the three are the same within the error.
- **They can tell lean 1 from lean 0.5** by KLD (6 errors) and hardly by perplexity (1.9).
- They cannot call any lean "exact": every lean's KLD is above the split's own arithmetic by 5 errors or more. What lean 0.5 has is no perplexity cost that these texts can see (about ±0.5 points at 95 %).

### Why favouring the member is not slower: the member answers faster when it is asked faster

Rung 2b measured two costs for n experts: 0.76 + 0.054 n ms with 2 ms between requests, and **0.30 + 0.044 n back to back** (the Mac's GPU slows down between requests). The lean table was registered with the first. Under a favoured lean the
requests come every 1.3 ms, and the second is what was read: 0.50 ms for 4.4 experts (0.49 by the formula), against 0.99 registered.

- With round trips of 0.79 ms (p50) in place of 1.30, a favoured lean 1 token loses 35 ms of its registered 127: 11.0 tok/s, against 11.3 read.
- The other arms, those without the member too, came out 14 to 17 % fast at lean 1. That is a stale calibration (the November speeds the loads were scaled to), not the member.
- **What it does to the other predictions.** Exact, at 12 slots, a layer takes 3 ms, the slow formula nearly holds (0.74 read, 0.90 by formula) and most of the turn hides under the loads: 8 to 9 ms a token waiting, 12 by the clock. So the
  prediction for following is low by about 1 to 2 %, the section's by perhaps 3 to 4 % (it was charged 28 ms of waiting). Their order does not change.
- **Under a lean both were never scored.** A favoured lean already sends the routing to what the member holds, so a set that moves may be worth less in speed there. That needs its own replay and card arm.

### One exchange of 2.4 s that was not a timeout

reasoning2, not favoured, lean 1: `t_remote` max 2,419.9 ms, one reply near the deadline, no timeout, deadline 2,000. The client checks the deadline only when it finds nothing to read. A member that is late is found out at 2,000 ms, because the
client's `poll` returns then and nothing is there. So here the client thread itself did not run around the 2,000 ms mark, and when it ran again the reply was already waiting, and was taken. **The stall was on the rig, not on the member or the
link.** What stalled it is not known: the member's log has nothing (its STATS line is not in the saved copy), the system journal has nothing around it, and the split writes no line for a slow reply. A reply that is there is worth taking, so the rule stays;
the split should log a slow exchange with its time and the member's own share. Owed with the next change to the tree.

### The member's drive reading beside it (`drive_beside.py`, 2026-12-23)

| reads asked a second | tok/s | a read, ms p50 / p99 |
|---|---|---|
| quiet, before and after | 4.62, 4.65 | |
| 5 | 4.66 | 6.1 / 6.9 |
| 50 | 4.69 | 4.6 / 7.3 |
| 300 | 4.68 | 4.2 / 12.4 |

The member's own p50 stayed at 0.74 to 0.77 ms. **Reading does not slow it.** (Registered: 1 to 4 % slower at 300. Wrong, and in our favour.) But a read beside the working member takes 4 to 6 ms, not the 3.2 of the quiet machine: at 3 ms a layer a guess two
layers ahead is on the edge, and the section has to be scored again with 4.5 ms before anyone builds it.

### Following, the first card window (2026-12-23, cut short)

The river text, 384 tokens: **fixed 4.91 tok/s, following 5.39: +9.8 %** (registered +10 %). 2.68 experts a layer visit became 3.88; 3,721 swaps in 23 commits, 2,032 of 5,140 experts moved at the end; the decode waited 4.4 ms for reads in all.

The third arm found no member. It had not crashed: it was reading 2,090 experts back, for 6.2 s, and dialled only after that, while a rig waits 2 s for a dial. The CPU rung had not seen it because OLMoE's few dozen moved experts are read back in
a tenth of a second. The rung now has a member with a slow drive, which failed on the old member with the card's own refusal; the member now dials at once and says NOT_READY until the placement is back (tree `e7cbc0d27`).
On the Mac with MiMo's experts: NOT_READY for 1.9 s after 276 swaps, then READY, and all 69 layers answer as before.

### Following, the whole card window (`follow2`, 2026-12-23, 04:53 to 05:12): passed

12 slots, 114,688, exact, 384 tokens, the fixed set and the one that follows in one window:

| text | fixed | follows | gain | registered | experts a layer visit, fixed to following |
|---|---|---|---|---|---|
| the river text (twice, bit-identical) | 4.88 | 5.35, 5.37 | **+9.7 %** | +10 % | 2.68 to 3.88 |
| the window's code text | 4.55 | 5.09 | **+11.9 %** | +7 % | 2.88 to 3.90 |
| a coding request as Ouroboros sends them | 4.66 | 4.80 | **+3.0 %** | +5 % | 3.53 to 4.08 |

9.7 to 10.9 swaps a token; the decode waited 4.4 to 4.9 ms for reads in a whole run. LLMVP booted `mimo-v2.6-pro-split-follow` in 122 s and answered.

**Why the turn gains only 3 %.** Both reasons at once, and the replay shows each (`by_position.py`, held out):

| tokens generated so far | 0-128 | 128-256 | 256-384 | 384-512 | 512-1,024 | 1,024-2,048 | 2,048-3,000 | the first 384 together |
|---|---|---|---|---|---|---|---|---|
| gain, MiMo's own turns | +0.4 % | +5.1 % | +6.4 % | +4.9 % | +5.2 % | +6.6 % | +9.4 % | **+3.9 %** |
| gain, other text | +2.9 % | +12.0 % | +17.1 % | +19.8 % | +21.0 % | | | +9.8 % |

- **The placement already fits those turns:** the fixed member serves 3.5 experts a visit there against 2.7 and 2.9 on the other two texts, so there is less to win.
- **384 tokens is short:** the first 128 are worth nothing (the set has just started to move) and they are a third of the run. The +5 % registered was the figure for whole texts: my error, the replay of 384 tokens says +3.9 %.
- **Real turns are long.** Of the 300,000 tokens MiMo generated in the recorded tier arms (69 turns, median 621 tokens, mean 4,347), 82 % came after the 2,048th of their session. Weighted by where the tokens are, the replay gives **about +8.6 %** exact on that work. It
  has no text beyond 3,000 generated tokens, so four fifths of that figure rests on the last column.

## Following and the section under a favoured lean of 0.5, and with a drive read of 4.5 ms (2026-12-23, offline)

`rung1e_devices.py leaned`: 16 texts, up to 3,000 tokens, held out, 12 slots; the member's time by how soon it is asked again (rung 2b's two formulas); each visit's experts chosen again from the logged logits by the lean. Expectations were written first. **The clock against the lean stage**
(17 slots):

| lean | arm | code2: replay (read) | prose2 |
|---|---|---|---|
| 0.0 | alone | 3.22 (3.71) | 3.15 (3.51) |
| 0.0 | not favoured | 5.07 (5.2) | 4.99 (5.32) |
| 0.5 | alone | 5.75 (7.09) | 5.48 (6.27) |
| 0.5 | not favoured | 8.19 (8.55) | 7.90 (8.41) |
| 0.5 | favoured | 9.13 (9.09) | 8.84 (9.07) |
| 1.0 | alone | 7.96 (10.3) | 7.45 (8.75) |
| 1.0 | not favoured | 10.41 (11.44) | 10.04 (10.79) |
| 1.0 | favoured | 11.04 (11.32) | 10.78 (11.01) |

The arms with the member come out within 11 %, on the low side but for one, the arms without it 10 to 23 % low. So the gains below are to be read, not the speeds, and gains under 4 % are not readings.

| text | lean | the member | tok/s | against its fixed set | demand loads a visit | member's experts | router weight kept | swaps a token |
|---|---|---|---|---|---|---|---|---|
| MiMo's own turns | exact | alone | 2.79 | -40.9 % | 5.12 | 0.00 | 100.00 % | 0.0 |
| MiMo's own turns | exact | fixed set | 4.72 | +0.0 % | 2.48 | 3.50 | 100.00 % | 0.0 |
| MiMo's own turns | exact | follows | 5.04 | +6.8 % | 2.19 | 4.26 | 100.00 % | 6.0 |
| MiMo's own turns | exact | section | 5.02 | +6.4 % | 2.07 | 4.18 | 100.00 % | 0.0 |
| MiMo's own turns | exact | both | 5.26 | +11.5 % | 1.87 | 4.82 | 100.00 % | 5.8 |
| MiMo's own turns | 0.5 | alone | 4.45 | -41.2 % | 2.79 | 0.00 | 96.53 % | 0.0 |
| MiMo's own turns | 0.5 | fixed set | 7.57 | +0.0 % | 0.71 | 4.99 | 98.58 % | 0.0 |
| MiMo's own turns | 0.5 | follows | 7.74 | +2.3 % | 0.59 | 5.73 | 98.63 % | 2.5 |
| MiMo's own turns | 0.5 | section | 7.79 | +2.9 % | 0.55 | 5.39 | 98.70 % | 0.0 |
| MiMo's own turns | 0.5 | both | 7.85 | +3.8 % | 0.48 | 6.06 | 98.74 % | 2.8 |
| other text | exact | alone | 2.95 | -31.5 % | 4.79 | 0.00 | 100.00 % | 0.0 |
| other text | exact | fixed set | 4.31 | +0.0 % | 2.90 | 2.33 | 100.00 % | 0.0 |
| other text | exact | follows | 5.07 | +17.6 % | 2.20 | 3.83 | 100.00 % | 7.2 |
| other text | exact | section | 4.72 | +9.4 % | 2.35 | 3.25 | 100.00 % | 0.0 |
| other text | exact | both | 5.31 | +23.0 % | 1.85 | 4.46 | 100.00 % | 7.0 |
| other text | 0.5 | alone | 4.83 | -31.7 % | 2.50 | 0.00 | 96.86 % | 0.0 |
| other text | 0.5 | fixed set | 7.07 | +0.0 % | 0.99 | 3.77 | 98.65 % | 0.0 |
| other text | 0.5 | follows | 7.70 | +8.9 % | 0.65 | 5.16 | 98.89 % | 3.4 |
| other text | 0.5 | section | 7.50 | +6.0 % | 0.72 | 4.43 | 98.81 % | 0.0 |
| other text | 0.5 | both | 7.87 | +11.2 % | 0.50 | 5.63 | 99.04 % | 3.7 |

- **On Ouroboros's own turns, served with the lean, following is worth +2.3 %, the section +2.9 %, both +3.8 %.** Exact they were +6.8, +6.4 and +11.5 %. The lean already sends the routing to what the member holds: demand loads fall from 2.5 to 0.7 a visit, and what is left to save is little.
- It does not buy quality either: the router weight kept rises by 0.05 (following) to 0.16 points (both), against 1.4 lost.
- On other text following is still worth +8.9 % under the lean, because the fixed set fits it badly.
- With 4.5 ms a read the section is worth +6.4 / +9.4 % exact, not +7.6 / +10.3 %.

**Withdrawn on 2026-12-23, 05:50, after the card window below: the two lines under a lean.** +2.3 % for following read +11.8 % on the cards, so neither it nor the section's +2.9 % is a measured result, and "do not build the section" does not follow from this table. The
case against the section on cost and risk is made apart, below.

### A long turn under the favoured lean (`lean1`, 2026-12-23, 05:28 to 05:39), and what the replay missed

12 slots, 114,688, favoured lean 0.5, 2,048 tokens of a coding turn:

| | tok/s | experts a layer visit | misses a visit | stall a visit, ms |
|---|---|---|---|---|
| fixed set | **7.72** (registered 7.8) | 4.85 | 1.33 | 0.92 |
| following | **8.64** (registered +2 %, -2 to +6) | 6.05 | 0.90 | 0.65 |

+11.8 %, outside the band. 4,385 swaps, 25.9 ms of waiting in all.

- **The two arms did not write the same text.** A lean's routing depends on what is held, so they part at token 88, and each is one text of its own. The +11.8 % is therefore between two texts. Exact arms do not have this problem.
- **The registered +2 % was a mean over texts that hid their spread.** By text the replay gives -0.3 to +10.2 % on MiMo's turns (thinking -0.3 to +3.6, code +10.2) and +1.4 to +14.7 % elsewhere. The band I put on one run was too narrow for that. The card's text is nearly all thinking, though, where the replay
  is lowest, so the spread alone does not explain it.
- **The clock is not the cause:** the loads really fell, by 0.43 a visit, where the replay's mean turn lost 0.12.
- **The feedback is a real gap, of unknown size.** The replay chooses each visit's experts again by the lean and lets the set follow those choices, but from the logits of the exact run: it never sees that a leaned layer changes the next layers' inputs, nor the text. For a fixed set that costs little: the member's share on the
  lean stage's texts replays as 4.06 and 4.03 experts a visit against 3.61 and 4.22 on the cards. With a set that follows nothing has checked it.
- **What the replay can judge under a lean:** a fixed set's share and, roughly, speed. **What it cannot:** any gain from a set that moves, following and the section alike.

`follow_paired.py` settles which it is: each of the two texts forced on the other set, and on the exact split.

**The section, argued without that number.** It would cost a message a layer, a lookahead two and three layers deep in the graph and a read in every layer's time. A read beside the working member takes 4 to 6 ms, two layers under the lean take about 3.5, so its guesses would have to come from three or four layers ahead, where they are right half
the time. And following already takes the member's share to 6 of 8 experts. That is a reason to wait for the paired result, not a measurement.

### The same text on both sets (`paired1`, 2026-12-23): how the registration stands

Favoured lean 0.5, 2,048 tokens, served settings. Text 1 was written by the fixed set, text 2 by the following one; each was forced on the other set and on the exact split.

| | fixed | following | gain (registered +2 to +6 %) | exact split |
|---|---|---|---|---|
| text 1 | 7.724 | 8.315 | **+7.7 %**: above the band | 4.366 |
| text 2 | 8.217 | 8.638 | **+5.1 %**: inside | 4.679 |

| KLD from exact, fixed / following | 0 to 512 | 512 to 1,024 | 1,024 to 1,536 | 1,536 to 2,048 | all, difference |
|---|---|---|---|---|---|
| text 1 | .0250 / .0254 | .0368 / .0317 | .0212 / .0195 | .0279 / .0207 | -0.0034 ± 0.0016 |
| text 2 | .0309 / .0304 | .0318 / .0322 | .0451 / .0454 | .0593 / .0546 | -0.0011 ± 0.0018 |

- **The first 512 tokens: as registered**, within 2 % of each other (registered within 10 %).
- **After them: half right.** Registered 5 to 15 % lower; read 16 % lower on text 1 and 3 % on text 2. Only text 1's total is over two errors from none.
- The first token agrees with the exact split's 94.4 and 94.8 % of the time on text 1, 91.7 and 92.7 % on text 2 (fixed, following).
- So of `lean1`'s +11.8 % about half was the set and the rest the texts: text 2 is faster on either set (8.217 against 7.724 on the fixed one), which is 6.4 % by itself.
- **And the replay was still wrong:** +5 to +8 % on two thinking texts where it gives thinking -0.3 to +3.6 %. What a leaned layer does to the next ones, which it cannot see, is the likely rest. That was not isolated.

### What following costs in perplexity (`cost1`, `cost2`, 2026-12-23)

The lean stage with one more arm: 17 slots, windows of 512, favoured lean 0.5, against the same exact logits (taken again; on code2 they are the recorded ones to 4e-5 in ln PPL, and the check passed on the other two).

| | code2 | prose2 | reasoning2 (run twice) |
|---|---|---|---|
| following: tok/s | 9.01 | 8.80 | 10.01, 10.00 |
| fixed set | 9.09 | 9.07 | 10.05 |
| following without the read-back between windows (computed) | 9.8 | 9.5 | 10.9 |
| following: perplexity change | +0.04 ± 0.53 % | +0.58 ± 0.88 % | -0.03 ± 0.19, -0.06 ± 0.19 % |
| fixed set | -0.25 | +0.20 | +0.33 |
| alone, 0.5 | -0.07 | +0.35 | -0.02 |
| split, exact | -0.37 | +0.29 | -0.08 |
| following: KLD | 0.02461 | 0.06243 | 0.00665, 0.00652 |
| fixed set / alone / split exact | 0.02525 / 0.02241 / 0.00977 | 0.06313 / 0.06849 / 0.03040 | 0.00640 / 0.00626 / 0.00271 |

Over all 22 chunks, each the same weight, paired: following costs +0.22 ± 0.31 % against exact; against the fixed set +0.15 ± 0.37 points and KLD -0.0004 ± 0.0013; against the rig alone at the same lean +0.12 ± 0.36 and -0.0013 ± 0.0015. **No difference that these texts can show.**

- As registered: perplexity within 0.5 points of the fixed set's on every text. KLD was registered the same or a little lower: it is on code2 and prose2, a little higher on reasoning2, and nowhere outside the error.
- Speeds were registered at 9.4 / 9.4 / 10.4 and read lower: I had left out the read-back, 25 to 38 s a text, which the stage's restart at every window causes.
- **The arm does not repeat to the last digit**, as registered.
- The stage says nothing past the 512th token of a session; `paired1` above goes to 2,048.

### The merged build's card gate, and the split through LLMVP (2026-12-23, passed at 09:02)

`split_gate.sh` on tree `7edb408ad`: all four parts passed on the third attempt. The first two were killed by the out-of-memory killer, because other CPU work overlapped the window's 96 GiB cache.

`mimo-v2.6-pro-split-lean05` served by LLMVP (boot 106 s), health read after each turn, every counter as expected:

| turn | tokens | seconds | starts, switches, rewinds | the decode waited for the Mac's reads |
|---|---|---|---|---|
| a long coding turn, a new session | 1,748 | 231.8 (**7.54 tok/s**) | +1, 0, 0 | 22 ms in all |
| its second turn: the set is kept (1,852 experts moved, then 1,818) | 82 | 16.6 | 0, 0, 0 | 1 ms |
| that turn taken back and sent again | 82 | 26.3 | 0, 0, +1 | 1 ms |
| a second session, which waited for the first to end; a prompt of 546 tokens | 402 | 57.0 | +1, +1, 0 | 6 ms: hidden under the prompt |
| a third right after it, a prompt of 14 | 134 | 23.1 | +1, +1, 0 | **850 ms** |

**The long turn read 7.54 tok/s, under the 7.8 to 9.0 registered.**

- **About 3 % of it is the prompt.** LLMVP's time for a turn holds the prompt's last micro-batch: the two short turns, 82 and 134 tokens, fit 7.7 s a turn plus 0.11 s a token. Without that the long turn is about 7.8 tok/s, the band's lower edge. I had registered the card driver's figure, which leaves the prompt out.
- **The rest, 5 to 10 % under the 8.32 and 8.64 of the paired runs, is not explained.** It is another text, and two texts of one prompt differed by 6 % on the same set. It also runs behind a persona of 1,867 tokens and through LLMVP's sampling, neither of which the card driver has. Nothing here separates the three.

## Rung 1h: a first placement from a stock calibration pass (2026-12-23, offline)

`rung1h.py`; outputs in `~/tmp/rig_mac_split_20261222/rung1h/`. For a model with no routing logger: rank by the use counts llama-imatrix writes (`.experts.tsv`), nothing else. Two counts: the placement's own fifteen texts
(98,816 tokens) and a public calibration file (49,152 tokens, held out everywhere). Replay, exact routing, a fixed set unless said; every text group the same.

| ranked by | loads saved, 20 texts | tok/s | MiMo's turns, tok/s | other text, tok/s | the set follows, 20 texts, tok/s |
|---|---|---|---|---|---|
| no member | 0 | 2.97 | 2.90 | 3.08 | |
| chance (one draw) | 23.5 % | 3.72 | 3.64 | 3.85 | |
| **public counts** | 29.6 % | 3.94 | 3.79 | 4.20 | 4.72 (4.80 with a prior of 64 tokens) |
| our uses, held out | 41.9 % | 4.45 | 4.57 | 4.25 | |
| our misses, held out (the shipped rule) | 44.4 % | 4.64 | 4.80 | 4.38 | 5.07 |

The fifteen texts' counts can be scored only on the five texts they do not hold (saved, tok/s):

| ranked by | window_code, wiki | mineral_long, lean_prose2, lean_code2 (each shares a group with a ranked text) |
|---|---|---|
| calibration counts | 34.6 %, 4.36 | 34.9 %, 4.25 |
| our uses, the same fifteen | 34.2 %, 4.32 | 36.8 %, 4.31 |
| our misses, the same fifteen | 36.6 %, 4.48 | 38.3 %, 4.42 |
| public counts | 34.5 %, 4.34 | 31.3 %, 4.09 |

- **Usable, yes; which text matters more than which count.** On text of the workload's kind, counts give what our uses rule gives, 0.1 to 0.2 tok/s under misses. The public file gives little over chance on MiMo's own turns (27.6 against 23.3 % saved).
- **Following makes up most of a poor start:** from the public counts it ends 5 to 7 % under the shipped start, where the fixed sets are 15 % apart. The first 256 tokens stay behind (4.29 to 4.38 against 5.08).
- **It settles early.** The saves labelled 48, 96, 144, 192 chunks hold 40, 88, 136, 184 (the counter saves before the pass in hand is added). Their sets share 80, 88, 94, 99 % with the last one's; the loads saved stay within 1.0 point of its from the first save on, 20,480 tokens. The text is dealt out so that any prefix holds every text; a file in order would not settle so.

**The counts are right.** `routing_reader --chunk 512` read the same tokens in the same chunks on the Mac (one device, no tensor split, no slots): 98.4 % of the uses agree on the last nine chunks (micro-batch 4,096), 97.7 % on the first six (micro-batch 512), no layer under 96.1 %, no layer shifted.
That is agreement of counts, in which opposite errors cancel. The rest looks like rounding between two machines, spread over all layers; not proved.
Over the fifteen texts the correlation with our own counts is only 0.93 a layer: we read half of the tokens, in longer contexts, and two halves of our own texts correlate at 0.85.

**The perplexity of 3,520 is the text, not a fault.** The Mac reads 3,565 on the same six chunks; micro-batch 4,096 printed 3,708 there. They are the openings of user turns (`<|im_start|>user`, then an Ouroboros prompt), two different ones, three times each: 1,328 and 9,571 on the Mac. MiMo gives such text almost no probability.
The run's last nine chunks read 4.1 on the Mac and 4.0 there. So a perplexity over a calibration file with prompts in it says little, and those six chunks are 1,024 different tokens, not 3,072.

### `--dump` and 4a (`dump_check.py`, 2026-12-23)

An eval callback cuts the graph after the tensor it asks for; under tensor split a cut after a partial sum is not all-reduced. On two CPU devices, gpt-oss-20b, 96 forced tokens: with 4a's `l_out-0` the logits are those of a run without a callback, bit for bit, and so is the number of all-reduces (4,560).
The control, `ffn_moe_out-0`, is a partial sum: 95 all-reduces fewer, one a pass, and other logits (KLD 0.13). So what 4a and rung 3's tensor leg recorded stands; no other card run used a callback. **The same on the two cards** (13:25): all three bit for bit, 4,560 all-reduces, and the control differs. PASS.

## Would a better predictor help if it fed only the rig's own guessing? (2026-12-23)

`guess_cards.py` (the first window's expectations, arms and rule are in its header at commit `5e6e067c`) and `guess_driver.cpp`, on tree branch `guess-source` `c3c5069ca`, a checkout and build of its own; the member is built from the same commit. No predictor is built:
an arm's routing is recorded, and the next runs of the same forced text get it as their guesses, whole, or with a head's errors.

- **Drawing the errors evenly would be too harsh, twice.** On five texts of rung 1g the free lookahead one layer ahead has a recall of 0.76, near the best head's at three ahead. It is right 96, 92, 87, 81, 75, 67, 58, 49 % of the time by rank, and an upload takes the first ones; and 46 % of its wrong guesses are experts
  the layer used in the last 16 tokens, so many of them are in a slot, in RAM or on the member and cost nothing. The degraded arm copies both (`head()`), at the head's recall layer by layer. The replay's table for a trained head (rung 1e) did not have the first of these, so its rows below 100 % are probably too low.
- **A layer's row stays known.** A head three ahead has named the next two layers already, so an upload takes the nearest layer that still lacks something, not only the third.
- Rehearsed on OLMoE (CPU, the real member's program): the logits of all ten arms are the same bit for bit; the perfect arms use every load they send ahead, and with the first layers known no layer waits. Under the lean and a set that follows a recording names 93 % of a repeat's experts there. Its speeds mean nothing.

### The first window (`guess1`, 2026-12-23, 16:47): there is room, and the head as modelled loses

Gain over today's guessing, %, with what was registered. Two of four steps ran; every exact arm computes the same bit for bit.

| arm | fixed, exact: turn | unseen | registered | follows, lean 0.5: turn | registered |
|---|---|---|---|---|---|
| off | -9.2 | -10.4 | -8 (-13 to -4) | -8.6 | -4 (-8 to 0): below |
| perfect, 1 ahead | +8.9 | | +4 (+1 to +7): **above** | | |
| perfect, 3 ahead | **+17.5** | **+15.5** | +7 (+3 to +12): **above** | **+9.7** | +4 (+1 to +8): **above** |
| perfect, 5 ahead | +18.7 | | +7 (+3 to +12): above | | |
| 3 ahead + the first ten layers | +18.5 | +16.4 | +9 (+4 to +14): above | +9.4 | +6 (+2 to +11) |
| the head's errors, 3 ahead | -4.8 | -5.1 | 0 (-4 to +5): **below** | -4.5 | +1 (-3 to +5): below |
| today + the token table | -3.6 | | +1 (-2 to +4): below | +0.8 | +1 (-2 to +4) |

Today's own two runs lay 2.7, 0.2 and 2.2 % apart (registered within 1 and 2), so a single arm is good to about 2 %, not to the ± printed beside it. Under the lean the recording named 92 to 94 % of a repeat's experts (registered 90).

- **I had the size of the room wrong by a factor of two.** The replay, and with it the registration, gave a copy only the time in which the links were idle, 23 ms a token. On the cards 127 loads a token ran ahead of their layer (51 today) and the waiting fell from 178 to 128 ms, while the rest of the token grew from 46 to 63.
- **The token boundary is worth nothing** beside a lead of three (+1.0, +0.9, -0.3), and five ahead little more than three (+1.2). Both halves of the coordinator's expectation about the table and mine about the size are out; the direction, a deeper lead, was right.
- **Where the head loses.** Against today it left 28 fewer loads a token to wait for (150 against 178), and still waited as long: 1.23 ms a load waited for, not 1.00. The slots are not the cost: all misses together stayed at 225 a token. The traffic is: 20 uploads a token never used (today 4) and 42 reads (today 18).
- **But wrong names are not the whole of it.** Today + the table sent only 8 wrong uploads a token, 27 more right ones than today, and lost 3.6 % all the same. Either the wide limits do not pay with a lead of one, or the guess source's own code costs something. guess1 cannot tell; the second window has today's guesses through that code (`today.new`).
- **The head was drawn without a look at the slots** (the coordinator's and the probe agent's point): a name already on the card saves nothing, and the confident ones are often there. The second window draws the names to the study's precision among those NOT held.
- The third step never ran: a step called `follow` ran `follow_cards.py`'s inherited one. The script now refuses such a name when it loads.

### The second window: how good must a guess be? (registered 2026-12-23, 17:45, not run yet)

Arms, limits, how the errors are drawn and what is expected: the header of `guess_cards.py`. In short: the head's first 1, 2, 3 names at today's limits and the wide ones, and its names of a chance of 0.8 or more, each beside the lookahead for the next layer; the head one ahead
in the lookahead's place; perfect two ahead; wrong names only among the uploads, only among the reads, and nowhere; and the lookahead itself run two and three layers ahead with its first names only, which needs no head (its real names on this text, from `free_guesses.sh`). With the two steps that did not run.

**The names as drawn against the study's figures** (`precision.json`, 19:25; its five source layers, three ahead; drawn on guess1's recording): right 5.7 of eight against 5.9, not held 5.6 against 5.3, right among those 0.72 against 0.72; at a chance of 0.8, 2.6 names not held and 2.5 right against 2.5 and 2.35; by rank 97, 92, 85, 75, 68, 60, 52, 45 % against
96, 92, 87, 80, 71, 63, 54, 45. One ahead: right among those not held 0.85 against 0.84. Names not on the card are right about as often as all names, so the fear that the confident ones are mostly held ones is not borne out: the head three ahead names 3.8 of the 5.6 experts a layer lacks. The expectations were registered before these figures and stand.
The lookahead's own names on this text, from the Mac: 88 % of its first two are right two ahead and 86 % of its first one three ahead (76 and 76 % on the leaned text).

### The second window (`guess2`, 2026-12-23, 19:41 to 20:12): do not build the head for the rig

**For the operator.** Knowing in advance which experts are needed is worth 14 to 18 % exact and 8 to 13 % as served, if the knowledge is nearly complete. The best head trained so far names 73 % of them three layers ahead, 85 % one ahead. No way of using it that we tried
gains more than 2 %, and most lose 1 to 3. So it is not worth building for the rig's own loading. **What would reopen it:** a predictor that names about 90 % of a layer's experts (for +10 %; about 80 % for +5 %), or one that knows for which layers its names are complete. Feeding the Mac's side is another question; this did not test it.

Gain over today's guessing, %; registered in brackets. Today's own runs lay 0.2 to 1.0 % apart. Every exact arm computes the same bit for bit.

| arm | fixed, exact | as served | follows, exact | fixed, lean 0.5 |
|---|---|---|---|---|
| today's guesses through the new code | -0.3 (-3 to +2) | | | |
| perfect, 2 ahead | +13.7 (+11 to +18) | +7.9 (+5 to +11) | | |
| perfect, 3 ahead | +15.3 (+15 to +20) | | +14.2 (+12 to +19) | +12.6 (+8 to +17) |
| the head 1 ahead, today's limits | +1.9 (0 to +6) | -1.8 (-1 to +5) **below** | +1.1 (0 to +6) | -0.8 (-1 to +6) |
| its first 1 / 2 / 3 names 3 ahead, today's limits | +0.4 / +0.9 / +0.6 (-3 to +5) | | | |
| the same, wide limits | -2.2 / -2.1 / -2.8 (-3 to +7) | 2 names: +0.4 (-2 to +5) | | |
| its names of a chance of 0.8, wide | -1.6 (0 to +8) **below** | +1.2 (-1 to +6) | -1.4 (-1 to +7) **below** | |
| the lookahead 2 / 3 ahead, first names | -2.7 / -2.9 (-3 to +5) | 2: -3.3 (-2 to +4) **below** | | |
| the head's top 8, wide, uploads from the first 4 | -3.0 (-8 to 0) | | | |
| ... wrong names only among the uploads / the reads | -0.6 / -0.8 (-3 to +6) | | | |
| ... no wrong names | +2.6 (+4 to +12) **below** | | | |

All five misses are on the low side: I expected imperfect names to help more than they do, the threshold arm most of all.

**Why partial knowledge buys so little.** `guess_clock.py` replays the recorded routing through the loader's rules with one link and one drive, six constants fitted on this sweep. It gets the counters of all 17 arms to within a few a token (loads sent ahead, used, from the drive) and the perfect arms to 1 point. Its gains are 2.5 to 3.5 points
too high for the arms that add names to the lookahead at the wide limits, and 2 too low for the arm without wrong names; read it to ± 3 points. A token by its account:

| arm | ms | loads | link busy, ms | link idle while a layer waits | link idle while layers compute | gaps with nothing named to send, of 69 | sent ahead, used | in before their layer came |
|---|---|---|---|---|---|---|---|---|
| today | 221 | 232 | 177 | 18 | 18 | 18 | 51, 47 | 8 |
| the head's top 8 | 227 | 248 | 189 | 14 | 15 | 33 | 89, 69 | 59 |
| ... no wrong names | 220 | 235 | 179 | 14 | 19 | 40 | 76, 69 | 62 |
| perfect, 3 ahead | 193 | 225 | 172 | 1 | 12 | 11 | 129, 129 | 81 |

1. **The wait is the link's.** On the cards a copy is in flight for 95 % of all waiting. There is no floor a layer. A load costs its 0.76 ms of the link whenever it is made, so sending it early saves only what the link would have idled. That is all there is to win: about 36 of 221 ms today, half of it while a layer waits for a read from the drive, half while layers compute.
2. **That is why "waited for" and time do not go together.** Without wrong names 21 loads a token fewer were waited for (157 against 178) and the token was 6 ms shorter, not 16: most of the time only moved.
3. **Why only 74 loads were sent ahead, not 127.** Partly my limit. Of the 227 experts a token must load, the head names 155 (68 %), but only 87 (38 %) in its first four places, and uploads were taken from those four. So this arm is not a clean test of "73 % and never wrong". Taking all eight sends 108 by the clock and gains 0.7 points more: the limit is not what sinks it.
4. **The last load matters, for the drive.** One expert not named and not in RAM makes its layer wait 2 ms for a read, with the link idle. The perfect arm removes nearly all of that (18 ms to 1), the head a quarter (to 14). The clock shows it directly: with 70 % named, all right, the gain is +3 % when the gaps are spread over the layers and +7 % when seven layers in ten are complete.
5. **Imperfect names add loads.** Wrong ones: 10 to 20 a token at 0.76 ms. And 7 to 10 a token by a fault of the loader's: a layer that needs a slot may evict an expert it is itself about to use, if that one is cold, as one sent ahead always is. The cards show it: without any wrong name 7 of 74 loads sent ahead were never used.
6. **What the clock does not explain:** the wide limits' loss of 2 to 3 % beside the lookahead. On the cards those arms waited longer for the drive (13 ms a token without a copy in flight, 9 today); what crowds it was not measured.

**How good it would have to be** (the clock, exact, fixed set, up to three ahead, wide limits, all names used; ± 3 points; perfect reads +14.3 there and +15.3 on the cards). Names are missing at random here; the study says those the card lacks are named about as often as the rest.

| share of a layer's experts named | names 100 % right | 90 % | 80 % | 70 % | 100 % right, whole layers or none |
|---|---|---|---|---|---|
| 60 % | -0 | -2 | -3 | -4 | +4 |
| 70 % | +3 | +2 | +1 | -0 | +7 |
| 80 % | +7 | +5 | +4 | +3 | +10 |
| 90 % | +10 | +9 | +9 | +8 | +12 |
| 95 % | +12 | +12 | +11 | +11 | +13 |

- **+5 % takes 76 % named and never wrong, or 83 % with a fifth of the names wrong. +10 % takes 90 to 94 %.** Completeness matters more than precision: from 90 % named on, wrong names cost 1 to 2 points.
- The head stands at 73 % named and 73 % right three ahead, 81 and 81 two ahead, 85 and 85 one ahead (where a deeper lead's gain is not to be had). Put through the clock with all its names and the wide limits it gives -4, 0 and +2 %. So the arms not run would not change the answer, and **no arm is owed**.
- **A repair worth making anyway:** a layer should keep every expert it finds in its slots before it evicts any. It changes no output. By the clock it saves 3 loads a token today, +0.7 %, which is under what a window can show; it would add 2 points or so to any imperfect predictor. **Made the same evening** on tree branch `keep-own-slots` (`cb2e80da0`, off `split`), below; it goes in when the tree is next built.
- Not covered: the clock is for the fixed set and exact routing. Under the lean the perfect arms gain less and the head's arms read alike (-1.8 to +1.2 %).

### The loader's repair (`keep-own-slots`, 2026-12-23, CPU only; not in the served bundle)

A layer kept the experts it needs one by one, in the router's order. One that was not in a slot could therefore take the slot of a colder one named after it, which was then loaded again. Now every expert the layer needs and finds is kept before the first eviction, in a token and in a prompt's waves, which had the same fault.

- **The test came first** (`test-moe-slots`, `ef0e47491`): four slots, a needed expert missing, the coldest slot's expert needed too. 2 loads where 1 is needed, for a token and for a wave; with the repair (`cb2e80da0`) 1 and 1.
- **No output changes.** OLMoE, 16 slots, the prompt read in waves, 128 tokens: the logits are those of the `split` build bit for bit, twice, and the text written freely is the same. Misses 6,737 to 6,494 (-3.6 %).
- **Loads sent ahead are used.** In the rehearsal of the second window (64 tokens, the same logits in all arms before and after): the arm without wrong names sent 152 and used 146, now all; today's guessing 137 of 180, now 155. That arm now counts 153 used: one was sent at the end of the arm before.
- The gain on the cards is not measured; the clock says +0.7 % for today's guessing.

## A second always-on part under the split: another model, with its own files (2026-12-23, evening)

The operator wants a tier arm of MiMo "in the best shape for hosting Kimi here": its always-on part at 4 bits with the importance matrix (IQ4_XS and Q6_K, 12.4 GB for 22.9), the experts untouched, under the split, following, lean 0.5, with the slots that the freed memory holds.

**The choice (his):** a requantised always-on part makes a different model. It has the full fingerprint by the unchanged rule, its own files on both machines, and its own placement file. The other design, a fingerprint of the experts alone and trunks that state their left-out experts' hashes, was finished on the Python side and is shelved on branch `fingerprint-experts-only` (here and in the tree).
- **What it keeps:** the handshake notices any difference between the two machines' models, and a run's record names its model by the fingerprint.
- **What it costs:** 56 GB on each machine for every variant, and the member started again when the rig changes variant.
- **What neither design spares:** a machine that cannot hold a full copy (Kimi) needs a member file with recorded hashes.

**How a variant is made** (`variant.py --source --trunk --out`, 108 s): parts 1 to 6 are the original's by symlink; part 7 is new, its 17 expert tensors the original's bytes and its 484 always-on tensors the scored trunk's, read back and compared with both. In the original's part 7 the experts come first and the header keeps its size, so no expert moves: **the original's pack serves
it as it is** (the pack knows its weights by their places in the file; a CPU run took all 69 layers from it). Part 1 holds nothing that differs. Another variant is the same command. The one here: `mimo-v2.6-pro-rl-iq4xs-im`, fingerprint `517000d07a77`, on the Mac too (3 minutes over the link, sha256 checked).
**The placement** is the original's experts and follow table under the new fingerprint (`placement.py --restamp`; the provenance says whose routing was ranked). Placement files live in `llmvp/split_placements/`, named by model, fingerprint and budget; a test holds the names to the contents. *Follow-up, not done:* log this model's own routing with the reader on the Mac and rank it.

**The tree** (`split` @ `bade45310`): `imatrix-streamed` and `keep-own-slots` merged, nothing else. Bundle and member rebuilt from it; the ones before are kept (`moe-stream-split.old-20261223_210602`; on the Mac `build-split.bin.old-20261223_7edb408ad`). On the CPU: both imatrix checks as on their own branch (expert counts equal in all 16 and 48 layers), the slots test, the following rung, the single-copy checks, the
conversation through LLMVP on OLMoE. With the real member, no card: each model's member accepts its own rig and refuses the other's with MODEL_FINGERPRINT.
- **A limit of `GGML_META_REDUCE_LAST`:** with a member, a cut after the local expert sum (`ffn_moe_out`) does not give the joined output under tensor split (off by up to 0.96 on gpt-oss-20b, two CPU devices). Nothing that serves sets it. The gate's first-layer check takes `l_out` less `ffn_inp` instead, which changes no logits.

**The cards** (`split_gate.sh`, 2026-12-23, from 21:31; its fifth part is `variant_cards.py`): all five parts passed, `ab`'s second step (4b) only when run alone after 22:10, since the memory guard had stopped it twice.
- **Each model's member refused the other's rig** by name, both ways.
- **Slots:** the driver, with one sequence, ran 19 and 20. LLMVP's own sweep on the rig alone had 20 run out of memory, and the config serves 19. 20 under LLMVP with the split was not tried.
- **The first MoE layer**, with the member and without: the experts' sum differs by 0.0030 of its length in the median, 0.038 at most. Registered under 0.01 everywhere, so **missed**; the pass line was 0.05.
- **LLMVP:** boot 100 s, a 2,048-token turn at **8.41 tok/s** (registered 8.2, 7.6 to 9.0), against 7.54 on the Q8_0 part with another text.

## Kimi K3.1 Pro's first split (2026-12-29)

The served part of Kimi K3.1 Pro (`kimi_mix-d`, 36.4 GB, every layer on the two cards) with the Mac as its member, in the shape the rig serves alone: block 2,048, window 114,688, low and max pinned, no card slots, a 60 GiB store in memory. Configs `kimi-k3.1-pro-mix-d-split` (exact) and `-split-lean05` (runs).

**The member's set.** 5,874 experts, 96.0 GiB, 7 to 109 a layer, the set alone (the operator, 2026-12-27; `moe_stream_split_follow: false`). A first placement, ranked by how often the calibration pass chose each expert (`placement.py --counts <matrix>.experts.tsv --budget-mib 98304 --allocation uneven --file-mib 98304`): it holds 28.0 % of those uses. MiMo's 96 GiB held about half of its uses: Kimi's experts are 2.7 times MiMo's by the gigabyte.

**The member file** (`llmvp.py --member-file`): 103.08 GB. Pack files verified in 231 s, written in 94 s, read back and compared in 109 s; copied over the direct link in 441 s (234 MB/s through ssh); on the Mac `split-member --check` found every expert as written in 32 s, and the member loaded them on Metal in 14.2 s (7.3 GB/s), 100.0 of 113.3 GiB wired. The handshake passed at once (`llmvp.py --split-check`).

**Speed** (LLMVP's sweep, a 4,096-token prompt and 256 written, one run each, tok/s):

| lean | written, split | written, rig alone | read, split | read, rig alone |
|---|---|---|---|---|
| exact | 1.15 | 0.95 | 28.5 | 30.8 |
| 0.5 | 2.19 | 1.55 | 32.7 | 36.5 |
| 1 | 2.79 | 1.92 | 41.7 | 45.9 |

- **The member is worth 21 % exact and 41 to 45 % under a lean,** which favours the experts it holds. MiMo's split gained 66 to 86 % exact with half its uses on the member (4.80 to 5.37 tok/s against 2.89); Kimi's gains 21 % with 28 % of them.
- **A prompt reads 7 to 10 % slower** with the member than without.
- Cards: 23,641 and 23,866 MiB after the boot, 24,081 and 23,920 at the peak. Card 0 has under 500 MiB left there and carries the desktop.

**Served through LLMVP at lean 0.5:** reasoning tokens 0 / 57 / 118 / 190 / 161 at efforts 0 / 10 / 50 / 75 / 100 on one question (the rig alone that evening: 0 / 61 / 113 / 101 / 97), five head installs, a session that keeps its head, short requests written at 1.8 to 2.0 tok/s, 97,527 exchanges with the member and none late. 23,663 and 23,866 MiB after the boot, 24,056 and 23,920 after the run.

**Not measured.** What the split costs in quality against the rig alone (the member computes on Metal, and a lean on a split favours other experts than on the rig alone). A set that follows the session. A set ranked on Kimi's own turns: the first tier arm on this config gives the text, to be read again at exact routing and counted, and a new file is written only if it covers clearly more of a held-out half.


## Kimi K3.1 Pro's first tier arm on the split (2026-12-29 to 12-30)

The structural tier arm on `kimi-k3.1-pro-mix-d-split-lean05` (batch `tier_20261229-234551`; the smoke is `dev/blind_panel/records/smoke_20261230_kimi_k31_pro_split_lean05_structural.md`): 18.5 hours on the split, 11 calls, 150,466 tokens written.

- **The link and the member held for the whole arm.** The member answered 13,897,355 requests for 92,244,447 expert uses; its compute took 1.17 ms a request in the mean, 1.22 in the median, 1.93 at the 99th percentile. No request was late and nothing was retried.
- **The Mac answered about a third of the arm's expert uses:** 92.2 million of 277.3 million (188,377 tokens read fresh or written, 92 layers, 16 experts each). The calibration counts had given this set 28.0 %. Two things stand between the two figures: the heads read at boot are not in the 188,377 (about 3 % more tokens), and a lean on a split favours the member's experts with the store's. What the set covers at exact routing on this arm's own text is the count pass that follows.
- **Speed inside the arm** (tok/s written): 2.43 in the design turn (47,543 tokens), 2.22 in the goals turn, 2.28 in the build turn; 1.2 to 2.2 in turns of a few hundred tokens. Prompts of 3,500 to 8,000 tokens after the cached head read at 31 to 57 tok/s. The sweep's figure for this shape was 2.19 written.
- **The server aborted while shutting down,** at 18:17:35, after the mission was finalized and staged: `CUDA error: invalid resource handle` in `ggml_backend_cuda_set_tensor_async` (a host-to-card copy on card 0), while the stack the abort printed is the main thread inside `llama_free`, releasing the context's host buffers. So a copy was still running as the context went. Nothing of the run was lost. **Open:** the streaming loader's upload and read-ahead threads have to be at rest before a context is freed (tree `kimi-member-file`); until then a streamed server's stop can end in an abort.
- **The arm's server linked the system's cuBLAS,** not the pinned one: its launch left out the library path, and the server said so at boot. The abort known from that build (`cublasGemmEx` on card 1) did not happen. Whether the shutdown abort has to do with it is not known; the next streamed stop on the pinned libraries will say.

## Kimi K3.1 Pro: which experts the Mac should hold, counted on the arm's own text (2026-12-30 to 12-31)

The Mac's first set (5,874 experts, 96 GiB, every expert 17.5 MB, so an uneven placement is the 5,874 most used experts of all layers together) was ranked from the calibration pass's use counts: three domains and ten turns of another model's polish run. The first tier arm gave Kimi's own text, and the operator had asked whether a refined set could be found from it. Five count passes answer: `llama-imatrix` at exact routing on the rig alone, the served part (`kimi-k3.1-pro-mix-d`), chunks of 2,048 tokens, kept for their `experts.tsv`.

**The texts.** `arm_a`, `arm_b`: the arm's eleven turns as the model read and wrote them, cut into pieces of 9,000 characters, the even pieces in one half and the odd in the other (92,160 and 94,208 tokens; 57 and 59 minutes, about 26 tok/s read). `held`: windows of the design, goals and build turns of three other models' arms on the same mission (49,152 tokens). `depth2k`: the arm's design turn whole (49,152 tokens).

**Covered share**, the share of a text's expert uses that fall on the set's experts (HIGHER IS BETTER: those are the uses the Mac answers). A star marks a text the set was ranked from, which is no test.

| set ranked from | calibration text | the arm, the half it did not read | other models' turns, same mission |
|---|---|---|---|
| the calibration (the first set, in use) | 28.0* | 29.5 | 28.3 |
| one half of the arm | 23.0 | 36.4 | 33.2 |
| the arm whole | 23.2 | 36.5* | 33.3 |
| other models' turns | 23.1 | 34.5 | 35.0* |
| calibration + arm, equal weight (the pooled set built below) | 26.3* | 35.2* | 32.6 |

- **The arm's ranking is this mission's ranking, not this arm's.** A set ranked from one half covers 6.9 points more of the other half than the first set does, and 4.9 points more of text other models wrote on the same mission. It covers 5 points less of the calibration text.
- **Pooling keeps most of it:** 5.7 points more on the arm, 4.3 more on other models' turns, 1.7 fewer on the calibration text (which it has read).
- The arm's own ranking shares 3,358 of its 5,874 experts with the first set; the pooled one 4,360.
- In the arm itself the Mac answered 33.3 % of the uses with the first set, where these exact, chunked readings give it 29.5 %: the arm ran at a routing lean of 0.5, which favours the member's experts, and its turns were read whole.

**A pooled placement is built, and no member file yet:** `kimi-k3.1-pro-mix-d.pooled.96g.json` (hash `ef6583690c2d…`, 5,874 experts, 11 to 106 a layer) from a counts table of eight times the calibration's counts plus the arm's two halves (the calibration's weight 51 %), by `placement.py --counts … --budget-mib 98304 --allocation uneven --file-mib 98304`. On the arm's design turn alone it covers 38.9 % where the first set covers 32.1 %. Which set the member loads is the operator's choice; the second arm (temperature floor 1.0) keeps the first set, so that one thing differs from the first arm.

**Depth.** The pass meant for it (one chunk of 32,768) could not run, since the tool wants two chunks and the design turn is 51,102 tokens; it was repeated in three chunks of 16,384, the same 49,152 tokens the 2,048-chunk pass read. Routing deep in a turn is not what a fresh short chunk shows: the mean total variation between the two routings of a layer is 0.110, and the first set covers 27.4 % of the long reading where it covers 32.1 % of the short one. But ranking from short chunks costs little: the short chunks' own top 5,874 covers 37.2 % of the long reading, the long reading's own top 38.3 %, and the two share 4,999 experts. So the shares in the table above are some points too high for a whole turn, and the order of the sets stands.

**Not answered here.** What the gain is worth in tokens a second: not measured. The count tables, the texts and the pooled placement are kept beside the importance matrix (`…/kimi-k3.1-pro-imatrix/arm_20261230/`).
