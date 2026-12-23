# Rig + Mac split, rung 1: the registered prediction

**Registered 2026-12-22, before any split run exists.** No split build exists, nothing ran on a GPU and the Mac was not touched. The commit that adds this file is the registration. It will be recorded against rungs 4c, 4f and 4g whichever way they fall.

**What is predicted:** decode tok/s of MiMo-V2.6-Pro split between the rig and the Mac (PLAN.md shape B). The Mac holds 96 GiB of experts (5,140) and the rig keeps everything else. Speeds are given at exact routing and under the routing leans, as a function of R. **R is the round trip of one layer's exchange with the member:** 24.1 KiB up (the layer's input, 6,144 floats, plus 8 ids and 8 weights) and 24 KiB down.

**Labels:** every speed below is *computed*, from the replays of `RESULTS.md` and the measured figures of PLAN.md section 4. "Measured" marks an input read from a record.

## The method

The plan's formula, taken layer-token by layer-token rather than on averages:

    token = T0 + sum over the token's 69 layers of max( s_load x local_loads , t_remote(n) )
    t_remote(n) = R + 0.05 ms framing + c(n),  c(n) = 0.22 + 0.18 n ms;   t_remote = 0 when n = 0

- **local_loads and n come from the replay**, per (token, layer). local_loads are the card misses left to the rig; n is the experts the member evaluates.
- **s_load is calibrated per configuration and lean:** the measured stall a layer divided by the loads this replay gives the same configuration without a member. With no member the formula therefore gives back the measured speed exactly (checked: 3.45, 2.87, 6.03, 8.22, 4.56, 5.86).
- **The tokens scored:** the second half of the log (tokens 556 to 1,111). The placement is ranked on the first half ("held out") unless the row says "in-sample".
- **The measured LAN round trip:** rung 0's `lan_run1` (2026-12-22 14:23 to 14:26, rig to Mac over the 2.5GbE LAN). Its 10,000 samples of the 16 KiB echo are shifted by +0.065 ms to 24.1 KiB, using the slope from the 16 KiB to the 200 KiB p50. That gives mean 0.533, p50 0.508, p99 0.702 ms. One sample is drawn per layer-token, so the jitter enters the max.
- **Measured inputs:** T0 = 29 ms and today's speeds are the plan's measured figures. c(n) is the plan's Metal fit (MLX f16, 4,096 × 3,072, which is the same 37.7 M weights as MiMo's 6,144 × 2,048 expert). It is the largest input nobody has measured for MiMo's real kernel (rung 2b).

## Headline: exact routing, 96 GiB on the Mac

| configuration | today (measured) | **split at the measured LAN R** | R 0.2 | R 0.5 | R 1.0 | R 2.0 | level with today at R |
|---|---|---|---|---|---|---|---|
| production, 12 slots / 114,688 through LLMVP; other text (held out); placement misses-uneven | 2.87 | **5.09** | 5.37 | 5.12 | 4.66 | 3.82 | 3.50 ms |
| the same, placement misses-even | 2.87 | 4.93 | 5.21 | 4.96 | 4.52 | 3.72 | 3.43 ms |
| bench, 17 slots / 8k; other text (held out); misses-uneven | 3.45 | **5.66** | 6.05 | 5.70 | 5.10 | 4.05 | 2.73 ms |
| bench, 256 tokens of the logged text (the bench harness's reference prompt IS this log's text), with **the placement file itself** (in-sample) | 3.45 | **5.67** | 6.15 | 5.72 | 5.03 | | |
| production, 1,024 tokens of the logged text, the placement file (in-sample) | 2.87 | 5.31 | 5.68 | 5.35 | 4.78 | | |

**Registered bands** (what I expect a measurement at the LAN R to land in, about 80 %):

| run | band | central |
|---|---|---|
| bench exact on the reference prompt, the placement file (rung 4c) | 5.0 to 6.6 tok/s | 5.7 |
| production exact through LLMVP on other text (rung 4g) | 4.5 to 5.9 tok/s | 5.1 |

The upper ends allow for a member whose MXFP4 kernels beat the f16 fit (with c1 = 0.05 ms an expert, production rises to 5.7). The lower ends allow for the open-loop and loads-model errors; this pipeline's computed gains have missed before (11-29).

**The counters rung 4c should show** (bench, 17 slots, the reference prompt's first 256 generated tokens, the placement file):

| counter | without the member | with it |
|---|---|---|
| card loads | 87,875 | 32,019 (−63.6 %) |
| expert pairs the member evaluates | 0 | 81,267 (4.60 a layer-token) |

These assume the split run reproduces the logged text token for token. A near-tie flip under mixed arithmetic ends that, and the counters drift after it. The loader's own miss count includes upload-ahead hits, as the replay does (the replay gives the logged run's 379,763 misses exactly).

## Under the leans (held out, scored on half B)

The member's set is either favoured by the lean (the plan's 5.B: `fill_route_lean` marks the Mac's experts too) or not (the lean marks only the slots, as today).

| configuration | lean | today (measured) | split, member favoured: LAN / R 0.2 / R 1.0 / level at R | split, member NOT favoured: LAN / R 0.2 / R 1.0 / level at R |
|---|---|---|---|---|
| production | 0.5 | 4.56 | 5.99 / 6.81 / 5.10 / 1.36 ms | **7.03** / 7.67 / 6.23 / 2.24 ms |
| production | 1 | 5.86 | 6.00 / 6.90 / 5.07 / 0.59 ms | **8.23** / 9.14 / 7.14 / 1.70 ms |
| bench | 0.5 | 6.03 | 6.34 / 7.29 / 5.33 / 0.66 ms | **8.10** / 9.03 / 6.99 / 1.48 ms |
| bench | 1 | 8.22 | 6.31 / 7.32 / 5.27 / never | **9.57** / 10.91 / 8.09 / 0.95 ms |

**What the lean costs in quality (open-loop proxies at 12 slots; perplexity is rung 4f's).** "Not the router's own" is the share of chosen experts the router would not have chosen; "weight kept" is the router weight kept.

| lean | today | member favoured | member not favoured |
|---|---|---|---|
| 0.5 | 32.4 % not the router's own, 98.24 % weight kept | 23.5 %, 99.19 % | 31.1 %, 98.39 % |
| 1 | 45.3 %, 94.21 % | 28.8 %, 97.68 % | 44.9 %, 94.01 % |

**Reading:**
- **Not favoured is faster at the plan's c(n).** Favouring the member puts 5.8 to 6.3 of a token's 8 experts on it, so the member's compute becomes the floor.
- **Favoured is the quality option.** Favoured lean 1 is at about today's lean-0.5 quality and about today's lean-1 speed (6.00 against 5.86). That is the plan's "lean 1's speed at lean 0.5's cost", and here it holds only at R up to about 0.6 ms.
- **Which wins depends on c(n).** With c1 = 0.05 ms an expert, production favoured lean 1 gives 8.86 and not favoured 9.53; at lean 0.5, favoured edges ahead (8.39 against 8.16).

## The member's compute: the one input to settle first

Production, at the measured LAN R:

| arm | plan's c(n) (c1 0.18) | c1 0.10 | c1 0.05 | c0 0.10, c1 0.05 |
|---|---|---|---|---|
| exact, misses-uneven | 5.09 | 5.45 | 5.69 | 5.80 |
| lean 0.5, member favoured | 5.99 | 7.27 | 8.39 | 8.90 |
| lean 0.5, not favoured | 7.03 | 7.69 | 8.16 | 8.41 |
| lean 1, member favoured | 6.00 | 7.49 | 8.86 | 9.48 |
| lean 1, not favoured | 8.23 | 9.00 | 9.53 | 9.85 |

## Inputs: measured from the log against the plan's assumptions

| input | the plan (section 4 / 5.B) | measured or replayed here | source |
|---|---|---|---|
| the exchange | "16 KB a token (4,096 floats)" | **24.1 KiB up, 24 KiB down**: MiMo's n_embd is 6,144 | the GGUF header; every log record |
| one expert | 20.04 MB, 19.11 MiB | **20,054,016 bytes, 19.125 MiB** (3 × 6,684,672) | the GGUF's tensor sizes |
| experts in 96 GiB | 5,143 (19.4 %), 74.5 a layer | **5,140**, 74.5 a layer | 98,304 / 19.125 |
| card misses the set serves, f | 0.55 (12-19, static share, LRU, interpolated; "upper-ish") | **loads saved 0.58 to 0.59** (12 slots), 0.57 to 0.58 (17), held out, closed loop with the set out of slot competition. The static share is 0.51 / 0.48 and in-sample is 0.65 | `RESULTS.md`, grid |
| experts the member evaluates a layer-token, n | 3.27 production, 2.67 bench (f × today's loads) | **4.20 production, 3.74 bench** | grid |
| c(n) at that n | 0.81 / 0.70 ms | 0.98 / 0.89 ms (the plan's fit at my n) | |
| today's loads a layer-token | 4.85 (bench) | 4.94 (bench, half B), 5.47 (12 slots) | replay, calibrated on the logged run |
| layer-tokens that ask the member nothing | 0 (a request every layer) | 1.4 % (12 slots, 96 GiB) | grid |
| R | LAN ping 0.31 to 0.41 ms; Thunderbolt expected under 0.5 | **0.533 mean, 0.508 p50, 0.702 p99** at 24.1 KiB (rung 0, LAN) | rung 0 `lan_run1`, measured |
| T0, today's stall | 29 ms; 3.78 / 4.62 ms a layer | the same (taken as measured) | PLAN.md section 4 |

## Where the plan's arithmetic does not survive the replay

The plan's own figures reproduce exactly from its inputs (6.83 and 5.79 tok/s, holding while R ≤ 0.95 / 1.23 ms). These are the differences:

1. **The max is per layer-token, not of averages.** This is the largest correction.
   - The rig's local loads and the member's experts are anti-correlated within a layer-token. Where the member takes most of a token's experts the rig has little to wait for, and the round trip is exposed in full.
   - The plan's formula fed my own f and n gives 6.15 tok/s for production at R 0.2 and 0.5. Summed layer-token by layer-token it gives 5.21 and 4.96.
   - **The plan's plateau ("5.8 tok/s while R ≤ 1.2 ms") does not exist.** The speed falls from the first tenth of a millisecond: 5.21, 4.96 and 4.52 at R 0.2, 0.5 and 1.
2. **The member evaluates more experts than the plan counted.** It evaluates every chosen expert in its set, including those the card slots would have served. Its n is 4.2 (production) and 3.7 (bench), not f × loads (3.3 / 2.7), and c(n) is 0.98 ms, not 0.81.
3. **The exchange is 24 KiB each way, not 16 KB.** MiMo's n_embd is 6,144. On the LAN that costs about 0.065 ms more per round trip than rung 0's 16 KiB reading.
4. **96 GiB holds 5,140 experts, not 5,143.** One expert is 20,054,016 bytes (19.125 MiB), not 20.04 MB.
5. **Under a lean, favouring the member's set is the slow choice at the plan's c(n).**
   - The plan's bars are stated in t_remote (about 2 ms against production lean 1, about 1.3 ms against bench lean 1). They hold, but with n at 5.7 to 6.3 they leave R at most 0.59 ms (production lean 1) and no R at all (bench lean 1: c(n) alone is 1.25 ms).
   - Not favouring the member clears production lean 1 up to R 1.70 ms.
   - The plan's build list item "`fill_route_lean` marking the Mac's experts" should become a switch, set by rung 4f.
6. **"Level with today" comes earlier for the bench and later for production.** The plan put it at R 3 ms (29 + 69 × (R + 0.75) at 3.45 tok/s). The replay gives 2.6 to 2.7 ms against the bench and 3.4 to 3.5 ms against production.
7. **"f = 0.55, upper-ish" survives, but its sign of error was wrong.** Held out and closed loop it is a little better (0.58). The slots freed by the member's set serve more of the rest, which the static 12-19 replay could not see. In-sample it is 0.65, so a run on the logged text (the bench's reference prompt) is an in-sample run.

## What would change these numbers

- **c(n) on Metal with MXFP4 weights** (rung 2b). Every arm moves with it (the table above).
- **The round trip.** Against the LAN, an R of 0.2 ms (Thunderbolt's hope) adds 5 to 7 % at exact routing and 9 to 15 % under the leans.
- **Text.** 1d (routing logs of other texts, on the Mac) is not done. The held-out half is the same text's second half, so concentration across texts is untested (PLAN.md risk 5).
- **What the replay does not model.**
  - The read-ahead and the upload-ahead: their stall is folded into the per-load time.
  - The overlap of the member's turn with the rig's own expert matmuls (tenths of a millisecond a layer, in the split's favour).
  - The lean replay is open loop: the logged inputs are the exact run's. Its load ratios ran 2 to 6 points optimistic against the measured speed-ups, and the per-load calibration absorbs that.
