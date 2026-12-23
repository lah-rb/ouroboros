# Rig + Mac split: results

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

**The placement.** `llmvp/data/mimo-v2.6-pro.split-96g.json`: hash `sha256:44f1570309fd3191e5676f0724eb58cce88593dac5c492a0c4cc54e509e7665f`, 5,140 experts, 51 to 115 a layer, 2,114 of them also in the old one (`866e37bb`, kept in
`~/tmp/rig_mac_split_20261222/rung1/`). Ranked on the fourteen texts that no window uses; a rerun gives the same bytes. The member must be started again with it: the handshake compares the hash.

**Records:** `~/tmp/rig_mac_split_20261222/rung1d/`.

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
