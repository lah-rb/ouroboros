# Rung 4's windows: what is expected, registered before each runs (2026-12-22)

`rung4.py` runs it. Nothing below has run on a card. "Registered" repeats rung 1's `PREDICTION.md`; "with the member's timings" is rung 1's
predictor fed with rung 2b's measured ones (computed). The commit that adds this file is the registration.

## 4a. gpt-oss-20b, tensor split over the two cards, the CPU mock member

| line | expected | a fault would read |
|---|---|---|
| THE JOIN: layer 0's output with the member, less its output with a member that answers zeros, is the sum the mock sent | equal within 1e-5 of the layer's output, at every position | counted twice or lost: off by the sum itself, about the size of the layer's own MoE output's share |
| no new all-reduce | the same number of calls and of bytes a pass as without the split | more calls, or bytes up by a factor of 4 (every expert's row) |
| two runs | bit-identical | |
| reordering-level divergence | inside the control by `margin_rule.against_control`; the control is this machine with its sums sent as F32 (`GGML_CUDA_AR_BF16_THRESHOLD=0`), which only changes rounding | |

The last line may breach with nothing wrong: the member's arithmetic differs from the cards' by more than a rounding (activations in 8-bit blocks against
floats), and PLAN.md section 9 rejected reorder-only controls for that reason. So a breach there with the first three clean is recorded as a
reading, and does not stop the window. The first three do.

**Since 2026-12-26 the model is Qwen3-30B-A3B** (MXFP4 experts, no biases): gpt-oss-20b's prompt was read as another model under a tensor split, by every run
alike, and the tree now refuses it (`rung4.py`, `step_4a`). A line was added: the prompt read in waves is the same model as read one token a pass.

## 4b. MiMo, the split bundle, the switch off

The stream gate reads IDENTICAL over 64 tokens: `moe-stream-split`'s ouro_llama against the live tree's llama-completion, and against
`moe-stream-ds41`'s ouro_llama. Anything else stops the window.

## 4c. MiMo split, exact routing, the real 96 GiB member

| arm | settings | today | registered | with the member's timings | band (about 80 %) |
|---|---|---|---|---|---|
| base | production: 12 slots, 114,688; a text the placement was not ranked on; 256 tokens; no split | 2.87 tok/s | | | 2.6 to 3.1 |
| split, twice | the same | | **5.09** | **5.44** | 4.5 to 5.9 |
| split, reference text | the same settings, the text the placement was ranked on, 1,024 tokens | 2.87 | 5.31 | | 4.6 to 6.2 |
| split, bench | 17 slots, 8,192; the reference text; 256 tokens | 3.45 | 5.67 | 6.05 (on other text) | 5.0 to 6.6 |

- The two split runs are bit-identical (logits), and complete with no timeout.
- The member evaluates 4.60 experts a layer on the reference text at 17 slots, and about 4.2 on other text; about 1.4 % of layer visits ask it nothing.
- t_remote, at a pace of a few ms between layers: p50 1.3, p99 1.7 ms (rung 2b, 2 ms pace: 1.31 / 1.65).
- What I would doubt first: the copies this side adds a layer (the layer's input and the weights to the host, the member's sum back to both cards), which no
  measurement covers. At 0.1 ms a layer they cost 7 ms a token: 5.44 becomes 5.24.

**Read on 2026-12-22, 20:08 to 20:18** (placement `866e37bb`, ranked on the reference text alone): base 2.80; split 4.13 and 4.12, bit-identical, under the band; reference 6.05; bench
ran out of memory ("The slots" below). Why the split missed on other text, and what was done, is in `RESULTS.md`, rung 1d.

## 4c again, the second window (registered 2026-12-22, before it runs)

The placement is `44f15703`, ranked on fifteen texts; none of this window's texts is one of them. Predicted by `rung1d.py predict` and, for the arms without guesses and the
17 slots, by `rung1e_devices.py`'s clock; the two agree within 4 % on the served settings. All at 256 tokens.

| arm | what differs from the served settings (12 slots, 114,688, micro-batches of 512) | predicted tok/s | band (about 80 %) |
|---|---|---|---|
| alone.unseen | no split; the river text, on which nothing was ever measured | 2.9 | 2.6 to 3.3 |
| split.unseen, twice | | **4.45** | 4.0 to 4.9 |
| split.code | the first window's 256-token text: 4.13 then | **4.55** | 4.1 to 5.0 |
| alone.reference | no split | 2.95 | 2.7 to 3.2 |
| split.reference | 6.05 then: this text loses its private placement | **4.7** | 4.2 to 5.2 |
| top8.unseen | the upload ahead taken from the top 8 guesses, not the top 4 | 4.5 | 4.0 to 5.0; against split.unseen -2 to +4 % |
| noguess.unseen, noguess.reference | read-ahead and upload-ahead off | 4.0, 4.2 | 3.5 to 4.4, 3.7 to 4.7 |
| bench.reference | 17 slots, 8,192, one token a pass | 5.0 | 4.4 to 5.6 |

- The two runs of split.unseen are bit-identical, and every arm completes with no timeout.
- The member evaluates 2.2 to 2.8 experts a layer visit on the unseen text and 2.5 on the reference, and is asked nothing by 8 to 15 % of the visits.
- `split.reference` being slower than in the first window is the prediction, not a fault. If `split.code` reads under 4.1, the gain across texts is not real.

## 4g-lite. LLMVP on `mimo-v2.6-pro-split`

The boot passes the preflight and the loader's own handshake (two connections from one member), one completion returns text, and health's split block reads
`state: ready`, requests above 0, timeouts 0, the placement's hash. Speed there is a reading: one short completion.

## The slots: what fits on the cards, by the window's own allocations

The first window's bench arm (17 slots, micro-batches of 512) ran out of memory. The split did not cause it, and nothing leaked: every buffer the loader places
on a card has the same size with and without the member (458.77 and 160.78 MiB of compute for MiMo), and the same 17 slots at a micro-batch of 512
ran out on one machine on 2026-11-30 (`../README.md`, the same 354.77 MiB buffer). A card holds 10,735 MiB of the model, 659.8 MiB a slot, the KV cache and the compute buffers:

| slots, window, micro-batch | MiB a card | against production's | |
|---|---|---|---|
| 12, 114,688, 512 | 22,024 | | ran, split on |
| 13, 114,688, 512 | 22,684 | +660 | does not fit |
| 17, 8,192, 512 | 22,619 | +595 | ran out, by a 12 MiB buffer near the end |
| **16, 8,192, 512** | 21,959 | -65 | fits (computed) |
| **17, 8,192, 1** | 22,190 | +166 | ran on 2026-11-30, with less memory free than now |
| **17, 512, 1** (the lean stage) | 22,003 | -21 | fits (computed) |
| 18, 8,192, 1 | 22,850 | +826 | does not fit |

So with the split on the most is 17 slots at one token a pass and 16 at 512. The lean stage was planned at 17 slots and one token a pass, for the arms on this machine alone as
well: it stays there, every arm the same, and its table needs no other slot count.

## The lean stage (`lean-code2`, `lean-prose2`, `lean-reasoning2`)

**The question** (the operator, 2026-12-22): "We should also plan on retesting the lean perplexity to see if it changes with additional experts avaliable
on the second machine." Does having the member's experts in reach lower what a lean costs in perplexity, at the same lean, and what does it do to speed?

**The method** is `lean_quality.py`'s: 17 slots, one token a pass, a text cut into chunks of 512 tokens with the second half of each scored, every arm compared
with this machine's exact logits of the same text, taken in the same window. The lean is the routing's and the read-ahead's together, as the lean configs
serve it. Changes are pooled over the texts by inverse variance, as `lean_knee.py` pools them. Texts: code2 and prose2 (8 chunks each) and
reasoning2 (6), 5,632 scored tokens; or the short set (code 3, prose 3, reasoning 2: 2,048 scored).

**What one machine is known to cost** (step 33, pooled): **+0.13 ± 0.47 % at lean 0.5, +1.61 % at lean 1.** Lean 0.5 is already level with harmless reordering, so there is next to nothing
there for the member to win back.

**How I predict the perplexity:** by the router weight an arm keeps (rung 1's open-loop replay at 12 slots). One machine loses 1.76 % of the weight at lean 0.5 for 0.13 %, and 5.79 % at
lean 1 for 1.61 %, a power of about 2.1; the other arms are read off that curve. Computed, from two points, one of them inside its own error.

**Registered again for the placement `44f15703`** (2026-12-22, before any lean arm ran). The curve is the same; the weight kept is now measured on two of the stage's own texts (code2 and prose2's
first 2,048 tokens) at its own 17 slots, and neither text was ranked on. The member holds fewer of an unseen text's experts, so favouring it wins back less.

| arm | router weight kept, code2 / prose2 | perplexity change | tok/s, code2 / prose2 |
|---|---|---|---|
| alone, exact | 100 % | 0 (the base) | 3.5 / 3.4 |
| split, exact | 100 % | 0 ± 0.5 | 5.0 / 5.1 |
| alone, lean 0.5 | 98.16 / 98.29 % | +0.1 | 6.3 / 5.8 |
| not favoured, lean 0.5 | 98.04 / 98.17 % | +0.15 | 7.9 / 7.7 |
| favoured, lean 0.5 | 98.72 / 98.91 % | +0.05 | 7.3 / 7.3 |
| alone, lean 1 | 94.01 / 94.16 % | **+1.7** | 8.8 / 7.7 |
| not favoured, lean 1 | 93.59 / 93.77 % | **+1.9** | 9.9 / 9.3 |
| favoured, lean 1 | 96.04 / 96.43 % | **+0.65** | 7.9 / 7.8 |

The gap to see at lean 1, favoured against not, is 1.3 points. If favoured at lean 1 reads above +1.4 %, the
weight-kept curve is wrong. **The table below is the one this replaces**, for the placement ranked on one text:

| arm | router weight kept | perplexity change | tok/s today | tok/s registered (rung 1) | tok/s with the member's timings |
|---|---|---|---|---|---|
| alone, exact | 100 % | 0 (the base) | 3.45 | | |
| split, exact | 100 % | 0 ± 0.5 (other arithmetic only) | | 5.66 | 6.05 |
| alone, lean 0.5 | 98.24 % | +0.1 | 6.03 | | |
| not favoured, lean 0.5 | 98.39 % | +0.1 | | 8.10 | 8.57 |
| favoured, lean 0.5 | 99.19 % | 0.0 | | 6.34 | 7.67 |
| alone, lean 1 | 94.21 % | **+1.6** | 8.22 | | |
| not favoured, lean 1 | 94.01 % | **+1.7** | | 9.57 | **9.90** |
| favoured, lean 1 | 97.68 % | **+0.25** | | 6.31 | **7.85** |

**So I expect:** in reach but not favoured, the member changes the speed and not the cost. Favoured, it takes about three fifths of lean 1's cost away (five sixths on the text it was ranked on)
and is slower than not favouring it at both leans; at lean 1 it runs at about this machine's own speed there.

**What the stage can tell apart.** A lean's perplexity change moves by 1 to 2 points between repeats on 2,048 scored tokens (step 35), more than its paired error. On the long texts I expect a pooled
error of about 0.4 points, so lean 1's 1.3-point gap between favoured and not is about 2.5 errors; on the short set, about 1.5. **The short set cannot settle the question**, and neither set
can see a difference at lean 0.5.

**GPU minutes:** 250 expected and 330 at most on the long texts, 100 and 140 on the short (computed from the speeds above, about 50 s a load; eight arms a text). It runs text by text and skips a text already
recorded, so it can be spread over windows of about 90 minutes (code2, prose2) and 70 (reasoning2).
