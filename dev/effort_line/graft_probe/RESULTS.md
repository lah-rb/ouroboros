# Grafting reasoning heads on gpt-oss-20b (2026-12-04)

The operator (2026-12-04): "run the graft test on gpt-oss-20b. In addition to exactness have the generated content
judged for quality against the prompts. In short, this is an economy play that should be supported where available."

**Setup.**
- Model and binding: gpt-oss-20b (MXFP4) on both 3090s, through LLMVP's own binding and LLMVP's harmony renderer.
- The head: 1,897 tokens, the SOUL.md persona as the developer message.
- Where the level sits: "Reasoning: low|high" is ONE token at position 40, near the top of the system message. The
  system message ends at token 59; the persona follows.
- The tasks: 10 prompts (8 with known answers, 2 open), sampled at the model card's temperature 1.0, capped at 3,072
  tokens.
- The judges: Claude Sonnet 5.5, blind, with a shuffled order per judge, 3 per group.
- Code: [graft_probe.py](../graft_probe.py), [graft_depth_probe.py](../graft_depth_probe.py),
  [near_graft_probe.py](../near_graft_probe.py). Rows are in this folder.

## 1. A one-token graft is cheap and does nothing

**The graft:** the source level's pinned KV for the prefix, only the changed token computed, and the source pin's KV
for every head token after it. It builds in 6–15 ms, against 0.20–0.27 s for the exact head.

Over 10 prompts × both directions, the graft behaves like the head it came from, not the level it names:
- **Trajectory divergence from the exact head:** graft 0.11–0.69, no swap at all 0.11–0.68. Per row, the graft is
  within about 4 % of no swap: lower on 17 of the 20 rows, slightly higher on 3.
- **Reasoning length:** the graft follows its source. At target high the exact head reasons 200–3,069 tokens while
  the graft and no-swap both stay near the low level's lengths; the reverse holds at target low.
- **Answer quality, uncapped answers:** at target high, exact 7.83, graft 8.10, no swap 6.72; at target low, exact
  7.90, graft 8.02, no swap 8.68. These prompts are easy enough that gpt-oss answers well at either level. So the
  graft does not corrupt anything; it simply fails to deliver the level.

## 2. The level lives in the tokens just after it

Recompute from the changed token for N tokens, and keep the source pin's KV after that. Four prompts, target high from
the low pin:

| tokens recomputed | build | trajectory divergence | mean reasoning tokens |
|---|---|---|---|
| 1 (the graft) | 5 ms | 0.278 | 240 |
| **2** | — | **0.0075** | **1,072** |
| 4 | — | 0.0077 | 885 |
| 8 | — | 0.0077 | 1,036 |
| 19 (to the end of the system message) | 20 ms | 0.0074 | 1,048 |
| 64 | 34 ms | 0.0072 | 1,001 |
| 256 | 52 ms | 0.0068 | 837 |
| 1,024 | 123 ms | 0.0049 | 1,065 |
| 1,857 (exact head) | 194 ms | 0.0012 (batch-numerics floor) | 1,150 |

- Recomputing **two tokens** (the level and the one after it) already recovers near-exact behaviour. The 2/4/8 rows
  were measured after §3 (`gptoss20b_depth_short.json`); the message boundary at 19 tokens does not matter.
- Everything after that can keep the other level's KV, including the 1,838-token developer persona.
- That is the splice's own standard (a stale body under an exact head), applied inside the head.
- The token just after the level (here the line's newline) seems to be where the instruction is taken in. Later
  tokens and the generation attend to it, so it must be recomputed. The level token alone is not enough.

## 3. The message-tail graft (19 tokens), judged

All 10 prompts, both directions (high from the low pin, low from the high pin), 2 samples each, against the exact
head ([near_graft_probe.py](../near_graft_probe.py), rows `gptoss20b_near*.jsonl`):

| | exact head | message-tail graft (19 tokens) |
|---|---|---|
| build | 194 ms (full head) | **19–21 ms** |
| trajectory divergence from exact | — | median 0.0089 (0.0049–0.0190, 20 rows) |
| reasoning tokens at target high, median / mean | 509 / 789 | 335 / 676 |
| reasoning tokens at target low, median / mean | 56 / 124 | 82 / 182 |
| judged quality, high (uncapped) | 7.65 (8.39) | 7.55 (8.28) |
| judged quality, low | 7.82 | 8.13 |

- **Quality is level:** paired per prompt and level, graft minus exact is +0.11 ± 0.26 (n = 20; 60 judgements, all
  parsed).
- **The graft delivers the level it names.** High reasons far more than low, though slightly less far apart than the
  exact head: a mild pull toward the source pin's level.

## 4. gemma-4-12b: the level opens the persona's own message (window_probe.py)

On gemma the level (`<|think|>`, or the padded off form) is token 4 of a 1,955-token head, and the persona follows IN
THE SAME MESSAGE: no boundary is near. An open gate, so the head alone decides thinking. Recompute N tokens from the
level and keep the other pin's KV for the rest. Ten prompts per direction:

| tokens recomputed | on, built from the off pin: divergence | off, built from the on pin: divergence |
|---|---|---|
| 1 (the graft) | 0.151 | 0.0036 |
| **4** | **0.0015** | 0.0011 |
| 8 | 0.0014 | 0.0011 |
| 16 | 0.0012 | 0.0009 |
| 32 / 64 / 256 | 0.0011 / 0.0011 / 0.0009 | 0.0012 / 0.0010 / 0.0010 |
| 1,951 (exact head) | 0.0002 | 0.0005 |

Generated and judged (2 samples per prompt, 3 blind Claude judges, 60 judgements each way, all parsed):

| head built | exact | 4-token window | 1-token graft |
|---|---|---|---|
| on (thinking), from the off pin | thought 20/20, median 693 tokens; quality 7.95 | thought **20/20**, median 711; quality **8.02** | thought **2/20**, mean 7 tokens; quality 7.65 |
| off, from the on pin | thought 0/20; quality 8.83 | (the window was 1 token) | thought 0/20; quality 8.10 |

- **On:** the 4-token window matches the exact head (paired quality +0.07 ± 0.11, n = 10). The 1-token graft fails to
  think, as on gpt-oss.
- **Off:** the 1-token graft stays quiet, as the exact head does. Its quality leans lower (−0.73 ± 0.80, n = 10, not
  significant), and its divergence (0.0036) is three times the 4-token window's, so use the window both ways.
- **The Qwen follow-up was not run,** at the operator's word: a hybrid was the intended architecture, and a graft
  cannot be assembled on a hybrid's recurrent state.

## 5. The existing mid-session splice steers (first measurement of it)

A turn was answered under the low head. Then three variants answered a second, harder turn:
- **fresh:** the high head with the history re-evaluated;
- **splice:** the live session with its head span replaced by the high pin, the body kept stale;
- **no swap:** the low head throughout.

| second turn | fresh high | splice to high | no swap |
|---|---|---|---|
| staircase | 3,069 / 2,744 | 3,069 / 3,067 | 1,080 / 873 |
| digit sum | 541 / 313 | 1,035 / 684 | 226 / 78 |
| snail | 194 / 336 | 494 / 303 | 30 / 28 |
| 100! zeros | 365 / 329 | 307 / 435 | 12 / 64 |

(Reasoning tokens, two samples each.)

- The splice reasons like a fresh high session; the 2026-06 spike validated only its coherence.
- **Quality, uncapped answers:** fresh 8.24, splice 7.06, no swap 4.50. The gap is mostly the staircase, where both
  spliced runs hit the cap. With 4 pairs × 2 samples it is not a firm difference.

## What it means

**The economy play holds on both attention-only families tested, with one rule: recompute the changed token and the
few tokens after it (2 on gpt-oss, 4 on gemma; a default of 8–16 leaves margin), keep everything else.**
- **The line's position and the message layout do not matter.** gpt-oss's level sits in its own system message and
  gemma's opens the persona's message; both need only a few tokens.
- **Creating a level costs a few milliseconds** instead of a head prefill (194 ms for gpt-oss's 1.9k head; 30 s for a
  16k head on Inkling-class models), and the cost does not grow with the persona.
- **Pinned levels can share the persona's cells.** Each extra level costs its window, under 16 tokens, instead of a
  whole head.
- **Numeric dials could get heads per value**, built on demand in milliseconds, on attention-only resident models.
- **Quality is level with the exact head** where judged: gpt-oss message tail +0.11 ± 0.26 (n = 20); gemma 4-token
  window +0.07 ± 0.11 (n = 10).

Conditions:
- an attention-only (non-hybrid) model;
- equal head lengths, padded where needed;
- partial `memory_seq_cp` (unified KV; `swa_full` on iSWA models).

Not yet:
- ~~built into LLMVP (pins are still full heads)~~ built 2026-12-04 (`model.reasoning_head_graft`, default on, window
  16; `dev/caching/CORPUS.md` §4.8). Its live check passed 2026-12-05 ([graft_pin_check.py](../graft_pin_check.py),
  gemma-4-12b, the thinking head grafted from the off head through LLMVP's own pin function):
  - batched path: 17 of 1,955 tokens recomputed and 1,938 cells shared; 28 ms against 717 ms; trajectory KL 0.0015
    (max 0.031), argmax 6/6, no-swap reference 0.597;
  - pool path: 254 ms against 26.6 s; trajectory KL 0.0010, argmax 6/6, no-swap 0.605;
  - rows: `graft_pin_check_gemma-4-12b-3060_{batched,pool}_w16.json`;
- measured with a long persona, where the saving is largest;
- measured on a third family.

**Hybrids** ([HYBRID_CHECK.md](../HYBRID_CHECK.md)): none of this applies to a recurrent model's state.
- A turn-0 whole-sequence fork is exact.
- A splice or graft under a live sequence loses the recurrent state (§25(d): logits off by 4.8–8.3).
- The splice now refuses on hybrids (llama_cpp_backend._splice_reasoning_head).
- The exact route on a hybrid is a pinned prefix plus everything after it, recomputed. That is cheap only where the
  line ends the head (Inkling).
