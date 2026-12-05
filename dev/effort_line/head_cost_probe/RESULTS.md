# What a head for an arbitrary effort value costs: Inkling 2 Mini (2026-12-04)

The operator (on EXPLAINED.md D10): "I want the cost measured. In previous testing it was a nearly free replacement
even at the beginning. Download Inkling 2 Small and report the results."

**Setup.**
- Model: Inkling 2 Mini, `mudler/Inkling-2-Mini-APEX-GGUF`, APEX I-Balanced, the file the Mac onboarded (26.4B
  total, 3.4B active, arch `inkling2_loop`). It is on the box at /mnt/rockolmo2/inkling-2-mini/.
- Hardware and binding: both 3090s, through LLMVP's own binding (ouro_llama, bundle moe-stream-ds41, upstream
  e5cd6e34b).
- Method: the same `eval` + `memory_seq_cp` moves the engine uses to pin heads
  ([head_cost_probe.py](../head_cost_probe.py)).
- The effort line: Inkling takes its effort as a NUMBER, in a system message of its own at the END of the head (the
  Mac's formats/inkling.yaml `post_system`):
  `<|message_system|><|content_text|>Thinking effort level: {value}<|end_message|>`.
  So a new value needs only the tokens from the number onward computed, beside a prefix pinned once.

| head (persona) | full head prefill | new value from the pinned prefix (1–3 tokens) | turn-0 install of a pinned value (a whole-seq fork) | KV per pinned value (plus ~3.7 MiB recurrent state) |
|---|---|---|---|---|
| 2,055 tokens (SOUL.md) | 2.67 s | **71 ms** (102 ms padded) | 0.2 ms | 0.2–0.6 MB |
| 16,342 tokens (SOUL.md ×8) | 30.8 s | **0.31 s** | 1.9 ms | 0.2–0.6 MB |

Three runs per cell, medians shown; [inkling2_mini_soul.json](inkling2_mini_soul.json) and
[inkling2_mini_16k.json](inkling2_mini_16k.json) have every run.

**Correction (HYBRID_CHECK.md, the same day).** llama.cpp classifies Inkling 2 Mini as a HYBRID: a short-convolution
recurrent state sits beside its KV. Three statements below are narrowed by that:
- The "swap" column measured a turn-0 whole-sequence fork, not a mid-session splice.
- Each pinned value also holds a whole recurrent state, about 3.7 MiB.
- Equal head length is necessary for a splice but not sufficient: a splice on a hybrid loses the body's recurrent
  state. §25(d) measured logits off by 4.8–8.3 on the qwen hybrids; Inkling's short convolution has not been
  measured. So on Inkling, values are swappable at turn 0 (and per stateless completion), not mid-session.

**Findings.**
- **A new value is nearly free.** It costs one small decode step over the existing context: about 37× cheaper than
  the full head at 2k, and about 100× at 16k. The operator's memory holds for a family whose number sits at the end of
  its head.
  - The step's cost grows with the context (71 ms → 0.31 s), because the few new tokens attend over the whole head.
  - DeepSeek-V4.1 is the opposite case: its number opens the head, so a new value there is nearly a full prefill.
- **Exact in what matters.**
  - The on-demand head gave the same top token as a full prefill at the same value.
  - The largest logit difference was 1.35 (2k) and 0.90 (16k), which is consistent with batch-shape numerics: a
    2-chunk prefill against prefix + tail.
  - The hybrid part (a short-convolution recurrent state) copies cleanly with the whole-sequence `seq_cp`.
- **The padding rule is two decimals.**
  - Every two-decimal value ("0.00" to "0.99") gives the same head length (2,055 / 16,342 tokens).
  - So do natural values with one or two decimals ("0.1", "0.37").
  - Only a bare "0" is 2 tokens shorter. Writing 0 as "0.00" makes every value the same length, so a mid-session
    splice between any two values is legal on a non-hybrid model (Inkling is a hybrid: see the correction above).
- **Not yet measured:** whether a padded value reads the same to the model as the template's natural form ("0.20"
  against "0.2"). That is the probe gemma's padding got (07-22). Only "0" actually needs padding here, so the
  question is narrow: does "0.00" read like "0"?

**Why gpt-oss felt free though its line opens the head (the operator, 2026-12-04).** "I remember the D10 being cheap
on gpt-oss, where the technique was first built and tested, but that model has its reasoning at the very beginning of
its head. That nearly free swap is what motivated the splice technique." Both hold, because there are two costs:

| cost | what it is | where the line sits matters? | gpt-oss | Inkling (measured) |
|---|---|---|---|---|
| **swap** | put an already computed head in place (a KV copy) | no | 0.62 ms (the 2026-06 spike, 237 swaps) | 0.2 ms at 2k, 1.9 ms at 16k |
| **create** | compute the head for a value with no pin yet | yes: everything after the value is recomputed | a full head prefill per level, paid ONCE at warmup for its three levels, so never seen per request | one short decode step (number at the end) |

- The splice technique rests on the first cost, and that cost is free wherever the line sits.
- D10 asks about the second cost, which only appears when the values are arbitrary (a range family): 100 values
  cannot all be pinned at boot.
- With the number at the END (Inkling), creating on demand is cheap.
- With it at the TOP (gpt-oss, DeepSeek-V4.1), an EXACT new value costs one head prefill the first time, then swaps
  free like any pin.
- **Measured later the same day on gpt-oss-20b ([graft_probe/RESULTS.md](../graft_probe/RESULTS.md)): exactness is
  not needed past the line's own message.** Recomputing from the level token to the end of its system message
  (19 tokens) and keeping the persona's KV from another level's pin was near-exact (trajectory KL 0.0089) and judged
  level in quality, at 20 ms against 194 ms. A one-token graft did nothing. So on an attention-only model a top-of-head
  line is cheap too. DeepSeek-V4.1 stays out: windowed, and a hybrid by llama.cpp's classification.

**What it means for the effort line.**
- Inkling is a range family: its native value is continuous (the template's default is 0.9). It could be declared
  like DeepSeek-V4.1, a native `range:` with each effort e rendered as e/100, two decimals, capped at 0.99.
- Pins could then be made on demand, with an LRU cap: a new value at about 0.3 s against a 30 s head.
- Today the box has no Inkling config and its family is not ported: the Mac's formats/inkling.yaml still uses the
  pre-effort-line `reasoning.levels` map. The port and the "0.00" probe are the next steps if Inkling comes to the box.
