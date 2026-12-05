# Four review items explained (D9, D10, D14, D23), 2026-12-04

The operator asked for more context on these items in QUESTIONS.md before ruling.

## D9. `effort_points` and `effort_range`

**What exists.**
- Every format family declares where its native settings sit on the line, in `llmvp/formats/<family>.yaml`:
  - `effort: points:` is a list of `{at, think, line}`. For example harmony: 10 low, 50 medium, 100 high.
  - Optionally `range:` for a model that takes a number. DeepSeek-V4.1 serves 1–100 natively, rendering
    "Reasoning Effort: N …".
- A config can replace its family's points with `model.effort_points`. This is for a specific model whose card
  places the settings differently from its family. Examples:
  - a fine-tune whose "high" behaves like the base model's "medium";
  - a member of the family that lacks a level.
  The test `test_head_swap_config_override_moves_the_pins` shows the shape: harmony with 0 → low and 90 → high.

**History.** Both are new with the effort line (12-04).
- Before it, a family's named-level map lived only in the format. A config could pick only a resting level
  (`thinking_mode`), never re-place the levels.
- No config uses `effort_points` today (F12: no model card disagrees with its family).

**The open choice.**
- An override replaces the POINTS and keeps the family's RANGE, if it has one.
- The alternative adds `effort_range`, so a config could replace the range too. That is needed only for a model in a
  numeric family that takes a different scale (say 0–10 instead of 1–100) or a different line text.
- No such model exists, so the recommendation is to wait until a card needs it.
- With #33 (approved), an override whose points collide with the family's range is refused when the config loads.[accepted]

## D10. Heads for values inside a native range

The operator: "Couldn't defining a simple rule generate arbitrary values in a swappable form? It should just be token
padding management depending on the tokenizer definition of the head digits."

**Yes, the swappable FORM is a padding rule.** A splice needs only equal head lengths.
- If every value 1–100 rendered to the same number of tokens (a fixed-width number), every head would be the same
  length. Any two could then be spliced, as gemma's padded off-head is.
- The tokenizer decides the rule: how DeepSeek's vocabulary splits 7, 75 and 100.

**What padding does not remove is the compute.**
- A splice replaces the head's KV, and that KV must exist for the new value.
- Every token after the number attends to it, so changing the number changes the KV of everything that follows it in
  the head.
- A generator rule therefore means "pin on demand": the first time a value is asked for, prefill the head from the
  number onward, then keep it (for example the last few values, LRU) on the reasoning band.
- The cost depends on WHERE the number sits:
  - On deepseek41 the effort line is the `reasoning_prefix`, the first thing in the system block (formats/deepseek41.yaml:114-122).
    So nearly the whole head (~1.8k tokens) follows it. At DeepSeek's streamed prompt rate (61 tok/s) a new value
    costs about 30 s, and each pinned value about 1.8k tokens of KV.
  - A family whose number sat at the END of its head would recompute only a few tokens.
- **Padding is out of the trained form.** The template writes "Reasoning Effort: 7", not " 7" or "007". Gemma's
  padding was proven inert by a probe (07-22), and a range family would need the same probe before use.

**Where it would pay today: nowhere yet.**
- deepseek41 serves on the windowed profile, which has no resident cache and so no head swap at all.
- No resident config has a range family.
- The design is sound and cheap to add when that changes:
  - a padding rule per tokenizer, checked by a probe;
  - on-demand pins sharing the KV before the number;
  - an LRU cap.

[This makes since, but I want the cost measured. In previous testing it was a nearly free replacement even at the beginning. Download Inkling 2 Small and report the results. The model has already been onboarded on the mac, so I recommend grabbing its config and family work via ssh.]

**Measured 2026-12-04 on Inkling 2 Mini** ([head_cost_probe/RESULTS.md](head_cost_probe/RESULTS.md)). Inkling's
number sits at the END of its head, so a new value costs one small decode step:

| head | full prefill | new value | swap |
|---|---|---|---|
| 2k | 2.67 s | 71 ms | 0.2 ms |
| 16k | 30.8 s | 0.31 s | 1.9 ms |

- That is nearly free, as remembered: about 37× cheaper than the full head at 2k and about 100× at 16k.
- The top token matches a full prefill.
- Every two-decimal value gives the same head length; only a bare "0" needs padding to "0.00".
- DeepSeek is the opposite case: its number sits at the head's top, so a new value costs nearly a full prefill.

**On gpt-oss** (the operator: its reasoning line opens the head, yet swapping was nearly free and motivated the
splice), there are two costs:
- The SWAP of an already computed head is a KV copy, free wherever the line sits: 0.62 ms on gpt-oss, 0.2–1.9 ms here.
- CREATING a head for a new value costs a recompute of everything after the value. gpt-oss paid that once at warmup
  for its three fixed levels, so it never showed per request.
- D10's arbitrary values are where creating matters. With the number at the end it is cheap (Inkling). With it at the
  top, an exact head costs one prefill per new value. But recomputing only the level token plus the next few tokens
  (2 on gpt-oss-20b, 4 on gemma-4-12b) and reusing everything after was near-exact and judged level in quality,
  at a few ms ([graft_probe/RESULTS.md](graft_probe/RESULTS.md)). A one-token graft did nothing.
- Detail in [head_cost_probe/RESULTS.md](head_cost_probe/RESULTS.md).

## D14. Which config an effort resolves against

**The setup.**
- LLMVP has a global "active" config (`core/config.py` `get_config()`).
- Each backend also carries its own config. A server can hold more than one model: a vision secondary next to the text
  model (e.g. muse with paddle), and remote boss entries.
- `resolve_effort` needs a model config, because it reads `default_effort`, the policy and `effort_points`.

| path | which config it resolves against |
|---|---|
| static heads (`preprocessing/builder.py`) | the config they are built for (the backend's own) |
| vision (`vision_batched.py`) | the serving model's config |
| the text renderer (`Renderer.resolve`, 11 call sites in core/, api/ and the session manager) | the ACTIVE config (`model_cfg=_ACTIVE`) |

**Is it a bug today? No.**
- Text requests are served only by the primary model, and the primary's config IS the active one.
- A model swap replaces both together.
- The mismatch would bite only if a second TEXT model were co-resident with its own `default_effort` or points. Its
  heads would follow its own config while its gate followed the primary's.

**How strong is the "existing work" claim? Weak.**
- "De-globalize the request path" is a bullet in the ORIGINAL Phase 2 sketch of `dev/MULTI_MODEL_PLAN.md`.
- On 07-17 that phase was split:
  - **2a shipped:** model state bound to the backend; the SessionManager reads `self._backend.config`.
  - **2b, local co-residency, was PARKED** on two named triggers that have not fired: a formal local boss role
    whose swap latency hurts, and cross-process proving inadequate.
- The renderer and core-inference de-globalization went with 2b. There is a plan, not work in progress.

**Recommendation: a targeted fix, not the full refactor.**
- `resolve_effort` already takes `model_cfg`. Give the renderer a way to bind it, e.g. `renderer.for_config(cfg)`.
- Have the session manager (already backend-bound since 2a) and core inference pass the backend's config at those
  11 sites.
- That closes the latent hazard in a small change, and leaves the rest of the de-globalization parked with 2b.
[accepted, noted that this is a likely follow up once streamed models are better understood for this role.]

## D23. The parity scenario's efforts

**What the parity scenario is.**
- Onboarding step S7 (`llmvp/onboarding/parity.py`, `reference.yaml`) boots a new model through LLMVP. It runs fixed
  scenarios: stateless prompts, a reasoning pair, a grammar-constrained answer, a multi-turn session, vision when
  the config has it.
- The outputs are compared across bindings (the fork and our own `ouro_llama`) and read for coherence.
- The "reasoning pair" asks the same prompt at two efforts, to show the dial does something and that extraction
  holds at both ends: thinking split off, no tag leak.

**Today's choice:** 10 and 75, exactly the legacy "low" and "high", so the scenario asks what it always asked.

**The problem with 10 / 75.** On a family whose 10 already thinks, the pair never exercises the OFF path:
- deepseek41: 10 thinks at effort 10;
- hy3: 10 is hy3 low, which thinks;
- qwen38: 10 is the low sentence, which thinks.
The closed-gate prefill and the chat-mode strip — the paths S7's "no tag leak" check exists for — then go untested at
onboarding. On muse and harmony (no off point), 0 resolves to low, which is the same as 10.

**Recommendation: 0 / 100**, or 0 / 50 / 100 for one more data point.
- 0 tests the off state wherever a family has one.
- 100 tests the top.
- On families without an off point, nothing is lost.

[0 / 100 as is, 0 / 50 / 100 if the traces are measured and judged for character. I lean toward the expansion for better understanding and comparison of the models.]