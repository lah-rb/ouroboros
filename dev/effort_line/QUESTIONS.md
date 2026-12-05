# The effort line: the operator's review list (wave 4, 2026-12-04)

Links are relative to this file. Each open item states the call as it stands; **Alt** is the alternative, and
"accept" keeps the call. The answered items are removed; their full text is in git history (this file at a45cb100
and 38195ce5).

## Answered 2026-12-04

**First round:**
- A1, the tie rule: accepted.
- A3, an absent effort means `default_effort`: accepted. It led to the per-step review.
- A4, DeepSeek depth: `default_effort: 75`.
- A5, the fleet fallback: strip it at the weekend sync.
- 0 against 10 on the formerly-low steps: accepted.

**Second round. Applied, both suites green (LLMVP 1,819, root 4,879), not yet committed:**
- **A2**, the legacy-name table: accepted.
- **A6**, the head-swap stand-down: removed. A session turn's head now follows the turn (a turn with no effort
  splices back to `default_effort`'s head), and a gated family never installs a non-thinking head. The live gemma
  probe: the two arms that used to go quiet now think. See [HEAD_SWAP.md](HEAD_SWAP.md) §7.
- **A7**, bosses take the effort:
  - Claude 5.5's levels are placed on the line: low 10, medium 50, high 75, xhigh 90, max 100. 0 serves low, since
    Claude has no off point through the CLI.
  - The runtime now sends a step's effort on boss routes.
  - Boss configs take `default_effort`.
  - Reference: [llmvp/configs/boss/boss_reference.yaml](../../llmvp/configs/boss/boss_reference.yaml).
- **A8**, the deprecated aliases: removed at the weekend sync.
- **The step recommendations:** applied. The four disputed calls were settled by a blind panel
  ([disputed_calls/RESULTS.md](disputed_calls/RESULTS.md)): localize 50, goals 50, translate 10, frame edit 50.
- **Items 6–12** (the family and config maps): accepted as built.
- **D1**, vision: callers state the effort they expect.
  - An absent effort means `default_effort`.
  - 0 forces a channel-thinking family's content channel.
  - The figure, OCR and triage readers now send 0.
  - Old servers get no field for 0.
- **D4**, policy "on": it serves `default_effort`'s point, and every "on" config now states 100. No served point
  changed.
- **D15**: unknown keys are refused in every config section and in the format yamls. Two dead keys were removed
  from 9 configs.
- **#33**: an `effort_points` override that falls inside the family's range is refused at load.
- **#34**: a rejected `effort` field logs only the route and the error.
- **#35**: black, committed separately as a45cb100.
- **D3, D5, D7, D11, D16–D20, D24**: accepted.
- **For the weekend sync:** #13 (delete the Mac's qwen3.8 policy-off token bakes), D8 (honour the effort on the
  tool path), D13 (the agent records `effortPoint`), A8.

**Third round. Applied, both suites green (LLMVP 1,896, root 4,879), not yet committed:**
- **do_consult:** effort 90, xhigh on a Claude boss ("Bump it down to xhigh").
- **Boss defaults:** boss-opus and boss-sonnet `default_effort: 75` (high), boss-haiku 90 (xhigh). The reader stays at 50.
- **openai_compat** sends `reasoning_effort` at OpenAI's levels placed on the line (none 0, minimal 5, low 10,
  medium 50, high 75, xhigh 100).
  - A per-entry `reasoning_efforts` list sets which levels its server accepts; the default is low/medium/high, and
    `[]` opts out.
  - A refused field is retried once without it, and the server is remembered.
- **The REST vision endpoints are removed.** An image on `/v1/chat/completions` gets a 400 that points at GraphQL
  `visionCompletion`, and `/v1/vision` returns 404. No live caller existed. The OCR Phase 0 dev probes that read
  `/v1/vision` (llmvp/probe_ocr_proxy.py, probe_ocr_analyze.py and their experiment config) are left in place.
- **D9:** accepted.
- **D10:** measured on Inkling 2 Mini ([head_cost_probe/RESULTS.md](head_cost_probe/RESULTS.md)). A new value costs
  71 ms at a 2k head and 0.31 s at 16k (37× and 100× under a full prefill). The padding rule is two decimals.
- **D14:** the text path binds the serving backend's config (`renderer.for_config`), at every site that resolves an
  effort.
- **D23:** parity runs efforts 0/50/100, measures each trace, and has a Claude judge score the traces blind for
  character (reasoning_character.json; `--no-judge` skips it).

## Open items

None from the review. The items below are the second round's, kept for the record until committed.

### From A7 (bosses), answered in round three

1. **do_consult asks 100, which now runs a Claude boss at `max`.** Before, the effort never reached it, and the CLI
   default applied. **Alt:** 90 (xhigh). The API guidance: xhigh is the best setting for most agentic work; max is
   for when correctness matters more than cost.
2. **boss-opus, boss-sonnet and boss-haiku set no `default_effort`**, so a boss call with no effort uses the
   vendor's default (Opus 5.5 medium, Sonnet 5.5 high, Haiku 5.5 medium). **Alt:** state each explicitly.
3. **openai_compat ignores the effort**, as documented. OpenAI-style `reasoning_effort` values differ by model and
   server, and a model without reasoning refuses the field. The path forward, written in boss_reference.yaml, is a
   per-entry list of the server's values.

### From D1 (vision)

4. **The REST vision endpoints (`/v1/vision`, `/v1/chat/completions` with images) and the parity scenario's vision
   call send no effort**, so they now get `default_effort` (muse thinks at low). **Alt:** they send 0, keeping the
   old no-thinking shape.

### The explanations you asked for ([EXPLAINED.md](EXPLAINED.md))

5. **D9, `effort_points` / `effort_range`.** `effort_points` re-places a family's points for one model card; no
   config uses it. **Recommended:** add `effort_range` only when a card needs it.
6. **D10, swappable heads for range values.** Yes: a padding rule gives equal head lengths. But each new value still
   costs a head prefill (about 30 s on DeepSeek, whose number sits at the top of the head), and padding needs a
   probe per family. DeepSeek's windowed cache cannot swap heads at all. **Recommended:** keep the design on file
   until a resident range family exists.
7. **D14, which config the text path resolves against.** The "existing work" is a parked plan (MULTI_MODEL_PLAN
   Phase 2b), not work in progress. There is no bug today, because only the primary serves text. **Recommended:** a
   targeted fix: bind the renderer to the backend's config at the 11 text-path sites, and leave the rest parked.
8. **D23, the parity scenario's efforts.** 10 / 75 never tests the off path where 10 already thinks (deepseek41,
   hy3, qwen38). **Recommended:** 0 / 100.

**Records (no decision needed):** three vision tests fail when run alone and pass in the full suite. The cause is
order-dependent binding state; they fail the same way with this round's vision change reverted.
