# Formats partition — questions and judgment calls (wave 2, 2026-12-04)

Paths are relative to `llmvp/` unless they start with `dev/`. Line numbers are as of this writing.

Every family in `formats/*.yaml` now declares an `effort:` block; the transition shim is deleted. The binary
families (glm4, laguna, mimo2, nemotron, qwen) took the design's 0 off / 100 on with empty lines (no reasoning
slot) and get no entry: every old level renders as before at its effort. The full point table is pinned in
`tests/test_effort_line.py::_WAVE2_POINTS` (line 287), and what each OLD level rendered, at the effort that
corresponds to it now, in `_OLD_LEVELS` (line 356; `test_old_levels_render_as_before_at_their_efforts`, line 399).

**Where the legacy `reasoning` names now render differently from the old maps** (all other names render as
before): hunyuan3 `low` thinks (entry 3); deepseek4 `high` serves the HIGH paragraph, not MAX (entry 2); `none`
closes the gate on chatml (entry 1, which restores the pre-wave-1 behavior) and on qwen38 (entry 4).

---

### 1. MAP — chatml (Step-3.7) gets a 0 point: the measured omit-the-opener off state

- **What:** points `0` (think false, line `"low"`), `10` low, `50` medium, `100` high. The engine left this
  open (engine.md entry 6).
- **Where:** `formats/chatml.yaml:145` (comments `:33-47`, `:85-144`).
- **Proposal:** keep the 0 point.
- **Why:** the design says 0 means no thinking wherever the model can switch it off, and step-3.7 can:
  `dev/step37_reasoning_probe.py` measured that it thinks ONLY when the opener is prefilled (the omit-the-opener
  form is our deliberate deviation from its template, which always prefills). Low stays step-low, thinking, as
  the operator revised it on 2026-08-03. The line is `"low"` so the 0 head is the same text and length as the
  10 head: a 0/10 switch is gate-only. Before wave 1 a legacy `none` closed this gate too, but rendered the
  literal "Reasoning: none"; wave 1's shim made 0 think. Side effects:
  - The agent's nine 0-steps (menu picks, condense, enumeration) stop thinking on step-3.7; they used to get
    shallow thinking (agent.md anticipated this).
  - chatml becomes a GATE family (`EffortSpec.gated`), so its session head-swap stands down. No live effect:
    `step37-flash-196b-a11.yaml` has `resident_seq_cache: false`. See entry 18.
  - Policy "off" is unchanged: it served the bottom point's line ("low") with the gate closed before, and does
    now.
- **Alternative:** no 0 point. Then 0 resolves to 10 (shallow thinking), and "off" stays the policy's job only.

### 2. MAP — deepseek4: the HIGH paragraph at 75, MAX at 100 (DeepSeek's own values)

- **What:** points `0` off (line `""`), `75` the template's `high` paragraph, `100` its `max` paragraph.
  0–37 off, 38–87 HIGH, 88–100 MAX.
- **Where:** `formats/deepseek4.yaml:141` (comment `:112-140`; the family was retired on 2026-12-14:
  `git show 5ce9d33d:llmvp/formats/deepseek4.yaml`).
- **Proposal:** keep.
- **Why:** V4.1's template maps high to 75 and max to 100, and the engine placed deepseek41 there (75 = the
  template's default, 100 = max, per the operator). Placing V4 the same way makes one number mean the same on
  both DeepSeek generations. The operator's 2026-08-03 wiring (medium → HIGH, high → MAX) renders byte for byte
  at 75 and 100, and the golden tests render those efforts against the template. The visible change: the
  legacy name `high` (75) now serves the HIGH paragraph, not MAX. On deepseek41 it serves "Effort 75" too, so
  the two families agree. The agent's `high` steps (75) therefore get HIGH on both.
- **Alternatives:**
  - (a) `0 / 50 HIGH / 100 MAX`. This keeps every legacy render (50 → HIGH, 75 ties up to MAX), but 75 means
    MAX on V4 and "high" on V4.1.
  - (b) Also place the template's third thinking form (thinking with no paragraph, the undefined-effort branch),
    e.g. at 50. The operator's wiring chose not to spend a level on it, so I did not.

### 3. MAP — hunyuan3: each setting at its own name (no_think 0, low 10, high 100)

- **What:** points `0` `no_think` (think false), `10` hy3 `low`, `100` hy3 `high`. 0–4 no_think, 5–54 low,
  55–100 high.
- **Where:** `formats/hunyuan3.yaml:217` (comment `:185-216`).
- **Proposal:** keep.
- **Why:** the 2026-08-03 remap (canonical low → no_think, medium → hy3 low) existed only so the router could
  switch thinking off. On the effort line, 0 does that, and hy3's own `low` is a low that thinks: the design
  places that at 10. The old table renders byte for byte at 0, 10 and 100 (golden test
  `tests/test_config.py:1111`, now also at 50 and 75). The visible change: a legacy `low` (10) now gets cheap
  thinking instead of no_think, as on deepseek41. The agent kept 10 at two substantive steps (research
  plan_queries, ingest extract_architecture), which now think on hy3. This changed one wave-1 assertion
  (`tests/test_gemma_think_gate.py:255`): hy3 is now the stated exception to "10 closes the gate", and the test
  pins that its 10 is hy3's low.
- **Alternative:** `0 / 50 low / 100 high` (the shim's placement) keeps every legacy render, but then 10 does not
  think on hy3 while it thinks on harmony, step-3.7, qwen38 and deepseek41.

### 4. MAP — qwen38: the operator's "0||10||50||75||100"; the 0 point is the template's thinking-off form

- **What:**
  - `0`: think false, line `""`. The template's `enable_thinking=false` form: the template writes the effort
    sentence only when thinking is on, so no sentence, plus the pre-closed literal.
  - `10`: the low sentence.
  - `50`: the low sentence (the measured 2026-08-18 collapse; the template's own medium, the neutral, is not
    placed).
  - `75` and `100`: the xhigh sentence (the template itself aliases high to xhigh).
- **Where:** `formats/qwen38.yaml:158` (comment `:121-157`, header `:34-45`).
- **Proposal:** keep.
- **Why:** these are exactly the operator's example points for Qwen 3.8, and 10/50/75/100 render what the old
  map rendered (golden test `tests/test_config.py:1273`). The new 0 point is byte-equal to the official off form
  (the test now asserts it). Effects:
  - Policy "off" (`qwen3.8-27b-nothink`, `qwen3.8-27b-cuda-translate`, `qwen3.8-flash-next-…-nothink`) now
    renders a head WITHOUT the low sentence. That is the template's off form; the old head (low sentence + closed
    literal) was off-template. These bakes change: see entry 17.
  - Policy "on" (the production configs) still serves 100, the xhigh sentence, for every request.
  - qwen38 becomes a gate family. No live effect, since no qwen38 config runs per_request with head-swap. See
    entry 18.
  - The neutral (no sentence, thinking on) is reachable by no point. It was reachable only through
    `reasoning_default ""`, which had been dead since 2026-08-03. A config could place it with
    `effort_points` if ever wanted.
- **Alternative:** no 0 point. Then "off" keeps the low sentence in its head, and a caller cannot ask for no
  thinking per request.

### 5. MAP — tekken: "none" at 0 and 50, "high" at 100; `think` true everywhere

- **What:** points `0` none, `50` none, `100` high, all think true. 0–74 none, 75–100 high.
- **Where:** `formats/tekken.yaml:124` (comment `:107-123`).
- **Proposal:** keep.
- **Why:**
  - The boundary: the yaml's history collapsed low and medium onto "none" (only high thought), and
    `mistral-medium-3.5-128b.yaml` documents "medium collapses onto none". A plain 0/100 would move the boundary
    to 50, so every medium step (50) would start thinking on mistral-medium. I kept the wired collapse, in
    qwen38's convention (two points, one line). The design's binary list omits tekken.
  - `think` true at "none": tekken's switch is the HEAD-borne `[MODEL_SETTINGS]` line, and its generation prompt
    is always empty (the model writes `[THINK]` itself). A `think: false` point would make tekken a gate family,
    and gate families stand the session head-swap down. That head-swap is the actuator mistral-medium serves
    its dial with (`reasoning_head_swap: true`, resident).
- **Alternative:** binary `0 none / 100 high`, consistent with the other binary families: 50 thinks.

### 6. MAP — olmo: one point, at 100

- **What:** `[{at: 100, think: true, line: ""}]`.
- **Where:** `formats/olmo.yaml:88`.
- **Proposal:** keep.
- **Why:** OLMo-3.1-Think's template always opens `<think>` and has no effort or off switch, so the model has
  one setting: its own depth, which is its most. Every effort resolves to it. The policy still switches it off
  (a bare assistant turn; the Instruct base config has thinking unavailable). No placement changes a render.

### 7. MAP — paddleocr: one point, at 0, think false

- **What:** `[{at: 0, think: false, line: ""}]`. The shim gave it identity points that all thought.
- **Where:** `formats/paddleocr.yaml:92`.
- **Proposal:** keep.
- **Why:** PaddleOCR-VL does not think: its style is `none`, so no tag can be rendered, and every paddle config
  has `thinking_available: false`. No render changes.

### 8. MAP — muse-glimmer: the design table (10/50/75/100) and no off point

- **What:** `10` "low  ", `50` "medium  ", `75` "high  ", `100` "xhigh" (padding kept). 0 serves low.
- **Where:** `formats/muse-glimmer.yaml:76`.
- **Proposal:** keep.
- **Why:** the card's four strengths. The card has no off setting, and the muse config measured thinking at
  85–92 % of output even at low. Policy "on" now serves xhigh (engine.md entry 8). No live muse config uses it.

### 9. MAP — gemma-4-31b (and the archived gemma-4-26b-a4b): `default_effort: 100`, not the table's 50

- **What:** `thinking_mode: medium` became `default_effort: 100`.
- **Where:** `configs/gemma-4-31b.yaml:59`, `configs/archive/gemma-4-26b-a4b.yaml:123`.
- **Proposal:** keep (the engine proposed it, engine.md entry 18).
- **Why:** both configs' comments say the resting head must be `<|think|>`. On gemma's 0/100 points, 50
  reaches that only through the tie rule, and the tie rule is itself an open operator question. If ties went
  down, 50 would bake the padded head: the 2026-08-03 silent-off bug. The render is identical today. Note
  (engine.md entry 2): an unrouted gemma request now thinks. I noted this in the 31b config.

### 10. MAP — hy3-reap-200b-a21: `default_effort: 50`, and unrouted requests now think

- **What:** table value 50, which resolves to hy3 low's point (10), the head the config wants
  (reasoning_effort:low).
- **Where:** `configs/hy3-reap-200b-a21.yaml:134` (the operator-table note at `:113-119`).
- **Proposal:** keep 50. Writing 10 would be the same point, more literally.
- **Why:** the 2026-08-03 matrix finding: a no_think head made medium/high requests close at once (19 chars of
  CoT against 7.1k). But the operator's table says "None → no_think", and since wave 1 an unrouted request takes
  `default_effort`, so it now gets cheap thinking. A gate family cannot have both: the head is built at the
  default. The agent always sends an effort, so unrouted requests are rare. The alternative (0) restores
  unrouted no_think and brings back the measured failure.

### 11. MAP — DeepSeek configs: `default_effort` left unset (the operator's call)

- **What:** neither `configs/deepseek-v4.1-flash/deepseek-v4.1-flash.yaml` nor `configs/deepseek-v4-flash.yaml`
  (the Mac's deepseek4) sets `default_effort`. Only their comments now speak effort. (Both configs are in
  `configs/archive/` since 2026-12-11 and 2026-12-14.)
- **Where:** `deepseek-v4.1-flash.yaml:88-90`, `deepseek-v4-flash.yaml:169-180`.
- **Options (V4.1):** the effort line lives only in the cached head (engine.md entry 4).
  - **unset** (today): every thinking turn serves "effort unstated", which is off-template.
  - **75**: the template's own default; every thinking turn says "Reasoning Effort: 75". A 0 turn keeps the
    line with the gate closed: off-template, probably benign.
  - **100**: max on every thinking turn.
  - A per-session or per-point head (engine.md entry 4 b/c) is an engine change.
- **Options (V4):**
  - **unset**: thinking turns get no paragraph, i.e. the template's undefined-effort branch, which the
    operator's wiring never used.
  - **75**: the HIGH paragraph, the old wiring's medium.
  - **100**: MAX.
- **Why:** the task reserves the DeepSeek tier depth for the operator. The V4 config has the same gap
  (DESIGN.md), so I left it alike.

### 12. CALL — no `effort_points` overrides were added

- **What:** no config's comments or card place its settings differently from its family, so no config sets
  `effort_points`.
- **Where:** all 21 converted configs. The key is documented, with an example, at `configs/reference.yaml`
  (model block, "effort_points").
- **Proposal:** none.
- **Why:** every place where a config's comments disagreed with a family default was really the family's
  history, and I placed it in the family yaml (entries 1–8).

### 13. CALL — the shim is deleted, and with it the fields only it read

- **What:**
  - Deleted from `formats/schema.py`: `_legacy_effort_spec`, `_LEGACY_LADDER`, the shim banner, the
    `ReasoningSpec` class and the `FormatSchema.reasoning` field, `ThinkingSpec.gate_levels`, and
    `SystemBlockSpec.reasoning_default`.
  - `FormatSchema.effort` is now required.
  - A before-validator (`_refuse_the_retired_level_fields`) refuses `reasoning:`, `thinking.gate_levels` and
    `system_block.reasoning_default` by name, with or without an effort block.
  - `ReasoningSpec`'s history notes (canonical levels, bimodal collapse, the LENGTH INVARIANT) moved into
    `EffortPoint`'s docstring.
- **Where:** `formats/schema.py:204-240` (EffortPoint), `:363-395` (field + validator).
- **Proposal:** keep.
- **Why:** the docstrings said each of these was "read ONLY by the transition shim", and reasoning_default was
  "kept so the families wave 2 has not converted still validate". Pydantic ignores unknown keys here, so
  deleting the fields without the refusal would let a stale map read as live while doing nothing. That is the
  engine's one-source-of-truth rule (engine.md entry 23), kept. Tests:
  - removed: the shim tests (`test_shim_*`, `test_reference_families_declare_an_effort_block`,
    `test_effort_and_the_old_map_cannot_both_be_declared`);
  - added: `test_every_family_declares_an_effort_block_and_no_retired_field`, `test_wave2_family_points`,
    `test_every_family_is_pinned_somewhere`, `test_old_levels_render_as_before_at_their_efforts`,
    `test_the_retired_level_fields_are_refused`, `test_an_effort_block_is_required`.

### 14. CALL — how the golden tests were converted (nothing loosened, three assertions changed meaning)

- **What:** every golden test now passes efforts, at the efforts that correspond to the old levels, and several
  gained cases (hy3 at 50/75; qwen38's 0 against the official off form and all 101 efforts against the neutral;
  tekken at 0/10/50/74/75/100; deepseek4 at 10/37/50; qwen at 10/50/75). Three assertions changed because the
  placement changed:
  - `tests/test_gemma_think_gate.py:278`: chatml's `0` now omits the opener (it asserted the shim's `<think>`
    at 0). See entry 1.
  - `tests/test_gemma_think_gate.py:255`: the hy3 exception. See entry 3.
  - `tests/test_config.py:251`: chatml at 0 renders the bare assistant turn.
  Tests whose subject IS the deprecated alias keep `reasoning=`: harmony's legacy words,
  `test_no_request_renders_a_name_literally`, deepseek41's legacy-names-in-range test, and the gate test's
  `reasoning="xhigh" == "high"`.
- **Where:** `tests/test_config.py`, `test_effort_line.py`, `test_gemma_think_gate.py`, `test_think_hold.py`,
  `test_vision_path.py`, `test_prefilled_think.py`, `test_pool_scaling.py` (docstring only).
- **Proposal:** the reviewer checks the three changed assertions against entries 1 and 3.
- **Why:** the requirement was byte-for-byte at the corresponding efforts, not at the legacy names.

### 15. CALL — the Mac checkout (and the fleet checkout) are not updated by this

- **What:** I converted this repo's copies of the configs that serve the Mac: gemma-4-31b, step37,
  hy3-reap-200b-a21, mistral-medium-3.5-128b, muse-glimmer-30b-mac/-swarm, the gpt-oss-120b-a5 family, the
  qwen3.8 configs, deepseek-v4-flash, and the archived ones.
- **Where:** `configs/**` here. Not the Mac's own LLMVP checkout, and not `~/Repos/ouroboros-fleet`.
- **Proposal:** sync the Mac and fleet checkouts as a whole (formats, schema, config.py and configs together)
  when the operator moves them to the effort line.
- **Why:** the Mac checkout still has `thinking_mode` configs and the old formats, which its own code serves
  unchanged. Mixing would break: this repo's format yamls fail on the old schema (no `effort` field), and the
  old yamls fail on the new schema (retired fields refused).

### 16. CALL — config comments updated beyond the converted keys

- **What:** besides the 21 `thinking_mode` → `default_effort` lines, I rewrote level vocabulary in comments that
  the change made false. These are in mimo-v2.6-pro / -flash (inline), the qwen3.8 configs, the gemma-4-31b
  experiments (swarm, nothink, poolswarm), the two DeepSeek configs, and step37 / hy3 / mistral-medium / muse.
  The history was kept, with dated notes.
- **Where:** `git diff -- llmvp/configs`. The other session's edits to `deepseek-v4.1-flash.yaml` (header
  `:17-26`) and `reference.yaml` (S1 bullet) are preserved.
- **Proposal:** none.
- **Why:** "keep the comments, updated to the effort vocabulary".

### 17. CALL — tokens.bin bakes: only qwen38's thinking-off heads change, and format edits do not invalidate bakes

- **What:** the builder invalidates a bake by persona/knowledge/active-config mtime, not by format yaml. The
  only static heads whose render changed are the qwen38 policy-"off" configs (entry 4). I edited
  `qwen3.8-27b-nothink.yaml`, `qwen3.8-27b-cuda-translate.yaml` and `qwen3.8-flash-next-…-nothink.yaml`
  (comments that record the change), which bumps their mtimes. Every other config's resting line is unchanged:
  I checked step37, hy3, mistral-medium, muse, gemma and the gpt-oss heads point by point.
- **Where:** `preprocessing/builder.py:80-135`.
- **Proposal:** on the serving machine, delete `data/qwen3.8-*nothink*.tokens.bin` (and the translate bake)
  before the next boot anyway. The mtime bump covers it only when the edited file is the active config.
- **Why:** reference.yaml 3d step 2 documents this blind spot.

### 18. CALL (engine question) — "gated" stands down head-swap even where the head carries the DEPTH

- **What:** a family is a gate family when its points disagree on `think`, and then the session head-swap
  stands down. That is right for gemma, whose head carries the activation token. But chatml and qwen38 now have
  an off point AND a depth dial in the head, so a resident per_request config would lose per-turn depth
  swapping. Tekken had to keep `think: true` everywhere to stay ungated (entry 5).
- **Where:** `inference/backends/llama_cpp_backend.py:476-488`, `:2836`, `:2938` (engine partition).
- **Proposal (engine):** stand down only a swap whose two points differ in `think` while the head's line
  carries the activation, or allow splices between points with the same `think`. No live config is affected
  today.
- **Why:** outside my partition. Recorded so the stand-down rule does not silently block a future resident
  step-3.7 / qwen38 config.
- **Resolved 2026-12-04** (QUESTIONS.md A6, dev/effort_line/HEAD_SWAP.md): the stand-down is removed. A session
  turn's head follows the turn, and a gated family never installs a non-thinking point's head.

### 19. CALL — reference.yaml now documents the effort line

- **What:**
  - Step 3d is rewritten. It places the dial on the line: the point shape, the default placement, `range:` for
    a model that takes a number, the 0 point for an unbounded no-effort request, gate families, and the
    `effortPoint` report.
  - Step 7's and S4's level wording now speaks effort.
  - The model block documents the policy against points, `default_effort` (live in the reference as 50),
    `thinking_mode` as the DEPRECATED alias (commented, LEGACY_NAMES spelled out), `effort_points` (commented
    example) and head-swap per point.
  - The engine's two stub lines are folded in.
- **Where:** `configs/reference.yaml:145-216` (3d), `:260` (7), `:358-360` (S4), `:710-764` (model block).
- **Proposal:** none.
- **Why:** the task; the coverage test needs `thinking_mode:` mentioned while the field exists.

### 20. CALL (engine/onboarding question) — the onboarding tools still speak level names

- **What:** `onboarding/slot_sweep.py --reasoning high` and `onboarding/parity.py` (`reasoning="low"/"high"`)
  still pass legacy names, which map to 10 and 75. reference.yaml says so at S6/S7. The format and config tests
  no longer need the engine's deprecated `reasoning=` keywords (engine.md entry 13) except where they test the
  alias.
- **Where:** `onboarding/slot_sweep.py:163`, `onboarding/parity.py:121` (outside my partition).
- **Proposal:** move both to `--effort` / `effort=`, then retire the engine's `reasoning=` keywords.
- **Why:** these are the last callers keeping the alias alive inside LLMVP.
