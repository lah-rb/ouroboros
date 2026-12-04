# Engine partition — questions and judgment calls (wave 1, 2026-12-04)

Paths are relative to `llmvp/` unless they start with `dev/`. Line numbers are as of this writing.

---

### 1. CALL — the tie rule: a tie goes to the HIGHER point

- **What:** nearest-point resolution breaks a tie upward, as the design says (and lists for the operator).
- **Where:** `formats/effort.py:237` (`min(..., key=(abs(at - effort), -at))`).
- **Proposal:** keep it.
- **Why:** the caller asked for at least that much. Visible effects: gemma's 50 turns thinking ON (1–49 off, 50–100 on); harmony's 30 serves medium and its 75 serves high, so the legacy "high" (75) lands on "high" as it did before. With ties going down, the legacy "high" would serve "medium" on harmony.

### 2. CALL — an unrouted request now gets `default_effort`, not "low"

- **What:** design step 1. A request with no effort resolves to `model.default_effort` (unset gives 0). Until now an unrouted request resolved to LOW whatever `thinking_mode` said. That rule came from the 2026-08-03 hy3 finding: an unrouted arm thought 6.7k chars against the operator's None→no_think table.
- **Where:** `formats/effort.py:225-227`; the history is in the comment at `formats/renderer.py:30-40`.
- **Proposal:** keep the design's rule. Wave 2 should write `default_effort` per config knowing that the number now means two things: the resting head and the unrouted request.
- **Why it matters now:** through the `thinking_mode` alias, `gemma-4-31b.yaml` (`thinking_mode: medium`) becomes default 50, which resolves to 100 (a tie). Unrouted gemma requests now THINK; before, they were gate-closed. `step37-flash-196b-a11.yaml` (medium) now renders "Reasoning: medium" for unrouted vision and per-request heads where it rendered "low". gemma cannot have both an unrouted request that does not think and a head that carries `<|think|>`, because the head is built at default_effort's point (see 4).

### 3. MAP — deepseek41: the legacy names fall INSIDE its native range

- **What:** LEGACY_NAMES is low 10 / medium 50 / high 75. On deepseek41, which is native over 1–100, a legacy "low" now THINKS at effort 10, and medium/high render efforts 50/75. The old level map gave chat mode, 75 and 100.
- **Where:** `formats/deepseek41.yaml:83-103` (comment), `formats/effort.py:39`.
- **Proposal:** no engine change. The agent side sends 0 for "do not think" steps (the design's exception list), and 75/100 where it wants the old medium/high.
- **Why:** LEGACY_NAMES is a single fixed table by design. Mapping per family would bring back the "what does low mean" problem.

### 4. CALL — DeepSeek's inert depth: options for gate families' heads (NOT implemented)

- **What:** the static head is built at default_effort's point, and gate families keep only the per-turn gate. On deepseek41 the effort LINE therefore lives only in the head. With `default_effort` unset (0), every thinking request serves "thinking, effort unstated", which is off-template. The `deepseek-v4.1-flash.yaml` config sets no default.
- **Where:** `inference/backends/llama_cpp_backend.py:474-488` (the gate-family stand-down), `preprocessing/builder.py:205-213`.
- **Options:**
  - (a) Set `default_effort` (e.g. 75) on the config. Every thinking turn serves "Reasoning Effort: 75". A request at 0 closes the gate but still carries the effort line, which the template writes only in thinking mode: off-template, but probably benign. No cost. **Interim proposal.**
  - (b) Re-prefill the head per turn when the requested line differs. About 90 s for a 4,900-token persona at 53 tok/s on the streamed model, per change. Unusable per turn. Conceivable per SESSION, if a session declared its effort at start.
  - (c) Pin a head per point on the head-swap band. About 400 MB VRAM per card per head on DeepSeek. A small set (0 / 50 / 75 / 100) costs about 1.6 GB per card, and range values would snap to the nearest pinned head. Problems:
    - gate families deliberately stand the session heads down (the gemma 2026-08-21 lesson: a turn-0 low head killed CoT for the session's life);
    - the 0 head has no effort line, so its length differs and a mid-session splice is refused;
    - "75" and "100" may tokenize to different lengths, which also refuses the splice. Stateless completions could still install whole heads.
  - (d) Move the effort line out of the cached head into the dynamic turn. Not template-faithful: the template writes it at the top of the System block.
- **Why:** requirement 6 asked for the options, not an implementation.

### 5. CALL — vision with NO effort resolves to 0, not `default_effort`

- **What:** `render_vision_prompt` resolves an absent effort as 0, the family's cheapest point. The system-block injection in `run_vision_completion` happens only for an explicit effort, as before.
- **Where:** `inference/vision_batched.py:606-617`.
- **Proposal:** keep it.
- **Why:** None resolved to LOW before, which was always a family's lowest point, and the figure/OCR callers rely on the content-forced, non-thinking shape. Under step 1, a gemma server resting at 100 would open thinking on every figure read. This is the one site that does not take the request default from step 1. It still goes through the one resolver.

### 6. CALL — "gate family" now means "its points disagree on `think`"

- **What:** `EffortSpec.gated` replaces "declares gate_levels". chatml (Step-3.7) lists low/medium/high, all thinking, in its old gate, so through the shim it is no longer a gate family. Its session head-swap would therefore no longer stand down. Its explicit legacy "none" also no longer closes its gate: 0 resolves to the low point at 10, which thinks. Before, "none" closed the gate but rendered the literal text "Reasoning: none".
- **Where:** `formats/schema.py:341` (`gated`), `inference/backends/llama_cpp_backend.py:488`.
- **Proposal:** wave 2 decides whether chatml gets a 0 point (think false; which line?). There is no live effect today: `step37-flash-196b-a11.yaml` has `resident_seq_cache: false`, so head-swap never runs there.
- **Why:** "the gate switches per turn" is what the stand-down protects. A family whose points all think never switches.

### 7. CALL — head-swap eligibility: a slot for the line, and two or more distinct lines

- **What:** it was "harmony, or a reasoning.levels map". Now it is "the family renders its line into the head (a reasoning_prefix, a post_system, or `{reasoning}` in the template) AND its resolvable points give two or more distinct lines". Pins are keyed by the line text and each head is built at the point's `at`.
- **Where:** `inference/backends/llama_cpp_backend.py:427-475`.
- **Proposal:** keep it.
- **Why:** mimo2/qwen/nemotron (a map but no slot) used to pin three identical heads. No config turns head-swap on for them. Under `thinking: "on"`/`"off"` every request resolves to one line, so nothing is pinned.

### 8. CALL — policy "on" serves the TOP point; "off" serves the BOTTOM with the gate closed

- **What:** design step 2. "on" used to mean canonical high. muse-glimmer has an xhigh point, so "on" there now serves "xhigh" rather than "high  " (qwen38's high and xhigh share text, so no change). "off" closes the gate even where the lowest point thinks (step-3.7, harmony), which keeps "policy off beats the gate".
- **Where:** `formats/effort.py:220-240`.
- **Proposal:** keep it. No live muse config uses `thinking: on`.
- **Why:** this is the design's wording.

### 9. CALL — the session strip follows the turn's own resolved point

- **What:** the strip's "did this turn think" bit is now the turn's resolved `think` (`SessionState.last_think`). It used to be the policy alone. Before any turn has rendered it falls back to the policy.
- **Where:** `core/session_manager.py:64-80`, set at `:868-871`.
- **Proposal:** keep it.
- **Why:** requirement 1 lists the strip decision as a resolver site. On a gate-closed turn the closing tag is prefilled in the prompt, never generated, so `reasoning_span` returned None anyway. The bit is now stated rather than inferred.

### 10. CALL — raw completion renders its GATE at the request's effort (bug fix)

- **What:** `run_raw_completion` built its generation prompt at the default while it swapped the head to the requested level. A gate family got the head's effort with the wrong prefill. It now passes the effort to `build_full_prompt`.
- **Where:** `core/inference.py:711-716`.
- **Proposal:** keep it.
- **Why:** one resolution for every render of one request.

### 11. CALL — streaming completion now takes an effort; chunks do not report it

- **What:** `stream_completion` took no level at all. It now takes `effort` (and the `reasoning` alias) for the gate, the head-swap and the think-hold, as `run_completion` does. `CompletionChunk` does not carry `requestedEffort`/`effortPoint`: per-chunk fields would be odd, and there is no final-summary chunk type.
- **Where:** `core/inference.py:771-830`, `api/graphql_api.py:1886-1915`.
- **Proposal:** if a streaming caller needs the served point, add it to the final `isComplete` chunk.
- **Why:** the design lists "the streaming path".

### 12. CALL — the tool path still ignores the effort

- **What:** `completion(useTools: true)` and `streamCompletion(useTools: true)` drop the effort, as they dropped `reasoning`. It is still validated.
- **Where:** `api/graphql_api.py:1321-1328`, `:1908`.
- **Proposal:** decide whether tool completions should honor it. `run_tool_completion` renders its own generation prompt.
- **Why:** this preserves the old behavior. Changing it is out of scope.

### 13. CALL — deprecated `reasoning=` keyword aliases inside the engine

- **What:** besides the API alias, the renderer methods (`render_system[_segments]`, `render_generation_prompt[_segments]`, `prefills_think_opener`, `think_hold`), `run_completion`, `run_raw_completion`, `stream_completion`, `run_vision_completion`, `session_turn` and `session_turn_complete` keep a `reasoning=` keyword. It goes through LEGACY_NAMES, and `effort` wins.
- **Where:** `formats/renderer.py:64`, `:145`, `:282`, `:327`; `core/inference.py:401`, `:668`, `:771`, `:1911`; `core/session_manager.py:655`, `:1451`.
- **Proposal:** remove them once wave 2 has converted its golden tests. `onboarding/parity.py:121` and `onboarding/slot_sweep.py:132` (outside my partition) call `run_completion(reasoning=...)` and should then move to `effort=`.
- **Why:** this keeps the suite green and the onboarding scripts working during the transition. Internally the value is an int.

### 14. CALL — I edited `configs/reference.yaml`, which is outside my partition

- **What:** two commented stub lines (`# default_effort:` / `# effort_points:`) after `thinking_mode`.
- **Where:** `configs/reference.yaml:693-697`.
- **Proposal:** wave 2 replaces them with the full documentation.
- **Why:** `tests/test_reference_config_coverage.py` fails for any ModelConfig field reference.yaml does not mention, and the schema change (my partition) required the new fields. The edit is the minimum needed for green, it is clearly marked, and no concurrent agent owns the file.

### 15. MAP — the shape of the `effort_points` override

- **What:** `model.effort_points` is a list of `{at, think, line}`, the same shape as a format's `effort.points`. It replaces the family's points and keeps the family's range. A range cannot be overridden.
- **Where:** `core/config.py:264-270` and its validator; `formats/effort.py:172`.
- **Proposal:** add `effort_range` if a card ever needs one.
- **Why:** the name says points. The design says "the same shape" without saying which shape.

### 16. CALL — values inside a native range get no pinned head

- **What:** pins cover a family's POINTS only. A deepseek41 value inside 1–100 is served by the gate on the default head, never by an invented pin. On a gate family the completion path now returns early with a debug line instead of warning "no pinned head".
- **Where:** `inference/backends/llama_cpp_backend.py:3030-3054`.
- **Proposal:** keep it. See 4 for the real fix.
- **Why:** one head per integer would be 100 heads.

### 17. MAP — the shim's placements that wave 2 should confirm per card

- **What:** the shim follows the design's default table, applied mechanically:
  - a low that closes the gate goes to 0;
  - high goes to 100 when it is the top level, 75 under an xhigh;
  - families with no map get identity points 10/50/100 (glm4, laguna, olmo and paddleocr never render them).
  
  Two cases a card may overrule: tekken's low/medium render `"none"` (the model's own off value) but are ungated, so they sit at 10/50 thinking; hunyuan3's medium renders hy3's "low" effort at 50.
- **Where:** `formats/schema.py:351-406`.
- **Proposal:** wave 2 writes explicit `effort:` blocks and lists any departures from the cards.
- **Why:** a compatibility shim must reproduce the old renders, and it does: `tests/test_effort_line.py::test_shim_legacy_levels_render_as_before_on_every_unconverted_family`.

### 18. MAP — write `default_effort` explicitly in the configs that use the alias

- **What:** the `thinking_mode` alias maps medium to 50. On gemma, 50 resolves to 100 only through the tie rule; on harmony it is medium.
- **Where:** `core/config.py:658-666`; configs: `gemma-4-31b.yaml:54` (medium), `step37-flash-196b-a11.yaml:37` (medium), the gpt-oss configs (low/medium), muse (low), mistral-medium (low).
- **Proposal:** wave 2 writes `default_effort: 100` for gemma-4-31b (an honest "thinking-ON head"), and the alias value elsewhere.
- **Why:** do not lean on the tie rule (1) for a resting head.

### 19. CALL — `thinking_mode` alias details

- **What:**
  - The alias now accepts every LEGACY_NAMES key; before, it accepted none|low|medium|high.
  - When both `thinking_mode` and `default_effort` are stated, `default_effort` wins silently. That differs from `resident_strip_reasoning` / `strip_prior_reasoning`, which refuse to disagree.
  - `default_effort` is strict: an int 0–100. Digit strings, names and bools are rejected.
- **Where:** `core/config.py:641-666`, `:280-305`.
- **Proposal:** keep it. If the operator prefers the refuse-to-disagree rule, it is a three-line change.
- **Why:** the alias is a spelling with a short life (wave 2 removes it from the configs).

### 20. CALL — junk values now raise everywhere

- **What:** an unknown name or an out-of-range number raises ValueError at the API (a GraphQL error) and at every engine entry point. An unknown level used to pass through: rendered literally in heads, or by membership test in the gate.
- **Where:** `formats/effort.py` `parse_effort`; `api/graphql_api.py:979`.
- **Proposal:** keep it.
- **Why:** "an unmapped value must never render as literal text". Failing loudly at the boundary is the only way to guarantee that.

### 21. CALL — telemetry field names

- **What:** `requestedEffort` (the request's own value after alias parsing; null when absent) and `effortPoint` (the resolved point's `at`, or the native value inside a range) on `CompletionResponse`, `RawCompletionResponse` and `VisionCompletionResponse`, and in session completions. Remote-routed completions report null. Log lines use `ResolvedEffort.describe()`, e.g. "effort 37 -> 37 (native, think on)".
- **Where:** `api/graphql_api.py` (the response types), `core/inference.py:215`, `core/session_manager.py:83`.
- **Proposal:** the agent side records `effortPoint` in traces (its partition).
- **Why:** the design says "report the requested effort and the resolved point".

### 22. CALL — heads resolve against their own config; the text renderer still reads the active one

- **What:** `build_static_tokens` resolves against the config it is given, so a secondary's head follows its own policy and points. Vision resolves against the serving model's config. The text path's renderer calls `resolve_effort` with the ACTIVE config, as `resolve_thinking` did.
- **Where:** `preprocessing/builder.py:205`, `core/inference.py:~2010-2040`, `formats/renderer.py:64`.
- **Proposal:** none now. This is part of the existing "de-globalize the request path" work.
- **Why:** this is a pre-existing limitation, now narrower than before.

### 23. CALL — a family may not declare `effort:` together with the old fields

- **What:** `FormatSchema` refuses a yaml that has both `effort:` and `reasoning.levels` / `thinking.gate_levels`. `reasoning_default` is kept in the schema as deprecated and ignored, and I removed it from the three converted yamls.
- **Where:** `formats/schema.py:458-472`, `:186-193`.
- **Proposal:** keep it. Wave 2 deletes the old map when it adds `effort:`.
- **Why:** one source of truth. A converted family carries nothing that could be read by mistake.
