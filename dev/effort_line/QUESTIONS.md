# The effort line: the operator's review list (wave 3, 2026-12-04)

This list merges `questions/engine.md`, `questions/agent.md` and `questions/formats.md` with the reviewer's own
findings, with duplicates removed. Kinds: **MAP** (which numbers a family or config maps to), **STEP** (what a step
requests), **CALL** (a judgment an agent made). Links are relative to this file. `E#`, `C#` and `F#` cite the
entries in engine.md, agent.md and formats.md. Nothing is committed.

## Read these first

1. **DeepSeek-V4.1's depth is still inert** (A4). The effort line lives only in the cached head, and
   `deepseek-v4.1-flash.yaml` sets no `default_effort`, so every thinking turn serves "effort unstated", which is
   off-template. Choose unset, 75 or 100 (the same choice applies to the Mac's V4 config). Per-turn depth is an
   engine change.
2. **An absent effort now means `default_effort`, not "the lowest"** (A3). 22 flow inference steps declare no
   effort (list in §c), and many Python calls send none. On gemma-4-31b (100) all of them now THINK. On hy3 (50)
   they think cheaply. Vision is the one exception: there, an absent effort resolves to 0.
3. **The tie rule** (A1). A tie goes to the higher point: gemma's 50 turns thinking on, and 75 serves the top point
   on harmony, chatml and tekken. The legacy "high" serves "high" on harmony only because of this rule.
4. **0 against 10 on the 11 formerly-low steps** (§c, E1–E2). Nine CUE steps and three Python calls now ask 0. They
   stop thinking on step-3.7 and qwen38, where low thought shallowly before. Two steps stay at 10 and now THINK on
   deepseek41 and hy3.
5. **Fleet compatibility** (A5). Every server older than this change gets legacy names through a per-route
   fallback; that includes the local server, which serves `ouroboros-fleet` at 2b154d65. 0 is sent as "none".
   On an old head-swap server, "none" serves the RESTING head, which is high on muse-glimmer-30b-swarm. The Mac's
   error text is not verified.
6. **The head-swap stand-down blocks families whose depth lives in the head** (A6): chatml, qwen38, deepseek4 and
   hy3 are gated now. This has no live effect today. Options are given in A6, without a redesign.

## (a) Decisions with system-wide effect

**A1. The tie rule: a tie goes to the HIGHER point** ([effort.py:237](../../llmvp/formats/effort.py#L237); E1).
- What it decides: gemma 50 → on; harmony, chatml and tekken 75 → their top point (harmony's legacy "high" stays
  "high").
- With ties going down: 50 is off on every binary family, the legacy "high" serves "medium" on harmony, and
  gemma-4-31b's head would need its explicit 100 (it already has it, F9).

**A2. `LEGACY_NAMES` = none 0, low 10, medium 50, high 75, xhigh 100, max 100**
([effort.py:39](../../llmvp/formats/effort.py#L39); restated in [agent/effort.py:46](../../agent/effort.py#L46); E3).
- One fixed table serves the API alias, the config alias and the agent's fallback.
- On deepseek41 the names fall inside the native range: "low" thinks at 10, and medium/high render 50/75. The old
  map gave chat mode, 75 and 100.
- A test now pins that the agent's copy equals LLMVP's source.

**A3. What an absent effort means: `default_effort`; unset → 0** ([effort.py:224-228](../../llmvp/formats/effort.py#L224); E2, F10).
- It used to be LOW whatever `thinking_mode` said. Now one number sets both the resting head and the unrouted request.
- A gate family cannot have both a thinking head and an unrouted request that does not think. Who this changes:
  - gemma-4-31b: unrouted requests think;
  - hy3: unrouted requests think cheaply;
  - step37: per-request heads render "medium".
- The 22 undeclared steps are listed in §c.
- Vision departs from the rule and uses 0 (D1).

**A4. DeepSeek: the effort line lives in the cached head** (E4, F11;
[deepseek-v4.1-flash.yaml:90](../../llmvp/configs/deepseek-v4.1-flash/deepseek-v4.1-flash.yaml#L90),
[deepseek-v4-flash.yaml:177](../../llmvp/configs/deepseek-v4-flash.yaml#L177)).
- Gate families keep only the per-turn gate, so the depth is whatever `default_effort` built into the head.
- The options:
  - (a) set 75. Every thinking turn says "Effort 75", and a 0 turn keeps the line with the gate closed. This is
    the engine agent's interim proposal.
  - (b) re-prefill the head per session: about 90 s per change.
  - (c) pin heads at 0/50/75/100: about 1.6 GB per card, and the splices refuse length changes.
  - (d) move the line into the turn: off-template.
- V4 on the Mac: unset gives no paragraph; 75 gives HIGH; 100 gives MAX.

**A5. Fleet compatibility** ([inference.py:465](../../agent/effects/inference.py#L465), `_put_effort` :637,
`_effort_rejected` :652; C1, C2, F15).
- How the fallback works:
  - Every request carries `effort`. If the server refuses the field at variable coercion, the agent re-sends that
    request ONCE with `legacy_reasoning_name(effort)`.
  - The downgrade is remembered per `endpoint|model` route and never re-probed. The match is on that exact
    message, so other errors pass through.
- Verified here:
  - strawberry returns HTTP 200 carrying that text;
  - the regex matches all three request types;
  - a second, unrelated error still surfaces after the downgrade.
- Open:
  - the Mac's error text;
  - 0 → "none" against "low" (C2: "none" serves an old head-swap server's resting head);
  - the Mac and fleet checkouts must be synced whole (formats, schema, config.py and configs together).

**A6. Head-swap stand-down: "gated" = the points disagree on `think`**
([llama_cpp_backend.py:488](../../llmvp/inference/backends/llama_cpp_backend.py#L488), install :2876, splice
:2978; E6, F18). This is right for gemma, whose head carries `<|think|>`. chatml, qwen38, deepseek4 and hy3 are now
gated too, so a future resident per_request config of theirs would lose per-turn depth. Options (none implemented):
- (a) **Keep it.** No live config is affected: step37 has no resident cache, qwen38 runs policy on/off, and
  deepseek4 and hy3 have no swap.
- (b) **Per request, not per family:** never install or splice a NON-thinking point's head, and let the gate close
  that turn; swap freely between thinking points.
  - gemma is still safe (its off head is never installed), and the 2026-08-21 failure (a turn-0 off head) cannot
    recur.
  - Pins for off points become unnecessary.
  - The length check still refuses unequal splices (deepseek4's HIGH/MAX).
- (c) **A family flag** (e.g. `effort.head_carries_switch: true` for gemma/hy3): stand down only for those
  families. This is a schema addition.
- (d) **Splice only between same-`think` points** (F18's second proposal). It differs from (b) in that it compares
  against the current head.
- Tekken's `think: true` at "none" (F5) exists only to stay ungated. Under (b) it could become `false`.

**A7. A remote boss never receives the effort** ([runtime.py](../../agent/runtime.py) model-override guard; C7).
do_consult's 100 is inert, as xhigh was. Whether LLMVP's remote providers should map effort (e.g. to a thinking
budget) is LLMVP's call.

**A8. The deprecated aliases' lifetime** (E13, E19, F20).
- Three aliases remain:
  - the API's `reasoning`;
  - the config's `thinking_mode` (no live config uses it now);
  - the engine's `reasoning=` keywords, which are now called only by alias tests, since the onboarding tools were
    moved in this audit.
- Remove them once the Mac and fleet run the new LLMVP and the dev probes move to `effort`; the dev probes are
  dev/think_matrix.py and 11 others that post names.

## (b) MAP: families and configs

The default placement is: off → 0; a low that thinks → 10; medium → 50; high → 75, or 100 when it is the top;
xhigh → 100; binary families 0 / 100. **D** = departs from the default placement.

| family | points (at: think, line) | departure / note |
|---|---|---|
| deepseek41 | 0 F chat mode; range 1–100 T "Reasoning Effort: {effort} …" | design reference |
| gemma | 0 F `"  "` (padded); 100 T `<|think|>` | design reference |
| harmony | 10 low · 50 medium · 100 high (all T, no off point) | design reference; 0 serves low |
| glm4, laguna, mimo2, nemotron, qwen | 0 F "" · 100 T "" | binary, no slot in the head |
| chatml (step-3.7) | **0 F "low"** · 10 T low · 50 T medium · 100 T high | **D**: the measured omit-the-opener off state at 0 (line "low", so the head length is equal); chatml becomes gated (F1, E6) |
| deepseek4 | 0 F "" · **75 T HIGH** · 100 T MAX | **D**: placed like V4.1 (75 = high, 100 = max); the legacy "high" serves HIGH, not MAX; alt 0/50/100 keeps the old renders (F2) |
| hunyuan3 | 0 F no_think · **10 T low** · 100 T high | **D**: hy3's own low at 10 (the shim had it at 50), so a legacy "low" THINKS now; alt 0/50/100 (F3) |
| qwen38 | **0 F ""** · 10 & 50 T low sentence · 75 & 100 T xhigh sentence | **D**: a new 0 point = the template's off form; the neutral is placed nowhere (F4) |
| tekken | 0 T none · **50 T none** · 100 T high | **D**: "none" up to 74, `think` true everywhere (to stay ungated for mistral-medium's head swap); alt binary 0/100, where 50 thinks (F5) |
| muse-glimmer | 10 low · 50 medium · 75 high · 100 xhigh (T) | default table; no off point; policy "on" now serves xhigh (F8) |
| olmo | 100 T "" (one point) | always thinks; the policy alone switches it (F6) |
| paddleocr | 0 F "" (one point) | never thinks (F7) |

| config | `default_effort` → served | note |
|---|---|---|
| [gemma-4-31b.yaml:59](../../llmvp/configs/gemma-4-31b.yaml#L59), archive/gemma-4-26b-a4b | **100** → `<|think|>` | **D**: the table gives 50, which reaches on only through A1; unrouted requests now think (F9, E18) |
| [hy3-reap-200b-a21.yaml:134](../../llmvp/configs/hy3-reap-200b-a21.yaml#L134) | 50 → hy3 low | unrouted requests think cheaply; 0 would bring back the measured "no_think head closes medium/high" failure (F10) |
| deepseek-v4.1-flash, deepseek-v4-flash (the Mac) | unset → 0 | the operator's call (A4, F11) |
| [step37-flash-196b-a11.yaml:41](../../llmvp/configs/step37-flash-196b-a11.yaml#L41) | 50 → medium | unrouted vision and per-request heads now render medium, not low (E2) |
| [gemma-4-12b-3060.yaml:102](../../llmvp/configs/gemma-4-12b-3060/gemma-4-12b-3060.yaml#L102) (+ -vl), [mistral-medium-3.5-128b.yaml:69](../../llmvp/configs/mistral-medium-3.5-128b.yaml#L69) | 10 → the 0 point | the table value; writing 0 would say the same thing literally |
| qwen3.8-27b-nothink, -cuda-translate, flash-next-…-nothink | policy off → 0 | the head loses its low sentence (now the template's off form): **delete their `data/*.tokens.bin` before the next boot** (F17) |
| muse-glimmer-30b-swarm 75; gpt-oss corpus-131k 50; other gpt-oss / muse 10 | the table | resting heads unchanged (F17 checked point by point) |
| every config | no `effort_points` | no card disagrees with its family (F12); the override replaces the points and keeps the family's range (E15) |

## (c) STEP: what each step requests

`J` = a per-step judgment (the reason and the alternative are in agent.md). The rest follow the table (low 10,
medium 50, high 75, xhigh 100). Lines are the `config: effort:` lines.

**shared**

| step (file:line) | purpose | old → new | |
|---|---|---|---|
| run_session plan_interaction ([:148](../../flows/shared/run_session.cue#L148)) | tester's 3-option menu | low → **0** | J (alt 10: the arg is a shell command) |
| consumer_session plan_interaction ([:127](../../flows/shared/consumer_session.cue#L127)) | type or stop | low → **0** | J |
| classify explore ([:99](../../flows/shared/classify.cue#L99)) | scout menu (run/read/conclude) | low → **0** | J (alt 10: conclude is a verdict) |
| research plan_queries ([:73](../../flows/shared/research.cue#L73)) | search queries | low → 10 | J kept (alt 0, or 50 per the policy synthesis; **thinks on ds41/hy3**) |
| research summarize ([:119](../../flows/shared/research.cue#L119)) | compress results | low → **0** | J (alt 10) |
| escalate do_consult ([:324](../../flows/shared/escalate.cue#L324)) | boss consult | xhigh → 100 | inert (model-routed, A7) |

**code_core**

| step (file:line) | purpose | old → new | |
|---|---|---|---|
| add_symbol generate_new_symbol (:92) | code-gen | high → 75 | |
| build_structure generate_all_files (:88) | one-shot files | high → 75 | |
| build_structure_session generate_file (:159), repair_file (:263) | code-gen, repair | high → 75 | |
| create _generate_step (:83; content + tests) | code-gen | high → 75 | |
| design_and_plan design_initial (:250), design_gate_critique (:398) | design, gate | xhigh → 100 | |
| design_and_plan design_reconcile (:289) | reconcile | medium → 50 | |
| diagnose_issue investigate (:300) | trace or conclude | medium → 50 | |
| ingest_workspace extract_architecture ([:132](../../flows/code_core/ingest_workspace.cue#L132)) | architecture from a tree | low → 10 | J kept (alt 0 or 50; **thinks on ds41/hy3**) |
| interact offer_world_menu ([:238](../../flows/code_core/interact.cue#L238)) | context menu | low → **0** | J |
| interact plan_interaction (:282), plan_interaction_explore (:331) | charters | medium → 50 | |
| interact evaluate_in_session (:480), evaluate_outcome (:607), derive_acceptance (:727) | verdicts | high → 75 | |
| patch rewrite_symbol (:158) | code-gen | high → 75 | |
| polish_gate write_brief (:98), ask_question (:185), summarize_experience (:225) | brief, reflection | medium → 50 | |
| polish_gate conclude (:274), triage_findings (:330) | verdicts | high → 75 | |
| project_ops declare_artifacts ([:111](../../flows/code_core/project_ops.cue#L111)) | enumerate files | low → **0** | J |
| project_ops plan_setup (:156) | setup plan | medium → 50 | |
| quality_gate plan_checks (:118), probe_generate (:192), summarize (:534), judge_finding (:666) | plan, verdicts | high → 75 | |
| quality_gate analyze_deps ([:252](../../flows/code_core/quality_gate.cue#L252)) | import scan | low → **0** | J (alt 10: name mapping is sometimes ambiguous) |
| quality_gate plan_ux_charter (:395) | charter | medium → 50 | |
| replan decompose_directive (:134) / decompose_repair (:188) | decomposition | high → 75 / medium → 50 | |
| rewrite offer_context_menu ([:177](../../flows/code_core/rewrite.cue#L177)) | context menu | low → **0** | J |
| rewrite generate_rewrite (:245) | whole-file rewrite | xhigh → 100 | |
| set_env detect_tooling ([:68](../../flows/code_core/set_env.cue#L68)) | observation | low → **0** | J |

**contract_swarm / ops**

| step | purpose | old → new |
|---|---|---|
| build_contracts review_contracts (:214); build_structure_integrated review_contracts (:195) | critique | high → 75 |
| build_structure_contracted generate_all_files (:190) | code-gen | high → 75 |
| build_structure_integrated reconcile_integration (:297) | seam reconciler | xhigh → 100 |
| ops_task plan_charter (:201), reground_criteria (:274), sanity_plausibility (:432), judge_step (:543), verify_completion (:592) | plan, verdicts | high → 75 |
| ops_task plan_provision (:148), reground_output_format (:365) | setup, contract | medium → 50 |

**Python calls**

| call (file:line) | purpose | old → new | |
|---|---|---|---|
| deep_search `_CONDENSE_CFG` ([:63](../../agent/actions/deep_search_actions.py#L63)) | condense | low → **0** | J (the spec names condense) |
| deep_research `_EXTRACT_CFG`, `_VERIFY_CFG` ([:80-81](../../agent/actions/deep_research_actions.py#L80)) | extract / skeptic, 384-token cap | low → **0** | J (VERIFY alt 10–50 with a larger cap) |
| diagnosis_session conclude fallback (:1280), widening scan (:1681) | change_spec, seam hunt | high → 75 | |
| mission_actions untested-equivalence ([:4519](../../agent/actions/mission_actions.py#L4519)) | COVERED / NEW | none → 0 | the table |
| table_triage `TRIAGE_EFFORT` ([:48](../../agent/table_triage.py#L48)) | muse vision triage | medium → 50 | the Mac is sent "medium" |

**Undeclared: 22 inference steps that send NO effort** and are served `default_effort` (A3); new reviewer
finding, none listed before:
- mission_control (and its -contracted / -integrated / -swarm variants) resolve_fix_target;
- quality_gate evaluate_ux_session; deep_search reflect; escalate work;
- build_contracts / build_structure_contracted / build_structure_integrated author_data_registry and
  author_contracts;
- ops_task probe_generate; plan_research design_plan; research_gate judge_grounding;
- the scraper sets' tag_papers ×3 and refine_queries ×3.

The question for each is whether it should declare an effort. On gemma-4-31b every one of them now thinks.

## (d) CALL: judgment calls to confirm

| # | what (where) | choice | alternative |
|---|---|---|---|
| D1 | vision with no effort ([vision_batched.py:612](../../llmvp/inference/vision_batched.py#L612); E5) | 0, not `default_effort`: figure/OCR callers depend on the content-forced shape | the design's step 1 (a gemma server resting at 100 would think on every figure) |
| D2 | what "gated" means ([schema.py:309](../../llmvp/formats/schema.py#L309); E6) | the points disagree on `think` | a per-family flag (see A6) |
| D3 | head-swap eligibility (backend :472; E7) | a slot for the line AND ≥ 2 distinct lines; pins keyed by line text | the old "harmony, or has a level map" (it pinned identical heads for mimo2) |
| D4 | policy "on"/"off" ([effort.py:220](../../llmvp/formats/effort.py#L220); E8) | on = the top point (muse: xhigh); off = the bottom with the gate closed | on = 75 |
| D5 | session strip bit ([session_manager.py:64](../../llmvp/core/session_manager.py#L64); E9) | the turn's own resolved `think`; the policy before any turn | the policy alone |
| D6 | raw completion gate (core/inference.py:719; E10) | bug fix: the prompt is rendered at the request's effort | n/a |
| D7 | streaming (E11) | takes an effort; chunks do not report the served point | put it on the final `isComplete` chunk |
| D8 | the tool path ([graphql_api.py:1317](../../llmvp/api/graphql_api.py#L1317); E12) | ignores the effort (validated only), as before | honor it in `run_tool_completion` |
| D9 | override shape ([config.py:269](../../llmvp/core/config.py#L269); E15) | `effort_points` = points only, keeps the family's range | add `effort_range` when a card needs it |
| D10 | range values (E16) | no pinned head (the gate on the default head) | per-value heads (100 heads) |
| D11 | `thinking_mode` alias ([config.py:658](../../llmvp/core/config.py#L658); E19) | takes every LEGACY_NAMES key; `default_effort` wins silently | refuse when the two disagree (3 lines) |
| D12 | junk values (E20) | raise everywhere (a GraphQL error) | none: literal rendering was the bug |
| D13 | telemetry (E21) | `requestedEffort` / `effortPoint` on responses; **the agent records only the requested effort** | the agent queries `effortPoint` with an old-server fallback (open) |
| D14 | which config resolves (E22) | heads and vision use the serving model's config; the text renderer uses the active one | de-globalize the request path (existing work) |
| D15 | retired fields (E23, F13) | `reasoning:`, `gate_levels` and `reasoning_default` refused BY NAME; the shim deleted; `effort` required | ignore unknown keys (a stale map would read as live) |
| D16 | CUE (C3) | `reasoning?: _\|_` refuses a leftover level at compile time | silently serve the default |
| D17 | legacy names at the agent's boundaries (C4) | the effect and router read a `reasoning` name by the table (the router warns) | strict refusal |
| D18 | a bad effort (C5) | the effect raises `InferenceError`; the router ignores it loudly | the same at both |
| D19 | the record (C6) | `InferenceCall.effort` = REQUESTED; history schema v3 adds `turns.effort`; old rows replay by the table | record the wire form |
| D20 | names kept (C8) | `OURO_REASONING_OFF` drops efforts (not on vision); `…_HIGH_STEPS` asks 75; router classes low → 10, medium → 50 (it cannot ask 0) | — |
| D21 | golden tests (F14) | 3 assertions changed meaning (chatml 0, hy3 10); the **reviewer checked them against F1/F3: consistent** | — |
| D22 | docs (C10, F16, F19, E14) | CONTRIBUTING, IMPLEMENTATION and flow.cue teach the line; reference.yaml documents it; dated records and step comments kept | — |
| D23 | parity scenario ([parity.py:121](../../llmvp/onboarding/parity.py#L121); reviewer) | efforts 10 / 75 = exactly what "low" / "high" were (muse/harmony render identically) | 0 / 100 (the off/on contrast on gate families such as deepseek41, where 10 and 75 both think) |
| D24 | slot_sweep (reviewer) | `--effort N`; `--reasoning NAME` kept as an alias by the one table; result files are tagged `_e75`, not `_rhigh` | drop the alias |

## (e) Behaviour changes a user would notice

- **E1.** The 0-steps (§c J rows plus the Python 0s) stop thinking on step-3.7 and qwen38, which thought shallowly
  before. Elsewhere they behave as before.
- **E2.** plan_queries and extract_architecture (10) now think on deepseek41 (effort 10) and hy3 (hy3 low); both
  were off before.
- **E3.** Unrouted requests, i.e. the 22 undeclared steps and Python calls with no effort:
  - gemma-4-31b: they think;
  - hy3: they think cheaply;
  - step37: vision and per-request heads say medium (A3).
- **E4.** The deepseek4 (Mac) legacy "high" maps to HIGH, not MAX. There is no live effect: the head is unset and
  no swap is configured.
- **E5.** On qwen3.8, the policy-off heads drop the low sentence (the template's off form). The bakes need deleting (§b).
- **E6.** An unknown or out-of-range value is now a GraphQL error. Before, it rendered literally or quietly closed
  the gate.
- **E7.** Responses carry `requestedEffort` / `effortPoint`. Raw completions now apply the gate. Streaming honors
  the effort.
- **E8.** Archived gpt-oss configs with policy "on" and head-swap stop pinning low/medium heads. Before, a named
  request could install a head that the "on" policy contradicted.
- **E9.** `slot_sweep --reasoning high` still works but writes `…_e75.json`. Logs now print
  "effort 37 -> 37 (native, think on)".

## Audit

**Checked:**
- **One resolver.** `resolve_effort` feeds every render site: the static head, per-request heads and pins, the gate,
  vision, the strip and telemetry. No live code anywhere carries `_rank`, `gate_levels`, `reasoning.levels`,
  `_clamp_reasoning_level` or `resolve_thinking` (they survive only in history comments). Every literal "low" or
  "high" that remains is a table, the router's two trained class names, or an unrelated system (Claude CLI
  `--effort`, diagnosis confidence).
- **Resolution rules.** The tie rule, the range, the override, on/off and availability each have tests. Every
  family's 0/10/50/75/100 resolutions were dumped and match F1–F8. Every config was loaded and its resting point
  dumped: §b.
- **The aliases.** Each is defined once and parsed by one table. `effort` wins over `reasoning`, and
  `default_effort` wins over `thinking_mode`.
- **Literal text.** Every `{reasoning}` substitution takes a point's line or a range render, and unknown names
  raise at every entry point.
- **The fleet fallback.** It was probed against a strawberry server built from this venv: HTTP 200, the exact
  message, the regex matches. It is cached per route, other errors pass through, and the staged two-round downgrade
  holds.
- **History.** Old parquet files read with the null-filled `effort` column (pyarrow 24).
- **CUE.** A scratch recompile is byte-identical to `flows/compiled.json`: 53 effort sites and no `reasoning` left.
  The old→new diff over all 53 compiled steps shows exactly the 9 listed J departures. do_consult's 100 is held
  back by the model-override guard.

**Fixed:**
- `dev/bench_table_triage.py`: read the removed `TRIAGE_REASONING`, so it raised AttributeError. It now sends
  `legacy_reasoning_name(TRIAGE_EFFORT)` ("medium"), which both old and new servers take.
- `llmvp/onboarding/parity.py`: passed `reasoning="low"/"high"`. It now passes `effort` 10 / 75 (D23).
- `llmvp/onboarding/slot_sweep.py`: `--effort N`. `--reasoning` is a deprecated alias, parsed once through
  `formats.effort` (D24).
- `llmvp/configs/reference.yaml`: S6 now says `--effort 75`.
- `llmvp/tests/test_onboarding_flags.py`: +6 tests (the flag mapping, an off-line value refused, no `reasoning=`
  left in onboarding/).
- `tests/test_effort_line.py`: +2 tests:
  - the agent's restated LEGACY_NAMES equals LLMVP's source (via ast);
  - an error after the downgrade is returned, not retried.
- `CONTRIBUTING.md` and `flows/shared/flow.cue`: "unset = the family's lowest" was the retired rule. They now say
  `default_effort`, which differs per config (a comment only; compiled.json unchanged).
- `llmvp/core/inference.py`: removed a duplicated sentence in `run_raw_completion`'s docstring.

**Still open (not mine to decide, or larger than an audit fix):**
- A1–A8, the D rows and the §c J rows and undeclared steps.
- The agent does not record `effortPoint` (D13).
- An `effort_points` override that falls inside the family's range is not caught when the config loads: it fails
  at boot, in the head build. The fix is a ModelConfig validator against the family schema.
- The first effort rejection logs the request's full variables (prompt included) at ERROR, once per route.
- `llmvp/onboarding/` and `dev/bench_table_triage.py` were never black-formatted (120 columns; 4 of 5 onboarding
  files fail at HEAD), so black was not run on them. Every other directory touched is clean.
