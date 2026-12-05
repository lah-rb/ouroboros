# The effort each step should request: recommendations for review (2026-12-04)

The operator (2026-12-04, on QUESTIONS.md A3): "Have agents look through all of the flows and subflows an make a
recommendation for the thinking they think most models will need for that step."

Three agents read every model call that Ouroboros makes, both CUE inference steps and the calls Python actions make
inside flows. Nothing has been edited: every row below is a proposal. The full tables, one row per call with its
reason and confidence, are in:

- [recs/code_core.md](recs/code_core.md): 48 calls (38 CUE sites, 10 Python calls);
- [recs/shared_swarm_ops.md](recs/shared_swarm_ops.md): 47 calls in flows/shared, contract_swarm and ops (29 CUE, 18
  Python);
- [recs/scrapers_and_python.md](recs/scrapers_and_python.md): 59 calls in the scraper, curator, extractor and synth
  flows plus the rest of agent/ Python. Where a call also appears in shared_swarm_ops.md, it took that file's value.

The scale the agents used: 0 none, 10 a glance, 50 moderate, 75 substantial, 100 maximum.

## Applied 2026-12-04

The operator: "the step recommendations look solid. Go ahead and apply them."

- 38 compiled changes (efforts and caps across 70 flows) and about 30 Python call sites.
- The wiring defects are fixed:
  - rewrite_symbol and capture_bail now send their effort (`ast_actions._wrapper_turn_config`, with tests in
    `tests/test_rewrite_turn_injections.py`);
  - `_curate_turn` / `_session_text` take an effort (`tests/test_corpus_lane_efforts.py`);
  - the scraper settings are restored (the frozen-v1 hashes updated in `tests/test_scraper_v1_frozen.py`).
- Choices made while applying, where the list left a choice open:
  - resolve_fix_target is 0 at all four sites;
  - run_session plan_interaction is 10, as recommended;
  - the content batch is 10 and its serial twin stays 75;
  - caps: design_plan 6,144 → 12,288; judge_grounding 4,096 (it had none); review_contracts 4,096 → 8,192 at both
    sites; no other cap changed.
- **Four calls the two recs files rated differently.** They were settled by measurement, at the operator's suggestion
  ("muse glimmer on synthetic turns at each level and have the results judged blind"). The results are in
  [disputed_calls/RESULTS.md](disputed_calls/RESULTS.md); the operator: "Embrace the experiment results."

| call | §3's value | code_core.md's | measured and applied |
|---|---|---|---|
| localize_fix_target | 50 | 10 | **50**: +2.1 ± 0.95 judge points over 10; right 9 of 10 against 7 |
| derive_project_goals, functional goals | 50 | 75 | **50**: level with 75 (+0.03 ± 0.30) at 27 % fewer tokens |
| translate_data_ops_turn | 50 | 10 | **10**: all levels correct and scored identically; 10 is the cheapest |
| rewrite_frame_turn | 75 | 10 | **50**: all levels correct; 75 adds nothing over 50, which led on one scenario's import placement |

What a value serves, after nearest-point resolution (ties go to the higher point):

| effort | binary families (gemma, mimo2, qwen, glm4, laguna, nemotron) | gpt-oss | qwen38 | hy3 | deepseek41 |
|---|---|---|---|---|---|
| 0 | off | low | off | no_think | chat mode |
| 10 | off | low | low | low | 10 |
| 50 | **on** | medium | low | low | 50 |
| 75 | on | high | xhigh | high | 75 |
| 100 | on | high | xhigh | high | 100 |

So below 50 thinking is off on most families; from 50 up it is on. 75 and 100 differ only on deepseek41, deepseek4 and
muse.

## 1. Wiring defects to fix before any value matters

1. **patch `rewrite_symbol`'s `effort: 75` never reaches the model**
   ([patch.cue:158](../../flows/code_core/patch.cue#L158)). Two agents found this independently.
   - The step runs through the wrapper action `rewrite_symbol_turn`. The wrapper reads only `temperature` from the
     turn and calls `session_inference` with that alone
     ([ast_actions.py:1119](../../agent/actions/ast_actions.py#L1119)).
   - The runtime applies a step's effort only on its own inference and turn paths, not to custom actions.
   - So the main symbol-repair edit has always run at the server default. `capture_bail_turn` has the same gap
     ([ast_actions.py:2109](../../agent/actions/ast_actions.py#L2109)).
2. **The scraper's 08-16 settings were lost in a merge, not chosen.** Merge a04b52fd (2026-08-23) took the unpinned
   side in acquire_catalog, discover, plan_research and research_gate. The steps were later copied unpinned into
   catalog_work, discover_work, v2 and v3. Proposed: restore them.
   - tag_papers ×3: 0;
   - refine_queries ×3: 10;
   - design_plan: 75;
   - judge_grounding: 75.
3. **One curation helper carries three kinds of call.** `_curate_turn` / `_session_text` serves review, pack windows
   and ambiguity review. It needs an `effort` parameter before the values for those calls can take effect.
4. **On vision, sending 0 is not the same as sending nothing.**
   - With no effort, the server forces the content channel: no thinking, even on muse
     ([vision_batched.py:600-630](../../llmvp/inference/vision_batched.py#L600)).
   - With 0, the request gets the family's 0 point in thinking mode. On muse that is low, in its own channel, which
     spends the cap.
   - So the five vision readers (paddle OCR, VL triage, figtext, OvisOCR2 re-read) should **stay unset**.
5. **A call routed to a boss never sends its effort** (QUESTIONS.md A7). That covers do_consult, and any author,
   review or reconcile step a yaml routes to a boss. Their values are marked n/a.

## 2. Unset calls under small token caps (the risk the defaults create)

These calls send no effort, so they get `default_effort`: 100 on gemma-4-31b, 75 on deepseek-v4.1. Each has a cap
too small to think in:

| call | cap | proposed |
|---|---|---|
| deep_research panel vote ×3 | 256 | 0 |
| deep_research proposers ×3 | 768 | 0 |
| deep_research decompose, merge_reflect | 1,024 | 10 |
| curation charter_check | 1,024 | 0 |
| swarm fan_out_triage | 2,048 | 10 |
| mission_control resolve_fix_target (a menu; the cap followed 43 runaway generations) | 4,096 | 0 |

When the vote returns empty, selection silently falls back to candidate order.

## 3. Changes of 25 or more

| step | file | now | proposed | confidence | the agent's reason, short |
|---|---|---|---|---|---|
| design_reconcile | code_core/design | 50 | **100** | medium | also the design gate's repair path; two misses fail the mission with zero files written (abcfb6c5) |
| detect_tooling | code_core/set_env | 0 | **50** | medium | no longer "pure observation": writes install/test/lint commands to `.agent/env.json`, which every later validation reads |
| plan_checks | code_core | 75 | **10** | medium | lists at most 8 commands; its 75 came from evidence about a different step |
| extract_architecture | code_core | 10 | **50** | medium | |
| generate_rewrite | code_core | 100 | **75** | medium | fires repeatedly as the repair fallback |
| decompose_directive | code_core | 75 | **100** | low | |
| ask_question | code_core | 50 | **10** | low | |
| evaluate_ux_session | code_core | unset | **50** | medium | |
| sanity_plausibility | ops_task | 75 | **50** | medium | its own prompt calls it the light rung; the judge and verify steps follow |
| probe_generate | ops_task | unset | **75** | high | writes code whose result becomes a required check; its quality_gate twin asks for high |
| author_contracts ×3 | contract_swarm | unset | **75** | medium | the swarm's highest-leverage turns; the 08-16 "reason-then-format" worry does not apply to a thinking channel |
| author_data_registry ×3 | contract_swarm | unset | **50** | medium | |
| fan_out_workers ×2 | contract_swarm | unset | 50 | low | |
| work | escalate | unset | **50** | medium | the same shape as diagnose_issue's investigate step (set to medium 08-22) |
| conclude_route | router | unset | 50 | medium | |
| synthesize | deep_research | unset | 50 | low | |
| design_plan, judge_grounding | scraper | unset | 75 | medium | the lost 08-16 settings (section 1) |
| rewrite_frame_turn, _author | Python | unset | 75 | medium | |
| author_test | code_core, Python | unset | 75 | low | |
| derive_project_goals (functional goals), translate_data_ops_turn, localize_fix_target, swarm_generate_symbols | Python | unset | 50 | low–medium | |

Every other change is between unset and 0 or 10. These are guard rails: most corpus calls send nothing today, and
muse (the main corpus model) rests at 10, so on today's corpus fleet they change nothing. They protect against a
lane moving to gemma-4-31b (100) or DeepSeek (75). The highest-volume ones:

- pack windows, translation, the tag lane and curate_pack_data: 0;
- compile_directive_report (the most frequent call in code_core): 0;
- curate review: 10.

## 4. Where the agents disagree with a ruling, or with each other

- **run_session `plan_interaction`: 0 → 10**, low confidence, against the operator's acceptance of 0. In ops this turn
  writes the solving commands. A 07-25 blind panel scored medium 31.7 against router-low 24.7 on this step, but the
  comparison is confounded.
- **`resolve_fix_target`:** 0 in code_core's mission_control, 10 in the contracted, integrated and swarm variants. The
  steps are near-identical menus, so they should probably agree.
- **The content batch sends nothing; its serial twin asks for 75** for the same data files. One of them should
  change.

## 5. Caps to change along with the effort

- review_contracts: 4,096 at 75;
- reconcile_integration: 16,384 at 100, a budget its whole-package re-emit must also fit in;
- author_contracts: 16,384;
- swarm triage: 2,048;
- judge_grounding sets no `max_tokens`, so the server reserves 16,384 tokens of KV for it on every call.

For scale: hy3's one explicit-high step spent 2,798 thinking tokens.
