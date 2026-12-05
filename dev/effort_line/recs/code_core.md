# code_core: the effort each step needs (2026-12-04)

The operator asked (2026-12-04): "make a recommendation for the thinking they think most models will need for that
step." This file covers every model call reached from `flows/code_core/*.cue`:

- 38 CUE inference sites, which are 39 steps (create.cue's shared base serves two);
- 10 calls that Python actions make inside those flows.

The scale is the brief's: 0 none · 10 a glance · 50 moderate · 75 substantial · 100 maximum. This was a read-only
review: nothing was edited.

## Reading notes

- **What a number changes.** Under the tie-higher rule, 50 already turns thinking ON for every binary family (0/100).
  75 serves the top point on harmony, chatml, tekken, hunyuan3 and the binary families, and qwen38 treats 75 as 100.
  - **75 against 100** differs only on muse, deepseek4 and deepseek41.
  - **0 against 10** differs only on deepseek41 (chat mode against effort 10), and on qwen38, step-3.7 and hunyuan3
    (off against shallow).
- **DeepSeek-V4.1 serves depth only from its head (A4).** Per turn, only the gate moves, so any value from 1 to 100
  serves "effort 75" there today.
- **JSON output is not a reason for 0 on its own.** The 08-16 policy warns against reasoning *inside* a constrained
  answer. A model's own think channel reasons *before* the JSON, which is the reason-then-format shape the policy
  recommends.
- **Caps.** Only two steps set `max_tokens`: both at 4,096, both menus, and both are recommended 0. Every other step
  runs to the server default.
- **Python calls are code edits.** They send whatever their config dict holds, and most hold nothing, which means
  `default_effort`. CUE cannot set them.

## Two wiring findings (not effort choices)

1. **patch `rewrite_symbol`'s `effort: 75` is never sent** ([patch.cue:158](../../../flows/code_core/patch.cue#L158)).
   - The step's action is the wrapper `rewrite_symbol_turn`. It reads only `temperature` from `turn.config`, then calls
     `session_inference(session_id, p, {"temperature": temperature})`
     ([ast_actions.py:1119](../../../agent/actions/ast_actions.py#L1119)).
   - The runtime resolves an effort only for `action: "inference"` turns, so the wrapper bypasses it.
   - So the main symbol-patch code-gen step has always served the family default. Before 12-04 that was the family's
     lowest (thinking OFF on gate families). Now it is `default_effort`, which is 0 where a config sets none.
   - `capture_bail_turn` has the same gap ([ast_actions.py:2109](../../../agent/actions/ast_actions.py#L2109)).
   - Fix: forward `turn.config.effort` in both wrappers, the way the 08-16 policy did for `conclude` and `systemic_scan`
     through `config_overrides`.
2. **set_env `detect_tooling`'s comment no longer describes its prompt.** The comment says "reports which tools exist
   on PATH — pure observation".
   [detect_tooling_rules.yaml](../../../prompts/set_env/detect_tooling_rules.yaml) now composes, for every extension:
   - the install and test-install commands (reading the test extras and the conftest plugins);
   - the formatter, syntax, import, cross-import and lint commands;
   - and the interactive prompt.

   All of it persists to `.agent/env.json`, and every later validation reads it from there.

## add_symbol.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| generate_new_symbol ([:92](../../../flows/code_core/add_symbol.cue#L92)) | body of one new symbol | 75 | 75 | high | Code-gen: policy (d)'s clearest reasoning-positive class. One symbol a call, no cap. |

## build_structure.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| generate_all_files ([:88](../../../flows/code_core/build_structure.cue#L88)) | every architecture file in one completion | 75 | 75 | medium | Once a mission; decides seam quality. Not 100: the sandwich keeps implementation at high, the thinking shares one output budget with every file, and rung 2 resamples a short batch. |

## build_structure_session.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| generate_file ([:159](../../../flows/code_core/build_structure_session.cue#L159)) | one file, bound to written siblings | 75 | 75 | high | Code-gen per file, with the siblings already in the session KV. |
| repair_file ([:263](../../../flows/code_core/build_structure_session.cue#L263)) | the file rewritten against named violations | 75 | 75 | medium | A targeted fix with the violations in hand (50 is defensible). A miss leaves the goal to the serial path, hours later and blind. |

## create.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| generate_content + generate_tests ([:83](../../../flows/code_core/create.cue#L83), shared base) | a new file / its tests | 75 | 75 | high | Code-gen. One value serves both steps. |

## data_patch.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| translate_ops → `translate_data_ops_turn` ([data_ops_actions.py:130](../../../agent/actions/data_ops_actions.py#L130)), Python | RFC-6901 data ops (JSON) from a prose change_spec | unset | 10 | medium | Format conversion with a path choice. A miss falls back to the whole-file rewrite (160 s × 7 on one run, per the header), so a glance pays; nothing deeper is needed. |

## design_and_plan.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| design_initial ([:250](../../../flows/code_core/design_and_plan.cue#L250)) | the architecture, from scratch | 100 | 100 | high | Singular; the plan end of the sandwich. Every file and goal descends from it. |
| design_reconcile ([:289](../../../flows/code_core/design_and_plan.cue#L289)) | the whole architecture again, against drift OR the gate's rejection | 50 | **100** | medium | It is also the gate's repair path: 2 tries, then the mission FAILS (abcfb6c5: DNF at the gate, zero files). Same output as design_initial, and the scale's "hard reconciliation". The 08-16 medium pin read it as drift-only. |
| design_gate_critique ([:398](../../../flows/code_core/design_and_plan.cue#L398)) | the coherence verdict that can send the blueprint back | 100 | 100 | medium | One turn gates the build; its first coverage firing caught a missing owner. Policy (h) says medium for critique, but the recorded false reject (d6a2fea5) was a grounding defect, not depth. |
| derive_goals → functional goals ([mission_actions.py:1320](../../../agent/actions/mission_actions.py#L1320)), Python | the mission's functional goal list | unset | 75 | medium | "Goals ARE the plan" (header). Once a mission; every functional test descends from it. Unset, it runs thinking-off where a config sets no `default_effort`. |
| derive_goals → content briefs ([mission_actions.py:1188](../../../agent/actions/mission_actions.py#L1188)), Python | a creative brief per data file (t*1.0) | unset | 10 | medium | Creative authoring: policy (g), low. |

## diagnose_issue.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| investigate ([:300](../../../flows/code_core/diagnose_issue.cue#L300)) | a trace pick each lap; on conclude, the diagnosis itself (target, change_spec, root_cause) | 50 | 50 | medium | The operator's 08-22 ruling (b2d3913b: 0 CoT across 14 gemma sessions without it). It is the loop body. But since 08-19 the change_spec is written HERE, not in the fallback conclude at 75. If diagnoses read thin on qwen-class models, 75 is the next step. |
| conclude fallback ([diagnosis_session_actions.py:1280](../../../agent/actions/diagnosis_session_actions.py#L1280)), Python | the diagnosis when the inline conclude failed | 75 | 75 | medium | A rare path that produces the change_spec (19b52f4b: the 10h arm's 4 junk targets were conclude outputs). |
| systemic_scan ([diagnosis_session_actions.py:1681](../../../agent/actions/diagnosis_session_actions.py#L1681)), Python | sibling symbols sharing the defect class | 75 | 75 | low | Every diagnose pays it and it is usually a no-op (50 is defensible). A false widening grows the multi-symbol patch, so keep it until measured. |
| author_test ([authored_test_actions.py:385](../../../agent/actions/authored_test_actions.py#L385)), Python | a regression test that must probe red | unset | 75 | low | Code-gen aimed at one defect, and a kept test persists on the goal. It cannot block the fix (single exit). |
| compile_report_done / _failure (:639 / :654) | report summary | unset | 0 | high | See file_ops. |

## file_ops.cue

No CUE inference step. Two Python calls:

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| run_localize → `localize_fix_target` ([frame_actions.py:570](../../../agent/actions/frame_actions.py#L570)) | target symbol + change_spec from the error evidence | unset | 10 | low | "One cheap eval" before the 5× rewrite hammer (20e51ae2). The traceback usually names the frame, and it sees signatures only, so depth has little to work with. |
| compile_report_* → `compile_directive_report` ([reporting_actions.py:223](../../../agent/actions/reporting_actions.py#L223)); also diagnose_issue :639/:654, interact :777/:792 | a 2–3 sentence summary | unset | 0 | high | Compression, at the end of every file_ops, diagnose and interact flow: the most frequent model call in code_core. Unset, it thinks fully on gemma-4-31b. |

## ingest_workspace.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| extract_architecture ([:132](../../../flows/code_core/ingest_workspace.cue#L132)) | mission.architecture for a foreign repo: modules, import scheme, run command | 10 | **50** | medium | Once a brownfield mission, and every later step reads it (the header records an invalid-import_scheme crash). It infers the run command and import scheme from code: analysis, not lookup. It describes rather than designs, so not 75. |

## interact.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| offer_world_menu ([:238](../../../flows/code_core/interact.cue#L238)) | pull one entry, or proceed | 0 | 0 | high | A menu pick: 80–99 % thought share on such menus in the 10h muse arm, and policy (a)'s highest-confidence finding. |
| plan_interaction ([:282](../../../flows/code_core/interact.cue#L282)) | a test charter (prose) | 50 | 50 | medium | Planning tier. Runs for every functional goal's test. |
| plan_interaction_explore ([:331](../../../flows/code_core/interact.cue#L331)) | an explore-and-build charter | 50 | 50 | medium | Same. |
| evaluate_in_session ([:480](../../../flows/code_core/interact.cue#L480)) | goal_met verdict, in the tester's session | 75 | 75 | medium | The in-session twin of evaluate_outcome. |
| evaluate_outcome ([:607](../../../flows/code_core/interact.cue#L607)) | goal_met verdict | 75 | 75 | high | A wrong pass books a false complete; a wrong fail burns ~19 min of diagnose. Judge deliberation measured 807 tokens against a 24-token rubber stamp (a2442e96). |
| derive_acceptance ([:727](../../../flows/code_core/interact.cue#L727)) | regression checks, consulted forever | 75 | 75 | medium | The permanent-veto class (9819411). Once a goal. |
| compile_report_* (:777 / :792) | report summary | unset | 0 | high | See file_ops. |

## mission_control.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| resolve_fix_target ([:376](../../../flows/code_core/mission_control.cue#L376), turn :383) | one file key from a menu | unset | **0** | high | A menu pick under the 4,096-token cap that 3bed71f3 added after 43 runaway generations of up to 130k tokens each. The cap cannot afford thinking, and unset thinks at 100 on gemma-4-31b. The deterministic fallback covers a weak pick. |
| harvest_quality_findings → untested-equivalence ([mission_actions.py:4519](../../../agent/actions/mission_actions.py#L4519)), Python | one word: COVERED / NEW | 0 | 0 | high | A comparison. |

## patch.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| rewrite_symbol ([:158](../../../flows/code_core/patch.cue#L158)) | one rewritten symbol body (the main repair edit) | 75 (never sent) | 75, **and wire it** | high | Code-gen. The value never reaches the server (wiring finding 1). |
| capture_bail_reason ([:351](../../../flows/code_core/patch.cue#L351)) | 1–2 sentences on why the edit bailed | unset | 0 | high | A rare explanation. The wrapper would ignore a CUE value too. |

## patch_module.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| rewrite_frame → `rewrite_frame_turn` ([frame_actions.py:409](../../../agent/actions/frame_actions.py#L409)), Python | the module frame (imports, top level), with bodies as sentinels | unset | 10 | low | A small, constrained edit: policy (d) puts trivial edits at low. Any splice mismatch falls back to the rewrite. |

## personas.cue, prepare_context.cue

No model calls.

## polish_gate.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| write_brief ([:98](../../../flows/code_core/polish_gate.cue#L98)) | the consumer's orientation + questionnaire | 50 | 50 | medium | Authoring a brief and a domain question set (planning tier). Once an entry. |
| ask_question ([:185](../../../flows/code_core/polish_gate.cue#L185)) | the consumer's answer to one question, in their session | 50 | **10** | low | Recall in the consumer's voice at t*1.0, once a question. The pipeline's judgment comes later (conclude, triage at 75). Deep thinking pulls a user's account toward a reviewer's (policy (g)). |
| summarize_experience ([:225](../../../flows/code_core/polish_gate.cue#L225)) | the consumer's reflection | 50 | 50 | low | One look back over the whole run; it feeds conclude. |
| conclude ([:274](../../../flows/code_core/polish_gate.cue#L274)) | findings → goals | 75 | 75 | medium | A verdict whose output becomes work items. |
| triage_findings ([:330](../../../flows/code_core/polish_gate.cue#L330)) | each finding routed: direct fix or design pass | 75 | 75 | medium | A wrong route strands a compound complaint or spends a replan on a one-liner (a5aa8135). |

## project_ops.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| declare_artifacts ([:111](../../../flows/code_core/project_ops.cue#L111)) | JSON list of the files the program writes | 0 | 10 | medium | Paths can be derived (joins, f-strings), and the wrong list cost 22/22 flush misses plus a 586 s diagnosis of working code (step comment). A glance. Binary families are unchanged by this. |
| plan_setup ([:156](../../../flows/code_core/project_ops.cue#L156)) | README, manifests, .gitignore as fenced files | 50 | 50 | medium | Setup planning. Its dependency claims are checked deterministically afterwards. |

## quality_gate.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| plan_checks ([:118](../../../flows/code_core/quality_gate.cue#L118)) | at most 8 validation commands (JSON) | 75 | **10** | medium | A short list (py_compile, pytest) read off the file listing. Its 75 arrived in a2442e96's batch, whose evidence was ops judge_step, not this step. |
| probe_generate ([:192](../../../flows/code_core/quality_gate.cue#L192)) | a property-based differential test | 75 | 75 | medium | Code-gen, plus inferring a rule the examples under-determine. |
| analyze_deps ([:252](../../../flows/code_core/quality_gate.cue#L252)) | are the imports covered by declared deps? | 0 | 10 | medium | Local-or-third-party and import → distribution (yaml → PyYAML) are judgments (tests/test_pipeline_actions.py), and a false "missing" fails the gate. |
| plan_ux_charter ([:395](../../../flows/code_core/quality_gate.cue#L395)) | exploratory UX charter | 50 | 50 | medium | Charter authoring. |
| evaluate_ux_session ([:434](../../../flows/code_core/quality_gate.cue#L434)) | brief UX assessment, in the explorer's session | unset | **50** | medium | The session's only route into the verdict: a substantive report, not the verdict itself (summarize and the judge sit behind it). |
| summarize ([:534](../../../flows/code_core/quality_gate.cue#L534)) | the gate's verdict + findings | 75 | 75 | medium | Raised 08-21 as a measured change, after qwen3.8's vacuous "untested" findings. Its findings are verified downstream. |
| judge_finding ([:666](../../../flows/code_core/quality_gate.cue#L666)) | confirmed / refuted, per claimed defect | 75 | 75 | medium | A loop over findings, but the prompt demands state reasoning ("a message is not its mechanic"). ~35 % of findings were false claims (header). |

## replan.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| decompose_directive ([:134](../../../flows/code_core/replan.cue#L134)) | appended goals (and new files) for a directive | 75 | **100** | low | The brownfield twin of design_initial: once a directive, the plan end of the sandwich, and every goal descends from it. Only muse and the DeepSeek families differ from 75. |
| decompose_repair ([:188](../../../flows/code_core/replan.cue#L188)) | the minimal fix goal(s) | 50 | 50 | medium | Usually one goal restating the bug; the diagnose loop does the hard part. |

## rewrite.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| offer_context_menu ([:177](../../../flows/code_core/rewrite.cue#L177)) | pull a symbol, or proceed | 0 | 0 | high | 99 % thought share on the 10h arm, under a 4,096-token cap. |
| generate_rewrite ([:245](../../../flows/code_core/rewrite.cue#L245)) | the whole file, regenerated | 100 | **75** | medium | Not singular: it is the repair ladder's floor (9.4 min a call on dense mistral; 160 s × 7 and 19 KB × 2 in recorded runs), the loop body the sandwich keeps below the ceiling. Its thinking shares the file's output budget. Equal to 100 on most families. |

## set_env.cue

| step | produces | now | rec | conf | reason |
|---|---|---|---|---|---|
| detect_tooling ([:68](../../../flows/code_core/set_env.cue#L68)) | `.agent/env.json`: install / test-install / format / syntax / import / lint + the interactive prompt | 0 | **50** | medium | Synthesis across many fields, persisted for every later validation; a missed test extra once left a whole suite unrunnable (the prompt's own record). Once per new extension. Wiring finding 2. |

## Notable

**Changes of 25 or more:**

- design_and_plan **design_reconcile 50 → 100**: it is the gate's mission-ending repair path.
- set_env **detect_tooling 0 → 50**: config synthesis, not observation.
- ingest_workspace **extract_architecture 10 → 50**: the brownfield architecture everything reads.
- quality_gate **plan_checks 75 → 10**: a ≤8-command list.
- polish_gate **ask_question 50 → 10**: the consumer's voice (low confidence).
- replan **decompose_directive 75 → 100**: once a directive (low confidence; matters only on muse and DeepSeek).
- rewrite **generate_rewrite 100 → 75**: a repeated repair rung, not a singular turn.

**Not a value change, but first:** patch **rewrite_symbol**. Its 75 never leaves the wrapper (wiring finding 1).

**Every unset step** (each is served the config's `default_effort` today, 100 on gemma-4-31b):

- CUE steps:
  - mission_control **resolve_fix_target → 0**: a menu under a 4,096-token cap, with a history of runaways.
  - patch **capture_bail_reason → 0**: needs the wrapper fix to take effect.
  - quality_gate **evaluate_ux_session → 50**.
- Python calls (code edits):
  - `compile_directive_report` **→ 0**: the most frequent call.
  - `derive_project_goals`: functional goals **→ 75**, content briefs **→ 10**.
  - `translate_data_ops_turn` **→ 10**.
  - `localize_fix_target` **→ 10**.
  - `rewrite_frame_turn` **→ 10**.
  - `author_regression_test` **→ 75**.
