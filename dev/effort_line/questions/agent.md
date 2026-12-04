# Agent partition: questions for the operator (2026-12-04)

Partition: `flows/**`, `agent/**`, root `tests/`, and the docs that teach levels. Every step now
asks for `effort: <int>` (0–100). The CUE schema types it as `#Effort: int & >=0 & <=100` and
refuses a leftover `reasoning:`. Every Python caller sends `effort`.

**How to read the STEP tables.** One row is one entry. `rule` is `table` when the step took LLMVP's
fixed table (low 10, medium 50, high 75, xhigh 100). `rule` is **`J`** when I made a per-step call,
and those rows give the reason and the alternative. Line numbers are the `config: effort:` line
after the migration. The "why" column quotes or condenses the step's own comment, so the policy
behind each value (dev/REASONING_DEPTH_POLICY_2026-08-16.md) is visible beside it.

**Count.** 52 CUE sites (53 compiled steps: create.cue's shared base serves two) plus 7 Python call
sites, 59 STEP entries in all. 41 CUE sites and 4 Python sites follow the table. 11 CUE sites and
3 Python sites were judgment calls: 9 CUE and 3 Python ask 0, and 2 CUE sites stayed at 10 after
consideration. One more 0 comes straight from the table (P6, formerly "none"). There are 10 CALL
entries.

## What 0 vs 10 changes (read this before the STEP rows)

Under the design's resolution (the nearest point, ties higher), 0 and 10 differ only on families
that have both an off setting and a point (or a range) near 10:

- **Binary families** (mimo2, qwen, glm4, laguna, nemotron, gemma at 0/100): 10 resolves to 0.
  Both mean thinking OFF, which is also what `low` served there today.
- **harmony (gpt-oss) at 10/50/100**: 0 resolves to 10, so both serve harmony's low. Same as today.
- **deepseek41 (0 chat mode, range 1–100)**: **10 means thinking ON at effort 10**, and 0 means chat
  mode. Today `low` = chat mode, so a step left at 10 starts thinking on DeepSeek-V4.1. A step at 0
  keeps today's behaviour.
- **qwen38 (0/10/50/75/100), and step-3.7 / muse if their conversion gives them an off point**:
  10 is their shallow thinking (what `low` served today), and 0 switches thinking off, which is new.

So neither 0 nor 10 reproduces today on every family. 0 keeps the eight gate families as they are
and turns thinking off on the shallow-low families. 10 does the reverse for DeepSeek-V4.1 only.

**DeepSeek-V4.1 more generally.** Its yaml today maps medium → "Effort 75" and high → "Effort 100".
Under the native range the mechanical table sends medium steps 50, high steps 75 and xhigh steps
100. Per DESIGN.md the effort line was inert in serving (the static head carried no effort line),
so in practice today's thinking steps ran at the template's unstated default (75 = its "high"). The
new values move medium steps below that default and leave high steps at it. This is noted, not
changed: the table is the spec's.

## STEP: shared (flows/shared)

| # | where | step: purpose | old | now | rule | why / alternative |
|---|---|---|---|---|---|---|
| S1 | shared/run_session.cue:148 | plan_interaction: the tester's menu turn (shell_command / send_input / close) | low | **0** | J | "a menu pick — 80 % of 104K generated tokens spent thinking about which of three options to press" (10h muse arm); policy (a) menu picks none/low, CoT on discrete choices can hurt. *Alternative 10:* the option's arg is the shell command itself, so the turn authors a command as well as picking a key. |
| S2 | shared/consumer_session.cue:127 | plan_interaction: consumer picks type-something or stop | low | **0** | J | "a two-option menu pick. The deliberation that matters happens in the report and the reflection" (§(a)). |
| S3 | shared/classify.cue:99 | explore: workspace-scout menu (run / read / conclude) | low | **0** | J | "workspace-scout menu pick" (§(a)). *Alternative 10:* conclude is a classification verdict on the same turn. |
| S4 | shared/research.cue:73 | plan_queries: up to N search queries | low | 10 | J (kept) | "emits search-query strings — breadth beats deliberation here". That reads close to "do not think", but it is generative planning, and the synthesis's §(c) recommended **50** for query planning. I kept the table's 10. *Alternatives:* 0 if "breadth" means no CoT, 50 per the literature. On deepseek41, 10 means thinking ON. |
| S5 | shared/research.cue:119 | summarize: distill search results into guidance | low | **0** | J | "LOW: compression": the same kind of step as deep_search's condense, which the spec names for 0. *Alternative 10:* it chooses what is actionable, which is a little more than condensing. |
| S6 | shared/escalate.cue:324 | do_consult: the stuck-goal boss consult | xhigh | 100 | table | "hard by construction … singular, highest-consequence turn". **Inert:** the step is model-routed (`boss-sonnet`), and the runtime never sends an effort on a model override ("head-swap is resident-local machinery"). It was inert as xhigh too. See CALL C7. |

## STEP: code_core (flows/code_core)

| # | where | step: purpose | old | now | rule | why / alternative |
|---|---|---|---|---|---|---|
| K1 | add_symbol.cue:92 | generate_new_symbol: body of a new symbol | high | 75 | table | code-gen (policy (d) high) |
| K2 | build_structure.cue:88 | generate_all_files: every architecture file in one completion | high | 75 | table | "the one-shot that decides seam quality" |
| K3 | build_structure_session.cue:159 | generate_file: one file bound to its written siblings | high | 75 | table | code-gen |
| K4 | build_structure_session.cue:263 | repair_file: in-session repair against live violations | high | 75 | table | code-gen |
| K5 | create.cue:83 | _generate_step (generate_content + generate_tests): serial create + test authoring | high | 75 | table | code-gen, a shared base, so one value serves both steps |
| K6 | design_and_plan.cue:250 | design_initial: architecture from scratch | xhigh | 100 | table | "singular, low-frequency, highest-consequence" (the sandwich's top) |
| K7 | design_and_plan.cue:289 | design_reconcile: reconcile architecture with a drifted codebase | medium | 50 | table | planning tier |
| K8 | design_and_plan.cue:398 | design_gate_critique: adversarial blueprint critique | xhigh | 100 | table | "one turn gates the whole build" |
| K9 | diagnose_issue.cue:300 | investigate: trace another symbol or conclude | medium | 50 | table | "the substantive half of the repair loop"; operator 2026-08-22 |
| K10 | ingest_workspace.cue:132 | extract_architecture: architecture from an existing tree | low | 10 | J (kept) | "structured extraction from an existing tree" (§(b) low). It reads code to infer an architecture, which is substantive, so I did not treat it as "do not think". *Alternatives:* 0 for pure extraction; 50 if the inference matters more than the schema. On deepseek41, 10 means thinking ON. |
| K11 | interact.cue:238 | offer_world_menu: pull world entries before the charter | low | **0** | J | "a context-selection menu whose payload is one pointer" |
| K12 | interact.cue:282 | plan_interaction: test charter for run_session | medium | 50 | table | charter authoring, the planning tier |
| K13 | interact.cue:331 | plan_interaction_explore: explore-and-build charter | medium | 50 | table | charter authoring |
| K14 | interact.cue:480 | evaluate_in_session: in-session goal_met verdict | high | 75 | table | verdict |
| K15 | interact.cue:607 | evaluate_outcome: the goal_met verdict | high | 75 | table | "a wrong pass books a false complete" |
| K16 | interact.cue:727 | derive_acceptance: the grounded regression check | high | 75 | table | "checks are derived once and consulted forever" |
| K17 | patch.cue:158 | rewrite_symbol: symbol-scoped rewrite | high | 75 | table | code-gen |
| K18 | polish_gate.cue:98 | write_brief: the consumer's orientation + questionnaire | medium | 50 | table | planning tier (§(c)) |
| K19 | polish_gate.cue:185 | ask_question: one question in the consumer's session | medium | 50 | table | "a substantive account of an experience" (§(f)) |
| K20 | polish_gate.cue:225 | summarize_experience: the consumer's reflection | medium | 50 | table | reflection (§(f)) |
| K21 | polish_gate.cue:274 | conclude: experience → goals | high | 75 | table | a verdict whose output becomes work items |
| K22 | polish_gate.cue:330 | triage_findings: direct fix vs design pass | high | 75 | table | the routing decides the cost of a finding |
| K23 | project_ops.cue:111 | declare_artifacts: files the program writes | low | **0** | J | "lists transient files as JSON — pure enumeration" |
| K24 | project_ops.cue:156 | plan_setup: setup actions needed | medium | 50 | table | setup planning |
| K25 | quality_gate.cue:118 | plan_checks: deterministic validation checks | high | 75 | table | "assessment/planning steps run deliberate" |
| K26 | quality_gate.cue:192 | probe_generate: property-based differential test | high | 75 | table | code-gen + assessment |
| K27 | quality_gate.cue:252 | analyze_deps: imports vs declared dependencies | low | **0** | J | "mechanical import-vs-declared scan". *Alternative 10:* import name → distribution name is sometimes ambiguous (tests/test_pipeline_actions.py records one such case). |
| K28 | quality_gate.cue:395 | plan_ux_charter: exploratory UX charter | medium | 50 | table | charter authoring |
| K29 | quality_gate.cue:534 | summarize: the gate's VERDICT turn | high | 75 | table | "a MEASURED change, not a settled one" (2026-08-21) |
| K30 | quality_gate.cue:666 | judge_finding: probe transcript confirms a defect? | high | 75 | table | verdict |
| K31 | replan.cue:134 | decompose_directive: directive → goals | high | 75 | table | critical planning |
| K32 | replan.cue:188 | decompose_repair: minimal-fix decomposition | medium | 50 | table | "directive twin stays high" |
| K33 | rewrite.cue:177 | offer_context_menu: pull a symbol before the rewrite | low | **0** | J | "a context-selection menu — 99 % thought share … for picks whose payload is one symbol reference" |
| K34 | rewrite.cue:245 | generate_rewrite: whole-file regeneration | xhigh | 100 | table | "can drop siblings' contracts wholesale if it reasons shallowly" |
| K35 | set_env.cue:68 | detect_tooling: which tools exist on PATH | low | **0** | J | "pure observation" |

## STEP: contract_swarm (flows/contract_swarm)

| # | where | step: purpose | old | now | rule | why |
|---|---|---|---|---|---|---|
| W1 | build_contracts.cue:214 | review_contracts: fresh-context cohesion review | high | 75 | table | critique |
| W2 | build_structure_contracted.cue:190 | generate_all_files: implement the authored contracts | high | 75 | table | code-gen |
| W3 | build_structure_integrated.cue:195 | review_contracts: fresh-context cohesion review | high | 75 | table | critique |
| W4 | build_structure_integrated.cue:297 | reconcile_integration: the cross-file seam reconciler | xhigh | 100 | table | "the decisive defect class" |

## STEP: ops (flows/ops)

| # | where | step: purpose | old | now | rule | why |
|---|---|---|---|---|---|---|
| O1 | ops_task.cue:148 | plan_provision: setup/install commands | medium | 50 | table | setup planning |
| O2 | ops_task.cue:201 | plan_charter: accomplish-charter | high | 75 | table | critical planning |
| O3 | ops_task.cue:274 | reground_criteria: definition of done | high | 75 | table | assessment |
| O4 | ops_task.cue:365 | reground_output_format: output-format spec | medium | 50 | table | re-derive the output contract |
| O5 | ops_task.cue:432 | sanity_plausibility: answer plausible? | high | 75 | table | verdict |
| O6 | ops_task.cue:543 | judge_step: task complete? | high | 75 | table | verdict |
| O7 | ops_task.cue:592 | verify_completion: genuine completion? | high | 75 | table | verdict |

## STEP: Python call sites (agent/)

| # | where | call: purpose | old | now | rule | why / alternative |
|---|---|---|---|---|---|---|
| P1 | agent/actions/deep_search_actions.py:63 | `_CONDENSE_CFG`: distill raw hits to the answer-bearing fact (512-token cap) | low | **0** | J | condense, which the spec names: "a distillation task never needs high reasoning" |
| P2 | agent/actions/deep_research_actions.py:80 | `_EXTRACT_CFG`: per-hit extract burst (384-token cap) | low | **0** | J | a bounded burst worker; thinking would spend the answer's 384 tokens |
| P3 | agent/actions/deep_research_actions.py:81 | `_VERIFY_CFG`: adversarial per-finding skeptic (384-token cap) | low | **0** | J | same cap. It is verdict-shaped (§(f) would say medium-high), but the 384-token budget is why it was low. *Alternative:* 10–50 with a larger cap. |
| P4 | agent/actions/diagnosis_session_actions.py:1280 | conclude (fallback path): produces the change_spec | high | 75 | table | drives the repair dispatch |
| P5 | agent/actions/diagnosis_session_actions.py:1681 | cross-file widening scan | high | 75 | table | "the one turn that hunts [seam bugs] deliberately" |
| P6 | agent/actions/mission_actions.py:4519 | untested-equivalence check: one word, COVERED / NEW | none | **0** | table | "none" is 0 in the fixed table, so this is the same request: "a comparison, not a deliberation" |
| P7 | agent/table_triage.py:48 | `TRIAGE_EFFORT`: vision triage of OCR'd tables (muse, local + Mac) | medium | 50 | table | the v2 bench was measured at "medium". The Mac's muse predates `effort` and is sent "medium" again (CALL C1). |

## CALL: design choices to confirm

**C1. Fleet compatibility: learn per route, then fall back to the legacy name.** `agent/effects/inference.py`
(`_put_effort`, `_effort_rejected`, `_unknown_effort_field`).

- **The call.** Every request carries `effort`. When a server refuses it, the agent re-sends that one
  request with the legacy `reasoning` name, derived from the effort by LLMVP's fixed table
  (`agent/effort.py: legacy_reasoning_name`, nearest name, ties higher). The refusal is the
  validation error "Field 'effort' is not defined by type '…Request'". The agent also sets
  `_effort_field_supported = False` on that `InferenceEffect`, so the route keeps sending the name
  without asking again.
- **Where the memory lives.** LocalEffects keeps one `InferenceEffect` per `endpoint|model` route,
  plus one for the default server. The memory is therefore per route, never global: the Mac being
  old cannot change what the box's own server is sent.
- **Paths covered.** Completions, session turns and vision. A server that lacks both the response's
  `temperature` field and `effort` takes two rounds; this is tested.
- **Why it is safe.** The refusal happens at variable coercion, before anything runs. It follows the
  same drop-once-and-remember pattern as `temperature` and the session turn-id fields. And it needs
  no configuration for the three cases that are actually old:
  - the Mac (its own LLMVP line, never updated);
  - the 3060 box (its own checkout);
  - the local server, which serves from `~/Repos/ouroboros-fleet` (at 2b154d65, pre-effort) until
    someone updates it and restarts.

**Rejected alternatives:**
- a static per-host flag in `config.fleet`: it would also be needed for the local server during the
  switch, and it goes stale silently;
- a digit-string `reasoning`: an old server reads "75" as an unknown name and closes every think
  gate (`renderer.py` falls back to membership).

**Not verified:**
- the Mac's LLMVP error text. I checked graphql-core 3.2.8 in this box's llmvp venv. If the Mac's
  line words the error differently, the first effort-bearing call on that route fails instead of
  downgrading. Table triage is the only such call there today.
- which checkout the 3060 box serves. None of its drains (ocr, repack, translate) sends an effort
  today.
- whether a mission keeps running across a server upgrade. The flag is never re-probed, so a
  mission keeps sending names to a server restarted on the new LLMVP until the agent restarts.
  That is harmless: the new server parses the names by the same table. Only efforts off the table
  lose precision (30 is sent as "medium"), and no step uses one.

**C2. The legacy name for effort 0 is "none".** This is the fixed table, as the brief suggests.

On an OLD server, "none" is ranked 0 by the gate (thinking off on every gate family, including
step-3.7 whose low is in its gate). But `_clamp_reasoning_level` does not walk "none", so a
head-swap family installs no head and serves its RESTING level. That is low on the muse and
gpt-oss defaults (the same as "low"), but medium on gpt-oss-corpus-131k and **high on
muse-glimmer-30b-swarm**.

So a step at 0 on an old head-swap server resting above low thinks MORE than its old "low" did.

*Alternative:* send "low" for 0. Every old head-swap family serves "low", and the 11 formerly-low
steps would reproduce today exactly, but step-3.7's gate would open (shallow thinking) and
mission_actions' "none" check would change. In practice only code_core flows on the local server
before its restart send 0 to an old server. The Mac only gets 50.

**C3. The CUE schema refuses `reasoning`.** `reasoning?: _|_` in `#StepDefinition.config`,
`#FlowDefaults.config` and `#Turn.config`. A leftover level is a compile error, not a silently
served default. The cost: inside a `#Turn`, cue reports it under a pile of response_shape
disjunction conflicts, though the field is named. `#Effort` is defined once in flow.cue with the
teaching comment.

**C4. Legacy names are still read at two boundaries.**
- **The effect** (`_requested_effort`): a `reasoning` name in a config dict goes out as its effort.
  This covers dev scripts and history rows.
- **The router** (`_explicit_effort`): a `reasoning` name in a Python-built step config is read with
  a WARNING, and `effort` wins over it.

*Alternative:* strict, rejecting names. I chose tolerance because LLMVP keeps the same alias, and
dropping a pinned level silently is the failure the router's history keeps recording.

**C5. A bad effort fails the call.** An out-of-range, boolean or unreadable value raises
`InferenceError` at the effect, as a bad temperature already does. The router instead ignores a bad
authored value with a warning ("the router must never sink a mission"). CUE prevents both cases in
flows.

**C6. The record.**
- **Trace.** `InferenceCall.reasoning` (str) became `effort` (int | None). It records the effort
  REQUESTED, even when an old server was sent the name.
- **History.** Schema v3 adds a `turns.effort` int64 column. The `reasoning` column stays for v≤2
  rows.
- **Replay.** An old row's name is replayed as its effort, by the table.

**C7. The model-override guard stays.** `agent/runtime.py` sends no effort on a model-routed step,
so do_consult's 100 (formerly xhigh) never reaches `boss-sonnet`, as before.

*Question:* should a remote boss receive the effort? That depends on whether LLMVP's remote
providers map it, for example to a thinking budget. That is LLMVP's call, not the agent's.

**C8. Names kept.**
- `OURO_REASONING_OFF` still drops every effort, and still not on the vision path, as before.
- `OURO_REASONING_HIGH_STEPS` asks 75.
- The dormant trained router's two classes map through the table: low → 10, medium → 50. It cannot
  produce 0, since it was trained on gpt-oss, where low is the floor.

**C9. Outside my partition: one break to fix.** `dev/bench_table_triage.py:420` reads
`tt.TRIAGE_REASONING`, which is now `tt.TRIAGE_EFFORT = 50`. The bench raises AttributeError when
`BENCH_REASONING` is unset. A one-line fix: `return legacy_reasoning_name(tt.TRIAGE_EFFORT)`, or
`str(tt.TRIAGE_EFFORT)` against a new LLMVP. Not made, because dev/ is not in my partition. Other
dev/ probes that post `reasoning` names straight to LLMVP keep working through the deprecated
alias.

**C10. Docs.**
- **Changed to teach the line:** `CONTRIBUTING.md` (the flow-authoring step: what 0/10/50/75/100
  mean as intent, that the format decides what each changes, unset is not neutral, a turn step's
  effort goes in `turn.config`), `IMPLEMENTATION.md` §2.1.3 and its adaptive-reasoning paragraph,
  and the `#Effort` comment in flow.cue.
- **Left as records:** `dev/REASONING_DEPTH_POLICY_2026-08-16.md`, `OPEN_TASKS.md` and the step
  comments that name the old level ("HIGH: code-gen …"). The 0-steps gained a dated note.
- **No CLAUDE.md** exists outside `llmvp/`.
