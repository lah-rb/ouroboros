# Effort recommendations: flows/shared, flows/contract_swarm, flows/ops (2026-12-04)

**Applied 2026-12-04** (operator: "the step recommendations look solid. Go ahead and apply them."), with the
operator's rulings over this file:
- resolve_fix_target is **0** at all three variants, not 10, to match code_core's mission_control;
- review_contracts' cap is raised from 4,096 to 8,192 at both sites;
- every other cap stays as it is;
- do_consult is unchanged.

flows/compiled.json is not recompiled here.

Scope: every model call in the 25 files.
- 29 CUE inference steps.
- 18 model calls made inside Python actions. Their effort lives in the action's config dict, not in the CUE. They are
  listed because they run in these flows and 12 of them send no effort.

Values are intent on the line; "current" is what the step or call sends today. **unset** = the serving config's
`default_effort`: gemma-4-31b 100, deepseek-v4.1 75, muse-swarm 75, hy3 50, step37 50, gpt-oss 10 or 50, gemma-12b
and mistral 10.

**What a value serves** (QUESTIONS.md §b, nearest point, ties higher):

| effort | binary families (gemma, mimo2, qwen, glm4, laguna, nemotron) | gpt-oss | qwen38 | hy3 | deepseek41 |
|---|---|---|---|---|---|
| 0 | off | low | off | no_think | chat mode |
| 10 | off | low | low | low | 10 |
| 50 | **on** | medium | low | low | 50 |
| 75 | on | high | xhigh | high | 75 |
| 100 | on | high | xhigh | high | 100 |

So below 50 means thinking is off on most families, and 50 or more means it is on. 75 and 100 serve different
settings only on deepseek41 and muse.

**Cross-cutting findings**

1. **Unset Python calls.** QUESTIONS §c counted only CUE steps. Eleven Python call sites in this scope also send no
   effort. Four of them run under small caps:
   - deep_research's vote (256 tokens), proposers (768), and decompose and merge_reflect (1,024 each);
   - swarm triage (2,048).

   Under a default of 75 or 100 these can think through the whole cap and return nothing. That failure is documented:
   gemma "burned a whole 6k budget inside one thought channel" (TIER_JUDGEMENTS), and author_contracts' comment says
   "reasoning eats the whole budget". When the vote comes back empty, selection silently falls back to candidate
   order. These calls should declare an effort.
2. **The schema-emission steps.** On 08-16, author_contracts and author_data_registry were left unpinned until a
   "reason-then-format" refactor. A thinking channel already gives that order: it reasons before the fenced block,
   and no grammar constrains these turns. That worry need not hold back a pin.
3. **Caps to change along with effort:**
   - review_contracts: 4,096 at 75;
   - reconcile_integration: 16,384 at 100, a budget its whole-package re-emit also needs;
   - author_contracts: 16,384;
   - swarm triage: 2,048.

   For scale, hy3's one explicit-high step spent 2,798 thinking tokens.
4. **A step with `config.model` set never sends its effort** (A7). That is do_consult today, and author, review or
   reconcile whenever a yaml routes them to a boss.

---

## flows/shared/classify.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| explore classify.cue:99 | next scout action (run / read / conclude) | 0 | 0 | high | A menu pick in a 5-action loop. The route itself is decided in conclude_route (policy §(a)). |
| conclude_route classify.cue:184 → router_actions.py:219 | flow_set + profile + findings (JSON) | unset | 50 | medium | Runs once a mission and decides the controller and its oracles for the whole run. It is a two-label call on gathered evidence, with rules to apply (answer → ops). |

## flows/shared/consumer_session.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| plan_interaction consumer_session.cue:127 | type something / stop, plus the text | 0 | 0 | high | A persona-driven two-option menu at t*1.0. The judgment happens in polish_gate's ask_question and summarize (50). Thinking makes a consumer systematic, not natural (§(g)). |

## flows/shared/create_content_batch.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| fan_out_content create_content_batch.cue:63 → contract_swarm_actions.py:1999 | one data file per goal, up to 32 wide | unset | 10 | low | The shape and id slice are given, the output is parse-gated, and failures fall back to the serial path. A glance at counts and ids. **Its serial twin (create _generate_step) asks 75 for the same goals: pick one.** The risk of deep thinking here: olmo-think wrote 64k chars of planning prose and no files on a batch create. |

## flows/shared/deep_research.cue (all stateless Python calls; caller: design_and_plan)

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| decompose deep_research.cue:61 → deep_research_actions.py:178 | brief → up to 8 searchable angles (JSON) | unset | 10 | medium | Query planning under a 1,024 cap. Breadth comes later, from the lenses. |
| select, proposers :81 → :255 | up to 8 queries per lens, 3 workers | unset | 0 | medium | Diversity comes from three lenses at t*0.6, and the panel does the judging. 768 cap. |
| select, panel vote :81 → :288 | the B picks, 3 voters | unset | 0 | high | 256 cap: any thinking empties the ballot, and selection then silently falls back to candidate order. Today the 75/100 defaults think here. |
| wave (extract) :106 → :80 `_EXTRACT_CFG` | one finding per hit | 0 | 0 | high | Extraction under a 384 cap. |
| verify :132 → :81 `_VERIFY_CFG` | supported / unsupported / contradicted | 0 | 0 | medium | A verdict, which §(f) would give more, but the cap is 384. Raise the cap before the effort (agent.md P3). |
| merge_reflect :152 → :674 | sufficient, or the next candidate pool | unset | 10 | medium | A gap audit over a verdict-annotated ledger, once a wave. 1,024 cap. |
| synthesize :185 → :722 | grounded multi-angle summary with citations | unset | 50 | low | The sweep's deliverable, once a run, feeding design. It must weigh the flagged and contradicted findings, and the 4,096 cap leaves room for moderate thinking. |

## flows/shared/deep_search.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| reflect deep_search.cue:71 | the next query, or done | unset | 10 | medium | At most 4 rounds. The prompt already has the model "state what you know" in its output, and a weak query costs only one round. Alternative 50, per §(c) and the investigate ruling. |
| condense :145 → deep_search_actions.py:63 | the answer-bearing fact from raw hits | 0 | 0 | high | Distillation under a 512 cap. |
| synthesize :183 → :338 | a 2–6 sentence summary + sufficient | unset | 10 | medium | Puts together facts already condensed into the session. |

## flows/shared/escalate.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| work escalate.cue:114 | read / run / propose_fix (fenced code) / web_search / consult / conclude | unset | 50 | medium | The same REACT shape as diagnose_issue investigate, which the operator set to medium on 08-22: it "decides what evidence to gather and when it is sufficient". Reached only after a step has failed. propose_fix writes code inline. Budget 6. |
| do_consult :324 | supervisor direction | 100 | n/a | high | **Inert.** Model-routed to boss-sonnet, and the runtime sends no effort (A7). The 100 is documentation only. |
| conclude :363 → escalation_actions.py:439 | resolved / deferred + summary (JSON) | unset | 10 | medium | Sums up what the loop established. The invoker re-validates a "resolved", so a wrong call is caught. |

## flows/shared/research.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| plan_queries research.cue:73 | up to 3 ranked queries (JSON) | 10 | 10 | medium | Query strings plus a ranking (the 2026-09-24 dropped-question fix): a glance. Alternative 50, per §(c). |
| summarize :119 | 2–3 paragraphs of guidance | 0 | 0 | medium | Compression (§(b)). Alternative 10: it chooses what applies to the project. |

## flows/shared/run_session.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| plan_interaction run_session.cue:148 | shell_command / send_input / close, plus the command | 0 | 10 | low | The menu is trivial, but the argument is the work: in ops this turn solves the task (run_terminal), and its commands are scripts. 10 is a glance where a family has a shallow setting (gpt-oss, qwen38, hy3, ds41, step-3.7) and stays off on binary families, so the hot loop stays cheap. For: the 07-25 blind boss panel scored this step's medium 31.7 against router-low 24.7 (confounded: that arm lost 50 min). Against: the 08-16 muse trace found ~95 thought tokens a call, over 874 calls. The operator accepted 0 as migrated (decision 4). |

Files with no model call: flow.cue, turn.cue, prompt.cue, state.cue, lint.cue, templates.cue, run_commands.cue
(a deterministic batch), and turn_selftest.cue (hidden `_test_*` fixtures, not steps).

---

## flows/contract_swarm/build_contracts.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| author_data_registry build_contracts.cue:78 | one id namespace across the data files (JSON) | unset | 50 | medium | Several constraints at once: stated quantities, one namespace, every reference resolving. Once a batch. The answer is small against a 4,096 cap, and a no_answer degrades to shape-only. Unpinned only for the worry in note 2. |
| author_contracts :131 | typed stubs + DbC docstrings + doctests for every module | unset | 75 | medium | Every worker builds against these interfaces, so this is the swarm's highest-leverage turn. Not 100: the 16,384 cap was already raised because "reasoning eats the whole budget", and the turn re-runs for each revision. |
| review_contracts :214 | cohesion verdict + up to 8 issues | 75 | 75 | medium | A six-point cross-boundary check that gates 32 workers. 4,096 is tight at 75, and a cut answer becomes a no_answer, so the workers run unreviewed. **Raise the cap, not the effort.** §(h) alone would say 50. |
| fan_out_workers :267 → contract_swarm_actions.py:1135 | one symbol body per worker, up to 32 wide | unset | 50 | low | Code-gen (§(d)), but the contract pins the signature and doctests. The serial analog, add_symbol, asks 75. At 50 binary families think, which at 32 wide adds generated KV that the pool-fit estimate does not count; a ceiling hit fails without retry. |

## flows/contract_swarm/build_structure_contracted.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| author_data_registry build_structure_contracted.cue:63 | id namespace (JSON) | unset | 50 | medium | As in build_contracts. |
| author_contracts :115 | the contract set | unset | 75 | medium | As in build_contracts. Here it is the only design input to the one-shot that follows. |
| generate_all_files :190 | every file in one completion | 75 | 75 | high | Primary code-gen (§(d)). No cap is set. Matches code_core's build_structure. |

## flows/contract_swarm/build_structure_integrated.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| author_data_registry build_structure_integrated.cue:77 | id namespace (JSON) | unset | 50 | medium | As in build_contracts. |
| author_contracts :126 | the contract set | unset | 75 | medium | As in build_contracts. |
| review_contracts :195 | cohesion verdict | 75 | 75 | medium | As in build_contracts (4,096 cap). |
| fan_out_workers :243 → :1135 | symbol bodies | unset | 50 | low | As in build_contracts. |
| reconcile_integration :297 | the whole package, re-emitted reconciled | 100 | 100 | medium | Hard reconciliation, once a batch: the scale's 100. It serves more than 75 only on ds41 and muse, and there it can spend thousands of the 16,384 tokens the re-emit also needs. **Raise the cap.** |

## flows/contract_swarm/diagnose_batch.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| fan_out_triage diagnose_batch.cue:54 → contract_swarm_actions.py:2332 | confident? + change_spec per gate-failed file | unset | 10 | low | Debugging, which would be 75, but under a 2,048 cap with a JSON answer. An unconfident answer falls back to the full diagnose_issue. 50 if the cap rises to ~6k. |

## flows/contract_swarm/mission_control_contracted.cue, _integrated.cue, _swarm.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| resolve_fix_target contracted:345 / integrated:303 / swarm:345 | one file key from the menu | unset | 10 | medium | A menu pick that maps the diagnosis's symbols to a file. The 4,096 cap went in after 43 runaway generations of up to 130k tokens each on qwen (3bed71f3). Today the step inherits ds41's 75 and gemma-4-31b's 100. At 10: off on binary families, a glance elsewhere. |
| harvest_quality_findings contracted:620 / integrated:578 / swarm:620 → mission_actions.py:4519 | COVERED / NEW, one word | 0 | 0 | high | A comparison, not a deliberation. |

All other steps in these three files are deterministic.

---

## flows/ops/ops_control.cue

No model calls (derive_task_goal is deterministic).

## flows/ops/ops_task.cue

| step | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| plan_provision ops_task.cue:148 | install / setup commands | 50 | 50 | medium | Planning tier. run_session can still install anything it misses. |
| plan_charter :201 | the accomplish-charter (run_session's persona) | 75 | 75 | medium | The plan the 0/10 terminal loop follows. Once a cycle, prose, no cap. 100 would differ only on ds41 and muse. |
| reground_criteria :274 | the definition-of-done checks | 75 | 75 | medium | Derived once and enforced every cycle by run_checks: the same rationale as interact's derive_acceptance (75). |
| reground_output_format :365 | output-format spec | 50 | 50 | medium | Reads the format off the task and the workspace. One-shot, and the format rung is optional. |
| sanity_plausibility :432 | plausible? (type / format / magnitude) | 75 | **50** | medium | Its prompt calls it the "light-inference" rung: be conservative, fail only on an obvious mismatch. Magnitude estimates want some thought (50 stays on for binary families), not the verdict tier. The judge and verify come after it. |
| probe_generate :478 | a property-test script | **unset** | 75 | high | Code-gen whose result becomes a REQUIRED check: a bad probe loops a correct task. The prompt asks for invariants and examples worked by hand. Its quality_gate twin has asked high since a2442e96. |
| judge_step :543 | task_complete + feedback | 75 | 75 | high | At high, a 24-token rubber stamp became an 807-token deliberation that caught real defects (fibonacci 5/6 → 6/6, a2442e96). |
| verify_completion :592 | genuinely_done | 75 | 75 | high | The last gate before harvest. At high it deepened from 43 to 514 tokens (a2442e96). |

---

## Notable

**A change of 25 or more against a set value:**
- ops_task sanity_plausibility: 75 → 50.

(The only other change to a set value is smaller: run_session plan_interaction, 0 → 10.)

**Every step that is unset today** (24 rows). Each is now served `default_effort`, so it thinks on gemma-4-31b and
at 75 on ds41.

| step | rec |
|---|---|
| ops_task probe_generate | 75 |
| author_contracts ×3 (build_contracts, _contracted, _integrated) | 75 |
| escalate work | 50 |
| author_data_registry ×3 | 50 |
| fan_out_workers ×2, Python | 50 |
| classify conclude_route, Python | 50 |
| deep_research synthesize, Python | 50 |
| resolve_fix_target ×3 | 10 |
| deep_search reflect | 10 |
| deep_search synthesize, Python | 10 |
| escalate conclude, Python | 10 |
| create_content_batch fan_out_content, Python | 10 |
| deep_research decompose, Python | 10 |
| deep_research merge_reflect, Python | 10 |
| diagnose_batch fan_out_triage, Python | 10 |
| deep_research proposers, Python | 0 |
| deep_research panel vote, Python (256 cap) | 0 |

**Inert:** escalate do_consult (100). It is model-routed, so no effort is sent.
