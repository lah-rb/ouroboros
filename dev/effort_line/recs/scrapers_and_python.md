# Effort recommendations: the scraper, curator, extractor and synth flows, and agent/ Python calls (2026-12-04)

Scope:
- the 8 CUE inference steps in flows/scraper, scraper_v2, scraper_v3, curator, extractor and synth. The other steps
  in these sets are drains or controllers. Their model calls live in Python and are rated below.
- 51 model calls made from agent/ Python, with or without an effort. Two of them go through tools/ sidecars that the
  agent drives: figtext and paddle extraction. 3 more calls are noted but not rated.
- In all, 59 rated rows: 8 set a number today, 41 are unset and get a value, 5 vision readers should stay unset, and
  5 cloud calls sit outside the line.

Rows that overlap `shared_swarm_ops.md` (deep_research, deep_search, escalation, router, contract_swarm) use the same
value as that file. Each such row says so.

**unset** = the serving config's `default_effort`. On today's corpus fleet that is benign:
- muse rests at 10 = low. It has no off point, so 0 and 10 serve the same setting on muse.
- gemma-4-12b: 10 resolves to off.
- qwen3-next and qwen3.5-9b run policy off, so effort is inert.
- paddle and OvisOCR2 cannot think.

The risk is a lane moving to a per-request model: gemma-4-31b (100), deepseek-v4.1 (75), hy3 (50). Every unset call
below would then think inside budgets sized for no thinking. **Most corpus values here are guard rails, not changes
on today's fleet.**

## Findings that cut across this scope

1. **The scraper pins were lost in a merge, not chosen.** The 08-16 policy (5cc56be2,
   dev/REASONING_DEPTH_POLICY_2026-08-16.md) pinned:
   - tag_papers low ("THE measured muse-overthink case");
   - refine_queries low ("breadth beats deliberation");
   - design_plan medium;
   - judge_grounding high ("a wrong pass ships an ungrounded tag").

   The merge a04b52fd (2026-08-23) resolved conflicts in acquire_catalog, discover and plan_research by taking the
   unpinned side, and research_gate went with them (parent 1 has all four pins, the result has none). When the
   steps later moved into catalog_work, discover_work, v2 and v3, they were copied unpinned.
2. **On vision, "unset" is not the same as 0.**
   - With no effort, the server forces the content channel: no thinking, even on muse (vision_batched.py:600-630).
   - Sending 0 asks for the family's 0 point in thinking mode. On muse that is LOW, in its own channel, which spends
     the cap.
   - So the figtext, VL-triage and OCR callers should stay unset. Only table triage, a judging call, sends an effort.
3. **patch rewrite_symbol's 75 is inert.**
   - `action_rewrite_symbol_turn` reads only the turn's temperature (ast_actions.py:1075) and sends
     `{"temperature": …}` (:1119).
   - The runtime applies a step's effort only on its own inference and turn paths (runtime.py:1230, :1659), not to
     custom actions.
   - So this code-gen step serves `default_effort`. It is the only custom-action step in compiled.json that declares
     an effort.
4. **One helper serves three different curate calls.** `_curate_turn` (curation_actions.py:3081) carries legacy
   review, pack windows and ambiguity grading, and `_session_text` (:3126) carries review_data and charter checks.
   Each helper needs an `effort` parameter for these values to land (a CALL for the agent partition).
5. **judge_grounding has no `max_tokens`.** Unset, it reserves 16,384 KV cells by entitlement (see catalog_work's
   comment); about 4,096 is plenty.

## flows/scraper (v1)

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| design_plan plan_research.cue:46 | research plan: 3–7 aspects, seed queries, coverage targets (JSON) | unset | 75 | medium | Runs once a mission, and every tag, goal and coverage count keys on its aspect names (multi-constraint: distinct, searchable, tag-stable). The 08-16 pin was medium, lost in the merge. Raise max_tokens from 6,144 to ~12k (measured output 1,431). |
| refine_queries discover_work.cue:42 | new query strings (JSON array) | unset | 10 | medium | Breadth beats deliberation (08-16 pin "low", lost in the merge). One call per aspect per round; p95 940 of 3,072 tokens. Matches shared research plan_queries (10). |
| tag_papers catalog_work.cue:96 | per-paper aspect tags + quoted justifications (JSON) | unset | 0 | high | The muse-overthink case: ~90 % of each turn was thinking, answers were identical at low and high, with 35–40 % fewer tokens at low (muse-glimmer-30b.yaml header). Sampled tags are re-verified by judge_grounding. p95 3,109 of 8,192. Only leftovers reach this turn: the tag lane (below) does the bulk. |
| judge_grounding research_gate.cue:90 | grounded true/false + ungrounded aspects | unset (no max_tokens) | 75 | medium | The gate's only LLM verdict: a wrong pass ships an ungrounded tag, and a wrong fail blocks the gate. It sees at most 6 sampled papers a gate (GROUNDING_SAMPLE_SIZE), after a deterministic overlap check, so thinking is cheap. The 08-16 pin was high, lost in the merge. Set max_tokens ≈ 4,096. |
| drains: ocr_drain.cue:38, figtext_drain.cue:44, translate_drain.cue:41, curate_drain.cue:44; catalog_work acquire_batch | — | — | — | — | No effort at the step. Their calls are rated in the Python sections: paddle and preocr, the fig_review sidecar, translation_actions, curation_actions, and acquire_overlap's tag lane. |

## flows/scraper_v2

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| refine_queries discover_v2.cue:63 | new query strings | unset | 10 | medium | As v1. The hit-count block asks for light analysis, but this is still breadth work. |
| tag_papers acquire_catalog_v2.cue:96 | aspect tags (JSON) | unset | 0 | high | As v1. |
| drains: ocr_loop_drain.cue:39, oversize_cut_drain.cue:39, repack_drain.cue:43, table_triage_drain.cue:43 | — | — | — | — | Rated in the Python sections: ocr_loop_actions, oversize_cut, the curation pack window, table_triage. biblio_drain and oa_recover_drain make no model call. |

## flows/scraper_v3

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| refine_queries discover_round.cue:60 | new query strings | unset | 10 | medium | As v1. |
| tag_papers catalog_drain.cue:110 | aspect tags (JSON) | unset | 0 | high | As v1. |
| research_control_v3 supervise, discover_drain | — | — | — | — | No model call. |

## flows/curator, flows/extractor, flows/synth

No CUE inference steps. Where the model calls are:
- curate_paper.cue:41 ingest_review and :54 pack_data go to curation_actions.py:5812 and :5991.
- fig_review.cue:34 review_figs goes to the fig_review sidecar.
- extract_pdfs.cue:33 extract goes to paddle.
- synth_control.cue:92 generate_round goes to synth_actions.py:376.
- The controllers and gates make no model calls.

## agent/actions/curation_actions.py (curate and repack lanes)

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| review_data, turn 1 :3169 | data review JSON over the whole paper (verdict, form, values, identity) | unset | 10 | medium | Once per paper, thousands a mission, and prefill-bound. The 4,096 cap is shared with thinking: an empty reply is a "reasoning-swallowed budget" fault (:3103). Draw variance on the costly denial is already handled by the two-review rule. 50 only after an A/B. |
| review_data, second review :3241 | the same, re-drawn | unset | 10 | medium | Must be the same request as turn 1: an independent re-draw. |
| charter_check :3281 | core / transfer / none + evidence + reason | unset | 0 | medium | The 1,024 cap: real thinking truncates the JSON, and the nudge retry costs another turn. One turn per charter, rewound, and the paper was read in turn 1. 10 if the cap goes to 2,048. |
| legacy review_paper via _curate_turn :3410 | accept/deny verdict JSON | unset | 10 | medium | Same shape as review_data. |
| pack window via _curate_turn :3772 (repack lane too) | packed values JSON for one ~18k window | unset | 0 | high | Extraction, graded by deterministic whole-number grounding (≥0.95). gemma-4-12b packs at muse quality with thinking OFF (lane benches; its config: "curate turns never request an effort"). The 8,192 cap is what the engine reserves, and a paper has many windows. |
| ambiguity review via _curate_turn :4985 | decimal vs thousands reading, up to 40 flags | unset | 10 | medium | A glance per item in context. The verdicts grade packs, and 4,096 tokens over 40 items leaves little room. |
| curate_ingest_review :5812 (curator flow) | accept/deny verdict | unset | 10 | medium | As :3410. |
| curate_ingest_review re-ask :5822 | the verdict JSON again | unset | 0 | high | A format repair ("return ONLY the JSON"), under a 2,048 cap. |
| curate_pack_data :5991, both attempts | pack JSON | unset | 0 | high | As :3772. |

## agent/actions/translation_actions.py

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| translate_text :1167 | the English span | unset | 0 | high | The budget is sized to the span's own tokens × margin, so thinking means truncation, a banked failure. muse spent ~46 % of decode on CoT and echoes, and the lane moved to thinking-off models (qwen3.5-9b, qwen3-next, the qwen3.8 translate config). Many chunks a paper. |

## agent/actions/acquire_overlap_actions.py, scholarly_actions.py

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| _tag_lane :290 | aspect tags (JSON), concurrent sub-batches | unset | 0 | high | The main tag path, run on every cataloged paper. As tag_papers. |
| navigate_landing_page :2990 | one URL or NONE | unset | 0 | high | A menu pick from a link list, parsed as the last token. Disabled by default (OUROBOROS_LLM_NAV=0). |

## agent/actions/preocr_triage.py, table_triage_actions.py, and the figtext and OCR readers (vision)

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| OCR read on paddle :221 | first-page text | unset (forced content) | unset | high | paddle has one point and cannot think. |
| text triage :277 | TYPE / TECHNIQUE / GEOLOGICAL lines | unset | 0 | medium | 700-token cap. The prompt already lets the model reason in its reply before the three lines. Off in the transition profile. |
| triage_page_vl :530 | topic-fit verdict | unset (forced content) | unset | high | 300-token cap. Unset keeps the content channel; sending 0 would open muse's low channel (finding 2). |
| table triage :367 (TRIAGE_EFFORT, agent/table_triage.py:48) | VERDICT / PROBLEMS / TABLE | 50 | 50 | high | Measured. v2 (judging mode, medium) flagged 4 of 13 clean tables against 9 of 13 and corrupted none; gated, 28 better and 0 worse. In forced-content mode the model drafted verdicts and looped inside the answer. Caveat: pool-path servers (the Mac's muse, the 3060) returned only the reasoning with a level set. |
| figtext, tools/fig_review/fig_review.py:249 (driven from curation_actions.py:1780, :5347) | figure description | unset (forced content) | unset | high | Content work under an 800-token cap; the cap measured a wash. Errors come from resolution (the sliver ruling), not reasoning. ~37 s a figure on the drain bottleneck. |
| OvisOCR2 re-read, ocr_loop_actions.py:140 (raw GraphQL) | page transcription | unset (forced content) | unset | high | Transcription; ovis-ocr2 runs thinking "off". |
| paddle OCR, extraction_actions.py → tools/pdf_extract/extract_batch.py:316 | page regions | unset | unset | high | Cannot think. |

## Cloud calls (outside the line)

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| OCR-loop judge escalate_agent, ocr_loop_actions.py:444 | released / quarantined | CLI `--effort medium` (boss-sonnet-reader.yaml:7) | n/a | — | The Claude CLI's own effort, from the boss entry. The line does not reach it. |
| oversize cut reader, oversize_cut.py:236 | cut plan JSON | CLI medium | n/a | — | As above. |
| long-doc screen escalate, long_doc_screen.py:181 | screen verdict (400 cap) | inert (A7) | n/a (10 if A7 maps effort) | low | Model-routed to boss-sonnet, so no effort is sent. |
| page slice escalate, pdf_slice.py:234 | keep-pages plan (4,000 cap) | inert (A7) | n/a (50 if mapped) | low | As above. |
| escalate() carrier, cloud_escalation.py:124 | the consult turn | inert (A7) | n/a | — | |

## agent/actions/synth_actions.py

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| _one_unit :376 | {slot} templates (JSON) | unset | 10 | low | Creative wording under a slot contract that synth_gate checks. The 2,500 cap is shared with thinking, and 08-16 put creative work at low. A cloud unit's effort is inert (A7). |

## agent/actions/deep_research_actions.py (same values as shared_swarm_ops.md)

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| decompose :178 | up to 8 angles | unset | 10 | medium | Query planning, 1,024 cap. |
| propose ×3 :255 | queries per lens | unset | 0 | medium | Diversity comes from the lenses at t*0.6, and the panel judges. 768 cap. |
| vote ×3 :288 | the picks | unset | 0 | high | 256 cap: any thinking empties the ballot. |
| extract :468 (`_EXTRACT_CFG` :80) | one finding per hit | 0 | 0 | high | Keep: 384 cap, burst. |
| verify :600 (`_VERIFY_CFG` :81) | supported / contradicted | 0 | 0 | medium | Keep under the 384 cap. If the cap rises to ≥1.5k, 50 makes a better skeptic. |
| merge_reflect :674 | sufficient + gaps | unset | 10 | medium | Decides whether another wave runs. 1,024 cap. |
| synthesize :722 | grounded summary | unset | 50 | medium | The run's deliverable, once a run. Weighs flagged findings; 4,096 cap. |

## agent/actions/deep_search_actions.py, diagnosis_session_actions.py, escalation_actions.py, router_actions.py

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| condense deep_search :282 | the answer-bearing fact | 0 | 0 | high | Keep: 512 cap. |
| conclude deep_search :338 | 2–6 sentence summary + sufficient | unset | 10 | medium | Puts together facts already condensed in the session (as shared_swarm_ops.md). |
| conclude fallback, diagnosis :1279 | change_spec JSON | 75 | 75 | high | Keep: it drives the repair dispatch. |
| widening scan, diagnosis :1680 | systemic? + siblings | 75 | 75 | medium | Keep: seam bugs are the decisive defect class, and the mechanical sibling scan backs it up. |
| conclude_escalation :439 | resolved / deferred + summary | unset | 10 | medium | A report of work done; the invoker re-validates (as shared). |
| conclude_route :219 | flow_set + profile | unset | 50 | medium | Once a mission, and a wrong set misroutes the whole run (as shared). |

## agent/actions/mission_actions.py, reporting_actions.py, data_ops_actions.py, frame_actions.py

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| derive_project_goals content briefs :1188 | data-file → brief (JSON) | unset | 10 | low | Creative briefs, once a mission; creative work is low per the 08-16 synthesis. |
| derive_project_goals functional goals :1320 | ordered functional goals | unset | 50 | medium | Planning: these become the mission's acceptance goals. Once a mission, no cap. |
| untested equivalence :4519 | COVERED / NEW | 0 | 0 | high | Keep: a comparison, once per candidate. |
| compile_directive_report :223 | 2–3 sentence summary | unset | 0 | high | A mechanical summary with a mechanical fallback; nothing routes on it. |
| translate_data_ops_turn :130 | JSON-pointer op list | unset | 50 | low | A surgical data patch: the spec is diagnosed, but the paths and values must be exact (the data analogue of rewrite_symbol, 75). The list is short. |
| rewrite_frame_turn :409 | an edited code frame | unset | 75 | medium | Code-gen; 08-16 put all primary code-gen at high. |
| localize_fix_target :570 | target_symbol / scope JSON | unset | 50 | medium | Localization from error evidence, like investigate (50). Two attempts. |

## agent/actions/contract_swarm_actions.py, ast_actions.py, authored_test_actions.py

| step or call (file:line) | produces | current | rec | conf | reason |
|---|---|---|---|---|---|
| swarm_generate_symbols :1135 | one symbol body, up to 32 wide | unset | 50 | low | Code-gen, but the contract pins the signature. At 32 wide, thinking KV is not counted by the pool fit (as shared). |
| generate_content_batch :1999 | one data file per goal | unset | 10 | low | Parse-gated with a serial fallback. olmo-think wrote 64k chars of prose and no files (as shared). Its serial twin asks 75: pick one. |
| swarm_diagnose_batch :2332 | confident? + change_spec | unset | 10 | low | 2,048 cap with a JSON answer; an unconfident answer falls back to diagnose_issue. 50 if the cap rises (as shared). |
| rewrite_symbol_turn :1119 | the rewritten symbol | 75 at patch.cue:158, **inert** | 75, wired | high | Finding 3: the action drops the turn's effort. Pass `turn.config.effort` into the session call. |
| capture_bail_turn :2109 | a 1–2 sentence bail reason | unset | 0 | high | An explanation; routes nothing. |
| _author :385 | a test that fails on the defect | unset | 75 | medium | Code-gen with a hard constraint (it must fail on the broken code). One bounded VACUOUS repair turn follows. |

## Noted, not rated

- `resolvers/llm_menu.py:404/408`: no llm_menu resolver is live in compiled.json. If one is revived, 0 (a menu pick).
- `chat/session.py:69` (the tau adapters' boss and user-sim): the caller sets the effort; it is the benchmark's
  business.
- `history/replay.py:165`: replays the recorded config, which is correct.
- `runtime.py:1262/1293/1703/1715` carry the CUE step's effort. `session_injections.py:68` is a docstring example. The
  `start_inference_session` calls open sessions and generate nothing.

## Notable

**No numeric value changes by 25 or more.** All 8 rows that set a number today keep it. The one real change is
rewrite_symbol: its 75 never reaches the model, so the step serves `default_effort` until it is wired.

**Every call unset today, by recommended value.** † = 25 or more above the corpus fleet's resting 10. Every value
except 100 is also 25 or more below gemma-4-31b's 100.
- **75:**
  - design_plan †;
  - judge_grounding †;
  - rewrite_frame_turn †;
  - _author †.
- **50:**
  - deep_research synthesize †;
  - functional goals †;
  - translate_data_ops_turn †;
  - localize_fix_target †;
  - conclude_route †;
  - swarm_generate_symbols †.
- **10:**
  - refine_queries ×3;
  - review_data ×2;
  - legacy review_paper;
  - curate_ingest_review;
  - ambiguity review;
  - synth _one_unit;
  - deep_research decompose and merge_reflect;
  - deep_search conclude;
  - conclude_escalation;
  - content briefs;
  - generate_content_batch;
  - swarm_diagnose_batch.
- **0:**
  - tag_papers ×3;
  - _tag_lane;
  - pack window;
  - curate_pack_data;
  - charter_check;
  - re-ask;
  - translate_text;
  - navigate_landing_page;
  - preocr text triage;
  - deep_research propose and vote;
  - compile_directive_report;
  - capture_bail_turn.
- **Keep unset (vision, finding 2):**
  - figtext;
  - triage_page_vl;
  - paddle reads ×2;
  - OvisOCR2.
- **Outside the line:** the 3 cloud escalate calls (A7) and the 2 Claude CLI readers.
