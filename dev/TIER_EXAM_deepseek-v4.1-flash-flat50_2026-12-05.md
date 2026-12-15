# Tier exam: deepseek-v4.1-flash-flat50 (tier_20261205-090827)

Non-competitive. As with the flat-90 arm, this run is examined for the work it built and the quality of its thinking traces. It gets no anchors, no flight and no scores. The comparison throughout is with `dev/TIER_EXAM_deepseek-v4.1-flash-flat90_2026-12-05.md` ("flat 90" below).

**Sources.**
- Run directory: `/home/lah-rb/ouroboros-runs/tier_20261205-090827`.
- Turns: the 31 rows in `deepseek-v4.1-flash-flat50_agent/history/turns/`. `tNN` is the row number in time order, 0 to 30. The parquet's `effort` column is the effort each step *asked* for. Every request was served at 50 (server.log:13, "effort default -> 50 (native, think on, policy on)").
- Killed turn: a further engine.py turn in cycle 23 was still generating at the wall. It is not in the turn table (server.log:5757, 6167–6169).
- Runaway captures: the 21 files `llmvp/logs/runaway_captures/20261205T163733 … 20261206T001958`. That is 20 aborts plus the killed turn. Each was matched to its turn by request id; the order is the same.
- Probes: I ran `py_compile`, imports and a parser/world probe on a scratch copy of the three files, under Python 3.11.9.
- Loop onset: measured on the captures (method in §3).

## Bottom line

- **The work.** 3 of the 6 planned modules exist: models.py, world.py and parser.py. All three compile and import, but nothing runs. engine.py failed 18 times on one prompt, so save.py and main.py were never attempted. Flat 90 built 4 of 6.
- **The trigger is a contradiction in the blueprint, not an open-ended draft.**
  - GameState has no registry for items or monsters (models.py:139–159).
  - The save schema has a `defeated_monsters` field that Room lacks.
  - The engine is not allowed to import world.py, which holds the only item and monster definitions (world.py:235–236).
  - The data contracts say "do not … add fields".

  The designer had the engine→world dependency in its reasoning and then dropped it from the blueprint. Neither the critic nor the seam gate noticed. Every engine attempt named the gap correctly within its first 0.7–8.4 KB, and none resolved it.
- **The loop shape differs from flat 90.**
  - At flat 90 the shape was: a complete answer, then "Let me write the final …", then a settled question re-opened. That commit phrase occurs 389 times in flat 90's captures and 0 times in the 21 flat-50 captures.
  - At 50, 18 of the 21 loops come before any complete draft. The model oscillates between options it has already rejected: "Maybe X? But Y. Hmm. Actually, I think the cleanest approach is X. Wait, but Y."
  - The flat-90 shape still occurs three times: derive_goals, parser.py's first attempt, and one engine attempt (t26).
- **Onset is not consistent.**
  - On 18 byte-identical engine prompts at the same temperature, the loop began after 1.2k–8.9k generated tokens (median ~2.3k).
  - It begins at a point in the content: after the model reaches the seam, or after it finishes a draft.
  - Nothing in the captures points to the serving stack: the text is clean, there is no fixed length and no fixed context size. What is on the serving side and untested is the sampling: temperature 0.28 against the model's own 1.0, with no floor or penalty (§5).
- **Effort 50 against 90.**
  - Design and the critic got much shorter and passed first try.
  - Reasoning on the other steps did not get shorter.
  - The loop rate on prompts that could be solved is the same, about 40 %.
  - The loops are caught sooner: 13 of 20 tripped the 8 KB tier. So the one stuck prompt got 18 cheap attempts instead of 3 expensive ones.
  - Decoded tokens are almost equal: 254k against 264k.
- **The fixes.**
  - The 128 KB tier worked: it bounded both long loops at 35–41k tokens, against 105k at flat 90.
  - The objective reached the create prompts: parser.py now has all 13 verbs, where flat 90's lacked six.
  - The world did not reach engine.py, because world.py is not an engine dependency in this blueprint.
  - The escalate fix was never exercised.

## Accounting

| | flat 50 (this arm) | flat 90 |
|---|---|---|
| wall | 490 min, model busy throughout | 490 min |
| tokens decoded | **254.1k**: 24,804 in turn rows + 198,656 in 20 aborts + 30,648 in the killed turn | 263.9k |
| the one prompt that never succeeded | engine.py: 18 attempts, **351.5 min**: 17 aborts 295.5 + killed 56.0 | combat.py: 3 attempts, 325.0 min |
| other aborts | parser.py #1 61.4; derive_goals 13.1; batch 10.7 = **85.2 min** | 69.2 min (four aborts) |
| escalate | none ran | 22.4 min |
| kept work | research 6.9, design + critique 7.6, three creates 35.4, set_env + reports 3.4 = **53.3 min** | 73.4 min |
| lost to loops | **436.7 min (89 %)** | 394 min (80 %) |
| kept source | 13.7 KB, 470 lines | 15.8 KB |

- **"0 cyc" in batch.log** is mission.json's `cycles_consumed`, which is written only when the loop exits, as at flat 90. run.log shows Agent cycles 0–23.
- **The 18 engine attempts each re-read the 8,603-token prompt.** That is about 2 min each (eval 122.4 s, server.log:3039 onward), roughly 37 min in all.

## 1. The work

### Planned against built

| module | planned defines | built | how |
|---|---|---|---|
| models.py | Player, Room, Item, Monster, NPC, GameState, Command | 174 lines | t06, first try |
| world.py | build_world, build_rooms, build_items, build_monsters, build_npcs, build_boss | 249 lines | t09, first try; a two-round repeat inside the reasoning that it escaped |
| parser.py | parse_command | 47 lines | t11 looped (34,816 tok, 61 min); t12 wrote it |
| engine.py | GameEngine | — | 18 attempts, cycles 6–23: t14–t30 aborted, the 18th killed at the wall |
| save.py | save_game, load_game, migrate_save, SAVE_VERSION | — | never reached |
| main.py | main, title_screen, game_loop, render_* | — | never reached |

**Checks.**
- `py_compile` passes on all three files.
- `import models`, `import world` and `import parser` all succeed.
- `engine`, `save` and `main` do not exist, so the smoke command `echo "quit" | python main.py` cannot run.
- The agent's own gates: "Cross-module type check: 2/2, 3/3 files clean" and "Seam gate: clean" (run.log:374–375, 679–680).

**Batch structural line** (run.log:202):

> 🧱 Batch structural creation: 0 files written, 0 goals completed, 0 failed gates, 6 missing (serial fallback), SALVAGED from aborted generation. Fallback rung: 0/6 (0%) but the generation was TRUNCATED — a resample truncates too.

This is the same result as flat 90. The salvage recovered 25,273 chars and found no FILE block (run.log:198–200). Capture b (§3) shows why: the batch reasoning hit the same monster-storage question at 5.2 KB and looped on it from 16 KB.

**derive_goals aborted** (t04, run.log:143). The mission therefore has only the 6 structural goals and one functional goal ("Program starts cleanly"). Flat 90 had 47 goals.

### What holds

- **Contracts.** models.py has every state-contract field, with the exact names and types. Every field has a default (models.py:28–174).
- **Item effects.** Item carries effect values: sword +5 attack, shield +5 defence, potion heals 25, dragon scale is typed `weakness` (world.py:122–161). Flat 90 had no effect data at all.
- **World.**
  - 8 rooms, all reachable from the entrance (probe).
  - 5 items, one of each required type.
  - 3 regular monsters, each placed in a room: goblin, skeleton and wraith.
  - A two-phase boss with `phase=1`.
  - Both NPCs' third lines name the scale and say it is in the temple (world.py:218, 229).
  - Winnable on paper: the scale is reachable with no fight (entrance → square → market → temple), and the lair lies behind the skeleton.
- **Parser.** It covers all 13 objective verbs (parser.py:16, 19). It is case-insensitive, normalizes whitespace and has a catch-all. Flat 90's parser lacked take, drop, examine, equip, flee and status.
- **Style.** Plain dataclasses, docstrings, `__all__`, ruff-clean.

### Defects

1. **No registry (the run's root defect).**
   - Items and monsters exist only as module globals `ITEMS` and `MONSTERS` in world.py (world.py:235–236). `build_world()` does not put them into GameState (world.py:239–249).
   - So monster health, `defeated` and item definitions are not in the state that save.py would save.
   - The blueprint also does not let engine.py import world (§2).
2. **Boss in the room list.** The Boss Lair lists `"dragon"` among its monsters (world.py:117), but `MONSTERS` has no dragon. It is `GameState.boss`, whose id is also `"dragon"`. Because the ids match, an engine could branch on the id, so this is milder than flat 90's name mismatch. The seam gate did not see it.
3. **No monster behaviour field** (models.py:95–117, world.py:164–191). This is the same as flat 90. The objective asks for "its own behaviour rather than a shared script".
4. **Linear dialogue.** Each NPC has three lines advanced by stage (world.py:215–230), not branching. Same as flat 90.
5. **One non-reciprocal exit.** The armory's north exit goes to the forest path, but the forest path's south exit returns to the village square (world.py:83, 93). Flat 90's exits were all reciprocal.
6. **Parser gaps.**
   - Bare `attack`, `go` and `take` fall to `unknown` (parser.py:38–47). A combat turn usually types `attack` with no target.
   - `talk to elder` returns verb `"talk to"`, although the reasoning decided three times on `"talk"` (§2).
   - There is no typo handling, although the research note's example was "go kave".
   - The first, looped attempt (t11) had drafted a better parser: `verb="talk"`, and a bare `attack` accepted (capture c, 8.0–9.6 KB).

## 2. The thinking traces

### Kept turns

| t | step (effort asked) | gen | reasoning | min | think ch | answer ch | dup lines | note |
|---|---|---|---|---|---|---|---|---|
| t00 | plan_queries (10) | 767 | 727 | 1.5 | 3,567 | 188 | 0 | queries settled midway, then restated |
| t01 | summarize (0) | 1,099 | 659 | 5.4 | 3,006 | 2,064 | 0 | good synthesis; it became the design's domain note |
| t02 | design_initial (100) | 3,210 | 1,183 | 6.4 | 4,500 | 7,318 | 0 | first try, one draft; dropped engine→world (below) |
| t03 | design_gate_critique (100) | 235 | 163 | 1.3 | 747 | 313 | 0 | checked import resolution only |
| t06 | create models.py (75) | 6,099 | 4,909 | 11.5 | 19,417 | 4,662 | 47 % | telegraphic; two full drafts, similarity to the answer 0.985 and 0.997 |
| t07 | detect_tooling (50) | 1,296 | 1,144 | 2.4 | 4,813 | 503 | 0 | correct |
| t09 | create world.py (75) | 9,054 | 7,300 | 17.6 | 30,570 | 7,691 | 37 % | the seam paragraph appears twice verbatim (15.4–19.6 KB and 27.8–30.4 KB), with a full draft before each; it escaped |
| t12 | create parser.py #2 (75) | 2,640 | 2,241 | 6.4 | 8,613 | 1,495 | 10 % | decided on verb `talk`, shipped `talk to` |
| t08, t10, t13 | compile_report_success (0) | 107 / 195 / 102 | 67 / 133 / 65 | 0.3–0.4 | — | — | 0 | neutral |

### Planning and the dropped edge

The design turn is clean and fast. Its reasoning planned the edge the blueprint later lacks (t02):

> 4. `engine.py` — GameEngine: handles commands, combat, turns, win/lose. Imports from models, parser, world.
> …
> - engine.py calls world.build_world

The emitted blueprint gives engine.py `imports_from: {models, parser}` only, and the only build_world interface is main→world.

The reasoning also listed "room states (monsters defeated, items taken)" for GameState. In the blueprint this became a Room with no `defeated_monsters` field, beside a save schema that has one.

The critic then checked only that imports resolve (t03):

> Need check imports: main imports GameEngine from engine … All modules exist. No nested src. So coherent.

At flat 90 the critic looped (capture B). At 50 it finished in 235 tokens and looked at nothing beyond imports. In both arms, the coherence gate never examined the state contracts.

### Authoring under the seam

world.py saw the gap first, and hoped the engine would see its answer (t09, at 15.4 KB and 19.4 KB):

> Hmm, the GameState doesn't have fields for items and monsters. So maybe the items and monsters are meant to be built by the engine, or maybe they're stored as module-level constants.
> …
> Let me do that. The engine will import build_world, ITEMS, MONSTERS.

The engine's prompt never showed world.py. The engine attempts all diagnose the problem correctly:

> OK, I think the design has a gap. But I need to write engine.py that works. (t19, capture i)

> This is a contradiction. We need to resolve. The instructions say "Honor every signature, type, and field in the data contracts". So we cannot add fields. Therefore, we cannot store monster state in GameState. So we must store monster state in engine instance. But then save.py cannot save it. (t22, capture l)

There are three ways out:
- add fields, which is forbidden;
- keep the state in the engine, which means it is not saved;
- hard-code the stats in the engine, which duplicates world.py.

The model sees all three and rejects each in turn. That rejection cycle is the loop (§3).

Only three attempts set the seam aside and went on, and all three looped later:
- t17 and t18 looped on boss mechanics.
- t26 went furthest. It chose by fiat ("OK, let me just define the monsters in the engine", 6.9 KB; "`_item_templates` dict", 19.1 KB), drafted every handler, and then looped in review.

### Grounding and self-checking

These match flat 90: the reasoning does not read the code it has just written.
- **t12.** It decides three times on `talk`: "I think verb="talk" and target=npc is cleaner … Let me use "talk"." Its loop over `_TWO_WORD_VERBS` still returns `"talk to"`. It also explicitly accepts the bare-`attack` gap: "Let me also think about "attack" without target. Falls to catch-all."
- **t06 and t13.** Each answer is the last draft in the reasoning, copied out.

### Did the fixes show up?

| fix (74e1b597) | showed up? | evidence |
|---|---|---|
| 128 KB long-cycle tier | **Yes, twice.** It also bounded every long loop. | t11 tripped at 34,816 tok / 61.4 min (run.log:628, est. period ~8.9 KB). t26 tripped at 40,960 / 74.9 min (run.log:1878, ~14.3 KB). Flat 90's long loops ran 105,608 and 67,527 tokens. The killed turn (period ~7 KB) had 126,245 B when the wall hit, 4.8 KB short of filling the window. The tier cannot fire before 131,072 B: about 32–35k tokens, roughly 1 h at 9.5 tok/s. |
| escalate menu loop and the conclude guard | **Not exercised.** | No escalate or diagnose turn ran. The three written files passed their checks, and each engine failure went back to the structural sweep. No escalate repetition recurred. |
| create prompts carry the objective and its commands | **Yes.** | Every create prompt (t06–t30) and the batch prompt carry "## Project objective" with the verb list. parser.py has all 13 verbs. |
| … the design's notes | **Yes.** | "## Design decisions" carries the architect's notes (engine prompt). |
| … the content canon | **Nothing to carry.** | `data_shapes` is empty because the world is in code. The closing instruction still says to follow "the content canon's names". |
| dependencies shown whole ("the world it fights in") | **Not for engine.py.** | world.py is not an engine dependency in this blueprint. The engine prompt shows models.py and parser.py, each **twice** in full (under "Existing files" and again under "Dependency modules"). It shows the state contracts three times and includes the batch-failure note, at 25.8k chars, but no world. |

**A retry loop recurred elsewhere.** It was in the structural sweep, not in escalate:
- engine.py was re-dispatched 18 times (run.log:681 … 2102) with a byte-identical prompt (sha1 `eae25b741e4b…`) at temperature 0.28.
- Each failure report says only "file_ops completed with status: failed" (mission.json goal `0323280cc640`, 17 reports).
- The sweep never moved on to save.py, which needs only models.py.

This is the pattern the escalate fix removed from menus: an identical prompt, no note, no change.

## 3. The degenerations (the core question)

**Method.**
- In each capture, I take the onset to be the start of the first copy of the text that then repeats to the end of the capture.
- From the second copy onward, fewer than 2 % of the 32-byte n-grams are new. The period is the best autocorrelation lag.
- I cross-checked the onset by finding where a set of snippets from the final period first appears in the text. The two methods agree within about 600 tokens, except for h, p and u, noted in the table.
- Bytes are converted to tokens at each capture's own mean of 3.7–4.7 B/token, so treat onsets as ±10 %.
- "ctx" is the prompt (including the 1,897-token persona head) plus the generated tokens at onset.

| | turn | target | prompt | aborted at (tier) | period | onset, gen tok | ctx at onset | what loops |
|---|---|---|---|---|---|---|---|---|
| a | t04 | derive_goals | 3,200 | 8,192 (8 KB) | 337 B | 4,900 | 8.1k | **post-draft**, telegraphic: a coverage check over a drafted goal list, `Need "User can …" one. Good.` |
| b | t05 | batch, all 6 files | 4,553 | 6,144 (8 KB) | 280 B | 3,900 | 8.4k | seam, telegraphic: "store monster stats in Room.monsters … But schema says list[str]. Hmm." |
| c | t11 | parser.py #1 | 7,780 | 34,816 (128 KB) | 6,005 B, exact | 2,200 | 9.9k | **post-draft**: the whole parser re-drafted 21 times; "Wait, let me think about the order"; attack and flee targets |
| d | t14 | engine #1 | 8,603 | 4,096 (8 KB) | 593 B | 1,800 | 10.4k | seam: `defeated_monsters` is in the save, not in Room |
| e | t15 | engine #2 | 8,603 | 10,240 (32 KB) | 1,375 B | 1,600 | 10.2k | seam: monsters dict vs `defeated_monsters` |
| f | t16 | engine #3 | 8,603 | 6,144 (8 KB) | 547 B | 2,300 | 10.9k | seam: no items dict vs "add no fields" |
| g | t17 | engine #4 | 8,603 | 8,192 (8 KB) | 373 B | 4,800 | 13.4k | boss HP and weakness damage: "Phase 1: 100-50. Phase 2: 50-0. The weakness item deals 50 damage." |
| h | t18 | engine #5 | 8,603 | 6,144 (8 KB) | 304 B | 4,100 (snippets: 2,500) | 12.7k | boss-weakness use, after setting the seam aside with default-stat monsters |
| i | t19 | engine #6 | 8,603 | 10,240 (32 KB) | 1,838 B, exact | 2,100 | 10.7k | seam: monsters |
| j | t20 | engine #7 | 8,603 | 6,144 (8 KB) | 900 B | 2,300 | 10.9k | seam: "maybe the monsters are stored in the rooms dict as Room objects? No." |
| k | t21 | engine #8 | 8,603 | 10,240 (32 KB) | 1,185 B | 1,600 | 10.2k | seam: `self.monsters` |
| l | t22 | engine #9 | 8,603 | 4,096 (8 KB) | 811 B, exact | 1,200 | 9.8k | seam, telegraphic: "This is a contradiction." |
| m | t23 | engine #10 | 8,603 | 8,192 (32 KB) | 2,123 B | 1,200 | 9.8k | seam: a `defeated_monsters` set vs removing from the list |
| n | t24 | engine #11 | 8,603 | 6,144 (8 KB) | 620 B | 2,800 | 11.4k | seam: monsters created on demand |
| o | t25 | engine #12 | 8,603 | 10,240 (32 KB) | 1,807 B | 2,600 | 11.2k | seam: items and monsters via the constructor; `__init__` re-sketched about 70 times |
| p | t26 | engine #13 | 8,603 | 40,960 (128 KB) | 8,702 B, exact | 8,900 (snippets: 7,200) | 17.5k | **post-draft**: every handler re-reviewed: "OK, let me also handle the case where the player is dead. / OK, that works." |
| q | t27 | engine #14 | 8,603 | 4,096 (8 KB) | 569 B | 1,400 | 10.0k | seam: items dict and save.py |
| r | t28 | engine #15 | 8,603 | 6,144 (8 KB) | 1,108 B, exact | 3,500 | 12.1k | seam: "the engine doesn't have access to item definitions" |
| s | t29 | engine #16 | 8,603 | 4,096 (8 KB) | 576 B | 2,300 | 10.9k | seam: "populate it from... I don't know where." |
| t | t30 | engine #17 | 8,603 | 4,096 (8 KB) | 1,945 B | 1,400 | 10.0k | seam: items and monsters attributes vs `GameEngine(state)` |
| u | cycle 23 | engine #18 | 8,603 | killed at 30,648 (wall) | 6.9–7.2 KB | 2,800 (snippets: 3,600) | 11.4k | seam: monsters "on the fly" vs persistence |

Capture files in order: a `20261205T163733`, b `T164813`, c `T182150`, d `T183729`, e `T185725`, f `T191003`, g `T192549`, h `T193747`, i `T195815`, j `T201059`, k `T203059`, l `T203947`, m `T205615`, n `T210845`, o `T212926`, p `T224421`, q `T225322`, r `T230555`, s `T231500`, t `T232357`, u `20261206T001958`.

The period column is the best autocorrelation lag. Where a body is only near-exact, the guard's distinct-n-gram estimate in the abort reason can be smaller: t28 and t30, for example, tripped the 8 KB tier with estimates of 802 B and 424 B.

### What the loops look like at effort 50

**All 21 are inside the reasoning block.**
- None reaches `</think>`.
- None contains a special token or a stray `<｜begin▁of▁sentence｜>`. Flat 90's capture D had one.
- The only non-ASCII characters are em-dashes and arrows.
- This is coherent English and Python, not a stutter.

**Four shapes:**

| shape | captures | count |
|---|---|---|
| seam oscillation before any draft | b, d–f, i–o, q–u | 16 |
| oscillation over a number or mechanic left open, after setting the seam aside, before any draft | g, h | 2 |
| after a draft (flat 90's shape): whole-parser re-draft, handler re-review, coverage check over a drafted goal list | c, p, a | 3 |

**Seam oscillation**, as in capture d. The body alternates "simplest"/"cleanest" and is otherwise verbatim:

> Actually, I think the simplest approach: the engine removes defeated monsters from the room's `monsters` list. … The save contract's `defeated_monsters` might be a save.py concern that the engine doesn't need to handle.
> Wait, but the save contract shows `defeated_monsters` in the save. So the save.py needs to know which monsters are defeated. If the engine removes them from the room's `monsters` list, the save.py can't save them.
> Hmm. Maybe the engine should have a `defeated_monsters` set as instance state? But then it wouldn't persist.

**How it differs from flat 90.**
- At flat 90 a finished answer existed and the loop was the failure to commit to it. "Let me write the final / finalize" occurs 206, 148 and 35 times in captures A, D and L2.
- At 50 that phrase occurs **0 times** in 21 captures. The markers are "Hmm" / "Wait" / "Actually, I think the cleanest approach".
- 18 of 21 loops begin before any complete draft exists. The model is not failing to stop; it is failing to choose.
- The three post-draft loops are flat 90's shape: c and p in the narrative register, a in the telegraphic one. a drafted a list of 25+ goals and then looped checking it item by item. Flat 90's derive_goals did the same about 45 times and escaped.

**Content: reasoning prose.** Five loop bodies (j, n, o, q, u) quote a contract block or re-sketch `__init__`. The file body itself is the loop only in c (the whole parser) and p (each handler).

**Periods** run from 280 B to 8.7 KB, with a median of about 0.9 KB.
- 13 aborts tripped the 8 KB tier. The guard estimated their periods at 280–900 B, i.e. paragraph orbits of roughly 70–220 tokens.
- 5 tripped the 32 KB tier: 1.2–2.1 KB.
- 2 tripped the 128 KB tier: c and p.
- The killed turn (u) was a 7 KB cycle that only the 128 KB tier could see.
- Five bodies are exact, byte-for-byte cycles (autocorrelation ≥ 0.995): c, i, l, p and r. The rest differ by a swapped word or two.

### Where they start, and whether the onset is consistent

- **Generated tokens at onset** (table): 1,200 · 1,200 · 1,400 · 1,400 · 1,600 · 1,600 · 1,800 · 2,100 · 2,200 · 2,300 · 2,300 · 2,300 · 2,600 · 2,800 · 2,800 · 3,500 · 3,900 · 4,100 · 4,800 · 4,900 · 8,900.
- **The 18 identical engine prompts:** 1.2k–8.9k, median 2.3k. The middle half fall at 1.6k–2.8k.
- **Total context at onset:** 8.1k–17.5k in this arm. On flat 90's six captures, measured the same way, it ran from about 6.9k (the critic, B) to 13.4k (the batch, C). Neither arm shows a shared threshold.

**What the evidence supports: the onset is timed by content, not by length.**
- In every engine capture, the seam is first raised within 0.7–8.4 KB.
- The loop takes hold after 1–4k more tokens of non-repeating deliberation over it.
- The late onsets are content-timed too. g and h began only after the model set the seam aside and moved on to boss mechanics. p began only after it had drafted every handler, at about 33 KB.
- Other turns crossed the same context range without a terminal loop, at the same temperature:
  - t06: 11.2k total, 6,099 generated;
  - t12: 10.4k total;
  - t01: 14.4k total;
  - t09: 16.8k total. It met the seam too, repeated two rounds and escaped.

The middle half of onsets is fairly narrow (1.6k–2.8k), but on these prompts that is simply how long the model takes to restate the task and reach the seam. It is not a fixed length. A serving or long-context fault would tend to fix the onset by length, whatever the content. Here the onset moves with the content, even on an identical prompt.

### The same file over and over? Yes.

- The 18 create aborts are 17 on engine.py (t14–t30) and 1 on parser.py (t11). The 18th engine attempt (u) was running at the wall.
- All 18 engine attempts used a byte-identical 25,798-char prompt (8,603 tokens) at temperature 0.28, with a random seed each time.
- They took 18 different paths and all ended in a loop:
  - 15 on the seam itself;
  - 2 on boss mechanics after putting the seam aside (g, h);
  - 1 after drafting every handler (p).
- The batch (b) and world.py's kept turn (t09) circled the same seam. world.py got out after two rounds.
- parser.py's first attempt (c) looped after a complete draft. A resample of the same prompt at the same temperature (t12) succeeded. This matches flat 90, where design_initial and world.py also recovered on a resample.

## 4. Effort 50 against effort 90

The same steps in both arms. Prompt token counts are given as 90 / 50. The create prompts roughly doubled because of fix 3, so the creates are not like for like.

| step | prompt (90 / 50) | flat 90: reasoning tok, min | flat 50: reasoning tok, min |
|---|---|---|---|
| plan_queries | 2,614 / 2,614 | 434, 1.0 | 727, 1.5 |
| summarize | 13,816 / 13,322 | 610, 5.4 | 659, 5.4 |
| design_initial | 5,169 / 5,222 | aborted at 12,288 (21.7 min), then 6,266, 14.2 | **1,183, 6.4, first try** |
| design_gate_critique | 4,600 / 4,799 | aborted at 6,144 (10.6 min) | **163, 1.3** |
| derive_goals | 2,959 / 3,200 | 5,054, 9.0 | aborted at 8,192 (13.1 min) |
| generate_all_files | 4,103 / 4,553 | aborted at 12,288 (19.1 min) | aborted at 6,144 (10.7 min) |
| detect_tooling | 3,287 / 3,287 | 916, 2.1 | 1,144, 2.4 |
| first create (game_state / models) | 4,226 / 5,129 | 4,656, 10.5 | 4,909, 11.5 |
| world.py | 3,522 / 7,731 | aborted at 10,240, then 1,413, 6.2 | 7,300, 17.6 |
| parser.py | 3,307 / 7,780 | 1,348, 3.3 | aborted at 34,816 (61.4 min), then 2,241, 6.4 |

**Did 50 shorten the reasoning?**
- Design and the critic: yes, by 5× and more, and both passed first try.
- The small steps: no (plan_queries 434 → 727; detect_tooling 916 → 1,144).
- The creates: not shorter either.
- "Reasoning Effort: 50" in the head is therefore not a general brake. Its visible effect is on design and the critic.

**Did it change the loop rate per turn?**
- On authoring generations (design, critic, goals, batch and creates): 21 of 26 looped at 50 (81 %), against 7 of 13 at 90 (54 %).
- That difference is mostly retries of the one stuck prompt. Leaving that prompt out (engine.py at 50, combat.py at 90), the rate is 3 of 8 (38 %) at 50 against 4 of 10 (40 %) at 90.
- On solvable prompts, the rate is unchanged.

**Did it change where loops start?**
- The median onset is about 2.3k generated tokens at 50, against about 3.6k at 90 (2.3k–9.3k over flat 90's six captures, measured the same way).
- 18 of 21 loops at 50 start before any draft. At 90, all 6 started after a complete answer or a settled design.
- This is confounded: engine.py's prompt contains the contradiction from its first line. On the prompts both arms share, the picture is mixed. The batch (b) looped at a question before writing any file. derive_goals (a) and parser (c) looped after a draft, as they did at 90.

**The cost structure changed, not the waste.**
- The periods are about the same: median about 0.9 KB in both; 280 B–8.7 KB at 50, 344 B–7.2 KB at 90.
- At 50, the stuck prompt's loops were mostly short. 16 of its 18 attempts ended at the 8 KB or 32 KB tier, in 9–21 min each.
- At 90, two of combat.py's three attempts ran 2–3 h undetected. One was measured at a 7.2 KB period, which the guard could not then see; the other left no capture.
- So the stuck prompt was attempted 18 times instead of 3. The total decoded (254k against 264k) and the share of the wall lost (89 % against 80 %) are close.

## 5. Overall

**Promising**
- **Design is fast and orderly at 50.** One draft, 6.4 min, first try, against two attempts and 36 min at flat 90. The module split and contracts are sensible, and Item now carries effect values.
- **Diagnosis.** Every engine attempt found the real defect in the blueprint within its first ~2k tokens and described it accurately. t19 and t22 say outright that the design has a gap or is a contradiction.
- **The fix-3 payoff.** The objective's verb list reached parser.py, and the parser is complete.
- **Clean kept turns.** models.py and parser #2 match the contracts, and the reports are neutral and short.

**Failed**
- **Choosing.** Faced with a constraint it cannot satisfy, the model does not pick the least-bad option and move on; it cycles among the options. 16 of 21 loops are this. When it did pick by fiat (t26), it then looped while reviewing its own draft, which is flat 90's failure.
- **Carrying the design through.**
  - The engine→world edge and the per-room defeat state were in the designer's reasoning and dropped from the blueprint.
  - The critic checked imports only.
  - world.py exported `ITEMS` and `MONSTERS` for an engine that would never see them.
- **Checking its own code.** The parser ships `talk to` after deciding on `talk` three times, and leaves bare `attack` broken by explicit choice.

At flat 50 on this mission, the model plans faster than at 90, but it stalls at a different point. At 90 it could not close an answer it already had. At 50 it cannot settle a question the spec leaves contradictory or open.

**Serving stack against model.**
- **Nothing in this run points to the stack.**
  - The onset follows content, not length: 1.2k–8.9k tokens on identical prompts, and contexts of 6.9k–17.5k across the two arms.
  - The text is clean, with no special tokens or garbling.
  - Other turns ran past the same lengths without a terminal loop.
  - Decode speed held at 9.3–10.7 tok/s throughout.
- **Two serving-side factors are untested.**
  1. **Sampling.**
     - Every authoring turn ran at temperature 0.07–0.42 (creates at 0.28), with top_p 1.0, top_k 0, min_p 0, no repeat penalty, no temperature floor, no penalty window and no degenerate retry. Both arms ran this way.
     - The GGUF's own sampling metadata is temp 1.0, top_p 1.0 (server.log:103–104). The base config notes the model card's 1.0 (`llmvp/configs/archive/deepseek-v4.1-flash/deepseek-v4.1-flash.yaml` since its archiving on 2026-12-14, generation block), but the flows' per-step temperatures override it.
     - Verbatim cycles of up to 8.7 KB repeating 14–21 times are what near-greedy decoding does once a loop has formed. This would not explain why the model starts circling, but it may explain why it never leaves.
     - LLMVP's reference notes (`llmvp/configs/reference.yaml`, temperature floors) say floors stop token-level collapse but not paragraph-scale orbits, so a floor alone may not be enough.
  2. **The attention path.**
     - deepseek41 keeps full-resolution KV only for a 128-token sliding window (server.log:49, 1668). Everything older is reached through compressed caches and indexer-selected KV (server.log:1673–1694).
     - The load log lists the lightning-indexer cache and its compressor state with 0 layers (server.log:1683–1694), while the GGUF names 8 indexer source layers (server.log:68). I did not check whether upstream intends that.
     - The stream gate proves that our streaming layer reproduces upstream llama.cpp byte for byte. It does not compare upstream's deepseek41 with the reference implementation.
     - The loops re-ask questions answered 1–7 KB earlier. That fits a model habit and weak long-range recall equally well; this run cannot tell them apart.
- **A discriminating test (not run).** Replay t14's engine prompt N times under three settings:
  - (a) temperature 0.28, as run;
  - (b) temperature 1.0;
  - (c) temperature 0.28 with the contradiction removed: GameState holding item and monster registries, or world.py shown and importable.

  How to read the results:
  - If (c) stops the loops, the trigger is the content.
  - If (b) stops them, the sampling setting is what holds the loop.
  - If neither does, the stack deserves a harder look.

**For the operator's attention.** These are observations only; nothing was changed.
- **The blueprint seam.** It is behind 16 of 21 loops:
  - GameState has no item or monster registry;
  - Room lacks the save schema's `defeated_monsters`;
  - engine.py does not depend on world.py.

  Neither the critic (t03) nor the seam gate (run.log:375, 680) flags missing registries or contract–schema mismatches.
- **Structural-sweep retries.**
  - engine.py was re-dispatched 18 times with an identical prompt.
  - The failure reports carry no reason.
  - The sweep never moved on to save.py or main.py.
- **The engine create prompt.**
  - models.py and parser.py each appear twice in full, and the state contracts three times.
  - The batch-failure note is listed under "Relevant notes".
  - The closing instruction cites a content canon that this design does not have.
- **The 128 KB tier's cost.** Each catch needs at least about 33k tokens. The three turns in that band (t11, t26 and the killed u) used 192 min.
- **Sampling on DeepSeek.** Low per-step temperatures override the vendor's 1.0. The DeepSeek configs have no floor or degenerate retry.
